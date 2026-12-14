"""Processing job state machine and the pipelines a background worker runs.

The API never processes inside a request: it creates a ProcessingJob row,
hands its id to job_runner, and the frontend polls the row. Each step is
committed as it finishes, so the poller sees real progress. The vocabulary
maps directly onto a future Celery/Redis queue: each pipeline becomes a task,
ProcessingJob stays the row a worker updates, and the status values stay what
the frontend renders.
"""

import json
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app import models
from app.config import settings
from app.services import progress

STEPS = [
    "images_uploaded",
    "metadata_extracted",
    "processing_field",
    "generating_orthomosaic",
    "ai_analysis",
    "digital_twin_ready",
]
MOSAIC_STEPS = ["generating_orthomosaic", "ai_analysis"]
ANALYSIS_STEPS = ["ai_analysis"]
# a GCP file added, replaced or removed: line the detailed map up again
GCP_STEPS = ["gcp_align", "ai_analysis"]
# the detailed map, after the quick one (odm_service)
DETAILED_STEPS = ["odm_prepare", "odm_reconstruction", "odm_import", "odm_bands", "detailed_analysis", "detailed_ready"]

STEP_LABELS = {
    "images_uploaded": "Photos received",
    "metadata_extracted": "Reading where each photo was taken",
    "processing_field": "Drawing the field outline",
    "generating_orthomosaic": "Building the field map",
    "ai_analysis": "Checking crop health",
    "digital_twin_ready": "Ready",
    "gcp_align": "Lining the map up with your surveyed points",
    "odm_prepare": "Getting the photos ready",
    "odm_reconstruction": "3D reconstruction of the field (the long part)",
    "odm_import": "Drawing the detailed map",
    "odm_bands": "Lining up the crop-health camera",
    "detailed_analysis": "Checking crop health on the detailed map",
    "detailed_ready": "Detailed map ready",
}

# Rough share of a job's time each step takes, for the progress bar's
# percentage (a step not listed counts 1). An 850-photo quick map on an RTX
# 3050: 9 min 17 s building the map, 2 min checking the crop. 3D
# reconstruction is most of a detailed map.
STEP_WEIGHTS = {
    "images_uploaded": 0,
    "metadata_extracted": 0,
    "processing_field": 1,
    "generating_orthomosaic": 81,
    "ai_analysis": 18,
    "digital_twin_ready": 0,
    "gcp_align": 40,
    "odm_prepare": 2,
    "odm_reconstruction": 85,
    "odm_import": 6,
    "odm_bands": 4,
    "detailed_analysis": 3,
    "detailed_ready": 0,
}


class FlightProblem(ValueError):
    """Something about the flight itself that the farmer can fix next time;
    its message is shown to them as it is (`detail`, if any, to staff)."""

    def __init__(self, message: str, detail: str | None = None):
        super().__init__(message)
        self.detail = detail


# shown instead of an unexpected error's text (which staff still see)
UNEXPECTED_FAILURE = ("Something went wrong while making the map. It is not something you did — "
                      "try again later, or ask your AgroTwin contact.")
DETAILED_FAILURE = ("The detailed map could not be made this time — your quick map is still there. "
                    "AgroTwin staff can see why.")
# a re-run next to an imported detailed map (odm_service.run_folder) leaves it untouched
DETAILED_REDO_FAILURE = ("The detailed map could not be made again this time — your current detailed map is "
                         "still there. AgroTwin staff can see why.")

# The step in progress maps to one of §21's named states.
# generating_orthomosaic is the direct-georeferencing quick mosaic
# (mosaic_service) — a real step, not photogrammetry.
STEP_STATUS = {
    "images_uploaded": "UPLOADING",
    "metadata_extracted": "PROCESSING",
    "processing_field": "PROCESSING",
    "generating_orthomosaic": "GENERATING_ORTHOMOSAIC",
    "ai_analysis": "GENERATING_ANALYSIS",
    "digital_twin_ready": "PROCESSING",
}

# A job in one of these has been handed to the worker; still in one after an
# API restart, it can never finish. UPLOADING is not among them: that is the
# client still sending files, before any worker is involved.
WORKER_STATUSES = {"QUEUED", "PROCESSING", "GENERATING_ORTHOMOSAIC", "GENERATING_ANALYSIS"}


def utcnow() -> datetime:
    """Now, in UTC without a time zone — as times come back from the database."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def create_job(db: Session, survey: models.Survey, steps: list[str] = STEPS) -> models.ProcessingJob:
    job = models.ProcessingJob(
        survey_id=survey.id,
        status="PENDING",
        current_step=steps[0],
        steps_json=json.dumps([{"key": s, "label": STEP_LABELS[s], "status": "pending"} for s in steps]),
    )
    db.add(job)
    db.flush()
    return job


def latest_job(survey: models.Survey) -> models.ProcessingJob | None:
    return max(survey.jobs, key=lambda j: j.created_at, default=None)


def is_running(job: models.ProcessingJob | None) -> bool:
    return job is not None and job.status in WORKER_STATUSES


def is_full_pipeline(job: models.ProcessingJob) -> bool:
    return [s["key"] for s in json.loads(job.steps_json or "[]")] == STEPS


def is_detailed(job: models.ProcessingJob) -> bool:
    return [s["key"] for s in json.loads(job.steps_json or "[]")] == DETAILED_STEPS


def queue_name(job: models.ProcessingJob) -> str:
    """The job_runner queue it runs on: "detailed" (OpenDroneMap, hours) or "quick"."""
    return "detailed" if is_detailed(job) else "quick"


def set_step_note(db: Session, job: models.ProcessingJob, step_key: str, note: str) -> None:
    """A line of progress under a long step ("matching the photos, stage 4 of 13")."""
    steps = json.loads(job.steps_json or "[]")
    for step in steps:
        if step["key"] == step_key:
            step["note"] = note
    job.steps_json = json.dumps(steps)
    db.commit()


def queue(db: Session, job: models.ProcessingJob) -> None:
    job.status = "QUEUED"
    job.error_message = None
    job.queued_at = utcnow()
    job.started_at = job.finished_at = None
    db.flush()


def start(db: Session, job: models.ProcessingJob) -> None:
    step = job.current_step
    job.status = STEP_STATUS.get(step, "PROCESSING") if step and step != "images_uploaded" else "PROCESSING"
    job.started_at = utcnow()
    steps = json.loads(job.steps_json or "[]")
    for s in steps:
        if s["key"] == step:
            s["started_at"] = job.started_at.isoformat(timespec="seconds")
    job.steps_json = json.dumps(steps)
    db.commit()


def mark_step_complete(db: Session, job: models.ProcessingJob, step_key: str) -> None:
    now = utcnow().isoformat(timespec="seconds")  # UTC, like every time the API sends
    steps = json.loads(job.steps_json or "[]")
    for step in steps:
        if step["key"] == step_key:
            step["status"] = "complete"
            step["done_at"] = now

    next_step = next((s["key"] for s in steps if s["status"] == "pending"), None)
    for step in steps:
        if step["key"] == next_step:
            step["started_at"] = now
    job.current_step = next_step
    job.status = "COMPLETED" if next_step is None else STEP_STATUS.get(next_step, "PROCESSING")
    job.steps_json = json.dumps(steps)
    if next_step is None:
        job.finished_at = utcnow()
    db.flush()
    progress.step_started(job.id, next_step)


def job_progress(job: models.ProcessingJob) -> dict | None:
    """How far the job is: `percent` of all its work (steps weighted by
    STEP_WEIGHTS, the step under way by how far it has got), and that step's
    own `step_fraction` and `detail` ("Placing the photos - 340 of 850
    photos") while the worker reports them."""
    steps = json.loads(job.steps_json or "[]")
    weights = [STEP_WEIGHTS.get(s["key"], 1) for s in steps]
    total = sum(weights)
    if not total:
        return None
    if job.status == "COMPLETED":
        return {"percent": 100.0, "step_fraction": None, "detail": None}
    done = sum(w for s, w in zip(steps, weights) if s["status"] == "complete")
    live = progress.snapshot(job.id, job.current_step)
    current = next((w for s, w in zip(steps, weights) if s["key"] == job.current_step and s["status"] == "pending"), 0)
    fraction = live["fraction"] if live else 0.0
    return {
        "percent": round(min(99.9, 100.0 * (done + current * fraction) / total), 1),
        "step_fraction": round(fraction, 3) if live else None,
        "detail": live["detail"] if live else None,
    }


def mark_failed(db: Session, job: models.ProcessingJob, error: str, detail: str | None = None) -> None:
    steps = json.loads(job.steps_json or "[]")
    for step in steps:
        if step["key"] == job.current_step:
            step["status"] = "failed"
    job.steps_json = json.dumps(steps)
    job.status = "FAILED"
    job.error_message = error[:2000]
    job.error_detail = detail[:4000] if detail else None
    job.finished_at = utcnow()
    db.flush()


def job_to_dict(job: models.ProcessingJob) -> dict:
    return {
        "id": job.id,
        "survey_id": job.survey_id,
        "status": job.status,
        "current_step": job.current_step,
        "steps": json.loads(job.steps_json or "[]"),
        "error_message": job.error_message,
        "error_detail": job.error_detail,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "queued_at": job.queued_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "progress": job_progress(job),
    }


# ---------------------------------------------------------------------------
# Pipelines (run by job_runner on its worker thread, with their own session)
# ---------------------------------------------------------------------------


def _complete(db: Session, job: models.ProcessingJob, step_key: str) -> None:
    mark_step_complete(db, job, step_key)
    db.commit()


def _build_mosaics_and_tiles(db: Session, survey: models.Survey) -> list[models.SurveyAsset]:
    from app.services.mosaic_service import build_quick_mosaics
    from app.services.tile_service import build_survey_tiles

    # shares of the step, from an 850-photo flight on an RTX 3050: mosaics
    # 4 min 7 s, tiles 2 min 50 s, ground-target search 2 min 20 s
    with progress.part(0.0, 0.44):
        assets = build_quick_mosaics(db, survey)
    db.commit()
    if assets:
        # the pyramid keeps deep zoom sharp; the viewer falls back to a flat preview without it
        with progress.part(0.44, 0.75, "Drawing the map for the viewer"):
            build_survey_tiles(db, survey, layers=tuple(sorted({a.asset_type for a in assets})))
        db.commit()
    with progress.part(0.75, 1.0):
        build_photogrammetry_products(db, survey)
    return assets


def build_photogrammetry_products(db: Session, survey: models.Survey) -> None:
    """With an imported OpenDroneMap run: the band orthophotos on its camera
    solution (GPU), their tiles, the GCP targets the field boundary is drawn
    around, and the map lined up with the farmer's surveyed points (if any).
    Without one, nothing — the quick mosaics stay the products."""
    from app.services import band_ortho_service, gcp_correction_service, gcp_service, odm_service
    from app.services.survey_service import update_field_boundary_from_images
    from app.services.tile_service import build_survey_tiles

    # progress shares: with an ODM run the band maps come first; without one
    # the target search is nearly all of this
    split = (0.45, 0.6, 0.9) if odm_service.has_detailed_map(survey) else (0.0, 0.0, 0.95)

    # the band maps are built on ODM's cameras: start from the map as ODM made it
    stale = gcp_correction_service.restore(db, survey)
    db.commit()
    db.refresh(survey)
    with progress.part(0.0, split[0], "Making the crop-health maps on the detailed map"):
        created = band_ortho_service.build_band_orthos(db, survey)
    if created:
        db.commit()
        db.refresh(survey)
        with progress.part(split[0], split[1], "Drawing the crop-health maps for the viewer"):
            build_survey_tiles(db, survey, layers=band_ortho_service.TILE_LAYERS)
        db.commit()
    with progress.part(split[1], split[2], "Looking for ground targets"):
        found = gcp_service.detect_and_store(db, survey)
    if found:
        db.flush()
        db.refresh(survey)
        update_field_boundary_from_images(db, survey.field, survey.images, survey.gcps)
        db.commit()  # before the slow check below: never hold SQLite's write lock through GPU work
        band_ortho_service.update_qa_gcps(survey)
    db.commit()
    db.refresh(survey)
    with progress.part(split[2], 1.0, "Lining the map up"):
        gcp_correction_service.align(db, survey, stale - (set(band_ortho_service.TILE_LAYERS) if created else set()))
    db.commit()


def run_full_pipeline(db: Session, job: models.ProcessingJob) -> None:
    from app.services.analysis_service import analyze_survey
    from app.services.band_ortho_service import SOURCE as BAND_SOURCE
    from app.services.survey_service import update_field_boundary_from_images

    survey = job.survey
    survey.status = "PROCESSING"
    _complete(db, job, "images_uploaded")
    _complete(db, job, "metadata_extracted")  # EXIF/XMP is read as each file arrives

    update_field_boundary_from_images(db, survey.field, survey.images, survey.gcps)
    _complete(db, job, "processing_field")

    if not any(a.source == "direct_georeferencing" for a in survey.assets):
        _build_mosaics_and_tiles(db, survey)
    elif not any(a.source == BAND_SOURCE for a in survey.assets):
        build_photogrammetry_products(db, survey)
    _complete(db, job, "generating_orthomosaic")

    analyze_survey(db, survey, survey.field)
    _complete(db, job, "ai_analysis")

    captured = [img.captured_at for img in survey.images if img.captured_at]
    survey.survey_date = survey.survey_date or (min(captured) if captured else datetime.now(timezone.utc))
    survey.status = "COMPLETED"
    _complete(db, job, "digital_twin_ready")
    from app.services import notify_service

    notify_service.map_ready(survey, detailed=False)


def run_mosaic_job(db: Session, job: models.ProcessingJob) -> None:
    from app.services.analysis_service import analyze_survey

    survey = job.survey
    if not _build_mosaics_and_tiles(db, survey):
        raise FlightProblem("Not enough photos were taken straight down with a GPS position to make a map. "
                            "Fly a mapping (grid) mission with the camera pointing straight down — see How to fly.")
    _complete(db, job, "generating_orthomosaic")
    analyze_survey(db, survey, survey.field)
    _complete(db, job, "ai_analysis")


def run_analysis_job(db: Session, job: models.ProcessingJob) -> None:
    from app.services.analysis_service import analyze_survey

    survey = job.survey
    # frames measured by an earlier run keep their stats; only new frames are measured
    if analyze_survey(db, survey, survey.field) is None:
        raise FlightProblem("Too few photos have a GPS position to check the crop. Upload the original photos from "
                            "the drone's memory card — see How to fly.")
    _complete(db, job, "ai_analysis")


def run_detailed_pipeline(db: Session, job: models.ProcessingJob) -> None:
    """OpenDroneMap on the survey's RGB photos (hours), then the same products
    as a hand-imported run: detailed orthophoto, elevation, 3D model, band
    orthophotos on its cameras, GCP targets, and the analysis on the best map.
    The quick results stay in place until this succeeds."""
    from app.services import notify_service, odm_service
    from app.services.analysis_service import analyze_survey

    survey = job.survey
    # resume only a run that was cut off; otherwise start clean, next to the
    # current detailed map if there is one (odm_service.run_folder)
    folder, resume = odm_service.run_folder(survey)
    if resume:
        set_step_note(db, job, "odm_reconstruction", "carrying on where it was cut off")
    project, chosen = odm_service.prepare(survey, folder)
    if len(chosen) < settings.odm_min_photos:
        raise FlightProblem(f"Only {len(chosen)} photos have a GPS position — too few for a detailed map.")
    _complete(db, job, "odm_prepare")

    args = odm_service.odm_args(chosen, gcp=(project / "gcp_list.txt").exists())

    def on_stage(i: int, n: int, words: str) -> None:
        set_step_note(db, job, "odm_reconstruction", f"{words} (stage {i} of {n})")
        progress.at((i - 1) / n, f"{words[:1].upper()}{words[1:]} (stage {i} of {n})")

    odm_service.run(survey, project, args, on_stage)
    project = odm_service.promote_run(survey.id, project)  # a re-run's folder replaces the old one now
    _complete(db, job, "odm_reconstruction")

    odm_service.import_run(db, survey, project, mesh=settings.odm_build_3d)
    odm_service.drop_photo_copies(project)
    odm_service.drop_old_run(survey.id)
    _complete(db, job, "odm_import")

    db.refresh(survey)
    build_photogrammetry_products(db, survey)
    _complete(db, job, "odm_bands")

    db.refresh(survey)
    analyze_survey(db, survey, survey.field)
    _complete(db, job, "detailed_analysis")
    _complete(db, job, "detailed_ready")
    notify_service.map_ready(survey, detailed=True)


def run_gcp_job(db: Session, job: models.ProcessingJob) -> None:
    """A GCP file was added, replaced or removed: from the map as it was made,
    line it up with the surveyed points now on file, then check the crop again."""
    from app.services import gcp_correction_service
    from app.services.analysis_service import analyze_survey

    survey = job.survey
    stale = gcp_correction_service.restore(db, survey)
    db.commit()
    db.refresh(survey)
    gcp_correction_service.align(db, survey, stale)
    _complete(db, job, "gcp_align")
    db.refresh(survey)
    analyze_survey(db, survey, survey.field)
    _complete(db, job, "ai_analysis")
