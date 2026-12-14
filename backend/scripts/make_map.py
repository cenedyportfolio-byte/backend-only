"""Makes a flight's map in the terminal, without the website.

The same pipelines the website starts (processing_service, as job_runner runs
them), run in this process with the progress printed:

    python scripts/make_map.py --photos /path/to/DJI_mission_folder --field "60 ft"
    python scripts/make_map.py --photos part1/ part2/ --field "60 ft" --name "60 ft, June 3"
    python scripts/make_map.py --photos ... --field ... --detailed   # also the OpenDroneMap map
    python scripts/make_map.py --survey <id>                         # a flight made earlier, again
    python scripts/make_map.py --list                                # the flights
    python scripts/make_map.py --show <id>                           # one flight's map files

The photos are read where they are, not copied: keep them in place. The
results go to the data folder (the database, data/surveys/<id>/); the end of
a run and --show print the GeoTIFF paths. The detailed map needs Docker with
the NVIDIA GPU (odm_service.detailed_maps_status says why not). make-map.sh,
next to the backend folder, runs this with the folder's Python environment.
"""

import argparse
import logging
import sys
import threading
import time
import traceback
from pathlib import Path

logging.basicConfig(level=logging.WARNING, format="  %(message)s")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import models  # noqa: E402
from app.config import settings  # noqa: E402
from app.database import SessionLocal, init_db  # noqa: E402
from app.services import gpu, odm_service, processing_service, progress, survey_service  # noqa: E402

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".tif", ".tiff"}  # what survey_service.ingest_images_from_directory reads
SOURCE_WORDS = {
    "direct_georeferencing": "quick",
    "photogrammetry_odm": "detailed",
    "photogrammetry_gpu": "detailed",
    "analysis": "analysis",
}
MAP_FORMATS = {"tif", "tiff", "laz"}
PROGRESS_EVERY_S = 15  # at most one progress line this often, unless the step changes
HEARTBEAT_S = 300  # and at least one this often, so a long step shows it is alive


class Stop(Exception):
    """A problem with what was asked: its message is all the user needs."""


def span(seconds: float) -> str:
    s = int(seconds)
    h, rest = divmod(s, 3600)
    m, s = divmod(rest, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s:02d} s"


# -- Running a job here, as job_runner._run does on its worker ------------------


def _show_progress(job_id: str, stop: threading.Event) -> None:
    """Prints the job's progress (the same numbers as the website's bar)."""
    last_line, last_step, last_at = None, None, 0.0
    while not stop.wait(5):
        db = SessionLocal()
        try:
            job = db.get(models.ProcessingJob, job_id)
            if job is None:
                return
            step = job.current_step
            p = processing_service.job_progress(job) or {}
        finally:
            db.close()
        label = processing_service.STEP_LABELS.get(step or "", step or "")
        detail = p.get("detail")
        line = f"  [{p.get('percent', 0.0):5.1f} %] {label}" + (f": {detail}" if detail and detail != label else "")
        now = time.monotonic()
        changed = line != last_line and (step != last_step or now - last_at >= PROGRESS_EVERY_S)
        if changed or now - last_at >= HEARTBEAT_S:
            print(line, flush=True)
            last_line, last_step, last_at = line, step, now


def run_job(db, job: models.ProcessingJob, pipeline) -> bool:
    """Runs `pipeline` on `job` in this process. False when it failed (the job
    and, for the quick map, the flight are then marked FAILED)."""
    detailed = processing_service.is_detailed(job)
    processing_service.start(db, job)
    started = time.monotonic()
    stop = threading.Event()
    printer = threading.Thread(target=_show_progress, args=(job.id, stop), daemon=True)
    printer.start()
    try:
        with progress.tracking(job.id, job.current_step):
            pipeline(db, job)
        db.commit()
        stop.set()
        printer.join(timeout=10)
        print(f"  Done in {span(time.monotonic() - started)}.")
        return True
    except BaseException as exc:  # Ctrl+C too: the job must not stay "running"
        stop.set()
        printer.join(timeout=10)
        db.rollback()
        job = db.get(models.ProcessingJob, job.id)
        if isinstance(exc, KeyboardInterrupt):
            plain, detail = "Stopped with Ctrl+C.", None
        elif isinstance(exc, processing_service.FlightProblem):
            plain, detail = str(exc), exc.detail
        else:
            if not detailed:
                plain = processing_service.UNEXPECTED_FAILURE
            elif odm_service.has_detailed_map(job.survey):
                plain = processing_service.DETAILED_REDO_FAILURE
            else:
                plain = processing_service.DETAILED_FAILURE
            detail = f"{type(exc).__name__}: {exc}"
        if job is not None:
            processing_service.mark_failed(db, job, plain, detail)
            if processing_service.is_full_pipeline(job):
                job.survey.status = "FAILED"
            db.commit()
        print(f"\nFAILED after {span(time.monotonic() - started)}: {plain}", file=sys.stderr)
        if not isinstance(exc, Exception):
            raise  # Ctrl+C, SystemExit: stop here
        if not isinstance(exc, processing_service.FlightProblem):
            traceback.print_exc()
        elif detail:
            print(detail, file=sys.stderr)
        return False


def check_not_running(db, survey: models.Survey, force: bool) -> None:
    job = processing_service.latest_job(survey)
    if not processing_service.is_running(job):
        return
    if not force:
        raise Stop(
            f"Flight {survey.id} is marked as being processed right now. If nothing is working on it any more "
            "(an earlier make-map was killed, or the Slurm job ran out of time), add --force."
        )
    processing_service.mark_failed(db, job, "Interrupted - started again from the terminal.")
    if processing_service.is_full_pipeline(job):
        survey.status = "FAILED"
    db.commit()


# -- What can be asked ----------------------------------------------------------


def new_flight(db, folders: list[str], field_name: str, name: str | None, crop: str) -> models.Survey:
    """Registers the photos in `folders` (in place) as a new flight of the field."""
    dirs = [Path(f).expanduser().resolve() for f in folders]
    missing = [str(d) for d in dirs if not d.is_dir()]
    if missing:
        raise Stop("Not a folder: " + ", ".join(missing))
    files = sorted(p for d in dirs for p in d.rglob("*") if p.suffix.lower() in PHOTO_SUFFIXES)
    if not files:
        raise Stop("No JPG or TIFF photos in " + ", ".join(str(d) for d in dirs))

    # the same photos made a flight already: work on that one, not on a copy
    sample = [str(p) for p in files[:200]]
    known = [sid for (sid,) in db.query(models.SurveyImage.survey_id)
             .filter(models.SurveyImage.file_path.in_(sample)).distinct()]
    if known:
        raise Stop(f"These photos are already flight {', '.join(known)}. "
                   f"To make its map again: --survey {known[0]}  (its files: --show {known[0]})")

    farm = db.query(models.Farm).first()
    if farm is None:
        farm = models.Farm(name="My Farm")
        db.add(farm)
        db.flush()
    field = db.query(models.Field).filter_by(name=field_name).first()
    if field is None:
        field = models.Field(farm_id=farm.id, name=field_name, crop_type=crop)
        db.add(field)
        db.flush()
        print(f"New field: {field_name}")
    survey = models.Survey(field_id=field.id, name=name or dirs[0].name, status="UPLOADING")
    db.add(survey)
    db.flush()
    processing_service.create_job(db, survey)  # the website's steps

    print(f"Reading {len(files):,} photos (where and when each one was taken)...", flush=True)
    started = time.monotonic()
    for d in dirs:
        survey_service.ingest_images_from_directory(db, survey, d)
    db.commit()
    db.refresh(survey)
    located = sum(1 for img in survey.images if img.lat is not None)
    print(f"  {survey.image_count:,} files, {survey.frame_count:,} photos, {located:,} with a GPS position "
          f"({span(time.monotonic() - started)})")
    print(f"Flight {survey.id}: {field.name} / {survey.name}")
    if not located:
        job = processing_service.latest_job(survey)
        processing_service.mark_failed(db, job, "None of these photos has a GPS position.")
        survey.status = "FAILED"
        db.commit()
        raise Stop("None of these photos has a GPS position, so they cannot be placed on a map. "
                   "Use the original files from the drone's memory card.")
    return survey


def make_quick_map(db, survey: models.Survey) -> bool:
    job = processing_service.latest_job(survey)
    if not (job is not None and job.status in ("PENDING", "UPLOADING") and processing_service.is_full_pipeline(job)):
        job = processing_service.create_job(db, survey)
        db.commit()
    print("Making the quick map and checking crop health...", flush=True)
    return run_job(db, job, processing_service.run_full_pipeline)


def make_detailed_map(db, survey: models.Survey) -> bool | None:
    """True: made. False: it failed. None: this machine cannot make one."""
    on, why = odm_service.detailed_maps_status(wait=True)
    if not on:
        print(f"\nNo detailed map on this machine: {why}.\n"
              "  It needs Docker with access to the NVIDIA GPU (OpenDroneMap runs in Docker).")
        return None
    job = processing_service.create_job(db, survey, processing_service.DETAILED_STEPS)
    db.commit()
    print(f"Making the detailed map (OpenDroneMap; an hour or more, stops after {settings.odm_timeout_hours:g} h)."
          f"\n  Its log: {odm_service.project_dir(survey.id).parent}/odm*/agrotwin_odm.log", flush=True)
    return run_job(db, job, processing_service.run_detailed_pipeline)


def show_flight(db, survey: models.Survey) -> None:
    db.refresh(survey)
    print(f"\nFlight {survey.id}: {survey.field.name} / {survey.name} - {survey.status}")
    job = processing_service.latest_job(survey)
    if job is not None and job.status == "FAILED" and job.error_message:
        print(f"  Last job failed: {job.error_message}")
    results = sorted(survey.analysis_results, key=lambda r: r.created_at)
    if results:
        r = results[-1]
        print(f"  Crop health: {r.healthy_area_percent:.1f} % healthy, {r.attention_area_percent:.1f} % needs "
              f"attention, {r.problem_area_percent:.1f} % problem ({r.method})")
    files = sorted((a for a in survey.assets if (a.format or "").lower() in MAP_FORMATS),
                   key=lambda a: (SOURCE_WORDS.get(a.source, a.source), a.asset_type))
    if files:
        print("  Map files:")
        for a in files:
            print(f"    {a.asset_type:<16} {SOURCE_WORDS.get(a.source, a.source):<9} {a.path}")
    else:
        print("  No map files yet.")


def list_flights(db) -> None:
    surveys = db.query(models.Survey).order_by(models.Survey.created_at).all()
    if not surveys:
        print("No flights yet. Make one with --photos <folder> --field <name>.")
        return
    for s in surveys:
        print(f"{s.id}  {s.status:<10} {s.image_count:>6} files  {s.field.name} / {s.name}")
    print("\nOne flight's results and map files: --show <id>")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Make a flight's map in the terminal, without the website.",
        epilog="example: ./make-map.sh --photos /work/me/DJI_202606031442_013 --field \"60 ft\"",
    )
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--photos", nargs="+", metavar="FOLDER",
                      help="the flight's photo folder(s) - a battery swap splits one flight into several. "
                           "Read where they are, not copied")
    what.add_argument("--survey", metavar="ID", help="a flight made earlier: make its map again "
                                                     "(with --detailed: only its detailed map, if the quick one is done)")
    what.add_argument("--list", action="store_true", help="list the flights")
    what.add_argument("--show", metavar="ID", help="one flight's results and map files")
    ap.add_argument("--field", help="the field's name (needed with --photos; a field of that name is reused)")
    ap.add_argument("--name", help="the flight's name (default: the first photo folder's name)")
    ap.add_argument("--crop", default="soybean", help="the crop, for a new field (default: soybean)")
    ap.add_argument("--detailed", action="store_true",
                    help="also make the detailed map (OpenDroneMap: needs Docker with the NVIDIA GPU)")
    ap.add_argument("--force", action="store_true",
                    help="with --survey: carry on although the flight is marked as being processed")
    ap.add_argument("--verbose", action="store_true", help="also print the services' log messages")
    args = ap.parse_args()
    if args.photos and not args.field:
        ap.error("--field is needed with --photos")
    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)

    init_db()
    db = SessionLocal()
    try:
        if args.list:
            list_flights(db)
            return 0
        if args.show:
            survey = db.get(models.Survey, args.show)
            if survey is None:
                raise Stop(f"No flight {args.show} (see --list)")
            show_flight(db, survey)
            return 0

        torch = gpu.cuda_torch()
        print(f"Data folder: {settings.data_dir}")
        print(f"GPU: {torch.cuda.get_device_name(0)}" if torch else
              "GPU: none found - running on the processor (much slower). On a cluster, start a job with a GPU.")

        if args.photos:
            survey = new_flight(db, args.photos, args.field, args.name, args.crop)
            quick = True
        else:
            survey = db.get(models.Survey, args.survey)
            if survey is None:
                raise Stop(f"No flight {args.survey} (see --list)")
            check_not_running(db, survey, args.force)
            quick = not (args.detailed and survey.status == "COMPLETED")

        if quick and not make_quick_map(db, survey):
            show_flight(db, survey)
            return 1
        code = 0
        if args.detailed:
            made = make_detailed_map(db, survey)
            code = 0 if made else (3 if made is None else 1)
        show_flight(db, survey)
        return code
    except Stop as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped (Ctrl+C).", file=sys.stderr)
        return 130
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
