"""The detailed map: OpenDroneMap (true photogrammetry) run in Docker on a
survey's RGB photos, then imported as survey assets that the viewer, the
tiles and the analysis rank above the quick direct-georeferenced mosaics.

ODM (opendronemap/odm) writes into the survey's project folder
(surveys/<id>/odm, mounted as /datasets/code in the container):
    odm_orthophoto/odm_orthophoto.tif     true orthophoto, RGBA, native GSD
    odm_dem/dsm.tif, odm_dem/dtm.tif       surface / bare-earth models
    odm_texturing/odm_textured_model_geo.obj  textured true-3D reality mesh
    odm_georeferencing/odm_georeferenced_model.laz  dense MVS point cloud
    cameras.json, odm_report/shots.geojson  the camera solution the band
                                            orthophotos are built on

The run takes hours on CPU, so it is its own job after the quick map (see
processing_service.run_detailed_pipeline) and the farmer works with the quick
map meanwhile. A run that was interrupted resumes: ODM skips the stages
whose outputs already exist.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import struct
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from sqlalchemy.orm import Session

from app import models
from app.config import NVIDIA_GPU, settings
from app.services import progress

log = logging.getLogger(__name__)

SOURCE = "photogrammetry_odm"

# ODM's stages in order, with what a farmer would call them
STAGES = [
    ("dataset", "reading the photos"),
    ("split", "reading the photos"),
    ("merge", "reading the photos"),
    ("opensfm", "matching the photos"),
    ("openmvs", "building the 3D surface"),
    ("odm_filterpoints", "building the 3D surface"),
    ("odm_meshing", "building the 3D surface"),
    ("mvs_texturing", "colouring the surface"),
    ("odm_georeferencing", "placing it on the map"),
    ("odm_dem", "measuring the ground height"),
    ("odm_orthophoto", "drawing the map"),
    ("odm_report", "finishing"),
    ("odm_postprocess", "finishing"),
]
_STAGE_LINE = re.compile(r"Running (\w+) stage")
# what ODM prints when the photos themselves cannot make a map
_NOT_ENOUGH_OVERLAP = ("No reconstructions", "Not enough", "reconstruction.json does not exist", "too few")


class OdmUnavailable(RuntimeError):
    """Docker or the ODM image is missing on this machine."""


def project_dir(survey_id: str) -> Path:
    """The ODM run the survey's detailed map was imported from (read again by
    the band orthophotos, the point-cloud and mesh tilers)."""
    return settings.surveys_dir / survey_id / "odm"


# -- Where a run works: resume only what was cut off ---------------------------
# ODM resumes a project by skipping every stage whose outputs exist. That is
# right after an interruption (an API restart mid-run) and wrong after a run
# that ended: with --optimize-disk-space a finished run has deleted what its
# later stages read, so re-running one stopped at the dense step ("failed
# reloading image" for every photo; ODM then blames "strange values in the
# reconstruction"). RUNNING_MARK exists only while ODM runs, so it is still
# there only after an interruption: then the run resumes; otherwise it starts
# clean. Next to an imported detailed map a run works in odm-next/, so that
# map, and the files it is read from, stay whole until the new one is made.

RUNNING_MARK = ".agrotwin-odm-running"
_KEEP_ON_CLEAN = {"images", "gcp_list.txt", "agrotwin_odm.log"}


def next_dir(survey_id: str) -> Path:
    return settings.surveys_dir / survey_id / "odm-next"


def run_folder(survey: models.Survey) -> tuple[Path, bool]:
    """(folder this run's ODM works in, whether it resumes an interrupted run there)."""
    live, nxt = project_dir(survey.id), next_dir(survey.id)
    for folder in (nxt, live):
        if (folder / RUNNING_MARK).exists():
            return folder, True
    if has_detailed_map(survey):
        drop_photo_copies(live)  # left by a failed re-run in odm/ (older AgroTwin); nothing reads them
        folder = nxt
    else:
        folder = live
    clean_run_folder(folder)
    return folder, False


def clean_run_folder(folder: Path) -> None:
    """Everything ODM made goes; the photo copies, the farmer's GCP list and the log stay."""
    if not folder.exists():
        return
    for p in folder.iterdir():
        if p.name in _KEEP_ON_CLEAN:
            continue
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()


def promote_run(survey_id: str, folder: Path) -> Path:
    """A run that ODM finished in odm-next/ becomes the project: odm/ moves to
    odm-old/ (removed by drop_old_run once the new run is imported)."""
    live = project_dir(survey_id)
    if folder == live:
        return live
    old = live.with_name("odm-old")
    shutil.rmtree(old, ignore_errors=True)
    if live.exists():
        live.rename(old)
    folder.rename(live)
    return live


def drop_old_run(survey_id: str) -> None:
    shutil.rmtree(project_dir(survey_id).with_name("odm-old"), ignore_errors=True)


def has_detailed_map(survey: models.Survey) -> bool:
    return any(a.source == SOURCE and a.asset_type == "orthomosaic" for a in survey.assets)


def photos(survey: models.Survey) -> list[models.SurveyImage]:
    """The RGB photos ODM works on: GPS-tagged and still on disk. Multispectral
    bands are not given to ODM — they are mapped afterwards on its cameras."""
    return [img for img in survey.images if img.band == "RGB" and img.lat is not None and img.path.exists()]


def wants_detailed_map(survey: models.Survey) -> bool:
    return detailed_maps_on() and not has_detailed_map(survey) and len(photos(survey)) >= settings.odm_min_photos


# -- On or off -----------------------------------------------------------------
# AGROTWIN_ODM_ENABLED decides when it is set. Otherwise detailed maps switch
# on by themselves where they run on the GPU: an NVIDIA GPU here, and a running
# Docker that hands it to a container started the way docker_command starts
# ODM. A "no" is checked again every few minutes (Docker Desktop may still be
# starting after a reboot); a "yes" holds until the API restarts.

RECHECK_S = 300
GPU_PROBE_IMAGE = "ubuntu:22.04"  # small; used while the ODM image is not downloaded yet
SET_BY_ENV = "set by AGROTWIN_ODM_ENABLED"
_auto: dict = {"on": False, "why": "checking for Docker and the GPU", "at": None}
_auto_lock = threading.Lock()


def detailed_maps_on(wait: bool = True) -> bool:
    return detailed_maps_status(wait)[0]


def detailed_maps_status(wait: bool = True) -> tuple[bool, str]:
    """(on, why). wait=False never blocks (request threads, startup): a check
    that is due runs in the background and the last answer stands meanwhile."""
    if settings.odm_enabled is not None:
        return settings.odm_enabled, SET_BY_ENV
    if _check_due():
        if wait:
            _check()
        elif not _auto_lock.locked():
            threading.Thread(target=_check, name="agrotwin-odm-check", daemon=True).start()
    return _auto["on"], _auto["why"]


def _check_due() -> bool:
    at = _auto["at"]
    return at is None or (not _auto["on"] and time.monotonic() - at > RECHECK_S)


def _check() -> None:
    with _auto_lock:
        if not _check_due():
            return  # another thread has just checked
        on, why = docker_gpu_check()
        if why != _auto["why"]:
            (log.info if on else log.warning)("detailed maps %s: %s", "on" if on else "off", why)
        _auto.update(on=on, why=why, at=time.monotonic())


def docker_gpu_check() -> tuple[bool, str]:
    """Whether a container started with --gpus all sees the NVIDIA GPU."""
    if not NVIDIA_GPU:
        return False, "no NVIDIA GPU on this machine"
    docker = shutil.which("docker")
    if docker is None:
        return False, "Docker is not installed"
    try:
        info = subprocess.run([docker, "info", "--format", "{{.ServerVersion}}"], capture_output=True,
                              text=True, timeout=30)
        if info.returncode != 0:
            # on Linux the usual cause is the docker group: given (setup.sh), but
            # it counts from the next login (run.sh starts with it right away)
            if "permission denied" in (info.stderr or "").lower():
                return False, ("this user may not use Docker - add it to the docker group "
                               "(sudo usermod -aG docker $USER) and log in again")
            return False, "Docker is installed but not running - " + (
                "start Docker Desktop" if os.name == "nt" else "start it: sudo systemctl start docker")
        # the ODM image when it is here already (nothing to download), else a small one
        have_odm = subprocess.run([docker, "image", "inspect", settings.odm_image], capture_output=True,
                                  timeout=30).returncode == 0
        probe = subprocess.run([docker, "run", "--rm", "--gpus", "all", "--entrypoint", "nvidia-smi",
                                settings.odm_image if have_odm else GPU_PROBE_IMAGE, "-L"],
                               capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"Docker did not answer ({type(exc).__name__})"
    name = re.search(r"GPU \d+: (.+?) \(UUID", probe.stdout or "")
    if probe.returncode != 0 or name is None:
        # Docker's own words name the cause, e.g. "could not select device driver"
        # (no NVIDIA Container Toolkit) or "driver/library version mismatch"
        # (a driver update the running kernel module has not caught up with)
        err = probe.stderr or ""
        # Docker nests causes: the root one is on the last error line, at its end
        said = next((ln.strip() for ln in reversed(err.splitlines()) if "error" in ln.lower()), "")
        said = re.sub(r"(: unknown)+\.?$", "", said)[-160:]
        hint = ("the NVIDIA driver's parts do not match - reinstall the driver and restart" if "mismatch" in err
                else "install the NVIDIA Container Toolkit (on Windows: Docker Desktop with the WSL 2 engine)")
        return False, f"Docker cannot reach the NVIDIA GPU - {hint}" + (f" [...{said}]" if said else "")
    return True, f"Docker can use the {name.group(1)}"


def odm_args(images: list[models.SurveyImage], gcp: bool = False) -> list[str]:
    """ODM options: those of the Ditty Road run that the band orthophotos were
    validated on, with medium point-cloud quality to halve the meshing time;
    `gcp`: the project has the farmer's gcp_list.txt (targets marked in the photos)."""
    args = ["--dsm", "--dtm", "--orthophoto-resolution", "1", "--dem-resolution", "5",
            "--feature-quality", "high", "--pc-quality", "medium", "--skip-report", "--optimize-disk-space"]
    if settings.odm_gpus:
        # the GPU image finds features on the GPU (popsift, "SIFT_GPU") only for
        # plain SIFT; ODM's default, DSP-SIFT, runs on the CPU - verified with
        # ODM 3.6.2: 0 % GPU with the default, "Using GPU for extracting SIFT
        # features" with this
        args += ["--feature-type", "sift"]
    if not settings.odm_build_3d:
        args.append("--skip-3dmodel")
    # RTK-fixed positions are good to a few cm: tell ODM, or it treats them as metre-level GPS
    fixed = sum(1 for img in images if img.rtk_fix == "FIXED")
    if images and fixed >= 0.8 * len(images):
        args += ["--gps-accuracy", "0.05"]
    if gcp:
        args += ["--gcp", "/datasets/code/gcp_list.txt"]
    return args


def farmer_gcp_list(survey: models.Survey) -> Path | None:
    """An RTK gcp_list.txt the farmer uploaded (gcp_file_service): ODM uses it itself."""
    folder = settings.surveys_dir / survey.id / "gcp"
    try:
        meta = json.loads((folder / "gcp.json").read_text())
    except (OSError, ValueError):
        return None
    path = folder / "gcp_list.txt"
    return path if meta.get("format") == "odm" and meta.get("rtk") and path.exists() else None


def prepare(survey: models.Survey, project: Path | None = None) -> tuple[Path, list[models.SurveyImage]]:
    """The run's folder (run_folder; project_dir by default) with copies of
    the photos in images/, their EXIF MakerNote hidden from ODM
    (copy_for_odm); the survey's own photos are never changed."""
    project = project or project_dir(survey.id)
    images_dir = project / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    chosen = photos(survey)
    wanted = {img.filename for img in chosen}
    for stale in images_dir.iterdir():
        if stale.name not in wanted:
            stale.unlink()
    gcp_list = farmer_gcp_list(survey)
    if gcp_list:
        shutil.copy2(gcp_list, project / "gcp_list.txt")
    else:
        (project / "gcp_list.txt").unlink(missing_ok=True)
    made = 0
    for n, img in enumerate(chosen, 1):
        dst = images_dir / img.filename
        if not odm_copy_is_current(img.path, dst):
            copy_for_odm(img.path, dst)
            made += 1
        progress.report(n, len(chosen), "photos")
    log.info("odm: %d photo copies made, %d already there", made, len(chosen) - made)
    return project, chosen


def drop_photo_copies(project: Path) -> None:
    """After a successful import nothing reads ODM's photo copies again (a new
    run makes them afresh): free the disk."""
    shutil.rmtree(project / "images", ignore_errors=True)


# -- ODM's photo copies --------------------------------------------------------
# ODM reads every photo's EXIF with exifread and has it decode the camera
# maker's private block, the MakerNote, as well. The exifread in ODM 3.6.2
# fails on DJI's (IndexError on a MakerNote field that has no values), and one
# unreadable photo stops the whole run at "reading the photos". ODM needs
# nothing from that block - DJI's own values (gimbal angles, heights, lens
# calibration) are in the photo's XMP - so ODM gets copies whose MakerNote
# entry is relabelled as an unknown tag: two bytes change, every offset and
# all the image data stay as they are, and EXIF readers skip the entry. Any
# future MakerNote quirk of any camera is kept out of ODM the same way.

MAKER_NOTE_TAG = 0x927C
EXIF_IFD_TAG = 0x8769
_HEAD_BYTES = 1 << 20  # the EXIF block sits at the start of a JPEG (an APP1 segment is at most 64 KB)


def maker_note_entry(head: bytes) -> tuple[int, str, int] | None:
    """Where the MakerNote entry's tag number sits in a JPEG that starts with
    `head`: (byte position, byte order for struct, an unused tag number that
    keeps the Exif IFD sorted), or None when there is no MakerNote to hide."""
    if head[:2] != b"\xff\xd8":
        return None
    pos = 2
    while pos + 4 <= len(head):
        if head[pos] != 0xFF:
            return None
        marker = head[pos + 1]
        if marker == 0xFF:  # fill byte
            pos += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:  # markers without a length
            pos += 2
            continue
        if marker == 0xDA:  # the image data starts: no EXIF before it
            return None
        seg = pos + 4
        if marker == 0xE1 and head[seg:seg + 6] == b"Exif\x00\x00":
            return _maker_note_in_tiff(head, seg + 6)
        pos += 2 + int.from_bytes(head[pos + 2:pos + 4], "big")
    return None


def _maker_note_in_tiff(head: bytes, t: int) -> tuple[int, str, int] | None:
    order = {b"II": "<", b"MM": ">"}.get(head[t:t + 2])
    if order is None:
        return None
    try:
        u16 = lambda off: struct.unpack_from(order + "H", head, t + off)[0]  # noqa: E731
        u32 = lambda off: struct.unpack_from(order + "I", head, t + off)[0]  # noqa: E731
        if u16(2) != 42:
            return None
        ifd0 = u32(4)
        exif_ifd = next((u32(ifd0 + 2 + 12 * i + 8) for i in range(u16(ifd0)) if u16(ifd0 + 2 + 12 * i) == EXIF_IFD_TAG), None)
        if exif_ifd is None:
            return None
        tags = [u16(exif_ifd + 2 + 12 * i) for i in range(u16(exif_ifd))]
    except struct.error:  # cut short or not a TIFF block after all
        return None
    if MAKER_NOTE_TAG not in tags:
        return None
    i = tags.index(MAKER_NOTE_TAG)
    lower = tags[i - 1] if i else 0
    upper = tags[i + 1] if i + 1 < len(tags) else 0x10000
    free = [c for c in [*range(MAKER_NOTE_TAG + 1, upper), *range(MAKER_NOTE_TAG - 1, lower, -1)] if c not in tags]
    if not free:
        return None
    return t + exif_ifd + 2 + 12 * i, order, free[0]


def copy_for_odm(src: Path, dst: Path) -> None:
    """dst = a copy of the photo src with its MakerNote hidden. Written next to
    dst and moved into place, so a dst that is still a hard link to src (from
    an older AgroTwin) is replaced, never written through."""
    tmp = dst.with_name(dst.name + ".agrotwin-tmp")
    shutil.copy2(src, tmp)
    with tmp.open("r+b") as f:
        found = maker_note_entry(f.read(_HEAD_BYTES))
        if found:
            pos, order, unused = found
            f.seek(pos)
            f.write(struct.pack(order + "H", unused))
    os.replace(tmp, dst)


def odm_copy_is_current(src: Path, dst: Path) -> bool:
    """dst is already src's copy for ODM (same size, its own file, no MakerNote)."""
    if not dst.exists() or dst.stat().st_size != src.stat().st_size or os.path.samefile(src, dst):
        return False
    with dst.open("rb") as f:
        return maker_note_entry(f.read(_HEAD_BYTES)) is None


def docker_command(survey_id: str, project: Path, args: list[str]) -> list[str]:
    cmd = ["docker", "run", "--rm", "--name", f"agrotwin-odm-{survey_id}"]
    if settings.odm_gpus:
        cmd += ["--gpus", "all"]
    return cmd + ["-v", f"{project.resolve()}:/datasets/code", settings.odm_image, "--project-path", "/datasets", *args]


def run(survey: models.Survey, project: Path, args: list[str], on_stage: Callable[[int, int, str], None]) -> None:
    """Runs ODM on the project folder, reporting each stage as (number, of, words).
    Its full output goes to <project>/agrotwin_odm.log. Raises
    processing_service.FlightProblem when the photos cannot make a map."""
    from app.services.processing_service import FlightProblem

    if shutil.which("docker") is None:
        raise OdmUnavailable("Docker is not installed on this server")
    log_path = project / "agrotwin_odm.log"
    cmd = docker_command(survey.id, project, args)
    log.info("odm: %s", " ".join(cmd))
    stage_keys = [k for k, _ in STAGES]
    tail: list[str] = []
    deadline = time.monotonic() + settings.odm_timeout_hours * 3600
    # line-buffered: the log is live while ODM runs. UTF-8 with replacement:
    # ODM's output must not stop a run over one odd byte (Windows would
    # otherwise decode it in its ANSI code page)
    with log_path.open("a", encoding="utf-8", buffering=1) as out:
        out.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        (project / RUNNING_MARK).write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                encoding="utf-8", errors="replace")
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                out.write(line)
                tail = (tail + [line.rstrip()])[-40:]
                m = _STAGE_LINE.search(line)
                if m and m.group(1) in stage_keys:
                    i = stage_keys.index(m.group(1))
                    on_stage(i + 1, len(STAGES), STAGES[i][1])
                if time.monotonic() > deadline:
                    _stop(survey.id)
                    raise RuntimeError(f"ODM took longer than {settings.odm_timeout_hours} h and was stopped")
            code = proc.wait()
        finally:
            if proc.poll() is None:
                _stop(survey.id)
                proc.kill()
            _give_back(project)
            # ODM has ended, however it went: the next run starts clean (run_folder)
            (project / RUNNING_MARK).unlink(missing_ok=True)
    if code != 0:
        text = "\n".join(tail)
        if code == 125:  # docker itself failed: no image, no daemon, a bad option
            hint = (" (--gpus all: Docker cannot reach the NVIDIA GPU - install the NVIDIA Container Toolkit, "
                    "or on Windows use Docker Desktop's WSL 2 engine)") if settings.odm_gpus else ""
            raise OdmUnavailable(f"docker could not start {settings.odm_image}{hint}: {text[-500:]}")
        if any(s in text for s in _NOT_ENOUGH_OVERLAP):
            raise FlightProblem(
                "The photos do not overlap enough to build a detailed map (the quick map is still there). Next time, "
                "fly a mapping mission with 80% front and 75% side overlap — see How to fly.",
                detail=text[-1500:],
            )
        raise RuntimeError(f"ODM exited with {code}: {text[-1500:]}")
    if not (project / "odm_orthophoto" / "odm_orthophoto.tif").exists():
        raise RuntimeError("ODM finished without an orthophoto")


def _stop(survey_id: str) -> None:
    subprocess.run(["docker", "kill", f"agrotwin-odm-{survey_id}"], capture_output=True, timeout=60)


def _give_back(project: Path) -> None:
    """ODM runs as root in its container: hand its files to the server's user,
    so the app can later read, replace and delete them."""
    if os.name != "posix" or not project.exists():
        return
    uid, gid = os.getuid(), os.getgid()
    if uid == 0:
        return
    subprocess.run(["docker", "run", "--rm", "-v", f"{project.resolve()}:/p", "--entrypoint", "chown",
                    settings.odm_image, "-R", f"{uid}:{gid}", "/p"], capture_output=True, timeout=600)


# ---------------------------------------------------------------------------
# importing a finished run
# ---------------------------------------------------------------------------


def _register(db: Session, survey: models.Survey, asset_type: str, path: Path, fmt: str, bounds: dict | None):
    # replace only the same kind of file: a raster's "xyz" tile pyramid is a separate row
    for old in [a for a in survey.assets if a.asset_type == asset_type and a.source == SOURCE and (a.format or "") == fmt]:
        db.delete(old)
    db.flush()
    asset = models.SurveyAsset(
        survey_id=survey.id, asset_type=asset_type, file_path=str(path), format=fmt,
        bounds_geojson=json.dumps(bounds) if bounds else None, source=SOURCE,
    )
    db.add(asset)
    db.flush()
    log.info("odm: registered %s -> %s", asset_type, path)
    return asset


def _ground_h(dtm_path: Path, field: models.Field) -> float | None:
    """Height of the field's ground in the ODM products' own vertical datum:
    median DTM value at the field centre and boundary vertices (the same
    points the viewer samples on the global terrain, so the two heights
    describe the same ground and their difference is the lift to apply)."""
    import numpy as np
    import rasterio
    from rasterio.warp import transform

    pts = [(field.center_lon, field.center_lat)]
    if field.boundary_geojson:
        geom = json.loads(field.boundary_geojson)
        if geom.get("type") == "Polygon":
            pts += [(x, y) for x, y in geom["coordinates"][0]]
    with rasterio.open(dtm_path) as src:
        xs, ys = transform("EPSG:4326", src.crs, [p[0] for p in pts], [p[1] for p in pts])
        vals = [v[0] for v in src.sample(zip(xs, ys))]
        nodata = src.nodata
    vals = [float(v) for v in vals if np.isfinite(v) and (nodata is None or v != nodata)]
    return float(np.median(vals)) if vals else None


def import_run(db: Session, survey: models.Survey, odm: Path | None = None, *, tiles: bool = True,
               mesh: bool = True) -> None:
    """Registers a finished ODM run's orthophoto, DSM and DTM (and, with
    `mesh`, the reality mesh and point cloud tiled for the 3D view), then
    builds the map tile pyramids. The band orthophotos and GCP targets are
    processing_service.build_photogrammetry_products' job."""
    from app.services.orthomosaic_service import extract_bounds_geojson
    from app.services.tile_service import build_survey_tiles

    odm = odm or project_dir(survey.id)
    out = settings.surveys_dir / survey.id / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    rasters = {
        "orthomosaic": odm / "odm_orthophoto" / "odm_orthophoto.tif",
        "dsm": odm / "odm_dem" / "dsm.tif",
        "dtm": odm / "odm_dem" / "dtm.tif",
    }
    for asset_type, src in rasters.items():
        if not src.exists():
            log.warning("odm: missing %s", src)
            continue
        dst = out / f"{asset_type}_odm.tif"
        shutil.copy2(src, dst)
        _register(db, survey, asset_type, dst, "tif", extract_bounds_geojson(dst))

    db.commit()  # the mesh and point-cloud tiling below takes minutes: don't hold the write lock
    ground_h = _ground_h(rasters["dtm"], survey.field) if rasters["dtm"].exists() else None
    log.info("odm: ground height in ODM datum: %s", ground_h)
    mesh_ts = settings.field_files_dir / "models" / survey.id / "odm-model" / "tileset.json"
    if mesh and (odm / "odm_texturing" / "odm_textured_model_geo.obj").exists():
        from scripts.tile_mesh import build as tile_mesh

        mesh_ts = tile_mesh(survey.id, depth=3, tex_px=2048, draco=False, ground_h=ground_h)
    if mesh_ts.exists():
        _register(db, survey, "model3d", mesh_ts, "json", None)
        db.commit()
    laz = odm / "odm_georeferencing" / "odm_georeferenced_model.laz"
    if mesh and laz.exists():
        from scripts.tile_points import build as tile_points

        _register(db, survey, "pointcloud", tile_points(survey.id, 5_000_000, ground_h), "json", None)
    if laz.exists():
        _register(db, survey, "pointcloud_laz", laz, "laz", None)

    db.commit()
    db.refresh(survey)
    if tiles:
        build_survey_tiles(db, survey, ("orthomosaic", "dsm", "dtm"))
        db.commit()
