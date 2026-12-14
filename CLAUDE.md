# backend-only: notes for Claude

This is a separate copy of the AgroTwin backend. It makes drone-flight maps on a terminal-only machine, the TnTech HPC cluster, without the website. `README.md` is the user's step-by-step guide; keep it in step with any change here.

## What this folder is

- **Origin:** a copy of `backend/` from the AgroTwin project (`argoTwinv2`), commit `dfa8e63`, 2026-12-09. It has no git link to that project.
- **The project stays untouched.** Make every change in this folder only. The user asked for this explicitly.
- **Layout:**
  - `backend/` holds AgroTwin's backend (`app/`, `scripts/`, `requirements.txt`, `requirements-gpu.txt`).
  - `backend/scripts/make_map.py` is new and exists only here.
  - `setup.sh` builds `.venv/` with CUDA PyTorch for the GPU it sees, then `backend/requirements.txt`. No sudo. Downloads go to `.cache/`; a Python fetched by uv goes to `.tools/`. Use `--cpu` for a machine without a GPU.
  - `make-map.sh` adds the NVIDIA libraries inside `.venv` to `LD_LIBRARY_PATH`, sets `GDAL_NUM_THREADS` to `nproc`, and runs `make_map.py`.
- **Data:** `data/` (database `data/agrotwin.db`, maps in `data/surveys/<id>/`). `app/config.py` puts data next to `backend/`, or at `AGROTWIN_DATA_DIR`.

## How make_map.py works

It runs the website's pipelines in its own process, as `job_runner._run` does:

1. **Registers the photos in place** with `survey_service.ingest_images_from_directory`, under a new field or one reused by name. It refuses photos that are already a flight.
2. **Makes the quick map** with `processing_service.run_full_pipeline`, the same function the website's processing calls: orthomosaic, NDVI, NDRE and GNDVI, tiles, ground targets, crop-health analysis.
3. **With `--detailed`, makes the detailed map** with `run_detailed_pipeline` (OpenDroneMap). It checks `odm_service.detailed_maps_status` first, which needs Docker with the NVIDIA GPU.
4. **Prints progress** from `processing_service.job_progress` (a thread polls it). Failures and Ctrl+C mark the job FAILED, as the website would show it.

Unlike the website, it doesn't queue the detailed map by itself, doesn't look up weather, soil or satellite data, and doesn't print the flight check.

**Options:** `--photos DIR... --field NAME [--name] [--crop] [--detailed]`, `--survey ID [--detailed] [--force]`, `--list`, `--show ID`, `--verbose`.

**Exit codes:** 0 OK, 1 failed, 2 a problem with what was asked, 3 a detailed map was asked for but can't be made here, 130 Ctrl+C.

**Settings** are environment variables named `AGROTWIN_*` (`app/config.py`), for example `AGROTWIN_ODM_ENABLED`, `AGROTWIN_ODM_GPUS`, `AGROTWIN_ODM_IMAGE` and `AGROTWIN_ODM_TIMEOUT_HOURS` (default 12).

**The API** is included but not started by the scripts:
- **Start it:** `cd backend && ../.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`.
- **Account:** `../.venv/bin/python -m scripts.create_user --email ... --role admin --password ...`. Flights made here have no owner, so only staff and admins see them.
- **Log in:** `POST /api/auth/login` returns `token`; send it as `Authorization: Bearer <token>`.
- **Map previews:** `GET /api/surveys/{id}/assets/{asset_id}/preview` returns a PNG of a GeoTIFF.
- **Folders:** there's no API route that registers a folder on the server. Photos only come in by upload (`POST /api/surveys/{id}/images`). That's why maps are made with `make-map.sh`.

## The machine: TnTech HPC cluster (Slurm)

- **System:** Rocky Linux 8.10, x86_64. The system `python3` is 3.6, too old. `git`, `curl` and `gcc` are present. Missing: `node`, `nvcc`, `tmux`, `screen`, and any `module` for CUDA or Apptainer.
- **GPU nodes** (`gpunode0xx`, 10 of them): 2× AMD EPYC 7713 (128 cores), about 500 GB RAM, 2× NVIDIA A100. The nodes are shared with other users.
- **Partitions:**
  - `gpu-interactive` and `any-interactive`: 4 h.
  - `gpu-warp` and `batch-warp`: 7 days.
  - `debug`, `gpu-debug` and `any-debug`: 30 min.
- **Storage:**
  - Home: 50 GB, NFS.
  - `/work`: 493 TB shared, NFS. Big data and this folder belong here.
  - The user is `mrahman55`. Their writable folder is `mrahman55/` inside `phd-mrahman55/`; `mkdir` directly in `phd-mrahman55/` gives "Permission denied".
- **No container program:** no Docker, Podman, Apptainer or Singularity. So **no detailed orthophoto here**, on either the GPU or the CPU. Installing OpenDroneMap without a container isn't practical (it's built for Ubuntu, and there's no root).
- **Internet** works from the GPU node (PyPI, download.pytorch.org, Docker Hub, nodejs.org).
- **VS Code from Open OnDemand runs inside a Slurm job.** One seen: `any-interactive`, 12 CPUs, 32 GB, 1 h, no GPU.
  - Inside it, `nvidia-smi` says "No devices were found".
  - A plain `srun --gres=gpu:1 ...` fails with "Unable to create step for job …: Invalid generic resource (gres) specification".
  - Fixes: start the VS Code session with `gpu-interactive` and 1 GPU; or use Open OnDemand's Clusters → Shell Access; or run
    `bash -c 'for v in $(compgen -e SLURM_); do unset "$v"; done; exec srun -p gpu-interactive --gres=gpu:1 -c 16 --mem=64G -t 4:00:00 --pty bash'`.
- **The database is one SQLite file (WAL) on NFS:** run one `make-map.sh` at a time.

## Status and open points

- **Not run anywhere yet.** `setup.sh`, `make-map.sh` and `make_map.py` were only checked for syntax, and their names against the code. Treat the first cluster run as the test, and fix problems here.
- **The A100's memory and driver CUDA version** haven't been seen yet; that needs `nvidia-smi` inside a GPU job.
- **Detailed orthophoto: two possible ways.**
  - The HPC staff provide Apptainer. Then `odm_service.docker_command` here would need an Apptainer version (`apptainer run --nv -B <project>:/datasets/code docker://opendronemap/odm:gpu --project-path /datasets ...`); this is untested.
  - Make detailed maps on a machine with Docker. CPU only is possible there: `AGROTWIN_ODM_ENABLED=true AGROTWIN_ODM_GPUS=false AGROTWIN_ODM_IMAGE=opendronemap/odm:latest`.
- **OpenDroneMap uses a lot of memory on big flights.**
  - Its settings are fixed in `odm_service.odm_args`: `--feature-quality high`, `--pc-quality medium`, one process per core.
  - On the user's laptop (31 GB RAM), a 629-photo, 5-band flight (3,145 files) needed about 40 GB with swap and was stopped at the 12-hour limit.
  - On another machine the same flight crashed in photo matching (exit 134), probably out of memory.
  - The same flight's quick map took about 27 min on the laptop's RTX 3050.
- **Offered, not built:** an API route `POST /api/surveys/{id}/import-folder` with `{"path": ...}`, so maps can be started from Postman.

## How the user works with Claude

- **Questions get answers in text.** Change code only when the message asks for a change ("add", "fix", "make").
- **Never install, download or test-run anything without asking first** in a separate, direct question. When asked to "write the steps", only write them.
- **The user commits and pushes.** Leave changes uncommitted, and ask before anything outward-facing.
- **This is a shared cluster.** Don't touch other users' jobs, processes or files, or anything unrelated to this folder.
- **Write in plain, simple English.** The user isn't a native English speaker. Give exact commands to copy.
