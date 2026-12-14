# AgroTwin backend only: making maps in the terminal

This folder makes a drone flight's maps on a machine that has only a terminal, such as the TnTech HPC cluster. It doesn't include the website.

It's a copy of AgroTwin's backend code, taken from the AgroTwin project at commit `dfa8e63` (2026-12-09). It isn't connected to that project: changes here don't affect the project, and changes there don't come here.

## What it makes

For each flight:

- the **orthomosaic** (the quick map, as a GeoTIFF);
- the **crop-health maps** NDVI, NDRE and GNDVI, for multispectral flights such as the DJI Mavic 3M;
- the **crop-health check**: the percentage healthy, needing attention and with problems, plus a vegetation mask.

The **detailed map** (OpenDroneMap) needs Docker with the NVIDIA GPU. The TnTech cluster has no Docker, so there you get the quick map only. On a machine with Docker, `--detailed` makes the detailed map as well, plus surface and ground height maps (`orthomosaic_odm.tif`, `dsm_odm.tif`, `dtm_odm.tif`).

## What's in this folder

| File or folder | What it is |
|---|---|
| `setup.sh` | Run once: makes the Python environment in `.venv/` |
| `make-map.sh` | Makes a flight's maps and lists the results |
| `CLAUDE.md` | Background for Claude Code. It reads this file by itself when started in this folder |
| `backend/` | AgroTwin's backend code. `backend/scripts/make_map.py` is the map command |
| `data/` | Made on first use: the database (`data/agrotwin.db`) and the maps (`data/surveys/<flight id>/`) |
| `.venv/`, `.cache/`, `.tools/` | Made by `setup.sh`: the Python environment and its downloads, about 10 GB |

Nothing is installed outside this folder, and nothing needs sudo.

## All commands

Run them from inside this folder. The steps below explain each one.

**Paths with spaces need double quotes:** `--photos "/media/.../Raw Data/120 ft/flight"`. Without them, the terminal splits the path into pieces and you get `Not a folder: …`. Tip: type `--photos ` and drag the folder into the terminal.

**Set up, once per machine:**

```bash
./setup.sh            # finds the GPU, makes .venv, installs everything
./setup.sh --cpu      # only on a machine with no NVIDIA GPU
```

**Make a map from a photo folder:**

```bash
./make-map.sh --photos "/path/to/flight folder" --field "Field name"
./make-map.sh --photos "/path/folder1" "/path/folder2" --field "Field name"   # a flight split by a battery swap
```

Add any of these to the end:

| Add | What it does |
|---|---|
| `--detailed` | also makes the detailed map. Needs Docker, so it works on a PC with Docker but not on the cluster |
| `--name "June 3 120ft"` | names the flight (default: the first folder's name) |
| `--crop corn` | the crop, for a new field (default: soybean) |
| `--verbose` | prints more detail while it runs |

**Work with flights you already made:**

```bash
./make-map.sh --list                        # all flights and their ids
./make-map.sh --show <id>                   # crop-health numbers + full paths of the map files
./make-map.sh --survey <id>                 # make the quick map again
./make-map.sh --survey <id> --detailed      # add the detailed map, or carry on after a stop
./make-map.sh --survey <id> --force         # it says the flight is being processed, but nothing is running
./make-map.sh --help                        # every option
```

**Settings for one run** (put them in front of the command):

```bash
AGROTWIN_ODM_MIN_PHOTOS=5 ./make-map.sh --survey <id> --detailed       # detailed map with fewer than 20 colour photos
AGROTWIN_ODM_TIMEOUT_HOURS=24 ./make-map.sh --survey <id> --detailed   # let the detailed map run longer than 12 h
```

**Look at a map on your own Linux PC:**

```bash
xdg-open data/surveys/<id>/outputs/orthomosaic_quick.tif
```

QGIS is best for the `.tif` maps, because it shows them in the right place on the earth.

**Make a small test folder** (the first 30 shots of a flight, each with its band files):

```bash
cd "<folder that holds the flight>"
mkdir test30
ls <flight folder> | grep '_D\.JPG$' | head -30 | sed 's/_D\.JPG$//' | while read p; do cp <flight folder>/"$p"_* test30/; done
```

**On the cluster:**

```bash
# copy to the cluster (run on your PC)
scp -r backend-only <you>@<cluster address>:<your folder on /work>/
scp -r "<flight folder>" <you>@<cluster address>:<your folder on /work>/photos/

# get a GPU, from a normal terminal
srun -p gpu-interactive --gres=gpu:1 -c 16 --mem=64G -t 4:00:00 --pty bash

# get a GPU, from the VS Code terminal opened by Open OnDemand
bash -c 'for v in $(compgen -e SLURM_); do unset "$v"; done; exec srun -p gpu-interactive --gres=gpu:1 -c 16 --mem=64G -t 4:00:00 --pty bash'

# then the same as anywhere else
cd <your folder on /work>/backend-only
./setup.sh
./make-map.sh --photos <your folder on /work>/photos/<flight folder> --field "Ditty Road"

# copy a result back (run on your PC)
scp <you>@<cluster address>:<path printed by --show> .

# flights longer than 4 hours: a batch job (map-job.sh, see "Big flights" below)
sbatch map-job.sh                     # start it; you can log out
squeue -u $USER                       # is it running?
tail -f make-map-<job number>.log     # watch it
```

**The API, for Postman** (section 6 has the details):

```bash
cd backend
../.venv/bin/python -m scripts.create_user --email you@example.com --role admin --password 'choose-a-password'   # once
../.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then sign in with `POST http://localhost:8000/api/auth/login`, and send the token as `Authorization: Bearer <token>`.

**Stopping:** Ctrl+C stops a run at any time. `./make-map.sh --survey <id> --detailed` carries on from where it stopped.

## 1. Put the folder and the photos on the machine

Put both in your own folder on `/work`, not in your home folder. Home has only 50 GB, and one big flight can take more than that.

From your own PC (replace the parts in `<>`):

```bash
scp -r backend-only <you>@<cluster address>:<your folder on /work>/
scp -r DJI_202606031442_013_DittyRoadSoybeanfield <you>@<cluster address>:<your folder on /work>/photos/
```

Or, in VS Code connected to the cluster, drag the folders from your PC into the Explorer.

## 2. Start a job with a GPU

On a cluster, the GPU is only visible inside a job that asks for one.

**From a login-node terminal** (Open OnDemand: Clusters → Shell Access):

```bash
srun -p gpu-interactive --gres=gpu:1 -c 16 --mem=64G -t 4:00:00 --pty bash
```

**From a terminal that's already inside a job**, such as VS Code started by Open OnDemand: a plain `srun` there fails with "Unable to create step … Invalid generic resource". Clear that job's settings first:

```bash
bash -c 'for v in $(compgen -e SLURM_); do unset "$v"; done; exec srun -p gpu-interactive --gres=gpu:1 -c 16 --mem=64G -t 4:00:00 --pty bash'
```

Check with `nvidia-smi`: it should list an A100.

## 3. Set up, once

```bash
cd <your folder on /work>/backend-only
./setup.sh
```

It finds the GPU and installs the PyTorch build its driver runs, then the backend's packages.
- **No Python 3.11 to 3.13 on the machine?** Rocky Linux 8's own is 3.6, so `setup.sh` gets one with uv, into `.tools/`.
- **When it's done** it prints `Ready.`

## 4. Make a flight's maps

```bash
./make-map.sh --photos <your folder on /work>/photos/DJI_202606031442_013_DittyRoadSoybeanfield --field "Ditty Road"
```

- **`--photos`:** the flight's photo folder. A battery swap splits one flight into several folders; give them all: `--photos folder1 folder2`.
- **`--field`:** the field's name. A field with that name is reused.
- **`--name`:** the flight's name. By default it's the first folder's name.

It prints its progress every few seconds, then the results:

```text
Flight 3f2a9c1d7e44: Ditty Road / DJI_202606031442_013_DittyRoadSoybeanfield - COMPLETED
  Crop health: 81.6 % healthy, 15.3 % needs attention, 3.0 % problem (ndvi_map)
  Map files:
    ndvi             quick     /work/.../backend-only/data/surveys/3f2a9c1d7e44/...tif
    orthomosaic      quick     /work/.../backend-only/data/surveys/3f2a9c1d7e44/...tif
```

The photos are read where they are, not copied. Keep them in place until the map is done, and longer if you may want to remake it.

## 5. Find and copy the results

```bash
./make-map.sh --list           # all flights, with their ids
./make-map.sh --show <id>      # one flight's crop-health numbers and map files
```

Copy a map to your PC (run this on your PC), then open it in QGIS or any GIS program:

```bash
scp <you>@<cluster address>:<path printed by --show> .
```

## 6. See the results through the API (Postman)

The backend's API is included. It's for **viewing and checking** results: fields, flights, progress, crop-health numbers and map pictures. Make the maps with `make-map.sh`. The API has no request that starts a map from a folder on the cluster; through the API, every photo would have to be uploaded one by one.

**1. Create an account, once:**

```bash
cd <your folder on /work>/backend-only/backend
../.venv/bin/python -m scripts.create_user --email you@example.com --role admin --password 'choose-a-password'
```

Use `--role admin`: flights made with `make-map.sh` have no farmer as owner, so only admins and staff can see them.

**2. Start the API in its own terminal** (in VS Code, the "+" in the terminal panel):

```bash
cd <your folder on /work>/backend-only/backend
../.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- **When it's ready**, it prints `Application startup complete`.
- **Keep the terminal open.** The API stops when you close it or the job ends.
- **It doesn't need a GPU** for viewing results.
- **You can keep making maps:** `make-map.sh` can run in another terminal at the same time.

**3. Reach it.** Use one of these:

| From | How |
|---|---|
| VS Code on the cluster | Install the **Postman** extension (or **Thunder Client** or **REST Client** if Postman isn't listed). They run on the cluster too, so use `http://localhost:8000` directly |
| VS Code, in the browser | In the **PORTS** tab, forward port 8000 and open `/docs`. That's the API's own test page |
| Postman on your own PC | Type `hostname` in the API's terminal (for example `gpunode010`). On your PC, run `ssh -N -L 8000:<that name>:8000 <you>@<cluster address>` and keep it open. Then use `http://localhost:8000` in the Postman desktop app |

**4. Sign in and use the token:**

- `POST http://localhost:8000/api/auth/login` with Body → raw → JSON:
  ```json
  {"email": "you@example.com", "password": "choose-a-password"}
  ```
- Copy the `token` from the answer. In each request, or once on the whole collection, set Authorization → **Bearer Token** and paste it.
- **To get every request at once in Postman:** Import → paste the URL `http://localhost:8000/openapi.json`.

**5. Useful requests.** Flight ids also come from `./make-map.sh --list`.

| Request | What you get |
|---|---|
| `GET /api/fields` | The fields |
| `GET /api/fields/{field_id}/surveys` | A field's flights |
| `GET /api/surveys/{id}` | One flight |
| `GET /api/surveys/{id}/job` | Its processing progress |
| `GET /api/analysis/{id}` | The crop-health result: healthy, attention and problem percentages |
| `GET /api/surveys/{id}/assets` | Its map files, with their ids |
| `GET /api/surveys/{id}/assets/{asset_id}/preview` | **A picture of the map** (orthomosaic, NDVI and so on) as a PNG. Postman shows the image |

If a request answers **403** about the data agreement, accept it once: `GET /api/auth/agreement`, then `POST /api/auth/agreement` with `{"version": "<the version you got>"}`.

## Big flights: a batch job (up to 7 days)

An interactive job ends after 4 hours, and the map stops with it. For a big flight, put the command in a file, for example `map-job.sh`:

```bash
#!/bin/bash
#SBATCH -p gpu-warp
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o make-map-%j.log
cd <your folder on /work>/backend-only
./make-map.sh --photos <your folder on /work>/photos/<flight folder> --field "Ditty Road"
```

Then:
- **Start it:** `sbatch map-job.sh`. You can log out after this.
- **Watch it:** `tail -f make-map-<job number>.log`.
- **Check the queue:** `squeue -u $USER`.

## When something goes wrong

| Message | What to do |
|---|---|
| `GPU: none found` | The job has no GPU. Start one as in step 2. Without a GPU it still works, much more slowly |
| `These photos are already flight …` | That flight exists. `--show <id>` shows its files; `--survey <id>` makes its map again |
| `… is marked as being processed right now` | An earlier run was stopped, for example when the job ran out of time. Use `./make-map.sh --survey <id> --force` |
| `None of these photos has a GPS position` | Use the original files from the drone's memory card. Copies from phones or chat apps often lose the GPS |
| `Not a folder: …` with the path cut into pieces | The path has spaces. Put it in double quotes |
| `No map files yet.` after `COMPLETED` | The folder has fewer than 3 shots, so no map could be made. Use a folder with more photos. The crop-health numbers from such a run mean nothing |
| `… too few for a detailed map` | The detailed map needs at least 20 colour photos (`_D.JPG`). For a test: `AGROTWIN_ODM_MIN_PHOTOS=5 ./make-map.sh --survey <id> --detailed` |
| The GPU shows 0 % during the detailed map | Normal. OpenDroneMap uses the GPU only to find features in the photos and for the depth maps; every other step runs on the CPU |
| `setup.sh`: `Operation not permitted: 'lib' -> …/.venv/lib64` | The folder is on a USB or exFAT drive, which can't hold the links a Python environment needs. Delete `.venv`, copy the folder to your home folder (`cp -r backend-only ~/`) and run `./setup.sh` there. The photos can stay on the USB drive |
| `FAILED …` followed by a long error | Send the whole message to whoever maintains AgroTwin |

**Other things to know:**
- **Run one `make-map.sh` at a time.** The database is a single file on the network disk.
- **Every option:** `./make-map.sh --help`.
