"""Gets this machine ready for detailed maps: OpenDroneMap in Docker, on the
NVIDIA GPU. setup.ps1 and setup.sh run it; by hand (from backend/):

    python -m scripts.odm_ready          check, and download the ODM image once (about 9 GB)
    python -m scripts.odm_ready --check  only check

It checks exactly what the API checks before it switches detailed maps on
(odm_service.docker_gpu_check): Docker runs and hands the GPU to a container.

Exit 0: ready, or detailed maps switched off on purpose (AGROTWIN_ODM_ENABLED=false);
1: the ODM image could not be downloaded; 2: Docker or its GPU access is
missing - detailed maps stay off until it is there (quick maps are not affected).
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import NVIDIA_GPU, settings  # noqa: E402
from app.services import odm_service  # noqa: E402

HELP_WINDOWS = """  To make detailed maps on this PC:
    1. Install Docker Desktop (https://www.docker.com/products/docker-desktop/) with the
       default WSL 2 engine, start it, and let it start when you sign in.
    2. Run .\\setup.ps1 again (or just restart AgroTwin: it checks by itself)."""
HELP_LINUX = """  To make detailed maps on this machine:
    1. Install Docker Engine (https://docs.docker.com/engine/install/) and add yourself
       to the docker group:   sudo usermod -aG docker $USER   (then log in again)
    2. Install the NVIDIA Container Toolkit
       (https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), then:
         sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
    3. Run ./setup.sh again (or just restart AgroTwin: it checks by itself)."""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="only check, do not download the ODM image")
    args = ap.parse_args()

    if settings.odm_enabled is False:
        print("[INFO] Detailed maps are switched off here (AGROTWIN_ODM_ENABLED=false).")
        return 0
    if not NVIDIA_GPU:
        print("[INFO] No NVIDIA GPU here: detailed maps stay off (hours per flight on the CPU).")
        return 2

    on, why = odm_service.docker_gpu_check()
    if not on:
        print(f"[WARN] Detailed maps are off: {why}.")
        print(HELP_WINDOWS if sys.platform == "win32" else HELP_LINUX)
        return 2
    print(f"[OK] Detailed maps: {why}")

    image = settings.odm_image
    docker = shutil.which("docker") or "docker"
    if subprocess.run([docker, "image", "inspect", image], capture_output=True).returncode == 0:
        print(f"[OK] {image} is downloaded")
        return 0
    if args.check:
        print(f"[INFO] {image} is not downloaded yet: the first detailed map downloads it (about 9 GB).")
        return 0
    print(f"== Downloading {image} (about 9 GB, once; the first detailed map would do it otherwise) ==")
    if subprocess.run([docker, "pull", image]).returncode != 0:
        print(f"[WARN] Could not download {image}; the first detailed map will try again.")
        return 1
    print(f"[OK] {image} is downloaded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
