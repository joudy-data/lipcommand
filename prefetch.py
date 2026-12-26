"""Download the MediaPipe Face Landmarker model, check it, and test it.

Run by setup_env.sh / setup_env.ps1. After this script succeeds, the service
works with no network at all.

    python prefetch.py      # face_landmarker.task, about 3.8 MB
"""

import hashlib
import os
import sys
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
URL = CONFIG["landmarks"]["model_url"]
SHA256 = CONFIG["landmarks"]["model_sha256"]
TARGET = ROOT / CONFIG["landmarks"]["model_path"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download() -> None:
    if TARGET.exists() and sha256(TARGET) == SHA256:
        print(f"1/2 {TARGET.name} is already here and its checksum matches.")
        return
    print(f"1/2 Downloading {URL}")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    tmp = TARGET.with_name(TARGET.name + ".part")
    urllib.request.urlretrieve(URL, tmp)
    # The checksum proves we got exactly the file this project was tested with.
    if sha256(tmp) != SHA256:
        tmp.unlink()
        sys.exit("The downloaded file does not match the expected checksum.")
    os.replace(tmp, TARGET)
    print(f"    saved {TARGET.relative_to(ROOT)} ({TARGET.stat().st_size} bytes)")


def test_run() -> None:
    # The starter's track() is a TODO (Step 1): with only starter/, load and close.
    code = ROOT / "solution"
    if not code.exists():
        sys.path.insert(0, str(ROOT / "starter"))
        from lipcmd.landmarks import MediaPipeLipTracker

        MediaPipeLipTracker(TARGET).close()
        print("2/2 Model loads (you will run it yourself in Step 1)")
        return
    sys.path.insert(0, str(code))
    import numpy as np

    from lipcmd.errors import NoFace
    from lipcmd.landmarks import MediaPipeLipTracker

    tracker = MediaPipeLipTracker(TARGET)
    # No face in a grey image: the model must load, run and find nothing.
    grey = [np.full((240, 320, 3), 128, dtype=np.uint8)] * 3
    try:
        tracker.track(grey, fps=30)
        sys.exit("The model found a face in a grey image: something is wrong.")
    except NoFace:
        print("2/2 Model loads and runs: no face in a grey image, as expected")
    finally:
        tracker.close()


if __name__ == "__main__":
    download()
    test_run()
    print("Setup complete. The model runs on the CPU (no GPU needed).")
