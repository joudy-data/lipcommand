"""Record your own samples with the webcam. Only lip points are saved.

    uv run python record.py افتح أغلق التالي السابق نعم لا --takes 8

For every take: look at the camera, press SPACE, say the command silently.
Keys: SPACE record, R redo the last take, Q quit. The video is never saved.
"""

import argparse
import time

import cv2
import numpy as np

from lipcmd import db
from lipcmd.api.app import load_tracker
from lipcmd.config import load_config
from lipcmd.errors import DuplicateName, NoFace

WINDOW = "LipCommand recorder (SPACE record, R redo, Q quit)"


def capture(camera: cv2.VideoCapture, seconds: float) -> tuple[list, float]:
    """Frames for `seconds`, with the real frame rate of this camera."""
    frames, started = [], time.perf_counter()
    while time.perf_counter() - started < seconds:
        ok, frame = camera.read()
        if not ok:
            raise SystemExit("The camera stopped. Is another app using it?")
        frames.append(frame)
        show(frame, "REC", (0, 0, 255))
    return frames, len(frames) / (time.perf_counter() - started)


def show(frame: np.ndarray, text: str, colour=(0, 200, 0)) -> int:
    view = cv2.flip(frame, 1)  # a mirror feels natural
    cv2.putText(view, text, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, 2)
    cv2.imshow(WINDOW, view)
    return cv2.waitKey(1) & 0xFF


def command_id(conn, name: str) -> int:
    try:
        return db.create_command(conn, name)["id"]
    except DuplicateName:
        return next(r["id"] for r in db.list_commands(conn) if r["name"] == name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("commands", nargs="+", help="the words, in any language")
    parser.add_argument("--takes", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=1.6)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    config = load_config()
    db.init_db(config.service.db_path)
    tracker = load_tracker(config)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(
            "No camera. On macOS allow the Terminal app under "
            "System Settings > Privacy & Security > Camera."
        )
    conn = db.connect(config.service.db_path)
    last_sample = None
    try:
        for name in args.commands:
            cid = command_id(conn, name)
            conn.commit()
            take = 1
            while take <= args.takes:
                # The OpenCV window cannot draw Arabic: the word is in the terminal.
                print(f"\rSay: {name}   take {take}/{args.takes}   (SPACE)", end="")
                ok, frame = camera.read()
                if not ok:
                    raise SystemExit("The camera stopped. Is another app using it?")
                key = show(frame, f"take {take}/{args.takes}: SPACE")
                if key == ord("q"):
                    return
                if key == ord("r") and last_sample:
                    db.delete_sample(conn, last_sample)
                    conn.commit()
                    last_sample, take = None, max(1, take - 1)
                    continue
                if key != ord(" "):
                    continue
                frames, fps = capture(camera, args.seconds)
                try:
                    track = tracker.track(frames, fps)
                except NoFace as exc:
                    print(f"\n  not saved: {exc}")
                    continue
                last_sample = db.add_sample(
                    conn, cid, track.points, track.face_ratio
                )
                conn.commit()
                print(
                    f"\n  saved {len(frames)} frames at {fps:.0f} fps, "
                    f"face in {track.face_ratio:.0%}"
                )
                take += 1
        print("\nDone. Train with: uv run python evaluate.py")
    finally:
        conn.close()
        camera.release()
        cv2.destroyAllWindows()
        tracker.close()


if __name__ == "__main__":
    main()
