"""Read a short clip into frames. The file is deleted as soon as it is read."""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lipcmd.errors import ClipTooLarge, ClipTooLong, NotAVideo

CHUNK = 1024 * 1024


@dataclass
class Clip:
    frames: list[np.ndarray]  # BGR images, as OpenCV reads them
    fps: float

    @property
    def seconds(self) -> float:
        return len(self.frames) / self.fps


def read_clip(path: Path, max_seconds: float) -> Clip:
    """All frames of a video file, or NotAVideo / ClipTooLong."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise NotAVideo("The file is not a video we can read.")
    frames, last_ms = [], 0.0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
            last_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            if last_ms / 1000 > max_seconds:
                raise ClipTooLong(f"The clip is longer than {max_seconds} s.")
    finally:
        capture.release()
    if not frames:
        raise NotAVideo("The file is not a video we can read.")
    # Browser recordings often carry no reliable frame rate: measure it from
    # the time stamp of the last frame.
    fps = (len(frames) - 1) / (last_ms / 1000) if last_ms > 0 else 0.0
    if not 5 <= fps <= 120:
        fps = 30.0
    return Clip(frames, fps)


def read_upload(stream, suffix: str, max_bytes: int, max_seconds: float) -> Clip:
    """Copy an upload to a temporary file in pieces, read it, delete it."""
    handle, name = tempfile.mkstemp(suffix=suffix)
    try:
        written = 0
        with os.fdopen(handle, "wb") as out:
            while chunk := stream.read(CHUNK):
                written += len(chunk)
                if written > max_bytes:
                    raise ClipTooLarge(f"The clip is larger than {max_bytes} bytes.")
                out.write(chunk)
        return read_clip(Path(name), max_seconds)
    finally:
        # Privacy: the video never stays on disk, only the lip points do.
        os.unlink(name)
