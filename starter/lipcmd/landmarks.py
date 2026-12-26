"""From video frames to 40 lip points per frame, in face coordinates."""

import contextlib
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from lipcmd.errors import NoFace

# The 478-point face mesh: outer lip ring, then inner lip ring, each starting
# at the left mouth corner and going over the top lip first.
# fmt: off
OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
         291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
         308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
# fmt: on
LIPS = OUTER + INNER
EYES = (33, 263)  # outer eye corners: our ruler and our horizon
TOP, BOTTOM = LIPS.index(13), LIPS.index(14)  # middle of the inner lips


@dataclass
class LipTrack:
    points: np.ndarray  # shape (frames, 40, 2), normalised
    found: int  # frames in which a face was found

    @property
    def face_ratio(self) -> float:
        return self.found / len(self.points)


class LipTracker(Protocol):
    name: str

    def track(self, frames: list[np.ndarray], fps: float) -> LipTrack: ...


def normalize(face: np.ndarray) -> np.ndarray:
    """478 face points -> 40 lip points, centred, levelled and scaled.

    The mouth centre becomes (0, 0), the eye line becomes horizontal and the
    distance between the eyes becomes 1: the same mouth movement gives the
    same numbers, near or far from the camera, head straight or tilted.
    """
    left, right = face[EYES[0]], face[EYES[1]]
    eye = right - left                          # the eye line
    distance = np.linalg.norm(eye)              # the ruler
    cos, sin = eye / distance
    turn = np.array([[cos, sin], [-sin, cos]])  # turns the eye line flat
    lips = face[LIPS]
    lips = lips - lips.mean(axis=0)             # mouth centre -> (0, 0)
    return (lips @ turn.T) / distance           # level, then in eye distances


def fill_gaps(points: list[np.ndarray | None], min_ratio: float) -> LipTrack:
    """Frames without a face take the nearest earlier (or first) good frame."""
    found = sum(p is not None for p in points)
    if found == 0 or found / len(points) < min_ratio:
        raise NoFace(
            f"A face was found in {found} of {len(points)} frames. Face the "
            "camera, with your mouth visible and the room well lit."
        )
    first = next(p for p in points if p is not None)
    filled, last = [], first
    for p in points:
        last = p if p is not None else last
        filled.append(last)
    return LipTrack(np.array(filled, dtype=np.float32), found)


@contextlib.contextmanager
def quiet_native_logs():
    """Silence MediaPipe's C++ start-up messages (they bypass Python logging).

    Only used while the model loads and closes: it hides all of stderr.
    """
    sys.stderr.flush()
    saved, devnull = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


class MediaPipeLipTracker:
    """MediaPipe Face Landmarker in VIDEO mode: it follows the face over time."""

    name = "mediapipe-face-landmarker"

    def __init__(self, model_path: Path, min_face_ratio: float = 0.8) -> None:
        with quiet_native_logs():
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._mp = mp
        self.min_face_ratio = min_face_ratio
        self._lock = threading.Lock()  # one landmarker, many request threads
        self._clock_ms = 0  # VIDEO mode needs ever-increasing time stamps

    def track(self, frames: list[np.ndarray], fps: float) -> LipTrack:
        points: list[np.ndarray | None] = []
        with self._lock:
            for frame in frames:
                self._clock_ms += max(1, round(1000 / fps))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                result = self._landmarker.detect_for_video(image, self._clock_ms)
                if not result.face_landmarks:
                    points.append(None)
                    continue
                height, width = frame.shape[:2]
                face = np.array(
                    [[p.x * width, p.y * height] for p in result.face_landmarks[0]]
                )
                points.append(normalize(face))
        return fill_gaps(points, self.min_face_ratio)

    def close(self) -> None:
        with quiet_native_logs():
            self._landmarker.close()


class FakeLipTracker:
    """For tests: the brightness of each frame becomes how open the mouth is.

    A test video that gets brighter and darker twice "says" a two-syllable
    word, with no camera and no model.
    """

    name = "fake"

    def __init__(self, min_face_ratio: float = 0.8) -> None:
        self.min_face_ratio = min_face_ratio
        self.calls = 0

    def track(self, frames: list[np.ndarray], fps: float) -> LipTrack:
        self.calls += 1
        angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        points = []
        for frame in frames:
            brightness = float(frame.mean()) / 255
            if brightness < 0.02:  # a black frame: no face in it
                points.append(None)
                continue
            outer = np.c_[
                0.5 * np.cos(angles), (0.1 + 0.3 * brightness) * np.sin(angles)
            ]
            inner = np.c_[0.4 * np.cos(angles), 0.25 * brightness * np.sin(angles)]
            points.append(np.vstack([outer, inner]))
        return fill_gaps(points, self.min_face_ratio)

    def close(self) -> None:
        pass
