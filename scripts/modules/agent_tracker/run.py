# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Track one video, whose job is in the folder given: ``python -m agent_tracker.run <folder>``.

Leaves ``points.npz`` there (``world`` (F, 33, 3) metres about the hips, x right, y down, z away
from the camera, not-a-number in frames without the person; ``image`` (F, 33, 2), 0 to 1 across
and down; ``visibility`` (F, 33), 0 to 1; ``fps``; ``size``) and ``tracked.jpg``, eight or nine frames of the
video with the skeleton drawn on them, to see at a glance whether it followed the right person.
"""

from __future__ import annotations

# The tracker's packages are in a folder of their own, which only a computer it is set up on has.
# pyright: reportMissingImports=false, reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agent_generator import jobs

from . import places
from .setup import TRACKER

#: Frames a second that are looked at: every second one of a 120 frames a second video, and so on.
_MOST_FPS = 60.0
#: Frames of one video, about eleven minutes at 30 a second.
_MOST_FRAMES = 20_000
#: The skeleton, as pairs of the points.
_BONES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26),
          (26, 28), (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32), (0, 7), (0, 8), (15, 19), (16, 20))
#: Whom to follow when several people are in the video.
WHO = ("MAIN", "LEFT", "MIDDLE", "RIGHT")


def _load() -> tuple[Any, Any, Any, Any]:
    """NumPy, OpenCV, MediaPipe and its vision tasks, from the tracker's folder."""
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("MPLCONFIGDIR", str(places.home() / "matplotlib"))
    sys.path.insert(0, str(places.packages()))
    import cv2
    import mediapipe
    import numpy
    from mediapipe.tasks.python import vision

    return numpy, cv2, mediapipe, vision


def _tracker(vision: Any, quality: str, *, video: bool = True) -> Any:
    from mediapipe.tasks.python import BaseOptions

    # The file is read here: MediaPipe opens no path with letters outside ASCII on Windows.
    base = BaseOptions(model_asset_buffer=TRACKER.model(quality).read_bytes())
    mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=base, running_mode=mode))


def _open(cv2: Any, path: Path) -> Any:
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise RuntimeError(f"{path.name} could not be opened as a video")
    return video


def _person(np: Any, found: Any) -> tuple[Any, Any, Any] | None:
    """The first person of a result: ``world``, ``image`` and ``visibility``."""
    if not found.pose_landmarks:
        return None
    world, image = found.pose_world_landmarks[0], found.pose_landmarks[0]
    return (np.array([(p.x, p.y, p.z) for p in world], np.float32), np.array([(p.x, p.y) for p in image], np.float32),
            np.array([min(p.visibility, p.presence) for p in image], np.float32))


def _looking(scout: Any, picture: Any) -> Callable[[Any], Any]:
    """What ``_everybody`` looks with: the tracker's answer for a part of a frame."""
    def look(part: Any) -> Any:
        return scout.detect(picture(part))
    return look


def _everybody(np: Any, look: Any, frame: Any) -> list[tuple[Any, float]]:
    """
    Everybody in ``frame``: where the 33 points are, in pixels, and how tall each is. MediaPipe tells
    people side by side apart badly, so it is shown the picture in upright strips, one person in each.
    """
    height, width = frame.shape[:2]
    found: list[tuple[float, Any, float]] = []
    for share in (0.0, 0.8, 0.4):  # the whole picture, then strips as wide as this part of its height
        wide = min(width, max(32, round(share * height))) if share else width
        count = 1 + math.ceil((width - wide) / max(1.0, 0.4 * wide))
        for left in sorted({round(k * (width - wide) / max(1, count - 1)) for k in range(count)}):
            person = _person(np, look(np.ascontiguousarray(frame[:, left:left + wide])))
            if person is None:
                continue
            _, image, seen = person
            points = image * (wide, height) + (left, 0)
            body = points[[11, 12, 23, 24], 0]
            # Cut in half by the strip's edge, a body is made up.
            if share and (body.min() < left + 0.08 * wide or body.max() > left + 0.92 * wide) and wide < width:
                continue
            tall = float(np.linalg.norm(np.ptp(points, axis=0)))
            if float(seen[[11, 12, 23, 24]].mean()) > 0.6 and tall > 0.1 * height:
                found.append((float(seen.mean()), points, tall))
    out: list[tuple[Any, float]] = []
    for _, points, tall in sorted(found, key=lambda one: -one[0]):
        middle = points[[11, 12, 23, 24]].mean(axis=0)
        if all(np.linalg.norm(middle - other[[11, 12, 23, 24]].mean(axis=0)) > 0.15 * max(tall, size)
               for other, size in out):
            out.append((points, tall))
    return out


def _chosen(who: str, people: list[tuple[Any, float]], width: int) -> tuple[Any, float]:
    """The one asked for: MAIN, the largest, the middle of the picture counting for a little; or by place."""
    def across(one: tuple[Any, float]) -> float:
        return float(one[0][[11, 12, 23, 24], 0].mean())

    if who == "MAIN":
        return max(people, key=lambda one: one[1] * (1.0 - 0.4 * abs(across(one) / width - 0.5)))
    # The few who fill the picture, not somebody far behind.
    largest = max(tall for _, tall in people)
    near = sorted((one for one in people if one[1] > 0.45 * largest), key=across)
    return near[{"LEFT": 0, "RIGHT": -1}.get(who, len(near) // 2)]


class _Follower:
    """Shows the tracker the person followed and little else, so it does not change over to another."""

    def __init__(self, np: Any) -> None:
        self.np: Any = np
        self.points: Any = None  # where the person was last seen, in pixels
        self.tall: float = 0.0
        self.lost: int = 0  # frames ago

    def see(self, points: Any, tall: float) -> None:
        # Bent down or half hidden, a person is not smaller at once.
        self.points, self.tall, self.lost = points, max(tall, 0.97 * self.tall), 0

    def shown(self, frame: Any, fps: float) -> Any:
        """``frame`` with all but the person's surroundings grey; more of it the longer they are lost."""
        if self.points is None or self.lost > fps:
            return frame
        height, width = frame.shape[:2]
        room = (0.12 + 0.6 * self.lost / fps) * self.tall
        low, high = self.points.min(axis=0) - room, self.points.max(axis=0) + room
        x0, y0 = max(0, int(low[0])), max(0, int(low[1]))
        x1, y1 = min(width, int(high[0]) + 1), min(height, int(high[1]) + 1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return frame
        out = self.np.full_like(frame, 128)
        out[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
        return out


def _drawn(cv2: Any, np: Any, frame: Any, image: Any | None, seconds: float) -> Any:
    height, width = frame.shape[:2]
    if image is not None:
        spots = [(round(float(x) * width), round(float(y) * height)) for x, y in image[:, :2]]
        thick = max(2, round(height / 180))
        for a, b in _BONES:
            cv2.line(frame, spots[a], spots[b], (60, 220, 60), thick, cv2.LINE_AA)
    scale = 300.0 / height
    small = cv2.resize(frame, (max(1, round(width * scale)), 300), interpolation=cv2.INTER_AREA)
    cv2.putText(small, f"{seconds:.1f} s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(small, f"{seconds:.1f} s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.ascontiguousarray(small)


def _sheet(cv2: Any, np: Any, video_path: Path, target: Path, frames: list[int], times: list[float],
           track: dict[int, tuple[Any, Any, Any]]) -> None:
    """Eight or nine of the frames looked at, spread over them, in rows that make a picture about as wide as high."""
    video = _open(cv2, video_path)
    shape = max(float(video.get(cv2.CAP_PROP_FRAME_WIDTH)), 1.0) / max(float(video.get(cv2.CAP_PROP_FRAME_HEIGHT)), 1.0)
    row, rows = min(((2, 4), (3, 3), (4, 2)), key=lambda cells: abs(math.log(shape * cells[0] / cells[1])))
    count = min(row * rows, len(frames))
    wanted = sorted({round(k * (len(frames) - 1) / max(1, count - 1)) for k in range(count)})
    tiles: list[Any] = []
    at = -1
    for k in wanted:
        while at < frames[k]:
            if not video.grab():
                break
            at += 1
        good, frame = video.retrieve()
        if good:
            tiles.append(_drawn(cv2, np, frame, track[k][1] if k in track else None, times[k]))
    video.release()
    if not tiles:
        return
    row = min(row, len(tiles))
    tiles += [np.zeros_like(tiles[0])] * (row * math.ceil(len(tiles) / row) - len(tiles))
    sheet = np.vstack([np.hstack(tiles[k:k + row]) for k in range(0, len(tiles), row)])
    good, data = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if good:
        _ = target.write_bytes(data.tobytes())  # imwrite opens no path with letters outside ASCII on Windows


def track(worker: jobs.Worker) -> None:
    """Follow the person in the job's video; what it finds goes to the job's folder and state."""
    options = worker.options
    path = Path(options["video"])
    np, cv2, mediapipe, vision = _load()
    video = _open(cv2, path)
    fps, total = float(video.get(cv2.CAP_PROP_FPS)), int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if not 1.0 <= fps <= 2000.0:
        fps = 30.0
    every = max(1, round(fps / _MOST_FPS))
    first, last = float(options.get("start") or 0.0), options.get("end")
    until = float(last) if last is not None else math.inf
    expected = max(1.0, (min(until, total / fps if total > 0 else until) - first) * fps)
    who = str(options.get("who", "MAIN"))
    quality = str(options.get("quality", "best"))
    chosen: dict[int, tuple[Any, Any, Any]] = {}
    follower = _Follower(np)
    people = 0
    looked = -1.0e9
    frames: list[int] = []
    times: list[float] = []
    size = (0, 0)
    pace = fps / every

    def picture(bgr: Any) -> Any:
        return mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    worker.say("Looking for the person", 0.02)
    with _tracker(vision, quality) as tracker, _tracker(vision, "fast" if quality == "fast" else "best", video=False) as scout:
        k = -1
        while True:
            if not video.grab():
                break
            k += 1
            seconds = float(video.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            if not math.isfinite(seconds) or (k > 0 and seconds <= 0.0):  # some files do not say
                seconds = k / fps
            if seconds > until + 0.5 / fps:
                break
            if seconds < first - 0.5 / fps or k % every:
                continue
            good, frame = video.retrieve()
            if not good:
                continue
            if len(frames) >= _MOST_FRAMES:
                raise RuntimeError(f"the video is too long: at most {_MOST_FRAMES} frames, about "
                                   f"{_MOST_FRAMES / min(fps, _MOST_FPS) / 60.0:.0f} minutes; give a start and an end")
            if times and seconds <= times[-1]:
                seconds = times[-1] + every / fps
            size = (int(frame.shape[1]), int(frame.shape[0]))
            if follower.points is None and seconds - looked >= 0.4:  # nobody yet: look again now and then
                looked = seconds
                there = _everybody(np, _looking(scout, picture), frame)
                if there:
                    people = len(there)
                    follower.see(*_chosen(who, there, size[0]))
            if follower.points is not None:
                person = _person(np, tracker.detect_for_video(picture(follower.shown(frame, pace)), round(seconds * 1000.0)))
                if person is None:
                    follower.lost += 1
                else:
                    chosen[len(frames)] = person
                    points = person[1] * size
                    follower.see(points, float(np.linalg.norm(np.ptp(points, axis=0))))
            frames.append(k)
            times.append(seconds)
            worker.say("Following the person", 0.02 + 0.9 * min(1.0, len(frames) * every / expected))
    video.release()
    if not frames:
        raise RuntimeError("the video has no frames between the start and the end given")
    if len(chosen) < 5:
        raise RuntimeError("nobody was found in the video. The whole body should show, not too small, in good light")
    worker.say("Writing the result", 0.94)
    # Phones film at an uneven pace: the points at even times.
    count = len(frames)
    rate = (count - 1) / (times[-1] - times[0]) if count > 1 else fps
    even = times[0] + np.arange(count) / rate
    known = np.array(sorted(chosen))
    at = np.array(times)
    there = np.interp(even, at, np.isin(np.arange(count), known).astype(float)) > 0.99

    def spread(which: int) -> Any:
        values = np.stack([chosen[int(k)][which] for k in known]).astype(np.float64)
        flat = values.reshape(len(known), -1)
        out = np.stack([np.interp(even, at[known], flat[:, c]) for c in range(flat.shape[1])], axis=1)
        out[~there] = 0.0 if which == 2 else np.nan
        return out.reshape(count, *values.shape[1:]).astype(np.float32)

    # A leap across the picture between two frames is another person's body.
    middle = np.stack([chosen[int(k)][1][[11, 12, 23, 24]].mean(axis=0) for k in known]) * size
    body = np.median([np.linalg.norm(np.ptp(chosen[int(k)][1] * size, axis=0)) for k in known])
    leaps = np.linalg.norm(np.diff(middle, axis=0), axis=1) / np.maximum(np.diff(known), 1) > (0.2 + 2.0 / rate) * body
    np.savez_compressed(worker.folder / "points.npz", world=spread(0), image=spread(1), visibility=spread(2),
                        fps=np.float64(rate), size=np.array(size), start=np.float64(times[0]))
    _sheet(cv2, np, path, worker.folder / "tracked.jpg", frames, times, chosen)
    worker.state["result"] = {
        "points": str(worker.folder / "points.npz"), "sheet": str(worker.folder / "tracked.jpg"),
        "frames": count, "fps": round(rate, 3), "seconds": round(times[-1] - times[0], 2),
        "found": round(len(chosen) / count, 3), "people": people,
        "leaps": [round(float(at[known[k + 1]]), 2) for k in np.flatnonzero(leaps)[:20]],
    }


def main(arguments: list[str]) -> int:
    if arguments == ["--try"]:
        np, _, mediapipe, vision = _load()
        with _tracker(vision, "fast") as tracker:
            blank = mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=np.zeros((256, 256, 3), np.uint8))
            _ = tracker.detect_for_video(blank, 0)
        print("It runs.")
        return 0
    worker = jobs.Worker(Path(arguments[0]))
    with worker.working():
        track(worker)
    return 0 if worker.state["state"] == "DONE" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
