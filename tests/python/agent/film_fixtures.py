# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Somebody who walks past a camera, whose joints are known: what a tracker sees of it, for the tests of
``agent.mocap.landmarks`` and ``agent.video_motion``.
"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from agent.mocap.landmarks import POINTS

F64 = npt.NDArray[np.float64]

_UP = np.array((0.0, 0.0, 1.0))
THIGH, CALF, ANKLE = 0.43, 0.42, 0.08
#: Seconds of two steps, and the part of them a foot stands.
CYCLE, STANDS = 1.1, 0.62


@dataclass
class Film:
    """What a tracker finds in a film of ``joints``."""

    #: Name of a point: (F, 3) in metres, Blender's axes; ``hips`` is the middle of the hips.
    joints: dict[str, F64]
    #: Per side, for each frame, whether the foot stands.
    stands: dict[str, npt.NDArray[np.bool_]]
    world: F64
    image: F64
    seen: F64
    fps: float
    size: tuple[int, int]


def _knee(hip: F64, ankle: F64, forward: F64) -> F64:
    reach = ankle - hip
    long = np.linalg.norm(reach, axis=1, keepdims=True)
    along = reach / long
    near = (THIGH ** 2 - CALF ** 2 + long ** 2) / (2.0 * long)
    out = forward - along * (along @ forward)[:, None]
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return np.asarray(hip + along * near + out * np.sqrt(np.maximum(THIGH ** 2 - near ** 2, 0.0)), dtype=np.float64)


def walk(*, seconds: float = 3.0, fps: float = 30.0, speed: float = 1.1, heading: float = 0.0, tilt: float = 0.0,
         lens: float = 28.0, distance: float = 4.5, noise: float = 0.0, times: F64 | None = None) -> Film:
    """
    A walk past the camera.

    :param speed: Metres a second.
    :param heading: Degrees from going to the right in the picture towards going away from the camera.
    :param tilt: Degrees the camera looks down.
    :param noise: Metres each point is off by, twice that in depth.
    :param times: When each frame is filmed, in seconds, for an uneven pace.
    """
    frames = round(seconds * fps) + 1
    t = np.arange(frames) / fps if times is None else times
    a = math.radians(heading)
    forward = np.array((math.cos(a), math.sin(a), 0.0))
    left = np.cross(_UP, forward)
    way = (speed * (t - 0.5 * seconds))[:, None] * forward
    lift = 0.02 * np.cos(4.0 * math.pi * t / CYCLE)
    hips = way + _UP * (ANKLE + 0.97 * (THIGH + CALF) - 0.02 + lift)[:, None]
    joints: dict[str, F64] = {"hips": hips}
    stands: dict[str, npt.NDArray[np.bool_]] = {}
    chest = hips + 0.5 * _UP
    stride = speed * CYCLE
    for side, s, late in (("l", 1.0, 0.0), ("r", -1.0, 0.5)):
        phase = t / CYCLE + late
        step = np.floor(phase)
        within = phase - step
        swing = np.clip((within - STANDS) / (1.0 - STANDS), 0.0, 1.0)
        # The hips are over the foot in the middle of its stand.
        place = (step - late + 0.5 * STANDS) * stride - 0.5 * speed * seconds + stride * swing ** 2 * (3.0 - 2.0 * swing)
        hip = hips + s * 0.1 * left
        ankle = place[:, None] * forward + s * 0.1 * left + _UP * (ANKLE + 0.12 * np.sin(math.pi * swing))[:, None]
        shoulder = chest + s * 0.18 * left
        turn = 0.45 * np.sin(2.0 * math.pi * (phase + 0.25))[:, None]
        elbow = shoulder + 0.29 * (np.sin(turn) * forward - np.cos(turn) * _UP)
        wrist = elbow + 0.26 * (np.sin(turn + 0.5) * forward - np.cos(turn + 0.5) * _UP)
        down = (wrist - elbow) / 0.26
        joints |= {
            f"hip_{side}": hip, f"knee_{side}": _knee(hip, ankle, forward), f"ankle_{side}": ankle,
            f"heel_{side}": ankle - 0.05 * forward - 0.05 * _UP, f"toe_{side}": ankle + 0.17 * forward - 0.05 * _UP,
            f"shoulder_{side}": shoulder, f"elbow_{side}": elbow, f"wrist_{side}": wrist,
            f"pinky_{side}": wrist + 0.08 * down - 0.03 * forward, f"index_{side}": wrist + 0.09 * down + 0.03 * forward,
            f"thumb_{side}": wrist + 0.04 * down + 0.05 * forward,
            f"ear_{side}": chest + 0.2 * _UP + s * 0.07 * left, f"mouth_{side}": chest + 0.13 * _UP + 0.09 * forward
            + s * 0.025 * left}
        for k, eye in enumerate(("eye_inner", "eye", "eye_outer")):
            joints[f"{eye}_{side}"] = chest + 0.22 * _UP + 0.09 * forward + s * (0.015 + 0.015 * k) * left
        stands[side] = swing <= 0.0
    joints["nose"] = chest + 0.18 * _UP + 0.11 * forward

    b = math.radians(tilt)
    middle = np.array((0.0, 0.0, 0.9))
    looks = np.array(((1.0, 0.0, 0.0), (0.0, -math.sin(b), -math.cos(b)), (0.0, math.cos(b), -math.sin(b))))
    camera = middle - distance * looks[2]
    points = np.stack([joints[name] for name in POINTS], axis=1)
    size = (1280, 720)
    there = (points - camera) @ looks.T
    image = there[..., :2] / there[..., 2:] * (lens / 36.0) + (0.5, 0.5 * size[1] / size[0])
    image[..., 1] *= size[0] / size[1]
    world = (points - hips[:, None]) @ looks.T
    if noise:
        world += np.random.default_rng(1).normal(0.0, noise, world.shape) * (1.0, 1.0, 2.0)
    return Film(joints, stands, world, image, np.ones(points.shape[:2]), fps, size)
