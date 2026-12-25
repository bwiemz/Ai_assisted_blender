# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Mocap cleanup: find when feet are planted and pin them there (no foot sliding), smooth jitter
away without losing motion, and thin dense keys to what the motion needs.

These edit an action in place. ``foot_lock`` and ``smooth`` rewrite the channels they change
with a key on every frame of the action's range, as mocap is.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Quaternion, Vector

from .._numbers import finite, shown
from .._result import returns
from ._pose import (
    MAX_FRAMES,
    Frame,
    Keys,
    Solver,
    action_slot,
    armature,
    bone_path,
    channelbag,
    check_action,
    check_contacts,
    frames_of,
    keyed_rotation,
    sample,
    two_bone_ik,
    write_keys,
)
from ._pose import bones as armature_bones
from .character import Characterization, axes, canonical_frame, characterize

__all__ = (
    "detect_contacts",
    "foot_lock",
    "reduce_keys",
    "smooth",
)

F64 = npt.NDArray[np.float64]
_TRANSFORMS = ("location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle", "scale")


def _active(obj: bpy.types.Object, action: bpy.types.Action | None) -> bpy.types.Action:
    if action is None:
        action = obj.animation_data.action if obj.animation_data is not None else None
        if action is None:
            raise ValueError(f"{obj.name!r} has no action: pass one")
    return check_action(action)


def _fps() -> float:
    render = bpy.context.scene.render
    return render.fps / render.fps_base


def _positive(name: str, value: object) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not (finite(value) and value > 0):
        raise ValueError(f"{name} must be a positive number, not {shown(value)}")
    return float(value)


def _runs(flags: Sequence[bool], first: int, min_frames: int) -> list[tuple[int, int]]:
    """Inclusive frame ranges where ``flags`` hold for at least ``min_frames`` frames."""
    ranges: list[tuple[int, int]] = []
    start: int | None = None
    for k, flag in enumerate([*flags, False]):
        if flag and start is None:
            start = k
        elif not flag and start is not None:
            if k - start >= min_frames:
                ranges.append((first + start, first + k - 1))
            start = None
    return ranges


@returns(dynamic=True)
def detect_contacts(
    armature_obj: bpy.types.Object,
    action: bpy.types.Action | None = None,
    bones: Sequence[str] | None = None,
    *,
    height: float = 0.05,
    speed: float = 0.15,
    frame_range: Sequence[int] | None = None,
    min_frames: int = 2,
) -> dict[str, list[tuple[int, int]]]:
    """
    When each bone is planted: its lower end (head or tail, in world space) within ``height`` of
    the lowest it gets in the range and moving slower than ``speed`` across the frames either
    side, or under half that to or from one of them (so the frame before a foot leaps off, and
    the one it lands on, count), for ``min_frames`` frames or more.

    :param action: Default the armature's active action.
    :param bones: Default the feet and toes ``character.characterize`` finds.
    :param height: Metres above the bone's lowest point.
    :param speed: Metres a second (at the scene's frame rate).
    :return: Bone to inclusive (first, last) frame ranges, in order.
    """
    obj = armature(armature_obj, "armature_obj")
    action = _active(obj, action)
    height = _positive("height", height)
    speed = _positive("speed", speed)
    if not isinstance(min_frames, int) or isinstance(min_frames, bool) or min_frames < 1:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"min_frames must be a positive int, not {min_frames!r}")
    start, end = frames_of(action, frame_range)
    if bones is None:
        ch = characterize(obj)
        bones = [b for slot in ("foot_l", "foot_r", "toe_l", "toe_r") if (b := ch.bone(slot)) is not None]
    names = list(bones)
    known = armature_bones(obj)
    for name in names:
        if name not in known:
            raise ValueError(f"{obj.name!r} has no bone {name!r}")
    frames = sample(obj, action, range(start, end + 1), names)
    fps = _fps()
    contacts: dict[str, list[tuple[int, int]]] = {}
    for name in names:
        length = known[name].length
        low = np.array([min((f.world @ f.matrices[name].to_translation(),
                             f.world @ (f.matrices[name] @ Vector((0.0, length, 0.0)))), key=lambda p: p.z)[:]
                        for f in frames], dtype=np.float64)
        if len(low) < 2:
            contacts[name] = []
            continue
        # Across both neighbours, or (half as slow) from one: the central difference alone calls the
        # last frame on the ground moving whenever the next is already in the air.
        across = np.linalg.norm(np.gradient(low, axis=0), axis=1) * fps
        step = np.linalg.norm(np.diff(low, axis=0), axis=1) * fps
        moving = np.minimum(across, 2.0 * np.minimum(np.r_[step[0], step], np.r_[step, step[-1]]))
        lifted = low[:, 2] - low[:, 2].min()
        contacts[name] = _runs([bool(h < height and v < speed) for h, v in zip(lifted, moving, strict=True)],
                               start, min_frames)
    return contacts


def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _rotation_mode(bag: Any, obj: bpy.types.Object, name: str) -> str:
    """The rotation mode to write ``name``'s keys in: the property the action keys, else the bone's."""
    mode = obj.pose.bones[name].rotation_mode  # pyright: ignore[reportOptionalMemberAccess]
    prop = keyed_rotation(bag, name)
    if prop == "rotation_quaternion":
        return 'QUATERNION'
    if prop == "rotation_axis_angle":
        return 'AXIS_ANGLE'
    if prop == "rotation_euler":
        return mode if mode not in ('QUATERNION', 'AXIS_ANGLE') else 'XYZ'
    return mode


@returns(dynamic=True, nested={"*": ("ranges", "slide_before", "slide_after")})
def foot_lock(
    armature_obj: bpy.types.Object,
    action: bpy.types.Action | None,
    contacts: Mapping[str, Sequence[tuple[int, int]]],
    *,
    blend: int = 3,
    lower_hips: bool = False,
    floor: float | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Pin each foot where it is planted (``contacts``, as ``detect_contacts`` gives them, for foot
    bones): over each range its ankle stays at the range's mean position, by two-bone IK on the
    leg, easing in and out over ``blend`` frames either side. The foot keeps its own rotation.
    Rewrites the thigh, calf and foot rotation keys of the legs it locks.

    :param lower_hips: Lower the hips a little, evenly, around frames where a straight leg would
        not reach its foot's place otherwise (keys the hips too).
    :param floor: The floor's height (world Z). Planted feet then roll on it, from the heel to the
        ball to the toes as they are turned, instead of being held by the ankle; and in no frame does a
        sole or a toe go through it.
    :return: Per foot: ``ranges`` and ``slide_before`` / ``slide_after``, the furthest the ankle
        strays from its place during contact, in metres.
    :raises ValueError: For a bone that is not a characterised foot, or a range outside the action.
    """
    obj = armature(armature_obj, "armature_obj")
    action = _active(obj, action)
    if not isinstance(blend, int) or isinstance(blend, bool) or blend < 0:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"blend must be an int >= 0, not {blend!r}")
    contacts = check_contacts(obj, contacts)
    start, end = frames_of(action, None)
    ch = characterize(obj)
    legs: dict[str, tuple[str, str, str]] = {}
    for name, ranges in contacts.items():
        side = next((s for s in ("l", "r") if ch.bone(f"foot_{s}") == name), None)
        if side is None:
            raise ValueError(f"{name!r} is not a foot of {obj.name!r}; foot_lock pins feet (feet: "
                             f"{ch.bone('foot_l')}, {ch.bone('foot_r')})")
        for first, last in ranges:
            if not start <= first <= last <= end:
                raise ValueError(f"contact {first}-{last} of {name!r} is outside the action's frames {start}-{end}")
        legs[name] = (ch.bone(f"thigh_{side}") or "", ch.bone(f"calf_{side}") or "", name)
    if not legs:
        return {}
    frames = sample(obj, action, range(start, end + 1))
    forward = axes(canonical_frame(obj, ch))[1]
    soles = {name: _Sole(obj, ch, name) for name in legs}
    # Each foot's goal and weight per frame: its place in the nearest range.
    goals: dict[str, dict[int, tuple[Vector, float]]] = {}
    report: dict[str, dict[str, Any]] = {}
    for name, ranges in contacts.items():
        goal: dict[int, tuple[Vector, float]] = {}
        before = 0.0
        for first, last in ranges:
            points = [frames[f - start].world @ frames[f - start].matrices[name].to_translation()
                      for f in range(first, last + 1)]
            if floor is None:
                places = [sum(points, Vector()) / len(points)] * len(points)
            else:
                places = soles[name].rolling(frames[first - start:last - start + 1], points, floor)
            before = max(before, *((p - place).length for p, place in zip(points, places, strict=True)))
            for f in range(max(start, first - blend), min(end, last + blend) + 1):
                if f < first:
                    weight = _smoothstep((f - (first - blend - 1)) / (blend + 1))
                elif f > last:
                    weight = _smoothstep(((last + blend + 1) - f) / (blend + 1))
                else:
                    weight = 1.0
                place = places[min(max(f, first), last) - first]
                if weight > goal.get(f, (place, 0.0))[1]:
                    goal[f] = (place, weight)
        goals[name] = goal
        report[name] = {"ranges": len(ranges), "slide_before": before, "slide_after": 0.0}

    solver = Solver(obj)
    bag = channelbag(action, action_slot(action, obj))
    hips = ch.bone("hips") or ""
    lowered = _lowered(frames, legs, goals, start, max(blend, 1)) if lower_hips and hips else [0.0] * len(frames)
    moved = [hips] if any(lowered) else []
    keys = Keys(obj, {bone: _rotation_mode(bag, obj, bone) for leg in [*legs.values(), moved] for bone in leg})
    after: dict[str, list[tuple[int, Vector]]] = {name: [] for name in legs}
    for index, frame in enumerate(frames):
        f = start + index
        m = frame.matrices
        rotations: dict[str, Quaternion] = {}
        heads: dict[str, Vector] = {}
        down = Vector()
        if lowered[index] > 0.0:
            down = frame.world.inverted().to_3x3() @ Vector((0.0, 0.0, -lowered[index]))
            rotations[hips], heads[hips] = m[hips].to_quaternion(), m[hips].to_translation() + down
        for name, (thigh, calf, foot) in legs.items():
            entry = goals[name].get(f)
            ankle = m[foot].to_translation()
            at = frame.world @ ankle
            under = 0.0
            if entry is not None:
                at = at.lerp(*entry)
            if floor is not None:
                under = floor - at.z - soles[name].lowest(frame)
                at.z += max(under, 0.0)
            if entry is None and not heads and under <= 0.0:
                continue
            target = frame.world.inverted() @ at
            thigh_swing, calf_swing = two_bone_ik(m[thigh].to_translation() + down, m[calf].to_translation() + down,
                                                  ankle + down, target, forward)
            rotations[thigh] = thigh_swing @ m[thigh].to_quaternion()
            rotations[calf] = calf_swing @ thigh_swing @ m[calf].to_quaternion()
            rotations[foot] = m[foot].to_quaternion()
        matrices, changed = solver.solve(frame.bases, rotations, heads) if rotations else (frame.matrices, {})
        for bone in moved:
            keys.basis(bone, changed.get(bone) or frame.bases[bone], location=True)
        for name, leg in legs.items():
            for bone in leg:
                keys.rotation(bone, (changed.get(bone) or frame.bases[bone]).to_quaternion())
            after[name].append((f, frame.world @ matrices[name].to_translation()))
    keys.write(action, action_slot(action, obj), start)
    for name, ranges in contacts.items():
        positions = dict(after[name])
        for first, last in ranges:
            for f in range(first, last + 1):
                report[name]["slide_after"] = max(report[name]["slide_after"],
                                                  (positions[f] - goals[name][f][0]).length)
    return report


class _Sole:
    """Where a foot's sole is: the floor under its heel, its ball and its toes' tips as the rig stands at rest."""

    def __init__(self, obj: bpy.types.Object, ch: Characterization, foot: str) -> None:
        up = axes(canonical_frame(obj, ch))[2]
        bones = armature_bones(obj)
        toe = ch.bone(f"toe_{'l' if ch.bone('foot_l') == foot else 'r'}")
        heads = [bones[name].head_local for name in (foot, toe) if name]
        # The rig stands on its soles: at its origin, or as low as its lowest joint if that is lower.
        ground = min(0.0, *(head.dot(up) for head in heads))

        def under(point: Vector) -> Vector:
            return point - up * (point.dot(up) - ground)

        self.foot: str = foot
        self.points: list[tuple[str, Vector]] = [
            (name, bones[name].matrix_local.inverted() @ under(point))
            for name, point in ((foot, heads[0]), (foot, heads[-1]),
                                *([(toe, heads[-1]), (toe, bones[toe].tail_local)] if toe else []))]

    def _from_ankle(self, frame: Frame) -> npt.NDArray[np.float64]:
        """The sole's points in ``frame``, measured from the ankle in the world (N, 3)."""
        ankle = frame.world @ frame.matrices[self.foot].to_translation()
        return np.array([(frame.world @ (frame.matrices[name] @ point) - ankle)[:] for name, point in self.points])

    def lowest(self, frame: Frame) -> float:
        """How high the lowest of the sole is in ``frame``, measured from the ankle (so below 0)."""
        return float(self._from_ankle(frame)[:, 2].min())

    def rolling(self, frames: Sequence[Frame], ankles: Sequence[Vector], floor: float) -> list[Vector]:
        """
        Where the ankle goes in each of ``frames`` when the foot, turned as it is there, rolls on the
        floor without sliding; as near as can be to where the ``ankles`` are.
        """
        sole = np.stack([self._from_ankle(frame) for frame in frames])
        low = sole[..., 2] - sole[..., 2].min(axis=1, keepdims=True)
        # What touches the floor in both of two frames stays where it is between them.
        share = np.exp(-np.maximum(low[:-1], low[1:]) / 0.005) + 1e-9
        share /= share.sum(axis=1, keepdims=True)
        moved = -((sole[1:, :, :2] - sole[:-1, :, :2]) * share[..., None]).sum(axis=1)
        path = np.concatenate([np.zeros((1, 2)), np.cumsum(moved, axis=0)])
        path += np.mean([ankle[:2] for ankle in ankles] - path, axis=0)
        return [Vector((x, y, floor - z)) for (x, y), z in zip(path.tolist(), sole[..., 2].min(axis=1).tolist(), strict=True)]


def _lowered(frames: Sequence[Frame], legs: Mapping[str, tuple[str, str, str]],
             goals: Mapping[str, Mapping[int, tuple[Vector, float]]], start: int, reach: int) -> list[float]:
    """Metres to lower the hips in each frame so the legs reach their goals, rising and falling over ``reach`` frames."""
    need = np.zeros(len(frames))
    for index, frame in enumerate(frames):
        for name, (thigh, calf, foot) in legs.items():
            entry = goals[name].get(start + index)
            if entry is None:
                continue
            hip, knee, ankle = (frame.world @ frame.matrices[bone].to_translation() for bone in (thigh, calf, foot))
            leg = 0.999 * ((knee - hip).length + (ankle - knee).length)
            away = hip - ankle.lerp(*entry)
            if away.length > leg:
                need[index] = max(need[index], away.z - math.sqrt(max(leg * leg - away.x ** 2 - away.y ** 2, 0.0)))
            need[index] = min(need[index], 0.12 * leg)
    # The largest nearby, then its running mean: even, and nowhere less than needed.
    for take in (np.max, np.mean):
        need = take(np.lib.stride_tricks.sliding_window_view(np.pad(need, reach, mode="edge"), 2 * reach + 1), axis=1)
    return [float(value) if value > 1e-6 else 0.0 for value in need]


def _curves(action: bpy.types.Action, bones: Sequence[str] | None) -> list[Any]:
    """The transform F-curves of every slot of ``action`` (only ``bones``' if given)."""
    if bones is not None and (isinstance(bones, (str, bytes)) or not isinstance(bones, Sequence)):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"bones must be a list of bone names, not {type(bones).__name__}")
    wanted = None if bones is None else {bone_path(str(b), ""): str(b) for b in bones}
    found: set[str] = set()
    out: list[Any] = []
    for slot in action.slots:
        bag = channelbag(action, slot)
        if bag is None:
            continue
        for curve in bag.fcurves:
            path: str = curve.data_path
            prop = path.rsplit(".", 1)[-1]
            if prop not in _TRANSFORMS:
                continue
            if wanted is not None:
                bone = wanted.get(path[: len(path) - len(prop)])
                if bone is None:
                    continue
                found.add(bone)
            out.append(curve)
    if wanted is not None and (missing := sorted(set(wanted.values()) - found)):
        raise ValueError(f"action {action.name!r} animates no bone named {', '.join(map(repr, missing))}")
    return out


def _read(curve: Any) -> tuple[F64, F64]:
    co = np.zeros(len(curve.keyframe_points) * 2, dtype=np.float64)
    curve.keyframe_points.foreach_get("co", co)
    return co[0::2].copy(), co[1::2].copy()


def _write(curve: Any, frames: F64, values: F64) -> None:
    write_keys(curve, frames.tolist(), values.tolist())


def _lowpass(x: F64, cuts: F64, rate: float) -> F64:
    """A 2nd-order Butterworth low-pass run one way over ``x`` (``rate`` samples a second), its cutoff (Hz) per sample."""
    k = np.tan(np.pi * np.minimum(cuts, 0.45 * rate) / rate)
    norm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
    b0 = (k * k * norm).tolist()
    a1 = (2.0 * (k * k - 1.0) * norm).tolist()
    a2 = ((1.0 - math.sqrt(2.0) * k + k * k) * norm).tolist()
    out = [0.0] * len(x)
    x1 = x2 = y1 = y2 = float(x[0])  # settled on the first value
    for i, xi in enumerate(x.tolist()):
        yi = b0[i] * (xi + 2.0 * x1 + x2) - a1[i] * y1 - a2[i] * y2
        x2, x1, y2, y1 = x1, xi, y1, yi
        out[i] = yi
    return np.array(out, dtype=np.float64)


def _zero_phase(x: F64, cuts: F64, rate: float) -> F64:
    """``_lowpass`` forward then back (no lag), each end extended by its point reflection so it does not droop."""
    pad = min(len(x) - 1, 3 * math.ceil(rate / float(np.min(cuts))))
    xs = np.concatenate([2.0 * x[0] - x[pad:0:-1], x, 2.0 * x[-1] - x[-2:-pad - 2:-1]])
    cs = np.concatenate([np.full(pad, cuts[0]), cuts, np.full(pad, cuts[-1])])
    forward = _lowpass(xs, cs, rate)
    return _lowpass(forward[::-1], cs[::-1], rate)[::-1][pad:pad + len(x)]


def _filter(channels: F64, step: float, cutoff: float, beta: float) -> F64:
    """
    ``channels`` (samples by channels, ``step`` seconds apart) low-passed without lag at ``cutoff`` Hz,
    the cutoff raised by ``beta`` per unit a second of their joint speed, as a one-euro filter does.
    """
    rate = 1.0 / step
    smoothed = np.stack([_zero_phase(c, np.full(len(c), cutoff), rate) for c in channels.T], axis=1)
    if beta == 0.0:
        return smoothed
    speed = np.linalg.norm(np.gradient(smoothed, step, axis=0), axis=1)
    cuts = cutoff + beta * speed
    return np.stack([_zero_phase(c, cuts, rate) for c in channels.T], axis=1)


def _resampled(curves: Sequence[Any], frames: F64, fps: float, cutoff: float, beta: float) -> F64:
    """``curves`` (one rotation's, or one curve) evaluated on an even grid over ``frames``, filtered, read at ``frames``."""
    first, last = float(frames[0]), float(frames[-1])
    count = max(math.ceil(last - first - 1e-9) + 1, 3)  # at most a frame apart
    if count > MAX_FRAMES:
        raise ValueError(f"keys span {last - first:g} frames, over {MAX_FRAMES}")
    grid = np.linspace(first, last, count)
    values = np.array([[c.evaluate(float(f)) for c in curves] for f in grid], dtype=np.float64)
    if len(curves) == 4:  # a quaternion: one hemisphere, the nearer of q and -q to the last
        for k in range(1, len(values)):
            if np.dot(values[k], values[k - 1]) < 0.0:
                values[k] = -values[k]
    smoothed = _filter(values, (grid[1] - grid[0]) / fps, cutoff, beta)
    return np.stack([np.interp(frames, grid, smoothed[:, i]) for i in range(len(curves))], axis=1)


def smooth(action: bpy.types.Action, *, cutoff: float = 6.0, beta: float = 1.0,
           bones: Sequence[str] | None = None) -> int:
    """
    Smooth jitter out of ``action``'s transform curves (every slot; only ``bones``' if given). Each
    is low-passed with a zero-lag Butterworth filter (2nd order, run forward and back, as in
    biomechanics) whose cutoff, like a one-euro filter's, rises where the motion is fast, so quick
    moves keep their snap. Keys stay where they are. Quaternion rotations are smoothed as one:
    made continuous (``q`` and ``-q`` are one rotation) first, normalised after. Euler and
    axis-angle curves are smoothed channel by channel.

    :param cutoff: The filter's minimum cutoff, Hz: motion slower than this passes untouched;
        lower smooths more.
    :param beta: How much the cutoff rises (Hz per unit a second: metres, or quaternion units, about
        half a radian) as the motion speeds up; 0 for a fixed cutoff.
    :return: How many curves were smoothed (curves of fewer than 3 keys are left).
    """
    action = check_action(action)
    cutoff = _positive("cutoff", cutoff)
    if not isinstance(beta, (int, float)) or isinstance(beta, bool) or not (finite(beta) and beta >= 0):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"beta must be a number >= 0, not {shown(beta)}")
    fps = _fps()
    quaternions: dict[str, dict[int, Any]] = {}
    work: list[tuple[list[Any], F64]] = []
    for curve in _curves(action, bones):
        if curve.data_path.endswith("rotation_quaternion"):
            quaternions.setdefault(curve.data_path, {})[curve.array_index] = curve
        else:
            work.append(([curve], _read(curve)[0]))
    for group in quaternions.values():
        if sorted(group) == [0, 1, 2, 3]:
            work.append(([group[i] for i in range(4)], np.unique(np.concatenate([_read(c)[0] for c in group.values()]))))
        else:
            work.extend(([c], _read(c)[0]) for c in group.values())
    # Everything read before anything is written: no curve is filtered after a neighbour changed.
    results: list[tuple[list[Any], F64, F64]] = []
    for curves, frames in work:
        if len(frames) >= 3:
            results.append((curves, frames, _resampled(curves, frames, fps, cutoff, float(beta))))
    count = 0
    for curves, frames, values in results:
        if len(curves) == 4:
            values = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
        for i, curve in enumerate(curves):
            _write(curve, frames, values[:, i])
        count += len(curves)
    return count


def _keep(frames: F64, values: F64, tolerance: float) -> npt.NDArray[np.bool_]:
    """Ramer-Douglas-Peucker: the keys to keep so straight lines between them stay within ``tolerance``."""
    keep = np.zeros(len(frames), dtype=np.bool_)
    keep[0] = keep[-1] = True
    stack = [(0, len(frames) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        inner = np.arange(a + 1, b)
        line = values[a] + (values[b] - values[a]) * (frames[inner] - frames[a]) / (frames[b] - frames[a])
        error = np.abs(values[inner] - line)
        worst = int(np.argmax(error))
        if error[worst] > tolerance:
            split = int(inner[worst])
            keep[split] = True
            stack += [(a, split), (split, b)]
    return keep


def reduce_keys(action: bpy.types.Action, *, tolerance: float = 0.001, bones: Sequence[str] | None = None) -> int:
    """
    Remove the keys of ``action``'s transform curves (every slot; only ``bones``' if given) that
    straight lines between the remaining keys reproduce within ``tolerance``: metres for
    locations, radians for rotations (quaternion components get half, a rotation error being
    about twice theirs), units for scale. The keys kept are made linear, so the curve passes
    within ``tolerance`` of every key removed.

    :return: How many keys were removed.
    """
    action = check_action(action)
    tolerance = _positive("tolerance", tolerance)
    removed = 0
    for curve in _curves(action, bones):
        frames, values = _read(curve)
        if len(frames) < 3:
            continue
        limit = tolerance / 2.0 if curve.data_path.endswith("rotation_quaternion") else tolerance
        keep = _keep(frames, values, limit)
        if keep.all():
            continue
        removed += int((~keep).sum())
        points = curve.keyframe_points
        points.clear()
        points.add(int(keep.sum()))
        co = np.empty(int(keep.sum()) * 2, dtype=np.float64)
        co[0::2], co[1::2] = frames[keep], values[keep]
        points.foreach_set("co", co)
        points.foreach_set("interpolation", [1] * int(keep.sum()))  # LINEAR
        curve.update()
    return removed
