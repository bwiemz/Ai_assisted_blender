# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Movement from a video: film somebody moving, with a phone or any camera, and put what they do on a
character, without markers or a suit. On this computer, without a graphics card or a paid
service: the video goes nowhere.

``start`` has the ``agent_tracker`` package follow the person, in a program of its own, so Blender
stays free; ``status`` tells how far it is and gives a picture of what was followed; ``load`` works
out the movement (:mod:`agent.mocap.landmarks`) and puts it on a character, whatever its bones are
called and however it is built, or on a stick figure to look at first. Loading takes a moment and can be
done again, with other settings or for another character, without tracking again.

What films well: the whole body in the picture, feet too; one person, or one clearly in front;
the camera on a stand or a shelf; good light; clothes that show the arms and legs. A single camera
sees depth poorly: what goes across the picture comes out best. Fingers and faces are not followed.

The person has to set the tracker up once (about 170 MB): in the 3D view's sidebar, Agent tab,
Movement from a Video panel, or in a terminal. ``ready`` says whether it is.
"""

from __future__ import annotations

__all__ = ("QUALITIES", "WHO", "cancel", "jobs", "load", "ready", "start", "status")

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast

import agent_generator.jobs as _jobs
import bpy
import numpy as np
from agent_tracker import places as _places
from agent_tracker import setup as _setup
from mathutils import Quaternion, Vector

from . import mocap as _mocap
from ._numbers import number, whole
from ._result import returns
from .mocap import _pose, landmarks
from .schema import suggest

#: ``BEST`` follows more surely; ``FAST`` is about twice as quick.
QUALITIES = ("BEST", "FAST")
#: Whom to follow: the one who fills the picture most, or of several their place in it.
WHO = ("MAIN", "LEFT", "MIDDLE", "RIGHT")

#: The stick figure's bones: name, parent, and the part of the body each turns with.
_BONES: tuple[tuple[str, str | None, str], ...] = (
    ("hips", None, "pelvis"), ("spine", "hips", "pelvis+chest"), ("chest", "spine", "chest"),
    ("neck", "chest", "chest+head"), ("head", "neck", "head"),
    *((f"{bone}.{side}", parent if parent in ("hips", "chest") else f"{parent}.{side}",
       part if part == "chest" else f"{part}_{side.lower()}")
      for side in ("L", "R") for bone, parent, part in (
          ("shoulder", "chest", "chest"), ("upper_arm", "shoulder", "upperarm"), ("forearm", "upper_arm", "forearm"),
          ("hand", "forearm", "hand"), ("thigh", "hips", "thigh"), ("shin", "thigh", "calf"), ("foot", "shin", "foot"),
          ("toe", "foot", "toe"))),
)


@returns("ready", "reason", "download_mb")
def ready() -> dict[str, Any]:
    """
    Whether the tracker is set up on this computer.

    :return: ``ready``; ``reason``, what is missing in words (None when nothing is); how many
        ``download_mb`` its setup would take.
    """
    return {"ready": _setup.check() is None, "reason": _missing(), "download_mb": round(_setup.needed()["download"] / 1e6)}


def _missing() -> str | None:
    missing = _setup.check()
    if missing is not None and _setup.unsupported() is None:
        missing += (": the person can do that in the 3D view's sidebar, Agent tab, Movement from a Video panel, or with "
                    f"python3 {Path(_setup.__file__).parent} setup")
    return missing


def _choice(name: str, value: object, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}, not {value!r}{suggest(str(value), choices)}")
    return value


def _file(video: object) -> Path:
    if isinstance(video, bpy.types.MovieClip):
        path = Path(bpy.path.abspath(video.filepath, library=video.library))
    elif isinstance(video, (str, Path)) and str(video):
        path = Path(bpy.path.abspath(str(video))).expanduser().absolute()
    else:
        raise TypeError(f"video must be a file's path or a movie clip, not {type(video).__name__}")
    if not path.is_file():
        raise ValueError(f"there is no video {str(path)!r}")
    return path


@returns("job", "state", "message", "folder")
def start(
    video: str | Path | bpy.types.MovieClip,
    *,
    start: float | None = None,
    end: float | None = None,
    who: str = "MAIN",
    quality: str = "BEST",
    name: str | None = None,
) -> dict[str, Any]:
    """
    Start following a person in a video, in the background. It takes about twice as long as the
    video plays, more on an old computer.

    :param video: The file (MP4, MOV, MKV, AVI, WEBM...), or a movie clip of this file.
    :param start: Where to begin, in seconds (default the video's start).
    :param end: Where to end, in seconds (default the video's end).
    :param who: Whom to follow, one of ``WHO``.
    :param quality: One of ``QUALITIES``.
    :param name: What to call the movement (default the video's name).
    :return: ``job``, the id ``status``, ``load`` and ``cancel`` take, its ``state`` and
        ``message``, and its ``folder``.
    :raises RuntimeError: When the tracker is not set up (``ready``).
    :raises ValueError: For bad options, or a file that is not there.
    """
    path = _file(video)
    first = None if start is None else number(start, "start", low=0.0, high=1e6)
    last = None if end is None else number(end, "end", low=0.0, high=1e6)
    if last is not None and last <= (first or 0.0):
        raise ValueError(f"end ({last:g} s) must come after start ({first or 0.0:g} s)")
    if name is not None and (not isinstance(name, str) or not name.strip()):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"name must be text, not {name!r}")
    options = {"video": str(path), "start": first, "end": last, "who": _choice("who", who, WHO),
               "quality": _choice("quality", quality, QUALITIES).lower(),
               "name": name.strip()[:60] if name else bpy.path.clean_name(path.stem)[:40] or "Video"}
    missing = _missing()
    if missing is not None:
        raise RuntimeError(missing)
    folder = _jobs.create(options, where=_places.takes())
    try:
        _ = _jobs.spawn("run", folder, python=_setup.python(), package="agent_tracker")
    except BaseException:
        shutil.rmtree(folder)
        raise
    return {"job": folder.name, "state": "QUEUED", "message": "Starting", "folder": str(folder)}


def _find(job: object) -> Path:
    return _jobs.find(job, where=_places.takes(), what="tracked video")


def _shown(state: Mapping[str, Any]) -> dict[str, Any]:
    result = cast("dict[str, Any]", state.get("result") or {})
    warnings: list[str] = []
    if result and result["found"] < 0.9:
        warnings.append(f"the person was found in {result['found']:.0%} of the frames only; the rest is guessed")
    if result.get("leaps"):
        at = ", ".join(f"{seconds:g} s" for seconds in result["leaps"][:4])
        warnings.append(f"it may have changed over to somebody else at {at}: look at the picture, and say who to follow "
                        "or where to start and end")
    return {"job": state["id"], "name": state["options"].get("name", ""), "state": state["state"],
            "progress": state["progress"], "message": state["message"], "error": state.get("error"), "warnings": warnings,
            "sheet": result.get("sheet"), "frames": result.get("frames"), "seconds": result.get("seconds"),
            "people": result.get("people"), "folder": state["folder"]}


@returns("job", "name", "state", "progress", "message", "error", "warnings", "sheet", "frames", "seconds", "people",
         "folder")
def status(job: str) -> dict[str, Any]:
    """
    How far following a person is.

    :param job: Its id, from ``start`` or ``jobs``.
    :return: ``state``: QUEUED, RUNNING, DONE, FAILED or CANCELLED; ``progress`` (0 to 1) and
        ``message``; ``error``; and when DONE ``sheet``, a picture file of some frames with what was
        followed drawn on them, to check it is the right person; ``warnings``; how many ``frames``
        and ``seconds``; and how many ``people`` it kept apart.
    :raises ValueError: For an unknown id.
    """
    return _shown(_jobs.read(_find(job)))


def jobs(limit: int = 20) -> list[dict[str, Any]]:
    """The latest tracked videos of this computer, newest first, each as ``status`` gives it."""
    return [_shown(state) for state in _jobs.recent(whole(limit, "limit", low=1), where=_places.takes())]


@returns("job", "name", "state", "progress", "message", "error", "warnings", "sheet", "frames", "seconds", "people",
         "folder")
def cancel(job: str) -> dict[str, Any]:
    """Stop following and return the job's ``status``; one that has ended is left as it is."""
    return _shown(_jobs.cancel(_find(job)))


# ---------------------------------------------------------------------------------------------
# On to a character

def _rest(lengths: Mapping[str, float]) -> dict[str, tuple[Vector, Vector]]:
    """The stick figure's bones, head and tail, standing in a T-pose, facing -Y."""
    leg = lengths["thigh"] + lengths["calf"]
    hip = lengths["ankle"] + leg
    neck = hip + lengths["torso"]
    head = lengths["head"]
    out = {"hips": (Vector((0.0, 0.0, hip)), Vector((0.0, 0.0, hip + 0.25 * lengths["torso"]))),
           "spine": (Vector((0.0, 0.0, hip + 0.25 * lengths["torso"])), Vector((0.0, 0.0, hip + 0.6 * lengths["torso"]))),
           "chest": (Vector((0.0, 0.0, hip + 0.6 * lengths["torso"])), Vector((0.0, 0.0, neck))),
           "neck": (Vector((0.0, 0.0, neck)), Vector((0.0, 0.0, neck + 0.4 * head))),
           "head": (Vector((0.0, 0.0, neck + 0.4 * head)), Vector((0.0, 0.0, neck + 1.4 * head)))}
    for side, s in (("L", 1.0), ("R", -1.0)):
        shoulder, elbow = 0.5 * lengths["shoulders"], 0.5 * lengths["shoulders"] + lengths["upperarm"]
        wrist = elbow + lengths["forearm"]
        x = s * 0.5 * lengths["hips"]
        ball = -0.6 * lengths["foot"]
        for bone, (a, b) in {
                "shoulder": ((s * 0.15 * lengths["shoulders"], 0.0, neck), (s * shoulder, 0.0, neck)),
                "upper_arm": ((s * shoulder, 0.0, neck), (s * elbow, 0.0, neck)),
                "forearm": ((s * elbow, 0.0, neck), (s * wrist, 0.0, neck)),
                "hand": ((s * wrist, 0.0, neck), (s * (wrist + lengths["hand"]), 0.0, neck)),
                "thigh": ((x, 0.0, hip), (x, 0.0, lengths["ankle"] + lengths["calf"])),
                "shin": ((x, 0.0, lengths["ankle"] + lengths["calf"]), (x, 0.0, lengths["ankle"])),
                "foot": ((x, 0.0, lengths["ankle"]), (x, ball, 0.02)),
                "toe": ((x, ball, 0.02), (x, ball - 0.4 * lengths["foot"], 0.02))}.items():
            out[f"{bone}.{side}"] = (Vector(a), Vector(b))
    return out


def _figure(movement: landmarks.Movement, name: str) -> bpy.types.Object:
    """An armature with the person's own proportions."""
    from .rig.builder import _editing, _object_mode  # pyright: ignore[reportPrivateUsage]

    obj = bpy.data.objects.new(name, bpy.data.armatures.new(name))
    bpy.context.collection.objects.link(obj)
    try:
        rest = _rest(movement.lengths)
        with _object_mode(), _editing(obj) as data:
            made: dict[str, bpy.types.EditBone] = {}
            for bone, parent, _ in _BONES:
                edit = made[bone] = data.edit_bones.new(bone)
                edit.head, edit.tail = rest[bone]
                if parent is not None:
                    edit.parent = made[parent]
                    edit.use_connect = (edit.head - made[parent].tail).length < 1e-4
        bpy.context.view_layer.update()
        for bone in _pose.pose(obj).bones:
            bone.rotation_mode = 'QUATERNION'
        cast("bpy.types.Armature", obj.data).display_type = 'STICK'
    except BaseException:
        _remove(obj)
        raise
    return obj


def _remove(obj: bpy.types.Object) -> None:
    data = obj.data
    bpy.data.objects.remove(obj)
    if isinstance(data, bpy.types.Armature) and data.users == 0:
        bpy.data.armatures.remove(data)


def _keyed(obj: bpy.types.Object, movement: landmarks.Movement, name: str, first: int) -> bpy.types.Action:
    """The movement as an action of the stick figure, playing."""
    rests = {bone.name: bone.matrix_local.to_quaternion() for bone in _pose.bones(obj)}
    solver = _pose.Solver(obj)
    bases = {name: bone.matrix_basis.copy() for name, bone in _pose.pose(obj).bones.items()}
    keys = _pose.Keys(obj)
    parts = {part: values.tolist() for part, values in movement.turns.items()}
    for k, hips in enumerate(movement.hips.tolist()):
        rotations: dict[str, Quaternion] = {}
        for bone, _, part in _BONES:
            one, _, other = part.partition("+")
            turn = Quaternion(parts[one][k])
            if other:
                turn = turn.slerp(Quaternion(parts[other][k]), 0.5)
            rotations[bone] = turn @ rests[bone]
        _, changed = solver.solve(bases, rotations, {"hips": Vector(hips)})
        for bone, basis in changed.items():
            keys.basis(bone, basis, location=bone == "hips")
    action, slot = _pose.new_action(name, obj)
    try:
        keys.write(action, slot, first)
    except BaseException:
        bpy.data.actions.remove(action)
        raise
    _pose.assign(obj, action, slot)
    return action


def _character(given: object) -> bpy.types.Object | None:
    """The armature meant by an object, or its name: itself, or the one that moves the mesh."""
    if given is None:
        return None
    if isinstance(given, str):
        found = bpy.data.objects.get(given)
        if found is None:
            raise ValueError(f"there is no object {given!r}{suggest(given, bpy.data.objects.keys())}")
        given = found
    if not isinstance(given, bpy.types.Object):
        raise TypeError(f"armature must be an armature or a character's mesh, not {type(given).__name__}")
    if given.type != 'ARMATURE':
        held = given.find_armature()
        if held is None:
            raise ValueError(f"{given.name!r} has no rig: give a character with an armature (agent.rig makes one)")
        return held
    return given


def _said(movement: landmarks.Movement, fps: float) -> list[str]:
    """What the person should know of how it was seen, in words."""
    out: list[str] = []
    for a, b in movement.unseen[:4]:
        out.append(f"the person was out of sight from {a / fps:.1f} to {b / fps:.1f} s: guessed there")
    if not movement.legs_seen:
        out.append("the legs are outside the picture: they stand still, and the character stays in its place")
    names = {"arm_l": "left arm", "arm_r": "right arm", "leg_l": "left leg", "leg_r": "right leg"}
    hidden = [names[limb] for limb, share in movement.seen.items()
              if share < 0.5 and (movement.legs_seen or limb.startswith("arm"))]
    if hidden:
        out.append(f"the {' and the '.join(hidden)} {'was' if len(hidden) == 1 else 'were'} hidden much of the time: "
                   "look there first")
    return out


@returns("action", "armature", "frames", "stands", "tilt", "foot_slide", "warnings", "sheet")
def load(
    job: str,
    armature: bpy.types.Object | str | None = None,
    *,
    smoothing: float = 0.5,
    path: str = "SCALED",
    lock_feet: bool = True,
    moving_camera: bool = False,
    lens: float = 28.0,
    tilt: float | None = None,
    height: float | None = None,
    speed: float = 1.0,
    first_frame: int = 1,
    simplify: bool = False,
    name: str | None = None,
) -> dict[str, Any]:
    """
    Put a tracked video's movement on a character: a new action, which it then plays. The scene's
    end is moved out to it if it ends sooner.

    :param job: Its id.
    :param armature: The character: its armature or its mesh, or its name. None: a stick figure with
        the person's proportions is made, to look at the movement alone.
    :param smoothing: 0 (as tracked, trembling a little) to 1 (soft: quick moves lose their snap).
    :param path: ``SCALED``: it walks where the person walked, as far as its legs are long;
        ``IN_PLACE``: only its height above the floor (for games, and loops); ``NONE``.
    :param lock_feet: Hold each foot still while it stands.
    :param moving_camera: The camera was carried along or turned: the way is taken from the steps.
    :param lens: The camera's lens as on a full-frame camera, mm: phones 24 to 28, a narrower view
        more. It only changes how far walks to and from the camera go.
    :param tilt: Degrees the camera looked down (default: found from how the person stands and walks).
    :param height: The person's height in metres (default: guessed). Only for the stick figure's size:
        a character moves by its own.
    :param speed: How much faster than filmed to play it, for slow-motion videos (4 for 120 frames a
        second shown at 30).
    :param first_frame: Where the action starts.
    :param simplify: Keep only the keys the movement needs, which is easier to edit by hand.
    :param name: The action's name (default the video's).
    :return: The ``action``'s and ``armature``'s names; the ``frames`` it covers; ``stands``, how many
        times each foot is put down; the camera's ``tilt``; ``foot_slide``, the farthest a standing foot moves in metres;
        ``warnings`` in words, and ``sheet``, the picture of what was followed.
    :raises ValueError: For an unknown id, a video that is not DONE, or a character whose bones cannot be
        told (``mocap.characterize``).
    """
    folder = _find(job)
    state = _jobs.read(folder)
    if state["state"] != "DONE":
        raise ValueError(f"the video {job} is {state['state']}" + (f": {state['error']}" if state.get("error") else "")
                         + ("" if state["state"] in _jobs.ENDED else ": wait until it is DONE"))
    target = _character(armature)
    if target is not None:
        _ = _mocap.characterize(target)  # says what is missing before anything is made
    path = _choice("path", path, _mocap.ROOT_MOTION)
    first = whole(first_frame, "first_frame", low=-100_000, high=1_000_000)
    label = name.strip()[:60] if name else str(state["options"]["name"])
    scene = bpy.context.scene
    fps = scene.render.fps / scene.render.fps_base
    with np.load(folder / "points.npz") as held:
        video_fps, size = float(held["fps"]), (int(held["size"][0]), int(held["size"][1]))
        movement = landmarks.solve(
            held["world"], held["image"], held["visibility"], fps=video_fps, size=size, out_fps=fps,
            smoothing=number(smoothing, "smoothing", low=0.0, high=1.0),
            tilt=None if tilt is None else number(tilt, "tilt", low=-89.0, high=89.0),
            lens=number(lens, "lens", low=8.0, high=400.0), moving_camera=bool(moving_camera),
            height=None if height is None else number(height, "height", low=0.3, high=4.0),
            speed=number(speed, "speed", low=0.05, high=20.0))
    if path != "SCALED" and target is None:
        movement.hips[:, :2] = 0.0
        if path == "NONE":
            movement.hips[:, 2] = np.median(movement.hips[:, 2])
    figure = _figure(movement, label if target is None else f"{label} (video)")
    made: list[bpy.types.Action] = []
    try:
        action = _keyed(figure, movement, label if target is None else f"{label} (video)", first)
        made.append(action)
        if target is not None:
            motion = cast("Literal['SCALED', 'IN_PLACE', 'NONE']", path)
            action = _mocap.retarget(figure, target, action, root_motion=motion, name=label)
            made.append(action)
        obj = figure if target is None else target
        slide = _feet(obj, action, movement, first, lock=lock_feet and path == "SCALED")
        if simplify:
            _ = _mocap.reduce_keys(action)
    except BaseException:
        for each in made:
            bpy.data.actions.remove(each)
        _remove(figure)
        raise
    if target is not None:
        bpy.data.actions.remove(made[0])
        _remove(figure)
    last = first + len(movement.hips) - 1
    scene.frame_end = max(scene.frame_end, last)
    action["agent_video"] = folder.name
    if target is None:
        obj["agent_video"] = folder.name
    shown = _shown(state)
    return {"action": action.name, "armature": obj.name, "frames": [first, last],
            "stands": {side: len(runs) for side, runs in movement.stands.items()}, "tilt": round(movement.tilt, 1),
            "foot_slide": slide, "warnings": [*shown["warnings"], *_said(movement, fps)], "sheet": shown["sheet"]}


def _feet(obj: bpy.types.Object, action: bpy.types.Action, movement: landmarks.Movement, first: int, *,
          lock: bool) -> float | None:
    """Hold the standing feet to the floor; how far one of them still slides, in metres."""
    found = _mocap.characterize(obj)
    contacts = {foot: [(a + first, b + first) for a, b in runs] for side, runs in movement.stands.items()
                if runs and (foot := found.bone(f"foot_{side}")) is not None}
    if not lock or not contacts or not movement.legs_seen:
        return None
    report = _mocap.foot_lock(obj, action, contacts, blend=max(2, round(0.1 * movement.fps)),
                              lower_hips=True, floor=0.0)
    return round(max(float(foot["slide_after"]) for foot in report.values()), 4)
