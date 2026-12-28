# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Pictures to 3D models on this computer's own graphics card, without a paid service: Pixal3D, run
by the ``agent_generator`` package in programs of its own, so Blender stays free (and can even be
closed) while a model is made.

``start`` begins a generation and returns at once; ``status`` tells how far it is; ``load`` puts
the finished model into the open file. From one picture the sides it does not show are a guess:
two to four pictures of the same object (front, left, back, right) leave less to guess.

The person has to set the generator up once (13 GB to download, licences to agree to): in the
3D view's sidebar, Agent tab, Picture to 3D panel, or in a terminal. ``ready`` says whether it is.
"""

from __future__ import annotations

__all__ = ("FINISHES", "QUALITIES", "VIEWS", "cancel", "jobs", "load", "ready", "start", "status")

import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import agent_generator.jobs as _jobs
import bpy
from agent_generator import places as _places
from agent_generator import setup as _setup
from agent_generator import workflow as _workflow
from mathutils import Vector

from . import image as _image
from . import job as _job
from ._numbers import number, whole
from ._result import returns
from .ingest import KINDS
from .schema import suggest

#: The sides a picture can show.
VIEWS = _workflow.VIEWS
#: ``DRAFT``: quicker and coarser; ``STANDARD``: the model's full detail, 4096 px textures.
QUALITIES = tuple(_workflow.QUALITIES)
#: ``RAW``: as generated, dense triangles, upright on the ground; ``GAME_READY``: rebuilt with clean
#: quads, UVs and textures by ``agent.ingest`` (a character also rigged and skinned).
FINISHES = ("RAW", "GAME_READY")
#: Picture files the generator reads as they are; others go through Blender to a PNG.
_READ = frozenset((".png", ".jpg", ".jpeg", ".webp"))
#: A subject this near to the picture's edge, as a share of its side, is cut off there.
_AT_EDGE = 0.002
_WARNINGS = {
    "too_small": "it is small: under 512 pixels on its shorter side, detail will be missing",
    "touches_edge": "the subject touches the picture's edge: what is cut off is guessed",
    "too_small_subject": "the subject fills little of the picture: crop closer for more detail",
}


@returns("ready", "reason", "download_gb", "views")
def ready() -> dict[str, Any]:
    """
    Whether the generator is set up on this computer.

    :return: ``ready``; ``reason``, what is missing in words (None when nothing is); how many
        ``download_gb`` its setup would take; ``views``, whether several pictures of one object can
        be used too (a model of its own, 5.6 GB, that the setup offers).
    """
    missing = _setup.check()
    if missing is not None and _setup.unsupported() is None:
        missing += (": the person can do that in the 3D view's sidebar, Agent tab, Picture to 3D panel, or with "
                    f"python3 {Path(_setup.__file__).parent} setup")
    return {"ready": missing is None, "reason": missing, "views": _setup.check(("views",)) is None,
            "download_gb": round(_setup.needed()["download"] / 1e9, 1)}


def _choice(name: str, value: object, choices: Sequence[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}, not {value!r}{suggest(str(value), choices)}")
    return value


def _source(view: str, picture: object) -> bpy.types.Image | Path:
    """The picture as an image of this file, or a file that is there."""
    if isinstance(picture, bpy.types.Image):
        return picture
    if isinstance(picture, Path) or (isinstance(picture, str) and picture):
        held = bpy.data.images.get(picture) if isinstance(picture, str) else None
        if held is not None:
            return held
        path = Path(bpy.path.abspath(str(picture))).expanduser().absolute()
        if path.is_file():
            return path
        raise ValueError(f"the {view} picture {str(picture)!r} is neither a file nor an image in this file"
                         f"{suggest(str(picture), bpy.data.images.keys())}")
    raise TypeError(f"the {view} picture must be a file's path or an image, not {type(picture).__name__}")


def _views(pictures: object) -> dict[str, bpy.types.Image | Path]:
    if not isinstance(pictures, Mapping):
        return {"front": _source("front", pictures)}
    given = cast("Mapping[object, object]", pictures)
    for view in given:
        _ = _choice("a picture's side", view, VIEWS)
    if not given:
        raise ValueError(f"pictures holds none: give one or more of {', '.join(VIEWS)}")
    return {view: _source(view, given[view]) for view in VIEWS if view in given}


def _is_changed(image: bpy.types.Image) -> bool:
    """Whether the image is not what its file holds (painted on, generated, packed)."""
    return image.is_dirty or image.source != 'FILE' or image.packed_file is not None


def _put(source: bpy.types.Image | Path, folder: Path, view: str) -> str:
    """Copy the picture into the job's folder; its file name there."""
    if isinstance(source, bpy.types.Image):
        path = Path(bpy.path.abspath(source.filepath, library=source.library)) if source.filepath else Path()
        if not _is_changed(source) and path.is_file():
            source = path
    if isinstance(source, Path) and source.suffix.lower() in _READ:
        name = view + source.suffix.lower()
        _ = shutil.copyfile(source, folder / name)  # as it is: ComfyUI minds a photo's rotation
        return name
    _ = _image.write(folder / f"{view}.png", _image.read(source, origin="TOP"), origin="TOP")
    return f"{view}.png"


def _name(name: object, first: bpy.types.Image | Path) -> str:
    if name is None:
        stem = first.stem if isinstance(first, Path) else Path(first.name).stem
        return bpy.path.clean_name(stem)[:40] or "Generated"
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"name must be text, not {name!r}")
    return name.strip()[:60]


@returns("job", "state", "message", "warnings", "folder")
def start(
    pictures: str | Path | bpy.types.Image | Mapping[str, str | Path | bpy.types.Image],
    *,
    quality: str = "STANDARD",
    finish: str = "RAW",
    kind: str = "PROP",
    height: float | None = None,
    faces: int | None = None,
    target_faces: int = 12000,
    seed: int = 0,
    name: str | None = None,
) -> dict[str, Any]:
    """
    Start making a 3D model of what the pictures show, in the background.

    :param pictures: One picture (its path, or an image of this file, or that image's name), or by
        the side each shows, two to four of the same object at the same size: ``{"front": ...,
        "left": ..., "back": ..., "right": ...}`` (its own left and right). The subject is cut out
        of the background by itself; a picture with transparency is cut out by that.
    :param quality: One of ``QUALITIES``.
    :param finish: One of ``FINISHES``.
    :param kind: For ``GAME_READY``: ``"PROP"``, or ``"CHARACTER"`` to have it rigged too.
    :param height: Its height in metres; None: its longest side is about 1 m.
    :param faces: The most triangles of the generated mesh; None: 200,000 for a DRAFT, 700,000 for
        STANDARD.
    :param target_faces: For ``GAME_READY``: quads in the rebuilt mesh.
    :param seed: Another number makes another model of the same pictures.
    :param name: The model's name; None: the picture's.
    :return: ``job``, the id ``status``, ``load`` and ``cancel`` take, its ``state`` and
        ``message``, ``warnings`` about the pictures, and its ``folder``.
    :raises RuntimeError: When the generator is not set up (``ready``).
    :raises ValueError: For bad options, or a picture with no subject.
    """
    options: dict[str, Any] = {
        "quality": _choice("quality", quality, QUALITIES), "finish": _choice("finish", finish, FINISHES),
        "kind": _choice("kind", kind, KINDS),
        "height": None if height is None else number(height, "height", low=0.001, high=100_000.0),
        "faces": None if faces is None else whole(faces, "faces", low=1000, high=5_000_000),
        "target_faces": whole(target_faces, "target_faces", low=100, high=1_000_000),
        "seed": whole(seed, "seed", low=0, high=2**53),
    }
    sources = _views(pictures)
    options["name"] = _name(name, next(iter(sources.values())))
    missing = _setup.check(("views",) if len(sources) > 1 else ("single",))
    if missing is not None and _setup.unsupported() is not None:
        raise RuntimeError(missing)
    if missing is not None:
        raise RuntimeError(f"{missing}: the person can do that in the 3D view's sidebar, Agent tab, Picture to 3D "
                           f"panel, or with python3 {Path(_setup.__file__).parent} setup --views")
    folder = _jobs.create({})
    try:
        files = {view: _put(source, folder, view) for view, source in sources.items()}
        seen = {view: _image.framing(folder / file, margin=_AT_EDGE) for view, file in files.items()}
        warnings: list[str] = []
        for view, found in seen.items():
            if "no_subject" in found["problems"]:
                raise ValueError(f"the {view} picture shows nothing: it is one plain colour, or all transparent")
            warnings += [f"{view}: {_WARNINGS[problem]}" for problem in found["problems"] if problem in _WARNINGS]
        # A picture barely transparent anywhere (a soft corner, say) is not cut out by that.
        options.update(pictures=files, blender=bpy.app.binary_path,
                       cut_out={view: found["alpha"] and found["subject_share"] < 0.999 for view, found in seen.items()})
        state = _jobs.read(folder)
        _ = state.pop("folder")
        _jobs.write(folder, {**state, "options": options, "warnings": warnings})
        _ = _jobs.spawn("run", folder, python=str(_places.python()))
    except BaseException:
        shutil.rmtree(folder)
        raise
    return {"job": folder.name, "state": "QUEUED", "message": "Starting", "warnings": warnings, "folder": str(folder)}


def _shown(state: Mapping[str, Any]) -> dict[str, Any]:
    result = cast("dict[str, Any]", state.get("result") or {})
    return {"job": state["id"], "name": state["options"].get("name", ""), "state": state["state"],
            "progress": state["progress"], "message": state["message"], "seconds_left": state.get("seconds_left"),
            "error": state.get("error"), "warnings": [*state.get("warnings", []), *result.get("warnings", [])],
            "failed_step": result.get("failed_step"), "glb": state.get("glb"), "faces": result.get("faces"),
            "size": result.get("size"), "folder": state["folder"]}


@returns("job", "name", "state", "progress", "message", "seconds_left", "error", "warnings", "failed_step", "glb",
         "faces", "size", "folder")
def status(job: str) -> dict[str, Any]:
    """
    How far a generation is.

    :param job: Its id, from ``start`` or ``jobs``.
    :return: ``state``: QUEUED, WAITING (something else uses the graphics card), RUNNING, DONE,
        FAILED or CANCELLED; ``progress`` (0 to 1) and ``message``; ``seconds_left``, an estimate
        from the last run of the same quality, else None; ``error``; ``warnings``; ``failed_step``,
        when DONE the step of making it ready for games (``agent.ingest.STEPS``) that did not work
        out, else None: the model is as it was before that step, and lacks what comes after;
        ``glb``, the model as generated, once there is one; and when DONE its ``faces`` and ``size``
        in metres.
    :raises ValueError: For an unknown id.
    """
    return _shown(_jobs.read(_jobs.find(job)))


def jobs(limit: int = 20) -> list[dict[str, Any]]:
    """The latest generations of this computer, newest first, each as ``status`` gives it."""
    return [_shown(state) for state in _jobs.recent(whole(limit, "limit", low=1))]


@returns("job", "name", "state", "progress", "message", "seconds_left", "error", "warnings", "failed_step", "glb",
         "faces", "size", "folder")
def cancel(job: str) -> dict[str, Any]:
    """Stop a generation and return its ``status``; one that has ended is left as it is."""
    return _shown(_jobs.cancel(_jobs.find(job)))


@returns("objects", "object", "faces", "size")
def load(job: str, *, location: Sequence[float] | None = None) -> dict[str, Any]:
    """
    Put a finished model into the open file, in the active collection. It can be loaded again,
    here or in another file.

    :param job: Its id.
    :param location: Where its bottom centre goes; None: the world's origin.
    :return: ``objects``, the names of the objects added; ``object``, the model itself; its
        ``faces`` and ``size``.
    :raises ValueError: For an unknown id, or a generation that is not DONE.
    """
    folder = _jobs.find(job)
    state = _jobs.read(folder)
    if state["state"] != "DONE":
        raise ValueError(f"generation {job} is {state['state']}" + (f": {state['error']}" if state.get("error") else "")
                         + ("" if state["state"] in _jobs.ENDED else ": wait until it is DONE"))
    at = None if location is None else Vector([number(value, "location") for value in location])
    if at is not None and len(at) != 3:
        raise ValueError(f"location must be three numbers, not {len(at)}")
    result = state["result"]
    names = _job.load(str(folder / Path(result["blend"]).name))
    added = [bpy.data.objects[name] for name in names]
    if at is not None:
        for obj in added:
            if obj.parent is None:
                obj.location += at
    # A name taken in this file gets a number: the model is the one whose mesh came by its name.
    main = next(obj for obj in added if obj.name.split(".")[0] == result["object"].split(".")[0]
                and obj.type == 'MESH')
    main["agent_generated"] = folder.name
    return {"objects": names, "object": main.name, "faces": result["faces"], "size": result["size"]}
