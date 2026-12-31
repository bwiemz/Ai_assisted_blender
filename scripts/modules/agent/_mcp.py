# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Entry points for BlenderAgent's MCP server (``tools/agent/mcp_server``), called over the
Agent MCP Bridge. Every function takes and returns JSON-compatible values and refers to data
by name, so a tool call is one line of generated code; errors are raised as exceptions whose
last traceback line is the message the client sees.
"""

from __future__ import annotations

import base64
import os
import shutil
import struct
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import bpy

from . import checkpoint as _checkpoint
from . import contact as _contact
from . import critique as _critique
from . import docs as _docs
from . import generate as _generate
from . import health as _health
from . import image as _image
from . import library as _library
from . import loop as _loop
from . import memory as _memory
from . import reference as _reference
from . import render as _render
from . import schema as _schema
from . import skin as _skin
from . import snapshot as _snapshot
from . import style as _style
from . import video_motion as _video_motion
from ._numbers import whole

__all__ = (
    "animal",
    "api_reference",
    "break_export",
    "break_thing",
    "build_node_tree",
    "checkpoint",
    "checkup",
    "composition",
    "contact",
    "create",
    "critique_packet",
    "critique_submit",
    "diagnostic_sheet",
    "encoder_panels",
    "film_strip",
    "find_space",
    "formation",
    "furnish",
    "generate_cancel",
    "generate_load",
    "generate_start",
    "generate_status",
    "hand_do",
    "hand_film",
    "hand_guide",
    "hand_look",
    "hand_undo",
    "image_framing",
    "landmark",
    "landscape_build",
    "landscape_cave",
    "landscape_change",
    "landscape_extend",
    "landscape_layer",
    "landscape_lock",
    "landscape_path",
    "landscape_regenerate",
    "landscape_survey",
    "landscape_walk",
    "library_search",
    "light",
    "look",
    "loop_abandon",
    "loop_begin",
    "loop_decide",
    "loop_rebase",
    "loop_step",
    "loop_take_regeneration",
    "material",
    "memory",
    "mesh_health",
    "node_schema",
    "pairwise_packet",
    "pairwise_resolve",
    "people",
    "play",
    "pointed_at",
    "qa_sheet",
    "recipe_make",
    "recipe_save",
    "recipes",
    "reference_match",
    "render",
    "resolve_object",
    "rna_schema",
    "ruin",
    "scene_map",
    "shots",
    "snapshot",
    "styles",
    "sync",
    "take_shot",
    "talk",
    "town_district",
    "walk",
)

#: Largest contact sheet returned to a client, in pixels (keeps MCP messages small).
_MAX_SHEET_PIXELS = 4_000_000


def _check_choice(name: str, value: object, choices: Sequence[str]) -> None:
    """ValueError naming ``name`` unless ``value`` is one of ``choices`` (MCP callers send any JSON)."""
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(repr(c) for c in choices)}, not {value!r}")


def _check_int_range(name: str, value: object, low: int, high: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an int from {low} to {high}, not {value!r}")


def _absolute(what: str, value: object) -> str:
    """``value`` if it is an absolute path, else a TypeError or ValueError naming ``what``."""
    if not isinstance(value, str):
        raise TypeError(f"{what} must be an absolute path, not {type(value).__name__}")
    if not os.path.isabs(value):
        raise ValueError(f"{what} must be an absolute path, not {value!r}")
    return value


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_pixels(png: bytes) -> int:
    """Width x height of a PNG, from its header; a ValueError for bytes that are not one (empty, or
    cut short before the header)."""
    if len(png) < 24 or not png.startswith(_PNG_SIGNATURE):
        raise ValueError(f"not a PNG ({len(png)} bytes)")
    width, height = struct.unpack(">II", png[16:24])
    return int(width) * int(height)


def _names(what: str, value: object) -> list[str]:
    """
    A list of names from a client: one string stands for itself (not its letters); anything but
    strings is a TypeError naming ``what``.
    """
    if isinstance(value, str):
        return [value]
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{what} must be a list of names, not {type(value).__name__}")
    items = list(cast("Sequence[object]", value))
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"{what} must hold names (strings), not {type(item).__name__} {item!r}")
    return cast("list[str]", items)


def resolve_object(name: str) -> bpy.types.Object:
    """The object called ``name``; ValueError listing close names when there is none."""
    if not isinstance(cast(object, name), str):
        raise TypeError(f"an object name must be a string, not {type(name).__name__} {name!r}")
    obj = bpy.data.objects.get(name)
    if obj is None:
        names = list(bpy.data.objects.keys())
        raise ValueError(f"no object named {name!r}{_schema.suggest(name, names)}")
    return obj


def mesh_health(
    object_name: str,
    *,
    evaluated: bool = True,
    uv_map: str | None = None,
    check_uv: bool = True,
    texture_size: int = 0,
    self_intersections: bool = True,
    max_pairs: int = 100,
) -> dict[str, Any]:
    """``agent.health.report`` for the object called ``object_name``."""
    return _health.report(
        resolve_object(object_name),
        evaluated=evaluated,
        uv_map=uv_map,
        check_uv=check_uv,
        texture_size=texture_size,
        self_intersections=self_intersections,
        max_pairs=max_pairs,
    )


def snapshot(
    objects: Sequence[str],
    *,
    views: Sequence[str] = _snapshot.DEFAULT_VIEWS,
    modes: Sequence[str] = ("CLAY",),
    size: int = 384,
    wire: bool = True,
    attribute: str | None = None,
    uv_map: str | None = None,
    matcap: str = "CLAY",
) -> dict[str, Any]:
    """
    A contact sheet (one row per mode, one column per view) as base64 PNG. Views are
    ``agent.snapshot`` views (names or ``"az<deg>el<deg>"``) and turntable presets.

    :return: {"png_base64", "width", "height", "cells": [[view, mode], ...], "wire_skipped",
        "wire_notes"}: ``wire_skipped`` names the objects drawn without their wire in some view,
        where it would cover them: their median edge is shorter than
        ``agent.snapshot.WIRE_MIN_EDGE_PX`` on screen, or they have more edges than a cell has
        pixels. ``wire_notes`` gives each one's ``median_edge_px`` (the shortest over those
        views; None when not measured) and ``views_skipped``.
    """
    objects, modes = _names("objects", objects), _names("modes", modes)
    views = _snapshot.resolve_views(_names("views", views))
    if not objects:
        raise ValueError("objects is empty; give at least one object name")
    if size < 32:
        raise ValueError(f"size {size} is too small (minimum 32)")
    cells = max(1, len(views)) * max(1, len(modes))
    if cells * size * size > _MAX_SHEET_PIXELS:
        raise ValueError(f"{len(modes)} modes x {len(views)} views at {size} px exceeds "
                         f"{_MAX_SHEET_PIXELS} pixels; lower size or ask for fewer views")
    resolved = [resolve_object(name) for name in objects]
    fd, name = tempfile.mkstemp(suffix=".png", prefix="agent_snapshot_")
    os.close(fd)
    path = Path(name)
    try:
        info = _snapshot.multiview(resolved, views=views, modes=modes, size=size, wire=wire,
                                   attribute=attribute, uv_map=uv_map, filepath=str(path), matcap=matcap)
        png = path.read_bytes()
    finally:
        path.unlink(missing_ok=True)
    return {
        "png_base64": base64.b64encode(png).decode("ascii"),
        "width": info["width"],
        "height": info["height"],
        "cells": info["cells"],
        "wire_skipped": info["wire_skipped"],
        "wire_notes": info["wire_notes"],
    }


def diagnostic_sheet(
    objects: Sequence[str],
    *,
    views: str | Sequence[str] = "TURNTABLE_8",
    passes: Sequence[str] = _snapshot.DIAGNOSTIC_PASSES,
    size: int = 256,
    part: str | None = None,
    matcap: str = "CLAY",
) -> dict[str, Any]:
    """
    ``agent.snapshot.diagnostic_sheet`` of ``objects`` (one row per pass, one column per view,
    labelled; part numbers in the PARTS row) as base64 PNG.

    :return: {"png_base64", "width", "height", "views", "passes", "legend": {number: part name},
        "notes"}.
    """
    objects, passes = _names("objects", objects), _names("passes", passes)
    views = _snapshot.resolve_views(_names("views", views))
    if not objects:
        raise ValueError("objects is empty; give at least one object name")
    if size < 32:
        raise ValueError(f"size {size} is too small (minimum 32)")
    if max(1, len(views)) * max(1, len(passes)) * size * size > _MAX_SHEET_PIXELS:
        raise ValueError(f"{len(passes)} passes x {len(views)} views at {size} px exceeds {_MAX_SHEET_PIXELS} "
                         "pixels; lower size or ask for fewer views or passes")
    resolved = [resolve_object(name) for name in objects]
    fd, name = tempfile.mkstemp(suffix=".png", prefix="agent_diagnostic_")
    os.close(fd)
    path = Path(name)
    try:
        info = _snapshot.diagnostic_sheet(resolved, views=views, passes=passes, size=size, part=part, matcap=matcap,
                                          filepath=str(path))
        png = path.read_bytes()
    finally:
        path.unlink(missing_ok=True)
    return {"png_base64": base64.b64encode(png).decode("ascii"), "width": info["width"], "height": info["height"],
            "views": info["views"], "passes": info["passes"], "legend": info["legend"], "notes": info["notes"]}


def encoder_panels(
    objects: Sequence[str],
    *,
    folder: str,
    views: str | Sequence[str] = "TURNTABLE_8",
    passes: Sequence[str] = _snapshot.ENCODER_PASSES,
    size: int = 256,
) -> dict[str, Any]:
    """
    ``agent.snapshot.panels`` of ``objects``: one unlabelled PNG per pass and view in ``folder``
    (an absolute path), listed in its ``panels.json``, for the critic's encoders.

    :return: {"folder", "listing", "panels": [{"path", "view", "pass"}], "views", "passes", "notes"}.
    """
    objects, passes = _names("objects", objects), _names("passes", passes)
    views = _snapshot.resolve_views(_names("views", views))
    if not objects:
        raise ValueError("objects is empty; give at least one object name")
    _ = _absolute("folder", folder)
    _check_int_range("size", size, 32, 1024)
    resolved = [resolve_object(name) for name in objects]
    return dict(_snapshot.panels(resolved, views=views, passes=passes, size=size, folder=folder))


def critique_packet(
    objects: Sequence[str],
    *,
    questions: Sequence[str] | None = None,
    part: str | None = None,
    concept: str | None = None,
    lookdev: str | Sequence[Mapping[str, str]] | None = None,
    size: int = 256,
    asset_id: str | None = None,
) -> dict[str, Any]:
    """
    ``agent.critique.packet`` of ``objects`` (names), kept in the label store's ``critiques``,
    with its sheet as base64 PNG. Picture paths (``concept``, ``lookdev``) are absolute.
    ``asset_id``: the id the critique is recorded under (None: the asset's, as ``packet`` says).

    :return: The packet's keys ("sheet", "questions", "schema", "parts", "asset_id", "packet",
        "skipped") and "png_base64".
    """
    objects = _names("objects", objects)
    if not objects:
        raise ValueError("objects is empty; give at least one object name")
    if concept is not None:
        _ = _absolute("concept", concept)
    _lookdev_files(lookdev)
    _check_int_range("size", size, 32, 512)
    resolved = [resolve_object(name) for name in objects]
    found = dict(_critique.packet(resolved, questions=questions, part=part, concept=concept, lookdev=lookdev,
                                  size=size, asset_id=asset_id))
    png = Path(found["sheet"]["path"]).read_bytes()
    if _png_pixels(png) > _MAX_SHEET_PIXELS:
        shutil.rmtree(Path(found["packet"]).parent, ignore_errors=True)
        raise ValueError(f"the sheet's {len(found['sheet']['panels'])} panels at {size} px exceed "
                         f"{_MAX_SHEET_PIXELS} pixels; lower size or ask fewer questions")
    return {**found, "png_base64": base64.b64encode(png).decode("ascii")}


def critique_submit(packet: str, answer: Mapping[str, Any]) -> dict[str, Any]:
    """
    ``agent.critique.submit``: check ``answer`` against the packet at ``packet`` (its absolute
    ``packet.json`` path) and record it in the label store.

    :return: {"answers", "critique"}.
    """
    return dict(_critique.submit(_absolute("packet", packet), answer))


def pairwise_packet(a: str, b: str, question: str) -> dict[str, Any]:
    """
    ``agent.critique.pair`` of the pictures at ``a`` and ``b`` (absolute paths), kept in the label
    store's ``pairs``, each order's image as base64 PNG.

    :return: {"a", "b", "question", "path", "packets": [{"order", "left", "right", "image",
        "question", "schema", "png_base64"}]}.
    """
    found = dict(_critique.pair(_absolute("a", a), _absolute("b", b), question))
    packets: list[dict[str, Any]] = []
    for each in cast("list[dict[str, Any]]", found["packets"]):
        png = Path(each["image"]).read_bytes()
        if _png_pixels(png) > _MAX_SHEET_PIXELS:
            shutil.rmtree(Path(found["path"]).parent, ignore_errors=True)
            raise ValueError(f"the pair's images exceed {_MAX_SHEET_PIXELS} pixels; give smaller pictures")
        packets.append({**each, "png_base64": base64.b64encode(png).decode("ascii")})
    return {**found, "packets": packets}


def pairwise_resolve(pair: str, answer_ab: Mapping[str, Any], answer_ba: Mapping[str, Any]) -> dict[str, Any]:
    """
    ``agent.critique.resolve`` of the pair at ``pair`` (its absolute ``pair.json`` path).

    :return: {"winner": "A" | "B" | None, "consistent"}.
    """
    return dict(_critique.resolve(_absolute("pair", pair), answer_ab, answer_ba))


def _png(path: object, what: str) -> str:
    """The PNG at ``path`` as base64, refused when it is larger than a client should be sent."""
    png = Path(str(path)).read_bytes()
    try:
        pixels = _png_pixels(png)
    except ValueError as error:
        raise ValueError(f"{what}: {path} is {error}") from None
    if pixels > _MAX_SHEET_PIXELS:
        raise ValueError(f"{what} exceeds {_MAX_SHEET_PIXELS} pixels; lower size")
    return base64.b64encode(png).decode("ascii")


def _concept_files(concept: object) -> None:
    """A concept's views are files on this machine: their paths must be absolute."""
    if not isinstance(concept, Mapping):
        return
    for view, value in cast("Mapping[str, object]", concept).items():
        masks = cast("Mapping[str, object]", value) if isinstance(value, Mapping) else {"all": value}
        for region, path in masks.items():
            if isinstance(path, str):
                _ = _absolute(f"concept[{view!r}][{region!r}]", path)


def _lookdev_files(lookdev: object) -> None:
    """Lookdev renders (a gym.json, or a list of {"path", "view"}) are files: their paths must be absolute."""
    if isinstance(lookdev, str):
        _ = _absolute("lookdev", lookdev)
    elif isinstance(lookdev, (list, tuple)):
        for index, item in enumerate(cast("Sequence[object]", lookdev)):
            if isinstance(item, Mapping) and isinstance(cast("Mapping[str, object]", item).get("path"), str):
                _ = _absolute(f"lookdev[{index}].path", cast("Mapping[str, object]", item)["path"])


def _encoded(target: dict[str, Any], key: str, path: object, what: str) -> None:
    """Put the PNG at ``path`` in ``target[key]`` as base64; one that cannot be sent (gone, or too
    large) is named in ``key`` with ``_error`` for ``_base64`` instead. A loop's pictures are drawn
    by the call that changes its state, so they are read after it: a picture failing then must not
    hide that the call was made (its result names the files)."""
    try:
        target[key] = _png(path, what)
    except (OSError, ValueError) as error:
        target[key.removesuffix("_base64") + "_error"] = str(error)


def _with_sheets(found: Mapping[str, Any]) -> dict[str, Any]:
    """A loop's result with its close-ups and its packet's sheet as base64 PNG ("closeups_png_error"
    and "png_error" in their place when one cannot be sent)."""
    result = dict(found)
    if result.get("closeups"):
        _encoded(result, "closeups_png_base64", result["closeups"], "the close-ups")
    packet = result.get("packet")
    if isinstance(packet, Mapping):
        _encoded(result, "png_base64", cast("Mapping[str, Any]", packet)["sheet"]["path"], "the packet's sheet")
    return result


def loop_begin(
    objects: Sequence[str],
    part: str,
    *,
    max_tries: int = 4,
    concept: Mapping[str, Any] | None = None,
    lookdev: str | Sequence[Mapping[str, str]] | None = None,
    tier: str | None = None,
    kind: str | None = None,
    size: int = 192,
) -> dict[str, Any]:
    """
    ``agent.loop.begin`` on ``part`` of ``objects`` (names), its pictures in the label store's
    ``loops``. Concept and lookdev paths are absolute.

    :return: {"loop", "packet", "checkpoint", "closeups", "closeups_png_base64", "png_base64"}
        (the packet's sheet); a picture that cannot be sent gives "closeups_png_error" or
        "png_error" in place of its base64, as the loop has begun.
    """
    names = _names("objects", objects)
    if not names:
        raise ValueError("objects is empty; give at least one object name")
    _concept_files(concept)
    _lookdev_files(lookdev)
    _check_int_range("size", size, 32, 256)
    resolved = [resolve_object(name) for name in names]
    return _with_sheets(_loop.begin(resolved, part, max_tries=max_tries, concept=concept, lookdev=lookdev,
                                    tier=tier, kind=kind, size=size))


def loop_step(loop: str, critique: Mapping[str, Any]) -> dict[str, Any]:
    """
    ``agent.loop.step``: one try at the flaw ``critique`` (the answer to the loop's packet) names.

    :return: {"applied", "pair", "gates", "regenerate", "done", "reason", "rivals", "packet",
        "verdict"}; the pair's packets each with "png_base64" ("png_error" when it cannot be sent:
        the step was taken and waits), and so the result, for the second look's packet.
    """
    return _with_sheets(_with_pair(dict(_loop.step(loop, critique))))


def _with_pair(found: dict[str, Any]) -> dict[str, Any]:
    """A step's result with its pair's packets each carrying "png_base64" ("png_error" when it cannot
    be sent)."""
    pair = found.get("pair")
    if isinstance(pair, Mapping):
        packets: list[dict[str, Any]] = []
        for each in cast("list[dict[str, Any]]", cast("Mapping[str, Any]", pair)["packets"]):
            packet = dict(each)
            _encoded(packet, "png_base64", each["image"], f"the pair's {each['order']} image")
            packets.append(packet)
        found["pair"] = {**pair, "packets": packets}
    return found


def loop_take_regeneration(loop: str) -> dict[str, Any]:
    """
    ``agent.loop.take_regeneration``: judge the regeneration the loop's step asked for, as a pair
    of the part as it was and as it is.

    :return: As :func:`loop_step`.
    """
    return _with_pair(dict(_loop.take_regeneration(loop)))


def loop_decide(loop: str, answer_ab: Mapping[str, Any], answer_ba: Mapping[str, Any]) -> dict[str, Any]:
    """
    ``agent.loop.decide``: keep or roll back the loop's waiting step.

    :return: {"kept", "reason", "tries", "done", "packet"}, and "png_base64" (the next packet's
        sheet; "png_error" when it cannot be sent, as the step was decided) unless done.
    """
    return _with_sheets(_loop.decide(loop, answer_ab, answer_ba))


def loop_rebase(loop: str) -> dict[str, Any]:
    """
    ``agent.loop.rebase``: the scene as it is becomes the loop's base, unjudged (a person's own
    edit); refused on a Gate 1 regression or while a regeneration waits.

    :return: As :func:`loop_begin`.
    """
    return _with_sheets(_loop.rebase(loop))


def loop_abandon(loop: str) -> dict[str, Any]:
    """
    ``agent.loop.abandon``: restore the loop's base (unless a paid regeneration waits to be
    judged: that stays in the scene) and end it.

    :return: {"loop", "status", "tries", "restored"}.
    """
    return dict(_loop.abandon(loop))


def qa_sheet(
    kind: Literal["poses", "expressions"],
    objects: Sequence[str],
    *,
    armature: str | None = None,
    size: int = 320,
) -> dict[str, Any]:
    """
    A labelled QA sheet as base64 PNG: ``agent.snapshot.poses`` (every ``skin.ROM_HUMANOID`` pose
    of the skinned ``objects`` on ``armature``) or ``agent.snapshot.expressions`` (each shape key
    of ``objects[0]`` alone).

    :return: {"png_base64", "width", "height", "panels"} (and "omitted" for expressions).
    """
    objects = _names("objects", objects)
    if armature is not None and not isinstance(cast(object, armature), str):
        raise TypeError(f"armature must be the name of the armature object, not {type(armature).__name__}")
    if not objects:
        raise ValueError("objects is empty; give at least one object name")
    _check_choice("kind", kind, ("poses", "expressions"))
    _check_int_range("size", size, 32, 1024)
    resolved = [resolve_object(name) for name in objects]
    if kind == "poses":
        if armature is None:
            raise ValueError("kind 'poses' needs armature: the name of the armature object")
        rig = resolve_object(armature)
        cells = len(_skin.ROM_HUMANOID)
    else:
        rig = None
        key = getattr(resolved[0].data, "shape_keys", None)
        cells = min(24, max(0, len(key.key_blocks) - 1)) if isinstance(key, bpy.types.Key) else 0
    if cells * size * size > _MAX_SHEET_PIXELS:
        raise ValueError(f"{cells} cells at {size} px exceed {_MAX_SHEET_PIXELS} pixels; lower size")
    fd, name = tempfile.mkstemp(suffix=".png", prefix="agent_qa_")
    os.close(fd)
    path = Path(name)
    try:
        if rig is not None:
            info = _snapshot.poses(resolved, rig, size=size, filepath=str(path))
        else:
            info = _snapshot.expressions(resolved[0], size=size, filepath=str(path))
        png = path.read_bytes()
    finally:
        path.unlink(missing_ok=True)
    numbers = {key: value for key, value in info.items() if key != "filepath"}
    return {"png_base64": base64.b64encode(png).decode("ascii"), **numbers}


def reference_match(objects: Sequence[str], reference_path: str, views: Sequence[str] | None = None
                    ) -> dict[str, Any]:
    """
    ``agent.reference.match`` of ``objects`` against the turnaround sheet at ``reference_path``,
    its overlay as base64 PNG.

    :return: {"png_base64", "views", "mean_iou", "height_m"}.
    """
    objects = _names("objects", objects)
    views = _names("views", views) if views is not None else None
    if not objects:
        raise ValueError("objects is empty; give at least one object name")
    if not isinstance(reference_path, str) or not reference_path:  # pyright: ignore[reportUnnecessaryIsInstance] (clients send any JSON)
        raise ValueError(f"reference_path must be the path of an image file, not {reference_path!r}")
    sheet = Path(reference_path).expanduser()
    if not sheet.is_file():
        raise ValueError(f"reference_path {reference_path!r} is not a file")
    resolved = [resolve_object(name) for name in objects]
    fd, name = tempfile.mkstemp(suffix=".png", prefix="agent_reference_")
    os.close(fd)
    path = Path(name)
    try:
        info = _reference.match(resolved, str(sheet), views=tuple(views) if views else ("front", "right", "back"),
                                filepath=str(path))
        png = path.read_bytes()
    finally:
        path.unlink(missing_ok=True)
    numbers = {key: value for key, value in info.items() if key != "filepath"}
    return {"png_base64": base64.b64encode(png).decode("ascii"), **numbers}


def toon_snapshot(objects: Sequence[str], *, views: Sequence[str] = _snapshot.DEFAULT_VIEWS, size: int = 384,
                  light: Sequence[float] | None = None, aa: int = 2) -> dict[str, Any]:
    """
    ``agent.toon.shade``'s TOON view of ``objects`` (one column per view, outlines drawn, lit
    toward ``light`` or the toon sun) as base64 PNG, anti-aliased ``aa`` times (1 to 4; 2 by
    default here, 1 in ``agent.snapshot``).

    :return: {"png_base64", "width", "height", "cells": [[view, "TOON"], ...]}.
    """
    objects, views = _names("objects", objects), _names("views", views)
    if not objects:
        raise ValueError("objects is empty; give at least one object name")
    size = whole(size, "size", low=32)
    if max(1, len(views)) * size * size > _MAX_SHEET_PIXELS:
        raise ValueError(f"{len(views)} views at {size} px exceeds {_MAX_SHEET_PIXELS} pixels; lower size or ask "
                         "for fewer views")
    resolved = [resolve_object(name) for name in objects]
    fd, name = tempfile.mkstemp(suffix=".png", prefix="agent_toon_")
    os.close(fd)
    path = Path(name)
    try:
        info = _snapshot.multiview(resolved, views=views, modes=("TOON",), size=size, wire=False,
                                   filepath=str(path), light=light, aa=aa)
        png = path.read_bytes()
    finally:
        path.unlink(missing_ok=True)
    return {"png_base64": base64.b64encode(png).decode("ascii"), "width": info["width"], "height": info["height"],
            "cells": info["cells"]}


def style_check(objects: Sequence[str], guide_path: str, asset_class: str) -> dict[str, Any]:
    """
    ``agent.style.check`` of ``objects`` against the style guide at ``guide_path`` (the JSON
    ``agent.style.save`` writes) for ``asset_class``.

    :return: {"passed", "checks", "unmeasured"} as ``agent.style.check`` gives them.
    """
    objects = _names("objects", objects)
    if not objects:
        raise ValueError("objects is empty; give at least one object name")
    if not isinstance(guide_path, str) or not guide_path:  # pyright: ignore[reportUnnecessaryIsInstance] (clients send any JSON)
        raise ValueError(f"guide_path must be the path of a style guide file, not {guide_path!r}")
    try:  # as style.load reads it: ~ and a //path beside the .blend
        guide = _style.load(guide_path)
    except ValueError as ex:
        raise ValueError(f"guide_path: {ex}") from ex
    resolved = [resolve_object(name) for name in objects]
    return _style.check(resolved, guide, asset_class)


def image_framing(path: str) -> dict[str, Any]:
    """
    ``agent.image.framing`` of the image file at ``path``: whether it is framed for a paid
    image-to-3D generation (the spend gate's check).

    :return: {"ok", "problems", "alpha", "bbox", "subject_share", "size"} as ``agent.image.framing``
        gives them.
    """
    if not isinstance(path, str) or not path:  # pyright: ignore[reportUnnecessaryIsInstance] (clients send any JSON)
        raise ValueError(f"path must be the path of an image file, not {path!r}")
    file = Path(path).expanduser()
    if not file.is_file():
        raise ValueError(f"path {path!r} is not a file")
    return dict(_image.framing(file))


def generate_start(pictures: str | Mapping[str, str], options: Mapping[str, Any]) -> dict[str, Any]:
    """``agent.generate.start``: begin making a 3D model of the pictures, in the background."""
    return dict(_generate.start(pictures, **options))


def generate_status(job: str | None = None) -> dict[str, Any]:
    """
    ``agent.generate.status`` of ``job``.

    :return: The status; without ``job``, {"ready", "reason", "views", "download_gb"} as
        ``agent.generate.ready`` gives them, and "jobs", the latest generations' statuses.
    """
    if job is None:
        return {**_generate.ready(), "jobs": _generate.jobs()}
    return dict(_generate.status(job))


def generate_load(job: str, location: Sequence[float] | None = None) -> dict[str, Any]:
    """``agent.generate.load``: put a finished model into the open file."""
    return dict(_generate.load(job, location=location))


def generate_cancel(job: str) -> dict[str, Any]:
    """``agent.generate.cancel``: stop a generation."""
    return _generate.cancel(job)


def video_motion_start(video: str, options: Mapping[str, Any]) -> dict[str, Any]:
    """``agent.video_motion.start``: begin following a person in a video, in the background."""
    return dict(_video_motion.start(video, **options))


def video_motion_status(job: str | None = None) -> dict[str, Any]:
    """
    ``agent.video_motion.status`` of ``job``.

    :return: The status; without ``job``, {"ready", "reason", "download_mb"} as
        ``agent.video_motion.ready`` gives them, and "jobs", the latest videos' statuses.
    """
    if job is None:
        return {**_video_motion.ready(), "jobs": _video_motion.jobs()}
    return dict(_video_motion.status(job))


def video_motion_load(job: str, armature: str | None, options: Mapping[str, Any]) -> dict[str, Any]:
    """``agent.video_motion.load``: put the movement on a character, or on a stick figure."""
    return dict(_video_motion.load(job, armature, **options))


def video_motion_cancel(job: str) -> dict[str, Any]:
    """``agent.video_motion.cancel``: stop following a video."""
    return dict(_video_motion.cancel(job))


def create(kind: str | None = None, object_name: str | None = None, settings: Mapping[str, Any] | None = None,
           at: Sequence[float] | None = None, on: str | None = None, name: str | None = None,
           force: bool = False) -> dict[str, Any]:
    """``agent.create``: make a thing of ``kind``, change the one ``object_name`` is, or list the kinds."""
    from . import create as things  # here, as it loads the rock and plant tools too

    base = None if on is None else resolve_object(on)
    if object_name is not None:
        if kind is not None or at is not None or name is not None:
            raise ValueError("object_name changes a thing where it stands; leave out kind, at and name")
        obj = resolve_object(object_name)
        if things.thing_of(obj) is None:
            made = sorted(other.name for other in bpy.data.objects if things.RECORD in other)
            raise ValueError(f"object_name: {object_name!r} was not made by agent_create; made by it: "
                             f"{', '.join(made[:20]) or 'nothing yet'}")
        return dict(things.change(obj, settings, on=base, force=force))
    if kind is None:
        if settings or at is not None or on is not None or name is not None:
            raise ValueError("give a kind to make, or an object_name to change")
        return dict(things.describe())
    return dict(things.make(kind, settings, at=at, on=base, name=name))


def styles(name: str | None = None, style: Mapping[str, Any] | None = None, things: Sequence[str] | None = None,
           about: str | None = None, where: str = "FOLDER", replace: bool = False) -> dict[str, Any]:
    """``agent.themes``: list the styles, tell of the one called ``name``, or keep one, written out or from ``things``."""
    from . import themes  # here, as most sessions never ask

    if style is not None and things is not None:
        raise ValueError("give one of style and things: what to keep, or what to take it from")
    if style is not None:
        return dict(themes.save(style, name, about=about, where=where, replace=replace))
    if things is not None:
        if name is None:
            raise ValueError("name: say what to call the style")
        return dict(themes.capture([resolve_object(thing) if thing not in bpy.data.collections else thing for thing in things],
                                   name, about=about or "", where=where, replace=replace))
    return dict(themes.describe(name))


def town_district(town: str | None = None, district: str | None = None, options: Mapping[str, Any] | None = None,
                  lock: bool | None = None) -> dict[str, Any]:
    """``agent.city.renew``: make a town's district anew, or lock it; ``districts``, and ``made`` (the one, or None)."""
    from . import city  # here, as most sessions never ask
    from .city._remaking import home_of

    home, _record = home_of(town)
    given = {key: value for key, value in (options or {}).items() if value is not None}
    ask = {key for key in given if key != "force"}
    made: dict[str, Any] | None = None
    if district is None:
        if ask or lock is not None:
            raise ValueError("district: say which one to make anew or to lock")
    elif lock is not None:
        if ask:
            raise ValueError("lock: lock a district once it is made; leave out what to make of it")
        _ = city.lock_district(district, lock, town=home)
    else:
        made = dict(city.renew(district, town=home, **given))
    return {"districts": [dict(each) for each in city.districts(home)], "made": made}


def material(kind: str | None = None, settings: Mapping[str, Any] | None = None, objects: Sequence[str] | None = None,
             material: str | None = None, photo: str | None = None, width: float = 1.0,
             corners: Sequence[Sequence[float]] | None = None, slot: int | None = None, faces: Sequence[int] | None = None,
             name: str | None = None) -> dict[str, Any]:
    """``agent.materials``: make one of a kind or a photo, change or put on the one called ``material``, or list the kinds."""
    from . import materials  # here, as most sessions never ask

    given = [what for what in (kind, photo, material) if what is not None]
    if len(given) > 1:
        raise ValueError("give one of kind, photo and material: which to make, or which to change")
    where: dict[str, Any] = {"slot": slot, "faces": faces}
    if material is not None:
        found: dict[str, Any] = {}
        if settings is not None:
            found |= materials.change(material, settings)
        if objects is not None:
            found |= materials.put(material, objects, **where)
        return found or {"material": material, "settings": materials.settings(material)}
    if photo is not None:
        return dict(materials.from_photo(photo, width=width, settings=settings, on=objects, name=name, corners=corners, **where))
    if kind is not None:
        return dict(materials.make(kind, settings, on=objects, name=name, **where))
    if settings or objects:
        raise ValueError("give a kind or a photo to make a material of, or a material to change")
    return dict(materials.describe())


def pointed_at(picture: bool = True, size: int = 1024) -> dict[str, Any]:
    """``agent.pointing.look``, its picture as "png_base64" (without ``picture``, none)."""
    from . import pointing  # here, as most sessions never ask

    if not picture:
        found = dict(pointing.look(size=size))
    else:
        with tempfile.TemporaryDirectory(prefix="agent_pointing_") as folder:
            path = Path(folder) / "view.png"
            found = dict(pointing.look(path, size=size))
            found["png_base64"] = base64.b64encode(path.read_bytes()).decode("ascii")
    del found["picture"]
    return found


def landscape_build(kind: str, options: Mapping[str, Any]) -> dict[str, Any]:
    """``agent.landscape.build``: a whole landscape in the open file."""
    from . import landscape  # here, as it loads the plants and rocks too

    return dict(landscape.build(kind, **options))


def landscape_change(name: str | None, settings: Mapping[str, Any], discard_edits: bool, frame: int | None) -> dict[str, Any]:
    """``agent.landscape.change``; with no ``settings``, what the landscape was built from."""
    from . import landscape

    if not settings:
        return dict(landscape.settings_of(name))
    return dict(landscape.change(name, discard_edits=discard_edits, frame=frame, **settings))


def landscape_extend(side: str, kind: str | None, name: str | None, settings: Mapping[str, Any]) -> dict[str, Any]:
    """``agent.landscape.extend``: another landscape at a side of one there is, edge to edge with it."""
    from . import landscape

    return dict(landscape.extend(side, kind, landscape=name, **settings))


def landscape_regenerate(what: str | Sequence[str], area: Any, name: str | None, options: Mapping[str, Any]) -> dict[str, Any]:
    """``agent.landscape.regenerate``: one part of a landscape made anew, the rest left as it is."""
    from . import landscape

    return dict(landscape.regenerate(what, area, landscape=name, **options))


def landscape_lock(area: Any, area_name: str | None, unlock: str | bool, name: str | None) -> dict[str, Any]:
    """
    ``agent.landscape.lock``, ``unlock`` and ``locks``: the locked areas of a landscape there are after it.

    :param unlock: The name of an area to unlock, or True for all of them.
    """
    from . import landscape

    if unlock:
        _ = landscape.unlock(None if unlock is True else unlock, landscape=name)
    if area is not None:
        _ = landscape.lock(area, name=area_name, landscape=name)
    return {"locked": landscape.locks(name)}


def landscape_survey(fix: bool, name: str | None) -> dict[str, Any]:
    """``agent.landscape.survey``: what lies and grows on a landscape, looked over, and put right if asked."""
    from . import landscape

    return dict(landscape.survey(name, fix=fix))


def landscape_layer(layer: str | None, what: str | None, area: Any, shape: Mapping[str, Any], changes: Mapping[str, Any],
                    remove: str | None, name: str | None) -> dict[str, Any]:
    """
    ``agent.landscape.layer``, ``change_layer``, ``remove_layer`` and ``layers``: lay a layer over a landscape's ground,
    change one or take it away. With none of those: the ``layers`` there are.

    :param shape: ``height``, ``edge`` and ``seed`` of a layer to lay; ``strength`` is in ``changes``.
    :param changes: ``strength``, ``on``, ``active`` and ``rename``.
    :param remove: ``AWAY``, or ``KEEP`` for its ground to stay.
    """
    from . import landscape

    if remove is not None:
        _check_choice("remove", remove, ("AWAY", "KEEP"))
        if layer is None:
            raise ValueError("remove needs the layer's name")
        return dict(landscape.remove_layer(layer, keep=remove == "KEEP", landscape=name))
    there = landscape.layers(name)
    if what is not None or (layer is not None and not changes and layer not in [each["name"] for each in there]):
        laid = {key: value for key, value in changes.items() if key == "strength"}
        made = landscape.layer(layer, what, area, landscape=name, **shape, **laid)
        rest = {key: value for key, value in changes.items() if key not in laid}
        return dict(landscape.change_layer(made["layer"], landscape=name, **rest) if rest else made)
    if area is not None or shape:
        raise ValueError("area, height, edge and seed shape a layer: give what it is as well")
    if layer is None:
        if changes:
            raise ValueError("give the name of the layer to change")
        return {"layers": there}
    return dict(landscape.change_layer(layer, landscape=name, **changes))


def landscape_path(to: Any, along: Any, remove: str | bool, name: str | None,
                   options: Mapping[str, Any]) -> dict[str, Any]:
    """
    ``agent.landscape.path``, ``remove_path``, ``places`` and ``paths``: lay footpaths over a landscape, or take them away.
    With nothing to do: the ``places`` worth a path, and the ``paths`` there are.

    :param remove: The object's name of a path to take away, or True for all of them.
    :param options: ``path``'s others; a ``count`` of 0 lays none.
    """
    from . import landscape

    told: dict[str, Any] = {}
    if remove:
        if to is not None or along is not None or options:
            raise ValueError("remove takes a path away: lay another in a call of its own")
        told = dict(landscape.remove_path(None if remove is True else remove, landscape=name))
    elif to is not None or along is not None or options.get("count", 1) != 0:
        return dict(landscape.path(to, along=along, landscape=name, **options))
    return {**told, "places": landscape.places(name)["places"], "paths": landscape.paths(name)}


#: How many places of a route are told.
_ROUTE_POINTS = 40


def landscape_walk(start: Any, to: Any, name: str | None, options: Mapping[str, Any]) -> dict[str, Any]:
    """``agent.landscape.walk``: where a character can walk on a landscape, a long route thinned."""
    from . import landscape

    told = dict(landscape.walk(start, to, landscape=name, **options))
    route = told["route"]
    if route is not None and len(route["points"]) > _ROUTE_POINTS:
        points = route["points"]
        route["points"] = [points[round(k * (len(points) - 1) / (_ROUTE_POINTS - 1))] for k in range(_ROUTE_POINTS)]
    return told


def animal(kind: str | None, options: Mapping[str, Any], moving: Mapping[str, Any]) -> dict[str, Any]:
    """
    ``agent.animal``: make an animal, or give one's mesh a skeleton, and have it walk.

    :param options: ``name``: the mesh to rig, or an animal rigged before (its mesh or armature), and which way it
        faces (``forward``); without one a new animal of ``kind`` is made: ``height``, ``colour``, ``at``.
    :param moving: What ``animal.gait`` takes; with no ``gait`` it is left standing.
    """
    from . import animal as animals

    given = dict(options)
    name = given.pop("name", None)
    told: dict[str, Any] = {}
    obj = None if name is None else bpy.data.objects.get(name)
    if name is not None and obj is None:
        raise ValueError(f"no object named {name!r}")
    armature = next((o for o in (obj, obj.parent) if o is not None and animals.MARK in o), None) if obj is not None else None
    if armature is None:
        at = given.pop("at", None)
        forward = given.pop("forward", None)
        if obj is None:
            obj = animals.body("DOG" if kind is None else kind, **given)
            kind = kind or "DOG"
            forward = (0.0, -1.0, 0.0)
        elif given or at is not None:
            raise ValueError(f"{', '.join([*given, *(['at'] if at is not None else [])])}: only for a new animal; leave out name")
        told = dict(animals.rig(obj, kind, forward=forward))
        bound = told.pop("bound")
        told["unreached_vertices"] = bound["unreached_vertices"]
        armature = bpy.data.objects[told["armature"]]
        if at is not None:
            armature.location = at
    else:
        told["armature"] = armature.name
    if moving.get("gait") is not None:
        action = animals.gait(armature, **moving)
        told["action"] = action.name
        told["frames"] = [round(v) for v in action.frame_range]
        told["speed"] = round(float(action["agent_speed"]), 4)
    bpy.context.view_layer.update()
    return told


_FILM_OPTIONS = ("frames", "action", "frame_range", "view", "mode", "size", "columns", "follow", "feet", "ground", "loop")


def film_strip(objects: Sequence[str], options: Mapping[str, Any], *, picture: bool = True) -> dict[str, Any]:
    """
    ``agent.filmstrip``: an animation measured and (with ``picture``) drawn, many frames in one PNG.

    :param options: What ``filmstrip.strip`` takes; without ``picture`` those for the drawing are not used.
    :return: ``filmstrip.strip``'s answer with ``png_base64`` in place of its file.
    """
    from . import filmstrip

    unknown = [key for key in options if key not in _FILM_OPTIONS]
    if unknown:
        raise ValueError(f"unknown option {unknown[0]!r}{_schema.suggest(unknown[0], _FILM_OPTIONS)}")
    figures = [resolve_object(name) for name in _names("objects", objects)]
    given = {key: value for key, value in options.items() if value is not None}
    if not picture:
        kept = ("action", "frame_range", "feet", "ground", "loop")
        return dict(filmstrip.measure(figures, **{key: given[key] for key in kept if key in given}))
    fd, name = tempfile.mkstemp(suffix=".png", prefix="agent_film_")
    os.close(fd)
    path = Path(name)
    try:
        found = dict(filmstrip.strip(figures, filepath=str(path), **given))
        found["png_base64"] = base64.b64encode(path.read_bytes()).decode("ascii")
    finally:
        path.unlink(missing_ok=True)
    del found["filepath"]
    return found


def scene_map(options: Mapping[str, Any]) -> dict[str, Any]:
    """
    ``agent.scenemap.survey``: what is where and what is free, with a plan of it.

    :param options: What ``survey`` takes but ``filepath``.
    :return: Its answer, with the plan as ``png_base64`` in place of its file (unless ``picture`` is off).
    """
    from . import scenemap

    fd, name = tempfile.mkstemp(suffix=".png", prefix="agent_plan_")
    os.close(fd)
    path = Path(name)
    try:
        found = dict(scenemap.survey(filepath=str(path), **options))
        if "filepath" in found:
            found["png_base64"] = base64.b64encode(path.read_bytes()).decode("ascii")
            del found["filepath"]
    finally:
        path.unlink(missing_ok=True)
    return found


def furnish(plan: str, options: Mapping[str, Any]) -> dict[str, Any]:
    """``agent.interior.furnish``: furniture in the rooms of a floor plan."""
    from . import interior

    return dict(interior.furnish(resolve_object(plan), **options))


#: How many findings of one kind are named.
_CHECKUP_IDS = 12
#: How many names of a kind ``sync`` tells.
_SYNC_NAMES = 20


def checkup(which: str | Sequence[str] | None = None, ignore: Sequence[str] = (),
            options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """
    ``agent.checkup``: what is wrong with the models, first mending what is asked.

    :param which: What to mend, as ``fix`` takes it.
    :param ignore: The ids of findings that are meant to be so.
    :param options: What to look at and for, as ``look`` takes it.
    """
    from . import checkup as checks

    for name in _names("ignore", ignore):
        _ = checks.ignore(name)
    given = dict(options or {})
    if not which:
        return _told_by_kind(checks.look(**given))
    done = checks.fix(which if isinstance(which, str) else _names("which", which), **given)
    return {"fixed": done["fixed"], "failed": done["failed"], **_told_by_kind(done["report"])}


def _told_by_kind(report: Mapping[str, Any]) -> dict[str, Any]:
    """A checkup's report with what is of one kind told once."""
    kinds: dict[str, dict[str, Any]] = {}
    for finding in report["findings"]:
        kind = kinds.setdefault(finding["code"], {
            "code": finding["code"], "level": finding["level"], "title": finding["title"], "note": finding["note"],
            "fix": "", "safe": False, "ids": [], "more": 0})
        kind["fix"], kind["safe"] = kind["fix"] or finding["fix"], kind["safe"] or finding["safe"]
        if len(kind["ids"]) < _CHECKUP_IDS:
            kind["ids"].append(finding["id"])
        else:
            kind["more"] += 1
    return {**report, "findings": list(kinds.values())}


def sync(action: str = "SEND", options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """
    ``agent.export.sync``: what changed in the scene written for a game engine, or what became of it there.

    :param action: ``SEND``, ``PREVIEW`` (only say what would be sent) or ``STATUS``.
    :param options: Where to and what, as ``send`` takes it; of these ``STATUS`` takes the engine, folder and name.
    :return: What ``send`` or ``status`` says, of each kind the first names and how many there are.
    """
    from .export import sync as link

    _check_choice("action", action, ("SEND", "PREVIEW", "STATUS"))
    given = dict(options or {})
    if action == "STATUS":
        result = dict(link.status(given.get("folder"), engine=given.get("engine"), name=given.get("name")))
        result["answer"] = _counted(result["answer"], whole_lists=("problems", "advice"))
        return _counted(result)
    result = dict(link.send(**given, dry_run=action == "PREVIEW"))
    for key in ("sent", "gone", "skipped"):
        result[key] = _counted({kind: names for kind, names in result[key].items() if names})
    return result


def _counted(said: Mapping[str, Any], whole_lists: Sequence[str] = ()) -> dict[str, Any]:
    """``said`` with each long list of names in it cut to its first ones, and how many more there are."""
    return {key: [*value[:_SYNC_NAMES], f"and {len(value) - _SYNC_NAMES} more"]
            if isinstance(value, list) and len(value) > _SYNC_NAMES and key not in whole_lists else value
            for key, value in said.items()}


def light(mood: str | None = None, options: Mapping[str, Any] | None = None, picture: bool = True,
          size: int = 640) -> dict[str, Any]:
    """
    ``agent.lighting.light``: light the scene in a mood.

    :param mood: "NONE" takes the mood away; None changes nothing.
    :param picture: Also render what the scene's camera sees, small, as ``png_base64``.
    :return: What ``light`` says; without a mood the ``moods`` there are, and the ``current`` one.
    """
    from . import lighting

    if mood is None:
        if options:
            raise ValueError("give a mood for these settings")
        return {"moods": {key: one.note for key, one in lighting.MOODS.items()}, "current": lighting.current()}
    if mood == "NONE":
        return dict(lighting.clear())
    found = dict(lighting.light(mood, **(options or {})))
    return {**found, **_seen(size)} if picture else found


def weather(kind: str | None = None, options: Mapping[str, Any] | None = None, picture: bool = True,
            size: int = 640) -> dict[str, Any]:
    """
    ``agent.weather.make``, or ``change`` when only settings are given.

    :param kind: "NONE" takes the weather away.
    :param options: What ``make`` takes; ``wind`` and ``wind_from`` are settings too.
    :param picture: Also render what the scene's camera sees, small, as ``png_base64``: at the frame that was
        keyframed, or the scene's.
    :return: What ``make`` or ``change`` says; without anything to do the ``kinds`` and ``settings`` there are, and the
        ``current`` weather.
    """
    from . import weather as sky

    given = dict(options or {})
    if kind == "NONE":
        return dict(sky.clear())
    if kind is None:
        settings = {**given.pop("settings", {}), **{key: given.pop(key) for key in ("wind", "wind_from") if key in given}}
        if "strength" in given or (given and not settings):
            raise ValueError(f"give a kind for {', '.join(given)}: {', '.join(sky.KINDS)}")
        if not settings:
            return {"kinds": {key: one.note for key, one in sky.KINDS.items()},
                    "settings": {key: one.note for key, one in sky.SETTINGS.items()}, "current": sky.current()}
        found = dict(sky.change(settings, **given))
    else:
        found = dict(sky.make(kind, **given))
    return {**found, **_seen(size, found["frame"])} if picture else found


def break_thing(objects: str | Sequence[str] | None = None, way: str | None = None, options: Mapping[str, Any] | None = None,
                same_pieces: bool = False, picture: bool = True) -> dict[str, Any]:
    """
    ``agent.breaking.smash``; ``SHATTER`` only makes the pieces, ``MEND`` puts what it was back.

    :param options: What ``smash`` or ``shatter`` takes; with ``same_pieces`` what ``simulate`` takes.
    :param same_pieces: Something broken already moves another way, in the pieces it has.
    :param picture: Also a few frames of how it breaks, as ``png_base64``.
    :return: What the module says; without anything to do the ``ways`` and ``materials`` there are, and what is
        ``broken`` already.
    """
    from . import breaking
    from .breaking import _out

    given = dict(options or {})
    if objects is None or not objects:
        if given or way is not None:
            raise ValueError("objects: say what to break")
        return {"ways": {key: one.note for key, one in breaking.WAYS.items()},
                "materials": {key: one.note for key, one in breaking.KINDS.items()}, "broken": breaking.broken_things()}
    names = _names("objects", [objects] if isinstance(objects, str) else objects)
    if way == "MEND":
        done = [breaking.mend(name) for name in names]
        return {"restored": [name for one in done for name in one["restored"]], "removed": sum(one["removed"] for one in done)}
    if same_pieces:
        if len(names) != 1:
            raise ValueError("same_pieces: give one thing that is broken already")
        found = dict(breaking.simulate(names[0], way or "HIT", **given))
    elif way == "SHATTER":
        found = dict(breaking.shatter(names, **given))
    else:
        found = dict(breaking.smash(names, way or "HIT", **given))
    _out.without_lines()
    if not picture:
        return found
    seen: dict[str, Any] = {}
    png = _drawn("agent_break_", lambda path: seen.update(breaking.film(found["broken"], str(path), size=400)))
    return {**found, "shown": seen["frames"], "png_base64": png}


def break_export(broken: str, out_dir: str, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``agent.breaking.export``."""
    from . import breaking

    return dict(breaking.export(broken, out_dir, **(options or {})))


def play(do: str | None = None, options: Mapping[str, Any] | None = None, picture: bool = True) -> dict[str, Any]:
    """
    ``agent.play``: play the scene, and walk about in it.

    :param do: ``START``, ``STOP``, ``MARK``, or one of ``agent.play.ACTS``.
    :param options: What ``start``, ``mark`` or ``act`` takes.
    :param picture: Also what the player sees after it, as ``png_base64``.
    :return: What the module says; without anything to do how things stand, what the player can do (``acts``), what
        things can (``roles``), where the game can begin (``starts``) and what was ``marked``.
    """
    from . import play as game

    given = dict(options or {})
    seen: dict[str, Any] = {}
    if do is None:
        if given:
            raise ValueError("do: say what to do")
        return {**game.status(), "acts": game.ACTS, "roles": {key: role.note for key, role in game.ROLES.items()},
                "starts": {key: note for key, (_title, note) in game.STARTS.items()}, **game.marks()}
    if do == "STOP":
        return dict(game.stop())
    if do == "MARK":
        return dict(game.mark(_names("objects", given.pop("objects", None)), **given))
    if do == "START":
        found = dict(game.start(given.pop("where", "AUTO"), **given))
        if found["stage"] != "PLAYING":
            return found
    elif do == "PICTURE":
        found, picture = {}, True
    else:
        found = dict(game.act(do, given.pop("thing", ""), **given))
    if not picture:
        return found
    png = _drawn("agent_play_", lambda path: seen.update(game.act("PICTURE", filepath=str(path), size=(960, 540))))
    return {**(found or {"now": seen["now"]}), "png_base64": png}


def _people_told(names: Sequence[str]) -> dict[str, Any]:
    """What these people do, without what an answer has no use for."""
    from . import people

    told = [people.describe(name) for name in names]
    return {"people": [{**one, "steps": [{key: value for key, value in step.items() if value not in (None, "", False)}
                                         for step in one["steps"]]} for one in told]}


def people(person: str | None = None, steps: Sequence[Mapping[str, Any]] | None = None, add: bool = False,
           start: int | None = None, picture: bool = True) -> dict[str, Any]:
    """
    ``agent.people``: what somebody does, one step after another.

    :param person: Their skeleton, or anything that is a part of them.
    :param steps: As ``script`` takes them; none of them takes away what they do. Without ``steps`` the movement is made
        anew when something was moved since.
    :param add: After what they do already, in place of it otherwise.
    :param picture: Also a few frames of it, as ``png_base64``.
    :return: As ``describe``; without a person the ``people`` there are and the ``steps`` one can do.
    """
    from . import people as folk

    if person is None:
        if steps is not None or start is not None:
            raise ValueError("person: say who")
        kinds = {key: {"note": one.note, "needs": {"": "nothing", "PLACE": "target or at", "THING": "target", "LOOK": "target or at",
                                                   "MAY": "target, at or nothing"}[one.target],
                       **({"settings": {setting.key: setting.choices or [setting.low, setting.high] if setting.free == "" else "text"
                                        for setting in one.settings}} if one.settings else {})}
                 for key, one in folk.STEPS.items()}
        return {**_people_told([rig.name for rig in folk.everyone()]), "steps": kinds}
    if steps is None:
        found = folk.describe(person)
        if found["stale"] or start is not None:
            _ = folk.update(person, start=start)
            found = folk.describe(person)
    elif not steps:
        return {**folk.clear(person), "steps": []}
    else:
        found = folk.script(person, steps, add=add, start=start)
    done = [step for step in found["steps"] if step["frames"] and not step["problem"]]
    if not picture or not done:
        return dict(found)
    seen: dict[str, Any] = {}
    png = _drawn("agent_people_", lambda path: seen.update(folk.film(str(path), found["person"], size=400)))
    return {**found, "shown": seen["frames"], "png_base64": png}


def talk(lines: Sequence[Mapping[str, Any]] | None = None, voices: Mapping[str, str] | None = None, add: bool = False,
         picture: bool = True) -> dict[str, Any]:
    """
    ``agent.people.talk``: people who say something to each other.

    :param lines: As ``talk`` takes them.
    :param voices: The voice each speaks with, by the person's name.
    :param add: After what they say already, in place of it otherwise.
    :param picture: Also a few frames of it, as ``png_base64``.
    :return: As ``talk``; without anything to say the ``voices`` and ``languages`` there are, and why nothing can be heard
        yet (``missing``).
    """
    from . import people as folk
    from . import speech

    given = {name: folk.voice(name, voice)["voice"] for name, voice in (voices or {}).items()}
    if not lines:
        return {**speech.voices(), "speak_with": given}
    found = dict(folk.talk(lines, anew=not add))
    missing = speech.voices()["missing"]
    if missing is not None:
        found["missing"] = missing
    if not picture or not any(line["frames"] for line in found["lines"]):
        return found
    seen: dict[str, Any] = {}
    frames = [sum(line["frames"]) // 2 for line in found["lines"] if line["frames"]]
    frames = [frames[round(k * (len(frames) - 1) / 3)] for k in range(4)] if len(frames) > 4 else frames
    png = _drawn("agent_people_", lambda path: seen.update(folk.film(str(path), found["people"], frames=frames, size=400)))
    return {**found, "shown": seen["frames"], "png_base64": png}


def _seen(size: int, frame: int | None = None) -> dict[str, Any]:
    """What the scene's camera sees, small, as ``png_base64``; or a ``note`` why not."""
    from . import render as renders

    scene = bpy.context.scene
    if scene is None or scene.camera is None:
        return {"note": "no picture: the scene has no camera yet (agent_shots finds good places for one)"}
    now = scene.frame_current
    try:
        if frame is not None:
            scene.frame_set(frame)
        return {"png_base64": _drawn("agent_seen_", lambda path: renders.still(path, quality="DRAFT", size=size, samples=16))}
    finally:
        if frame is not None:
            scene.frame_set(now)


def _drawn(prefix: str, draw: Callable[[Path], object]) -> str:
    """What ``draw`` saves at the path it is given, as base64."""
    fd, name = tempfile.mkstemp(suffix=".png", prefix=prefix)
    os.close(fd)
    path = Path(name)
    try:
        _ = draw(path)
        return base64.b64encode(path.read_bytes()).decode("ascii")
    finally:
        path.unlink(missing_ok=True)


def shots(options: Mapping[str, Any] | None = None, picture: bool = True) -> dict[str, Any]:
    """``agent.shots.suggest``: camera angles to choose from, side by side as ``png_base64``."""
    from . import shots as angles

    if not picture:
        found = dict(angles.suggest(**(options or {})))
        del found["sheet"]
        return found
    kept: dict[str, Any] = {}
    drawn = _drawn("agent_shots_", lambda path: kept.update(angles.suggest(sheet=path, **(options or {}))))
    del kept["sheet"]
    return {**kept, "png_base64": drawn}


def composition(camera: str | None = None, subject: str | Sequence[str] | None = None, reframe: bool = False,
                picture: bool = True) -> dict[str, Any]:
    """
    ``agent.composition.evaluate``, its sheet as ``png_base64``; with ``reframe`` the camera is turned to a better frame
    first (``agent.composition.reframe``), and what that did is under ``reframed``.
    """
    from . import composition as judge

    turned: dict[str, Any] = {}
    if reframe:
        turned = {"reframed": dict(judge.reframe(camera, subject=subject))}
        del turned["reframed"]["faults"]  # those of the picture that is taken now are told
    if not picture:
        found = dict(judge.evaluate(camera, subject=subject))
        del found["sheet"]
        return {**turned, **found}
    kept: dict[str, Any] = {}
    drawn = _drawn("agent_composition_", lambda path: kept.update(judge.evaluate(camera, subject=subject, sheet=path)))
    del kept["sheet"]
    return {**turned, **kept, "png_base64": drawn}


def walk(path: str | Sequence[Sequence[float]], options: Mapping[str, Any] | None = None,
         picture: bool = False) -> dict[str, Any]:
    """``agent.composition.walk``: what one sees along a path, with ``picture`` views on the way as ``png_base64``."""
    from . import composition as judge

    if not picture:
        found = dict(judge.walk(path, **(options or {})))
        del found["pictures"]
        return found
    kept: dict[str, Any] = {}
    drawn = _drawn("agent_walk_", lambda to: kept.update(judge.walk(path, pictures=to, **(options or {}))))
    del kept["pictures"]
    return {**kept, "png_base64": drawn}


def take_shot(shot: int | str = 1, new: bool = False, name: str | None = None) -> dict[str, Any]:
    """``agent.shots.take``: the scene's camera at a suggested shot."""
    from . import shots as angles

    return dict(angles.take(shot, new=new, name=name))


def find_space(thing: str | Sequence[float], options: Mapping[str, Any]) -> dict[str, Any]:
    """``agent.scenemap.fit``: where a thing fits, and with ``place`` put there."""
    from . import scenemap

    return scenemap.fit(thing, **options)


def recipes(name: str | None = None, query: str = "", steps: bool = False, step: int | None = None) -> dict[str, Any]:
    """
    ``agent.recipes``: one recipe by ``name`` (``read``), the requests that worked so far with ``steps`` or one
    of them by number, else the recipes ``query`` finds.
    """
    from . import recipes as _recipes

    if name is not None:
        return dict(_recipes.read(name))
    if steps or step is not None:
        return {"steps": _recipes.steps(step)}
    return dict(_recipes.find(query))


def recipe_save(name: str, options: Mapping[str, Any]) -> dict[str, Any]:
    """``agent.recipes.save``."""
    from . import recipes as _recipes

    return dict(_recipes.save(name, **options))


def recipe_make(name: str | None = None, object_name: str | None = None, settings: Mapping[str, Any] | None = None,
                at: Sequence[float] | None = None, turned: float = 0.0, force: bool = False) -> dict[str, Any]:
    """``agent.recipes.make`` the recipe called ``name``, or ``change`` what one made."""
    from . import recipes as _recipes

    if (name is None) == (object_name is None):
        raise ValueError("give either name, to make a recipe, or object_name, to change what one made")
    if object_name is not None:
        if at is not None or turned:
            raise ValueError("at and turned are for a new one; one that is there stays where it is")
        return dict(_recipes.change(resolve_object(object_name), settings, force=force))
    assert name is not None
    return dict(_recipes.make(name, settings, at=at, turned=turned))


def landmark(kind: str, at: Sequence[float] | None = None, turn: float | None = None, size: float = 1.0, ruin: float = 0.0,
             overgrown: float = 0.0, seed: int = 0, only_sites: int | None = None, landscape: str | None = None,
             name: str | None = None) -> dict[str, Any]:
    """``agent.landmarks.place``, or with ``only_sites`` that many of ``agent.landmarks.sites``."""
    from . import landmarks

    if only_sites is not None:
        return dict(landmarks.sites(kind, only_sites, size=size, landscape=landscape))
    return dict(landmarks.place(kind, landscape, at=at, turn=turn, size=size, ruin=ruin, overgrown=overgrown, seed=seed, name=name))


def ruin(object_name: str, amount: float = 0.5, overgrown: float = 0.4, seed: int | None = None,
         force: bool = False) -> dict[str, Any]:
    """``agent.landmarks.ruin``."""
    from . import landmarks

    return dict(landmarks.ruin(resolve_object(object_name), amount, overgrown=overgrown, seed=seed, force=force))


def formation(kind: str | None = None, at: Sequence[float] | None = None, turn: float | None = None, size: float = 1.0,
              stone: str | None = None, weathered: float = 0.5, grown: float | None = None, seed: int = 0, count: int = 6,
              kinds: Sequence[str] | None = None, only_sites: int | None = None, settle: str | None = None,
              landscape: str | None = None, name: str | None = None) -> dict[str, Any]:
    """``agent.geology.place`` with a kind, ``fill`` without one, ``sites`` with ``only_sites``, ``settle`` with an object's
    name in ``settle``."""
    from . import geology

    if settle is not None:
        return dict(geology.settle(resolve_object(settle)))
    if kind is None:
        if at is not None or only_sites is not None or name is not None:
            raise ValueError("at, only_sites and name are for one kind: give kind")
        return dict(geology.fill(landscape, count, kinds=kinds, size=size, weathered=weathered, grown=grown, seed=seed))
    if only_sites is not None:
        return dict(geology.sites(kind, only_sites, size=size, landscape=landscape))
    return dict(geology.place(kind, landscape, at=at, turn=turn, size=size, stone=stone, weathered=weathered, grown=grown,
                              seed=seed, name=name))


def landscape_cave(under: str | None, options: Mapping[str, Any]) -> dict[str, Any]:
    """
    ``agent.landscape.dig``: a cave on its own, or under a landscape's terrain.

    :param under: The terrain's object name (``landscape_build`` gives it), or None.
    """
    from . import landscape

    if under is None:
        return dict(landscape.dig(**options))
    terrain = bpy.data.objects.get(under)
    if terrain is None:
        raise ValueError(f"no object named {under!r}")
    return dict(landscape.dig(terrain, landscape.read(terrain), **options))


def library_search(root: str, query: str = "", kind: str | None = None, tags: Sequence[str] | None = None,
                   limit: int = 20) -> dict[str, Any]:
    """
    ``agent.library.Library(root).search``: assets ranked by how well ``query`` matches their
    name, tags and description, kept if of ``kind`` and holding every one of ``tags``.

    :return: {"results": [entries as ``Library.add`` gives them, each with "score", without
        their shape signature]}, best first.
    """
    if not isinstance(root, str) or not root:  # pyright: ignore[reportUnnecessaryIsInstance] (clients send any JSON)
        raise ValueError(f"root must be the path of an asset library folder, not {root!r}")
    library = _library.Library(root)  # it resolves a path relative to the .blend file (//)
    if not library.root.is_dir():
        raise ValueError(f"root {root!r} is not a folder")
    found = library.search(query, kind=kind, tags=() if tags is None else tags, limit=limit)
    return {"results": [{key: value for key, value in entry.items() if key != "shape"} for entry in found]}


def node_schema(
    tree_type: str = "ShaderNodeTree", node_type: str | None = None, search: str | None = None
) -> dict[str, Any]:
    """
    Node types of a tree type, or the full schema of one node type.

    :param node_type: When given, return its inputs, outputs and properties.
    :param search: Without ``node_type``, keep only types whose idname or label contains this
        text (case ignored).
    """
    types = _schema.node_types(tree_type)
    if node_type is not None:
        if node_type not in types:
            raise _schema.SchemaError(f"unknown node type {node_type!r} for {tree_type}"
                                      f"{_schema.suggest(node_type, types)}")
        return types[node_type]
    needle = (search or "").lower()
    listing = [
        {"bl_idname": idname, "name": info["name"]}
        for idname, info in types.items()
        if needle in idname.lower() or needle in str(info["name"]).lower()
    ]
    return {"tree_type": tree_type, "count": len(listing), "node_types": listing}


def rna_schema(struct: str | None = None, enum_path: str | None = None) -> dict[str, Any]:
    """Properties and functions of ``bpy.types.<struct>``, or the valid items of an enum."""
    if (struct is None) == (enum_path is None):
        raise ValueError("give exactly one of struct (e.g. 'Object') or enum_path (e.g. 'scene.render.engine')")
    if enum_path is not None:
        return {"enum_path": enum_path, "items": _schema.enum_items(enum_path)}
    assert struct is not None
    return _schema.rna_struct(struct)


def build_node_tree(
    spec: dict[str, Any],
    *,
    material: str | None = None,
    node_group: str | None = None,
    tree_type: str = "ShaderNodeTree",
    clear: bool = True,
) -> dict[str, Any]:
    """
    ``agent.schema.build_node_tree`` on a material or node group, created when missing.

    The file is left unchanged when the spec is invalid (the build runs in a transaction).
    """
    if (material is None) == (node_group is None):
        raise ValueError("give exactly one of material or node_group")
    try:
        with _checkpoint.transaction():
            target: bpy.types.Material | bpy.types.NodeTree
            if material is not None:
                target = bpy.data.materials.get(material) or bpy.data.materials.new(material)
            else:
                assert node_group is not None
                existing = bpy.data.node_groups.get(node_group)
                if existing is None:
                    if tree_type not in _schema.TREE_TYPES:
                        raise _schema.SchemaError(f"unknown tree type {tree_type!r}"
                                                  f"{_schema.suggest(tree_type, _schema.TREE_TYPES)}")
                    created = bpy.data.node_groups.new(node_group, tree_type)
                    if created is None:
                        raise RuntimeError(f"could not create node group {node_group!r}")
                    existing = created
                target = existing
            nodes = _schema.build_node_tree(target, spec, clear=clear)
            result = {"target": target.name, "nodes": sorted(nodes)}
    except _checkpoint.RolledBack as ex:
        # Report the real problem; the rollback itself is the expected outcome.
        raise ex.original from None
    return result


def checkpoint(
    action: Literal["push", "restore", "drop", "list", "clear", "diff"], name: str | None = None
) -> dict[str, Any]:
    """
    Push, restore, drop, list or clear in-memory checkpoints, or diff the file against one;
    always returns the list. ``diff`` adds ``changes``: ``agent.checkpoint.diff(name)``.
    """
    changes: dict[str, Any] | None = None
    if action == "push":
        name = _checkpoint.push(name)
    elif action in {"restore", "drop", "diff"}:
        if not name:
            raise ValueError(f"{action} needs a checkpoint name")
        if action == "diff":
            changes = _checkpoint.diff(name)
        else:
            (_checkpoint.restore if action == "restore" else _checkpoint.drop)(name)
    elif action == "clear":
        # Not the internal ones: the chat in Blender's window goes back by them, for the person.
        for kept, _ in _checkpoint.list():
            if not kept.startswith("__"):
                _checkpoint.drop(kept)
    elif action != "list":
        raise ValueError(f"unknown action {action!r}; actions: push, restore, drop, list, clear, diff")
    listing = [{"name": n, "bytes": size} for n, size in _checkpoint.list()]
    answer: dict[str, Any] = {"action": action, "name": name, "checkpoints": listing}
    if changes is not None:
        answer["changes"] = changes
    return answer


def render(
    objects: Sequence[str] | None = None,
    *,
    views: Sequence[str] = ("three_quarter",),
    size: int = 512,
    quality: str = "DRAFT",
    engine: str = "AUTO",
    device: str = "AUTO",
    samples: int | None = None,
    lighting: str = "STUDIO",
    floor: bool = False,
) -> dict[str, Any]:
    """
    ``agent.render.beauty`` of the named objects, or, without any, ``agent.render.still`` of the
    scene from its camera (``views``, ``lighting`` and ``floor`` then have no part), as base64 PNG.
    """
    names = _names("objects", objects) if objects is not None else []
    resolved = [resolve_object(name) for name in names]
    wanted = _snapshot.resolve_views(_names("views", views))
    _check_int_range("size", size, 32, 2048)
    if size * size * (len(wanted) if resolved else 1) > _MAX_SHEET_PIXELS:
        raise ValueError(f"{len(wanted)} views at {size} px exceed {_MAX_SHEET_PIXELS} pixels; lower size or ask for "
                         "fewer views")
    with tempfile.TemporaryDirectory(prefix="agent_render_") as folder:
        path = Path(folder, "render.png")
        if resolved:
            info = _render.beauty(resolved, path, views=wanted, size=size, quality=quality, engine=engine, device=device,
                                  samples=samples, lighting=lighting, floor=floor)
        else:
            info = _render.still(path, size=size, quality=quality, engine=engine, device=device, samples=samples)
        png = path.read_bytes()
    return {"png_base64": base64.b64encode(png).decode("ascii"), **{k: v for k, v in info.items() if k != "path"}}


def memory(action: Literal["report", "slim"], *, top: int = 10) -> dict[str, Any]:
    """``agent.memory.report`` or ``agent.memory.slim``."""
    _check_choice("action", action, ("report", "slim"))
    return dict(_memory.report(top=top) if action == "report" else _memory.slim())


def contact(
    action: Literal["report", "drop"],
    objects: Sequence[str] | None = None,
    *,
    onto: Sequence[str] | None = None,
    direction: Sequence[float] = (0.0, 0.0, -1.0),
    gap: float = 0.0,
    ground: float | None = None,
    reach: float | None = None,
    limit: int = 40,
) -> dict[str, Any]:
    """``agent.contact.report`` or ``agent.contact.drop``."""
    _check_choice("action", action, ("report", "drop"))
    names = _names("objects", objects) if objects is not None else None
    if action == "report":
        return dict(_contact.report(names, reach=reach, ground=ground, limit=limit))
    if names is None:
        raise ValueError("drop needs objects: the names of what to move")
    return dict(_contact.drop(names, onto=None if onto is None else _names("onto", onto), direction=direction,
                              gap=gap, ground=ground))


#: The most objects ``look`` shows and checks.
_LOOK_OBJECTS = 12
#: Meshes over this many faces are checked without the pairwise tests (self-intersections, UVs).
_LOOK_DENSE = 200_000
#: Scenes over this many triangles are not checked for contacts, to keep ``look`` quick.
_LOOK_CONTACT_TRIANGLES = 3_000_000
#: The most contacts ``look`` lists of each kind.
_LOOK_CONTACTS = 6


def _changed_objects(changes: Mapping[str, Any]) -> list[bpy.types.Object]:
    """The visible objects an edit's ``changes`` (``agent.checkpoint.diff``) touched, added ones first."""
    added = changes.get("added", {})
    names = [str(name) for name in added.get("OBJECT", ())]
    meshes = {str(name) for name in added.get("MESH", ())}
    looks = {str(name) for name in added.get("MATERIAL", ())}
    for key in changes.get("changed", {}):
        kind, _, name = str(key).partition(":")
        if kind == "OBJECT":
            names.append(name)
        elif kind == "MESH":
            meshes.add(name)
        elif kind == "MATERIAL":
            looks.add(name)
    found: list[bpy.types.Object | None] = [bpy.data.objects.get(name) for name in names]
    if meshes or looks:
        found += [obj for obj in bpy.context.scene.objects
                  if (obj.data is not None and obj.data.name_full in meshes)
                  or any(slot.material is not None and slot.material.name_full in looks for slot in obj.material_slots)]
    drawn = [obj for obj in dict.fromkeys(found) if obj is not None and obj.type in _GEOMETRY_TYPES
             and obj.name in bpy.context.view_layer.objects and obj.visible_get()]
    return drawn


_GEOMETRY_TYPES = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD"})


def _problems(obj: bpy.types.Object) -> dict[str, Any]:
    """The counts of ``agent.health.report`` that say how big a mesh is, and those that are not fine."""
    dense = isinstance(obj.data, bpy.types.Mesh) and len(obj.data.polygons) > _LOOK_DENSE
    found = _health.report(obj, check_uv=not dense, self_intersections=not dense, max_pairs=1)
    summary: dict[str, Any] = {"faces": found["faces"], "tris": found["tris"]}
    for key in ("ngons", "boundary_edges", "non_manifold_edges", "wire_edges", "loose_verts", "degenerate_faces",
                "inconsistent_winding_edges"):
        if found[key]:
            summary[key] = found[key]
    pairs = (found.get("self_intersections") or {}).get("pairs")
    if pairs:
        summary["self_intersecting_pairs"] = pairs
    uv = found.get("uv") or {}
    for key in ("flipped_faces", "overlapping_faces", "out_of_bounds_faces", "zero_area_faces"):
        if uv.get(key):
            summary["uv_" + key] = uv[key]
    if dense:
        summary["not_checked"] = "self-intersections and UVs (dense mesh: agent_mesh_health checks them)"
    return summary


def _placement(objects: Sequence[bpy.types.Object]) -> dict[str, Any]:
    """What of ``agent.contact.report`` may be a mistake of placing ``objects``; empty when nothing is."""
    if sum(_contact.triangle_counts(_contact.scene_objects()).values()) > _LOOK_CONTACT_TRIANGLES:
        return {"not_checked": "contacts (large scene: agent_contact checks them)"}
    with_surface = [obj for obj in objects if obj.type in _CONTACT_TYPES]
    if not with_surface:
        return {}
    try:
        found = _contact.report(with_surface, limit=1000)
    except ValueError:  # One of them has no faces (loose edges, an empty mesh): its health says so.
        return {}
    problems = {"contacts": [entry for entry in found["contacts"] if entry["relation"] != "TOUCHING"],
                "floating": found["floating"], "z_fighting": found["z_fighting"]}
    summary: dict[str, Any] = {}
    for key, entries in problems.items():
        if entries:
            summary[key] = entries[:_LOOK_CONTACTS]
        if len(entries) > _LOOK_CONTACTS:
            summary[f"more_{key}"] = len(entries) - _LOOK_CONTACTS
    return summary


_CONTACT_TYPES = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT"})


def look(
    objects: Sequence[str] | None = None,
    *,
    changes: Mapping[str, Any] | None = None,
    views: Sequence[str] = ("three_quarter", "front", "right"),
    modes: Sequence[str] = ("CLAY",),
    size: int = 320,
    health: bool = True,
) -> dict[str, Any]:
    """
    A contact sheet of the named objects, what is wrong with their meshes, and where they float,
    sink into or barely miss others; without names, of the objects ``changes``
    (``agent.checkpoint.diff``) touched.

    :return: ``{"objects", "left_out", "health", "placement", ...}`` and ``snapshot``'s keys;
        without objects to show, only the first four.
    """
    chosen = ([resolve_object(name) for name in _names("objects", objects)] if objects
              else _changed_objects(changes or {}))
    shown, left_out = chosen[:_LOOK_OBJECTS], [obj.name for obj in chosen[_LOOK_OBJECTS:]]
    answer: dict[str, Any] = {
        "objects": [obj.name for obj in shown], "left_out": left_out,
        "health": {obj.name: _problems(obj) for obj in shown if obj.type == 'MESH'} if health else {},
        "placement": _placement(shown) if health and shown else {}}
    if shown:
        answer.update(snapshot([obj.name for obj in shown], views=views, modes=modes, size=size))
    return answer


def api_reference(topic: str | None = None) -> dict[str, str]:
    """``agent.docs(topic)``: the toolkit overview, a module listing, or one function."""
    return {"topic": topic or "", "text": _docs(topic)}


def _with_picture(found: Mapping[str, Any]) -> dict[str, Any]:
    """An answer of ``agent.hand``, its picture as "png_base64" in place of its file."""
    answer = dict(found)
    path = answer.pop("picture")
    if path:
        answer["png_base64"] = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return answer


def hand_look(options: Mapping[str, Any]) -> dict[str, Any]:
    """``agent.hand.look``, its picture as "png_base64"."""
    from . import hand  # here, as most sessions never draw

    return _with_picture(hand.look(**options))


def hand_do(steps: Sequence[Mapping[str, Any]], options: Mapping[str, Any]) -> dict[str, Any]:
    """``agent.hand.do``, its picture as "png_base64"."""
    from . import hand

    return _with_picture(hand.do(steps, **options))


def hand_film(way: Sequence[Mapping[str, Any]], folder: str, options: Mapping[str, Any]) -> dict[str, Any]:
    """``agent.hand.film``, the sheet of its pictures as "png_base64"."""
    from . import hand

    return _with_picture(hand.film(way, folder, **options))


def hand_undo(count: int = 1) -> dict[str, Any]:
    """``agent.hand.undo``."""
    from . import hand

    return dict(hand.undo(count))


def hand_guide(topic: str | None = None) -> str:
    """``agent.hand.guide``; its steps for "steps", or one of them by its name."""
    from . import hand

    if topic is not None and topic.lower() == "steps":
        return hand.verbs()
    return hand.verbs(topic) if topic in hand.VERBS else hand.guide(topic)
