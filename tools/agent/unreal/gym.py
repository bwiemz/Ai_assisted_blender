# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
BlenderAgent's Unreal lookdev gym (Gate 2b): an export's turntable in Unreal Editor 5.9 under the
toon materials and a lighting preset, compared view by view with Blender's TOON views of it.

``run`` imports a UE5 export with its own script (as ``roundtrip`` does) and shoots each view twice
through ``gym_ue.py``, with orthographic cameras framing the sphere round the export's meshes
(``framing``) as ``agent.snapshot`` frames a view (on the view's direction at twice the radius,
1.05 radii to each side): lit under the toon materials, then with every material slot and overlay
set to ``M_AgentMask`` (unlit white) on black. Blender draws the same views of the export's objects
on the same sphere: toon-shaded under the preset's sun without outlines, as ``agent.style``
measures value shares (Blender's preview outlines are at least a pixel wide, Unreal's hull
narrower), with its coverage for the silhouette, and at rest, as Unreal shows a skeletal mesh with
no animation (its reference pose); the posed file is given back as it was. ``compare`` gives each
view's silhouette IoU and the light, mid and dark shares of lightness inside each side's mask
(L*/100 banded at ``BANDS``, as ``agent.style`` bands value shares). A view passes with an IoU of
at least ``PASS_IOU`` and no share more than ``PASS_SHARE_DELTA`` from Blender's.

``strip`` is the animated contact strip: one of the export's animations, played in Unreal on its
skeletal mesh actor in single-node mode and shot from one view at evenly spaced times
(``strip_times``), against Blender playing the same action at the same times. Each time passes
with an IoU of at least ``STRIP_IOU``; its shares are recorded (the turntable judges shading).

``run`` holds the GPU (``agent_labels.gpu.lock("unreal")``) for the whole run, first asking the
critic worker, if one runs, to unload its models (``../critic/client.py``), and runs inside
Blender with the file the export came from open (it draws Blender's side); ``compare``,
``framing``, ``lightness`` and the lighting presets need neither Blender nor Unreal. Unreal runs as
``ue.run_script`` runs it: sandboxed, on the engine's own Zen server, alone (10-20 GB), with
``CVARS`` (``r.Streaming.PoolSize=2048``).

Lighting presets are ``lighting/<name>.json`` beside this file (``lighting_preset``).
"""

from __future__ import annotations

import contextlib
import json
import math
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

HERE = Path(__file__).resolve().parent
MODULES = HERE.parents[2] / "scripts" / "modules"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(MODULES) not in sys.path:  # agent_labels, when Blender's own modules do not have it first
    sys.path.append(str(MODULES))

import roundtrip  # beside this file
import ue  # beside this file
from agent_labels import gpu  # scripts/modules

__all__ = ("BANDS", "CVARS", "LIT_VIEW", "MOST_FRAMES", "PASS_IOU", "PASS_SHARE_DELTA", "SIZE", "STILL_PIXELS", "STRIP_IOU",
           "applied", "compare", "framing", "lighting_preset", "lighting_presets", "lightness", "run", "strip",
           "strip_times")

GYM_FILE = "gym.json"
SHEET_FILE = "gym_sheet.png"
GYM_FORMAT = "AGENT_GYM"
STRIP_FILE = "strip.json"
STRIP_SHEET_FILE = "strip_sheet.png"
STRIP_FORMAT = "AGENT_GYM_STRIP"
#: Pixels a side of each shot, in both programs.
SIZE = 512
#: The near and far planes of Unreal's orthographic shots (``gym_ue.camera``), in radii of the
#: framed sphere from the camera: Blender draws with the same, so a pose reaching past the sphere
#: (a lunge toward the camera) is drawn by both or neither.
UE_CLIP = (0.0, 4.0)
#: Pixels a side of each cell of the sheet.
SHEET_CELL = 256
PASS_IOU = 0.95
PASS_SHARE_DELTA = 0.15
#: The least silhouette IoU of each time of a contact strip.
STRIP_IOU = 0.9
#: Pixels Blender's mask must change by, from one time of a strip to the next, for an unchanged
#: Unreal mask to fail the time (Unreal's pose did not move).
STILL_PIXELS = 16
#: The most times a contact strip shoots.
MOST_FRAMES = 64
#: Lightness (L*/100) under the first is dark, from the second up light, as ``agent.style`` bands.
BANDS = (0.33, 0.66)
CVARS: Mapping[str, str] = {"r.Streaming.PoolSize": "2048"}
LIGHTING = HERE / "lighting"
#: A lighting preset's fields: gap list 5's form (one sun) or a toon rig's.
PRESET_FIELDS = frozenset({"description", "sun", "intensity", "post"})
RIG_FIELDS = frozenset({"description", "key", "fill", "rim", "exposure_ev100", "outline", "grading", "post"})
#: The post-process settings a rig's ``exposure_ev100`` makes: manual, no physical camera.
EXPOSURE_SETTINGS = ("auto_exposure_method", "auto_exposure_apply_physical_camera_exposure", "auto_exposure_bias")
#: The view mode the shots must be taken in (``gym_ue.py`` sets it): an orthographic level viewport
#: is Unlit by default, where Unreal ignores the volume's exposure and shows no light.
LIT_VIEW = "VMI_LIT"
#: The widest post-process outline, pixels.
MOST_OUTLINE_WIDTH = 8.0
#: The largest outline normal threshold: the normals' Sobel sum, about 4 x their difference across
#: a crease (1.4 at 20 degrees, 5.7 at 90), reaches 8 where unit normals turn right round.
MOST_NORMAL_THRESHOLD = 8.0
#: How far a light read back may point from the preset's direction, degrees.
STAGED_DEGREES = 0.5
#: How far a light colour read back may be from the preset's (Unreal keeps it as 8-bit sRGB).
STAGED_COLOUR = 0.01
#: How far other numbers read back may be from the preset's, relative (absolute below 1).
STAGED_TOLERANCE = 1e-4
#: The critic worker's client, beside this folder in the source tree and in the install.
CRITIC_CLIENT = roundtrip.CRITIC_CLIENT
#: Seconds the editor waits before the first shot, for the shaders the import brings to compile.
SHADER_WAIT = 90.0
#: Unreal's axes for Blender's, as ``agent.export`` writes a UE5 export (its ``blender_to_engine``);
#: each manifest's ``axes`` are checked against them.
UE_AXES = np.array(((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)))
#: Mask colours of the sheet: both, Blender's only, Unreal's only.
_BOTH, _BLENDER_ONLY, _UE_ONLY = (1.0, 1.0, 1.0), (1.0, 0.25, 0.2), (0.2, 0.6, 1.0)

View = tuple[str, tuple[float, float, float], tuple[float, float, float]]


def _real(value: object) -> bool:
    """Whether ``value`` is a finite number (not a bool; an integer too large for a float is not)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def lighting_presets() -> list[str]:
    """The lighting presets' names (``lighting/*.json``), sorted."""
    return sorted(path.stem for path in LIGHTING.glob("*.json"))


def lighting_preset(name: str) -> dict[str, Any]:
    """
    The lighting preset ``name``: ``lighting/<name>.json`` beside this file, in one of two forms.

    Gap list 5's form holds ``sun`` (the direction toward the sun, in Unreal's axes), ``intensity``
    (lux, above 0: pi makes the view's light colour 1, which the toon master reads), ``post``
    (post-process settings by ``PostProcessSettings`` property name: numbers, true or false, or an
    ``AutoExposureMethod`` name for ``auto_exposure_method``) and ``description``.

    A toon rig holds ``key`` (a directional light: ``rotation``, its ``pitch`` (-90 to 90) and
    ``yaw`` in degrees, as Unreal's rotator gives them; ``intensity`` in lux, above 0; ``color``,
    linear RGB from 0 to 1, as Unreal keeps a light's colour in 8-bit sRGB), ``fill`` (a sky
    light: ``intensity``, at least 0, a scale; ``color``), ``rim`` (a
    second directional light, lighting specular only: ``rotation``, ``intensity``, ``color``),
    ``exposure_ev100`` (manual exposure, no physical camera: the image is scaled by
    2^-EV100, so the toon master's colours show as authored at log2(key intensity / pi)),
    ``outline`` (``M_AgentPostOutline``: ``enabled``, true or false; ``width`` in pixels, above 0
    and at most ``MOST_OUTLINE_WIDTH``; ``color``, display RGB 0 to 1; ``depth_threshold``, the
    depth's Sobel sum as a fraction of the depth (8 x a face's slope per pixel x ``width``: 0.1
    keeps silhouettes and leaves slanted faces), above 0; ``normal_threshold``, the normals' Sobel
    sum (about 4 x their difference across a crease: 1.4 at 20 degrees, 5.7 at 90), above 0 and at
    most ``MOST_NORMAL_THRESHOLD``),
    ``grading`` (``saturation``, at least 0; ``contrast``, above 0: 1 changes nothing), ``post``
    and ``description``. Every part but ``key`` is optional; a part holds every field named here
    and no other.

    :return: ``name``, ``description``, ``sun`` and ``intensity`` (the rig's key's direction
        toward the light and its intensity: what Blender's TOON is lit from), ``post`` (with a
        rig's EV100 as ``auto_exposure_method`` ``AEM_MANUAL``, no physical camera exposure and
        ``auto_exposure_bias`` -EV100), ``key`` (``rotation``, None for a sun; ``direction``,
        ``intensity``, ``color``), and ``fill``, ``rim`` (with its ``direction``),
        ``exposure_ev100``, ``outline`` and ``grading``, each None when the preset has none.
    :raises TypeError: For a name that is not a string.
    :raises ValueError: For a preset there is not (naming those there are), or a file that breaks
        these rules (naming the field).
    """
    if not isinstance(cast(object, name), str):  # callers send any JSON
        raise TypeError(f"lighting must be a preset's name, not {type(name).__name__}")
    known = lighting_presets()
    if name not in known:
        raise ValueError(f"lighting: there is no preset {name!r}; the presets: {', '.join(known) or 'none'}")
    path = LIGHTING / f"{name}.json"
    try:
        data = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except json.JSONDecodeError as error:
        raise ValueError(f"lighting preset {path} is not JSON: {error}") from None
    if not isinstance(data, dict):
        # ValueError, not TypeError: the caller passed a good name; the file it names is broken, as with any other rule
        raise ValueError(f"lighting preset {path} must hold an object, not {type(data).__name__}")  # noqa: TRY004
    preset = cast(dict[str, object], data)
    where = f"lighting preset {path}"
    rig = "key" in preset
    unknown = sorted(set(preset) - (RIG_FIELDS if rig else PRESET_FIELDS))
    if unknown:
        raise ValueError(f"{where}: unknown fields {', '.join(unknown)}; "
                         f"{'a toon rig' if rig else 'a sun preset'} has {', '.join(sorted(RIG_FIELDS if rig else PRESET_FIELDS))}")
    post = _post(preset.get("post", {}), where)
    found: dict[str, Any] = {"name": name, "description": str(preset.get("description", "")), "fill": None,
                             "rim": None, "exposure_ev100": None, "outline": None, "grading": None}
    if not rig:
        sun = preset.get("sun")
        if not isinstance(sun, list) or len(cast(list[object], sun)) != 3 or not all(_real(v) for v in cast(list[object], sun)) \
                or not any(cast(list[float], sun)):
            raise ValueError(f"{where}: sun must be 3 finite numbers, not all 0, not {sun!r}")
        intensity = preset.get("intensity")
        if not _real(intensity) or cast(float, intensity) <= 0.0:
            raise ValueError(f"{where}: intensity must be a finite number above 0, not {intensity!r}")
        direction = [float(v) for v in cast(list[float], sun)]
        key = {"rotation": None, "direction": direction, "intensity": float(cast(float, intensity)),
               "color": [1.0, 1.0, 1.0]}
        return {**found, "sun": direction, "intensity": key["intensity"], "post": post, "key": key}
    key = _light(preset["key"], f"{where}: key", aimed=True)
    if "fill" in preset:
        found["fill"] = _light(preset["fill"], f"{where}: fill", aimed=False)
    if "rim" in preset:
        found["rim"] = _light(preset["rim"], f"{where}: rim", aimed=True)
    if "exposure_ev100" in preset:
        ev100 = preset["exposure_ev100"]
        if not _real(ev100):
            raise ValueError(f"{where}: exposure_ev100 must be a finite number, not {ev100!r}")
        clash = sorted(set(post) & set(EXPOSURE_SETTINGS))
        if clash:
            raise ValueError(f"{where}: post sets {', '.join(clash)}, which exposure_ev100 sets")
        found["exposure_ev100"] = float(cast(float, ev100))
        post.update(auto_exposure_method="AEM_MANUAL", auto_exposure_apply_physical_camera_exposure=False,
                    auto_exposure_bias=-found["exposure_ev100"])
    if "outline" in preset:
        found["outline"] = _outline(preset["outline"], f"{where}: outline")
    if "grading" in preset:
        grading = _fields(preset["grading"], f"{where}: grading", ("saturation", "contrast"))
        found["grading"] = {"saturation": _amount(grading["saturation"], f"{where}: grading.saturation", zero=True),
                            "contrast": _amount(grading["contrast"], f"{where}: grading.contrast")}
    return {**found, "sun": key["direction"], "intensity": key["intensity"], "post": post, "key": key}


def _post(value: object, where: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(
            isinstance(key, str) and (isinstance(item, (bool, str)) or _real(item))
            for key, item in cast(dict[object, object], value).items()):
        raise ValueError(f"{where}: post must map setting names to numbers, true/false or names, not {value!r}")
    return dict(cast(dict[str, Any], value))


def _fields(value: object, where: str, names: Sequence[str]) -> dict[str, object]:
    """``value`` as an object holding exactly ``names``."""
    if not isinstance(value, dict):
        # ValueError, as for any rule of the preset file: the caller passed a good name
        raise ValueError(f"{where} must be an object, not {value!r}")  # noqa: TRY004
    held = cast(dict[str, object], value)
    missing, unknown = [n for n in names if n not in held], sorted(set(held) - set(names))
    if missing or unknown:
        raise ValueError(f"{where} must hold {', '.join(names)}" + (f"; it lacks {', '.join(missing)}" if missing else "")
                         + (f"; unknown fields {', '.join(unknown)}" if unknown else ""))
    return held


def _amount(value: object, where: str, *, zero: bool = False, most: float | None = None) -> float:
    """A finite number above 0 (or at least 0) and at most ``most``."""
    if not _real(value) or cast(float, value) < 0.0 or (not zero and cast(float, value) == 0.0) \
            or (most is not None and cast(float, value) > most):
        bound = "at least 0" if zero else "above 0"
        raise ValueError(f"{where} must be a finite number {bound}{f' and at most {most:g}' if most is not None else ''}, "
                         f"not {value!r}")
    return float(cast(float, value))


def _colour(value: object, where: str, *, most: float | None = None) -> list[float]:
    """Three finite numbers of at least 0 (and at most ``most``)."""
    items = cast(list[object], value) if isinstance(value, list) else []
    if len(items) != 3 or not all(_real(v) and cast(float, v) >= 0.0 and (most is None or cast(float, v) <= most)
                                  for v in items):
        limit = f" from 0 to {most:g}" if most is not None else " of at least 0"
        raise ValueError(f"{where} must be 3 finite numbers{limit}, not {value!r}")
    return [float(cast(float, v)) for v in items]


def _light(value: object, where: str, *, aimed: bool) -> dict[str, Any]:
    """A rig's light: its ``intensity`` and ``color``, and for a directional light (``aimed``)
    its ``rotation`` and the ``direction`` toward the light that rotation gives, in Unreal's axes."""
    held = _fields(value, where, ("rotation", "intensity", "color") if aimed else ("intensity", "color"))
    # Unreal keeps a light's colour as 8-bit sRGB: above 1 would be clamped, and fail ``applied``.
    light: dict[str, Any] = {"intensity": _amount(held["intensity"], f"{where}.intensity", zero=not aimed),
                             "color": _colour(held["color"], f"{where}.color", most=1.0)}
    if aimed:
        rotation = _fields(held["rotation"], f"{where}.rotation", ("pitch", "yaw"))
        pitch, yaw = rotation["pitch"], rotation["yaw"]
        if not _real(pitch) or not -90.0 <= cast(float, pitch) <= 90.0:
            raise ValueError(f"{where}.rotation.pitch must be a number of degrees from -90 to 90, not {pitch!r}")
        if not _real(yaw):
            raise ValueError(f"{where}.rotation.yaw must be a finite number of degrees, not {yaw!r}")
        p, y = math.radians(cast(float, pitch)), math.radians(cast(float, yaw))
        # The light shines along its rotator's x axis; the direction toward it is the opposite.
        light["rotation"] = {"pitch": float(cast(float, pitch)), "yaw": float(cast(float, yaw))}
        light["direction"] = [-math.cos(p) * math.cos(y), -math.cos(p) * math.sin(y), -math.sin(p)]
    return light


def _outline(value: object, where: str) -> dict[str, Any]:
    held = _fields(value, where, ("enabled", "width", "color", "depth_threshold", "normal_threshold"))
    if not isinstance(held["enabled"], bool):
        raise ValueError(f"{where}.enabled must be true or false, not {held['enabled']!r}")  # noqa: TRY004 (the file's rule)
    return {"enabled": held["enabled"],
            "width": _amount(held["width"], f"{where}.width", most=MOST_OUTLINE_WIDTH),
            "color": _colour(held["color"], f"{where}.color", most=1.0),
            "depth_threshold": _amount(held["depth_threshold"], f"{where}.depth_threshold"),
            "normal_threshold": _amount(held["normal_threshold"], f"{where}.normal_threshold",
                                        most=MOST_NORMAL_THRESHOLD)}


def applied(preset: Mapping[str, Any], staged: object) -> list[str]:
    """
    What differs between ``preset`` (``lighting_preset``'s) and what ``gym_ue.py`` read back after
    staging it (``staged``): the view mode (``LIT_VIEW``), each light's direction (within ``STAGED_DEGREES``), intensity and
    colour (within ``STAGED_COLOUR``), the count of directional lights (the key, and the rim when
    there is one), the rim lighting specular only, each ``post`` setting overridden at its value,
    the grading's saturation and contrast, and the outline's material in the post-process volume
    with its parameters (none when it is off), and no other blendable weighing in the volume
    (``blendables``: each one's ``name``, ``weight`` and whether it is the ``outline``). Numbers
    within ``STAGED_TOLERANCE``.

    :return: One line per difference; empty when Unreal staged the preset as asked.
    """
    if not isinstance(staged, dict):
        return ["Unreal read back no lighting"]
    got = cast(dict[str, Any], staged)
    problems: list[str] = []
    if got.get("view_mode") != LIT_VIEW:
        problems.append(f"the view mode is {got.get('view_mode')!r}, not {LIT_VIEW} (Unlit ignores the exposure "
                        "and every light but the view's main one)")
    rim = preset.get("rim")
    lights = got.get("directional_lights")
    if lights != 1 + (rim is not None):
        problems.append(f"{lights} directional lights in the level, not {1 + (rim is not None)} (the key"
                        f"{' and the rim' if rim is not None else ''})")
    key = cast(Mapping[str, Any], preset["key"])
    problems += _light_differs("key", key, got.get("key"), aimed=True)
    for part, aimed in (("fill", False), ("rim", True)):
        want = preset.get(part)
        if want is None:
            if got.get(part) is not None:
                problems.append(f"Unreal staged a {part} the preset does not have")
            continue
        problems += _light_differs(part, cast(Mapping[str, Any], want), got.get(part), aimed=aimed)
    if rim is not None and isinstance(got.get("rim"), dict):
        held = cast(dict[str, Any], got["rim"])
        for name, value in (("diffuse_scale", 0.0), ("specular_scale", 1.0)):
            if not _near(held.get(name), value):
                problems.append(f"rim {name} is {held.get(name)!r}, not {value} (the rim lights specular only)")
    post = cast(dict[str, Any], got["post"]) if isinstance(got.get("post"), dict) else {}
    for name, value in cast(Mapping[str, Any], preset["post"]).items():
        held = post.get(name)
        same = held == value if isinstance(value, (bool, str)) or isinstance(held, bool) else _near(held, value)
        if not same:
            problems.append(f"post {name} is {held!r}, not {value!r}")
    grading = preset.get("grading")
    if grading is not None:
        held_grading = cast(dict[str, Any], got["grading"]) if isinstance(got.get("grading"), dict) else {}
        for name in ("saturation", "contrast"):
            want_vector = [1.0, 1.0, 1.0, float(cast(Mapping[str, float], grading)[name])]
            held = held_grading.get(name)
            if not (isinstance(held, list) and len(cast(list[object], held)) == 4
                    and all(_near(h, w) for h, w in zip(cast(list[object], held), want_vector, strict=True))):
                problems.append(f"grading {name} is {held!r}, not {want_vector}")
    outline = cast(Mapping[str, Any] | None, preset.get("outline"))
    held_outline = got.get("outline")
    if outline is not None and outline["enabled"]:
        if not isinstance(held_outline, dict):
            problems.append("the outline is on, but the post-process volume holds no M_AgentPostOutline")
        else:
            held_parts = cast(dict[str, Any], held_outline)
            if not _near(held_parts.get("weight"), 1.0):
                problems.append(f"outline weight is {held_parts.get('weight')!r}, not 1")
            for name in ("width", "depth_threshold", "normal_threshold"):
                if not _near(held_parts.get(name), outline[name]):
                    problems.append(f"outline {name} is {held_parts.get(name)!r}, not {outline[name]}")
            if not _close(held_parts.get("color"), outline["color"], STAGED_TOLERANCE):
                problems.append(f"outline color is {held_parts.get('color')!r}, not {outline['color']}")
    elif isinstance(held_outline, dict) and not _near(cast(dict[str, Any], held_outline).get("weight"), 0.0):
        problems.append("the outline is off, but M_AgentPostOutline weighs in the post-process volume")
    blendables = got.get("blendables")
    if not isinstance(blendables, list):
        problems.append("Unreal read back no list of the post-process volume's blendables")
    else:
        inked = outline is not None and bool(outline["enabled"])
        stray: list[str] = []
        for item in cast(list[object], blendables):
            entry = cast(dict[str, Any], item) if isinstance(item, dict) else {"name": repr(item)}
            if (inked and entry.get("outline") is True) or _near(entry.get("weight"), 0.0):
                continue  # the rig's own outline, or a blendable that changes no pixel
            stray.append(str(entry.get("name")))
        if stray:
            problems.append(f"the post-process volume blends {stray}, which the preset does not have")
    return problems


def _near(value: object, want: float) -> bool:
    return _real(value) and abs(cast(float, value) - want) <= STAGED_TOLERANCE * max(1.0, abs(want))


def _close(value: object, want: Sequence[float], tolerance: float) -> bool:
    items = cast(list[object], value) if isinstance(value, list) else []
    return len(items) == len(want) and all(_real(v) and abs(cast(float, v) - w) <= tolerance
                                           for v, w in zip(items, want, strict=True))


def _light_differs(part: str, want: Mapping[str, Any], held: object, *, aimed: bool) -> list[str]:
    if not isinstance(held, dict):
        return [f"Unreal staged no {part}"]
    got = cast(dict[str, Any], held)
    problems: list[str] = []
    if aimed:
        direction, toward = got.get("direction"), np.array(want["direction"], dtype=np.float64)
        items = cast(list[object], direction) if isinstance(direction, list) else []
        if len(items) != 3 or not all(_real(v) for v in items) or not any(cast(list[float], items)):
            problems.append(f"{part} direction is {direction!r}, not a direction")
        else:
            seen = np.array(items, dtype=np.float64)
            cosine = float(seen @ toward / (np.linalg.norm(seen) * np.linalg.norm(toward)))
            degrees = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
            if degrees > STAGED_DEGREES:
                problems.append(f"{part} direction is {degrees:.2f} degrees from the preset's")
    if not _near(got.get("intensity"), float(want["intensity"])):
        problems.append(f"{part} intensity is {got.get('intensity')!r}, not {want['intensity']}")
    if not _close(got.get("color"), cast(Sequence[float], want["color"]), STAGED_COLOUR):
        problems.append(f"{part} color is {got.get('color')!r}, not {want['color']}")
    return problems


def _check_axes(manifest: Mapping[str, Any]) -> None:
    if manifest.get("target") != "UE5":
        raise ValueError(f"manifest: the gym runs a UE5 export, not one for {manifest.get('target')!r}")
    axes = cast(Mapping[str, Any], manifest.get("axes") or {})
    want = {"front": UE_AXES @ np.array((0.0, -1.0, 0.0)), "up": UE_AXES @ np.array((0.0, 0.0, 1.0))}
    for key, vector in want.items():
        got = cast(object, axes.get(key))
        if not isinstance(got, list) or len(cast(list[object], got)) != 3 \
                or not np.allclose(np.asarray(cast(list[float], got), dtype=np.float64), vector):
            raise ValueError(f"manifest: its axes ({dict(axes)}) are not those of agent.export's UE5 exports "
                             f"(front {want['front'].tolist()}, up {want['up'].tolist()})")


def _mesh_entries(manifest: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The export's meshes at full detail: those of its ``mesh`` file (its LODs are files of their own)."""
    files = cast(list[Mapping[str, Any]], manifest.get("files") or [])
    return [mesh for item in files if item.get("role") == "mesh"
            for mesh in cast(list[Mapping[str, Any]], item.get("meshes") or [])]


def framing(manifest: Mapping[str, Any]) -> tuple[list[float], float]:
    """
    The sphere both programs frame, in Unreal's axes and units: the centre of the box round the
    export's meshes at full detail (their ``bounds`` in the manifest) and half its diagonal, as
    ``agent.snapshot`` frames objects.

    :raises ValueError: For an export that is not ``agent.export``'s UE5 one, or whose meshes list
        no bounds.
    """
    _check_axes(manifest)
    boxes = [cast(list[list[float]], mesh["bounds"]) for mesh in _mesh_entries(manifest) if mesh.get("bounds")]
    if not boxes:
        raise ValueError("manifest: its mesh file lists no bounds to frame")
    low = np.min(np.array([box[0] for box in boxes], dtype=np.float64), axis=0)
    high = np.max(np.array([box[1] for box in boxes], dtype=np.float64), axis=0)
    return [float(v) for v in (low + high) * 0.5], max(float(np.linalg.norm(high - low)) * 0.5, 1e-6)


def lightness(rgb: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """L*/100 (CIE, D65) of sRGB colours in 0..1 (... x 3, or more channels: the first 3): 0 black, 1 white."""
    srgb = np.clip(np.asarray(rgb, dtype=np.float64)[..., :3], 0.0, 1.0)
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    y = linear @ np.array((0.2126, 0.7152, 0.0722))
    edge = (6.0 / 29.0) ** 3
    f = np.where(y > edge, np.cbrt(y), y / (3.0 * (6.0 / 29.0) ** 2) + 4.0 / 29.0)
    return (116.0 * f - 16.0) / 100.0


def _shares(light: npt.NDArray[np.float64], mask: npt.NDArray[np.bool_]) -> list[float]:
    """The light, mid and dark shares of ``light`` inside ``mask`` (zeros for an empty mask)."""
    inside = light[mask]
    if not inside.size:
        return [0.0, 0.0, 0.0]
    # Each counted, not the dark one as the rest: 1 - 0.8 - 0.2 is a rounding error below zero.
    bright = float(np.mean(inside >= BANDS[1]))
    mid = float(np.mean((inside >= BANDS[0]) & (inside < BANDS[1])))
    return [bright, mid, float(np.mean(inside < BANDS[0]))]


def compare(blender_masks: Sequence[npt.ArrayLike], ue_masks: Sequence[npt.ArrayLike],
            blender_lum: Sequence[npt.ArrayLike], ue_lum: Sequence[npt.ArrayLike], *,
            views: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """
    Each view's Blender and Unreal pictures compared: the masks' IoU (0 when neither covers a
    pixel) and the light, mid and dark shares of each side's lightness inside its own mask.

    :param blender_masks: Per view, where Blender's objects cover (H x W, true where covered).
    :param ue_masks: The same from Unreal, in the same order.
    :param blender_lum: Per view, Blender's lightness (L*/100, H x W; ``lightness``).
    :param ue_lum: The same from Unreal.
    :param views: The views' names (default their indices).
    :return: Per view ``view``, ``iou``, ``shares_ue``, ``shares_blender`` (light, mid, dark),
        ``share_delta`` (the largest of the three differences) and ``passed`` (an IoU of at least
        ``PASS_IOU`` and a share delta of at most ``PASS_SHARE_DELTA``).
    :raises ValueError: For sequences of different lengths (naming the one that differs from
        ``blender_masks``) or a view whose four pictures differ in shape.
    """
    count = len(blender_masks)
    for name, given in (("ue_masks", ue_masks), ("blender_lum", blender_lum), ("ue_lum", ue_lum)):
        if len(given) != count:
            raise ValueError(f"{name}: {len(given)} views, but blender_masks has {count}")
    names = [str(i) for i in range(count)] if views is None else [str(v) for v in views]
    if len(names) != count:
        raise ValueError(f"views: {len(names)} names for {count} views")
    found: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        ours, theirs = np.asarray(blender_masks[index], dtype=np.bool_), np.asarray(ue_masks[index], dtype=np.bool_)
        light_ours = np.asarray(blender_lum[index], dtype=np.float64)
        light_theirs = np.asarray(ue_lum[index], dtype=np.float64)
        if not ours.shape == theirs.shape == light_ours.shape == light_theirs.shape:
            raise ValueError(f"view {name!r}: the pictures differ in shape ({ours.shape}, {theirs.shape}, "
                             f"{light_ours.shape}, {light_theirs.shape})")
        union = int((ours | theirs).sum())
        iou = int((ours & theirs).sum()) / union if union else 0.0
        shares_blender, shares_ue = _shares(light_ours, ours), _shares(light_theirs, theirs)
        delta = max(abs(a - b) for a, b in zip(shares_blender, shares_ue, strict=True))
        found.append({"view": name, "iou": round(iou, 4), "shares_ue": shares_ue, "shares_blender": shares_blender,
                      "share_delta": round(delta, 4), "passed": iou >= PASS_IOU and delta <= PASS_SHARE_DELTA})
    return found


def strip_times(length: int, fps: float, frames: int) -> list[float]:
    """
    ``frames`` evenly spaced times (seconds from the action's first frame) over an action
    ``length`` frames long at ``fps``: from its first frame to its last (one frame long: 0 each time).

    :raises TypeError: For a ``length`` or ``frames`` that is not an int.
    :raises ValueError: For a ``length`` or ``frames`` below 1, ``frames`` above ``MOST_FRAMES``,
        or an ``fps`` that is not a finite number above 0.
    """
    for name, value in (("length", length), ("frames", frames)):
        if isinstance(value, bool) or not isinstance(cast(object, value), int):
            raise TypeError(f"{name} must be an int, not {type(value).__name__}")
        if value < 1:
            raise ValueError(f"{name} must be at least 1, not {value}")
    if frames > MOST_FRAMES:
        raise ValueError(f"frames must be at most {MOST_FRAMES}, not {frames}")
    if not _real(fps) or fps <= 0.0:
        raise ValueError(f"fps must be a finite number above 0, not {fps!r}")
    return [float(t) for t in np.linspace(0.0, (length - 1) / float(fps), frames)]


def _build(project_file: Path) -> None:
    """The project's copy of BlenderAgent's plugin, built as ``roundtrip`` builds it."""
    roundtrip._build(project_file)  # pyright: ignore[reportPrivateUsage]  (the same plugin, the same retry)


def _object_names(manifest: Mapping[str, Any]) -> list[str]:
    return [str(mesh["object"]) for mesh in _mesh_entries(manifest) if mesh.get("object")]


def _blender_objects(manifest: Mapping[str, Any]) -> list[Any]:
    """The export's objects in the open file (``_blender_views`` checked they are there)."""
    import bpy

    return [bpy.data.objects[name] for name in _object_names(manifest)]


def _blender_views(manifest: Mapping[str, Any], views: str | Sequence[str]) -> list[View]:
    """
    Blender's side, before Unreal runs: the export's objects are in the open file, and each view's
    name, direction toward the camera and up, in Blender's axes (``agent.snapshot``'s views).
    """
    try:
        import bpy
        from agent import snapshot
    except ImportError:
        raise RuntimeError("gym.run draws Blender's side of each view: run it inside Blender, with the file the "
                           "export came from open") from None
    names = _object_names(manifest)
    missing = [name for name in names if bpy.data.objects.get(name) is None]
    if not names or missing:
        raise RuntimeError(f"gym.run draws the export's objects, and the open file lacks {missing or 'them'}: open "
                           f"the file the export came from")
    found: list[View] = []
    for name in snapshot.resolve_views(views):
        direction, up = snapshot.view_vectors(name)
        found.append((name, (direction.x, direction.y, direction.z), (up.x, up.y, up.z)))
    return found


def _rigs(objs: Sequence[Any]) -> list[Any]:
    """The armature objects deforming ``objs`` (by modifier or armature parent), each once."""
    import bpy

    found: dict[str, Any] = {}
    for obj in objs:
        rigs = [modifier.object for modifier in obj.modifiers if isinstance(modifier, bpy.types.ArmatureModifier)]
        if obj.parent is not None and obj.parent_type == 'ARMATURE':
            rigs.append(obj.parent)
        for rig in rigs:
            if rig is not None and isinstance(rig.data, bpy.types.Armature):
                found.setdefault(rig.name, rig)
    return list(found.values())


@contextlib.contextmanager
def _at_rest(objs: Sequence[Any]) -> Generator[None, None, None]:
    """The armatures deforming ``objs`` at rest, then as they were."""
    import bpy

    armatures = {rig.data.name: rig.data for rig in _rigs(objs)}
    before = {name: data.pose_position for name, data in armatures.items()}
    try:
        for data in armatures.values():
            data.pose_position = 'REST'
        bpy.context.view_layer.update()
        yield
    finally:
        for name, data in armatures.items():
            data.pose_position = before[name]
        bpy.context.view_layer.update()


def _played(objs: Sequence[Any], action_name: str) -> tuple[Any, Any, Any, Any]:
    """
    What the strip plays, resolved as ``agent.export`` resolves it: the armature deforming
    ``objs`` (each one's first Armature modifier with a rig, else its armature parent:
    ``armature_of``), the action ``action_name`` and the slot of it that animates that armature's
    bones (``engines._bone_slot``), and the scene. Read only; ``strip`` checks it before Unreal
    runs.

    :raises RuntimeError: Unless exactly one armature deforms ``objs``, for an action the open file
        lacks or one that animates none of its bones, an armature in NLA tweak mode, or no scene.
    """
    import bpy
    from agent.export._records import armature_of  # the export's own rig
    from agent.export.engines import _bone_slot  # pyright: ignore[reportPrivateUsage]  (the slot the export plays)

    rigs: dict[str, Any] = {}
    for obj in objs:
        rig = obj if obj.type == 'ARMATURE' else armature_of(obj)
        if rig is not None:
            rigs.setdefault(rig.name, rig)
    if len(rigs) != 1:
        raise RuntimeError(f"the strip plays one armature's action, and {len(rigs)} armatures deform "
                           f"{[obj.name for obj in objs]}")
    rig = next(iter(rigs.values()))
    action = bpy.data.actions.get(action_name)
    if action is None:
        raise RuntimeError(f"the open file has no action {action_name!r}: open the file the export came from")
    slot = _bone_slot(action, rig)
    if slot is None:
        raise RuntimeError(f"action {action_name!r} animates no bone of {rig.name!r}: open the file the export "
                           "came from")
    data = rig.animation_data
    if data is not None and data.use_tweak_mode:
        raise RuntimeError(f"{rig.name!r} is in NLA tweak mode: leave it for the strip to play {action_name!r}")
    scene = bpy.context.scene
    if scene is None:
        raise RuntimeError("the strip plays the action in a scene, and there is none")
    return rig, action, slot, scene


@contextlib.contextmanager
def _playing(objs: Sequence[Any], action_name: str) -> Generator[Callable[[float], None], None, None]:
    """
    The armature deforming ``objs`` playing the action ``action_name`` (``_played``: with the slot
    the export plays it with, no NLA, in Pose Position): yields ``at(frame)``, which shows that
    frame (fractions too). Afterwards the armature's action, slot, NLA use, pose channels, pose
    position and every other property of it the slot keys (``_keyed``), and the scene's frame, are
    as they were.

    :raises RuntimeError: As ``_played``.
    """
    import bpy

    rig, action, slot, scene = _played(objs, action_name)
    data = rig.animation_data
    frame = (scene.frame_current, scene.frame_subframe)
    kept = None if data is None else (data.action, data.action_slot, data.use_nla)
    pose = rig.pose
    channels = {} if pose is None else {
        bone.name: (bone.location.copy(), bone.rotation_quaternion.copy(), bone.rotation_euler.copy(),
                    bone.scale.copy(), tuple(bone.rotation_axis_angle)) for bone in pose.bones}
    position = rig.data.pose_position
    keyed = _keyed(rig, action, slot)

    def at(shown: float) -> None:
        whole = math.floor(shown)
        scene.frame_set(whole, subframe=shown - whole)

    try:
        playing = rig.animation_data or rig.animation_data_create()
        playing.use_nla = False
        playing.action = action
        playing.action_slot = slot
        rig.data.pose_position = 'POSE'
        yield at
    finally:
        if kept is None:
            rig.animation_data_clear()
        else:
            restored = rig.animation_data
            restored.action = kept[0]
            if kept[0] is not None and kept[1] is not None:
                restored.action_slot = kept[1]
            restored.use_nla = kept[2]
        scene.frame_set(frame[0], subframe=frame[1])
        # The channels themselves after the frame: an unkeyed pose stays as it was.
        for bone in pose.bones if pose is not None else ():
            if bone.name in channels:
                bone.location, bone.rotation_quaternion, bone.rotation_euler, bone.scale, axis = channels[bone.name]
                bone.rotation_axis_angle = axis
        for path, index, value in keyed:
            _put(rig, path, index, value)
        rig.data.pose_position = position
        bpy.context.view_layer.update()


def _keyed(rig: Any, action: Any, slot: Any) -> list[tuple[str, int | None, object]]:
    """Each property of ``rig`` the ``action``'s ``slot`` keys, as it is now: (data path, index in
    an array property or None, value). Paths that do not resolve on ``rig`` are left out."""
    from agent.mocap import _pose

    bag = _pose.channelbag(action, slot)
    curves = [] if bag is None else [(str(curve.data_path), int(curve.array_index)) for curve in bag.fcurves]
    found: list[tuple[str, int | None, object]] = []
    for path, index in curves:
        try:
            value = cast(object, rig.path_resolve(path))
        except ValueError:  # a curve for a bone or property this rig lacks
            continue
        if isinstance(value, str) or not hasattr(value, "__len__"):
            found.append((path, None, value))
        elif index < len(cast(Sequence[object], value)):
            found.append((path, index, cast(Sequence[object], value)[index]))
    return found


def _put(rig: Any, path: str, index: int | None, value: object) -> None:
    """``value`` into ``rig``'s property at ``path`` (its ``index`` in an array property), as
    ``_keyed`` read it. A property Blender refuses to set (read-only, gone) is left as it is: the
    strip gives back what it can rather than stop half-way."""
    try:
        if index is not None:
            rig.path_resolve(path)[index] = value
        elif path.endswith('"]'):  # a custom property: owner["name"]
            cut = path.rfind('["')
            owner = rig if cut == 0 else rig.path_resolve(path[:cut])
            owner[re.sub(r"\\(.)", r"\1", path[cut + 2:-2])] = value  # bpy.utils.escape_identifier undone
        else:
            owner_path, _, leaf = path.rpartition(".")
            setattr(rig if not owner_path else rig.path_resolve(owner_path), leaf, value)
    except (AttributeError, KeyError, TypeError, ValueError):
        return


def _blender_terms(manifest: Mapping[str, Any], sphere: tuple[list[float], float], preset: Mapping[str, Any]
                   ) -> tuple[list[Any], tuple[list[float], float], list[float]]:
    """The export's objects in the open file, the sphere both programs frame and the preset's sun,
    in Blender's axes and units."""
    objs = _blender_objects(manifest)
    per_meter = float(cast(Mapping[str, Any], manifest["units"])["per_meter"])
    centre = (UE_AXES.T @ np.array(sphere[0])) / per_meter
    bounds = ([float(v) for v in centre], sphere[1] / per_meter)
    return objs, bounds, [float(v) for v in UE_AXES.T @ np.array(preset["sun"], dtype=np.float64)]


def _draw(objs: Sequence[Any], name: str, bounds: tuple[list[float], float], sun: list[float],
          attributes: Sequence[str]) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]:
    """Blender's view ``name`` of ``objs`` on ``bounds``, toon-shaded under ``sun`` without
    outlines, and where it covers: rows top first, as Unreal's shots are read."""
    from agent import snapshot, toon

    buffer = snapshot.gbuffer(objs, name, size=SIZE, attributes=attributes, bounds=bounds, clip=UE_CLIP)
    return toon.shade(buffer, light=sun, outlines=False)[::-1], (buffer.tri >= 0)[::-1]


def _judge(labels: Sequence[str], drawings: Sequence[tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]],
           shots: Sequence[Mapping[str, Any]], folder: Path) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Each of Blender's drawings against Unreal's shots of it (``compare``, by ``labels``), with
    Blender's picture and the masks written as ``blender_<label>.png`` and ``masks_<label>.png``."""
    from agent import image

    masks: tuple[list[npt.NDArray[np.bool_]], list[npt.NDArray[np.bool_]]] = ([], [])
    lights: tuple[list[npt.NDArray[np.float64]], list[npt.NDArray[np.float64]]] = ([], [])
    pictures: list[tuple[str, str]] = []
    for label, (shaded, ours), shot in zip(labels, drawings, shots, strict=True):
        lit, flat = image.read(str(shot["lit"]), origin="TOP"), image.read(str(shot["mask"]), origin="TOP")
        if lit.shape[:2] != (SIZE, SIZE) or flat.shape[:2] != (SIZE, SIZE):
            raise RuntimeError(f"{label}: Unreal's shots are {lit.shape[:2]} and {flat.shape[:2]}, not {SIZE}")
        theirs = lightness(flat) > 0.5
        masks[0].append(ours)
        masks[1].append(theirs)
        lights[0].append(lightness(shaded.astype(np.float64) / 255.0))
        lights[1].append(lightness(lit))
        drawn = image.write(folder / f"blender_{label}.png", shaded.astype(np.float64) / 255.0, origin="TOP")
        both = np.zeros((SIZE, SIZE, 3), dtype=np.float64)
        both[ours & theirs], both[ours & ~theirs], both[~ours & theirs] = _BOTH, _BLENDER_ONLY, _UE_ONLY
        pictures.append((str(drawn), str(image.write(folder / f"masks_{label}.png", both, origin="TOP"))))
    return compare(masks[0], masks[1], lights[0], lights[1], views=list(labels)), pictures


def _sheet(rows: Sequence[tuple[str, str, str]], captions: Sequence[tuple[str, str, str]], title: str,
           path: Path) -> str:
    """A sheet of three pictures a row (Blender | Unreal | the masks), each captioned."""
    from agent import snapshot

    panels = [{"image": picture, "label": caption} for row, words in zip(rows, captions, strict=True)
              for picture, caption in zip(row, words, strict=True)]
    return str(snapshot.sheet(panels, columns=3, size=SHEET_CELL, filepath=str(path), title=title)["filepath"])


def _blender_side(manifest: Mapping[str, Any], views: Sequence[View], shots: Sequence[Mapping[str, Any]],
                  sphere: tuple[list[float], float], preset: Mapping[str, Any], folder: Path
                  ) -> tuple[list[dict[str, Any]], str]:
    """Blender's views of the export's objects at rest on the same sphere (toon-shaded without
    outlines, and their coverage), compared with Unreal's shots, and the sheet: Blender | Unreal
    lit | the masks, a row per view."""
    from agent import toon

    objs, bounds, sun = _blender_terms(manifest, sphere, preset)
    with _at_rest(objs):
        attributes = toon.gbuffer_attributes(objs)
        drawings = [_draw(objs, name, bounds, sun, attributes) for name, _direction, _up in views]
    compared, pictures = _judge([view[0] for view in views], drawings, shots, folder)
    captions = [(f"{entry['view']} Blender, at rest", f"{entry['view']} Unreal",
                 f"IoU {entry['iou']:.3f}  shares {entry['share_delta']:.2f}") for entry in compared]
    sheet = _sheet([(drawn, str(shot["lit"]), both) for (drawn, both), shot in zip(pictures, shots, strict=True)],
                   captions, f"{manifest['name']}: Blender | Unreal ({preset['name']}) | masks: red Blender, blue Unreal",
                   folder / SHEET_FILE)
    return compared, sheet


def _still(ours: Sequence[npt.NDArray[np.bool_]], shots: Sequence[Mapping[str, Any]]) -> list[bool]:
    """Per time, whether Unreal held still there: its mask is the previous time's, pixel for pixel,
    while Blender's moved by more than ``STILL_PIXELS`` pixels (a pose that never reached Unreal
    passes a low-motion action's IoU)."""
    from agent import image

    theirs = [lightness(image.read(str(shot["mask"]), origin="TOP")) > 0.5 for shot in shots]
    return [index > 0 and bool(np.array_equal(theirs[index], theirs[index - 1]))
            and int(np.count_nonzero(ours[index] != ours[index - 1])) > STILL_PIXELS for index in range(len(ours))]


def _blender_strip(manifest: Mapping[str, Any], animation: Mapping[str, Any], view: View, times: Sequence[float],
                   shots: Sequence[Mapping[str, Any]], sphere: tuple[list[float], float], preset: Mapping[str, Any],
                   folder: Path) -> tuple[list[dict[str, Any]], str]:
    """Blender playing the export's ``animation`` at each of ``times`` from ``view`` on the same
    sphere, compared with Unreal's shots at those times, and the sheet: a row per time."""
    from agent import toon

    objs, bounds, sun = _blender_terms(manifest, sphere, preset)
    fps, start = float(manifest["fps"]), float(animation.get("start", 0))
    # Rounded: 5/24 s at 24 fps is frame 4.999...
    frames = [round(start + time * fps, 6) for time in times]
    drawings: list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]] = []
    with _playing(objs, str(animation["action"])) as at:
        attributes = toon.gbuffer_attributes(objs)
        for frame in frames:
            at(frame)
            drawings.append(_draw(objs, view[0], bounds, sun, attributes))
    compared, pictures = _judge([f"strip_{index:02d}" for index in range(len(times))], drawings, shots, folder)
    still = _still([drawing[1] for drawing in drawings], shots)
    found = [{"time": time, "frame": frame, "iou": entry["iou"], "share_delta": entry["share_delta"],
              "shares_blender": entry["shares_blender"], "shares_ue": entry["shares_ue"], "unreal_still": held,
              "passed": entry["iou"] >= STRIP_IOU and not held}
             for time, frame, entry, held in zip(times, frames, compared, still, strict=True)]
    captions = [(f"{entry['time']:.3f} s (frame {entry['frame']:g}) Blender", f"{entry['time']:.3f} s Unreal",
                 f"IoU {entry['iou']:.3f}  shares {entry['share_delta']:.2f}") for entry in found]
    sheet = _sheet([(drawn, str(shot["lit"]), both) for (drawn, both), shot in zip(pictures, shots, strict=True)],
                   captions, f"{manifest['name']} {animation['action']} ({view[0]}): Blender | Unreal ({preset['name']}) "
                   f"| masks: red Blender, blue Unreal", folder / STRIP_SHEET_FILE)
    return found, sheet


def _read(manifest_path: object, project: object, out: object) -> tuple[Path, dict[str, Any]]:
    """The manifest's path and contents, the paths checked."""
    for name, value in (("manifest_path", manifest_path), ("project", project), ("out", out)):
        if (value is not None or name == "manifest_path") and not isinstance(value, (str, Path)):
            raise TypeError(f"{name} must be a path, not {type(value).__name__}")
    path = Path(cast(str, manifest_path)).expanduser().resolve()
    try:
        return path, cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"manifest_path: cannot read {path}: {error}") from None


def _shoot(path: Path, manifest: Mapping[str, Any], shot_views: Sequence[View], sphere: tuple[list[float], float],
           preset: Mapping[str, Any], project: str | Path | None, folder: Path, labels: Sequence[str],
           extra: Mapping[str, str] | None = None) -> tuple[list[dict[str, Any]], Path, object]:
    """
    Unreal's shots, under the GPU lock the caller holds: the project with BlenderAgent's plugin
    built, ``gym_ue.py`` run (with ``extra`` arguments), and its shots, one per label in order,
    moved into ``folder`` as ``unreal_{lit|mask}_<label>.png``. Also the editor's log and the
    lighting it read back after staging the preset (``applied`` judges it; None if it gave none).
    """
    project_file = ue.make_project(Path(project or roundtrip.DEFAULT_PROJECT).expanduser(), plugins=(roundtrip.PLUGIN,))
    _build(project_file)
    # The editor writes into a scratch folder: a run that fails leaves the last shots as they were.
    scratch = Path(tempfile.mkdtemp(prefix="agent_gym_"))
    try:
        listing = scratch / "gym_ue.json"
        cameras = [{"view": name, "direction": [float(v) for v in UE_AXES @ np.array(direction)],
                    "up": [float(v) for v in UE_AXES @ np.array(up)]} for name, direction, up in shot_views]
        args = {"script": str(path.parent / str(manifest["script"])), "manifest": str(path), "out": str(listing),
                "shots": str(scratch), "views": json.dumps(cameras), "centre": json.dumps(sphere[0]),
                "radius": repr(sphere[1]), "size": str(SIZE), "lighting": json.dumps(preset),
                "wait": repr(SHADER_WAIT), **(extra or {})}
        editor = ue.run_script(project_file, HERE / "gym_ue.py", args=args, render=True, cvars=CVARS)
        if not listing.is_file():
            raise RuntimeError(f"Unreal shot nothing (exit code {editor.returncode}, log {editor.log}): "
                               f"{'; '.join(editor.errors[:3])}")
        got = cast(dict[str, Any], json.loads(listing.read_text(encoding="utf-8")))
        if got.get("error"):
            raise RuntimeError(f"the gym failed in Unreal: {got['error']} (log {editor.log})")
        taken = cast(list[dict[str, Any]], got["shots"])
        staged = cast(object, got.get("lighting"))
        if len(taken) != len(labels):
            raise RuntimeError(f"Unreal shot {len(taken)} pictures, not {len(labels)} (log {editor.log})")
        folder.mkdir(parents=True, exist_ok=True)
        shots: list[dict[str, Any]] = []
        for label, shot in zip(labels, taken, strict=True):
            moved: dict[str, Any] = {"view": shot["view"], **({"time": shot["time"]} if shot.get("time") is not None
                                                              else {})}
            for kind in ("lit", "mask"):
                target = folder / f"unreal_{kind}_{label}.png"
                _ = shutil.move(shot[kind], target)
                moved[kind] = str(target)
            shots.append(moved)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return shots, Path(editor.log), staged


def _unload_critic() -> None:
    """``roundtrip.unload_critic``: the critic unloads its models before Unreal runs (best effort)."""
    roundtrip.unload_critic()


def run(manifest_path: str, *, views: str | Sequence[str] = "TURNTABLE_8", lighting: str = "toon_default",
        project: str | Path | None = None, out: str | Path | None = None) -> dict[str, Any]:
    """
    The gym: a UE5 export's views in Unreal under the toon materials and ``lighting``, against
    Blender's (module notes). Run inside Blender with the file the export came from open; it
    holds the GPU throughout, and writes ``gym.json``, the shots and the sheet to ``out``.

    :param manifest_path: The export's ``manifest.json``.
    :param views: ``agent.snapshot`` views or presets (default ``TURNTABLE_8``).
    :param lighting: A lighting preset's name (``lighting_presets``).
    :param project: The Unreal project's folder; None: ``roundtrip.DEFAULT_PROJECT``.
    :param out: The folder to write to; None: ``gym`` beside the manifest.
    :return: ``shots`` (per view ``view``, ``lit`` and ``mask``: Unreal's PNGs), ``compare``
        (``compare``'s entries), ``sheet``, ``log`` (the editor's), ``staged`` (the lighting
        Unreal read back after staging the preset), ``applied`` (``applied``'s differences),
        ``passed`` (every view passed and the lighting was staged as asked) and ``path``
        (``gym.json``).
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For an export the gym cannot frame (``framing``), an unknown preset or view.
    :raises RuntimeError: Outside Blender or without the export's objects, if the engine's own Zen
        server is not running, the plugin does not build, or Unreal shoots nothing.
    """
    path, manifest = _read(manifest_path, project, out)
    preset = lighting_preset(lighting)
    sphere = framing(manifest)
    shot_views = _blender_views(manifest, views)
    folder = Path(out).expanduser().resolve() if out is not None else path.parent / "gym"
    with gpu.lock("unreal"):
        _unload_critic()
        names = [view[0] for view in shot_views]
        shots, log, staged = _shoot(path, manifest, shot_views, sphere, preset, project, folder, names)
        if [shot["view"] for shot in shots] != names:
            raise RuntimeError(f"Unreal shot {[shot['view'] for shot in shots]}, not {names}")
        compared, sheet = _blender_side(manifest, shot_views, shots, sphere, preset, folder)
    problems = applied(preset, staged)
    result = {"shots": shots, "compare": compared, "sheet": sheet, "log": str(log), "staged": staged,
              "applied": problems, "passed": bool(compared) and all(entry["passed"] for entry in compared)
              and not problems}
    record = {"format": GYM_FORMAT, "version": 1, "manifest": str(path), "lighting": preset,
              "framing": {"centre": sphere[0], "radius": sphere[1]}, **result}
    gym_file = folder / GYM_FILE
    _ = gym_file.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return {**result, "path": str(gym_file)}


def strip(manifest_path: str, animation: str, *, frames: int = 8, view: str = "three_quarter",
          lighting: str = "toon_default", project: str | Path | None = None,
          out: str | Path | None = None) -> dict[str, Any]:
    """
    The animated contact strip: one of a UE5 export's animations in Unreal, played on its skeletal
    mesh actor in single-node mode and shot from ``view`` at ``frames`` evenly spaced times
    (``strip_times``), against Blender playing the same action at the same times on the same
    sphere (module notes). Run inside Blender with the file the export came from open; it holds
    the GPU throughout, and writes ``strip.json``, the shots and the sheet to ``out``.

    :param manifest_path: The export's ``manifest.json``.
    :param animation: The action, as the manifest's ``animations`` name it.
    :param frames: How many times to shoot, from the action's first frame to its last (1 to
        ``MOST_FRAMES``).
    :param view: One ``agent.snapshot`` view.
    :param lighting: A lighting preset's name (``lighting_presets``).
    :param project: The Unreal project's folder; None: ``roundtrip.DEFAULT_PROJECT``.
    :param out: The folder to write to; None: ``gym`` beside the manifest.
    :return: ``frames`` (per time ``time`` in seconds, ``frame`` (Blender's), ``iou``,
        ``share_delta``, ``shares_blender``, ``shares_ue``, ``unreal_still`` (Unreal's mask the
        previous time's while Blender's moved: Unreal's pose did not change) and ``passed``: an
        IoU of at least ``STRIP_IOU`` and Unreal not still), ``sheet``, ``passed`` (every time
        passed and the lighting was staged as asked), ``shots`` (per time ``view``, ``time``,
        ``lit`` and ``mask``), ``log`` (the editor's), ``staged`` and ``applied`` (as ``run``'s)
        and ``path`` (``strip.json``).
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For an action the export lacks (naming those it has), a ``view`` that is
        not one view, ``frames`` out of range, an export without its frame rate, or as ``run``.
    :raises RuntimeError: As ``run``; unless one armature deforms the export's objects, for an
        action the open file lacks or one animating none of its bones, or an armature in NLA tweak
        mode (``_played``): all checked before Unreal runs.
    """
    if not isinstance(cast(object, animation), str):
        raise TypeError(f"animation must be an action's name, not {type(animation).__name__}")
    if not isinstance(cast(object, view), str):
        raise TypeError(f"view must be one view's name, not {type(view).__name__}")
    path, manifest = _read(manifest_path, project, out)
    animations = cast(list[Mapping[str, Any]], manifest.get("animations") or [])
    entry = next((item for item in animations if item.get("action") == animation), None)
    if entry is None:
        raise ValueError(f"animation: the export has no action {animation!r}; it has: "
                         f"{', '.join(str(item.get('action')) for item in animations) or 'none'}")
    length = cast(object, entry.get("frames"))
    if isinstance(length, bool) or not isinstance(length, int):
        # ValueError, not TypeError: the caller passed a good path; the manifest it names is broken
        raise ValueError(f"manifest: animation {animation!r} lists no frame count, but {length!r}")  # noqa: TRY004
    fps = cast(object, manifest.get("fps"))
    if not _real(fps):
        raise ValueError(f"manifest: the export lists no frame rate, but {fps!r}")
    times = strip_times(length, cast(float, fps), frames)
    preset = lighting_preset(lighting)
    sphere = framing(manifest)
    shot_views = _blender_views(manifest, [view])
    if len(shot_views) != 1:
        raise ValueError(f"view must be one view, not {view!r} ({len(shot_views)} views)")
    _ = _played(_blender_objects(manifest), animation)  # Blender's side, before Unreal spends a run
    folder = Path(out).expanduser().resolve() if out is not None else path.parent / "gym"
    with gpu.lock("unreal"):
        _unload_critic()
        labels = [f"strip_{index:02d}" for index in range(len(times))]
        shots, log, staged = _shoot(path, manifest, shot_views, sphere, preset, project, folder, labels,
                                    {"animation": animation, "times": json.dumps(times)})
        if any(shot["view"] != view or shot.get("time") is None for shot in shots):
            raise RuntimeError(f"Unreal shot {[(shot['view'], shot.get('time')) for shot in shots]}, not {view!r} at "
                               f"each time")
        found, sheet = _blender_strip(manifest, entry, shot_views[0], times, shots, sphere, preset, folder)
    problems = applied(preset, staged)
    result = {"frames": found, "sheet": sheet,
              "passed": bool(found) and all(item["passed"] for item in found) and not problems,
              "shots": shots, "log": str(log), "staged": staged, "applied": problems}
    record = {"format": STRIP_FORMAT, "version": 1, "manifest": str(path), "animation": animation, "view": view,
              "lighting": preset, "framing": {"centre": sphere[0], "radius": sphere[1]}, **result}
    strip_file = folder / STRIP_FILE
    _ = strip_file.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return {**result, "path": str(strip_file)}
