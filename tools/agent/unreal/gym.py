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

``run`` holds the GPU (``agent_labels.gpu.lock("unreal")``) for the whole run, and runs inside
Blender with the file the export came from open (it draws Blender's side); ``compare``,
``framing``, ``lightness`` and the lighting presets need neither Blender nor Unreal. Unreal runs as
``ue.run_script`` runs it: sandboxed, on the engine's own Zen server, alone (10-20 GB), with
``CVARS`` (``r.Streaming.PoolSize=2048``).

Lighting presets are ``lighting/<name>.json`` beside this file (``lighting_preset``).
"""

from __future__ import annotations

import contextlib
import json
import shutil
import sys
import tempfile
from collections.abc import Generator, Mapping, Sequence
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

__all__ = ("BANDS", "CVARS", "PASS_IOU", "PASS_SHARE_DELTA", "SIZE", "compare", "framing", "lighting_preset",
           "lighting_presets", "lightness", "run")

GYM_FILE = "gym.json"
SHEET_FILE = "gym_sheet.png"
GYM_FORMAT = "AGENT_GYM"
#: Pixels a side of each shot, in both programs.
SIZE = 512
#: Pixels a side of each cell of the sheet.
SHEET_CELL = 256
PASS_IOU = 0.95
PASS_SHARE_DELTA = 0.15
#: Lightness (L*/100) under the first is dark, from the second up light, as ``agent.style`` bands.
BANDS = (0.33, 0.66)
CVARS: Mapping[str, str] = {"r.Streaming.PoolSize": "2048"}
LIGHTING = HERE / "lighting"
#: Seconds the editor waits before the first shot, for the shaders the import brings to compile.
SHADER_WAIT = 90.0
#: Unreal's axes for Blender's, as ``agent.export`` writes a UE5 export (its ``blender_to_engine``);
#: each manifest's ``axes`` are checked against them.
UE_AXES = np.array(((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)))
#: Mask colours of the sheet: both, Blender's only, Unreal's only.
_BOTH, _BLENDER_ONLY, _UE_ONLY = (1.0, 1.0, 1.0), (1.0, 0.25, 0.2), (0.2, 0.6, 1.0)

View = tuple[str, tuple[float, float, float], tuple[float, float, float]]


def _real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and bool(np.isfinite(value))


def lighting_presets() -> list[str]:
    """The lighting presets' names (``lighting/*.json``), sorted."""
    return sorted(path.stem for path in LIGHTING.glob("*.json"))


def lighting_preset(name: str) -> dict[str, Any]:
    """
    The lighting preset ``name``: ``lighting/<name>.json`` beside this file, holding ``sun`` (the
    direction toward the sun, in Unreal's axes), ``intensity`` (lux, above 0: pi makes the view's
    light colour 1, which the toon master reads), ``post`` (post-process settings by
    ``PostProcessSettings`` property name: numbers, true or false, or an ``AutoExposureMethod``
    name for ``auto_exposure_method``) and ``description``.

    :return: ``name``, ``description``, ``sun``, ``intensity`` and ``post``.
    :raises TypeError: For a name that is not a string.
    :raises ValueError: For a preset there is not (naming those there are), or a file that breaks
        these rules.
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
    sun = preset.get("sun")
    if not isinstance(sun, list) or len(cast(list[object], sun)) != 3 or not all(_real(v) for v in cast(list[object], sun)) \
            or not any(cast(list[float], sun)):
        raise ValueError(f"lighting preset {path}: sun must be 3 finite numbers, not all 0, not {sun!r}")
    intensity = preset.get("intensity")
    if not _real(intensity) or cast(float, intensity) <= 0.0:
        raise ValueError(f"lighting preset {path}: intensity must be a finite number above 0, not {intensity!r}")
    post = preset.get("post", {})
    if not isinstance(post, dict) or not all(
            isinstance(key, str) and (isinstance(value, (bool, str)) or _real(value))
            for key, value in cast(dict[object, object], post).items()):
        raise ValueError(f"lighting preset {path}: post must map setting names to numbers, true/false or names, "
                         f"not {post!r}")
    return {"name": name, "description": str(preset.get("description", "")),
            "sun": [float(v) for v in cast(list[float], sun)], "intensity": float(cast(float, intensity)),
            "post": dict(cast(dict[str, Any], post))}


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


def _build(project_file: Path) -> None:
    """The project's copy of BlenderAgent's plugin, built as ``roundtrip`` builds it."""
    roundtrip._build(project_file)  # pyright: ignore[reportPrivateUsage]  (the same plugin, the same retry)


def _object_names(manifest: Mapping[str, Any]) -> list[str]:
    return [str(mesh["object"]) for mesh in _mesh_entries(manifest) if mesh.get("object")]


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


@contextlib.contextmanager
def _at_rest(objs: Sequence[Any]) -> Generator[None, None, None]:
    """The armatures deforming ``objs`` (by modifier or armature parent) at rest, then as they were."""
    import bpy

    armatures: dict[str, Any] = {}
    for obj in objs:
        found = [modifier.object for modifier in obj.modifiers if isinstance(modifier, bpy.types.ArmatureModifier)]
        if obj.parent is not None and obj.parent_type == 'ARMATURE':
            found.append(obj.parent)
        for rig in found:
            if rig is not None and isinstance(rig.data, bpy.types.Armature):
                armatures.setdefault(rig.data.name, rig.data)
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


def _blender_side(manifest: Mapping[str, Any], views: Sequence[View], shots: Sequence[Mapping[str, str]],
                  sphere: tuple[list[float], float], preset: Mapping[str, Any], folder: Path
                  ) -> tuple[list[dict[str, Any]], str]:
    """Blender's views of the export's objects at rest on the same sphere (toon-shaded without
    outlines, and their coverage), compared with Unreal's shots, and the sheet: Blender | Unreal
    lit | the masks, a row per view."""
    import bpy
    from agent import image, snapshot, toon

    objs = [bpy.data.objects[name] for name in _object_names(manifest)]
    per_meter = float(cast(Mapping[str, Any], manifest["units"])["per_meter"])
    centre = (UE_AXES.T @ np.array(sphere[0])) / per_meter
    bounds = ([float(v) for v in centre], sphere[1] / per_meter)
    sun = [float(v) for v in UE_AXES.T @ np.array(preset["sun"], dtype=np.float64)]
    masks: tuple[list[npt.NDArray[np.bool_]], list[npt.NDArray[np.bool_]]] = ([], [])
    lights: tuple[list[npt.NDArray[np.float64]], list[npt.NDArray[np.float64]]] = ([], [])
    drawings: list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]] = []
    with _at_rest(objs):
        attributes = toon.gbuffer_attributes(objs)
        for name, _direction, _up in views:
            buffer = snapshot.gbuffer(objs, name, size=SIZE, attributes=attributes, bounds=bounds)
            # Rows top first, as the shots are read.
            drawings.append((toon.shade(buffer, light=sun, outlines=False)[::-1], (buffer.tri >= 0)[::-1]))
    pictures: list[tuple[str, str]] = []
    for (name, _direction, _up), shot, (shaded, ours) in zip(views, shots, drawings, strict=True):
        lit, flat = image.read(shot["lit"], origin="TOP"), image.read(shot["mask"], origin="TOP")
        if lit.shape[:2] != (SIZE, SIZE) or flat.shape[:2] != (SIZE, SIZE):
            raise RuntimeError(f"view {name!r}: Unreal's shots are {lit.shape[:2]} and {flat.shape[:2]}, not {SIZE}")
        theirs = lightness(flat) > 0.5
        masks[0].append(ours)
        masks[1].append(theirs)
        lights[0].append(lightness(shaded.astype(np.float64) / 255.0))
        lights[1].append(lightness(lit))
        drawn = image.write(folder / f"blender_{name}.png", shaded.astype(np.float64) / 255.0, origin="TOP")
        both = np.zeros((SIZE, SIZE, 3), dtype=np.float64)
        both[ours & theirs], both[ours & ~theirs], both[~ours & theirs] = _BOTH, _BLENDER_ONLY, _UE_ONLY
        pictures.append((str(drawn), str(image.write(folder / f"masks_{name}.png", both, origin="TOP"))))
    compared = compare(masks[0], masks[1], lights[0], lights[1], views=[view[0] for view in views])
    panels: list[dict[str, Any]] = []
    for entry, shot, (drawn, both) in zip(compared, shots, pictures, strict=True):
        panels += [{"image": drawn, "label": f"{entry['view']} Blender, at rest"},
                   {"image": shot["lit"], "label": f"{entry['view']} Unreal"},
                   {"image": both, "label": f"IoU {entry['iou']:.3f}  shares {entry['share_delta']:.2f}"}]
    made = snapshot.sheet(panels, columns=3, size=SHEET_CELL, filepath=str(folder / SHEET_FILE),
                          title=f"{manifest['name']}: Blender | Unreal ({preset['name']}) | masks: red Blender, "
                                f"blue Unreal")
    return compared, str(made["filepath"])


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
        (``compare``'s entries), ``sheet``, ``log`` (the editor's), ``passed`` (every view
        passed) and ``path`` (``gym.json``).
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For an export the gym cannot frame (``framing``), an unknown preset or view.
    :raises RuntimeError: Outside Blender or without the export's objects, if the engine's own Zen
        server is not running, the plugin does not build, or Unreal shoots nothing.
    """
    for name, value in (("manifest_path", manifest_path), ("project", project), ("out", out)):
        if (value is not None or name == "manifest_path") and not isinstance(cast(object, value), (str, Path)):
            raise TypeError(f"{name} must be a path, not {type(value).__name__}")
    path = Path(manifest_path).expanduser().resolve()
    try:
        manifest = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"manifest_path: cannot read {path}: {error}") from None
    preset = lighting_preset(lighting)
    sphere = framing(manifest)
    shot_views = _blender_views(manifest, views)
    folder = Path(out).expanduser().resolve() if out is not None else path.parent / "gym"
    with gpu.lock("unreal"):
        project_file = ue.make_project(Path(project or roundtrip.DEFAULT_PROJECT).expanduser(),
                                       plugins=(roundtrip.PLUGIN,))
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
                    "wait": repr(SHADER_WAIT)}
            editor = ue.run_script(project_file, HERE / "gym_ue.py", args=args, render=True, cvars=CVARS)
            if not listing.is_file():
                raise RuntimeError(f"Unreal shot nothing (exit code {editor.returncode}, log {editor.log}): "
                                   f"{'; '.join(editor.errors[:3])}")
            got = cast(dict[str, Any], json.loads(listing.read_text(encoding="utf-8")))
            if got.get("error"):
                raise RuntimeError(f"the gym failed in Unreal: {got['error']} (log {editor.log})")
            folder.mkdir(parents=True, exist_ok=True)
            shots: list[dict[str, str]] = []
            for shot in cast(list[dict[str, str]], got["shots"]):
                moved = {"view": shot["view"]}
                for kind in ("lit", "mask"):
                    target = folder / f"unreal_{kind}_{shot['view']}.png"
                    _ = shutil.move(shot[kind], target)
                    moved[kind] = str(target)
                shots.append(moved)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        if [shot["view"] for shot in shots] != [view[0] for view in shot_views]:
            raise RuntimeError(f"Unreal shot {[shot['view'] for shot in shots]}, not {[v[0] for v in shot_views]}")
        compared, sheet = _blender_side(manifest, shot_views, shots, sphere, preset, folder)
    result = {"shots": shots, "compare": compared, "sheet": sheet, "log": str(editor.log),
              "passed": bool(compared) and all(entry["passed"] for entry in compared)}
    record = {"format": GYM_FORMAT, "version": 1, "manifest": str(path), "lighting": preset,
              "framing": {"centre": sphere[0], "radius": sphere[1]}, **result}
    gym_file = folder / GYM_FILE
    _ = gym_file.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return {**result, "path": str(gym_file)}
