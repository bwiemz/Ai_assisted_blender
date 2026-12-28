# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The whole ingest in one call: a generated mesh (a file, or an object in the scene) to a
game-ready asset, each step undone if it fails.
"""

from __future__ import annotations

__all__ = ("STEPS", "ingest")

import copy
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Color, Euler, Matrix, Quaternion, Vector

# Names, not modules: ``from .. import uv`` would import the agent package, which imports this one.
from .._nearest import Surface
from .._result import returns
from ..checkpoint import RolledBack, transaction
from ..health import report as health_report
from ..retopo import quad_remesh, simplify
from ..rig import bind_fingers, build_rig, finger_markers, guess_markers
from ..skin import bind, check_deformation, check_weights
from ..snapshot import multiview
from ..uv import unwrap
from ._args import attribute, choice, flag, mesh_object, number, whole
from ._colors import base_color_texture
from .parts import segment, separate
from .prep import FORMATS, KINDS, clean, import_mesh, normalize, symmetrize, symmetry
from .texture import base_color_file, delight, transfer

#: The steps, in the order they run.
STEPS = ("import", "clean", "normalize", "symmetry", "segment", "retopo", "uv", "transfer", "delight", "rig",
         "skin", "check")
#: Remesh mirrored when the symmetry plane is X with at least this score, through the origin.
_SYMMETRIC = 0.9
_CENTRED = 0.01
#: With ``separate``, the fewest faces a part is remeshed to.
_MIN_PART_FACES = 200
_MAX_TEXTURE = 16384
#: The layouts tried with QuadriFlow before a mesh is only simplified.
_SEEDS = 3


@dataclass
class _Run:
    """What the steps share; copied before each step and put back if it fails."""

    out_dir: Path
    kind: str
    height: float | None
    target_faces: int
    texture_size: int
    symmetrize: bool
    separate: bool
    name: str
    path: Path | None
    high: str | None = None  # the generated mesh
    finals: list[str] = field(default_factory=list)  # what the later steps work on
    sources: dict[str, str] = field(default_factory=dict)  # final -> the generated mesh it remeshes
    symmetric_x: bool = False
    rig: str | None = None
    warnings: list[str] = field(default_factory=list)
    health: dict[str, Any] | None = None
    snapshot: dict[str, Any] | None = None


def _plain(value: object) -> Any:
    """``value`` as JSON-ready data: data-blocks by name, vectors and arrays as lists."""
    if isinstance(value, bpy.types.ID):
        return value.name
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, Vector | Euler | Quaternion | Color):
        return [float(c) for c in value]
    if isinstance(value, Matrix):
        return [[float(c) for c in row] for row in value]
    if isinstance(value, np.ndarray | np.generic):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def _object(name: str | None) -> bpy.types.Object:
    assert name is not None
    return bpy.data.objects[name]


def _high(run: _Run) -> bpy.types.Object:
    return _object(run.high)


def _not_mirrored(report: Mapping[str, Any], obj: bpy.types.Object) -> str | None:
    """Why a symmetry report's plane is not one to mirror across (X, scoring ``_SYMMETRIC``, through
    x = 0), or None when it is."""
    if report["axis"] != "X":
        return f"the symmetry plane is {report['axis'] or 'not an axis'}, not X (run normalize first)"
    if report["score"] < _SYMMETRIC:
        return f"the mesh scores {report['score']:.2f} for symmetry across X, under {_SYMMETRIC}"
    size = max(obj.dimensions.x, obj.dimensions.y, obj.dimensions.z) or 1.0
    x = float(report["plane_point"][0])
    if abs(x) > _CENTRED * size:
        return f"the symmetry plane is at x = {x:.3f}, not 0: move the mesh onto it"
    return None


def _mirrors_on_x(report: Mapping[str, Any], obj: bpy.types.Object) -> bool:
    """A symmetry report's plane is X, scores ``_SYMMETRIC``, and passes through x = 0."""
    return _not_mirrored(report, obj) is None


def _area(obj: bpy.types.Object) -> float:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    areas = np.zeros(len(mesh.polygons), dtype=np.float64)
    mesh.polygons.foreach_get("area", areas)
    return float(areas.sum())


def _carry_segments(source: bpy.types.Object, final: bpy.types.Object) -> None:
    """Give each face of ``final`` the segment of the nearest face of ``source``, if it has them."""
    high, mesh = source.data, final.data
    if not isinstance(high, bpy.types.Mesh) or not isinstance(mesh, bpy.types.Mesh):
        return
    found = attribute(high, "segment")
    if not isinstance(found, bpy.types.IntAttribute) or found.domain != 'FACE':
        return
    labels = np.zeros(len(found.data), dtype=np.int32)
    found.data.foreach_get("value", labels)
    centres = np.zeros(len(mesh.polygons) * 3, dtype=np.float32)
    mesh.polygons.foreach_get("center", centres)
    into = np.array(source.matrix_world.inverted() @ final.matrix_world)
    points = centres.reshape(-1, 3) @ into[:3, :3].T + into[:3, 3]
    if not len(labels):
        return
    surface = Surface.of(high)
    values = labels[surface.faces[surface.nearest(points).triangle]]
    target = attribute(mesh, "segment")
    if target is not None:
        mesh.attributes.remove(target)
    made = mesh.attributes.new("segment", 'INT', 'FACE')
    assert isinstance(made, bpy.types.IntAttribute)
    made.data.foreach_set("value", values)


# ---------------------------------------------------------------------------------------------
# Steps: each takes the run, may change it, and returns its result.


def _import(run: _Run) -> Any:
    assert run.path is not None
    obj = import_mesh(run.path, name=run.name)
    run.high = obj.name
    run.finals = [obj.name]
    run.sources = {obj.name: obj.name}
    return {"object": obj.name, "faces": len(obj.data.polygons) if isinstance(obj.data, bpy.types.Mesh) else 0}


def _clean(run: _Run) -> Any:
    return clean(_high(run))


def _normalize(run: _Run) -> Any:
    return normalize(_high(run), kind=run.kind, height=run.height)


def _symmetry(run: _Run) -> Any:
    high = _high(run)
    report = dict(symmetry(high))
    why = _not_mirrored(report, high)
    # The retopology is mirrored only onto a mesh made exactly symmetric: on one that merely scores
    # high, mirroring would cut away a one-sided accessory on -X, or double one on +X.
    run.symmetric_x = why is None and run.symmetrize
    if run.symmetrize:
        if why is None:
            report["symmetrize"] = symmetrize(high)
        else:
            report["warning"] = f"not mirrored: {why}"
    return report


def _segment(run: _Run) -> Any:
    return segment(_high(run))


def _remeshed(obj: bpy.types.Object, faces: int, mirrored: bool) -> tuple[bpy.types.Object, str | None]:
    """``obj`` in quads, or simplified where QuadriFlow makes nothing of it, and why then."""
    why = ""
    for seed in range(_SEEDS):
        try:
            return quad_remesh(obj, faces, symmetry_x=mirrored, seed=seed), None
        except (RuntimeError, ValueError) as error:
            why = str(error)
            if isinstance(error, ValueError):
                break  # about the mesh: another layout has the same
    return simplify(obj, faces), f"simplified to triangles instead of rebuilt in quads: {why}"


def _retopo(run: _Run) -> Any:
    high = _high(run)
    notes: dict[str, str | None] = {}
    if run.separate:
        pieces = separate(high)
        areas = [_area(piece) for piece in pieces]
        total = sum(areas) or 1.0
        lows: list[bpy.types.Object] = []
        sources: dict[str, str] = {}
        for piece, area in zip(pieces, areas, strict=True):
            faces = max(_MIN_PART_FACES, round(run.target_faces * area / total))
            mirrored = run.symmetric_x and _mirrors_on_x(symmetry(piece), piece)
            low, note = _remeshed(piece, faces, mirrored)
            notes[low.name] = note
            _carry_segments(piece, low)
            piece.hide_set(True)
            lows.append(low)
            sources[low.name] = piece.name
    else:
        low, notes[f"{high.name}_retopo"] = _remeshed(high, run.target_faces, run.symmetric_x)
        _carry_segments(high, low)
        lows = [low]
        sources = {low.name: high.name}
    high.hide_set(True)
    run.finals = [low.name for low in lows]
    run.sources = sources
    report: dict[str, Any] = {}
    for low in lows:
        mesh = low.data
        assert isinstance(mesh, bpy.types.Mesh)
        sizes = np.zeros(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", sizes)
        report[low.name] = {"faces": len(sizes), "quads": float((sizes == 4).mean()) if len(sizes) else 0.0,
                            "symmetry_x": run.symmetric_x, "source": sources[low.name]}
        if (note := notes.get(low.name)) is not None:
            report[low.name]["warning"] = note
    return report


def _uv(run: _Run) -> Any:
    # Laid flat, however many islands that takes: a face over another would get the other's colours.
    return {name: unwrap(_object(name), texture_size=run.texture_size, lay_flat=True) for name in run.finals}


def _transfer(run: _Run) -> Any:
    return {name: transfer(_object(run.sources[name]), _object(name), size=run.texture_size, out_dir=str(run.out_dir))
            for name in run.finals}


def _first_texture(obj: bpy.types.Object) -> bpy.types.ShaderNodeTexImage | None:
    material = next((slot.material for slot in obj.material_slots if slot.material is not None), None)
    return base_color_texture(material)


def _delit_file(obj: bpy.types.Object) -> str:
    """The name of the file ``delight`` writes ``obj``'s de-lit base colour to."""
    node = _first_texture(obj)
    assert node is not None and node.image is not None
    return f"{bpy.path.clean_name(node.image.name)}_delit.png"


def _check_file(run: _Run) -> str:
    """The name of the file ``check`` writes its sheet to."""
    return f"{bpy.path.clean_name(run.name)}_check.png"


def _delight(run: _Run) -> Any:
    report: dict[str, Any] = {}
    for name in run.finals:
        obj = _object(name)
        node = _first_texture(obj)
        assert node is not None and node.image is not None
        result = delight(obj, out=str(run.out_dir / _delit_file(obj)))
        node.image = result["image"]
        report[name] = result
    return report


def _rig(run: _Run) -> Any:
    found = guess_markers(_high(run))
    fingers = finger_markers(_high(run), found["markers"])
    armature = build_rig({**found["markers"], **fingers}, name=f"{run.name}_rig")
    run.rig = armature.name
    data = armature.data
    assert isinstance(data, bpy.types.Armature)
    report = {"armature": armature.name, "bones": len(data.bones), **found}
    if found["guessed"]:
        report["warning"] = ("clothes hide some of the body, so a few joints were placed by a person's proportions; "
                             "look at them before animating: "
                             + "; ".join(f"{part} ({why})" for part, why in found["guessed"].items()))
    return report


def _skin(run: _Run) -> Any:
    armature = _object(run.rig)
    report: dict[str, Any] = {}
    for name in run.finals:
        obj = _object(name)
        bound = bind(obj, armature)
        _ = bind_fingers(obj, armature)
        weights = check_weights(obj, armature)
        deformation = check_deformation(obj, armature)
        report[name] = {"bind": bound, "weights": weights,
                        "deformation": {"worst_pose": deformation["worst_pose"],
                                        "max_error": deformation["max_error"]}}
    return report


def _check(run: _Run) -> Any:
    objects = [_object(name) for name in run.finals]
    reports = {obj.name: health_report(obj, texture_size=run.texture_size) for obj in objects}
    unwrapped = all(isinstance(obj.data, bpy.types.Mesh) and obj.data.uv_layers.active is not None
                    for obj in objects)
    sheet = multiview(objects, modes=("CLAY", "UV_CHECKER") if unwrapped else ("CLAY",),
                               filepath=str(run.out_dir / _check_file(run)))
    run.health = _plain(reports[objects[0].name])
    run.snapshot = _plain(sheet)
    return {"health": reports, "snapshot": sheet}


_RUN: dict[str, Callable[[_Run], Any]] = {
    "import": _import, "clean": _clean, "normalize": _normalize, "symmetry": _symmetry, "segment": _segment,
    "retopo": _retopo, "uv": _uv, "transfer": _transfer, "delight": _delight, "rig": _rig, "skin": _skin,
    "check": _check,
}


def _writes(step: str, run: _Run) -> set[str]:
    """The names of the files ``step`` writes into ``out_dir`` (before it runs)."""
    if step == "transfer":
        return {base_color_file(name) for name in run.finals}
    if step == "delight":
        return {_delit_file(_object(name)) for name in run.finals}
    if step == "check":
        return {_check_file(run)}
    return set()


def _files(folder: Path, names: set[str]) -> dict[str, tuple[int, int]]:
    """Of the files ``names``, those in ``folder``, by name: (size, modification time in ns)."""
    found: dict[str, tuple[int, int]] = {}
    for name in names:
        try:
            stat = (folder / name).stat()
        except OSError:
            continue
        found[name] = (stat.st_size, stat.st_mtime_ns)
    return found


def _undo_files(folder: Path, names: set[str], before: dict[str, tuple[int, int]]) -> str:
    """Delete the files ``names`` a failed step wrote into ``folder`` new (those not in
    ``before``): only these, so a file something else put there meanwhile stays. What was done,
    for its warning ('' for nothing)."""
    after = _files(folder, names)
    removed: list[str] = []
    stuck: list[str] = []
    for file in sorted(set(after) - set(before)):
        try:
            (folder / file).unlink()
            removed.append(file)
        except OSError:
            stuck.append(file)
    rewritten = sorted(file for file in set(after) & set(before) if after[file] != before[file])
    notes: list[str] = []
    if removed:
        notes.append(f"removed the files it wrote ({', '.join(removed)})")
    if stuck:
        notes.append(f"could not remove {', '.join(stuck)}")
    if rewritten:
        notes.append(f"the files it rewrote stay rewritten ({', '.join(rewritten)})")
    return "; ".join(notes)


def _skipped(step: str, run: _Run, wanted: set[str]) -> str | None:
    """Why ``step`` does not run, or None."""
    if step not in wanted:
        return "not in steps"
    if step == "check" and not run.finals:
        return "no object to check"
    if step == "import" and run.path is None:
        return "the source is an object"
    if step == "transfer" and run.finals == [run.high]:
        return "no retopology to bake onto (retopo did not run)"
    if step == "delight" and any(_first_texture(_object(name)) is None for name in run.finals):
        return "no base-colour image to de-light"
    if step in ("rig", "skin") and run.kind == "PROP":
        return "a PROP gets no rig"
    if step == "skin" and run.rig is None:
        return "no rig (rig did not run)"
    return None


def _warnings(step: str, result: Any) -> list[str]:
    """The ``warning`` of a step's result, or of each of its per-object results."""
    if not isinstance(result, Mapping):
        return []
    if "warning" in result:
        return [f"{step}: {result['warning']}"]
    return [f"{step} ({key}): {item['warning']}" for key, item in result.items()
            if isinstance(item, Mapping) and "warning" in item]


def _source(source: object, wanted: set[str]) -> tuple[Path | None, bpy.types.Object | None]:
    if isinstance(source, str | Path):
        path = Path(bpy.path.abspath(str(source)))
        if "import" not in wanted:
            raise ValueError("steps must include 'import' when the source is a file")
        if path.suffix.lower() not in FORMATS:
            raise ValueError(f"source must be a {', '.join(FORMATS)} file, not {str(path)!r}")
        if not path.is_file():
            raise ValueError(f"source {str(path)!r} is not a file")
        return path, None
    obj, _mesh = mesh_object(source, "source")
    return None, obj


def _steps_arg(steps: object) -> set[str]:
    if steps is None:
        return set(STEPS)
    if isinstance(steps, str) or not isinstance(steps, Sequence):
        raise TypeError(f"steps must be a sequence of names from STEPS, not {steps!r}")
    return {choice("steps", step, STEPS) for step in steps}


@returns("object", "parts", "steps", "failed_step", "health", "snapshot", "warnings")
def ingest(
    source: str | Path | bpy.types.Object,
    *,
    out_dir: str,
    kind: str = "CHARACTER",
    height: float | None = None,
    target_faces: int = 12000,
    texture_size: int = 2048,
    steps: Sequence[str] | None = None,
    symmetrize: bool = False,
    separate: bool = False,
    name: str | None = None,
) -> dict[str, Any]:
    """
    Make a generated mesh (Meshy, Tripo and the like) a game-ready asset: run ``STEPS`` in
    order, each in a ``checkpoint.transaction``.

    - ``import``: ``import_mesh`` (skipped for an object source, which is changed in place).
    - ``clean``, ``normalize`` (``kind``, ``height``), ``symmetry`` (with ``symmetrize``, the
      side with more vertices is mirrored onto the other when the plane is X, scores 0.9 or more
      and passes through x = 0; otherwise a warning says why not), ``segment``.
    - ``retopo``: ``retopo.quad_remesh`` to ``target_faces``, mirrored when ``symmetrize``
      mirrored the mesh (otherwise both sides are remeshed, so one-sided parts keep their side);
      the generated mesh is then hidden (kept: the later steps
      read it) and its segments are carried to the new faces (nearest face). With ``separate``,
      the mesh is split by segment (``separate``) and each part remeshed on its own, the faces
      shared out by area (200 at least each).
      A mesh QuadriFlow makes nothing of is simplified to triangles (``retopo.simplify``), with a warning.
    - ``uv``: ``uv.unwrap`` at ``texture_size``, every face with a place of its own (``lay_flat``).
      ``transfer``: the generated colour baked onto
      the retopology (``transfer``). ``delight``: its painted-in lighting taken out (``delight``,
      a constant per carried segment), and the material shown the result.
    - ``rig`` and ``skin`` (CHARACTER only): ``rig.guess_markers`` and ``rig.finger_markers`` on the generated mesh,
      ``rig.build_rig`` (UE5 mannequin bones) as ``<name>_rig``, ``skin.bind`` and ``rig.bind_fingers``, then
      ``skin.check_weights`` and ``skin.check_deformation``.
    - ``check``: ``health.report`` and a ``snapshot.multiview`` sheet (clay and UV checker).

    A step that fails is undone (the file is as it was before that step; the images it wrote
    into ``out_dir`` that were not there before are deleted, by the names it writes them under,
    so a file anything else put there stays; one it wrote over stays so, as its warning says), recorded
    with its error, and the steps after it are skipped, except ``check``: it still reports on what was
    made before the failure (a refused rig still returns the health and sheet of its mesh).
    Objects and images keep their names: a failed step's references are looked up again by name.

    A 300k-triangle source takes minutes (the UV seams most of them): run it as a job
    (``agent_job_start`` over MCP) rather than in one call that must return quickly.

    :param source: A .glb, .gltf, .fbx or .obj file, or a mesh object.
    :param out_dir: Folder for the textures and the check sheet (created when missing).
    :param kind: ``"CHARACTER"`` (rigged and skinned) or ``"PROP"`` (``KINDS``).
    :param height: Height in metres to scale to (None: keep the size).
    :param target_faces: Quads in the retopology (all parts together).
    :param texture_size: Texture width and height in pixels.
    :param steps: The steps to run (default all); the others are skipped. A file source needs
        ``"import"``.
    :param symmetrize: Mirror the mesh to exact symmetry in the symmetry step.
    :param separate: Split into parts by segment before remeshing.
    :param name: Name of the imported object (default: the file's name), and the prefix of the
        rig and the check sheet.
    :return: {"object": the main result (the retopology, or the largest part's, or the source
        mesh when retopo did not run), "parts": every result mesh, "steps": per step
        {"seconds", "result"} (results as plain data: data-blocks by name), {"seconds", "error"}
        for the step that failed, or {"skipped": why}, "failed_step" (None when none failed),
        "health" (the main object's ``health.report``, None without the check step), "snapshot"
        (the check sheet's ``multiview`` result, or None), "warnings" (from every step)}.
    :raises TypeError: For a source that is neither a path nor a mesh object, or wrong types.
    :raises ValueError: For bad arguments: a missing file or unknown file type, an unknown step,
        ``kind`` or size, or a file source without the import step.
    """
    wanted = _steps_arg(steps)
    path, obj = _source(source, wanted)
    folder = Path(bpy.path.abspath(str(out_dir))) if isinstance(out_dir, str | Path) and str(out_dir) else None  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
    if folder is None:
        raise ValueError(f"out_dir must be a folder path, not {out_dir!r}")
    run = _Run(
        out_dir=folder,
        kind=choice("kind", kind, KINDS),
        height=None if height is None else number("height", height, positive=True),
        target_faces=whole("target_faces", target_faces, low=1),
        texture_size=whole("texture_size", texture_size, low=1, high=_MAX_TEXTURE),
        symmetrize=flag("symmetrize", symmetrize),
        separate=flag("separate", separate),
        name="",
        path=path,
    )
    if name is not None and (not isinstance(name, str) or not name):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"name must be a non-empty name, not {name!r}")
    run.name = name or (path.stem if path is not None else obj.name if obj is not None else "Ingested")
    if obj is not None:
        run.high = obj.name
        run.finals = [obj.name]
        run.sources = {obj.name: obj.name}
    folder.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {}
    failed: str | None = None
    for step in STEPS:
        # After a failure only the check runs on: it changes nothing, and reports on what was made.
        if failed is not None and step != "check":
            report[step] = {"skipped": f"{failed!r} failed"}
            continue
        reason = _skipped(step, run, wanted)
        if reason is not None:
            report[step] = {"skipped": reason}
            continue
        saved = copy.deepcopy(run)
        writes = _writes(step, run)
        files = _files(run.out_dir, writes)
        start = time.perf_counter()
        try:
            with transaction():
                result = _RUN[step](run)
        except RolledBack as rolled:
            cause = rolled.__cause__ if rolled.__cause__ is not None else rolled
            run = saved
            failed = failed or step  # the first failure is the one that stopped the pipeline
            error = f"{type(cause).__name__}: {cause}"
            report[step] = {"seconds": round(time.perf_counter() - start, 3), "error": error}
            undone = _undo_files(run.out_dir, writes, files)
            run.warnings.append(f"{step} failed and was undone: {error}" + (f"; {undone}" if undone else ""))
            continue
        seconds = time.perf_counter() - start
        report[step] = {"seconds": round(seconds, 3), "result": _plain(result)}
        run.warnings.extend(_warnings(step, result))

    parts = [_object(final) for final in run.finals]
    return {
        "object": parts[0] if parts else None,
        "parts": parts,
        "steps": report,
        "failed_step": failed,
        "health": run.health,
        "snapshot": run.snapshot,
        "warnings": run.warnings,
    }
