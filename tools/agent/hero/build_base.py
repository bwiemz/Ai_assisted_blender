# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The stubs give foreach_get and foreach_set an ndarray of unknown dtype:
# pyright: reportUnknownMemberType=false

"""
Build ``scripts/modules/agent/hero/data/hero_base.blend``, the hero's base meshes, once, from
two CC0 sources (``doc/agent/2026-12-05-gap-list-6-decisions.md``, Task 148)::

    python3 tools/agent/hero/build_base.py <mpfb2-v2.0.18-source.zip> <human_base_meshes_bundle.blend> <out.blend>

- **The body:** MPFB2 2.0.18's default human (its bundled base mesh at the default macros: CC0
  under MPFB2's LICENSE.md, part C), its helper geometry removed and its head cut away on the
  quad ring through the throat at the neck joint, which leaves one open neck loop. Its 20 shape
  keys are MPFB2's build targets as deltas from that body, each end a key of its own (slider 0 to
  1): the macros muscle, weight, height and proportions (``build_<name>`` at 1,
  ``build_<name>_low`` at 0), and six measured targets (``build_<name>`` the ``incr`` target,
  ``build_<name>_low`` the ``decr`` one). One end is not the other's negative: a measured
  target's ``decr`` differs from minus its ``incr`` by up to 64 % of its largest move (the
  waist's alone is exact).
- **The head:** Human Base Meshes' ``Head - Stylized`` (``GEO-head_stylized``), its neck cut away
  up to the neck's narrowest ring (where its wall is upright, as the body's is at its cut; below
  it the neck flares towards the shoulders), which leaves one open neck loop. Only its mesh is
  kept: the source's custom properties and drivers are dropped.

MPFB2 (GPL code) runs only in a Blender started by this script, with ``BLENDER_USER_RESOURCES``
a temporary folder: it is never installed in the user's Blender, and none of its code reaches the
output. The bundle is checked against its sha256 and MPFB2 against its manifest's version.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import bmesh.types
    import bpy.types
    import numpy.typing as npt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_paths import BLENDER  # noqa: E402 # pyright: ignore[reportImplicitRelativeImport]

MPFB_VERSION = "2.0.18"
MPFB_URL = "https://github.com/makehumancommunity/mpfb2/tree/v2.0.18/src/mpfb/data"
HEAD_SHA256 = "5fb27e381f878720099b2eeacaa7092b26d375f42dd97c269b537b2da92e3fc9"
HEAD_COMMIT = "3caf5ff0c64ab59a3b99a1a2292a9381d3a3a3d0"
HEAD_URL = (f"https://projects.blender.org/studio/asset-bundles/src/commit/{HEAD_COMMIT}"
            "/human_base_meshes/human_base_meshes_bundle.blend")
HEAD_SOURCE = "GEO-head_stylized"
BODY_NAME, HEAD_NAME = "HeroBase.Body", "HeroBase.Head"
PROVENANCE = {
    BODY_NAME: {"source": f"MPFB2 {MPFB_VERSION}: its bundled base mesh and modelling targets at the default "
                          "macros, helper geometry removed, cut below the head",
                "version": MPFB_VERSION, "licence": "CC0-1.0", "url": MPFB_URL},
    HEAD_NAME: {"source": "Blender Studio, Human Base Meshes: 'Head - Stylized' (GEO-head_stylized, by Julien "
                          "Kaspar), its neck cut at its narrowest ring",
                "version": "1.4.1", "licence": "CC0-1.0", "url": HEAD_URL},
}
#: The macros keyed at both ends: (key, MPFB property, value).
MACROS: tuple[tuple[str, str, float], ...] = tuple(
    (f"build_{name}{suffix}", name, value)
    for name in ("muscle", "weight", "height", "proportions") for suffix, value in (("", 1.0), ("_low", 0.0)))
#: The measured targets, keyed at both ends: (key, MPFB targets summed at the incr end; the
#: ``_low`` key sums their decr ends).
TARGETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("build_chest", ("measure-bust-circ-incr",)),
    ("build_waist", ("measure-waist-circ-incr",)),
    ("build_hips", ("measure-hips-circ-incr",)),
    ("build_shoulders", ("measure-shoulder-dist-incr",)),
    ("build_legs", ("upperlegs-height-incr", "lowerlegs-height-incr")),
    ("build_arms", ("measure-upperarm-length-incr", "measure-lowerarm-length-incr")),
)
#: Every key, in the order the body holds them.
KEYS: tuple[str, ...] = (*(key for key, _name, _value in MACROS),
                         *(name for key, _names in TARGETS for name in (key, f"{key}_low")))
_DEFAULT_MACRO = 0.5
_MIDLINE = 1e-4  # |x| of a vertex on the mirror plane
_RING_STEPS = 400
_RING_SPREAD = 0.08  # the most a neck ring may climb, in metres
_NECK_ROWS = 10  # how many rows up the head's neck to look for its narrowest ring
_MPFB_PREFIX = "src/mpfb/"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _extract_mpfb(source: Path, user: Path) -> None:
    """MPFB2's add-on folder (``src/mpfb``) of the source zip, as the extension ``mpfb`` of the
    scratch user folder ``user``; refused unless its manifest is version :data:`MPFB_VERSION`."""
    target = user / "extensions" / "user_default" / "mpfb"
    with zipfile.ZipFile(source) as archive:
        members = [name for name in archive.namelist() if not name.endswith("/")]
        roots = {name.split("/", 1)[0] for name in members}
        if len(roots) != 1:
            raise ValueError(f"{source}: not one source tree ({sorted(roots)[:3]})")
        prefix = f"{roots.pop()}/{_MPFB_PREFIX}"
        manifest = archive.read(f"{prefix}blender_manifest.toml").decode()
        if f'version = "{MPFB_VERSION}"' not in manifest:
            raise ValueError(f"{source}: MPFB2's manifest is not version {MPFB_VERSION}")
        for name in members:
            if not name.startswith(prefix):
                continue
            relative = Path(name[len(prefix):])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"{source}: unsafe member {name!r}")
            out = target / relative
            out.parent.mkdir(parents=True, exist_ok=True)
            _ = out.write_bytes(archive.read(name))


def build(mpfb_zip: Path, bundle: Path, out: Path, *, blender: Path = BLENDER) -> None:
    """
    Build ``out`` in a Blender whose user resources are a temporary folder (module notes).

    :raises ValueError: For a missing input, a bundle whose sha256 is not :data:`HEAD_SHA256`, or
        an MPFB2 source of another version.
    :raises subprocess.CalledProcessError: When the build in Blender fails.
    """
    for given in (mpfb_zip, bundle):
        if not given.is_file():
            raise ValueError(f"{given} is not a file")
    if _sha256(bundle) != HEAD_SHA256:
        raise ValueError(f"{bundle}: sha256 is not Human Base Meshes v1.4.1's ({HEAD_SHA256})")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hero_base_") as scratch:
        user = Path(scratch) / "user"
        _extract_mpfb(mpfb_zip, user)
        env = {**os.environ, "BLENDER_USER_RESOURCES": str(user)}
        _ = subprocess.run([str(blender), "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                            str(Path(__file__).resolve()), "--", "--inside", str(bundle.resolve()),
                            str(out.resolve())], env=env, check=True)


# -- Inside Blender ---------------------------------------------------------------------------


def _mpfb() -> tuple[Any, Any, Any]:
    """MPFB2's HumanService, TargetService and HumanObjectProperties, the add-on enabled from the
    scratch user folder (an extension's package name is only known once it is loaded)."""
    import importlib

    import bpy

    user = os.environ.get("BLENDER_USER_RESOURCES", "")
    config = Path.home() / ".config" / "blender"
    if not user or Path(user).resolve().is_relative_to(config.resolve()):
        raise RuntimeError("BLENDER_USER_RESOURCES must be a scratch folder, not the user's Blender")
    if "FINISHED" not in bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb"):
        raise RuntimeError("MPFB2 did not enable")

    def find(path: str, name: str) -> Any:
        for module in list(sys.modules):
            if module.endswith(path):
                return getattr(importlib.import_module(module), name)
        raise RuntimeError(f"MPFB2 has no {path}")

    return (find("mpfb.services.humanservice", "HumanService"), find("mpfb.services.targetservice", "TargetService"),
            find("mpfb.entities.objectproperties", "HumanObjectProperties"))


def _positions(obj: bpy.types.Object) -> npt.NDArray[Any]:
    """The evaluated positions of every vertex of ``obj`` (its shape keys mixed), in object space."""
    import bpy
    import numpy as np

    bpy.context.view_layer.update()
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    if mesh is None:
        raise RuntimeError(f"{obj.name} has no mesh to evaluate")
    try:
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
    finally:
        evaluated.to_mesh_clear()
    return co.reshape(-1, 3)


def _neck_ring(seeds: Sequence[bmesh.types.BMVert]) -> list[bmesh.types.BMEdge]:
    """The first closed quad edge ring around the neck from one of ``seeds`` (front midline
    vertices, in order of preference): walked sideways, each next edge the one sharing no face
    with the last, climbing at most :data:`_RING_SPREAD`."""
    for seed in seeds:
        sideways = max(seed.link_edges, key=lambda e: abs((e.other_vert(seed).co - seed.co).normalized().x))
        ring, here, last = [sideways], sideways.other_vert(seed), sideways
        while here is not seed and len(ring) < _RING_STEPS and len(here.link_edges) == 4:
            faces = set(last.link_faces)
            ahead = [e for e in here.link_edges if e is not last and not faces & set(e.link_faces)]
            if len(ahead) != 1:
                break
            last = ahead[0]
            ring.append(last)
            here = last.other_vert(here)
        heights = [v.co.z for e in ring for v in e.verts]
        if here is seed and max(heights) - min(heights) <= _RING_SPREAD and \
                any(v.co.y > seed.co.y for e in ring for v in e.verts):
            return ring
    raise RuntimeError("no closed ring around the neck")


def _cut(bm: bmesh.types.BMesh, ring: Sequence[bmesh.types.BMEdge], away: bmesh.types.BMFace) -> int:
    """Delete the faces reached from ``away`` without crossing ``ring``; their count."""
    import bmesh

    wall = set(ring)
    reached, stack = {away}, [away]
    while stack:
        face = stack.pop()
        for edge in face.edges:
            if edge in wall:
                continue
            for other in edge.link_faces:
                if other not in reached:
                    reached.add(other)
                    stack.append(other)
    if len(reached) * 2 > len(bm.faces):
        raise RuntimeError(f"the cut would remove {len(reached)} of {len(bm.faces)} faces: the ring is not closed")
    bmesh.ops.delete(bm, geom=list(reached), context="FACES")
    return len(reached)


def _body() -> tuple[bpy.types.Object, dict[str, float]]:
    """The body object (module notes) and, per measured target, how far its decr end is from
    the negative of its incr end (the largest gap over the largest incr move)."""
    import bmesh
    import bpy
    import numpy as np

    humans, targets, properties = _mpfb()
    human = humans.create_human()
    for modifier in human.modifiers:  # "Hide helpers": every vertex is evaluated, in order
        modifier.show_viewport = False
    if not np.allclose(np.array(human.matrix_world), np.eye(4)):
        raise RuntimeError("MPFB2's human is not at the origin")
    default = _positions(human)
    deltas: dict[str, npt.NDArray[Any]] = {}
    for key, name, value in MACROS:
        properties.set_value(name, value, entity_reference=human)
        targets.reapply_macro_details(human)
        deltas[key] = _positions(human) - default
        properties.set_value(name, _DEFAULT_MACRO, entity_reference=human)
        targets.reapply_macro_details(human)
    if not np.allclose(_positions(human), default, atol=1e-6):
        raise RuntimeError("the default macros did not come back")

    def target(name: str) -> npt.NDArray[Any]:
        path = targets.target_full_path(name)
        if path is None or Path(path).name != f"{name}.target.gz":
            raise RuntimeError(f"MPFB2 has no target {name!r} ({path})")
        block = targets.load_target(human, path, weight=1.0, name=f"agent_{name}")
        try:
            return _positions(human) - default
        finally:
            human.shape_key_remove(block)

    symmetry: dict[str, float] = {}
    for key, names in TARGETS:
        deltas[key] = sum((target(name) for name in names), np.zeros_like(default))
        deltas[f"{key}_low"] = sum((target(name.replace("-incr", "-decr")) for name in names), np.zeros_like(default))
        symmetry[key] = float(np.abs(deltas[key] + deltas[f"{key}_low"]).max() / np.abs(deltas[key]).max())

    group = human.vertex_groups["body"].index
    skin = [any(g.group == group and g.weight > 0.0 for g in v.groups) for v in human.data.vertices]
    neck = human.vertex_groups["joint-neck"].index
    neck_z = float(np.mean([default[v.index, 2] for v in human.data.vertices
                            if any(g.group == neck for g in v.groups)]))

    bm = bmesh.new()
    try:
        bm.from_mesh(human.data)
        for vert, co in zip(bm.verts, default, strict=True):
            vert.co = co
        index = bm.verts.layers.int.new("agent_mpfb_index")
        for vert in bm.verts:
            vert[index] = vert.index
        bmesh.ops.delete(bm, geom=[v for v, kept in zip(bm.verts, skin, strict=True) if not kept], context="VERTS")
        front = sorted((v for v in bm.verts if abs(v.co.x) < _MIDLINE and v.co.y < 0.0),
                       key=lambda v: abs(v.co.z - neck_z))
        ring = _neck_ring(front[:6])
        _ = _cut(bm, ring, max(bm.faces, key=lambda f: f.calc_center_median().z))
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        kept = np.array([v[index] for v in bm.verts])
        bm.verts.layers.int.remove(index)
        mesh = bpy.data.meshes.new(BODY_NAME)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    for name in [a.name for a in mesh.attributes if a.name.startswith(".sculpt") or a.name == "agent_mpfb_index"]:
        mesh.attributes.remove(mesh.attributes[name])
    body = bpy.data.objects.new(BODY_NAME, mesh)
    basis = default[kept]
    _ = body.shape_key_add(name="Basis", from_mix=False)
    for key in KEYS:
        block = body.shape_key_add(name=key, from_mix=False)
        block.data.foreach_set("co", (basis + deltas[key][kept]).ravel())
        block.slider_min, block.slider_max, block.value = 0.0, 1.0, 0.0
    return body, symmetry


def _narrowest(bm: bmesh.types.BMesh) -> int:
    """
    Cut the open neck of ``bm`` up to its narrowest ring (by mean distance from the ring's centre
    across z), among its first :data:`_NECK_ROWS` rows that are each a ring of as many vertices as
    the open loop; how many rows that cut.
    """
    import bmesh
    import numpy as np

    loop = {v for e in bm.edges if e.is_boundary for v in e.verts}
    rows, seen = [loop], set(loop)
    while len(rows) < _NECK_ROWS:
        row = {e.other_vert(v) for v in rows[-1] for e in v.link_edges} - seen
        if len(row) != len(loop):
            break
        rows.append(row)
        seen |= row

    def radius(row: set[bmesh.types.BMVert]) -> float:
        co = np.array([v.co[:2] for v in row])
        return float(np.linalg.norm(co - co.mean(axis=0), axis=1).mean())

    best = min(range(len(rows)), key=lambda k: radius(rows[k]))
    if best:
        ring = [e for e in bm.edges if e.verts[0] in rows[best] and e.verts[1] in rows[best]]
        away = next(f for e in bm.edges if e.is_boundary for f in e.link_faces)
        _ = _cut(bm, ring, away)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    return best


def _head(bundle: Path) -> bpy.types.Object:
    """The stylized head, appended from ``bundle``, its neck cut at its narrowest ring (module notes)."""
    import bmesh
    import bpy

    libraries: Any = bpy.data.libraries
    with libraries.load(str(bundle), link=False) as (_source, target):
        target.objects = [HEAD_SOURCE]
    head = cast("bpy.types.Object", cast(object, target.objects[0]))  # names in, objects out
    mesh = head.data
    assert isinstance(mesh, bpy.types.Mesh)
    mesh.transform(head.matrix_world)
    head.matrix_world.identity()
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.normal_update()
        walls = [v for v in bm.verts if abs(v.co.x) < _MIDLINE and v.co.y < 0.0 and v.link_faces
                 and all(abs(f.normal.z) < 0.5 for f in v.link_faces)]
        ring = _neck_ring(sorted(walls, key=lambda v: v.co.z)[:6])
        _ = _cut(bm, ring, min(bm.faces, key=lambda f: f.calc_center_median().z))
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        print(f"[hero_base] head: neck cut {_narrowest(bm)} rows higher, at its narrowest ring")
        bm.to_mesh(mesh)
    finally:
        bm.free()
    head.animation_data_clear()
    head.modifiers.clear()
    for owner in (head, mesh):
        for key in list(owner.keys()):
            del owner[key]
    mesh.materials.clear()
    for name in [a.name for a in mesh.attributes if a.name.startswith(".sculpt")]:
        mesh.attributes.remove(mesh.attributes[name])
    head.name, mesh.name = HEAD_NAME, HEAD_NAME
    return head


def inside(bundle: Path, out: Path) -> None:
    """The build in Blender: both objects, with provenance, written alone to ``out``."""
    import bpy

    body, symmetry = _body()
    head = _head(bundle)
    for obj in (body, head):
        obj["agent_provenance"] = PROVENANCE[obj.name]
    meshes = [obj.data for obj in (body, head)]
    keys = body.data.shape_keys if isinstance(body.data, bpy.types.Mesh) else None
    blocks: set[bpy.types.ID] = {body, head, *(m for m in meshes if m is not None), *((keys,) if keys else ())}
    bpy.data.libraries.write(str(out), blocks, fake_user=True, compress=True)
    for obj in (body, head):
        mesh = obj.data
        assert isinstance(mesh, bpy.types.Mesh)
        print(f"[hero_base] {obj.name}: {len(mesh.vertices)} vertices, {len(mesh.polygons)} faces")
    for key, gap in symmetry.items():
        print(f"[hero_base] {key}: decr differs from minus incr by {gap:.1%} of its largest move")
    print(f"[hero_base] wrote {out}")


def main(argv: Sequence[str]) -> None:
    """Parse the arguments (module notes) and build, or, given ``--inside`` in Blender, run the build."""
    if "--inside" in argv:
        rest = list(argv[list(argv).index("--inside") + 1:])
        inside(Path(rest[0]), Path(rest[1]))
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _ = parser.add_argument("mpfb_zip", type=Path, help="MPFB2 v2.0.18's source zip (GitHub tag v2.0.18)")
    _ = parser.add_argument("bundle", type=Path, help="human_base_meshes_bundle.blend (v1.4.1)")
    _ = parser.add_argument("out", type=Path, help="the .blend to write")
    _ = parser.add_argument("--blender", type=Path, default=BLENDER, help="the Blender to build in")
    args = parser.parse_args(argv)
    build(args.mpfb_zip, args.bundle, args.out, blender=args.blender)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
