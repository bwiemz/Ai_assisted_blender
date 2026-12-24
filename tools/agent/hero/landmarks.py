# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The stubs give foreach_get an ndarray of unknown dtype:
# pyright: reportUnknownMemberType=false

"""
Write ``scripts/modules/agent/hero/landmarks.json``: the hero base's landmarks as vertex indices of
the joined base (``agent.hero.base.join_neck`` on the bundled body and head), and the topology
they index (``agent.hero.character.topology_hash``)::

    python3 tools/agent/hero/landmarks.py [--blender <blender>] [--out <landmarks.json>]

Run it again whenever ``hero_base.blend`` or ``join_neck`` changes the joined base's faces:
``agent.hero.base_character`` refuses a ``landmarks.json`` made for another topology. It runs in
a Blender started with factory settings, on this worktree's ``scripts/modules``.

- **The face's** (``agent.retopo.templates.LANDMARKS``): ``agent.retopo.fit.guess_landmarks`` on
  the head part alone, but ``neck_front`` and ``neck_back``: the front and back of the neck
  part's middle ring, on the midline.
- **The body's** (``agent.hero.character.BODY_LANDMARKS``): the first skin a ray meets from a
  joint ``agent.rig.markers_from_mesh`` finds: up from the shoulder, back from the elbow, up from
  the wrist, forward from the chest beside the sternum, out from the hip joint, forward from the
  knee, out from the ankle, back from low in the heel, out at the torso's narrowest height
  between pelvis and chest (the waist), and down from the pelvis (the crotch).

A left landmark (``_L``, +x) is the vertex on the left nearest the mean of its guess and its
right twin's mirror image; the right one is the vertex nearest its mirror image. A middle one is
the midline vertex nearest its guess.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import bpy.types
    import numpy as np
    import numpy.typing as npt

    Point = Sequence[float] | npt.NDArray[np.float64]
    Ints = npt.NDArray[np.int64]

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_paths import BLENDER  # noqa: E402 # pyright: ignore[reportImplicitRelativeImport]

WORKTREE = Path(__file__).resolve().parents[3]
OUT = WORKTREE / "scripts/modules/agent/hero/landmarks.json"
MIDDLE = ("lip_top", "lip_bottom", "nose_tip", "chin", "forehead", "crown", "neck_front", "neck_back", "crotch")
#: Mirror twins further apart than this (metres, on the joined base) fail the run.
MIRROR_TOLERANCE = 1e-3
#: A midline vertex is one within this of x = 0.
MIDLINE = 1e-4


def write(out: Path = OUT, *, blender: Path = BLENDER) -> None:
    """
    Write ``out`` from a Blender started with factory settings (module notes).

    :raises subprocess.CalledProcessError: When the run in Blender fails.
    """
    _ = subprocess.run([str(blender), "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                        str(Path(__file__).resolve()), "--", "--inside", str(out.resolve())], check=True)


# -- Inside Blender ---------------------------------------------------------------------------


def _use_worktree_modules() -> None:
    sys.path.insert(0, str(WORKTREE / "scripts" / "modules"))
    for name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
        del sys.modules[name]


class _Snap:
    """Vertex lookups on the joined base (world space, which is its object space)."""

    def __init__(self, obj: bpy.types.Object) -> None:
        import numpy as np
        from mathutils.bvhtree import BVHTree

        mesh = cast("bpy.types.Mesh", obj.data)
        co = np.zeros(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        self.co: npt.NDArray[np.float64] = co.reshape(-1, 3)
        self.starts: Ints = np.zeros(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_start", self.starts)
        self.totals: Ints = np.zeros(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_total", self.totals)
        self.corners: Ints = np.zeros(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("vertex_index", self.corners)
        polygons = [self.corners[s:s + t].tolist() for s, t in zip(self.starts.tolist(), self.totals.tolist(), strict=True)]
        self.bvh: BVHTree = BVHTree.FromPolygons(self.co.tolist(), polygons)

    def verts_of(self, faces: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """The vertices of ``faces`` (indices)."""
        import numpy as np

        return np.unique(np.concatenate([self.corners[self.starts[f]:self.starts[f] + self.totals[f]]
                                         for f in faces.tolist()]))

    def nearest(self, point: Point, among: npt.NDArray[Any]) -> int:
        """The vertex of ``among`` (indices) nearest ``point``."""
        import numpy as np

        return int(among[int(np.argmin(np.linalg.norm(self.co[among] - np.asarray(point), axis=1)))])

    def twin(self, index: int) -> tuple[int, float]:
        """The vertex nearest ``index``'s mirror image, and how far it is."""
        import numpy as np

        image = self.co[index] * np.array((-1.0, 1.0, 1.0))
        found = self.nearest(image, np.arange(len(self.co)))
        return found, math.dist(self.co[found].tolist(), image.tolist())

    def ray(self, origin: Point, direction: Sequence[float]) -> tuple[float, float, float]:
        """Where a ray from ``origin`` first meets the skin."""
        from mathutils import Vector

        hit, _normal, _face, _distance = self.bvh.ray_cast(Vector([float(c) for c in origin]), Vector(direction))
        if hit is None:
            raise RuntimeError(f"no skin from {tuple(origin)} along {tuple(direction)}")
        return (hit.x, hit.y, hit.z)


def _pairs(snap: _Snap, guesses: dict[str, tuple[float, float, float]], among: npt.NDArray[Any],
           marks: dict[str, int]) -> None:
    """Snap ``guesses`` (left names, right names, middle names) into ``marks``, symmetric."""
    import numpy as np

    left = among[snap.co[among, 0] > MIDLINE]
    middle = among[np.abs(snap.co[among, 0]) <= MIDLINE]
    for name, guess in guesses.items():
        if name.endswith("_R"):
            continue
        point = np.asarray(guess)
        if name.endswith("_L"):
            other = guesses.get(name[:-2] + "_R")
            if other is not None:
                point = (point + np.asarray(other) * (-1.0, 1.0, 1.0)) / 2.0
            index = snap.nearest(point, left)
            twin, gap = snap.twin(index)
            if gap > MIRROR_TOLERANCE:
                raise RuntimeError(f"{name}: vertex {index} has no mirror twin within {MIRROR_TOLERANCE} m ({gap:.2g})")
            marks[name], marks[name[:-2] + "_R"] = index, twin
        else:
            if not len(middle):
                raise RuntimeError(f"{name}: no midline vertex to snap to")
            marks[name] = snap.nearest(point * (0.0, 1.0, 1.0), middle)


def _face(obj: bpy.types.Object, snap: _Snap, marks: dict[str, int]) -> None:
    import bmesh
    import bpy
    import numpy as np
    from agent import parts
    from agent.retopo.fit import guess_landmarks

    mesh = cast("bpy.types.Mesh", obj.data)
    head_faces = set(parts.faces_of(obj, "head").tolist())
    copy = cast("bpy.types.Mesh", mesh.copy())
    bm = bmesh.new()
    try:
        bm.from_mesh(copy)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.index not in head_faces], context='FACES')
        bm.to_mesh(copy)
    finally:
        bm.free()
    head = bpy.data.objects.new("LandmarkHead", copy)
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.objects.link(head)
    guesses = {k: (v.x, v.y, v.z) for k, v in guess_landmarks(head).items()}
    confidence = cast(dict[str, float], cast(Any, head["agent_landmark_confidence"]).to_dict())
    bpy.data.objects.remove(head)
    bpy.data.meshes.remove(copy)
    for name in ("neck_front", "neck_back"):
        guesses.pop(name)
    _pairs(snap, guesses, snap.verts_of(parts.faces_of(obj, "head")), marks)
    # The neck's: its midline vertices front and back, the middle one of each by height.
    neck = snap.verts_of(parts.faces_of(obj, "neck"))
    midline = neck[np.abs(snap.co[neck, 0]) <= MIDLINE]
    centre = float(snap.co[neck, 1].mean())
    for name, side in (("neck_front", snap.co[midline, 1] < centre), ("neck_back", snap.co[midline, 1] > centre)):
        chosen = midline[side]
        if not len(chosen):
            raise RuntimeError(f"{name}: the neck has no midline vertex there")
        heights = snap.co[chosen, 2]
        marks[name] = int(chosen[int(np.argmin(np.abs(heights - np.median(heights))))])
    for name, value in sorted(confidence.items()):
        print(f"[landmarks] {name}: confidence {value:.2f}")


def _body(obj: bpy.types.Object, snap: _Snap, marks: dict[str, int]) -> None:
    import numpy as np
    from agent.rig.markers import markers_from_mesh

    joints: dict[str, npt.NDArray[np.float64]] = {k: np.array(v[:], dtype=np.float64)
                                                   for k, v in markers_from_mesh(obj).items()}
    shoulder, elbow, wrist = joints["shoulder_l"], joints["elbow_l"], joints["wrist_l"]
    chest, pelvis, hip = joints["chest"], joints["pelvis"], joints["hip_l"]
    knee, ankle, ground = joints["knee_l"], joints["ankle_l"], joints["ground"]
    up, back, out = (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)
    front, down = (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)
    sides = [snap.ray(pelvis * (0.0, 1.0, 1.0) + (chest - pelvis) * (0.0, t, t), out)
             for t in (i / 23 for i in range(1, 23))]
    guesses = {
        "shoulder_L": snap.ray(shoulder, up),
        "elbow_L": snap.ray(elbow, back),
        "wrist_L": snap.ray(wrist, up),
        "chest_L": snap.ray((0.5 * shoulder[0], chest[1], chest[2]), front),
        "waist_L": min(sides, key=lambda p: p[0]),
        "hip_L": snap.ray((0.0, hip[1], hip[2]), out),
        "knee_L": snap.ray(knee, front),
        "ankle_L": snap.ray(ankle, out),
        "heel_L": snap.ray((ankle[0], ankle[1], ground[2] + 0.25 * (ankle[2] - ground[2])), back),
        "crotch": snap.ray(pelvis, down),
    }
    _pairs(snap, guesses, np.arange(len(snap.co)), marks)


def inside(out: Path) -> None:
    """Join the bundled base, find its landmarks and write ``out`` (module notes)."""
    _use_worktree_modules()
    import bpy
    from agent import hero
    from agent.hero.character import BODY_LANDMARKS, topology_hash
    from agent.retopo.templates import LANDMARKS

    _ = bpy.ops.wm.read_factory_settings(use_empty=True)
    body, head = hero.base.load("BODY"), hero.base.load("HEAD")
    obj = bpy.data.objects[cast(str, hero.base.join_neck(body, head)["object"])]
    snap = _Snap(obj)
    marks: dict[str, int] = {}
    _face(obj, snap, marks)
    _body(obj, snap, marks)
    wanted = set(LANDMARKS) | set(BODY_LANDMARKS)
    if set(marks) != wanted:
        raise RuntimeError(f"landmarks missing {sorted(wanted - set(marks))}, extra {sorted(set(marks) - wanted)}")
    for name, index in sorted(marks.items()):
        print(f"[landmarks] {name}: vertex {index} at {tuple(round(float(c), 4) for c in snap.co[index])}")
    topology = topology_hash(obj)
    out.write_text(json.dumps({"topology": topology, "landmarks": dict(sorted(marks.items()))}, indent=1) + "\n")
    print(f"[landmarks] wrote {out} for topology {topology[:12]}")


def main(argv: Sequence[str]) -> None:
    """Parse the arguments (module notes) and write, or, given ``--inside`` in Blender, run the search."""
    if "--inside" in argv:
        inside(Path(list(argv)[list(argv).index("--inside") + 1]))
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _ = parser.add_argument("--out", type=Path, default=OUT, help="the landmarks file to write")
    _ = parser.add_argument("--blender", type=Path, default=BLENDER, help="the Blender to run in")
    args = parser.parse_args(argv)
    write(args.out, blender=args.blender)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
