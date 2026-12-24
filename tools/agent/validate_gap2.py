# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Run the second gap list's character steps over a real character and record what they report:
drape a pattern skirt on its body and skin it, retarget a BVH walk onto its skeleton, export it
for Unreal Engine 5 and read the files back, and write it as a layered USD asset with an outfit
variant set.

Usage::

    blender -b --factory-startup --python tools/agent/validate_gap2.py -- \\
        <character.fbx> <out_dir> [--name NAME] [--body Body] [--cell 320] [--blend]

The FBX is read, never written. Everything goes to ``out_dir``: ``results.json`` (each step's
status, seconds and numbers, or its error, as ``validate_hero.py`` writes it), the walk's BVH,
snapshot sheets of the skirt at rest and mid-stride, the UE5 export (``ue5/``), the USD asset
(``usd/``) and its Hydra Storm render (and, with ``--blend``, the scene as ``gap2.blend``).
A failed step is recorded and the next one runs. The character is expected to have UE
mannequin bone names, face -Y, and have a material named Body (``--body`` names another).

No motion capture ships with the character, so the walk is made here: a CMU-named skeleton
(the hip joints between the hips and the thighs, as CMU's files have) keyed with the planted
walk of the mocap tests, written by Blender's BVH exporter and read back by its importer.

The worktree's ``scripts/modules`` is put first on ``sys.path``, so the package validated is
the one beside this script, not the installed copy.
"""

import argparse
import contextlib
import json
import math
import sys
import time
import traceback
from collections.abc import Generator, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast


def _use_worktree_modules() -> None:
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts" / "modules"))
    sys.path.insert(1, str(root / "tests" / "python" / "agent"))  # mocap_rigs: the test walk
    for name in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
        del sys.modules[name]


_use_worktree_modules()

# The imports below must follow the path change above, which picks the package to validate.
import agent
import bmesh
import bpy
import numpy as np
from agent import export, garment, mocap, skin, snapshot, usd
from mathutils import Vector
from mocap_rigs import Body, armature_bones, build, cmu, key_walk

#: Degrees the upper arms are raised sideways for the drape.
_ARMS_OUT = 35.0


class Recorder:
    """Each step's status, seconds and numbers (or error), written as JSON."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir: Path = out_dir
        self.steps: dict[str, dict[str, Any]] = {}

    @contextlib.contextmanager
    def step(self, name: str) -> Generator[dict[str, Any]]:
        entry: dict[str, Any] = {}
        start = time.perf_counter()
        try:
            yield entry
            entry["status"] = "ok"
        except Exception as error:  # noqa: BLE001 (a failed step is the finding: record it and go on)
            entry["status"] = "failed"
            entry["error"] = f"{type(error).__name__}: {error}"
            entry["traceback"] = traceback.format_exc(limit=8)
        entry["seconds"] = round(time.perf_counter() - start, 3)
        self.steps[name] = entry
        print(f"[validate] {name}: {entry['status']} ({entry['seconds']} s)"
              + (f" {entry['error']}" if "error" in entry else ""), flush=True)

    def write(self, header: Mapping[str, Any]) -> Path:
        path = self.out_dir / "results.json"
        path.write_text(json.dumps({**header, "steps": self.steps}, indent=1, default=str))
        return path


def _brief(value: Any, limit: int = 12) -> Any:
    """``value`` with long lists cut to their first ``limit`` items (and their count), floats
    rounded, and ID properties as plain dicts and lists."""
    for plain in ("to_dict", "to_list"):  # IDPropertyGroup, IDPropertyArray
        convert: Any = getattr(value, plain, None)
        if callable(convert):
            value = convert()
    if isinstance(value, Mapping):
        return {str(k): _brief(v, limit) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_brief(v, limit) for v in value[:limit]]
        return items if len(value) <= limit else {"count": len(value), "first": items}
    if isinstance(value, float):
        return round(value, 6)
    return value


def _scene() -> bpy.types.Scene:
    scene = bpy.context.scene
    assert scene is not None
    return scene


def _mesh(obj: bpy.types.Object) -> bpy.types.Mesh:
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{obj.name!r} is not a mesh object")
    return obj.data


def _select_only(obj: bpy.types.Object) -> None:
    view_layer = bpy.context.view_layer
    assert view_layer is not None
    for other in view_layer.objects:
        other.select_set(False)
    obj.select_set(True)
    view_layer.objects.active = obj


def _split(source: bpy.types.Object, material: str, name: str) -> bpy.types.Object:
    """A copy of ``source`` with only the faces of ``material`` (weights, modifiers and parent
    kept), linked to the scene."""
    index = next((i for i, slot in enumerate(source.material_slots)
                  if slot.material is not None and slot.material.name == material), None)
    if index is None:
        raise ValueError(f"{source.name!r} has no material {material!r}")
    obj, data = source.copy(), _mesh(source).copy()
    assert obj is not None and data is not None
    obj.data = data
    obj.name = data.name = name
    _scene().collection.objects.link(obj)
    bm = bmesh.new()
    bm.from_mesh(data)
    doomed: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = [
        f for f in bm.faces if f.material_index != index]
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    for face in bm.faces:
        face.material_index = 0
    bm.to_mesh(data)
    bm.free()
    kept = data.materials[index]
    data.materials.clear()
    data.materials.append(kept)
    return obj


def _bone_head(arm: bpy.types.Object, bone: str) -> Vector:
    """``bone``'s head in world space, as posed now."""
    assert arm.pose is not None
    return arm.matrix_world @ arm.pose.bones[bone].head


def _rest_head(arm: bpy.types.Object, bone: str) -> Vector:
    assert isinstance(arm.data, bpy.types.Armature)
    return arm.matrix_world @ arm.data.bones[bone].head_local


def _hull_perimeter(points: np.ndarray) -> float:
    """The perimeter of the convex hull of 2D ``points`` (monotone chain)."""
    pts = sorted({(float(x), float(y)) for x, y in np.round(points, 5)})
    if len(pts) < 3:
        return 0.0

    def turn(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    upper: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return sum(math.dist(hull[i - 1], hull[i]) for i in range(len(hull)))


def _girth(points: np.ndarray, z: float, centre_x: float, half_width: float) -> float:
    """The convex girth of world ``points`` in a 3 cm slab at height ``z``, within
    ``half_width`` of ``centre_x`` (which leaves out arms hanging beside the hips)."""
    near = points[(np.abs(points[:, 2] - z) < 0.015) & (np.abs(points[:, 0] - centre_x) < half_width)]
    return _hull_perimeter(near[:, :2])


def _world_points(obj: bpy.types.Object) -> np.ndarray:
    data = _mesh(obj)
    co = np.empty(len(data.vertices) * 3, dtype=np.float64)
    data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    m = np.array(obj.matrix_world, dtype=np.float64)
    return co @ m[:3, :3].T + m[:3, 3]


def _measure(arm: bpy.types.Object, body: bpy.types.Object) -> dict[str, float]:
    """Skirt measurements from the body: waist and hip girths, the hip depth and a length to
    a little above the knee."""
    points = _world_points(body)
    pelvis, thigh, knee = (_rest_head(arm, b) for b in ("pelvis", "thigh_l", "calf_l"))
    waist_z = _rest_head(arm, "spine_02").z
    half = 2.5 * abs(thigh.x - pelvis.x)
    hips = [(_girth(points, z, pelvis.x, half), z) for z in np.linspace(thigh.z - 0.15, thigh.z, 6)]
    hip, hip_z = max(hips)
    return {"waist": _girth(points, waist_z, pelvis.x, half), "hip": hip, "hip_depth": float(waist_z - hip_z),
            "length": 0.8 * float(waist_z - knee.z), "waist_z": float(waist_z)}


@contextlib.contextmanager
def _posed(arm: bpy.types.Object, rotations: Mapping[str, tuple[float, float, float]]) -> Generator[None]:
    """The named pose bones turned to local Euler XYZ ``rotations`` (degrees) for a while, then
    every pose bone's rotation (and rotation mode) as it was, also when the body fails."""
    assert arm.pose is not None
    view_layer = bpy.context.view_layer
    assert view_layer is not None
    saved = [(bone, bone.rotation_mode, bone.rotation_euler.copy(), bone.rotation_quaternion.copy(),
              tuple(cast(Iterable[float], cast(object, bone.rotation_axis_angle))))
             for bone in arm.pose.bones if bone.name in rotations]
    try:
        for bone, *_ in saved:
            bone.rotation_mode = "XYZ"
            bone.rotation_euler = tuple(math.radians(a) for a in rotations[bone.name])
        view_layer.update()
        yield
    finally:
        for bone, mode, euler, quaternion, axis_angle in saved:
            bone.rotation_mode = mode  # pyright: ignore[reportAttributeAccessIssue]  # read back as str, written as its enum
            bone.rotation_euler = euler
            bone.rotation_quaternion = quaternion
            bone.rotation_axis_angle = axis_angle  # pyright: ignore[reportAttributeAccessIssue]  # the stub wants its array class
        view_layer.update()


def _walk_bvh(path: Path) -> tuple[dict[str, list[tuple[int, int]]], int]:
    """Key the test walk on a CMU-named skeleton, write it with Blender's BVH exporter and
    remove the skeleton. Returns the planted frames of each foot and the last frame."""
    body = Body(spine=3, neck=2, hip_joints=True, arm_angle=45.0)
    rig = build("CMU", cmu, body)
    contacts = key_walk(rig, body, start=1, steps=6, half=12)
    last = 1 + 6 * 12
    scene = _scene()
    scene.frame_start, scene.frame_end = 1, last
    _select_only(rig)
    result = bpy.ops.export_anim.bvh(filepath=str(path), frame_start=1, frame_end=last, rotate_mode="ZXY")
    if "FINISHED" not in result:
        raise RuntimeError(f"the BVH exporter returned {sorted(result)}")
    action = rig.animation_data.action if rig.animation_data else None
    data = rig.data
    bpy.data.objects.remove(rig)
    if isinstance(data, bpy.types.Armature):
        bpy.data.armatures.remove(data)
    if action is not None:
        bpy.data.actions.remove(action)
    return contacts, last


def _slide(arm: bpy.types.Object, bone: str, ranges: Sequence[tuple[int, int]]) -> list[float]:
    """For each planted range, the farthest ``bone``'s head moves from where it was on the
    range's first frame (metres, in the ground plane)."""
    scene = _scene()
    slides: list[float] = []
    for first, last in ranges:
        scene.frame_set(first)
        anchor = _bone_head(arm, bone)
        worst = 0.0
        for frame in range(first + 1, last + 1):
            scene.frame_set(frame)
            moved = _bone_head(arm, bone) - anchor
            worst = max(worst, math.hypot(moved.x, moved.y))
        slides.append(worst)
    return slides


def _arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="validate_gap2.py", description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("fbx", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--name", default=None, help="the character's name (default: the FBX name without SK_)")
    parser.add_argument("--body", default="Body", help="the material of the body the skirt drapes on")
    parser.add_argument("--cell", type=int, default=320, help="snapshot cell size in pixels")
    parser.add_argument("--blend", action="store_true", help="also save the scene as gap2.blend")
    return parser.parse_args(list(argv))


def main(argv: Sequence[str]) -> int:
    args = _arguments(argv)
    fbx: Path = args.fbx.resolve()
    out: Path = args.out_dir.resolve()
    name: str = args.name or fbx.stem.removeprefix("SK_")
    out.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out)
    made: dict[str, Any] = {}

    with rec.step("import") as entry:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(fbx), automatic_bone_orientation=False)
        arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
        full = next(o for o in bpy.data.objects if o.type == "MESH")
        assert isinstance(arm.data, bpy.types.Armature)
        body = _split(full, args.body, f"{name}_{args.body}")
        body.hide_render = True  # the drape's collider only: the full mesh is what gets exported
        made.update(arm=arm, full=full, body=body)
        entry.update(armature=arm.name, bones=len(arm.data.bones), mesh=full.name, verts=len(_mesh(full).vertices),
                     body_faces=len(_mesh(body).polygons), armature_scale=arm.matrix_world.to_scale().to_tuple(4))

    with rec.step("skirt") as entry:
        arm, body = made["arm"], made["body"]
        size = _measure(arm, body)
        entry["measurements"] = _brief(size)
        panels, seams = garment.skirt(waist=size["waist"], hip=size["hip"], length=size["length"],
                                      hip_depth=size["hip_depth"], fabric="cotton")
        garment.to_svg(panels, seams, out / "skirt_pattern.svg")
        # The arms hang beside the hips in the rest A-pose: raise them out of the skirt's way while
        # it is arranged, draped and bound (it takes no weight from them), then lower them again.
        raised = skin.resolve_pose(arm, {"upperarm_l": ("abduct", _ARMS_OUT), "upperarm_r": ("abduct", _ARMS_OUT)})
        entry["arms_raised_degrees"] = _ARMS_OUT
        with _posed(arm, raised):
            skirt = garment.build_pattern(panels, seams, name=f"{name}_Overskirt")
            entry["pattern"] = {"panels": [p.name for p in panels], "verts": len(_mesh(skirt).vertices),
                                "faces": len(_mesh(skirt).polygons)}
            entry["radii"] = _brief(garment.arrange_humanoid(skirt, arm, body,
                                                             {"front": "hips_front", "back": "hips_back"}))
            entry["drape"] = _brief(garment.drape(skirt, body))
            entry["welded"] = garment.weld_seams(skirt)
            entry["bind"] = _brief(garment.bind_to_avatar(skirt, body, arm))
        entry["weights"] = _brief(skin.check_weights(skirt, arm))
        deform = skin.check_deformation(skirt, arm)
        entry["deformation"] = {"worst_pose": deform["worst_pose"], "max_error": _brief(deform["max_error"]),
                                "poses": {k: _brief({m: v[m] for m in ("max_stretch", "p99_stretch", "overstretched_edges")})
                                          for k, v in deform["poses"].items()}}
        material = bpy.data.materials.new(f"{name}_Overskirt")
        material.diffuse_color = (0.15, 0.2, 0.45, 1.0)  # pyright: ignore[reportAttributeAccessIssue]  # stub types it as a fixed-size array
        _mesh(skirt).materials.append(material)
        made["skirt"] = skirt
        sheet = snapshot.multiview([made["full"], skirt], views=("front", "right", "back"), modes=("CLAY",),
                                   size=args.cell, filepath=str(out / "skirt.png"))
        entry["snapshot"] = _brief(sheet)

    with rec.step("walk") as entry:
        arm = made["arm"]
        bvh = out / "walk.bvh"
        contacts, last = _walk_bvh(bvh)
        entry["bvh"] = {"file": bvh.name, "bytes": bvh.stat().st_size, "frames": last}
        result = bpy.ops.import_anim.bvh(filepath=str(bvh), axis_forward="Y", axis_up="Z", rotate_mode="NATIVE")
        if "FINISHED" not in result:
            raise RuntimeError(f"the BVH importer returned {sorted(result)}")
        source = bpy.context.object
        assert source is not None and source.type == "ARMATURE"
        made["source"] = source
        source_map = mocap.characterize(source)
        target_map = mocap.characterize(arm)
        entry["characterised"] = {"source": source_map.method, "target": target_map.method,
                                  "source_bones": len(armature_bones(source)),
                                  "target_spine": list(target_map.chain("spine"))}
        start = time.perf_counter()
        action = mocap.retarget(source, arm, name=f"{name}_Walk")
        entry["retarget_seconds"] = round(time.perf_counter() - start, 3)
        made["walk"] = action
        entry["frame_range"] = [action.frame_range[0], action.frame_range[1]]

        # Foot slide over the source's planted frames, here and in the BVH as it was read back.
        feet = {"l": ("LeftFoot", "foot_l"), "r": ("RightFoot", "foot_r")}
        entry["slide_cm"] = {}
        for side, (src_bone, dst_bone) in feet.items():
            ranges = contacts[src_bone]
            entry["slide_cm"][side] = {
                "bvh": round(100 * max(_slide(source, src_bone, ranges)), 2),
                "target": round(100 * max(_slide(arm, dst_bone, ranges)), 2)}

        # Root motion: the hips' travel, against the source's scaled by the legs' ratio.
        scene = _scene()

        def travel(rig: bpy.types.Object, hips: str) -> float:
            scene.frame_set(1)
            a = _bone_head(rig, hips)
            scene.frame_set(last)
            b = _bone_head(rig, hips)
            return math.hypot(b.x - a.x, b.y - a.y)

        def leg(rig: bpy.types.Object, thigh: str, calf: str, foot: str) -> float:
            return ((_rest_head(rig, calf) - _rest_head(rig, thigh)).length
                    + (_rest_head(rig, foot) - _rest_head(rig, calf)).length)

        ratio = leg(arm, "thigh_l", "calf_l", "foot_l") / leg(source, "LeftUpLeg", "LeftLeg", "LeftFoot")
        src_travel, dst_travel = travel(source, "Hips"), travel(arm, "pelvis")
        entry["root_motion"] = {"leg_ratio": round(ratio, 4), "source_m": round(src_travel, 4),
                                "target_m": round(dst_travel, 4),
                                "target_over_scaled_source": round(dst_travel / (src_travel * ratio), 4)}
        heights = []
        for frame in range(1, last + 1):
            scene.frame_set(frame)
            heights.append(_bone_head(arm, "pelvis").z)
        entry["pelvis_height_m"] = {"rest": round(_rest_head(arm, "pelvis").z, 4), "min": round(min(heights), 4),
                                    "max": round(max(heights), 4)}
        found = mocap.detect_contacts(arm, action, ["foot_l", "foot_r"])
        entry["detected_contacts"] = {bone: len(r) for bone, r in found.items()}
        entry["expected_contacts"] = {feet[s][1]: len(contacts[feet[s][0]]) for s in feet}
        balance = mocap.balance_report(arm, action, found)
        entry["balance"] = _brief({k: v for k, v in balance.items() if not isinstance(v, (list, dict))})
        scene.frame_start, scene.frame_end = int(action.frame_range[0]), int(action.frame_range[1])
        source.hide_render = True
        source.hide_set(True)
        if "skirt" in made:
            scene.frame_set(1 + 12 + 6)  # mid-stride: the second step's middle
            sheet = snapshot.multiview([made["full"], made["skirt"]], views=("front", "right"), modes=("CLAY",),
                                       size=args.cell, filepath=str(out / "walk_skirt.png"))
            entry["snapshot"] = _brief(sheet)
            scene.frame_set(1)

    with rec.step("export_ue5") as entry:
        arm, full = made["arm"], made["full"]
        objects = [full, arm] + ([made["skirt"]] if "skirt" in made else [])
        issues = export.check(objects, target="UE5")
        counts: dict[str, int] = {}
        for issue in issues:
            counts[issue.code] = counts.get(issue.code, 0) + 1
        entry["issues"] = counts
        blocking = [i for i in issues if i.code == "TOO_MANY_INFLUENCES" and i.fix]
        if blocking:
            entry["fixed"] = len(blocking) - len(export.fix(blocking))
        animations = [made["walk"].name] if "walk" in made else False
        manifest = export.export_asset(objects, target="UE5", out_dir=str(out / "ue5"), name=name, lods=False,
                                       animations=animations)
        entry["files"] = sorted(Path(str(f.get("path", ""))).name for f in manifest.get("files", [])
                                if isinstance(f, dict))
        entry["manifest_issues"] = len(manifest.get("issues", []))
        checked = export.verify(manifest["manifest_path"])
        entry["verify_ok"] = checked["ok"]
        entry["checks"] = len(checked["checks"])
        entry["failed"] = _brief(checked.get("failed", []))
        if not checked["ok"]:
            raise ValueError(f"{len(checked.get('failed', []))} of {len(checked['checks'])} round-trip checks failed")

    with rec.step("usd") as entry:
        arm, full = made["arm"], made["full"]
        departments: dict[str, Sequence[bpy.types.Object]] = {"model": [full], "look": [full], "rig": [full, arm]}
        if "walk" in made:
            departments["anim"] = [full, arm]
        variants: dict[str, Mapping[str, Sequence[bpy.types.Object]]] | None = None
        if "skirt" in made:
            navy: bpy.types.Object = made["skirt"]
            red = navy.copy()
            assert red is not None
            red.data = _mesh(navy).copy()
            red.name = f"{name}_OverskirtRed"
            _scene().collection.objects.link(red)
            tint = bpy.data.materials.new(f"{name}_OverskirtRed")
            tint.diffuse_color = (0.55, 0.08, 0.08, 1.0)  # pyright: ignore[reportAttributeAccessIssue]  # as above
            _mesh(red).materials[0] = tint
            outfits: dict[str, Sequence[bpy.types.Object]] = {"Navy": [navy], "Red": [red]}
            variants = {"outfit": outfits}
        start = time.perf_counter()
        asset = usd.export_asset(name, str(out / "usd"), departments=departments, variants=variants)
        entry["export_seconds"] = round(time.perf_counter() - start, 3)
        entry["files"] = {p.name: p.stat().st_size for p in sorted(asset.parent.iterdir()) if p.is_file()}
        report = usd.inspect(str(asset))
        entry["inspect"] = {k: _brief(report.get(k)) for k in ("default_prim", "up_axis", "meters_per_unit",
                                                               "layer_stack", "variant_sets", "errors")}
        entry["prims"] = len(report.get("prims", []))
        if report.get("errors"):
            raise ValueError(f"composition errors: {report['errors']}")
        start = time.perf_counter()
        png = usd.render_storm(str(asset), str(out / "usd_storm.png"), size=512)
        entry["storm"] = {"png": png.name if png else None, "seconds": round(time.perf_counter() - start, 3)}

    if args.blend:
        with rec.step("save_blend") as entry:
            result = bpy.ops.wm.save_as_mainfile(filepath=str(out / "gap2.blend"))
            if "FINISHED" not in result or not (out / "gap2.blend").exists():
                raise RuntimeError(f"saving gap2.blend returned {sorted(result)}")
            entry["file"] = "gap2.blend"

    header = {"character": name, "fbx": fbx.name, "blender": bpy.app.version_string,
              "agent_core": agent.core_version}
    print(f"[validate] wrote {rec.write(header)}", flush=True)
    return 0 if all(s["status"] == "ok" for s in rec.steps.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
