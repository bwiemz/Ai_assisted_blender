# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""The inside of the mouth: a bag behind the lips joined into the head, teeth and a tongue."""

from __future__ import annotations

__all__ = ("mouth_interior",)

import math
from collections.abc import Callable, Sequence
from typing import Any, cast

import bmesh
import bpy
import numpy as np
import numpy.typing as npt

from .._hung import slot_of
from .._numbers import finite
from .._result import returns

Array = npt.NDArray[np.float64]

#: The bag's rings: how far behind the lips (a fraction of ``depth``) and how far each has turned
#: from the lips' outline into the sack's ellipse.
_RINGS: tuple[tuple[float, float], ...] = ((0.2, 0.7), (0.5, 1.0), (0.8, 1.0))
#: The sack's half width and half height just behind the lips, as fractions of the mouth's width.
_SACK = (0.45, 0.4)
#: A bag vertex's share of its lip vertex's shape-key movement falls by this much at the back.
_FADE = 0.6
#: Each UV ring's way from the lip outline to its centre, in the mouth opening's own UV hole.
_UV_SHRINK = (0.25, 0.5, 0.75)
_NO_OPENING = "no mouth opening: cut one, or pass lip_loop"
_LIP_LANDMARKS = ("lip_top", "lip_bottom", "mouth_corner_L", "mouth_corner_R")
_ARC_SEGMENTS = 12


def _check_bool(value: object, arg: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{arg} must be True or False, not {value!r}")
    return value


def _bone(armature: bpy.types.Object, name: object, arg: str, word: str) -> str:
    """``name`` checked against the armature's bones, or the bone named most like ``word``."""
    data = armature.data
    assert isinstance(data, bpy.types.Armature)
    bones = [bone.name for bone in data.bones]
    if name is not None:
        if not isinstance(name, str):
            raise TypeError(f"{arg} must be a bone name, not {name!r}")
        if name not in bones:
            raise ValueError(f"{arg}: {armature.name!r} has no bone {name!r}")
        return name
    tests: tuple[Callable[[str], bool], ...] = (
        lambda n: n == word, lambda n: n.endswith(word), lambda n: word in n)
    for test in tests:
        found = [bone for bone in bones if test(bone.lower()) and not (word == "head" and "jaw" in bone.lower())]
        if found:
            return found[0]
    raise ValueError(f"{arg}: {armature.name!r} has no bone named like {word!r}; pass {arg}")


def _border_loops(bm: bmesh.types.BMesh) -> list[list[int]]:
    """The mesh's open borders, each a closed loop of vertex indices (branching borders left out)."""
    links: dict[int, list[int]] = {}
    for edge in bm.edges:
        if len(edge.link_faces) == 1:
            a, b = (v.index for v in edge.verts)
            links.setdefault(a, []).append(b)
            links.setdefault(b, []).append(a)
    loops: list[list[int]] = []
    seen: set[int] = set()
    for start, ends in links.items():
        if start in seen:
            continue
        seen.add(start)
        if len(ends) != 2:
            continue
        loop, previous, current = [start], start, ends[0]
        simple = True
        while current != start:
            if current in seen or len(links[current]) != 2:
                simple = False
                break
            seen.add(current)
            loop.append(current)
            a, b = links[current]
            previous, current = current, (b if a == previous else a)
        if simple and len(loop) >= 3:
            loops.append(loop)
    return loops


def _auto_loop(head: bpy.types.Object, bm: bmesh.types.BMesh, rest: Array) -> list[int]:
    """The template's mouth border, else the open border centred low on the front of the head."""
    loops = _border_loops(bm)
    raw = head.get("agent_landmarks")
    if raw is not None and hasattr(raw, "get"):
        marks = {int(raw.get(name)) for name in _LIP_LANDMARKS if isinstance(raw.get(name), int)}
        for loop in loops:
            if marks.intersection(loop):
                return loop
    low, high = rest.min(axis=0), rest.max(axis=0)
    span = np.maximum(high - low, 1e-12)
    best: tuple[float, list[int]] | None = None
    for loop in loops:
        x, y, z = ((rest[loop].mean(axis=0) - low) / span).tolist()
        # Centred left to right, in the front third (the face looks along -Y), in the lower half.
        if abs(x - 0.5) <= 0.1 and y <= 1.0 / 3.0 and z <= 0.5 and (best is None or y < best[0]):
            best = (y, loop)
    if best is None:
        raise ValueError(_NO_OPENING)
    return best[1]


def _given_loop(lip_loop: object, bm: bmesh.types.BMesh) -> list[int]:
    if isinstance(lip_loop, (str, bytes)) or not isinstance(lip_loop, Sequence):
        raise TypeError(f'lip_loop must be "AUTO" or a list of vertex indices, not {lip_loop!r}')
    loop: list[int] = []
    items: Sequence[object] = lip_loop
    for k, index in enumerate(items):
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(f"lip_loop[{k}] must be a vertex index, not {index!r}")
        if not 0 <= index < len(bm.verts):
            raise ValueError(f"lip_loop[{k}]: no vertex {index} (the head has {len(bm.verts)})")
        loop.append(index)
    if len(loop) < 3 or len(set(loop)) != len(loop):
        raise ValueError(f"lip_loop must be 3 or more different vertices, not {loop}")
    for a, b in zip(loop, loop[1:] + loop[:1], strict=True):
        edge = bm.edges.get((bm.verts[a], bm.verts[b]))
        if edge is None or len(edge.link_faces) != 1:
            raise ValueError(f"lip_loop: {a}-{b} is not an open border edge; give the loop around the "
                             "mouth hole in order")
    return loop


def _oriented(bm: bmesh.types.BMesh, loop: list[int]) -> list[int]:
    """The loop in the direction the head's faces run along it."""
    a, b = bm.verts[loop[0]], bm.verts[loop[1]]
    edge = bm.edges.get((a, b))
    assert edge is not None
    return loop if edge.link_loops[0].vert == a else loop[:1] + loop[:0:-1]


def _unit(v: Array) -> Array:
    length = float(np.linalg.norm(v))
    if length < 1e-12:
        raise ValueError("head: its transform has a zero scale")
    return v / length


def _arc(width: float, deep: float, top: bool) -> tuple[Array, list[tuple[int, ...]], list[list[tuple[float, float]]]]:
    """A row of teeth: a band bent round a half ellipse (mouth frame: x right, y back, z up)."""
    rx, y0, y1 = 0.3 * width, 0.22 * deep, 0.6 * deep
    height, thick, gap = 0.09 * width, 0.035 * width, 0.01 * width
    z0, z1 = (gap, gap + height) if top else (-gap - height, -gap)
    points: list[tuple[float, float, float]] = []
    for j in range(_ARC_SEGMENTS + 1):
        phi = -0.5 * math.pi + math.pi * j / _ARC_SEGMENTS
        px, py = rx * math.sin(phi), y0 + (y1 - y0) * (1.0 - math.cos(phi))
        tx, ty = rx * math.cos(phi), (y1 - y0) * math.sin(phi)
        length = math.hypot(tx, ty)
        nx, ny = ty / length, -tx / length  # towards the lips
        for side, z in ((1.0, z0), (1.0, z1), (-1.0, z1), (-1.0, z0)):  # outer bottom, outer top, inner top, inner bottom
            points.append((px + side * nx * 0.5 * thick, py + side * ny * 0.5 * thick, z))
    faces: list[tuple[int, ...]] = []
    uvs: list[list[tuple[float, float]]] = []
    for j in range(_ARC_SEGMENTS):
        for k in range(4):
            a, b = 4 * j + k, 4 * j + (k + 1) % 4
            faces.append((a, b, b + 4, a + 4))
            u0, u1 = j / _ARC_SEGMENTS, (j + 1) / _ARC_SEGMENTS
            v0, v1 = 0.1 + 0.225 * k, 0.1 + 0.225 * (k + 1)
            uvs.append([(u0, v0), (u0, v1), (u1, v1), (u1, v0)])
    last = 4 * _ARC_SEGMENTS
    faces += [(0, 1, 2, 3), (last + 3, last + 2, last + 1, last)]
    uvs += [[(0.0, 0.0), (0.0, 0.08), (0.08, 0.08), (0.08, 0.0)],
            [(0.1, 0.0), (0.1, 0.08), (0.18, 0.08), (0.18, 0.0)]]
    return np.array(points), faces, uvs


def _part(name: str, head: bpy.types.Object, frame: Callable[[Array], Array], build: Callable[[bmesh.types.BMesh], None],
          bone: str | None, armature: bpy.types.Object | None, made: list[bpy.types.ID]) -> bpy.types.Object:
    """A mouth part: ``build`` makes it in the mouth frame, ``frame`` takes it to the head's space."""
    bm = bmesh.new()
    try:
        build(bm)
        co = frame(np.array([v.co[:] for v in bm.verts], dtype=np.float64))
        for v, p in zip(bm.verts, co.tolist(), strict=True):
            v.co = p
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        for face in bm.faces:
            face.smooth = True
        mesh = bpy.data.meshes.new(name)
        made.append(mesh)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    made.append(obj)
    collections = head.users_collection
    (collections[0] if collections else bpy.context.scene.collection).objects.link(obj)
    obj.parent = head  # its vertices are in the head's space
    if armature is not None and bone is not None:
        group = obj.vertex_groups.new(name=bone)
        group.add(list(range(len(mesh.vertices))), 1.0, 'REPLACE')
        modifier = obj.modifiers.new("Armature", 'ARMATURE')
        assert isinstance(modifier, bpy.types.ArmatureModifier)
        modifier.object = armature
    return obj


@returns("bag", "teeth_upper", "teeth_lower", "tongue", "lip_loop", "weights")
def mouth_interior(head: bpy.types.Object, *, lip_loop: Sequence[int] | str = "AUTO", depth: float | None = None,
                   teeth: bool = True, tongue: bool = True, armature: bpy.types.Object | None = None,
                   jaw_bone: str | None = None, head_bone: str | None = None) -> dict[str, Any]:
    """
    Close the mouth opening with a bag behind the lips, joined into the head, and add teeth and a
    tongue: what an open mouth shows.

    The bag continues the lips backwards in 3 rings that swell into an ellipsoid sack (as wide as
    0.9 of the mouth and 0.8 of it high) and close at the back in a fan, its faces turned inward,
    smooth or flat and with the material of the lip faces beside them, its UVs filling the
    opening's own hole in the head's UV maps. In every shape key a bag vertex moves with the lip
    vertex its ring started from, less with depth (60 % less at the back), so ``jawOpen`` opens
    the bag with the lips; run ``rig.add_arkit_shapes`` first, as it needs the open mouth.

    The two rows of teeth (bands bent round the mouth, 0.6 of its width across) and the tongue are
    separate objects, ``<head>_teeth_upper``, ``<head>_teeth_lower`` and ``<head>_tongue``,
    parented to the head in its space. With an armature, the bag's vertices take their lip
    vertex's weights for the armature's bones, giving way with depth to the head bone above the
    lips' line and the jaw below (half each on it); the upper teeth go wholly to the head bone,
    the lower teeth and the tongue to the jaw, each with an Armature modifier.

    :param head: The head: a mesh object facing -Y (Z up) with an open mouth.
    :param lip_loop: The opening's border vertices, in order, or "AUTO": a template head's
        (``retopo.anime_head`` or ``fit_template``) mouth border, found by its lip landmarks;
        otherwise the open border centred low on the front of the head.
    :param depth: How far the bag reaches behind the lips (world units; default 0.6 of the
        mouth's width).
    :param teeth: Add the teeth.
    :param tongue: Add the tongue.
    :param armature: Weight the bag, teeth and tongue to this armature's head and jaw bones.
    :param jaw_bone: The jaw bone (default: the bone named most like "jaw").
    :param head_bone: The head bone (default: the bone named most like "head").
    :return: ``bag`` (the bag's vertex indices in the head), ``teeth_upper``, ``teeth_lower`` and
        ``tongue`` (object names, None when not made), ``lip_loop`` (the border's vertex indices,
        in the order the head's faces run along it), ``weights`` (``{"head", "jaw"}`` bone names,
        None without an armature).
    :raises TypeError: For a head that is not a mesh object, an armature that is not an
        armature, or arguments of the wrong type.
    :raises ValueError: For a head with no mouth opening ("no mouth opening"), with a drawn mouth
        (``agent.hero.drawn.mouth``, as an anime character has) or in Edit mode, a lip_loop that is
        not an open border in order, a depth that is not over 0, a bone the armature lacks, or a
        bone name without an armature.
    """
    if not isinstance(head, bpy.types.Object) or not isinstance(head.data, bpy.types.Mesh):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"head must be a mesh object, not {head!r}")
    mesh = head.data
    if head.mode == 'EDIT':
        raise ValueError(f"head: {head.name!r} is in Edit mode; switch to Object mode first")
    if slot_of(head, "MOUTH") is not None:
        raise ValueError(f"head: {head.name!r} has a drawn mouth, which would hide a modelled one: take it off first "
                         "(agent.hero.drawn.erase)")
    deep: float | None = None
    if depth is not None:
        given = cast(object, depth)
        if isinstance(given, bool) or not isinstance(given, (int, float)):
            raise TypeError(f"depth must be a number, not {depth!r}")
        if not finite(given) or given <= 0.0:
            raise ValueError(f"depth must be over 0, not {depth!r}")
        deep = float(given)
    make_teeth, make_tongue = _check_bool(teeth, "teeth"), _check_bool(tongue, "tongue")
    bones: dict[str, str] | None = None
    rig = cast(object, armature)
    if rig is not None:
        if not isinstance(rig, bpy.types.Object) or rig.type != 'ARMATURE':
            raise TypeError(f"armature must be an armature object, not {armature!r}")
        bones = {"head": _bone(rig, head_bone, "head_bone", "head"), "jaw": _bone(rig, jaw_bone, "jaw_bone", "jaw")}
    elif jaw_bone is not None or head_bone is not None:
        raise ValueError("jaw_bone and head_bone need an armature: pass armature")
    if isinstance(lip_loop, str) and lip_loop != "AUTO":
        raise ValueError(f'lip_loop must be "AUTO" or a list of vertex indices, not {lip_loop!r}')

    count = len(mesh.vertices)
    keys = mesh.shape_keys
    blocks: dict[str, Array] = {}
    if keys is not None:
        for block in keys.key_blocks:
            co = np.zeros(count * 3, dtype=np.float64)
            block.data.foreach_get("co", co)
            blocks[block.name] = co.reshape(-1, 3)
    co = np.zeros(count * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    before: Array = co.reshape(-1, 3)
    rest = blocks[keys.reference_key.name] if keys is not None else before

    made: list[bpy.types.ID] = []
    groups_made: list[str] = []
    written = False
    loop: list[int] = []
    added = 0
    bm = bmesh.new()
    original: bmesh.types.BMesh | None = None
    try:
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        loop = _auto_loop(head, bm, rest) if isinstance(lip_loop, str) else _given_loop(lip_loop, bm)
        loop = _oriented(bm, loop)

        # The mouth's frame, in world space.
        matrix = np.array(head.matrix_world, dtype=np.float64)
        linear, offset = matrix[:3, :3], matrix[:3, 3]
        right = _unit(linear[:, 0])
        back = _unit(linear[:, 1] - float(linear[:, 1] @ right) * right)
        up = np.cross(right, back)
        lips = rest[loop] @ linear.T + offset
        centre = lips.mean(axis=0)
        x, y, z = (lips - centre) @ right, (lips - centre) @ back, (lips - centre) @ up
        width = float(x.max() - x.min())
        if width < 1e-9:
            raise ValueError("lip_loop: the loop has no width across the head")
        deep = 0.6 * width if deep is None else deep
        inverse = np.linalg.inv(matrix)

        def to_head(points: Array) -> Array:
            """Mouth-frame points (x right, y back, z up from the lips' centre) in the head's space."""
            world = centre + points[:, :1] * right + points[:, 1:2] * back + points[:, 2:3] * up
            return world @ inverse[:3, :3].T + inverse[:3, 3]

        # The bag: rings from the lips' outline into the sack's ellipse, then the back.
        theta = np.arctan2(z / max(float(np.abs(z).max()), 1e-12), x / max(float(np.abs(x).max()), 1e-12))
        half_x, half_z = _SACK[0] * width, _SACK[1] * width
        rings: list[Array] = []
        for s, turn in _RINGS:
            g = math.sqrt(1.0 - s * s)
            px = x + (half_x * g * np.cos(theta) - x) * turn
            pz = z + (half_z * g * np.sin(theta) - z) * turn
            py = s * deep + (1.0 - turn) * np.maximum(y, 0.0)
            rings.append(np.column_stack([px, py, pz]))
        frame_points = np.vstack([*rings, np.array([[0.0, deep, 0.0]])])
        bag_co = to_head(frame_points)
        n = len(loop)
        depths = np.concatenate([np.full(n, s) for s, _ in _RINGS] + [np.array([1.0])])

        # Shape keys and weights, from the lip vertex each bag vertex started from.
        follow = np.zeros((len(bag_co), n))
        for k in range(len(_RINGS)):
            follow[np.arange(k * n, (k + 1) * n), np.arange(n)] = 1.0
        follow[-1, :] = 1.0 / n
        follow *= (1.0 - _FADE * depths)[:, None]

        deform = bm.verts.layers.deform.verify()
        if bones is not None:
            for name in bones.values():
                if head.vertex_groups.get(name) is None:
                    head.vertex_groups.new(name=name)
                    groups_made.append(name)
        index = {g.name: g.index for g in head.vertex_groups}

        # Join the bag into the head.
        lip_verts = [bm.verts[i] for i in loop]
        new = [bm.verts.new(p) for p in bag_co.tolist()]
        rows = [lip_verts, *[new[k * n:(k + 1) * n] for k in range(len(_RINGS))]]
        uv_layers = list(bm.loops.layers.uv.values())
        beside = []
        lip_uv: list[list[tuple[float, float]]] = [[] for _ in uv_layers]
        for i in range(n):
            edge = bm.edges.get((lip_verts[i], lip_verts[(i + 1) % n]))
            assert edge is not None
            corner = edge.link_loops[0]
            beside.append(corner.face)
            for layer, uvs in zip(uv_layers, lip_uv, strict=True):
                uvs.append(tuple(corner[layer].uv))
        uv_of: list[dict[bmesh.types.BMVert, Array]] = []
        for uvs in lip_uv:
            at = np.array(uvs, dtype=np.float64)
            middle = at.mean(axis=0)
            table = {v: at[i] for i, v in enumerate(lip_verts)}
            for k, shrink in enumerate(_UV_SHRINK):
                for i in range(n):
                    table[rows[k + 1][i]] = at[i] + (middle - at[i]) * shrink
            table[new[-1]] = middle
            uv_of.append(table)
        faces: list[tuple[bmesh.types.BMFace, bmesh.types.BMFace]] = []
        for k in range(len(_RINGS)):
            outer, inner = rows[k], rows[k + 1]
            for i in range(n):
                j = (i + 1) % n
                faces.append((bm.faces.new((outer[j], outer[i], inner[i], inner[j])), beside[i]))
        last = rows[-1]
        for i in range(n):
            faces.append((bm.faces.new((last[(i + 1) % n], last[i], new[-1])), beside[i]))
        for face, near in faces:
            face.material_index, face.smooth = near.material_index, near.smooth
            for layer, table in zip(uv_layers, uv_of, strict=True):
                for corner in face.loops:
                    corner[layer].uv = tuple(table[corner.vert].tolist())

        if bones is not None:
            ours = {index[name] for name in index if armature is not None and name in cast(Any, armature.data).bones}
            lip_weights = np.zeros((n, len(index)))
            for i, v in enumerate(lip_verts):
                for group, weight in v[deform].items():
                    if group in ours:
                        lip_weights[i, group] = weight
            heights = frame_points[:, 2] / half_z
            jaw_share = np.clip((1.0 - heights) / 2.0, 0.0, 1.0)
            jaw_share = jaw_share * jaw_share * (3.0 - 2.0 * jaw_share)
            rigid = np.zeros((len(new), len(index)))
            rigid[:, index[bones["head"]]] = 1.0 - jaw_share
            rigid[:, index[bones["jaw"]]] += jaw_share
            source = np.vstack([np.repeat(lip_weights[None], len(_RINGS), axis=0).reshape(-1, len(index)),
                                lip_weights.mean(axis=0, keepdims=True)])
            mixed = (1.0 - depths)[:, None] * source + depths[:, None] * rigid
            mixed /= np.maximum(mixed.sum(axis=1, keepdims=True), 1e-12)
            for v, row in zip(new, mixed, strict=True):
                for group in np.flatnonzero(row > 1e-6).tolist():
                    v[deform][group] = float(row[group])

        names: dict[str, str | None] = {"teeth_upper": None, "teeth_lower": None, "tongue": None}
        if make_teeth:
            for key, top, bone in (("teeth_upper", True, "head"), ("teeth_lower", False, "jaw")):
                points, polygons, uvs = _arc(width, deep, top)

                def build(part: bmesh.types.BMesh, points: Array = points, polygons: list[tuple[int, ...]] = polygons,
                          uvs: list[list[tuple[float, float]]] = uvs) -> None:
                    verts = [part.verts.new(p) for p in points.tolist()]
                    layer = part.loops.layers.uv.new("UVMap")
                    for polygon, corners in zip(polygons, uvs, strict=True):
                        face = part.faces.new([verts[i] for i in polygon])
                        for corner, uv in zip(face.loops, corners, strict=True):
                            corner[layer].uv = uv

                part = _part(f"{head.name}_{key}", head, to_head, build, None if bones is None else bones[bone],
                             armature, made)
                names[key] = part.name
        if make_tongue:
            def tongue_shape(part: bmesh.types.BMesh) -> None:
                part.loops.layers.uv.new("UVMap")
                bmesh.ops.create_uvsphere(part, u_segments=16, v_segments=8, radius=1.0, calc_uvs=True)
                for v in part.verts:
                    v.co = (0.2 * width * v.co.x, deep * (0.5 + 0.3 * v.co.y), width * (0.07 * v.co.z - 0.17))

            part = _part(f"{head.name}_tongue", head, to_head, tongue_shape, None if bones is None else bones["jaw"],
                         armature, made)
            names["tongue"] = part.name

        original = bmesh.new()
        original.from_mesh(mesh)
        written = True
        bm.to_mesh(mesh)
        added = len(new)
        mesh.vertices.foreach_set("co", np.vstack([before, bag_co]).ravel())
        if keys is not None:
            for block in keys.key_blocks:
                start = blocks[block.name]
                moved = bag_co + follow @ (start[loop] - rest[loop])
                block.data.foreach_set("co", np.vstack([start, moved]).ravel())
        mesh.update()
    except BaseException:
        for block in reversed(made):
            if isinstance(block, bpy.types.Object):
                bpy.data.objects.remove(block)
            elif isinstance(block, bpy.types.Mesh):
                bpy.data.meshes.remove(block)
        for name in groups_made:
            group = head.vertex_groups.get(name)
            if group is not None:
                head.vertex_groups.remove(group)
        if written and original is not None:
            original.to_mesh(mesh)
            if keys is not None:
                for block in keys.key_blocks:
                    if block.name in blocks:
                        block.data.foreach_set("co", blocks[block.name].ravel())
            mesh.update()
        raise
    finally:
        bm.free()
        if original is not None:
            original.free()
    return {"bag": list(range(count, count + added)), **names, "lip_loop": loop,
            "weights": None if bones is None else dict(bones)}
