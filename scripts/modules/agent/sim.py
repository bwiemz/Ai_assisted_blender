# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Simulations cached per frame, as Houdini's solvers write them: cloth, soft bodies, grains and
strands in one small-step XPBD solve (``_agent.xpbd_solve``), colliding with meshes that may be
animated and with each other; plus headless bakes of Blender's own Mantaflow fluids and Bullet
rigid bodies. ::

    sim = Sim()
    sim.add_cloth(cape, fabric="silk", pin_group="pin")
    sim.add_grains(bucket, radius=0.01)
    sim.add_collider(statue)
    report = sim.run(1, 120, "//cache/sim")

The caches play back without the solver:

- meshes (cloth, soft bodies) go to ``<name>.pc2``, read by a Mesh Cache modifier ``AgentSim`` put
  first in the object's stack (vertex positions in the object's space);
- grains and strands go to ``<name>_####.ply``, one file of positions per frame, read by a Geometry
  Nodes modifier ``AgentSim`` that imports the scene frame's file (clamped to the cached range).
  Grains get an object of their own, of points with the grain radius.

The solve runs in world space at ``fps`` steps a second. Colliders and the objects whose pinned
vertices or strand roots follow them are evaluated at every frame first; when nothing moves, the
whole run is one solver call that writes each frame as it goes.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import shutil
import struct
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Literal

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from ._numbers import as_float, finite, shown
from ._result import returns
from .garment.fabric import FABRICS, Fabric

__all__ = (
    "BODY_KINDS",
    "FLUID_KINDS",
    "Sim",
    "fluid",
    "rigid_bodies",
)

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
I32 = npt.NDArray[np.int32]

#: What ``Sim`` simulates.
BODY_KINDS: tuple[str, ...] = ("CLOTH", "SOFTBODY", "GRAINS", "STRANDS")
#: What ``fluid`` bakes.
FLUID_KINDS: tuple[str, ...] = ("SMOKE", "FIRE", "LIQUID")

_MODIFIER = "AgentSim"
_MAX_FRAME = 1048574  # Blender's last frame
_MAX_SPAN = 100_000  # frames in one run: a bigger range is a mistake, not a simulation
_MAX_GRAIN_CELLS = 1 << 22  # grid cells tested when filling a mesh with grains
_PC2_HEADER = struct.Struct("<12siiffi")


def _empty_pairs() -> I32:
    return np.zeros((0, 2), dtype=np.int32)


def _empty_f32() -> F32:
    return np.zeros(0, dtype=np.float32)


def _empty_i32() -> I32:
    return np.zeros(0, dtype=np.int32)


@dataclass
class _Body:
    name: str
    kind: str
    #: The mesh or curves object it plays back on; None for grains (their object is made by run).
    obj: bpy.types.Object | None
    #: Rest positions in the object's space (world space for grains).
    local: F64
    inv_mass: F32
    radius: F32
    friction: float
    edges: I32 = field(default_factory=_empty_pairs)
    edge_compliance: F32 = field(default_factory=_empty_f32)
    bends: I32 = field(default_factory=_empty_pairs)
    bend_compliance: F32 = field(default_factory=_empty_f32)
    #: A soft body's closed surface, and the share of its rest volume it is held at.
    tris: I32 | None = None
    pressure: float = 1.0
    #: Particles that follow the object instead of moving freely.
    pinned: I32 = field(default_factory=_empty_i32)
    #: Distance kept from colliders (None: the simulation's thickness); grains and strands keep
    #: at least their radius.
    thickness: float | None = None
    #: The cache file (``.pc2``) or per-frame file prefix (``.ply``), set by ``run``.
    cache: Path | None = None

    @property
    def count(self) -> int:
        return len(self.local)

    @property
    def stem(self) -> str:
        return bpy.path.clean_name(self.name)


# --------------------------------------------------------------------------------------------
# Mesh data


def _check_object(obj: object, arg: str, types: Sequence[str]) -> None:
    """Raises unless ``obj`` (typed loosely: MCP callers send anything) is an object of ``types``."""
    if not isinstance(obj, bpy.types.Object):
        raise TypeError(f"{arg} must be an object, not {type(obj).__name__}")
    if obj.type not in types:
        raise TypeError(f"{arg} must be a {' or '.join(t.lower() for t in types)} object, not {obj.type.lower()}")
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in Edit Mode; leave it first")


def _mesh(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh):
        raise TypeError(f"{obj.name!r} has no mesh")
    return mesh


def _vertices(mesh: bpy.types.Mesh) -> F64:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _triangles(mesh: bpy.types.Mesh) -> I32:
    mesh.calc_loop_triangles()
    tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return tris.reshape(-1, 3)


def _edges(mesh: bpy.types.Mesh) -> I32:
    edges = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    return edges.reshape(-1, 2)


def _wings(tris: I32) -> I32:
    """For each edge shared by two triangles, the two vertices opposite it: bending pairs."""
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    opposite = np.concatenate([tris[:, 2], tris[:, 0], tris[:, 1]])
    key = np.sort(edges, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, opposite = key[order], opposite[order]
    same = np.all(key[1:] == key[:-1], axis=1)
    first = np.flatnonzero(same)
    return np.stack([opposite[first], opposite[first + 1]], axis=1).astype(np.int32)


def _transform(co: F64, matrix: F64) -> F64:
    return co @ matrix[:3, :3].T + matrix[:3, 3]


def _matrix(obj: bpy.types.Object) -> F64:
    return np.array(obj.matrix_world, dtype=np.float64)


def _signed_volume(co: F64, tris: I32) -> float:
    origin = co[tris[0, 0]] if len(tris) else np.zeros(3)
    a, b, c = co[tris[:, 0]] - origin, co[tris[:, 1]] - origin, co[tris[:, 2]] - origin
    return float(np.sum(np.einsum("ij,ij->i", np.cross(a, b), c)) / 6.0)


def _lengths(co: F64, pairs: I32) -> F32:
    return np.linalg.norm(co[pairs[:, 0]] - co[pairs[:, 1]], axis=1).astype(np.float32)


def _evaluated_tris(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> tuple[F32, I32]:
    """An object's evaluated triangles in world space, wound outwards."""
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    if mesh is None:
        raise ValueError(f"collider {obj.name!r} has no mesh")
    try:
        co = _vertices(mesh)
        tris = _triangles(mesh)
    finally:
        evaluated.to_mesh_clear()
    matrix = _matrix(evaluated)
    if np.linalg.det(matrix[:3, :3]) < 0.0:
        tris = tris[:, ::-1].copy()
    world = _transform(co, matrix).astype(np.float32)
    if not np.isfinite(world).all():
        raise ValueError(f"collider {obj.name!r} has vertices that are not finite")
    return world, tris


# --------------------------------------------------------------------------------------------
# Caches


def _write_ply(path: Path, co: F32) -> None:
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(co)}\n"
              "property float x\nproperty float y\nproperty float z\nend_header\n")
    with path.open("wb") as handle:
        _ = handle.write(header.encode("ascii"))
        _ = handle.write(np.ascontiguousarray(co, dtype="<f4").tobytes())


def _ply_path(prefix: Path, frame: int) -> Path:
    return prefix.with_name(f"{prefix.name}{frame:04d}.ply")


class _Caches:
    """
    The files of one run, written frame by frame into a staging folder inside ``folder``;
    ``commit`` moves them into place, ``discard`` removes them. A failed run leaves the caches
    of an earlier run, which objects may still be playing, as they were.
    """

    def __init__(self, folder: Path, bodies: Sequence[_Body], offsets: Sequence[int],
                 matrices: dict[str, list[F64]], frame_start: int, frames: int) -> None:
        self.folder: Path = folder
        self.bodies: Sequence[_Body] = bodies
        self.offsets: Sequence[int] = offsets
        self.matrices: dict[str, list[F64]] = matrices
        self.frame_start: int = frame_start
        self.frames: int = frames
        self.staging: Path = Path(tempfile.mkdtemp(prefix=".agent_sim_", dir=folder))
        self.written: list[str] = []
        self.handles: dict[str, IO[bytes]] = {}
        for body in bodies:
            body.cache = folder / (f"{body.stem}.pc2" if body.kind in ("CLOTH", "SOFTBODY") else f"{body.stem}_")

    def open(self) -> None:
        for body in self.bodies:
            if body.kind in ("CLOTH", "SOFTBODY"):
                assert body.cache is not None
                handle = (self.staging / body.cache.name).open("wb")
                self.handles[body.name] = handle
                self.written.append(body.cache.name)
                _ = handle.write(_PC2_HEADER.pack(b"POINTCACHE2\0", 1, body.count, float(self.frame_start), 1.0,
                                                  self.frames))

    def write(self, index: int, positions: F32) -> None:
        world = positions.reshape(-1, 3)
        frame = self.frame_start + index
        if not np.isfinite(world).all():
            raise ValueError(f"the simulation diverged at frame {frame} (positions are not finite); "
                             "try more substeps, stiffer bodies or a smaller time step")
        for body, offset in zip(self.bodies, self.offsets, strict=True):
            chunk = world[offset:offset + body.count].astype(np.float64)
            if body.obj is not None:
                chunk = _transform(chunk, np.linalg.inv(self.matrices[body.name][index]))
            local = chunk.astype("<f4")
            if body.name in self.handles:
                _ = self.handles[body.name].write(local.tobytes())
            else:
                assert body.cache is not None
                name = _ply_path(body.cache, frame).name
                _write_ply(self.staging / name, local)
                self.written.append(name)

    def close(self) -> None:
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()

    def commit(self) -> None:
        self.close()
        for name in self.written:
            os.replace(self.staging / name, self.folder / name)
        shutil.rmtree(self.staging, ignore_errors=True)

    def discard(self) -> None:
        self.close()
        shutil.rmtree(self.staging, ignore_errors=True)


# --------------------------------------------------------------------------------------------
# Playback


def _mesh_cache(obj: bpy.types.Object, path: Path, frame_start: int) -> None:
    """A Mesh Cache modifier, first in the stack, playing ``path`` from ``frame_start``."""
    existing = obj.modifiers.get(_MODIFIER)
    if existing is not None and existing.type != 'MESH_CACHE':
        obj.modifiers.remove(existing)
        existing = None
    modifier = existing if existing is not None else obj.modifiers.new(_MODIFIER, 'MESH_CACHE')
    assert isinstance(modifier, bpy.types.MeshCacheModifier)
    modifier.cache_format = 'PC2'
    modifier.filepath = str(path)
    modifier.time_mode = 'FRAME'
    modifier.play_mode = 'SCENE'
    modifier.frame_start = float(frame_start)  # sample = scene frame - frame_start
    modifier.frame_scale = 1.0
    modifier.deform_mode = 'OVERWRITE'
    modifier.interpolation = 'LINEAR'
    modifier.forward_axis = 'POS_Y'
    modifier.up_axis = 'POS_Z'
    modifier.factor = 1.0
    index = list(obj.modifiers).index(modifier)
    if index != 0:
        _ = obj.modifiers.move(index, 0)


def _ply_player(body: _Body, frame_start: int, frame_end: int) -> bpy.types.GeometryNodeTree:
    """A node group importing the scene frame's ``.ply``: grains become points, strands move."""
    assert body.cache is not None
    name = f"{_MODIFIER} {body.name}"
    old = bpy.data.node_groups.get(name)
    if old is not None and old.get("agent_sim"):
        bpy.data.node_groups.remove(old)
    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    assert isinstance(tree, bpy.types.GeometryNodeTree)
    tree["agent_sim"] = body.kind
    tree.is_modifier = True
    interface = tree.interface
    assert interface is not None
    _ = interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')  # pyright: ignore[reportArgumentType]
    _ = interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')  # pyright: ignore[reportArgumentType]
    nodes, links = tree.nodes, tree.links
    group_in = nodes.new("NodeGroupInput")
    group_out = nodes.new("NodeGroupOutput")
    scene_time = nodes.new("GeometryNodeInputSceneTime")
    clamp = nodes.new("ShaderNodeClamp")
    clamp.inputs["Min"].default_value = float(frame_start)  # pyright: ignore[reportAttributeAccessIssue]
    clamp.inputs["Max"].default_value = float(frame_end)  # pyright: ignore[reportAttributeAccessIssue]
    number = nodes.new("FunctionNodeValueToString")
    number.data_type = 'INT'  # pyright: ignore[reportAttributeAccessIssue]
    number.inputs["Padding"].default_value = 4  # pyright: ignore[reportAttributeAccessIssue]
    prefix = nodes.new("FunctionNodeInputString")
    prefix.string = str(body.cache)  # pyright: ignore[reportAttributeAccessIssue]
    suffix = nodes.new("FunctionNodeInputString")
    suffix.string = ".ply"  # pyright: ignore[reportAttributeAccessIssue]
    join = nodes.new("GeometryNodeStringJoin")
    importer = nodes.new("GeometryNodeImportPLY")
    _ = links.new(scene_time.outputs["Frame"], clamp.inputs["Value"])
    _ = links.new(clamp.outputs[0], number.inputs["Value"])
    # A multi-input socket lists its newest link first: link the pieces back to front.
    for piece in (suffix.outputs[0], number.outputs[0], prefix.outputs[0]):
        _ = links.new(piece, join.inputs["Strings"])
    _ = links.new(join.outputs[0], importer.inputs["Path"])
    if body.kind == "GRAINS":
        points = nodes.new("GeometryNodeMeshToPoints")
        points.inputs["Radius"].default_value = float(body.radius.max())  # pyright: ignore[reportAttributeAccessIssue]
        _ = links.new(importer.outputs[0], points.inputs["Mesh"])
        _ = links.new(points.outputs[0], group_out.inputs[0])
    else:
        sample = nodes.new("GeometryNodeSampleIndex")
        sample.data_type = 'FLOAT_VECTOR'  # pyright: ignore[reportAttributeAccessIssue]
        sample.domain = 'POINT'  # pyright: ignore[reportAttributeAccessIssue]
        position = nodes.new("GeometryNodeInputPosition")
        index = nodes.new("GeometryNodeInputIndex")
        move = nodes.new("GeometryNodeSetPosition")
        _ = links.new(importer.outputs[0], sample.inputs["Geometry"])
        _ = links.new(position.outputs[0], sample.inputs["Value"])
        _ = links.new(index.outputs[0], sample.inputs["Index"])
        _ = links.new(group_in.outputs[0], move.inputs["Geometry"])
        _ = links.new(sample.outputs[0], move.inputs["Position"])
        _ = links.new(move.outputs[0], group_out.inputs[0])
    for column, node in enumerate(nodes):
        node.location = (column * 200.0, 0.0)
    return tree


def _nodes_player(obj: bpy.types.Object, tree: bpy.types.GeometryNodeTree) -> None:
    existing = obj.modifiers.get(_MODIFIER)
    if existing is not None and existing.type != 'NODES':
        obj.modifiers.remove(existing)
        existing = None
    modifier = existing if existing is not None else obj.modifiers.new(_MODIFIER, 'NODES')
    assert isinstance(modifier, bpy.types.NodesModifier)
    modifier.node_group = tree
    index = list(obj.modifiers).index(modifier)
    if index != 0:
        _ = obj.modifiers.move(index, 0)


def _grains_object(body: _Body) -> bpy.types.Object:
    """The object grains play back on: points at their first positions, made or reused."""
    obj = bpy.data.objects.get(body.name)
    if obj is None or obj.get("agent_sim") != "GRAINS" or obj.type != 'MESH':
        obj = bpy.data.objects.new(body.name, bpy.data.meshes.new(body.name))
        obj["agent_sim"] = "GRAINS"
        bpy.context.scene.collection.objects.link(obj)
    mesh = _mesh(obj)
    mesh.clear_geometry()
    mesh.vertices.add(body.count)
    mesh.vertices.foreach_set("co", body.local.astype(np.float32).ravel())
    mesh.update()
    obj.matrix_world = Matrix.Identity(4)
    return obj


# --------------------------------------------------------------------------------------------
# The solver


def _fabric(value: object) -> Fabric:
    if isinstance(value, Fabric):
        return value
    if not isinstance(value, str):
        raise TypeError(f"fabric must be a Fabric or a name, not {type(value).__name__}")
    if value not in FABRICS:
        raise ValueError(f"unknown fabric {value!r}; fabrics: {', '.join(FABRICS)}")
    return FABRICS[value]


def _check_frames(frame_start: int, frame_end: int) -> None:
    for name, value in (("frame_start", frame_start), ("frame_end", frame_end)):
        if not isinstance(value, int) or isinstance(value, bool):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if not 0 <= frame_start < frame_end <= _MAX_FRAME:
        raise ValueError(f"need 0 <= frame_start < frame_end <= {_MAX_FRAME}, got {frame_start} and {frame_end}")
    if frame_end - frame_start >= _MAX_SPAN:
        raise ValueError(f"at most {_MAX_SPAN} frames in one run, not {frame_end - frame_start + 1}")


def _positive(name: str, value: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"{name} must be a number, not {type(value).__name__}")
    if not (finite(value) and value > 0.0):
        raise ValueError(f"{name} must be positive and finite, not {shown(value)}")
    return float(value)


def _non_negative(name: str, value: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"{name} must be a number, not {type(value).__name__}")
    if not (finite(value) and value >= 0.0):
        raise ValueError(f"{name} must be finite and not negative, not {shown(value)}")
    return float(value)


class Sim:
    """
    One XPBD solve over every body added, run frame by frame into caches.

    :param fps: Frames a second (default: the scene's frame rate when ``run`` starts).
    :param substeps: Solver substeps a frame: more keeps stiff bodies and piles of grains
        from sinking into each other.
    :param gravity: World-space acceleration, m/s².
    :param damping: Velocity lost per second, as a share.
    :param thickness: Distance soft bodies and strands keep from colliders (cloth keeps its
        fabric's thickness, grains their radius).
    :param contact_iterations: Times contacts between particles are solved each substep: more
        keeps deep piles of grains from sinking into each other.
    """

    def __init__(self, fps: float | None = None, substeps: int = 10,
                 gravity: Sequence[float] = (0.0, 0.0, -9.81), *, damping: float = 0.05,
                 thickness: float = 0.002, contact_iterations: int = 2) -> None:
        if fps is not None:
            _ = _positive("fps", fps)
        if not isinstance(substeps, int) or isinstance(substeps, bool) or not 1 <= substeps <= 1000:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise ValueError(f"substeps must be an int from 1 to 1000, not {substeps!r}")
        values = tuple(as_float(g) for g in gravity)
        if len(values) != 3 or not all(finite(g) for g in values):
            raise ValueError(f"gravity must be three finite numbers, not {gravity!r}")
        self.fps: float | None = fps
        self.substeps: int = substeps
        self.gravity: tuple[float, float, float] = (values[0], values[1], values[2])
        self.damping: float = _non_negative("damping", damping)
        self.thickness: float = _non_negative("thickness", thickness)
        if (not isinstance(contact_iterations, int) or isinstance(contact_iterations, bool)  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
                or not 1 <= contact_iterations <= 16):
            raise ValueError(f"contact_iterations must be an int from 1 to 16, not {contact_iterations!r}")
        self.contact_iterations: int = contact_iterations
        self._bodies: list[_Body] = []
        self._colliders: list[bpy.types.Object] = []

    @property
    def bodies(self) -> dict[str, str]:
        """Each body's name and kind, in the order added."""
        return {body.name: body.kind for body in self._bodies}

    # -- adding --------------------------------------------------------------------------------

    def _claim(self, name: str, obj: bpy.types.Object | None) -> None:
        if not isinstance(name, str) or not name.strip():  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise ValueError(f"a body needs a name, not {name!r}")
        if any(b.name == name or b.stem == bpy.path.clean_name(name) for b in self._bodies):
            raise ValueError(f"there is already a body named {name!r} (or one whose cache file has the same name)")
        if obj is not None and (any(b.obj == obj for b in self._bodies) or obj in self._colliders):
            raise ValueError(f"{obj.name!r} is already in this simulation")

    def add_cloth(self, obj: bpy.types.Object, *, fabric: Fabric | str = "cotton", pin_group: str | None = None,
                  self_collision: bool = True) -> str:
        """
        Add a mesh as cloth: its edges stretch as the fabric does (the mean of warp and weft, as
        a plain mesh has no grain), the vertices across each pair of triangles resist bending,
        and its mass is the fabric's density over its area.

        :param fabric: A ``Fabric`` or a name from ``agent.garment.FABRICS``.
        :param pin_group: A vertex group: vertices weighted 0.5 or more follow the object (its
            animated transform) instead of falling.
        :param self_collision: Keep the cloth from passing through itself and other bodies (its
            particles get a radius of 0.3 edge lengths). It keeps the fabric's thickness from
            colliders either way.
        :return: The body's name (the object's).
        """
        _check_object(obj, "obj", ('MESH',))
        fabric = _fabric(fabric)
        self._claim(obj.name, obj)
        mesh = _mesh(obj)
        local = _vertices(mesh)
        tris = _triangles(mesh)
        if len(tris) == 0:
            raise ValueError(f"{obj.name!r} has no faces to make cloth of")
        world = _transform(local, _matrix(obj))
        edges = _edges(mesh)
        rest = _lengths(world, edges)
        bends = _wings(tris)
        bend_rest = np.maximum(_lengths(world, bends), 1e-6)
        a, b, c = world[tris[:, 0]], world[tris[:, 1]], world[tris[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        mass = np.zeros(len(local))
        np.add.at(mass, tris.ravel(), np.repeat(areas * fabric.density / 3.0, 3))
        inv_mass = np.where(mass > 0.0, 1.0 / np.maximum(mass, 1e-12), 0.0).astype(np.float32)
        spacing = float(np.median(rest)) if len(rest) else 0.01
        radius = max(fabric.thickness, 0.3 * spacing) if self_collision else 0.0
        stretch = 0.5 * (fabric.stretch_warp + fabric.stretch_weft)
        self._bodies.append(_Body(
            obj.name, "CLOTH", obj, local, inv_mass, np.full(len(local), radius, dtype=np.float32),
            fabric.friction, edges=edges, edge_compliance=np.full(len(edges), 1.0 / stretch, dtype=np.float32),
            bends=bends, bend_compliance=(bend_rest.astype(np.float64) ** 2 / fabric.bend).astype(np.float32),
            pinned=self._pinned(obj, pin_group), thickness=fabric.thickness))
        return obj.name

    @staticmethod
    def _pinned(obj: bpy.types.Object, pin_group: str | None) -> I32:
        if pin_group is None:
            return _empty_i32()
        group = obj.vertex_groups.get(pin_group)
        if group is None:
            raise ValueError(f"{obj.name!r} has no vertex group {pin_group!r}")
        pinned: list[int] = []
        for vertex in _mesh(obj).vertices:
            for element in vertex.groups:
                if element.group == group.index and element.weight >= 0.5:
                    pinned.append(vertex.index)
        return np.array(pinned, dtype=np.int32)

    def add_softbody(self, obj: bpy.types.Object, *, pressure: float = 1.0, stiffness: float = 2000.0,
                     density: float = 500.0, friction: float = 0.5) -> str:
        """
        Add a closed mesh as a soft body: its edges and the vertices across each pair of
        triangles hold their lengths with ``stiffness``, and the volume it encloses is held at
        ``pressure`` times its starting volume.

        :param pressure: 1 keeps the volume; above 1 inflates it, below 1 lets it sag.
        :param stiffness: N/m, for the edges and across the faces.
        :param density: kg/m³, spread evenly over the vertices.
        :return: The body's name (the object's).
        :raises ValueError: For a mesh that is not closed (an edge not shared by exactly two
            triangles).
        """
        _check_object(obj, "obj", ('MESH',))
        pressure = _positive("pressure", pressure)
        stiffness = _positive("stiffness", stiffness)
        density = _positive("density", density)
        friction = _non_negative("friction", friction)
        self._claim(obj.name, obj)
        mesh = _mesh(obj)
        local = _vertices(mesh)
        tris = _triangles(mesh)
        edge_keys = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
        _, uses = np.unique(edge_keys, axis=0, return_counts=True)
        if len(tris) < 4 or np.any(uses != 2):
            raise ValueError(f"{obj.name!r} is not a closed mesh: a soft body needs every edge shared by two faces")
        world = _transform(local, _matrix(obj))
        volume = abs(_signed_volume(world, tris))
        if volume <= 1e-12:
            raise ValueError(f"{obj.name!r} encloses no volume")
        edges = _edges(mesh)
        bends = _wings(tris)
        inv_mass = np.full(len(local), len(local) / (density * volume), dtype=np.float32)
        spacing = float(np.median(_lengths(world, edges)))
        self._bodies.append(_Body(
            obj.name, "SOFTBODY", obj, local, inv_mass, np.full(len(local), 0.25 * spacing, dtype=np.float32),
            friction, edges=edges, edge_compliance=np.full(len(edges), 1.0 / stiffness, dtype=np.float32),
            bends=bends, bend_compliance=np.full(len(bends), 1.0 / stiffness, dtype=np.float32),
            tris=tris, pressure=pressure))
        return obj.name

    def add_grains(self, source: bpy.types.Object | npt.ArrayLike, *, radius: float, friction: float = 0.5,
                   density: float = 1600.0, name: str | None = None, jitter: float = 0.05, seed: int = 0) -> str:
        """
        Add grains (sand, gravel, beads): spheres of one ``radius`` that push each other apart
        and resist sliding with ``friction``.

        :param source: World-space centres, an (N, 3) array, or a closed mesh object to fill
            with grains on a grid two radii apart, each at least a radius inside.
        :param density: kg/m³ of each grain.
        :param name: The body's name, which ``run`` gives the object of points it makes
            (default: the mesh's name with ``_grains``, or ``Grains``).
        :param jitter: Random offset of filled grains, as a share of the radius, so they do not
            stack in perfect columns.
        :return: The body's name.
        """
        radius = _positive("radius", radius)
        friction = _non_negative("friction", friction)
        density = _positive("density", density)
        jitter = _non_negative("jitter", jitter)
        if isinstance(source, bpy.types.Object):
            _check_object(source, "source", ('MESH',))
            centres = self._fill(source, radius, jitter, seed)
            default = f"{source.name}_grains"
        else:
            centres = np.asarray(source, dtype=np.float64)
            if centres.ndim != 2 or centres.shape[1] != 3 or len(centres) == 0:
                raise ValueError(f"source must be a mesh object or an (N, 3) array of centres, not shape {centres.shape}")
            if not np.isfinite(centres).all():
                raise ValueError("every grain centre must be finite")
            default = "Grains"
        name = default if name is None else name
        self._claim(name, None)
        mass = density * 4.0 / 3.0 * math.pi * radius ** 3
        self._bodies.append(_Body(
            name, "GRAINS", None, centres, np.full(len(centres), 1.0 / mass, dtype=np.float32),
            np.full(len(centres), radius, dtype=np.float32), friction, thickness=radius))
        return name

    @staticmethod
    def _fill(obj: bpy.types.Object, radius: float, jitter: float, seed: int) -> F64:
        """Grain centres on a lattice inside ``obj``, in world space (grains are world sized)."""
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        assert mesh is not None
        try:
            co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", co)
            mesh.calc_loop_triangles()
            tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", tris)
        finally:
            evaluated.to_mesh_clear()
        if len(tris) == 0:
            raise ValueError(f"{obj.name!r} has no faces to fill")
        matrix = _matrix(evaluated)
        world = _transform(co.reshape(-1, 3), matrix)
        tris = tris.reshape(-1, 3)
        if np.linalg.det(matrix[:3, :3]) < 0.0:  # a mirroring transform turns the faces inside out
            tris = tris[:, ::-1]
        tree = BVHTree.FromPolygons(world.tolist(), tris.tolist())
        low, high = world.min(axis=0), world.max(axis=0)
        step = 2.0 * radius
        # Count first: a tiny radius must not allocate the lattice before it is refused.
        counts = [max(0, math.floor((hi - lo - step) / step + 1e-9) + 1) for lo, hi in zip(low, high, strict=True)]
        cells = math.prod(counts)
        if cells == 0:
            raise ValueError(f"{obj.name!r} is too small for grains of radius {radius}")
        if cells > _MAX_GRAIN_CELLS:
            raise ValueError(f"filling {obj.name!r} with grains of radius {radius} would test {cells} grid cells "
                             f"(at most {_MAX_GRAIN_CELLS}); use larger grains")
        axes = [lo + radius + step * np.arange(n) for lo, n in zip(low, counts, strict=True)]
        inside: list[tuple[float, float, float]] = []
        for x in axes[0]:
            for y in axes[1]:
                for z in axes[2]:
                    point = Vector((x, y, z))
                    location, normal, _, distance = tree.find_nearest(point)
                    if location is None or normal is None or distance is None:
                        continue
                    # (a grain touching a wall is inside: allow the mesh's float32 rounding)
                    if distance >= radius * (1.0 - 1e-5) and (point - location).dot(normal) < 0.0:
                        inside.append((float(x), float(y), float(z)))
        if not inside:
            raise ValueError(f"no grains of radius {radius} fit inside {obj.name!r} (is it closed?)")
        centres = np.array(inside, dtype=np.float64)
        return centres + np.random.default_rng(seed).uniform(-jitter, jitter, centres.shape) * radius

    def add_strands(self, obj: bpy.types.Object, *, stiffness: float = 0.05, density: float = 0.01,
                    radius: float = 0.0, friction: float = 0.3) -> str:
        """
        Add a curves object (hair, grass, cables) as strands: segments that keep their length,
        bending resisted with ``stiffness``, and each curve's first point following the object.

        :param stiffness: Bending stiffness, N/m between every other point; 0.05 sways like long
            hair, 5 holds like a cable.
        :param density: kg/m along the strands.
        :param radius: Particle radius for contacts with other bodies and the strands' distance
            from colliders (0: the simulation's thickness, no contacts).
        :return: The body's name (the object's).
        """
        _check_object(obj, "obj", ('CURVES',))
        stiffness = _positive("stiffness", stiffness)
        density = _positive("density", density)
        radius = _non_negative("radius", radius)
        friction = _non_negative("friction", friction)
        self._claim(obj.name, obj)
        curves = obj.data
        if not isinstance(curves, bpy.types.Curves):
            raise TypeError(f"{obj.name!r} has no curves")
        points = len(curves.points)
        local = np.zeros(points * 3, dtype=np.float64)
        curves.position_data.foreach_get("vector", local)
        local = local.reshape(-1, 3)
        offsets = np.zeros(len(curves.curves) + 1, dtype=np.int32)
        curves.curve_offset_data.foreach_get("value", offsets)
        segments: list[I32] = []
        skips: list[I32] = []
        for first, end in itertools.pairwise(offsets):
            index = np.arange(first, end, dtype=np.int32)
            if len(index) < 2:
                raise ValueError(f"{obj.name!r} has a curve of fewer than two points")
            segments.append(np.stack([index[:-1], index[1:]], axis=1))
            skips.append(np.stack([index[:-2], index[2:]], axis=1))
        edges = np.concatenate(segments) if segments else _empty_pairs()
        bends = np.concatenate(skips) if skips else _empty_pairs()
        world = _transform(local, _matrix(obj))
        mass = np.zeros(points)
        half = 0.5 * _lengths(world, edges).astype(np.float64) * density
        np.add.at(mass, edges[:, 0], half)
        np.add.at(mass, edges[:, 1], half)
        inv_mass = np.where(mass > 0.0, 1.0 / np.maximum(mass, 1e-12), 0.0).astype(np.float32)
        self._bodies.append(_Body(
            obj.name, "STRANDS", obj, local, inv_mass, np.full(points, radius, dtype=np.float32), friction,
            edges=edges, edge_compliance=np.full(len(edges), 1e-7, dtype=np.float32),
            bends=bends, bend_compliance=np.full(len(bends), 1.0 / stiffness, dtype=np.float32),
            pinned=offsets[:-1].astype(np.int32)))
        return obj.name

    def add_collider(self, obj: bpy.types.Object) -> None:
        """
        Add an object every body collides with, as evaluated (modifiers, armatures, animation)
        at every frame of the run. Its triangle count must not change during the run.
        """
        _check_object(obj, "obj", ('MESH', 'CURVE', 'SURFACE', 'META', 'FONT'))
        if obj in self._colliders or any(b.obj == obj for b in self._bodies):
            raise ValueError(f"{obj.name!r} is already in this simulation")
        self._colliders.append(obj)

    # -- running -------------------------------------------------------------------------------

    def _evaluate(self, scene: bpy.types.Scene, frame_start: int, frame_end: int
                  ) -> tuple[dict[str, list[F64]], list[list[F32]], list[I32]]:
        """Each body object's world matrix and each collider's world vertices, frame by frame."""
        matrices: dict[str, list[F64]] = {b.name: [] for b in self._bodies if b.obj is not None}
        verts: list[list[F32]] = [[] for _ in self._colliders]
        tris: list[I32] = []
        current, subframe = scene.frame_current, scene.frame_subframe
        try:
            for frame in range(frame_start, frame_end + 1):
                scene.frame_set(frame)
                depsgraph = bpy.context.evaluated_depsgraph_get()
                for body in self._bodies:
                    if body.obj is not None:
                        matrices[body.name].append(_matrix(body.obj.evaluated_get(depsgraph)))
                for k, obj in enumerate(self._colliders):
                    co, triangles = _evaluated_tris(obj, depsgraph)
                    if frame == frame_start:
                        tris.append(triangles)
                    elif len(co) != len(verts[k][0]) or not np.array_equal(triangles, tris[k]):
                        raise ValueError(f"collider {obj.name!r} changes its triangles at frame {frame}; "
                                         "a collider must keep its topology during the run")
                    verts[k].append(co)
        finally:
            scene.frame_set(current, subframe=subframe)
        return matrices, verts, tris

    def _check_bodies(self) -> None:
        for body in self._bodies:
            if body.obj is None:
                continue
            try:
                name = body.obj.name
            except ReferenceError:
                raise ValueError(f"the object of body {body.name!r} was deleted") from None
            if body.obj.mode == 'EDIT':
                raise ValueError(f"{name!r} is in Edit Mode; leave it first")
            data = body.obj.data
            count = len(data.points) if isinstance(data, bpy.types.Curves) else len(_mesh(body.obj).vertices)
            if count != body.count:
                raise ValueError(f"{name!r} has {count} points now, not the {body.count} it was added with; add it again")

    def _skin(self, body: _Body) -> F32:
        """Each particle's distance from colliders: its body's thickness, or its radius for grains and strands."""
        base = np.full(body.count, body.thickness if body.thickness is not None else self.thickness, dtype=np.float32)
        return np.maximum(body.radius, base) if body.kind in ("GRAINS", "STRANDS") else base

    @returns("frames", "fps", "seconds", "animated", "bodies", "max_edge_strain", "mean_edge_strain",
          "min_collider_distance", "penetrations", "volume_ratio",
          nested={"bodies.*": ("kind", "particles", "object", "cache"), "volume_ratio": ("*",)})
    def run(self, frame_start: int, frame_end: int, cache_dir: str | Path) -> dict[str, Any]:
        """
        Simulate from ``frame_start`` (the bodies as they are there) to ``frame_end``, write the
        caches into ``cache_dir`` (``//`` is the blend file's folder) and set up their playback.

        :return: ``frames``, ``fps``, ``seconds``, ``animated`` (whether colliders or pins moved,
            so the solve went frame by frame), ``bodies`` (per body: ``kind``, ``particles``,
            ``cache``, ``object``) and the solver's report on the last frame
            (``max_edge_strain``, ``mean_edge_strain``, ``min_collider_distance``,
            ``penetrations``) with ``volume_ratio`` per soft body.
        :raises ValueError: For no bodies, a bad frame range, a body changed since it was added,
            a collider that changes topology, or a solve that diverged (its caches are removed and
            nothing is played back).
        """
        if not self._bodies:
            raise ValueError("nothing to simulate: add a body first (add_cloth, add_softbody, add_grains, add_strands)")
        _check_frames(frame_start, frame_end)
        self._check_bodies()
        folder = Path(bpy.path.abspath(str(cache_dir)))
        folder.mkdir(parents=True, exist_ok=True)
        scene = bpy.context.scene
        fps = self.fps if self.fps is not None else scene.render.fps / scene.render.fps_base
        frames = frame_end - frame_start + 1
        started = time.monotonic()
        matrices, verts, tris = self._evaluate(scene, frame_start, frame_end)

        offsets: list[int] = []
        worlds: list[F64] = []
        total = 0
        for body in self._bodies:
            offsets.append(total)
            total += body.count
            worlds.append(_transform(body.local, matrices[body.name][0]) if body.obj is not None else body.local)
        world0 = np.concatenate(worlds)

        def gather(attribute: str) -> I32:
            pairs = [getattr(b, attribute) + o for b, o in zip(self._bodies, offsets, strict=True)]
            return np.concatenate(pairs).astype(np.int32) if pairs else _empty_pairs()

        edges, bends = gather("edges"), gather("bends")
        pins = np.concatenate([b.pinned + o for b, o in zip(self._bodies, offsets, strict=True)]).astype(np.int32)
        volumes = [(np.ascontiguousarray(b.tris + o, dtype=np.int32), b.pressure * _signed_volume(world0, b.tris + o), 0.0)
                   for b, o in zip(self._bodies, offsets, strict=True) if b.tris is not None]
        pinned_bodies = [b for b in self._bodies if len(b.pinned)]

        def pin_targets(index: int) -> F32 | None:
            if not len(pins):
                return None
            return np.concatenate([_transform(b.local[b.pinned], matrices[b.name][index])
                                   for b in pinned_bodies]).astype(np.float32).ravel()

        moving = [any(not np.array_equal(v, frames_[0]) for v in frames_[1:]) for frames_ in verts]
        pins_move = any(not np.array_equal(m, matrices[b.name][0]) for b in pinned_bodies for m in matrices[b.name][1:])
        animated = any(moving) or pins_move
        friction = max(b.friction for b in self._bodies)
        common: dict[str, Any] = {
            "edges": edges, "edge_rest": _lengths(world0, edges),
            "edge_compliance": np.concatenate([b.edge_compliance for b in self._bodies]),
            "bends": bends, "bend_rest": _lengths(world0, bends),
            "bend_compliance": np.concatenate([b.bend_compliance for b in self._bodies]),
            "pins": pins if len(pins) else None, "volumes": volumes,
            "radius": np.concatenate([b.radius for b in self._bodies]), "contact_friction": friction,
            "thickness": np.concatenate([self._skin(b) for b in self._bodies]),
            "contact_iterations": self.contact_iterations, "friction": friction, "gravity": self.gravity, "dt": 1.0 / fps,
            "substeps": self.substeps, "damping": self.damping,
        }
        inv_mass = np.concatenate([b.inv_mass for b in self._bodies])
        positions = world0.astype(np.float32).ravel().copy()
        common["velocities"] = np.zeros_like(positions)

        caches = _Caches(folder, self._bodies, offsets, matrices, frame_start, frames)
        report: dict[str, Any] = {}
        try:
            caches.open()
            caches.write(0, positions)
            if not animated:
                def frame_out(done: int, _positions: object) -> None:
                    caches.write(done, positions)

                colliders = [(v[0], t) for v, t in zip(verts, tris, strict=True)]
                report = _agent.xpbd_solve(positions, inv_mass, steps=frames - 1, colliders=colliders,
                                           pin_targets=pin_targets(0), frames_out=frame_out, **common)
            else:
                for index in range(frames - 1):
                    colliders = [(v[index], t, v[index + 1]) if move else (v[index], t)
                                 for v, t, move in zip(verts, tris, moving, strict=True)]
                    report = _agent.xpbd_solve(positions, inv_mass, steps=1, colliders=colliders,
                                               pin_targets=pin_targets(index + 1), **common)
                    caches.write(index + 1, positions)
            caches.commit()
        except BaseException:
            caches.discard()
            raise

        final = positions.reshape(-1, 3).astype(np.float64)
        bodies: dict[str, dict[str, Any]] = {}
        volume_ratio: dict[str, float] = {}
        for body, offset in zip(self._bodies, offsets, strict=True):
            assert body.cache is not None
            if body.kind in ("CLOTH", "SOFTBODY"):
                assert body.obj is not None
                _mesh_cache(body.obj, body.cache, frame_start)
                target = body.obj
            else:
                target = _grains_object(body) if body.kind == "GRAINS" else body.obj
                assert target is not None
                _nodes_player(target, _ply_player(body, frame_start, frame_end))
            bodies[body.name] = {"kind": body.kind, "particles": body.count, "object": target.name,
                                 "cache": str(body.cache) if body.kind in ("CLOTH", "SOFTBODY")
                                 else f"{body.cache}####.ply"}
            if body.tris is not None:
                start = abs(_signed_volume(world0, body.tris + offset))
                volume_ratio[body.name] = abs(_signed_volume(final, body.tris + offset)) / start
        return {
            "frames": [frame_start, frame_end], "fps": fps, "seconds": time.monotonic() - started,
            "animated": animated, "bodies": bodies,
            "max_edge_strain": report.get("max_edge_strain", 0.0),
            "mean_edge_strain": report.get("mean_edge_strain", 0.0),
            "min_collider_distance": report.get("min_collider_distance", math.inf),
            "penetrations": report.get("penetrations", 0), "volume_ratio": volume_ratio,
        }


# --------------------------------------------------------------------------------------------
# Blender's solvers, baked headlessly


def _frame_pair(frames: Sequence[int]) -> tuple[int, int]:
    if len(frames) != 2:
        raise ValueError(f"frames must be (start, end), not {frames!r}")
    start, end = frames
    _check_frames(start, end)
    return start, end


def _cache_folder(cache_dir: str | Path) -> Path:
    folder = Path(bpy.path.abspath(str(cache_dir)))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _fluid_modifier(obj: bpy.types.Object, kind: str) -> bpy.types.FluidModifier:
    modifier = next((m for m in obj.modifiers if m.type == 'FLUID'), None)
    if modifier is None:
        modifier = obj.modifiers.new("Fluid", 'FLUID')
    assert isinstance(modifier, bpy.types.FluidModifier)
    modifier.fluid_type = kind  # pyright: ignore[reportAttributeAccessIssue]
    return modifier


@returns("kind", "resolution", "frames", "cache_dir", "files", "seconds", nested={"files": ("*",)})
def fluid(domain_obj: bpy.types.Object, *, kind: str = "SMOKE", resolution: int = 64, cache_dir: str | Path,
          frames: Sequence[int] = (1, 50), flows: Sequence[bpy.types.Object] = (),
          effectors: Sequence[bpy.types.Object] = (), mesh: bool = False) -> dict[str, Any]:
    """
    Set up and bake a Mantaflow fluid without the interface: ``domain_obj`` becomes the domain,
    ``flows`` emit (smoke or fire continuously; liquid fills their volume once), ``effectors``
    are obstacles.

    :param kind: One of ``FLUID_KINDS``.
    :param resolution: Cells along the domain's longest side.
    :param cache_dir: Where the bake goes (``//`` is the blend file's folder).
    :param frames: The (start, end) frames to bake.
    :param mesh: For a liquid, also bake its surface mesh.
    :return: ``kind``, ``resolution``, ``frames``, ``cache_dir``, ``files`` (count per cache
        folder: ``data``, ``mesh``, …) and ``seconds``.
    :raises RuntimeError: If Mantaflow is not in this build, or the bake fails or writes nothing.
    """
    if not bpy.app.build_options.fluid:
        raise RuntimeError("this Blender was built without Mantaflow (WITH_MOD_FLUID)")
    if kind not in FLUID_KINDS:
        raise ValueError(f"kind must be one of {', '.join(FLUID_KINDS)}, not {kind!r}")
    if not isinstance(resolution, int) or isinstance(resolution, bool) or not 8 <= resolution <= 1024:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"resolution must be an int from 8 to 1024, not {resolution!r}")
    _check_object(domain_obj, "domain_obj", ('MESH',))
    if not flows:
        raise ValueError("give at least one flow object: a domain with nothing in it bakes nothing")
    for k, obj in enumerate([*flows, *effectors]):
        _check_object(obj, f"flows/effectors[{k}]", ('MESH',))
        if obj == domain_obj:
            raise ValueError(f"{obj.name!r} is the domain; it cannot also be a flow or effector")
    start, end = _frame_pair(frames)
    folder = _cache_folder(cache_dir)

    domain = _fluid_modifier(domain_obj, 'DOMAIN').domain_settings
    assert domain is not None
    domain.domain_type = 'LIQUID' if kind == "LIQUID" else 'GAS'
    domain.resolution_max = resolution
    domain.cache_directory = str(folder)
    domain.cache_frame_start = start
    domain.cache_frame_end = end
    domain.cache_type = 'ALL'
    if kind == "LIQUID":
        domain.use_mesh = mesh
    for obj in flows:
        settings = _fluid_modifier(obj, 'FLOW').flow_settings
        assert settings is not None
        settings.flow_type = kind  # pyright: ignore[reportAttributeAccessIssue]
        settings.flow_behavior = 'GEOMETRY' if kind == "LIQUID" else 'INFLOW'
    for obj in effectors:
        effector = _fluid_modifier(obj, 'EFFECTOR').effector_settings
        assert effector is not None
        effector.effector_type = 'COLLISION'

    started = time.monotonic()
    since = time.time() - 1.0  # (file times can be coarse)
    scene = bpy.context.scene
    with bpy.context.temp_override(scene=scene, object=domain_obj, active_object=domain_obj):
        result = bpy.ops.fluid.bake_all()
    if 'FINISHED' not in result:
        raise RuntimeError(f"the Mantaflow bake of {domain_obj.name!r} did not finish ({result}); see the log")
    # Count only this bake's files: the folder may hold an earlier bake's.
    files = {sub.name: sum(1 for p in sub.rglob("*") if p.is_file() and p.stat().st_mtime >= since)
             for sub in folder.iterdir() if sub.is_dir()}
    if not files.get("data"):
        raise RuntimeError(f"the Mantaflow bake of {domain_obj.name!r} wrote no data into {folder}")
    return {"kind": kind, "resolution": resolution, "frames": [start, end], "cache_dir": str(folder),
            "files": files, "seconds": time.monotonic() - started}


def _rigid_body(obj: bpy.types.Object, scene: bpy.types.Scene, kind: Literal['ACTIVE', 'PASSIVE']
                ) -> bpy.types.RigidBodyObject:
    if obj.rigid_body is None:
        with bpy.context.temp_override(scene=scene, object=obj, active_object=obj, selected_objects=[obj]):
            result = bpy.ops.rigidbody.object_add(type=kind)
        if 'FINISHED' not in result or obj.rigid_body is None:
            raise RuntimeError(f"could not make {obj.name!r} a rigid body ({result})")
    body = obj.rigid_body
    body.type = kind
    return body


@returns("json", "frames", "seconds", "objects", nested={"objects.*": ("start", "end")})
def rigid_bodies(objs: Sequence[bpy.types.Object], *, ground: bpy.types.Object | None = None,
                 frames: Sequence[int] = (1, 60), cache_dir: str | Path, shape: str = "CONVEX_HULL",
                 mass: float = 1.0, friction: float = 0.5, bounciness: float = 0.0) -> dict[str, Any]:
    """
    Simulate ``objs`` as Bullet rigid bodies (falling onto ``ground``, a passive mesh, if
    given), bake the scene's rigid body cache, and write each object's transform per frame to
    ``<cache_dir>/rigid_bodies.json``: ``{"fps", "frames", "objects": {name: {"location":
    [[x, y, z], ...], "rotation": [[w, x, y, z], ...]}}}``, world space, one entry per frame.

    The scene gets a rigid body world if it has none; a cache baked before is freed first.

    :param shape: Collision shape of the active bodies (``CONVEX_HULL``, ``BOX``, ``SPHERE``,
        ``MESH``, …); the ground is always ``MESH``.
    :return: ``json`` (the file), ``frames``, ``seconds`` and ``objects``: per object its
        ``start`` and ``end`` location.
    """
    if not objs:
        raise ValueError("give at least one object to simulate")
    for k, obj in enumerate(objs):
        _check_object(obj, f"objs[{k}]", ('MESH',))
    if ground is not None:
        _check_object(ground, "ground", ('MESH',))
        if ground in objs:
            raise ValueError(f"{ground.name!r} is both a body and the ground")
    mass = _positive("mass", mass)
    friction = _non_negative("friction", friction)
    bounciness = _non_negative("bounciness", bounciness)
    shape_prop = bpy.types.RigidBodyObject.bl_rna.properties["collision_shape"]
    assert isinstance(shape_prop, bpy.types.EnumProperty)
    shapes = {item.identifier for item in shape_prop.enum_items}
    if shape not in shapes:
        raise ValueError(f"shape must be one of {', '.join(sorted(shapes))}, not {shape!r}")
    start, end = _frame_pair(frames)
    folder = _cache_folder(cache_dir)
    scene = bpy.context.scene
    if scene.rigidbody_world is None:
        with bpy.context.temp_override(scene=scene):
            _ = bpy.ops.rigidbody.world_add()
    world = scene.rigidbody_world
    if world is None:
        raise RuntimeError("could not add a rigid body world to the scene")
    cache = world.point_cache
    if cache.is_baked:
        with bpy.context.temp_override(scene=scene, point_cache=cache):
            _ = bpy.ops.ptcache.free_bake()
    for obj in objs:
        body = _rigid_body(obj, scene, 'ACTIVE')
        body.collision_shape = shape  # pyright: ignore[reportAttributeAccessIssue]
        body.mass = mass
        body.friction = friction
        body.restitution = bounciness
    if ground is not None:
        body = _rigid_body(ground, scene, 'PASSIVE')
        body.collision_shape = 'MESH'
        body.friction = friction
        body.restitution = bounciness
    cache.frame_start = start
    cache.frame_end = end

    started = time.monotonic()
    tracks: dict[str, dict[str, list[list[float]]]] = {o.name: {"location": [], "rotation": []} for o in objs}
    current, subframe = scene.frame_current, scene.frame_subframe
    try:
        for frame in range(start, end + 1):  # Bullet steps only from one frame to the next
            scene.frame_set(frame)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            for obj in objs:
                matrix = obj.evaluated_get(depsgraph).matrix_world
                location, rotation, _ = matrix.decompose()
                tracks[obj.name]["location"].append([float(v) for v in location])
                tracks[obj.name]["rotation"].append([float(v) for v in rotation])
        with bpy.context.temp_override(scene=scene, point_cache=cache):
            result = bpy.ops.ptcache.bake(bake=True)
        if 'FINISHED' not in result:
            raise RuntimeError(f"baking the rigid body cache did not finish ({result})")
    finally:
        scene.frame_set(current, subframe=subframe)
    fps = scene.render.fps / scene.render.fps_base
    path = folder / "rigid_bodies.json"
    _ = path.write_text(json.dumps({"fps": fps, "frames": [start, end], "objects": tracks}), encoding="utf-8")
    return {"json": str(path), "frames": [start, end], "seconds": time.monotonic() - started,
            "objects": {name: {"start": t["location"][0], "end": t["location"][-1]} for name, t in tracks.items()}}
