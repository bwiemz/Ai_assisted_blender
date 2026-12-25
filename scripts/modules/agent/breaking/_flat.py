# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""A mesh as arrays, to take apart and put together hundreds of times without losing what is on its faces."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import geometry

__all__ = ("Flat", "Layer", "join")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
#: Of each kind of attribute: the property that holds a value, how many numbers it is, and what it is read as.
_TYPES: dict[str, tuple[str, int, type[Any]]] = {
    "FLOAT": ("value", 1, np.float32), "INT": ("value", 1, np.int32), "INT8": ("value", 1, np.int32),
    "BOOLEAN": ("value", 1, np.bool_), "FLOAT_VECTOR": ("vector", 3, np.float32), "FLOAT2": ("vector", 2, np.float32),
    "FLOAT_COLOR": ("color", 4, np.float32), "BYTE_COLOR": ("color", 4, np.float32),
}
#: What the arrays below hold already, or what Blender makes anew.
_KNOWN = frozenset({"position", "material_index", "sharp_face", "sharp_edge"})
_DOMAINS = {"POINT": 0, "FACE": 1, "CORNER": 2}


@dataclass(frozen=True)
class Layer:
    """An attribute: its type, what it is of (``POINT``, ``FACE`` or ``CORNER``), and a row of numbers for each."""

    kind: str
    domain: str
    values: npt.NDArray[Any]


@dataclass
class Flat:
    """
    Faces and their corners.

    :ivar points: n x 3.
    :ivar corners: The vertex at each corner of every face, face by face.
    :ivar starts: Each face's first corner, and the corners' number last.
    :ivar slots: Each face's material slot.
    :ivar flat: Faces without smooth shading.
    :ivar sharp: Per corner whether the edge to the next one is sharp.
    """

    points: Floats
    corners: Ints
    starts: Ints
    slots: Ints
    flat: npt.NDArray[np.bool_]
    sharp: npt.NDArray[np.bool_]
    layers: dict[str, Layer] = field(default_factory=dict)
    materials: list[bpy.types.Material | None] = field(default_factory=list)
    #: The UV maps' names: the one in use, and the one for renders.
    uv: tuple[str, str] = ("", "")

    @classmethod
    def of(cls, mesh: bpy.types.Mesh) -> Flat:
        points = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", points)
        corners, edges = np.empty(len(mesh.loops), dtype=np.int32), np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", corners)
        mesh.loops.foreach_get("edge_index", edges)
        count = len(mesh.polygons)
        starts, slots = np.empty(count, dtype=np.int32), np.empty(count, dtype=np.int32)
        smooth, sharp = np.empty(count, dtype=np.bool_), np.empty(len(mesh.edges), dtype=np.bool_)
        mesh.polygons.foreach_get("loop_start", starts)
        mesh.polygons.foreach_get("material_index", slots)
        mesh.polygons.foreach_get("use_smooth", smooth)
        mesh.edges.foreach_get("use_edge_sharp", sharp)
        layers: dict[str, Layer] = {}
        for layer in mesh.attributes:
            if layer.name.startswith(".") or layer.name in _KNOWN or layer.domain not in _DOMAINS \
                    or layer.data_type not in _TYPES:
                continue
            key, width, dtype = _TYPES[layer.data_type]
            data = cast(Any, layer).data
            values = np.empty(len(data) * width, dtype=dtype)
            data.foreach_get(key, values)
            layers[layer.name] = Layer(layer.data_type, layer.domain, values.reshape(len(data), width))
        active = mesh.uv_layers.active
        shown = next((layer.name for layer in mesh.uv_layers if layer.active_render), "")
        return cls(points.reshape(-1, 3).astype(np.float64), corners.astype(np.int64),
                   np.append(starts, len(corners)).astype(np.int64), slots.astype(np.int64), ~smooth, sharp[edges], layers,
                   list(mesh.materials), ("" if active is None else active.name, shown))

    @property
    def counts(self) -> Ints:
        """How many corners each face has."""
        return np.diff(self.starts)

    @property
    def owners(self) -> Ints:
        """The face each corner is of."""
        return np.repeat(np.arange(len(self.slots)), self.counts)

    def next_corner(self) -> Ints:
        """The corner after each one, round its face."""
        after = np.arange(len(self.corners)) + 1
        after[self.starts[1:] - 1] = self.starts[:-1]
        return after

    def triangles(self) -> Ints:
        """The faces as triangles."""
        counts = self.counts
        dented = self._dented()
        plain = np.where(dented, 0, counts - 2)
        owner = np.repeat(np.arange(len(counts)), plain)
        step = np.arange(len(owner)) - np.repeat(np.cumsum(plain) - plain, plain)
        first = self.starts[:-1][owner]
        found = [np.stack([self.corners[first], self.corners[first + step + 1], self.corners[first + step + 2]], axis=1)]
        for face in np.flatnonzero(dented):
            around = self.corners[self.starts[face]:self.starts[face + 1]]
            parts = geometry.tessellate_polygon([self.points[around].tolist()])
            if parts:
                found.append(around[np.array(parts, dtype=np.int64)])
        return np.concatenate(found)

    def _dented(self) -> npt.NDArray[np.bool_]:
        """Per face whether it has a corner that goes inward."""
        after = self.next_corner()
        way = self.points[self.corners[after]] - self.points[self.corners]
        turn = np.cross(way, way[after])
        facing = np.repeat(self.normals()[0], self.counts, axis=0)
        size = np.linalg.norm(way, axis=1) * np.linalg.norm(way[after], axis=1)
        inward = np.einsum("ij,ij->i", turn, facing) < -1e-4 * size
        return np.bincount(self.owners, inward, minlength=len(self.slots)) > 0

    def normals(self) -> tuple[Floats, Floats, Floats]:
        """Per face: where it faces, its area, and its middle."""
        here, after = self.points[self.corners], self.points[self.corners[self.next_corner()]]
        middle = np.add.reduceat(here, self.starts[:-1]) / self.counts[:, None]
        about = np.repeat(middle, self.counts, axis=0)
        cross = np.add.reduceat(np.cross(here - about, after - about), self.starts[:-1]) / 2.0
        area = np.linalg.norm(cross, axis=1)
        return cross / np.maximum(area, 1e-30)[:, None], area, middle

    def parts(self) -> Ints:
        """Per face the part of the mesh it belongs to, numbered from 0."""
        pairs = np.stack([self.corners, self.corners[self.next_corner()]], axis=1).astype(np.int32)
        labels = np.frombuffer(_agent.edge_components(len(self.points), pairs.ravel())[0], dtype=np.int32)
        return np.unique(labels[self.corners[self.starts[:-1]]], return_inverse=True)[1].astype(np.int64)

    def closed(self) -> bool:
        """Whether every edge has two faces, which look the same way."""
        size = len(self.points)
        a, b = self.corners, self.corners[self.next_corner()]
        forward, back = np.sort(a * size + b), np.sort(b * size + a)
        return len(np.unique(forward)) == len(forward) and bool(np.array_equal(forward, back))

    def borders(self) -> Ints:
        """Per face: how many of its edges no other face shares."""
        size = len(self.points)
        a, b = self.corners, self.corners[self.next_corner()]
        _, where, count = np.unique(np.minimum(a, b) * size + np.maximum(a, b), return_inverse=True, return_counts=True)
        return np.bincount(self.owners, count[where.ravel()] == 1, minlength=len(self.slots)).astype(np.int64)

    def take(self, faces: npt.NDArray[Any]) -> Flat:
        """Only some faces (their numbers, or a mask)."""
        chosen = np.flatnonzero(faces) if faces.dtype == np.bool_ else faces.astype(np.int64)
        counts = self.counts[chosen]
        starts = np.concatenate([[0], np.cumsum(counts)])
        which = np.arange(starts[-1]) - np.repeat(starts[:-1], counts) + np.repeat(self.starts[:-1][chosen], counts)
        used, corners = np.unique(self.corners[which], return_inverse=True)
        pick = {"POINT": used, "FACE": chosen, "CORNER": which}
        layers = {name: replace(layer, values=layer.values[pick[layer.domain]]) for name, layer in self.layers.items()}
        return Flat(self.points[used], corners.ravel().astype(np.int64), starts.astype(np.int64), self.slots[chosen],
                    self.flat[chosen], self.sharp[which], layers, list(self.materials), self.uv)

    def split(self, parts: Ints) -> list[Flat]:
        """Each part, by its faces' numbers."""
        if int(parts.max(initial=0)) == 0:
            return [self]
        order = np.argsort(parts, kind="stable")
        return [self.take(chosen) for chosen in np.split(order, np.flatnonzero(np.diff(parts[order])) + 1)]

    def turned(self) -> Flat:
        """Inside out."""
        owners = self.owners
        back = self.starts[:-1][owners] + self.starts[1:][owners] - 1 - np.arange(len(self.corners))
        # The edge from a corner to the next one is the edge to it from the next, the other way round.
        before = np.where(back == self.starts[:-1][owners], self.starts[1:][owners] - 1, back - 1)
        layers = {name: replace(layer, values=layer.values[back]) if layer.domain == "CORNER" else layer
                  for name, layer in self.layers.items()}
        return replace(self, corners=self.corners[back], sharp=self.sharp[before], layers=layers)

    def to_mesh(self, name: str) -> bpy.types.Mesh:
        """A new mesh of it. Materials without a face are left out."""
        mesh = bpy.data.meshes.new(name)
        mesh.vertices.add(len(self.points))
        mesh.vertices.foreach_set("co", self.points.astype(np.float32).ravel())
        mesh.loops.add(len(self.corners))
        mesh.loops.foreach_set("vertex_index", self.corners.astype(np.int32))
        mesh.polygons.add(len(self.slots))
        mesh.polygons.foreach_set("loop_start", self.starts[:-1].astype(np.int32))
        used, slots = np.unique(np.minimum(self.slots, max(len(self.materials) - 1, 0)), return_inverse=True)
        if self.materials:
            for slot in used:
                mesh.materials.append(self.materials[int(slot)])
        mesh.polygons.foreach_set("material_index", slots.ravel().astype(np.int32))
        mesh.polygons.foreach_set("use_smooth", ~self.flat)
        mesh.update(calc_edges=True)
        if self.sharp.any():
            edges = np.empty(len(mesh.loops), dtype=np.int32)
            mesh.loops.foreach_get("edge_index", edges)
            sharp = np.zeros(len(mesh.edges), dtype=np.bool_)
            sharp[edges[self.sharp]] = True
            mesh.edges.foreach_set("use_edge_sharp", sharp)
        for key, layer in self.layers.items():
            made = cast(Any, mesh.attributes.new(key, cast(Any, layer.kind), cast(Any, layer.domain)))
            made.data.foreach_set(_TYPES[layer.kind][0], layer.values.ravel())
        if self.uv[0] in mesh.uv_layers:
            mesh.uv_layers.active = mesh.uv_layers[self.uv[0]]
        if self.uv[1] in mesh.uv_layers:
            mesh.uv_layers[self.uv[1]].active_render = True
        return mesh


def join(flats: Sequence[Flat]) -> Flat:
    """One mesh of several. Where one lacks a layer that another has, it is 0."""
    if len(flats) == 1:
        return flats[0]
    materials: list[bpy.types.Material | None] = []
    slots: list[Ints] = []
    for flat in flats:
        own = flat.materials or [None]
        for material in own:
            if material not in materials:
                materials.append(material)
        slots.append(np.array([materials.index(material) for material in own])[np.minimum(flat.slots, len(own) - 1)])
    layers: dict[str, Layer] = {}
    for flat in flats:
        for name, layer in flat.layers.items():
            if name in layers:
                continue
            values: list[npt.NDArray[Any]] = []
            for each in flats:
                found = each.layers.get(name)
                count = {"POINT": len(each.points), "FACE": len(each.slots), "CORNER": len(each.corners)}[layer.domain]
                same = found is not None and (found.kind, found.domain) == (layer.kind, layer.domain)
                values.append(found.values if found is not None and same
                              else np.zeros((count, layer.values.shape[1]), dtype=layer.values.dtype))
            layers[name] = replace(layer, values=np.concatenate(values))
    first = np.cumsum([0, *(len(flat.points) for flat in flats)])
    corner = np.cumsum([0, *(len(flat.corners) for flat in flats)])
    return Flat(np.concatenate([flat.points for flat in flats]),
                np.concatenate([flat.corners + first[k] for k, flat in enumerate(flats)]),
                np.concatenate([*(flat.starts[:-1] + corner[k] for k, flat in enumerate(flats)), corner[-1:]]),
                np.concatenate(slots), np.concatenate([flat.flat for flat in flats]),
                np.concatenate([flat.sharp for flat in flats]), layers, materials,
                next((flat.uv for flat in flats if flat.uv[0]), ("", "")))
