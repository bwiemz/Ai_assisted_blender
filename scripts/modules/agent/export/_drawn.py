# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave nodes, their sockets and UV maps untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Materials that only Blender can draw (noise, ramps, wear along edges), drawn onto pictures any engine can show.

What a material does with a mesh's own UV map and pictures alone is drawn once, as one repeat of those pictures
(``Sheet``); so is one that is cut out by a picture, as leaves are. Any other is drawn onto each model that wears it, all
of a model's such materials onto one set of pictures (``Wrap``), for which the model gets places of its own on them.
Each has a ``print`` that is another as soon as something is that shows on it, and is not drawn again before.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .. import _file_summary as summary
from ._fingerprint import digest
from ._layout import Laid, face_slots, lay, put_uvs, width
from ._looks import Look, repeats
from ._shared import aside
from ._surface import Surface, Value, fed_by, feeds, product, wire

__all__ = ("DETAIL", "Detail", "Group", "Pixels", "Prints", "Reads", "Sheet", "Wrap", "able", "dressed", "kept_apart",
           "lay_on", "put_away", "reads", "sheet_of", "sheet_pictures", "wrap_pictures", "wraps_of")

Floats = npt.NDArray[np.float64]
Pixels = npt.NDArray[np.float32]

#: Counted into every print: raised when what is drawn of the same material changes.
DRAWN = 1
#: Pixels kept past a piece's border, for the smaller versions of a picture that are shown from afar.
_PAST = 6
#: How many times as often a pixel is drawn where it stands for several, or what is near counts (wear, dirt in corners).
_MORE = 2
#: How many times as wide as it can be a picture has to be for each of a model's materials to get one of its own.
_CROWDED = 1.25
_LAID = "Agent Layout"


@dataclass(frozen=True)
class Detail:
    """How finely materials are drawn."""

    #: Pixels per metre, the most a picture is wide, and how often each pixel is drawn.
    density: float
    most: int
    takes: int


#: By what the panel and the tools call them.
DETAIL: dict[str, Detail] = {"LOW": Detail(128.0, 1024, 1), "NORMAL": Detail(256.0, 2048, 2),
                             "HIGH": Detail(512.0, 4096, 4)}


def able() -> bool:
    """Whether this Blender can draw them: Cycles does it."""
    return bool(getattr(bpy.app.build_options, "cycles", False)
                and bpy.context.preferences.addons.get("cycles") is not None)


# ---------------------------------------------------------------------------------------------
# What a material looks at


@dataclass
class Reads:
    """What of its surroundings a material's nodes look at."""

    #: How it is turned, and where it stands, in the world.
    turn: bool = False
    place: bool = False
    #: What is near on the surface.
    near: bool = False
    #: Something other than the UV map and pictures laid by it.
    mesh: bool = False
    #: The object's own properties, by name.
    properties: set[str] = field(default_factory=set[str])
    images: list[bpy.types.Image] = field(default_factory=list[bpy.types.Image])
    repeats: set[tuple[float, float] | None] = field(default_factory=set[tuple[float, float] | None])


def _upstream(sockets: Iterable[Any]) -> Generator[tuple[Any, Any, Any]]:
    """Each node output that is used to make what comes into ``sockets``, in groups too, and the node it goes into."""
    waiting: list[tuple[Any, tuple[Any, ...]]] = [(socket, ()) for socket in sockets]
    seen: set[tuple[Any, ...]] = set()
    while waiting:
        socket, inside = waiting.pop()
        found = feeds(socket)
        if found is None:
            continue
        node, output = found
        key = (*(group.as_pointer() for group in inside), node.as_pointer(), output.identifier)
        yield node, output, socket.node
        if key in seen:
            continue
        seen.add(key)
        if node.bl_idname == "ShaderNodeGroup" and node.node_tree is not None:
            end = next((each for each in node.node_tree.nodes if each.bl_idname == "NodeGroupOutput"
                        and each.is_active_output), None)
            ends = [] if end is None else [each for each in end.inputs if each.identifier == output.identifier]
            waiting += [(each, (*inside, node)) for each in ends]
        elif node.bl_idname == "NodeGroupInput":
            if inside:
                waiting += [(each, inside[:-1]) for each in inside[-1].inputs if each.identifier == output.identifier]
        else:
            waiting += [(each, inside) for each in node.inputs]


def _to_object(node: Any) -> bool:
    return node.bl_idname == "ShaderNodeVectorTransform" and (node.convert_from, node.convert_to) == ('WORLD', 'OBJECT')


def _geometry(out: Reads, output: Any, into: Any) -> None:
    out.mesh = True
    if _to_object(into):
        return
    out.place |= output.name == "Position"
    out.turn |= output.name in ("Normal", "True Normal", "Tangent")


def _transform(out: Reads, node: Any, into: Any) -> None:
    if node.convert_from == node.convert_to:
        return
    if node.convert_from == 'OBJECT':  # how long an axis is in the world is a matter of size alone
        out.turn |= not (into.bl_idname == "ShaderNodeVectorMath" and into.operation == 'LENGTH')
    elif feeds(node.inputs[0]) is None:
        out.turn = True


def _coordinates(out: Reads, node: Any, output: Any) -> None:
    out.mesh |= output.name != "UV"
    out.place |= output.name == "Object" and node.object is not None


def _attribute(out: Reads, node: Any) -> None:
    out.mesh = True
    if node.attribute_type in ('OBJECT', 'INSTANCER'):
        out.properties.add(node.attribute_name)


def _image(out: Reads, node: Any) -> None:
    if node.image is not None:
        if node.image not in out.images:
            out.images.append(node.image)
        out.repeats.add(repeats(node))


#: What tells of the mesh beside what has a rule of its own.
_OF_THE_MESH = frozenset({
    "ShaderNodeObjectInfo", "ShaderNodeVertexColor", "ShaderNodeHairInfo", "ShaderNodeParticleInfo",
    "ShaderNodePointInfo", "ShaderNodeWireframe", "ShaderNodeTangent", "ShaderNodeBevel", "ShaderNodeAmbientOcclusion"})


def reads(surface: Surface) -> Reads:
    """What the nodes that make ``surface`` look at."""
    out = Reads()
    sockets = [socket for value in _channels(surface).values() for socket in fed_by(value)]
    for node, output, into in _upstream(sockets):
        kind = node.bl_idname
        if kind == "ShaderNodeNewGeometry":
            _geometry(out, output, into)
        elif kind == "ShaderNodeVectorTransform":
            _transform(out, node, into)
        elif kind == "ShaderNodeTexCoord":
            _coordinates(out, node, output)
        elif kind == "ShaderNodeAttribute":
            _attribute(out, node)
        elif kind == "ShaderNodeTexImage":
            _image(out, node)
        elif kind.startswith("ShaderNodeTex") or kind in _OF_THE_MESH:
            out.mesh = True
            out.near |= kind in ("ShaderNodeBevel", "ShaderNodeAmbientOcclusion")
            out.place |= kind == "ShaderNodeObjectInfo" and output.name == "Location"
    return out


def _channels(surface: Surface) -> dict[str, Value]:
    """Each channel of a surface, what it gives off counted up."""
    out: dict[str, Value] = {
        "color": surface.color, "opacity": surface.opacity, "roughness": surface.roughness,
        "metallic": surface.metallic,
        "emission": surface.glow if isinstance(surface.strength, tuple) else product(surface.glow, surface.strength)}
    if isinstance(surface.strength, tuple) and surface.strength[0] <= 0.0:
        out["emission"] = (0.0, 0.0, 0.0)
    if surface.normal is not None:
        out["normal"] = surface.normal
    return out


# ---------------------------------------------------------------------------------------------
# What is to be drawn


@dataclass(frozen=True)
class Sheet:
    """A material drawn once, for all that wear it."""

    material: bpy.types.Material
    seen: Look
    channels: frozenset[str]
    size: tuple[int, int]
    repeats: tuple[float, float]
    takes: int
    print: str


@dataclass(frozen=True)
class Group:
    """Materials of one model that are one in the engine: they differ in nothing but what is on the pictures."""

    slots: tuple[int, ...]
    seen: Look
    two_sided: bool


@dataclass(frozen=True)
class Wrap:
    """The materials of one model that are drawn onto it."""

    #: What is drawn: as ``snapshot`` calls a mesh, or the object of a figure.
    source: str
    groups: tuple[Group, ...]
    materials: tuple[bpy.types.Material | None, ...]
    channels: frozenset[str]
    detail: Detail
    #: How it stands in the world, as far as that shows.
    place: tuple[tuple[float, ...], ...]
    scale: tuple[float, float, float]
    properties: Mapping[str, Any]
    near: bool
    #: What it is drawn from beside the mesh; and what the mesh's own file depends on of that.
    print: str
    layout: str

    @property
    def slots(self) -> frozenset[int]:
        """The material slots that are drawn."""
        return frozenset(slot for group in self.groups for slot in group.slots)


class Prints:
    """What materials are made of, each worked out once."""

    def __init__(self) -> None:
        self.trees: dict[str, bytes] = {}
        self.found: dict[str, str] = {}

    def _tree(self, tree: Any) -> list[bytes]:
        out: list[bytes] = []
        waiting, seen = [tree], set[str]()
        while waiting:
            each = waiting.pop()
            if each is None or each.name_full in seen:
                continue
            seen.add(each.name_full)
            if each.is_embedded_data:
                out.append(summary.node_tree_fingerprint(each))
            else:
                if each.name_full not in self.trees:
                    self.trees[each.name_full] = summary.node_tree_fingerprint(each)
                out.append(self.trees[each.name_full])
            waiting += [node.node_tree for node in each.nodes if node.bl_idname == "ShaderNodeGroup"]
        return out

    def __call__(self, material: bpy.types.Material, of: Reads) -> str:
        """``material``'s, with the images its nodes show."""
        name = material.name_full
        if name not in self.found:
            self.found[name] = digest(DRAWN, self._tree(material.node_tree),
                                      [_picture_print(each) for each in of.images])
        return self.found[name]


def _picture_print(image: bpy.types.Image) -> object:
    path = Path(bpy.path.abspath(image.filepath, library=image.library)) if image.filepath else None
    lies = None
    if path is not None and image.packed_file is None:
        with contextlib.suppress(OSError):
            about = path.stat()
            lies = about.st_mtime_ns, about.st_size
    return summary.data_fingerprint(image), lies


def _wanted(seen: Look) -> frozenset[str]:
    """The channels of ``seen`` that nodes or images feed."""
    assert seen.surface is not None
    return frozenset(name for name, value in _channels(seen.surface).items() if not isinstance(value, tuple))


def sheet_of(material: bpy.types.Material, seen: Look, of: Reads, prints: Prints, detail: Detail) -> Sheet | None:
    """How ``material`` is drawn once for all; None for one that has to be drawn onto each model."""
    laid = {each for each in of.repeats if each is not None}
    if "opacity" in seen.pictures:
        laid = {seen.pictures["opacity"].repeats}
    elif of.mesh or not of.images or None in of.repeats or len(laid) != 1:
        return None
    wide, high = (min(max((int(cast(Any, image.size)[axis]) for image in of.images), default=0), detail.most)
                  for axis in range(2))
    if wide < 1 or high < 1:
        return None
    each = next(iter(laid))
    made = digest(prints(material, of), wide, high, each, detail.takes)
    return Sheet(material, seen, _shared(_wanted(seen)), (wide, high), each, detail.takes, made)


def _apart(seen: Look, two_sided: bool, drawn: Iterable[str]) -> tuple[Any, ...]:
    """What materials that are to be one in the engine have to have alike: what is not on their pictures (``drawn``)."""
    glows = "emission" in _wanted(seen)
    return (seen.blend, seen.culled, two_sided, glows, None if glows else [round(each, 4) for each in seen.emission],
            *(None if name in drawn else np.round(getattr(seen, name), 4).tolist()
              for name in ("color", "opacity", "roughness", "metallic")))


def _shared(channels: Iterable[str]) -> frozenset[str]:
    """``channels`` with what is on the same pictures as they are."""
    out = set(channels)
    if out & {"roughness", "metallic"}:
        out |= {"roughness", "metallic"}
    if "opacity" in out:
        out.add("color")
    return frozenset(out)


def _wrap_of(source: str, materials: Sequence[bpy.types.Material | None], looks: Mapping[str, Look],
            read: Mapping[str, Reads], slots: Iterable[int], open_: Iterable[int], places: Sequence[Floats],
            owner: bpy.types.Object | None, prints: Prints, detail: Detail) -> Wrap:
    """
    How a model's materials are drawn onto it.

    :param slots: Which of its ``materials``.
    :param open_: The slots seen from behind.
    :param places: Where the model stands. What shows how it stands is drawn as one that stands alone does.
    :param owner: An object that shows it, for its properties.
    """
    slots, behind = sorted(slots), set(open_)
    channels = _shared(name for slot in slots
                       for name in _wanted(looks[cast(bpy.types.Material, materials[slot]).name_full]))
    alike: dict[str, tuple[bool, list[int]]] = {}
    for slot in slots:
        material = materials[slot]
        assert material is not None
        seen = looks[material.name_full]
        two_sided = slot in behind and not seen.culled
        alike.setdefault(repr(_apart(seen, two_sided, channels)), (two_sided, []))[1].append(slot)
    worn = [cast(bpy.types.Material, materials[slot]) for slot in slots]
    of = [read[each.name_full] for each in worn]
    groups = tuple(Group(tuple(each), looks[cast(bpy.types.Material, materials[each[0]]).name_full], two_sided)
                   for two_sided, each in alike.values())
    place, scale = _stands(places, turn=any(each.turn for each in of), place=any(each.place for each in of))
    named = sorted({name for each in of for name in each.properties})
    properties = {name: _property(owner[name]) for name in named if owner is not None and name in owner}
    form = digest([group.slots for group in groups], detail.density, detail.most, scale)
    made = digest(form, detail.takes, [prints(each, reads_) for each, reads_ in zip(worn, of, strict=True)],
                  sorted(channels), place, properties)
    return Wrap(source, groups, tuple(materials), channels, detail, place, scale, properties,
                any(each.near for each in of), made, form)


def wraps_of(source: str, materials: Sequence[bpy.types.Material | None], looks: Mapping[str, Look],
             read: Mapping[str, Reads], slots: Sequence[int], open_: Iterable[int], places: Sequence[Floats],
             owner: bpy.types.Object | None, prints: Prints, detail: Detail, *, split: bool) -> tuple[Wrap, ...]:
    """The same, on more than one set of pictures where ``split`` allows that and the model is too large for one."""
    parts: list[Sequence[int]] = [slots]
    if split and len(slots) > 1 and owner is not None:
        size = np.ptp(np.array(owner.bound_box, dtype=np.float64), axis=0)
        size *= np.max([np.linalg.norm(each[:3, :3], axis=0) for each in places], axis=0)
        around = 2.0 * float(size[0] * size[1] + size[1] * size[2] + size[2] * size[0])
        if width(around, detail.density) > _CROWDED * detail.most:
            alike: dict[str, list[int]] = {}
            for slot in slots:
                alike.setdefault(cast(bpy.types.Material, materials[slot]).name_full, []).append(slot)
            parts = list(alike.values())
    return tuple(_wrap_of(source, materials, looks, read, each, open_, places, owner, prints, detail) for each in parts)


def _property(value: Any) -> Any:
    return value.to_list() if hasattr(value, "to_list") else value


def _stands(places: Sequence[Floats], *, turn: bool,
            place: bool) -> tuple[tuple[tuple[float, ...], ...], tuple[float, float, float]]:
    """How a model is drawn as standing: its matrix and its scale."""
    from mathutils import Matrix

    scales = np.array([np.linalg.norm(each[:3, :3], axis=0) for each in places])
    if len(places) == 1 or bool((np.ptp(scales, axis=0) < 1e-3).all()):
        scale = tuple(float(f"{each:.4g}") for each in scales[0])
    else:  # to within a few in the hundred, so that one more of them does not change it
        scale = (float(f"{math.exp(float(np.mean(np.log(np.maximum(scales, 1e-9))))):.1g}"),) * 3
    out = np.diag((*scale, 1.0))
    if len(places) == 1 and (turn or place):
        at, turned, _scale = Matrix(places[0].tolist()).decompose()
        frame = np.array(Matrix.LocRotScale(cast(Any, at) if place else None, turned, None), dtype=np.float64)
        out = frame @ out
    rows = tuple(tuple(float(each) for each in row) for row in (np.round(out, 4) + 0.0))
    return rows, cast(tuple[float, float, float], scale)


# ---------------------------------------------------------------------------------------------
# Drawing


@dataclass
class _Draft:
    """A copy of a material that shows one of its channels at a time as light."""

    material: bpy.types.Material
    image: Any
    ends: dict[str, Any]
    output: Any

    def show(self, what: str) -> None:
        """Have it show ``what``."""
        tree: Any = self.material.node_tree
        _ = tree.links.new(self.ends[what].outputs[0], self.output.inputs["Surface"])


def _draft(material: bpy.types.Material) -> _Draft:
    from ._looks import look

    copy = cast(bpy.types.Material, material.copy())
    try:
        surface = look(copy).surface
        assert surface is not None
        tree: Any = copy.node_tree
        for node in tree.nodes:
            node.select = False
        image = tree.nodes.new("ShaderNodeTexImage")
        tree.nodes.active = image
        output = next((node for node in tree.nodes if node.bl_idname == "ShaderNodeOutputMaterial"
                       and node.is_active_output), None)
        if output is None:
            output = tree.nodes.new("ShaderNodeOutputMaterial")
        channels = _channels(surface)
        ends: dict[str, Any] = {}
        for what in ("color", "emission", "surface"):
            ends[what] = light = tree.nodes.new("ShaderNodeEmission")
            if what != "surface":
                wire(tree, channels[what], light.inputs["Color"])
        parts = tree.nodes.new("ShaderNodeCombineColor")
        for name, socket in zip(("opacity", "roughness", "metallic"), parts.inputs, strict=True):
            wire(tree, channels[name], socket)
        _ = tree.links.new(parts.outputs[0], ends["surface"].inputs["Color"])
        ends["normal"] = tree.nodes.new("ShaderNodeBsdfDiffuse")
        if "normal" in channels:
            wire(tree, channels["normal"], ends["normal"].inputs["Normal"])
        # Cycles would lift a normal whose reflection dips under the surface; a picture of normals has them as they are.
        settings: Any = getattr(copy, "cycles", None)
        if settings is not None:
            settings.use_bump_map_correction = False
    except BaseException:
        bpy.data.materials.remove(copy)
        raise
    return _Draft(copy, image, ends, output)


def _plain_draft() -> _Draft:
    """For faces nobody asked for."""
    material = bpy.data.materials.new("Agent Drawn")
    tree: Any = material.node_tree
    image = tree.nodes.new("ShaderNodeTexImage")
    tree.nodes.active = image
    light = tree.nodes.new("ShaderNodeEmission")
    output = next(node for node in tree.nodes if node.bl_idname == "ShaderNodeOutputMaterial")
    return _Draft(material, image, dict.fromkeys(("color", "emission", "surface", "normal"), light), output)


def _bake(obj: bpy.types.Object, kind: str) -> None:
    with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj],
                                   selected_editable_objects=[obj]):
        done = bpy.ops.object.bake(type=cast(Any, kind), uv_layer=_LAID, margin=_PAST, margin_type='EXTEND',
                                   use_clear=True, target='IMAGE_TEXTURES', use_selected_to_active=False,
                                   normal_space='TANGENT', normal_r='POS_X', normal_g='POS_Y', normal_b='POS_Z',
                                   save_mode='INTERNAL')
    if 'FINISHED' not in done:
        raise RuntimeError(f"Blender could not draw it: {done}")


def _values(image: Any) -> Pixels:
    out = np.empty(4 * image.size[0] * image.size[1], dtype=np.float32)
    image.pixels.foreach_get(out)
    return out.reshape(image.size[1], image.size[0], 4)


def _filled(drawn: Pixels) -> Pixels:
    """A picture's colours, with what is near where nothing is drawn (all four channels are 0): a smaller version of it,
    as an engine shows from afar, would have that shine through."""
    out, drawn_on = drawn[:, :, :3], drawn[:, :, 3] > 0.0
    if drawn_on.all() or not drawn_on.any():
        return out
    side = min(8, *drawn.shape[:2])
    step = 2 if side == 8 else 1  # nothing drawn is so small, with what is kept past its border
    few, across = drawn[::step, ::step], side // step
    level = few.reshape(few.shape[0], -1, across, 4).sum(axis=2)
    level = level.reshape(-1, across, *level.shape[1:]).sum(axis=1)
    levels = [level]
    while min(levels[-1].shape[:2]) > 1:
        last = levels[-1]
        levels.append(last.reshape(last.shape[0] // 2, 2, last.shape[1] // 2, 2, 4).sum(axis=(1, 3)))
    whole = levels[-1].sum(axis=(0, 1))
    colours = np.broadcast_to(whole[:3] / max(float(whole[3]), 1.0), (*levels[-1].shape[:2], 3))
    for level in reversed(levels):
        if colours.shape[:2] != level.shape[:2]:
            colours = colours.repeat(2, axis=0).repeat(2, axis=1)
        colours = np.where(level[:, :, 3:] > 0.0, level[:, :, :3] / np.maximum(level[:, :, 3:], 1.0), colours)
    down, right = np.nonzero(~drawn_on)
    out = out.copy()
    out[down, right] = colours[down // side, right // side]
    return out


@contextlib.contextmanager
def _studio() -> Generator[bpy.types.Scene]:
    """A scene of its own, set up for drawing."""
    from .._cycles import enabled

    with aside() as scene:
        settings: Any = getattr(scene, "cycles")  # noqa: B009 (the Cycles add-on's)
        scene.render.engine = 'CYCLES'  # pyright: ignore[reportAttributeAccessIssue]  # the stub has built-in ones only
        settings.device = "GPU" if enabled() != "NONE" else "CPU"
        settings.use_adaptive_sampling = False
        settings.use_denoising = False
        yield scene


def _draw(obj: bpy.types.Object, drafts: Mapping[int, _Draft], other: _Draft, size: tuple[int, int],
          channels: frozenset[str], takes: int, few: int) -> dict[str, Pixels]:
    """
    What each of ``channels`` is on ``obj``'s UV map for that: colours as a screen has them, numbers as they are.

    :param takes: How often each pixel is drawn, and ``few``, for bumps, which take the longest, and how rough it is.
    """
    passes = [what for what in ("color", "emission", "normal") if what in channels]
    if channels & {"opacity", "roughness", "metallic"}:
        passes.append("surface")
    out: dict[str, Pixels] = {}
    with _studio() as scene:
        scene.collection.objects.link(obj)
        layer = scene.view_layers[0]
        layer.objects.active = obj
        obj.select_set(True, view_layer=layer)
        spare = bpy.data.images.new("Agent Drawn Spare", 8, 8)
        try:
            other.image.image = spare
            settings: Any = getattr(scene, "cycles")  # noqa: B009 (the Cycles add-on's)
            for what in passes:
                colours = what in ("color", "emission")
                image: Any = bpy.data.images.new("Agent Drawn", *size, alpha=True, float_buffer=False,
                                                 is_data=not colours)
                try:
                    for draft in {id(each): each for each in drafts.values()}.values():
                        draft.image.image = image
                        draft.show(what)
                    other.show(what)
                    fine = colours or (what == "surface" and "opacity" in channels)
                    settings.samples = takes if fine else few
                    _bake(obj, "NORMAL" if what == "normal" else "EMIT")
                    out[what] = _values(image)[:, :, :3] if what == "normal" else _filled(_values(image))
                finally:
                    bpy.data.images.remove(image)
        finally:
            scene.collection.objects.unlink(obj)
            bpy.data.images.remove(spare)
    return out


def sheet_pictures(sheet: Sheet) -> dict[str, Pixels]:
    """What a material that is drawn once looks like: one repeat of its pictures."""
    draft = _draft(sheet.material)
    other = _plain_draft()
    mesh = bpy.data.meshes.new("Agent Drawn")
    obj = bpy.data.objects.new("Agent Drawn", mesh)
    try:
        square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        mesh.from_pydata([(float(x), float(y), 0.0) for x, y in square], [], [(0, 1, 2, 3)])
        for name, uv in (("UVMap", square / np.array(sheet.repeats, dtype=np.float32)), (_LAID, square)):
            put_uvs(cast(Any, mesh.uv_layers).new(name=name), uv)
        mesh.uv_layers[0].active_render = True
        mesh.uv_layers.active_index = 1
        mesh.materials.append(draft.material)
        return _draw(obj, {0: draft}, other, sheet.size, sheet.channels, sheet.takes, sheet.takes)
    finally:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        bpy.data.batch_remove([draft.material, other.material])


def kept_apart(wrap: Wrap, mesh: bpy.types.Mesh) -> Laid:
    """Where the faces of ``mesh`` lie on the pictures of ``wrap``: the same each time."""
    return lay(mesh, wrap.slots, wrap.scale, wrap.detail.density, wrap.detail.most)


def lay_on(mesh: bpy.types.Mesh, laid: Laid) -> str:
    """The places on the pictures as a UV map of their own, which ``wrap_pictures`` draws by; what that is called."""
    layer: Any = cast(Any, mesh.uv_layers).new(name=_LAID, do_init=False)
    if layer is None:
        raise ValueError(f"{mesh.name!r} has no room for another UV map")
    put_uvs(layer, laid.uv)
    mesh.uv_layers.active_index = len(mesh.uv_layers) - 1
    return str(layer.name)


def wrap_pictures(wrap: Wrap, mesh: bpy.types.Mesh, laid: Laid, drafts: dict[str, _Draft]) -> dict[str, Pixels]:
    """
    A model's materials drawn onto it.

    :param mesh: The model with its places on the pictures (``lay_on``), ``laid``. A copy of it is worked on.
    :param drafts: Copies of materials made before, kept from one model to the next. ``put_away`` removes them.
    """
    from mathutils import Matrix

    copy = cast(bpy.types.Mesh, mesh.copy())
    obj = bpy.data.objects.new("Agent Drawn", copy)
    try:
        other = drafts.get("") or drafts.setdefault("", _plain_draft())
        worn: dict[int, _Draft] = {}
        while len(copy.materials) < len(wrap.materials):
            copy.materials.append(None)
        for slot, material in enumerate(wrap.materials):
            if slot in wrap.slots and material is not None:
                name = material.name_full
                worn[slot] = drafts.get(name) or drafts.setdefault(name, _draft(material))
            copy.materials[slot] = worn[slot].material if slot in worn else other.material
        for name, value in wrap.properties.items():
            obj[name] = value
        obj.matrix_world = Matrix(wrap.place)
        few = wrap.detail.takes * (_MORE if wrap.near else 1)
        takes = wrap.detail.takes * (_MORE if wrap.near or laid.coarse > 1.5 else 1)
        return _draw(obj, worn, other, (laid.size, laid.size), wrap.channels, takes, max(few // 2, 1))
    finally:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(copy)


def put_away(drafts: dict[str, _Draft]) -> None:
    """The copies of materials removed."""
    bpy.data.batch_remove([each.material for each in drafts.values()])
    drafts.clear()


def dressed(mesh: bpy.types.Mesh, wraps: Sequence[Wrap], laid: Sequence[Laid],
            materials: Sequence[bpy.types.Material]) -> None:
    """``mesh`` given its places on the pictures, and one of ``materials`` for each group of the ``wraps``."""
    for each in laid:
        if not each.own:
            if not mesh.uv_layers:
                _ = mesh.uv_layers.new(name="UVMap")
            shown = {0, next((index for index, layer in enumerate(mesh.uv_layers) if layer.active_render), 0)}
            for index in shown:
                put_uvs(mesh.uv_layers[index], each.uv, each.corners)
    slots, many = face_slots(mesh), len(wraps[0].materials)
    had = [mesh.materials[index] if index < len(mesh.materials) else None for index in range(many)]
    into = np.zeros(max(many, 1), dtype=np.int32)
    drawn = frozenset[int]().union(*(wrap.slots for wrap in wraps))
    kept = [index for index in range(many) if index not in drawn]
    now: list[bpy.types.Material | None] = [had[index] for index in kept]
    into[kept] = np.arange(len(kept))
    for group, material in zip((group for wrap in wraps for group in wrap.groups), materials, strict=True):
        into[list(group.slots)] = len(now)
        now.append(material)
    mesh.materials.clear()
    for material in now:
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", into[slots])
