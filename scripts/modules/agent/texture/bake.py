# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
One-call bake of an object's material channels (layer stacks, or plain Principled BSDF
inputs) to texture files with Cycles.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Literal

import bpy
import numpy as np
import numpy.typing as npt

from .._result import returns
from ..checkpoint import transaction
from ._png import staged_writes, write_png
from .layers import CHANNELS, PBR_INPUTS, LayerStack

__all__ = ("bake_channels",)

Pixels = npt.NDArray[np.float32]

_MAX_SIZE = 8192  # an RGBA float bake buffer of 8192^2 is 1 GiB


def _srgb(linear: Pixels) -> Pixels:
    c = np.clip(linear, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055).astype(np.float32)


def _materials(obj: bpy.types.Object) -> list[bpy.types.Material]:
    unique: list[bpy.types.Material] = []
    for slot in obj.material_slots:
        if slot.material is not None and slot.material not in unique:
            unique.append(slot.material)
    return unique


def _tiles(mesh: bpy.types.Mesh, uv_map: str) -> list[int]:
    """The UDIM tiles the faces' UV centres fall in."""
    uvs = np.zeros(len(mesh.loops) * 2)
    mesh.uv_layers[uv_map].uv.foreach_get("vector", uvs)
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    counts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", counts)
    centres = np.add.reduceat(uvs.reshape(-1, 2), starts, axis=0) / counts[:, None]
    cells = np.floor(centres).astype(np.int64)
    if (cells[:, 0] < 0).any() or (cells[:, 0] > 9).any() or (cells[:, 1] < 0).any():
        raise ValueError(f"UV map {uv_map!r} has faces outside the UDIM range (u from 0 to 10, v from 0)")
    return sorted({int(1001 + u + 10 * v) for u, v in cells.tolist()})


@contextmanager
def _shifted_uvs(mesh: bpy.types.Mesh, uv_map: str, tile: int | None) -> Generator[None, None, None]:
    """Move UDIM ``tile`` onto 0..1 for the block (Cycles bakes only that square into an image)."""
    if tile is None or tile == 1001:
        yield
        return
    layer = mesh.uv_layers[uv_map].uv
    original = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
    layer.foreach_get("vector", original)
    offset = np.array([(tile - 1001) % 10, (tile - 1001) // 10], dtype=np.float32)
    layer.foreach_set("vector", (original.reshape(-1, 2) - offset).reshape(-1))  # tags the mesh for update
    try:
        yield
    finally:
        layer.foreach_set("vector", original)


def _channel_source(material: bpy.types.Material, channel: str) -> bpy.types.NodeSocket | list[float]:
    """What a channel's value comes from in ``material``: a socket, or a constant colour."""
    tree = material.node_tree
    assert tree is not None
    kind, default = CHANNELS[channel]
    if LayerStack.has_stack(material) and channel in LayerStack.load(material).channels:
        node = tree.nodes.get(f"AGT_{channel}")
        socket = None if node is None else node.outputs.get("Value")
        if socket is None:
            raise ValueError(f"material {material.name!r}: its layer stack is not compiled (call compile())")
        return socket
    principled = next((n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if principled is not None and channel in PBR_INPUTS:
        socket = principled.inputs[PBR_INPUTS[channel]]
        source = socket.links[0].from_socket if socket.links else None
        if source is not None:
            return source
        value = getattr(socket, "default_value")  # noqa: B009 (defined per socket subclass)
        return [float(v) for v in value] if kind == "COLOR" else [float(value)] * 3 + [1.0]
    if kind == "COLOR":
        return [float(v) for v in default]  # pyright: ignore[reportGeneralTypeIssues]
    return [float(default)] * 3 + [1.0]  # pyright: ignore[reportArgumentType]


def _route(material: bpy.types.Material, channel: str, image: bpy.types.Image) -> Callable[[], None]:
    """
    Make ``material`` bake ``channel`` into ``image``: an active image node, and for all but the
    normal an Emission shader in place of the surface. Returns the undo.
    """
    tree = material.node_tree
    if tree is None:
        raise ValueError(f"material {material.name!r} has no node tree")
    source = None if channel == "normal" else _channel_source(material, channel)  # may raise: before any change
    nodes, links = tree.nodes, tree.links
    target = nodes.new("ShaderNodeTexImage")
    assert isinstance(target, bpy.types.ShaderNodeTexImage)
    target.image = image
    previous_active = nodes.active
    nodes.active = target
    added: list[bpy.types.Node] = [target]
    relink: list[tuple[bpy.types.NodeSocket, bpy.types.NodeSocket]] = []
    # Cycles lifts shading normals whose glossy reflection would dip below the surface (past
    # about 45 degrees at the bake's straight-on view); a normal map wants them as authored.
    cycles = getattr(material, "cycles", None)
    correction = getattr(cycles, "use_bump_map_correction", None)
    if correction is not None:
        setattr(cycles, "use_bump_map_correction", False)  # noqa: B010 (registered by the Cycles add-on)
    if source is not None:
        output = next((n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial"
                       and getattr(n, "is_active_output", False)), None)
        if output is None:
            output = nodes.new("ShaderNodeOutputMaterial")
            added.append(output)
        surface = output.inputs["Surface"]
        relink = [(link.from_socket, surface) for link in surface.links or () if link.from_socket is not None]
        emission = nodes.new("ShaderNodeEmission")
        added.append(emission)
        setattr(emission.inputs["Strength"], "default_value", 1.0)  # noqa: B010
        if isinstance(source, list):
            setattr(emission.inputs["Color"], "default_value", source)  # noqa: B010
        else:
            _ = links.new(source, emission.inputs["Color"])
        _ = links.new(emission.outputs["Emission"], surface)

    def undo() -> None:
        for node in reversed(added):
            nodes.remove(node)
        for from_socket, to_socket in relink:
            _ = links.new(from_socket, to_socket)
        nodes.active = previous_active
        if correction is not None:
            setattr(cycles, "use_bump_map_correction", correction)  # noqa: B010

    return undo


def _cycles_device(device: str) -> str:
    if device == "CPU":
        return "CPU"
    addon = bpy.context.preferences.addons.get("cycles")
    prefs = getattr(addon, "preferences", None)
    if prefs is None or getattr(prefs, "compute_device_type", "NONE") == "NONE":
        return "CPU"
    try:
        prefs.refresh_devices()
    except (AttributeError, RuntimeError):
        return "CPU"
    usable = [d for d in getattr(prefs, "devices", ()) if d.use and d.type != "CPU"]
    return "GPU" if usable else "CPU"


@contextmanager
def _bake_context(obj: bpy.types.Object, device: str) -> Generator[bpy.types.Scene, None, None]:
    """Cycles at one sample on ``device``, with only ``obj`` selected and active; restored after."""
    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    assert scene is not None and view_layer is not None
    cycles = getattr(scene, "cycles")  # noqa: B009 (registered by the Cycles add-on)
    saved = (scene.render.engine, cycles.device, cycles.samples)
    selected = [o for o in view_layer.objects if o.select_get()]
    active = view_layer.objects.active
    scene.render.engine = 'CYCLES'
    cycles.device = _cycles_device(device)
    cycles.samples = 1
    for other in selected:
        other.select_set(False)
    obj.select_set(True)
    view_layer.objects.active = obj
    try:
        yield scene
    finally:
        scene.render.engine, cycles.device, cycles.samples = saved
        obj.select_set(False)
        for other in selected:
            other.select_set(True)
        view_layer.objects.active = active


def _run_bake(kind: Literal["NORMAL", "EMIT"], uv_map: str, margin: int) -> None:
    """One Cycles bake of the active object into its materials' active image nodes."""
    result = bpy.ops.object.bake(type=kind, uv_layer=uv_map, margin=margin, margin_type='EXTEND', use_clear=True,
                                 target='IMAGE_TEXTURES', use_selected_to_active=False, normal_space='TANGENT',
                                 # Unset, these come from the scene's bake settings.
                                 normal_r='POS_X', normal_g='POS_Y', normal_b='POS_Z', save_mode='INTERNAL')
    if 'FINISHED' not in result:
        raise RuntimeError(f"the {kind} bake did not finish: {result}")


def _write(channel: str, pixels: Pixels, path: Path) -> None:
    kind = CHANNELS[channel][0]
    if kind == "COLOR":
        _ = write_png(path, _srgb(pixels[..., :3]), bit_depth=8)
    elif kind == "NORMAL":
        _ = write_png(path, pixels[..., :3], bit_depth=16)
    else:
        _ = write_png(path, pixels[..., 0], bit_depth=16)


@returns(dynamic=True)
def bake_channels(
    obj: bpy.types.Object,
    *,
    channels: Sequence[str] | None = None,
    size: int = 2048,
    uv_map: str | None = None,
    out_dir: str,
    margin: int = 8,
    device: str = "GPU",
    udim: bool = False,
) -> dict[str, str]:
    """
    Bake channels of ``obj``'s materials to PNG files in ``out_dir``, one Cycles bake per channel
    (and UDIM tile): an Emission bake of the channel's value, or for ``normal`` a tangent-space
    normal bake of the shading normal (normal maps and bump included, OpenGL +Y).

    A material with a layer stack gives its channels' node groups; another gives its Principled
    BSDF's input for base_color, roughness, metallic and emission; anything else the channel's
    default from ``CHANNELS``. The scene, materials, UVs and selection are left as they were;
    if the bake fails they are rolled back (``agent.checkpoint.RolledBack``; references to the
    materials are then stale: look them up by name) and no file is written or replaced.

    Files are ``<object>_<channel>.png`` (the object name cleaned by ``bpy.path.clean_name``),
    or ``<object>_<channel>.<tile>.png`` per UDIM tile. COLOR channels are 8-bit sRGB; the others
    16-bit linear (FLOAT channels grey, ``normal`` RGB).

    :param channels: Which channels (default: those of the object's layer stacks).
    :param uv_map: The UV map to bake into (default: the active one).
    :param margin: Pixels of padding past the UV islands.
    :param device: ``GPU`` (falls back to the CPU when Cycles has no GPU set up) or ``CPU``.
    :param udim: Bake each UDIM tile the UVs use into its own file.
    :return: Channel name to file path (with ``<UDIM>`` for the tile number when ``udim``).
    :raises TypeError: For a non-mesh object.
    :raises ValueError: For no materials, an unknown channel, bad sizes, a missing UV map, UVs
        outside the UDIM range, or a hidden object.
    """
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{obj.name!r} is not a mesh object (type {obj.type})")
    mesh = obj.data
    materials = _materials(obj)
    if not materials:
        raise ValueError(f"{obj.name!r} has no materials")
    if channels is None:
        stacked = {c for m in materials if LayerStack.has_stack(m) for c in LayerStack.load(m).channels}
        if not stacked:
            raise ValueError(f"{obj.name!r} has no layer stacks: name the channels to bake")
        chosen = [c for c in CHANNELS if c in stacked]
    else:
        if isinstance(channels, str):
            raise TypeError("channels must be a sequence of channel names, not a string")
        chosen = list(channels)
        for channel in chosen:
            if channel not in CHANNELS:
                raise ValueError(f"unknown channel {channel!r}; channels: {', '.join(CHANNELS)}")
        if not chosen or len(set(chosen)) != len(chosen):
            raise ValueError(f"channels must be distinct and not empty, not {chosen}")
    if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= _MAX_SIZE:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"size must be a whole number from 1 to {_MAX_SIZE}, not {size!r}")
    if margin < 0:
        raise ValueError(f"margin must not be negative, not {margin}")
    if device not in ("GPU", "CPU"):
        raise ValueError(f"device must be 'GPU' or 'CPU', not {device!r}")
    if uv_map is None:
        active = mesh.uv_layers.active
        if active is None:
            raise ValueError(f"{obj.name!r} has no UV map")
        uv_map = active.name
    elif mesh.uv_layers.get(uv_map) is None:
        raise ValueError(f"{obj.name!r} has no UV map {uv_map!r}")
    if not obj.visible_get():
        raise ValueError(f"{obj.name!r} is hidden: Cycles bakes only visible objects")
    tiles: list[int | None] = list(_tiles(mesh, uv_map)) if udim else [None]
    folder = Path(bpy.path.abspath(out_dir))
    stem = bpy.path.clean_name(obj.name)

    results: dict[str, str] = {}
    # Files appear only once every channel has baked.
    with transaction(), _bake_context(obj, device), staged_writes() as stage:
        for channel in chosen:
            image = bpy.data.images.new(f"AGT_bake_{channel}", size, size, alpha=True, float_buffer=True,
                                        is_data=True)
            try:
                for tile in tiles:
                    with ExitStack() as undo, _shifted_uvs(mesh, uv_map, tile):
                        for material in materials:
                            undo.callback(_route(material, channel, image))
                        _run_bake("NORMAL" if channel == "normal" else "EMIT", uv_map, margin)
                    pixels = np.zeros(size * size * 4, dtype=np.float32)
                    image.pixels.foreach_get(pixels)
                    name = f"{stem}_{channel}.png" if tile is None else f"{stem}_{channel}.{tile}.png"
                    _write(channel, pixels.reshape(size, size, 4), stage(folder / name))
            finally:
                bpy.data.images.remove(image)
            results[channel] = str(folder / (f"{stem}_{channel}.png" if not udim else f"{stem}_{channel}.<UDIM>.png"))
    return results
