# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Game VFX outputs, as Houdini's Labs tools make them: vertex animation textures (VAT), which play
a baked deformation back in an engine's vertex shader, and flipbooks, a sequence rendered into
one sprite sheet.

VAT layout (``SOFT``: one mesh whose vertices move, topology fixed): each frame is
``rows_per_frame`` rows of the texture, frame 0 at the top; vertex ``i`` sits at column
``i % width`` of its frame's row ``i // width``. The mesh's UV map ``vat_index`` holds each
vertex's texel centre for frame 0, in Blender UVs (v up); frame ``f`` reads at
``v - f * rows_per_frame / height``. Textures hold object-space offsets from the exported mesh's
positions (EXR: as they are; PNG: mapped from ``bounds_min``..``bounds_max`` to 0..1) and
vertex normals (EXR: as they are; PNG: ``n * 0.5 + 0.5``). Sample them with point filtering, or
between frames with linear filtering in v only.
"""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from ._cycles import device_for
from ._result import returns
from .texture._png import write_png

__all__ = (
    "VAT_MODES",
    "decode_vat",
    "export_vat",
    "render_flipbook",
)

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]

#: What ``export_vat`` bakes: ``SOFT``, a mesh of fixed topology whose vertices move.
VAT_MODES: tuple[str, ...] = ("SOFT",)

_UV_MAP = "vat_index"
_FLIPBOOK = "AGENT_FLIPBOOK"
_MAX_WIDTH = 8192  # texture width: vertices beyond it wrap onto more rows per frame
_MAX_HEIGHT = 16384
_MAX_TEXELS = 1 << 24  # a VAT's texels (frames x vertices, padded): bounds the memory a bake takes
_MAX_ATLAS = 8192  # a flipbook's pixels a side
_TEMP = "__agent_vfx"


# --------------------------------------------------------------------------------------------
# Helpers


def _check_object(obj: object, arg: str) -> bpy.types.Object:
    """``obj`` (typed loosely: MCP callers send anything) as a mesh object out of Edit Mode."""
    if not isinstance(obj, bpy.types.Object):
        raise TypeError(f"{arg} must be an object, not {type(obj).__name__}")
    if obj.type != 'MESH':
        raise TypeError(f"{arg} must be a mesh object, not {obj.type.lower()}")
    if obj.mode == 'EDIT':
        raise ValueError(f"{obj.name!r} is in Edit Mode; leave it first")
    return obj


def _check_frames(frame_start: object, frame_end: object) -> tuple[int, int]:
    for name, value in (("frame_start", frame_start), ("frame_end", frame_end)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    assert isinstance(frame_start, int) and isinstance(frame_end, int)
    if not 0 <= frame_start < frame_end <= 1048574:
        raise ValueError(f"need 0 <= frame_start < frame_end, got {frame_start} and {frame_end}")
    return frame_start, frame_end


def _count(name: str, value: object, low: int, high: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if not low <= value <= high:
        raise ValueError(f"{name} must be from {low} to {high}, not {value}")
    return value


def _evaluated(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> tuple[F64, F64, int]:
    """Object-space positions, vertex normals and the face count of the evaluated mesh."""
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    if mesh is None:
        raise ValueError(f"{obj.name!r} has no mesh")
    try:
        count = len(mesh.vertices)
        co = np.zeros(count * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        normals = np.zeros(count * 3, dtype=np.float64)
        mesh.vertex_normals.foreach_get("vector", normals)
        faces = len(mesh.polygons)
    finally:
        evaluated.to_mesh_clear()
    return co.reshape(-1, 3), normals.reshape(-1, 3), faces


def _save_exr(rgb: F32, path: Path) -> None:
    """Write an H x W x 3 array (top row first) as a half-float RGB OpenEXR, values as they are."""
    height, width = rgb.shape[:2]
    rgba = np.ones((height, width, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb[::-1]  # Blender stores the bottom row first
    image = bpy.data.images.new(_TEMP, width, height, alpha=True, float_buffer=True)
    scene = bpy.data.scenes.new(_TEMP)
    try:
        settings = image.colorspace_settings
        assert settings is not None
        settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]
        image.pixels.foreach_set(rgba.ravel())  # pyright: ignore[reportArgumentType] (takes any buffer)
        output = scene.render.image_settings
        output.file_format = 'OPEN_EXR'
        output.color_mode = 'RGB'
        output.color_depth = '16'  # half float: Image.save ignores use_half_precision and writes 32-bit
        output.exr_codec = 'ZIP'
        image.save_render(str(path), scene=scene)
    finally:
        bpy.data.images.remove(image)
        bpy.data.scenes.remove(scene)


def _load_pixels(path: Path) -> F32:
    """An image file's stored values, H x W x 4, top row first."""
    if not path.is_file():
        raise FileNotFoundError(f"no texture at {path}")
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        settings = image.colorspace_settings
        assert settings is not None
        settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]  # the stored values
        size = np.zeros(2, dtype=np.int32)
        image.size.foreach_get(size)
        width, height = int(size[0]), int(size[1])
        pixels = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(image)
    return pixels.reshape(height, width, 4)[::-1]


def _mesh_data(obj: bpy.types.Object | None) -> bpy.types.Mesh | None:
    data = obj.data if obj is not None else None
    return data if isinstance(data, bpy.types.Mesh) else None


def _vat_object(source: bpy.types.Object, name: str, depsgraph: bpy.types.Depsgraph
                ) -> tuple[bpy.types.Object, bool]:
    """
    ``name``: the evaluated mesh at the first frame, made or (if this made it before) reused;
    and whether it was made now.
    """
    mesh = bpy.data.meshes.new_from_object(source.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                           depsgraph=depsgraph)
    mesh.name = name
    obj = bpy.data.objects.get(name)
    old = _mesh_data(obj)
    made = not (obj is not None and obj.get("agent_vat") is not None and old is not None)
    if not made:
        assert obj is not None and old is not None
        obj.data = mesh
        if old.users == 0:
            bpy.data.meshes.remove(old)
    else:
        obj = bpy.data.objects.new(name, mesh)
        obj["agent_vat"] = ""  # (the manifest's path once written) marks it as ours to reuse
        for collection in source.users_collection or [bpy.context.scene.collection]:
            collection.objects.link(obj)
    obj.matrix_world = source.matrix_world.copy()
    return obj, made


# --------------------------------------------------------------------------------------------
# Vertex animation textures


@returns("version", "mode", "object", "source", "vertex_count", "frame_count", "frame_start",
          "frame_end", "fps", "width", "height", "rows_per_frame", "uv_map", "space", "bounds_min", "bounds_max",
          "position", "normal", "manifest", nested={"position": ("*",), "normal": ("*",)})
def export_vat(obj: bpy.types.Object, *, frame_start: int, frame_end: int, out_dir: str | Path,
               mode: str = "SOFT", name: str | None = None, png: bool = False) -> dict[str, Any]:
    """
    Bake ``obj``'s motion between two frames, as the scene evaluates it (modifiers, armatures,
    simulation caches such as ``agent.sim``'s), into vertex animation textures, and make the mesh
    that plays them: ``name`` (default ``<obj>_VAT``), the evaluated mesh at ``frame_start`` with
    the UV map ``vat_index`` (see the module notes for the layout).

    Files in ``out_dir`` (``//`` is the blend file's folder), ``<stem>`` being ``name`` made
    safe for a file name:

    - ``<stem>_pos.exr``, ``<stem>_nrm.exr``: half-float offsets and normals;
    - with ``png``, also ``<stem>_pos.png`` and ``<stem>_nrm.png``, 16 bits a channel;
    - ``<stem>_vat.json``: the manifest (what ``decode_vat`` reads).

    :param mode: One of ``VAT_MODES``.
    :return: The manifest: ``version``, ``mode``, ``object`` (the mesh made), ``source``,
        ``vertex_count``, ``frame_count``, ``frame_start``, ``frame_end``, ``fps``, ``width``,
        ``height``, ``rows_per_frame``, ``uv_map``, ``space`` (``"object"``), ``bounds_min`` and
        ``bounds_max`` (of the offsets),
        ``position`` and ``normal`` (file names by format), ``manifest`` (its path).
    :raises ValueError: For a mesh whose vertex or face count changes between the frames, or
        textures larger than 8192 x 16384 or 16,777,216 texels in all.
    """
    obj = _check_object(obj, "obj")
    frame_start, frame_end = _check_frames(frame_start, frame_end)
    if mode not in VAT_MODES:
        raise ValueError(f"mode must be one of {', '.join(VAT_MODES)}, not {mode!r}")
    name = f"{obj.name}_VAT" if name is None else name
    if not isinstance(name, str) or not name.strip():  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"name must be a non-empty string, not {name!r}")
    stem = bpy.path.clean_name(name)
    folder = Path(bpy.path.abspath(str(out_dir)))
    scene = bpy.context.scene
    frames = frame_end - frame_start + 1

    positions: list[F32] = []
    normals: list[F32] = []
    face_count = 0
    current, subframe = scene.frame_current, scene.frame_subframe
    try:
        for frame in range(frame_start, frame_end + 1):
            scene.frame_set(frame)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            co, normal, faces = _evaluated(obj, depsgraph)
            if frame == frame_start:
                face_count = faces
                if len(co) == 0:
                    raise ValueError(f"{obj.name!r} has no vertices at frame {frame}")
                width = min(len(co), _MAX_WIDTH)
                rows = -(-len(co) // width)
                if frames * rows > _MAX_HEIGHT:
                    raise ValueError(f"{frames} frames of {len(co)} vertices need {frames * rows} texture rows, "
                                     f"over {_MAX_HEIGHT}; bake fewer frames")
                if frames * rows * width > _MAX_TEXELS:
                    raise ValueError(f"{frames} frames of {len(co)} vertices need {frames * rows * width} texels, "
                                     f"over {_MAX_TEXELS}; bake fewer frames or a lighter mesh")
            elif len(co) != len(positions[0]) or faces != face_count:
                raise ValueError(f"{obj.name!r} changes topology at frame {frame} ({len(co)} vertices, {faces} "
                                 f"faces, not {len(positions[0])} and {face_count}); a SOFT VAT needs fixed topology")
            positions.append(co.astype(np.float32))  # (meshes store float32: nothing is lost)
            normals.append(normal.astype(np.float32))
        scene.frame_set(frame_start)
        made, created = _vat_object(obj, name, bpy.context.evaluated_depsgraph_get())
    finally:
        scene.frame_set(current, subframe=subframe)
    try:
        return _write_vat(obj, made, positions, normals, folder, stem, mode, frame_start, frame_end, png=png)
    except BaseException:
        if created:  # a failed bake leaves no half-made object behind
            mesh = made.data
            bpy.data.objects.remove(made)
            if isinstance(mesh, bpy.types.Mesh) and mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        raise


def _write_vat(obj: bpy.types.Object, made: bpy.types.Object, positions: list[F32], normals: list[F32],
               folder: Path, stem: str, mode: str, frame_start: int, frame_end: int, *, png: bool
               ) -> dict[str, Any]:
    """The textures, ``made``'s UV map and the manifest of ``export_vat``."""
    scene = bpy.context.scene
    frames = frame_end - frame_start + 1

    rest = positions[0]
    vertices = len(rest)
    width = min(vertices, _MAX_WIDTH)
    rows = -(-vertices // width)
    offsets = np.stack(positions) - rest  # (F, V, 3)
    normal_stack = np.stack(normals)
    low, high = offsets.reshape(-1, 3).min(axis=0), offsets.reshape(-1, 3).max(axis=0)
    height = frames * rows

    def texture(values: F32) -> F32:
        """(F, V, 3) to the H x W x 3 layout, top row first."""
        padded = np.zeros((frames, rows * width, 3), dtype=np.float32)
        padded[:, :vertices] = values
        return padded.reshape(frames * rows, width, 3)

    folder.mkdir(parents=True, exist_ok=True)
    written: dict[str, dict[str, str]] = {"position": {}, "normal": {}}
    suffix = {"position": "pos", "normal": "nrm"}
    pos_tex, nrm_tex = texture(offsets), texture(normal_stack)
    for key, values in (("position", pos_tex), ("normal", nrm_tex)):
        path = folder / f"{stem}_{suffix[key]}.exr"
        _save_exr(values, path)
        written[key]["exr"] = path.name
    if png:
        span = np.where(high - low > 1e-12, high - low, 1.0)
        for key, values in (("position", (pos_tex - low) / span), ("normal", nrm_tex * 0.5 + 0.5)):
            path = folder / f"{stem}_{suffix[key]}.png"
            _ = write_png(path, values[::-1], bit_depth=16)
            written[key]["png"] = path.name

    mesh = made.data
    assert isinstance(mesh, bpy.types.Mesh)
    uv_layer = mesh.uv_layers.get(_UV_MAP) or mesh.uv_layers.new(name=_UV_MAP)
    assert uv_layer is not None
    loops = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    uv = np.stack([(loops % width + 0.5) / width, 1.0 - (loops // width + 0.5) / height], axis=1)
    uv_layer.data.foreach_set("uv", uv.astype(np.float32).ravel())

    fps = scene.render.fps / scene.render.fps_base
    manifest: dict[str, Any] = {
        "version": 1, "mode": mode, "object": made.name, "source": obj.name, "vertex_count": vertices,
        "frame_count": frames, "frame_start": frame_start, "frame_end": frame_end, "fps": fps,
        "width": width, "height": height, "rows_per_frame": rows, "uv_map": _UV_MAP, "space": "object",
        "bounds_min": [float(v) for v in low], "bounds_max": [float(v) for v in high],
        "position": written["position"], "normal": written["normal"],
    }
    path = folder / f"{stem}_vat.json"
    _ = path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    made["agent_vat"] = str(path)
    manifest["manifest"] = str(path)
    return manifest


def decode_vat(manifest: str | Path | dict[str, Any], *, rest: npt.ArrayLike | None = None,
               source: str = "exr") -> F64:
    """
    Read a VAT back: each frame's object-space vertex positions, (frames, vertices, 3), as an
    engine's shader would compute them.

    :param manifest: The ``_vat.json`` path, or the dict ``export_vat`` returned.
    :param rest: The mesh's vertex positions, (vertices, 3) (default: those of the object the
        manifest names, if it is in this file).
    :param source: ``exr`` or ``png`` (if it was written).
    """
    if isinstance(manifest, (str, Path)):
        path = Path(bpy.path.abspath(str(manifest)))
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = dict(manifest)
        if "manifest" not in data:
            raise ValueError("pass the manifest's path, or the dict export_vat returned (it names its file)")
        path = Path(data["manifest"])
    if source not in data["position"]:
        raise ValueError(f"no {source!r} textures in this VAT (it has {', '.join(data['position'])})")
    vertices, frames = int(data["vertex_count"]), int(data["frame_count"])
    width, rows = int(data["width"]), int(data["rows_per_frame"])
    if rest is None:
        mesh = _mesh_data(bpy.data.objects.get(data["object"]))
        if mesh is None:
            raise ValueError(f"the VAT mesh {data['object']!r} is not in this file; pass rest=")
        co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        rest_co = co.reshape(-1, 3)
    else:
        rest_co = np.asarray(rest, dtype=np.float64)
    if rest_co.shape != (vertices, 3):
        raise ValueError(f"rest must be ({vertices}, 3), not {rest_co.shape}")
    pixels = _load_pixels(path.parent / data["position"][source])[:, :, :3].astype(np.float64)
    if pixels.shape[:2] != (frames * rows, width):
        raise ValueError(f"the position texture is {pixels.shape[1]} x {pixels.shape[0]}, "
                         f"not {width} x {frames * rows}")
    if source == "png":
        low, high = np.array(data["bounds_min"]), np.array(data["bounds_max"])
        pixels = low + pixels * np.where(high - low > 1e-12, high - low, 1.0)
    offsets = pixels.reshape(frames, rows * width, 3)[:, :vertices]
    return rest_co[None] + offsets


# --------------------------------------------------------------------------------------------
# Flipbooks


@contextmanager
def _restored(*pairs: tuple[Any, str]) -> Generator[None]:
    """Puts each ``(owner, attribute)`` back as it was afterwards."""
    saved = [(owner, attribute, getattr(owner, attribute)) for owner, attribute in pairs]
    try:
        yield
    finally:
        for owner, attribute, value in reversed(saved):
            try:
                setattr(owner, attribute, value)
            except (AttributeError, TypeError, ValueError):
                pass  # a setting the render could not change either (e.g. a read-only enum value)


def _render_png(scene: bpy.types.Scene, path: Path) -> F32:
    scene.render.filepath = str(path)
    with bpy.context.temp_override(scene=scene):
        _ = bpy.ops.render.render(write_still=True, scene=scene.name)
    return _load_pixels(path)


def _frames_for(frame_start: int, frame_end: int, cells: int) -> list[int]:
    count = frame_end - frame_start + 1
    if count < cells:
        raise ValueError(f"{count} frames cannot fill {cells} cells; use fewer columns or rows")
    if cells == 1:
        return [frame_start]
    return [frame_start + round(k * (count - 1) / (cells - 1)) for k in range(cells)]


def _framing_camera(scene: bpy.types.Scene, obj: bpy.types.Object, frames: Sequence[int]) -> None:
    """An orthographic front camera holding ``obj`` at every one of ``frames``, plus light."""
    low = np.full(3, np.inf)
    high = np.full(3, -np.inf)
    for frame in frames:
        scene.frame_set(frame)
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            depsgraph = bpy.context.evaluated_depsgraph_get()  # made for this scene on first use
        evaluated = obj.evaluated_get(depsgraph)
        corners = np.array([evaluated.matrix_world @ Vector(c) for c in evaluated.bound_box], dtype=np.float64)
        low, high = np.minimum(low, corners.min(axis=0)), np.maximum(high, corners.max(axis=0))
    centre = (low + high) * 0.5
    extent = float(max(high[0] - low[0], high[2] - low[2], 1e-4)) * 1.1
    depth = float(high[1] - low[1]) + extent
    camera_data = bpy.data.cameras.new(_TEMP)
    camera_data.type = 'ORTHO'
    camera_data.ortho_scale = extent
    camera_data.clip_start = 1e-3 * depth
    camera_data.clip_end = 4.0 * depth
    camera = bpy.data.objects.new(_TEMP, camera_data)
    camera.matrix_world = Matrix.LocRotScale((float(centre[0]), float(low[1] - depth), float(centre[2])),
                                             Vector((0.0, 1.0, 0.0)).to_track_quat('-Z', 'Y'), None)
    scene.collection.objects.link(camera)
    scene.camera = camera
    sun_data = bpy.data.lights.new(_TEMP, 'SUN')
    assert isinstance(sun_data, bpy.types.SunLight)
    sun_data.energy = 3.0
    sun = bpy.data.objects.new(_TEMP, sun_data)
    sun.rotation_euler = (math.radians(50.0), math.radians(10.0), math.radians(-30.0))
    scene.collection.objects.link(sun)
    world = bpy.data.worlds.new(_TEMP)
    world.color = (0.4, 0.4, 0.4)
    scene.world = world


@returns("path", "size", "columns", "rows", "cell", "frames", "coverage", "manifest")
def render_flipbook(target: bpy.types.Scene | bpy.types.Object, *, frame_start: int, frame_end: int, columns: int,
                    rows: int, cell: int = 256, out_path: str | Path, engine: str = "CYCLES", samples: int = 16,
                    transparent: bool = True) -> dict[str, Any]:
    """
    Render ``columns * rows`` frames spread evenly from ``frame_start`` to ``frame_end`` into
    one sprite sheet: a PNG (8-bit RGBA, display colours), cells left to right, top to bottom.

    :param target: A scene (rendered through its camera, its settings restored afterwards) or an
        object (rendered alone, front view, framed to hold it at every frame, lit by a sun and a
        grey sky).
    :param cell: Pixels a side of each frame.
    :param out_path: The PNG (``//`` is the blend file's folder).
    :param engine: A render engine identifier (``CYCLES``, ``BLENDER_EEVEE``, ``BLENDER_WORKBENCH``).
    :param samples: Render samples (Cycles and EEVEE).
    :param transparent: Transparent background.
    :return: ``path``, ``size`` [width, height], ``columns``, ``rows``, ``cell``, ``frames`` (one per
        cell, in order), ``coverage`` (each cell's share of pixels with alpha over a half) and
        ``manifest``: ``<sheet>.flipbook.json`` beside the sheet, for an engine's sprite
        (``AGENT_FLIPBOOK``: ``image`` (the sheet's file name), these values, the frame rate
        ``fps`` and ``seconds``, the frame range's length, from ``frame_start`` to past
        ``frame_end``), which ``tools/agent/unreal/fx.py`` builds a Niagara system from.
    """
    columns = _count("columns", columns, 1, 64)
    rows = _count("rows", rows, 1, 64)
    cell = _count("cell", cell, 8, 4096)
    samples = _count("samples", samples, 1, 4096)
    if columns * cell > _MAX_ATLAS or rows * cell > _MAX_ATLAS:
        raise ValueError(f"a {columns} x {rows} sheet of {cell} px cells is over {_MAX_ATLAS} px a side")
    frame_start, frame_end = _check_frames(frame_start, frame_end)
    frames = _frames_for(frame_start, frame_end, columns * rows)
    out = Path(bpy.path.abspath(str(out_path)))
    if out.suffix.lower() != ".png":
        raise ValueError(f"out_path must name a .png file, not {out.name!r}")
    given = cast(object, target)  # typed loosely: MCP callers send anything
    if isinstance(given, bpy.types.Object):
        obj = given
        if obj.mode == 'EDIT':
            raise ValueError(f"{obj.name!r} is in Edit Mode; leave it first")
        given_scene = None
    elif isinstance(given, bpy.types.Scene):
        given_scene, obj = given, None
        if given_scene.camera is None:
            raise ValueError(f"scene {given_scene.name!r} has no camera to render through")
    else:
        raise TypeError(f"target must be a scene or an object, not {type(given).__name__}")

    collections = (bpy.data.objects, bpy.data.cameras, bpy.data.lights, bpy.data.worlds, bpy.data.images)
    existing = {block.as_pointer() for blocks in collections for block in blocks}
    atlas = np.zeros((rows * cell, columns * cell, 4), dtype=np.float32)
    coverage: list[float] = []
    scene = given_scene if given_scene is not None else bpy.data.scenes.new(_TEMP)
    owned = given_scene is None
    current, subframe = scene.frame_current, scene.frame_subframe
    try:
        render = scene.render
        output = render.image_settings
        cycles = scene.cycles  # pyright: ignore[reportAttributeAccessIssue]
        eevee = scene.eevee
        assert eevee is not None
        with _restored((render, "engine"), (render, "resolution_x"), (render, "resolution_y"),
                       (render, "resolution_percentage"), (render, "film_transparent"), (render, "filepath"),
                       # Restored last to first: the format first, then the depth and mode it allows.
                       (output, "color_mode"), (output, "color_depth"), (output, "file_format"),
                       # Set back, it frees the data kept between frames, which removing a scene does not.
                       (render, "use_persistent_data"),
                       (cycles, "device"), (cycles, "samples"), (cycles, "use_denoising"), (eevee, "taa_render_samples")):
            if obj is not None:
                scene.collection.objects.link(obj)
                _framing_camera(scene, obj, frames)
            try:
                render.engine = engine  # pyright: ignore[reportAttributeAccessIssue]
            except TypeError as error:
                raise ValueError(f"unknown render engine {engine!r}: {error}") from None
            render.resolution_x = render.resolution_y = cell
            render.resolution_percentage = 100
            render.film_transparent = transparent
            output.file_format = 'PNG'
            output.color_mode = 'RGBA'
            output.color_depth = '8'
            render.use_persistent_data = True
            if engine == "CYCLES":
                cycles.device = device_for("AUTO")
            cycles.samples = samples
            cycles.use_denoising = False
            eevee.taa_render_samples = samples
            with tempfile.TemporaryDirectory() as tmp:
                for k, frame in enumerate(frames):
                    scene.frame_set(frame)
                    pixels = _render_png(scene, Path(tmp, f"frame_{k}.png"))
                    if pixels.shape[:2] != (cell, cell):
                        raise RuntimeError(f"the render came out {pixels.shape[1]} x {pixels.shape[0]}, "
                                           f"not {cell} x {cell}")
                    x, y = k % columns, k // columns
                    atlas[y * cell:(y + 1) * cell, x * cell:(x + 1) * cell] = pixels
                    coverage.append(float((pixels[..., 3] > 0.5).mean()))
    finally:
        scene.frame_set(current, subframe=subframe)
        if owned:
            if obj is not None and obj.name in scene.collection.objects:
                scene.collection.objects.unlink(obj)
            bpy.data.scenes.remove(scene)
        # What this made: the camera, sun and sky of an object's render, and the render's own
        # result image (holding the last frame).
        for blocks in collections:
            for block in [b for b in blocks if b.as_pointer() not in existing]:
                if block.name.startswith(_TEMP) or (isinstance(block, bpy.types.Image) and block.type == 'RENDER_RESULT'):
                    blocks.remove(block)  # pyright: ignore[reportArgumentType] (each collection removes its own type)

    _ = write_png(out, atlas[::-1], bit_depth=8)
    source = given_scene if given_scene is not None else bpy.context.scene
    fps = source.render.fps / source.render.fps_base
    manifest = out.with_name(f"{out.stem}.flipbook.json")
    _ = manifest.write_text(json.dumps(
        {"format": _FLIPBOOK, "version": 1, "image": out.name, "size": [columns * cell, rows * cell],
         "columns": columns, "rows": rows, "cell": cell, "frames": frames, "fps": fps,
         "seconds": (frame_end - frame_start + 1) / fps, "coverage": coverage}, indent=1), encoding="utf-8")
    return {"path": str(out), "size": [columns * cell, rows * cell], "columns": columns, "rows": rows,
            "cell": cell, "frames": frames, "coverage": coverage, "manifest": str(manifest)}
