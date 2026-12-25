# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Renders with the real materials, as fast as this computer makes them: the GPU when there is one,
adaptive sampling and denoising at three qualities, and the scene kept loaded between frames.

``beauty`` renders objects under studio lights from several views on one sheet (``agent.snapshot``
draws geometry only: no materials, textures or lights). ``still`` renders a scene's own camera and
``frames`` its animation, picking up where an earlier run stopped. Each puts the settings it
changes back afterwards. ``settings`` does the same around your own render calls::

    with agent.render.settings(scene, "DRAFT"):
        bpy.ops.render.render(write_still=True, scene=scene.name)
"""

from __future__ import annotations

import math
import tempfile
import time
from collections.abc import Generator, Iterable, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from ._cycles import BACKENDS, backend_devices, device_for, enabled, preferences
from ._cycles import use_gpu as _use_gpu
from ._numbers import number, shown, whole
from ._result import returns
from .image import grid, read, write
from .job import _resolve, progress  # pyright: ignore[reportPrivateUsage]
from .snapshot import TURNTABLES, bounds, resolve_views, view_vectors

__all__ = (
    "QUALITIES",
    "Quality",
    "beauty",
    "devices",
    "frames",
    "settings",
    "still",
    "use_gpu",
)

_TEMP = "AgentRender"
_EEVEE = "BLENDER_EEVEE"
_ENGINES = ("AUTO", "CYCLES", _EEVEE)
_MOST_SIZE = 16384
_MOST_SHEET_PIXELS = 64_000_000


class Quality(NamedTuple):
    """
    What a quality sets. Cycles stops sampling a pixel once its noise is under ``threshold``
    (``samples`` is the most it takes), then denoises; None leaves the scene's value.
    """

    samples: int
    threshold: float
    denoiser: str
    prefilter: str
    bounces: int | None
    eevee_samples: int


#: The qualities by name: PREVIEW to check a setup, DRAFT to judge an asset, FINAL to ship.
QUALITIES: dict[str, Quality] = {
    "PREVIEW": Quality(24, 0.1, "FAST", "FAST", 4, 8),
    "DRAFT": Quality(128, 0.04, "BALANCED", "FAST", 8, 24),
    "FINAL": Quality(1024, 0.01, "HIGH", "ACCURATE", None, 128),
}


def use_gpu(backend: str | None = None) -> str:
    """
    Let Cycles use this computer's GPUs for this session: the fastest backend with a GPU and render
    kernels in this build, or ``backend`` (one of OPTIX, CUDA, HIP, METAL, ONEAPI; it may have to
    compile its kernels at the first render). ``device="AUTO"`` calls it when the preferences name
    no backend; ``BLENDER_AGENT_GPU=0`` in the environment keeps AUTO on the CPU.

    :return: The backend now in use, or ``"NONE"`` when there is none (nothing changed).
    :raises ValueError: For an unknown backend.
    """
    return _use_gpu(backend)


@returns("backend", "gpus", "usable", "threads", nested={"gpus": ("name", "backend", "used")})
def devices() -> dict[str, Any]:
    """
    What Cycles can render on: ``backend`` in use now (``"NONE"``: the CPU), every GPU a backend of
    this build lists, whether each is ``used``, whether AUTO would find one ``usable``, and the
    CPU's ``threads``.
    """
    backend = enabled()
    prefs = preferences()
    known = {item[0] for item in prefs.get_device_types(bpy.context)} if prefs is not None else set[str]()
    gpus = [{"name": entry.name, "backend": name, "used": bool(name == backend and entry.use)}
            for name in BACKENDS if name in known for entry in backend_devices(name)]
    return {"backend": backend, "gpus": gpus, "usable": backend != "NONE" or bool(gpus),
            "threads": bpy.context.scene.render.threads}


def _scene(scene: bpy.types.Scene | None) -> bpy.types.Scene:
    if scene is None:
        return bpy.context.scene
    if not isinstance(scene, bpy.types.Scene):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"scene must be a scene, not {shown(scene)}")  # pyright: ignore[reportUnreachable]
    return scene


def _quality(value: object) -> Quality:
    if not isinstance(value, str) or value not in QUALITIES:
        raise ValueError(f"quality must be one of {', '.join(QUALITIES)}, not {shown(value)}")
    return QUALITIES[value]


def _engine(scene: bpy.types.Scene, engine: object) -> str:
    if engine not in _ENGINES:
        raise ValueError(f"engine must be one of {', '.join(_ENGINES)}, not {shown(engine)}")
    if engine != "AUTO":
        return str(engine)
    return scene.render.engine if scene.render.engine in _ENGINES else _EEVEE


@contextmanager
def _restored(changes: Sequence[tuple[Any, str, Any]]) -> Generator[None]:
    """Sets ``(owner, attribute, value)`` in order, and puts the old values back, last first."""
    saved: list[tuple[Any, str, Any]] = []
    try:
        for owner, attribute, value in changes:
            saved.append((owner, attribute, getattr(owner, attribute)))
            setattr(owner, attribute, value)
        yield
    finally:
        for owner, attribute, value in reversed(saved):
            setattr(owner, attribute, value)


@contextmanager
def settings(scene: bpy.types.Scene | None = None, quality: str = "DRAFT", *, engine: str = "AUTO",
             device: str = "AUTO", samples: int | None = None, time_limit: float = 0.0,
             texture_cache: bool = False) -> Generator[dict[str, Any]]:
    """
    ``scene`` set up to render fast at ``quality`` inside the ``with`` block, and as it was after.
    The scene's data stays loaded between renders in the block (persistent data), so views and
    frames after the first skip rebuilding what did not move.

    :param scene: Default: the current scene.
    :param quality: One of ``QUALITIES``.
    :param engine: ``CYCLES``, ``BLENDER_EEVEE``, or ``AUTO``: the scene's own (EEVEE when that is
        neither).
    :param device: For Cycles: ``AUTO`` and ``GPU`` render on the GPU when there is one (see
        ``use_gpu``), else on the CPU.
    :param samples: The most samples per pixel, instead of the quality's.
    :param time_limit: Seconds per frame after which Cycles stops sampling (0: none).
    :param texture_cache: Cycles loads only the texture tiles and resolutions a view needs, from
        ``.tx`` files it makes once beside the textures' cache folder: far less memory for scenes
        with many or large textures, a little slower otherwise.
    :return: (as the ``with`` target) ``{"engine", "device", "samples"}`` in use.
    :raises ValueError: For an unknown quality, engine or device, or a bad number.
    """
    scene = _scene(scene)
    preset = _quality(quality)
    chosen = _engine(scene, engine)
    device_used = device_for(device)  # Checks ``device`` for EEVEE too.
    limit = number(time_limit, "time_limit", low=0.0)
    count = whole(samples, "samples", low=1, high=1 << 24) if samples is not None else (
        preset.samples if chosen == "CYCLES" else preset.eevee_samples)
    render = scene.render
    changes: list[tuple[Any, str, Any]] = [(render, "engine", chosen), (render, "use_persistent_data", True)]
    if chosen == "CYCLES":
        cycles = cast(Any, scene).cycles
        changes += [(cycles, "device", device_used), (cycles, "samples", count), (cycles, "time_limit", limit),
                    (cycles, "use_adaptive_sampling", True), (cycles, "adaptive_threshold", preset.threshold),
                    (cycles, "adaptive_min_samples", 0)]
        if cycles.bl_rna.properties["denoiser"].enum_items or cycles.denoiser:  # Built with a denoiser.
            changes += [(cycles, "use_denoising", True), (cycles, "denoising_quality", preset.denoiser),
                        (cycles, "denoising_prefilter", preset.prefilter),
                        (cycles, "denoising_use_gpu", device_used == "GPU")]
        if preset.bounces is not None:
            changes += [(cycles, name, min(getattr(cycles, name), preset.bounces))
                        for name in ("max_bounces", "diffuse_bounces", "glossy_bounces", "transmission_bounces")]
        if texture_cache:
            changes += [(render, "use_texture_cache", True), (render, "use_auto_generate_texture_cache", True)]
    else:
        changes.append((scene.eevee, "taa_render_samples", count))
    with _restored(changes):
        yield {"engine": chosen, "device": device_used if chosen == "CYCLES" else "GPU", "samples": count}


def _output(render: Any, path: str, *, transparent: bool) -> list[tuple[Any, str, Any]]:
    """What makes ``render`` write an 8-bit PNG at exactly ``path``."""
    output = render.image_settings
    return [(render, "filepath", path), (render, "use_file_extension", False), (render, "film_transparent", transparent),
            (render, "resolution_percentage", 100),
            # Set first to last, restored last to first: the format comes back before what it allows.
            (output, "file_format", 'PNG'), (output, "color_mode", 'RGBA' if transparent else 'RGB'),
            (output, "color_depth", '8')]


def _render(scene: bpy.types.Scene, path: Path) -> None:
    result = bpy.ops.render.render(write_still=True, scene=scene.name)
    if 'FINISHED' not in result or not path.is_file():
        raise RuntimeError(f"the render did not finish ({', '.join(sorted(result))})")


def _path(value: object, arg: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value):
        raise TypeError(f"{arg} must be a path, not {shown(value)}")
    return Path(bpy.path.abspath(str(value))).absolute()


def _resolution(render: Any, size: object) -> tuple[int, int]:
    """The scene's resolution, or scaled so its longer side is ``size``."""
    x, y = render.resolution_x, render.resolution_y
    scale = render.resolution_percentage / 100.0
    if size is not None:
        scale = whole(size, "size", low=8, high=_MOST_SIZE) / max(x, y)
    return max(8, round(x * scale)), max(8, round(y * scale))


def _camera(scene: bpy.types.Scene, camera: object) -> bpy.types.Object:
    found = bpy.data.objects.get(camera) if isinstance(camera, str) else (scene.camera if camera is None else camera)
    if not isinstance(found, bpy.types.Object) or found.type != 'CAMERA':
        raise ValueError(f"scene {scene.name!r} has no camera; add one, or use beauty() for objects" if camera is None
                         else f"camera must be a camera object, not {shown(camera)}")
    return found


@returns("path", "size", "engine", "device", "samples", "seconds")
def still(filepath: str | Path, *, scene: bpy.types.Scene | None = None, camera: bpy.types.Object | str | None = None,
          quality: str = "DRAFT", engine: str = "AUTO", device: str = "AUTO", size: int | None = None,
          samples: int | None = None, time_limit: float = 0.0, transparent: bool = False,
          texture_cache: bool = False) -> dict[str, Any]:
    """
    Render the scene's current frame from its camera to a PNG.

    :param camera: Default: the scene's camera.
    :param size: The picture's longer side in pixels (the scene's proportions kept); default: the
        scene's resolution.
    :param transparent: See-through where there is only the world.
    :return: ``{"path", "size": [width, height], "engine", "device", "samples", "seconds"}``.
    :raises ValueError: For no camera, or a bad argument (the others are ``settings``'s).
    :raises RuntimeError: When the engine cannot render here.
    """
    scene = _scene(scene)
    path = _path(filepath, "filepath")
    render = scene.render
    width, height = _resolution(render, size)
    view_from = _camera(scene, camera)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with settings(scene, quality, engine=engine, device=device, samples=samples, time_limit=time_limit,
                  texture_cache=texture_cache) as used, \
            _restored([(scene, "camera", view_from), *_output(render, str(path), transparent=transparent),
                       (render, "resolution_x", width), (render, "resolution_y", height)]):
        _render(scene, path)
    return {"path": str(path), "size": [width, height], **used, "seconds": round(time.perf_counter() - start, 3)}


@returns("paths", "rendered", "skipped", "engine", "device", "samples", "seconds")
def frames(out_dir: str | Path, *, scene: bpy.types.Scene | None = None, camera: bpy.types.Object | str | None = None,
           start: int | None = None, end: int | None = None, step: int = 1, quality: str = "DRAFT",
           engine: str = "AUTO", device: str = "AUTO", size: int | None = None, samples: int | None = None,
           time_limit: float = 0.0, transparent: bool = False, texture_cache: bool = False,
           overwrite: bool = False) -> dict[str, Any]:
    """
    Render an animation to numbered PNGs, ``out_dir/0001.png`` and on. The scene stays loaded
    between frames, and frames already there are skipped, so a run that was stopped goes on where
    it was. In a job (``agent_job_start``) it reports its progress.

    :param start: Default: the scene's first frame; ``end``: its last.
    :param overwrite: Render frames whose file is there too.
    :return: ``{"paths", "rendered", "skipped", "engine", "device", "samples", "seconds"}``: every
        frame's file in order, and how many were rendered and skipped now.
    :raises ValueError: For no camera, an empty range, or a bad argument (the others are ``still``'s).
    :raises RuntimeError: When the engine cannot render here.
    """
    scene = _scene(scene)
    folder = _path(out_dir, "out_dir")
    render = scene.render
    first = scene.frame_start if start is None else whole(start, "start", low=-1048574, high=1048574)
    last = scene.frame_end if end is None else whole(end, "end", low=-1048574, high=1048574)
    numbers = list(range(first, last + 1, whole(step, "step", low=1)))
    if not numbers:
        raise ValueError(f"no frames from {first} to {last}")
    width, height = _resolution(render, size)
    view_from = _camera(scene, camera)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{n:04d}.png" for n in numbers]
    todo = [(n, path) for n, path in zip(numbers, paths, strict=True) if overwrite or not path.is_file()]
    current, subframe = scene.frame_current, scene.frame_subframe
    begin = time.perf_counter()
    with settings(scene, quality, engine=engine, device=device, samples=samples,  # noqa: SIM117
                  time_limit=time_limit, texture_cache=texture_cache) as used:
        with _restored([(scene, "camera", view_from), *_output(render, "", transparent=transparent),
                        (render, "resolution_x", width), (render, "resolution_y", height)]):
            try:
                for k, (n, path) in enumerate(todo):
                    progress(k / len(todo), f"frame {n} ({k + 1} of {len(todo)})")
                    # Written under another name first: a run stopped half-way leaves no broken frame to skip.
                    part = path.with_suffix(".part")
                    render.filepath = str(part)
                    scene.frame_set(n)
                    _render(scene, part)
                    _ = part.replace(path)
            finally:
                scene.frame_set(current, subframe=subframe)
    return {"paths": [str(path) for path in paths], "rendered": len(todo), "skipped": len(paths) - len(todo), **used,
            "seconds": round(time.perf_counter() - begin, 3)}


def _studio_world() -> bpy.types.World:
    """
    A soft grey sky, brighter overhead with a bright band above the horizon, so metal and glossy
    materials have something to reflect. The same all round: turning the view does not change it.
    """
    world = bpy.data.worlds.new(_TEMP)
    tree = world.node_tree
    assert tree is not None
    nodes, links = tree.nodes, tree.links
    background = next(node for node in nodes if node.type == 'BACKGROUND')
    coordinates = nodes.new("ShaderNodeTexCoord")
    separate = nodes.new("ShaderNodeSeparateXYZ")
    remap = nodes.new("ShaderNodeMapRange")
    ramp = nodes.new("ShaderNodeValToRGB")
    cast(Any, remap.inputs["From Min"]).default_value = -1.0
    elements = cast(Any, ramp).color_ramp.elements
    stops = ((0.0, 0.05), (0.49, 0.10), (0.53, 0.55), (0.66, 0.80), (0.72, 0.28), (1.0, 0.65))
    for k, (position, value) in enumerate(stops):
        element = elements[k] if k < len(elements) else elements.new(position)
        element.position = position
        element.color = (value, value, value, 1.0)
    links.new(coordinates.outputs["Generated"], separate.inputs["Vector"])
    links.new(separate.outputs["Z"], remap.inputs["Value"])
    links.new(remap.outputs["Result"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], background.inputs["Color"])
    cast(Any, background.inputs["Strength"]).default_value = 0.6
    return world


#: The studio's suns: (azimuth and elevation from the camera, in degrees; strength; softness; colour).
_SUNS = (
    (-40.0, 45.0, 3.2, 20.0, (1.0, 0.98, 0.95)),   # key
    (55.0, 15.0, 0.9, 60.0, (0.92, 0.96, 1.0)),    # fill
    (165.0, 35.0, 2.4, 15.0, (1.0, 1.0, 1.0)),     # rim
)


def _studio(scene: bpy.types.Scene) -> list[bpy.types.Object]:
    suns: list[bpy.types.Object] = []
    for _azimuth, _elevation, strength, angle, color in _SUNS:
        data = bpy.data.lights.new(_TEMP, 'SUN')
        assert isinstance(data, bpy.types.SunLight)
        data.energy, data.angle, data.color = strength, math.radians(angle), color
        sun = bpy.data.objects.new(_TEMP, data)
        sun.rotation_mode = 'QUATERNION'
        scene.collection.objects.link(sun)
        suns.append(sun)
    return suns


def _aim_studio(suns: Sequence[bpy.types.Object], direction: Vector) -> None:
    """Turn the suns with the camera, as an object on a turntable sees them."""
    level = math.hypot(direction.x, direction.y)
    front = math.atan2(direction.x, -direction.y) if level > 1e-6 else 0.0
    for sun, (azimuth, elevation, _strength, _angle, _color) in zip(suns, _SUNS, strict=True):
        around, up = front + math.radians(azimuth), math.radians(elevation)
        toward = Vector((math.sin(around) * math.cos(up), -math.cos(around) * math.cos(up), math.sin(up)))
        sun.rotation_quaternion = toward.to_track_quat('Z', 'Y')


def _place(camera: bpy.types.Object, view: str, centre: Vector, radius: float, lens: float | None) -> None:
    """The camera on ``view``, framing the sphere the objects are in."""
    data = camera.data
    assert isinstance(data, bpy.types.Camera)
    direction, up = view_vectors(view)
    if lens is None:
        data.type, data.ortho_scale = 'ORTHO', radius * 2.0
        distance = radius * 3.0
    else:
        data.type, data.lens, data.sensor_fit = 'PERSP', lens, 'HORIZONTAL'
        distance = radius / math.sin(math.atan2(data.sensor_width * 0.5, lens))
    # From close by: a floor reaches to under the camera.
    data.clip_start, data.clip_end = distance * 0.01, distance + radius * 50.0
    back = np.array(direction.normalized().to_tuple())
    right = np.cross(up.to_tuple(), back)
    right /= np.linalg.norm(right)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((right, np.cross(back, right), back))
    matrix[:3, 3] = centre.to_tuple() + back * distance
    camera.matrix_world = Matrix(matrix.tolist())


def _floor(low: Sequence[float], centre: Vector, radius: float) -> tuple[bpy.types.Object, bpy.types.Material]:
    half = radius * 40.0
    mesh = bpy.data.meshes.new(_TEMP)
    mesh.from_pydata([(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)], [], [(0, 1, 2, 3)])
    material = bpy.data.materials.new(_TEMP)
    tree = material.node_tree
    assert tree is not None
    shader = next(node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED')
    cast(Any, shader.inputs["Base Color"]).default_value = (0.35, 0.35, 0.35, 1.0)
    cast(Any, shader.inputs["Roughness"]).default_value = 0.7
    mesh.materials.append(material)
    floor = bpy.data.objects.new(_TEMP, mesh)
    floor.location = (centre.x, centre.y, low[2])
    return floor, material


@returns("path", "size", "views", "engine", "device", "samples", "seconds", "view_seconds")
def beauty(objects: Iterable[bpy.types.Object | str] | bpy.types.Object | str, filepath: str | Path, *,
           views: str | Sequence[str] = ("three_quarter",), size: int = 512, columns: int | None = None,
           quality: str = "DRAFT", engine: str = "AUTO", device: str = "AUTO", samples: int | None = None,
           lighting: str = "STUDIO", lens: float | None = 85.0, floor: bool = False, transparent: bool = False,
           labels: bool = True, texture_cache: bool = False) -> dict[str, Any]:
    """
    Render objects with their real materials from several views on one sheet, through a temporary
    scene that is removed afterwards. Modifiers, poses and shape keys show as they are now.

    :param views: ``agent.snapshot`` views (``"front"``, ``"az30el15"``) and turntable presets.
    :param size: Each view's width and height in pixels.
    :param columns: Views per row; default: all in one row up to four, else rows of up to four.
    :param lighting: ``STUDIO``: a key, fill and rim light that turn with the camera, under a soft
        grey sky. ``SCENE``: the current scene's own lights and world.
    :param lens: The camera's focal length in millimetres; None: no perspective, framed as
        ``agent.snapshot`` frames its views.
    :param floor: Stand the objects on a large grey floor, which catches their shadow.
    :param transparent: See-through round the objects.
    :param labels: Name each view above it (only on a sheet of several).
    :return: ``{"path", "size": [width, height], "views", "engine", "device", "samples",
        "seconds", "view_seconds"}``: ``engine`` is CYCLES when EEVEE had to be replaced, because
        there is no GPU to draw with here.
    :raises ValueError: For an unknown object, view or lighting, no geometry, or a sheet over 64
        megapixels (the others are ``settings``'s).
    :raises RuntimeError: When the engine cannot render here.
    """
    given = [objects] if isinstance(objects, (str, bpy.types.Object)) else list(objects)
    resolved = [_resolve(item) for item in given]
    names = resolve_views([views] if isinstance(views, str) and views not in TURNTABLES else views)
    if not names:
        raise ValueError("views is empty; give at least one view")
    side = whole(size, "size", low=16, high=_MOST_SIZE)
    across = min(len(names), 4) if columns is None else whole(columns, "columns", low=1)
    if side * side * len(names) > _MOST_SHEET_PIXELS:
        raise ValueError(f"{len(names)} views at {side} px exceed {_MOST_SHEET_PIXELS} pixels; lower size or views")
    if lighting not in ("STUDIO", "SCENE"):
        raise ValueError(f"lighting must be 'STUDIO' or 'SCENE', not {shown(lighting)}")
    if lens is not None:
        lens = number(lens, "lens", low=1.0, high=5000.0)
    _ = _quality(quality)  # Checked before anything is made.
    path = _path(filepath, "filepath")
    source = bpy.context.scene
    chosen = _engine(source, engine)
    low, high = bounds(resolved)
    centre = (Vector(low) + Vector(high)) * 0.5
    radius = max((Vector(high) - Vector(low)).length * 0.5, 1e-6)

    # Objects can hide themselves from renders; asked for by name, they are to be seen.
    hidden = [obj for obj in resolved if obj.hide_render]
    made: list[tuple[Any, Any]] = []  # (collection, data-block), removed last first.
    images = {found.as_pointer() for found in bpy.data.images}
    scene = bpy.data.scenes.new(_TEMP)
    start = time.perf_counter()
    try:
        for obj in dict.fromkeys(resolved):  # each once
            obj.hide_render = False
            scene.collection.objects.link(obj)
        data = bpy.data.cameras.new(_TEMP)
        made.append((bpy.data.cameras, data))
        camera = bpy.data.objects.new(_TEMP, data)
        made.append((bpy.data.objects, camera))
        scene.collection.objects.link(camera)
        scene.camera = camera
        suns: list[bpy.types.Object] = []
        if lighting == "STUDIO":
            scene.world = _studio_world()
            made.append((bpy.data.worlds, scene.world))
            suns = _studio(scene)
            for sun in suns:
                made += [(bpy.data.lights, sun.data), (bpy.data.objects, sun)]
        else:
            scene.world = source.world
            for light in source.objects:
                if light.type in {'LIGHT', 'LIGHT_PROBE'} and light.name not in scene.collection.objects:
                    scene.collection.objects.link(light)
        if floor:
            ground, material = _floor(low, centre, radius)
            made += [(bpy.data.materials, material), (bpy.data.meshes, ground.data), (bpy.data.objects, ground)]
            scene.collection.objects.link(ground)
        for attribute in ("view_transform", "look", "exposure", "gamma"):
            setattr(scene.view_settings, attribute, getattr(source.view_settings, attribute))
        scene.render.fps, scene.render.fps_base = source.render.fps, source.render.fps_base
        scene.frame_set(source.frame_current, subframe=source.frame_subframe)
        render = scene.render
        render.resolution_x = render.resolution_y = side
        cells: list[npt.NDArray[np.float32]] = []
        spent: list[float] = []

        def render_views(name: str) -> dict[str, Any]:
            with settings(scene, quality, engine=name, device=device, samples=samples,
                          texture_cache=texture_cache) as used, tempfile.TemporaryDirectory() as folder, \
                    _restored(_output(render, "", transparent=transparent)):
                for k, view in enumerate(names):
                    began = time.perf_counter()
                    progress(k / len(names), f"view {view} ({k + 1} of {len(names)})")
                    _place(camera, view, centre, radius, lens)
                    _aim_studio(suns, view_vectors(view)[0]) if suns else None
                    target = Path(folder, f"{k}.png")
                    render.filepath = str(target)
                    _render(scene, target)
                    cells.append(read(target, origin="TOP"))
                    spent.append(round(time.perf_counter() - began, 3))
                return used

        try:
            used = render_views(chosen)
        except RuntimeError:
            if engine != "AUTO" or chosen != _EEVEE or cells:
                raise
            used = render_views("CYCLES")  # No GPU context for EEVEE here.
    finally:
        # ``settings`` let go of the data Cycles kept between the views: removing the scene would not.
        bpy.data.scenes.remove(scene)
        for blocks, block in reversed(made):
            blocks.remove(block)
        for obj in hidden:
            obj.hide_render = True
        for found in [i for i in bpy.data.images if i.type == 'RENDER_RESULT' and i.as_pointer() not in images]:
            bpy.data.images.remove(found)
    sheet = cells[0] if len(cells) == 1 else grid(
        cells, columns=across, origin="TOP", labels=names if labels else None,
        background=(0.0, 0.0, 0.0, 0.0) if transparent else (0.1, 0.1, 0.1, 1.0))
    _ = write(path, sheet if transparent else sheet[..., :3], origin="TOP")
    return {"path": str(path), "size": [sheet.shape[1], sheet.shape[0]], "views": names, **used,
            "seconds": round(time.perf_counter() - start, 3), "view_seconds": spent}
