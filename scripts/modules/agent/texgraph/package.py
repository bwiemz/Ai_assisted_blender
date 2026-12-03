# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Texture graph outputs: PNG maps, a Blender material, and a package for game engines (the graph,
maps per preset, a MaterialX material with runtime sliders, and each engine's texture set).

Output names with a meaning: ``basecolor`` (RGB, sRGB-encoded), ``normal`` (RGB, OpenGL
tangent space), ``height``, ``roughness``, ``metallic``, ``ao``, ``opacity`` (grey, linear) and
``emissive`` (RGB, sRGB-encoded). Other names are written as data.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from .._result import returns
from ..schema import suggest
from ..texture import pack
from ..texture._png import staged_writes, write_png
from .graph import Image, evaluate

__all__ = ("ENGINES", "SLIDERS", "export_package", "to_material", "validate_materialx", "write_outputs")

COLOR_OUTPUTS = frozenset(("basecolor", "emissive"))

#: Material parameters an engine can change at run time, without re-evaluating the graph:
#: name to (MaterialX type, default, what it does).
SLIDERS: dict[str, tuple[str, tuple[float, ...], str]] = {
    "tint": ("color3", (1.0, 1.0, 1.0), "multiplies the base colour"),
    "roughness_scale": ("float", (1.0,), "multiplies roughness"),
    "roughness_offset": ("float", (0.0,), "is added to roughness after the scale"),
    "normal_strength": ("float", (1.0,), "scales the normal map's effect"),
    "height_scale": ("float", (0.02,), "displacement in scene units for height 1"),
    "tiling": ("vector2", (1.0, 1.0), "repeats of the texture across the UV square"),
}

# Engine texture sets: map name to (components to sources, components written as 1 - value,
# bit depth). Sources: an output or "<output>.<component>"; numbers are constants. Maps whose
# sources are all missing optional outputs are skipped.
_Layout = tuple[Mapping[str, str | float], tuple[str, ...], int]
_COLOR = {"R": "basecolor.R", "G": "basecolor.G", "B": "basecolor.B"}
_NORMAL = {"R": "normal.R", "G": "normal.G", "B": "normal.B"}
_EMISSIVE = {"R": "emissive.R", "G": "emissive.G", "B": "emissive.B"}
ENGINES: dict[str, dict[str, _Layout]] = {
    "UE5": {
        "BC": ({**_COLOR, "A": "opacity"}, (), 8),
        "N": (_NORMAL, ("G",), 8),  # DirectX: green down
        "ORM": ({"R": "ao", "G": "roughness", "B": "metallic"}, (), 8),
        "H": ({"R": "height"}, (), 16),
        "E": (_EMISSIVE, (), 8),
    },
    "UNITY": {
        "Albedo": ({**_COLOR, "A": "opacity"}, (), 8),
        "Normal": (_NORMAL, (), 8),
        # HDRP's mask map (URP reads metallic from R and smoothness from A): detail mask full.
        "MaskMap": ({"R": "metallic", "G": "ao", "B": 1.0, "A": "roughness"}, ("A",), 8),
        "Height": ({"R": "height"}, (), 16),
        "Emission": (_EMISSIVE, (), 8),
    },
    "GODOT": {
        "albedo": ({**_COLOR, "A": "opacity"}, (), 8),
        "normal": (_NORMAL, (), 8),
        "orm": ({"R": "ao", "G": "roughness", "B": "metallic"}, (), 8),
        "height": ({"R": "height"}, (), 16),
        "emission": (_EMISSIVE, (), 8),
    },
}
_OPTIONAL = frozenset(("opacity", "height", "emissive"))
_DEFAULTS: dict[str, float] = {"roughness": 0.5, "metallic": 0.0, "ao": 1.0}


def _as_array(value: npt.ArrayLike, name: str) -> Image:
    array = np.ascontiguousarray(value, dtype=np.float32)
    if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[2] not in (1, 2, 3, 4)):
        raise ValueError(f"{name!r} must be H x W or H x W x 1..4, not shape {array.shape}")
    return array


def _stem(name: str) -> str:
    stem = bpy.path.clean_name(name)
    if not name.strip() or not stem.strip("_"):
        raise ValueError(f"name must contain letters or digits, not {name!r}")
    return stem


# --------------------------------------------------------------------------------------------
# Maps


@returns(dynamic=True)
def write_outputs(results: Mapping[str, npt.ArrayLike], out_dir: str | Path, *, bit_depth: int = 16) -> dict[str, Path]:
    """
    Write each result as ``<out_dir>/<name>.png`` (all of them or none).

    :param results: Output name to image, as ``evaluate`` returns (0..1, bottom row first).
    :param bit_depth: 8 or 16 bits per component.
    :return: Output name to the path written.
    :raises ValueError: For a bad bit depth, image shape or name, or non-finite values.
    """
    folder = Path(bpy.path.abspath(str(out_dir)))
    with staged_writes() as stage:
        written: dict[str, Path] = {}
        for name, value in results.items():
            path = folder / f"{_stem(name)}.png"
            if path in written.values():
                raise ValueError(f"two outputs would both be written as {path.name}")
            _ = write_png(stage(path), _as_array(value, name), bit_depth=bit_depth)
            written[name] = path
    return written


@contextmanager
def _staging(folder: Path) -> Generator[Callable[[str], Path], None, None]:
    """Like ``staged_writes`` for a whole folder: files go to a hidden folder inside it (with their
    real names, for writers that check them) and move into place only if the block succeeds."""
    temporary = folder / f".texgraph-{uuid.uuid4().hex[:8]}.tmp"
    pending: dict[Path, Path] = {}

    def stage(relative: str) -> Path:
        path = temporary / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pending[folder / relative] = path
        return path

    try:
        yield stage
        for final, path in pending.items():
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, final)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


# --------------------------------------------------------------------------------------------
# Blender material


def _image(key: str, value: Image | str | Path, name: str) -> bpy.types.Image:
    if isinstance(value, (str, Path)):
        image = bpy.data.images.load(bpy.path.abspath(str(value)), check_existing=True)
    else:
        array = _as_array(value, key)
        height, width = array.shape[:2]
        rgba = np.ones((height, width, 4), dtype=np.float32)
        if array.ndim == 2 or array.shape[2] == 1:
            rgba[:, :, :3] = array.reshape(height, width, 1)
        else:
            rgba[:, :, : min(array.shape[2], 4)] = array[:, :, :4]
        image = bpy.data.images.new(f"{name}_{key}", width, height, alpha=True, float_buffer=True)
        image.pixels.foreach_set(rgba.ravel())  # pyright: ignore[reportArgumentType] (takes any buffer)
        image.file_format = 'OPEN_EXR'
        image.pack()
    settings = image.colorspace_settings
    assert settings is not None
    settings.name = 'sRGB' if key in COLOR_OUTPUTS else 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]
    return image


def to_material(maps: Mapping[str, npt.ArrayLike | str | Path], name: str, *, tiling: float = 1.0,
                height_scale: float = 0.02) -> bpy.types.Material:
    """
    A Principled BSDF material tiling the maps (images, as ``evaluate`` returns, packed into the
    file; or image paths, as ``write_outputs`` returns): base colour, roughness, metallic,
    opacity (alpha), emissive, the normal map (OpenGL, through a Normal Map node) and height
    (bump, or displacement where the material allows it, ``height_scale`` units for height 1).
    ``ao`` and other maps are added as unconnected image nodes for reference.

    :param tiling: Repeats across the UV square.
    :raises ValueError: For a map that is not an image, or a size that differs from the others.
        Nothing is left in ``bpy.data`` when it raises.
    """
    prepared: dict[str, Image | str | Path] = {}
    for key, value in maps.items():
        prepared[key] = value if isinstance(value, (str, Path)) else _as_array(value, key)
    shapes = {v.shape[:2] for v in prepared.values() if isinstance(v, np.ndarray)}
    if len(shapes) > 1:
        raise ValueError(f"the maps differ in size: {sorted(shapes)}")
    images_before = {image.as_pointer() for image in bpy.data.images}
    material = bpy.data.materials.new(name)
    try:
        _build_material(material, prepared, name, tiling, height_scale)
    except BaseException:
        bpy.data.materials.remove(material)
        for image in [i for i in bpy.data.images if i.as_pointer() not in images_before]:
            bpy.data.images.remove(image)
        raise
    return material


def _build_material(material: bpy.types.Material, maps: Mapping[str, Image | str | Path], name: str,
                    tiling: float, height_scale: float) -> None:
    tree = material.node_tree
    assert tree is not None
    nodes, links = tree.nodes, tree.links
    for node in list(nodes):
        nodes.remove(node)
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (600, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (300, 0)
    _ = links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    coords = nodes.new("ShaderNodeTexCoord")
    coords.location = (-900, 0)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (-700, 0)
    setattr(mapping.inputs["Scale"], "default_value", (tiling, tiling, 1.0))  # noqa: B010
    _ = links.new(coords.outputs["UV"], mapping.inputs["Vector"])
    sockets = {"basecolor": "Base Color", "roughness": "Roughness", "metallic": "Metallic", "opacity": "Alpha",
               "emissive": "Emission Color"}
    sizes: set[tuple[int, int]] = set()
    for row, (key, value) in enumerate(maps.items()):
        image = _image(key, value, name)
        size = np.zeros(2, dtype=np.int32)  # foreach_get wants the C int
        image.size.foreach_get(size)
        sizes.add((int(size[0]), int(size[1])))
        texture = nodes.new("ShaderNodeTexImage")
        image_node = texture
        assert isinstance(image_node, bpy.types.ShaderNodeTexImage)
        image_node.image = image
        image_node.extension = 'REPEAT'
        texture.label = key
        texture.location = (-400, 300 - row * 280)
        _ = links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
        if key in sockets:
            _ = links.new(texture.outputs["Color"], bsdf.inputs[sockets[key]])
            if key == "emissive":
                setattr(bsdf.inputs["Emission Strength"], "default_value", 1.0)  # noqa: B010
        elif key == "normal":
            normal_map = nodes.new("ShaderNodeNormalMap")
            normal_map.location = (0, -300)
            _ = links.new(texture.outputs["Color"], normal_map.inputs["Color"])
            _ = links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])
        elif key == "height":
            displacement = nodes.new("ShaderNodeDisplacement")
            displacement.location = (300, -500)
            setattr(displacement.inputs["Scale"], "default_value", height_scale)  # noqa: B010
            setattr(displacement.inputs["Midlevel"], "default_value", 0.5)  # noqa: B010
            _ = links.new(texture.outputs["Color"], displacement.inputs["Height"])
            _ = links.new(displacement.outputs["Displacement"], output.inputs["Displacement"])
    if len(sizes) > 1:
        raise ValueError(f"the maps differ in size: {sorted(sizes)}")


# --------------------------------------------------------------------------------------------
# Package


def _materialx(name: str, maps: Mapping[str, str]) -> Any:
    """A MaterialX document: a node graph reading ``maps`` (output to relative path) with the
    ``SLIDERS`` as its interface, feeding a standard_surface material."""
    import MaterialX as mx  # pyright: ignore[reportMissingImports]

    doc = mx.createDocument()
    graph = doc.addNodeGraph(f"NG_{name}")
    for slider, (kind, default, _) in SLIDERS.items():
        graph.addInput(slider, kind).setValueString(", ".join(f"{v:g}" for v in default))
    uv = graph.addNode("texcoord", "uv", "vector2")
    tiled = graph.addNode("multiply", "uv_tiled", "vector2")
    tiled.addInput("in1", "vector2").setConnectedNode(uv)
    tiled.addInput("in2", "vector2").setInterfaceName("tiling")

    def texture(key: str, kind: str) -> Any:
        node = graph.addNode("image", f"{key}_texture", kind)
        file = node.addInput("file", "filename")
        file.setValueString(maps[key])
        if key in COLOR_OUTPUTS:
            file.setColorSpace("srgb_texture")
        node.addInput("texcoord", "vector2").setConnectedNode(tiled)
        for axis in ("uaddressmode", "vaddressmode"):
            node.addInput(axis, "string").setValueString("periodic")
        return node

    def output(port: str, kind: str, node: Any) -> Any:
        out = graph.addOutput(port, kind)
        out.setConnectedNode(node)
        return out

    shader = doc.addNode("standard_surface", f"SR_{name}", "surfaceshader")
    if "basecolor" in maps:
        tinted = graph.addNode("multiply", "basecolor_tinted", "color3")
        tinted.addInput("in1", "color3").setConnectedNode(texture("basecolor", "color3"))
        tinted.addInput("in2", "color3").setInterfaceName("tint")
        shader.addInput("base_color", "color3").setConnectedOutput(output("base_color_out", "color3", tinted))
    if "roughness" in maps:
        scaled = graph.addNode("multiply", "roughness_scaled", "float")
        scaled.addInput("in1", "float").setConnectedNode(texture("roughness", "float"))
        scaled.addInput("in2", "float").setInterfaceName("roughness_scale")
        shifted = graph.addNode("add", "roughness_shifted", "float")
        shifted.addInput("in1", "float").setConnectedNode(scaled)
        shifted.addInput("in2", "float").setInterfaceName("roughness_offset")
        clamped = graph.addNode("clamp", "roughness_clamped", "float")
        clamped.addInput("in", "float").setConnectedNode(shifted)
        shader.addInput("specular_roughness", "float").setConnectedOutput(
            output("roughness_out", "float", clamped))
    if "metallic" in maps:
        shader.addInput("metalness", "float").setConnectedOutput(
            output("metallic_out", "float", texture("metallic", "float")))
    if "normal" in maps:
        mapped = graph.addNode("normalmap", "normal_mapped", "vector3")
        mapped.addInput("in", "vector3").setConnectedNode(texture("normal", "vector3"))
        mapped.addInput("scale", "float").setInterfaceName("normal_strength")
        shader.addInput("normal", "vector3").setConnectedOutput(output("normal_out", "vector3", mapped))
    if "opacity" in maps:
        opacity = graph.addNode("convert", "opacity_color", "color3")
        opacity.addInput("in", "float").setConnectedNode(texture("opacity", "float"))
        shader.addInput("opacity", "color3").setConnectedOutput(output("opacity_out", "color3", opacity))
    if "emissive" in maps:
        shader.addInput("emission", "float").setValueString("1")
        shader.addInput("emission_color", "color3").setConnectedOutput(
            output("emission_out", "color3", texture("emissive", "color3")))
    material = doc.addMaterialNode(f"M_{name}", shader)
    if "height" in maps:
        centred = graph.addNode("subtract", "height_centred", "float")
        centred.addInput("in1", "float").setConnectedNode(texture("height", "float"))
        centred.addInput("in2", "float").setValueString("0.5")
        displacement = doc.addNode("displacement", f"DS_{name}", "displacementshader")
        displacement.addInput("displacement", "float").setConnectedOutput(output("height_out", "float", centred))
        displacement.addInput("scale", "float").setConnectedOutput(
            output("height_scale_out", "float", _passthrough(graph, "height_scale")))
        material.addInput("displacementshader", "displacementshader").setConnectedNode(displacement)
    return doc


def _passthrough(graph: Any, interface: str) -> Any:
    node = graph.addNode("dot", f"{interface}_value", "float")
    node.addInput("in", "float").setInterfaceName(interface)
    return node


def validate_materialx(path: str | Path) -> tuple[bool, str]:
    """Read a .mtlx file and validate it against MaterialX's standard libraries."""
    import MaterialX as mx  # pyright: ignore[reportMissingImports]

    doc = mx.createDocument()
    mx.readFromXmlFile(doc, str(path))
    libraries = mx.createDocument()
    mx.loadLibraries(mx.getDefaultDataLibraryFolders(), mx.getDefaultDataSearchPath(), libraries)
    doc.importLibrary(libraries)
    valid, message = doc.validate()
    return bool(valid), str(message)


def _sources(maps: Mapping[str, Image]) -> dict[str, Image | float]:
    sources: dict[str, Image | float] = dict(_DEFAULTS)
    for key, value in maps.items():
        sources[key] = value
    for key in ("basecolor", "emissive"):
        if key in sources and isinstance(sources[key], np.ndarray):
            array = sources[key]
            assert isinstance(array, np.ndarray)
            if array.ndim == 2:
                sources[key] = np.repeat(array[:, :, None], 3, axis=2)
    if "basecolor" not in sources:
        sources["basecolor"] = 0.5
    if "normal" not in sources:
        size = next((v.shape[0] for v in maps.values()), 8)
        sources["normal"] = np.broadcast_to(np.array([0.5, 0.5, 1.0], dtype=np.float32), (size, size, 3)).copy()
    return sources


def _engine_maps(engine: str, stem: str, maps: Mapping[str, Image], stage: Callable[[str], Path]) -> dict[str, str]:
    sources = _sources(maps)
    side = next(iter(maps.values())).shape[0]
    written: dict[str, str] = {}
    for suffix, (layout, invert, bit_depth) in ENGINES[engine].items():
        # Components fed by an optional map the graph does not make are left out; a map made
        # only of those is not written at all.
        used = {c: v for c, v in layout.items()
                if not (isinstance(v, str) and v.split(".")[0] in _OPTIONAL and v.split(".")[0] not in maps)}
        if not any(isinstance(v, str) for v in used.values()):
            continue
        file_name = f"T_{stem}_{suffix}.png" if engine == "UE5" else f"{stem}_{suffix}.png"
        relative = f"engines/{engine}/{file_name}"
        if list(used) == ["R"] and bit_depth == 16:
            source = sources[str(used["R"])]
            assert isinstance(source, np.ndarray)
            _ = write_png(stage(relative), source, bit_depth=16)
        else:
            components: dict[str, str] = {}
            pack_sources: dict[str, Image | float] = {}
            for component, source in used.items():
                if isinstance(source, str):
                    base = source.split(".")[0]
                    pack_sources[base] = sources[base]
                    components[component] = source
                else:
                    components[component] = f"constant_{component}"
                    pack_sources[components[component]] = float(source)
            _ = pack(pack_sources, components, str(stage(relative)), size=side, bit_depth=bit_depth,
                     invert=tuple(c for c in invert if c in components))
        written[suffix] = relative
    return written


def export_package(graph: Mapping[str, Any], out_dir: str | Path, *, presets: Mapping[str, Mapping[str, Any]] | None = None,
                   size: int | None = None, engines: Sequence[str] = ("UE5", "UNITY", "GODOT")) -> Path:
    """
    Write a texture package into ``out_dir`` (all of it or nothing):

    - ``graph.json``: the graph, to evaluate again or edit;
    - ``maps/<preset>/<output>.png``: 16-bit maps for the graph's defaults (``default``) and
      for each of ``presets`` (name to parameter values);
    - ``material.mtlx``: a MaterialX standard_surface reading the default maps, with the
      ``SLIDERS`` as runtime parameters;
    - ``engines/<engine>/``: each engine's texture set from the default maps (``ENGINES``);
    - ``package.json``: what is where, which parameters are runtime sliders and which need the
      graph evaluated again (``rebake_params``).

    Exporting again into the same folder replaces the package: files the previous
    ``package.json`` (one this function wrote) listed that the new one does not, such as a preset
    since dropped, are deleted. Only regular files laid out as this function writes them are
    deleted, never through a symbolic link; other files are left alone.

    :param size: Pixels per side; default the graph's.
    :return: The path of package.json.
    :raises ValueError: For anything ``evaluate`` rejects, a preset named ``default``, an unknown
        engine, a graph without a ``name`` made of letters or digits, or two presets (or two
        outputs) whose names clean to the same file name.
    """
    unknown = [e for e in engines if e not in ENGINES]
    if unknown:
        raise ValueError(f"unknown engine {unknown[0]!r}{suggest(unknown[0], ENGINES)}; engines: {', '.join(ENGINES)}")
    presets = dict(presets or {})
    if "default" in presets:
        raise ValueError("a preset may not be called 'default': that name holds the graph's own defaults")
    stem = _stem(str(graph.get("name", "texgraph")))
    folder = Path(bpy.path.abspath(str(out_dir)))
    _require_distinct_stems(["default", *presets], "presets")
    evaluated = {"default": evaluate(graph, size=size)}
    _require_distinct_stems(list(evaluated["default"]), "outputs")
    for preset, values in presets.items():
        evaluated[preset] = evaluate(graph, size=size, params=values)
    side = next(iter(evaluated["default"].values())).shape[0]
    previous = _listed_files(folder)
    created = not folder.exists()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        written = _write_package(folder, graph, stem, side, presets, evaluated, engines)
    except BaseException:
        if created:
            with contextlib.suppress(OSError):  # only if still empty
                folder.rmdir()
        raise
    _remove_stale(folder, previous - written)
    return folder / "package.json"


def _require_distinct_stems(names: Sequence[str], what: str) -> None:
    seen: dict[str, str] = {}
    for name in names:
        stem = _stem(name)
        if stem in seen:
            raise ValueError(f"{what} {seen[stem]!r} and {name!r} would both be written as {stem!r}")
        seen[stem] = name


#: Marks a package.json as this exporter's, so a re-export only cleans up after itself.
_GENERATOR = "agent.texgraph.export_package"


def _own_layout(relative: str) -> bool:
    """Whether ``relative`` is a path ``export_package`` writes (and so may delete)."""
    parts = relative.split("/")
    if any(not part or part in (".", "..") or "\\" in part for part in parts):
        return False
    if len(parts) == 1:
        return parts[0] in ("graph.json", "material.mtlx", "package.json")
    if len(parts) != 3 or not parts[2].endswith(".png"):
        return False
    stem = parts[2][:-4]
    if parts[0] == "maps":
        return bpy.path.clean_name(parts[1]) == parts[1] and bpy.path.clean_name(stem) == stem
    return parts[0] == "engines" and parts[1] in ENGINES and bpy.path.clean_name(stem) == stem


def _listed_files(folder: Path) -> set[str]:
    """The files a package.json this exporter wrote in ``folder`` lists, relative to it."""
    try:
        manifest: object = json.loads((folder / "package.json").read_text())
    except (OSError, ValueError):
        return set()
    if not isinstance(manifest, dict) or manifest.get("generator") != _GENERATOR:
        return set()
    listed: list[object] = [manifest.get("graph"), manifest.get("material"), "package.json"]
    for group in ("maps", "engines"):
        entries = manifest.get(group)
        for files in entries.values() if isinstance(entries, dict) else ():
            if isinstance(files, dict):
                listed.extend(files.values())
    return {item for item in listed if isinstance(item, str) and _own_layout(item)}


def _remove_stale(folder: Path, stale: set[str]) -> None:
    """Delete files an earlier export wrote and this one did not, and the folders they leave empty."""
    for relative in sorted(stale):
        path = folder / relative
        # Never follow a link: not the file itself, nor a folder on the way to it.
        steps = [folder / "/".join(relative.split("/")[:i]) for i in range(1, relative.count("/") + 2)]
        if any(step.is_symlink() for step in steps) or not path.is_file():
            continue
        path.unlink()
        for parent in reversed(steps[:-1]):
            try:
                parent.rmdir()
            except OSError:
                break  # not empty: other files still live there


def _write_package(folder: Path, graph: Mapping[str, Any], stem: str, side: int,
                   presets: Mapping[str, Mapping[str, Any]], evaluated: Mapping[str, Mapping[str, Image]],
                   engines: Sequence[str]) -> set[str]:
    """Write the package's files into ``folder`` (all or none); return their paths relative to it."""
    with _staging(folder) as stage:
        _ = stage("graph.json").write_text(json.dumps(graph, indent=2))
        maps: dict[str, dict[str, str]] = {}
        for preset, results in evaluated.items():
            maps[preset] = {}
            for key, image in results.items():
                relative = f"maps/{_stem(preset)}/{_stem(key)}.png"
                _ = write_png(stage(relative), image, bit_depth=16)
                maps[preset][key] = relative
        doc = _materialx(stem, maps["default"])
        import MaterialX as mx  # pyright: ignore[reportMissingImports]

        mx.writeToXmlFile(doc, str(stage("material.mtlx")))
        engine_files = {engine: _engine_maps(engine, stem, evaluated["default"], stage) for engine in engines}
        declared = graph.get("params", {})
        manifest = {
            "generator": _GENERATOR,
            "name": stem,
            "size": side,
            "graph": "graph.json",
            "material": "material.mtlx",
            "presets": {"default": {}, **{k: dict(v) for k, v in presets.items()}},
            "maps": maps,
            "engines": engine_files,
            "runtime_sliders": {k: {"type": t, "default": list(d), "doc": doc_} for k, (t, d, doc_) in SLIDERS.items()},
            "rebake_params": {k: dict(v) for k, v in declared.items()},
        }
        _ = stage("package.json").write_text(json.dumps(manifest, indent=2))
        written = {"graph.json", "material.mtlx", "package.json"}
        written |= {relative for files in maps.values() for relative in files.values()}
        written |= {relative for files in engine_files.values() for relative in files.values()}
    return written
