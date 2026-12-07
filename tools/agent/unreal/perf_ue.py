# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The Unreal side of the performance report (``perf.report``), run in Unreal Editor 5.9 with a
renderer by ``ue.run_script`` (materials compile only with one): import an export with its own
script, then read what its mesh costs to draw.

Arguments (``AGENT_UE_ARG_<NAME>``): ``script`` and ``manifest`` (the export's); ``out`` (the JSON
this writes). The masters (``build_toon_master.py``) are built first, for a toon export, when
``M_AgentToon`` is missing or declares no parameter of the export's toon contract: the shader
counted would otherwise be an older master's.

``out`` gets (format ``AGENT_PERF``): ``name``, ``kind``, ``mesh``; ``levels`` (each ``lod``,
``triangles`` (``AgentReadbackLibrary.get_levels``) and ``slots``: the material slot of each of
its sections, in order); ``slots`` (each ``slot``, ``material``, ``overlay``); ``mesh_overlay``
(the mesh's own overlay material, or None); ``materials`` (each slot material and overlay, once:
``name``, ``path``, ``pixel_instructions``, ``vertex_instructions``, ``samplers``,
``texture_samples`` (the pixel shader's, as the translator estimates them) and ``error``:
what ``MaterialEditingLibrary.get_statistics`` raised, the counts then None); ``textures`` (each
texture those materials use, once: ``path``, ``bytes`` (every mip,
``AgentReadbackLibrary.get_texture_memory``; None if unknown) and ``shared``: outside the
export's folder); ``nanite`` (its Nanite settings enable it); ``hlod`` (an actor of the mesh
placed at the origin, then removed: ``included``, its component's Include Component in HLOD;
``layer``, the actor's HLOD layer's path or None; ``error``). A failure writes ``error`` instead,
and raises: the runner quits with exit code 1.
"""

# pyright: basic

import json
import os
from pathlib import Path

import unreal

HERE = Path(__file__).resolve().parent
TOON_MATERIAL = "/Game/BlenderAgent/M_AgentToon"
LIBRARY = unreal.MaterialEditingLibrary
#: The toon contract's parameter groups and the kinds the material library lists them by.
_KINDS = {"scalars": "scalar", "vectors": "vector", "textures": "texture", "flags": "static_switch"}


def report(**values):
    """One ``AGENT_UE {json}`` line for ``ue.results``."""
    unreal.log("AGENT_UE " + json.dumps(values, sort_keys=True))


def argument(name, default=None):
    return os.environ.get("AGENT_UE_ARG_" + name.upper(), default)


# run_file, find_mesh and master_lacks are roundtrip_ue.py's and gym_ue.py's: those files run when loaded.
def run_file(path):
    """Run a Python file as the editor's console would; its globals."""
    namespace = {"__file__": str(path), "__name__": "__agent_import__"}
    exec(compile(Path(path).read_text(encoding="utf-8"), str(path), "exec"), namespace)  # noqa: S102 (the export's own script, or build_toon_master.py)
    return namespace


def find_mesh(destination, kind):
    cls = unreal.StaticMesh if kind == "static" else unreal.SkeletalMesh
    for path in unreal.EditorAssetLibrary.list_assets(destination, recursive=False):
        asset = unreal.load_asset(path)
        if isinstance(asset, cls):
            return asset
    raise RuntimeError(f"no {cls.__name__} in {destination}")


def master_lacks(manifest_path, manifest):
    """The parameters of the export's toon contract ``M_AgentToon`` does not declare (all of them
    when there is no M_AgentToon); none for an export without a toon contract."""
    if not manifest.get("toon"):
        return []
    contract = json.loads((Path(manifest_path).parent / manifest["toon"]).read_text(encoding="utf-8"))
    material = unreal.load_asset(TOON_MATERIAL) if unreal.EditorAssetLibrary.does_asset_exist(TOON_MATERIAL) else None
    names = {}
    if material is not None:
        names = {kind: {str(n) for n in getattr(LIBRARY, f"get_{kind}_parameter_names")(material)}
                 for kind in _KINDS.values()}
    return sorted(key for group, kind in _KINDS.items() for key in contract.get(group, {}) if key not in names.get(kind, ()))


def _path(obj):
    return None if obj is None else obj.get_path_name()


def _readback():
    library = getattr(unreal, "AgentReadbackLibrary", None)
    if library is None:
        raise RuntimeError("unreal.AgentReadbackLibrary is missing: build and enable BlenderAgent's "
                           "BlenderAgentRuntime plugin (tools/agent/unreal/Plugins) in this project")
    return library


def read_levels(mesh, kind):
    """Each level's triangles (the plugin's: 5.9's Python reads no skeletal levels) and its
    sections' material slots (5.9's mesh editor subsystems)."""
    static = kind == "static"
    subsystem = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem if static
                                            else unreal.SkeletalMeshEditorSubsystem)
    levels = []
    for index, level in enumerate(_readback().get_levels(mesh)):
        count = mesh.get_num_sections(index) if static else subsystem.get_num_sections(mesh, index)
        if count < 0:
            raise RuntimeError(f"{mesh.get_path_name()} has no render data for LOD {index}")
        levels.append({"lod": index, "triangles": level.get_editor_property("triangles"),
                       "slots": [subsystem.get_lod_material_slot(mesh, index, section) for section in range(count)]})
    return levels


def read_slots(mesh, kind):
    slots = list(mesh.get_editor_property("static_materials" if kind == "static" else "materials"))
    return [{"slot": str(slot.get_editor_property("material_slot_name")),
             "material": _path(slot.get_editor_property("material_interface")),
             "overlay": _path(slot.get_editor_property("overlay_material_interface"))} for slot in slots]


def mesh_overlay(mesh):
    """The mesh's own overlay material's path, or None (a mesh class without one has none)."""
    try:
        return _path(mesh.get_editor_property("overlay_material"))
    except Exception:  # noqa: BLE001 (unreal raises a bare Exception for a property the class lacks)
        return None


def read_material(material):
    """``get_statistics``' counts for one material, or the error it raised (a failed compile)."""
    entry = {"name": material.get_name(), "path": material.get_path_name()}
    try:
        stats = LIBRARY.get_statistics(material)
    except Exception as ex:  # noqa: BLE001 (unreal raises a bare Exception for a script error)
        return {**entry, "pixel_instructions": None, "vertex_instructions": None, "samplers": None,
                "texture_samples": None, "error": f"{type(ex).__name__}: {ex}"}
    return {**entry, "pixel_instructions": stats.get_editor_property("num_pixel_shader_instructions"),
            "vertex_instructions": stats.get_editor_property("num_vertex_shader_instructions"),
            "samplers": stats.get_editor_property("num_samplers"),
            "texture_samples": stats.get_editor_property("num_pixel_texture_samples"), "error": None}


def drawn_materials(slots, overlay):
    """Each material the mesh draws with (slot materials, then their overlays, then the mesh's), once."""
    paths = []
    for path in [s["material"] for s in slots] + [s["overlay"] for s in slots] + [overlay]:
        if path is not None and path not in paths:
            paths.append(path)
    return [unreal.load_asset(path) for path in paths]


def read_textures(materials, destination):
    """Each texture the materials use, once, with every mip's bytes and whether another asset shares it."""
    textures = {}
    for material in materials:
        for texture in LIBRARY.get_material_used_textures(material):
            if texture is not None and texture.get_path_name() not in textures:
                size = _readback().get_texture_memory(texture)
                textures[texture.get_path_name()] = {
                    "path": texture.get_path_name(), "bytes": size if size >= 0 else None,
                    "shared": not texture.get_path_name().startswith(destination.rstrip("/") + "/")}
    return list(textures.values())


def read_hlod(mesh):
    """An actor of the mesh, placed and removed: whether its mesh component goes into HLODs, and its layer."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    actor = actors.spawn_actor_from_object(mesh, unreal.Vector(0.0, 0.0, 0.0))
    if actor is None:
        return {"included": None, "layer": None, "error": "no actor could be placed"}
    try:
        component = actor.get_component_by_class(unreal.MeshComponent)
        included = None if component is None else bool(component.get_editor_property("enable_auto_lod_generation"))
        try:
            layer, error = _path(actor.get_editor_property("hlod_layer")), None
        except Exception as ex:  # noqa: BLE001 (unreal raises a bare Exception for a property it does not expose)
            layer, error = None, f"{type(ex).__name__}: {ex}"
        return {"included": included, "layer": layer, "error": error}
    finally:
        actors.destroy_actor(actor)


def read(manifest, destination):
    kind, name = manifest["kind"], manifest["name"]
    mesh = find_mesh(destination, kind)
    slots = read_slots(mesh, kind)
    overlay = mesh_overlay(mesh)
    materials = drawn_materials(slots, overlay)
    return {"format": "AGENT_PERF", "version": 1, "name": name, "kind": kind, "mesh": mesh.get_path_name(),
            "levels": read_levels(mesh, kind), "slots": slots, "mesh_overlay": overlay,
            "materials": [read_material(m) for m in materials], "textures": read_textures(materials, destination),
            "nanite": bool(mesh.get_editor_property("nanite_settings").get_editor_property("enabled")),
            "hlod": read_hlod(mesh)}


def write(out, record):
    Path(out).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def main(out):
    script, manifest_file = argument("script"), argument("manifest")
    if not script or not manifest_file:
        raise RuntimeError("pass the export's import_<name>.py and manifest.json as AGENT_UE_ARG_SCRIPT and "
                           "AGENT_UE_ARG_MANIFEST")
    _ = _readback()
    manifest = json.loads(Path(manifest_file).read_text(encoding="utf-8"))
    lacking = master_lacks(manifest_file, manifest)
    if lacking:
        unreal.log(f"perf: building the masters: M_AgentToon declares no {lacking}")
        _ = run_file(HERE / "build_toon_master.py")
    namespace = run_file(script)
    write(out, read(namespace["MANIFEST"], namespace["DESTINATION"]))
    report(step="perf", ok=True)


_out = argument("out")
try:
    if not _out:
        raise RuntimeError("no out: pass the readback's JSON file as AGENT_UE_ARG_OUT")
    main(_out)
except Exception as ex:  # written and reported; raised again, the runner quits with exit code 1
    unreal.log_error(f"perf_ue failed: {type(ex).__name__}: {ex}")
    if _out:
        write(_out, {"format": "AGENT_PERF", "version": 1, "error": f"{type(ex).__name__}: {ex}"})
    report(step="perf", ok=False, error=f"{type(ex).__name__}: {ex}")
    raise
