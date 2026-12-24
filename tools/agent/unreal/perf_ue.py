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
``triangles`` and ``slots``, both ``AgentReadbackLibrary.get_levels``': the material slot of each
section the engine draws, in order, as the renderer resolves it); ``slots`` (each ``slot``, ``material``, ``overlay``,
``overlay_dropped``: the renderer drops it, ``overlay_dropped``); ``mesh_overlay`` (a skeletal mesh's own
overlay material, or None) and ``mesh_overlay_dropped``; ``materials`` (each slot material and overlay the
renderer keeps, once:
``name``, ``path``, ``pixel_instructions``, ``vertex_instructions``, ``samplers``,
``texture_samples`` (the pixel shader's, as the translator estimates them) and ``error``:
what ``MaterialEditingLibrary.get_statistics`` raised, the counts then None); ``textures`` (each
texture those materials use, once: ``path``, ``bytes`` (every mip,
``AgentReadbackLibrary.get_texture_memory``, a virtual texture's whole size; None if unknown),
``virtual`` and ``shared``: outside the export's folder); ``nanite`` (its Nanite settings enable it); ``hlod`` (an actor of the mesh
placed at the origin, then removed: ``included``, whether Unreal's HLOD builds take it
(``AgentReadbackLibrary.is_hlod_relevant``); ``layer``, the actor's HLOD layer's path or None; ``error``). A failure writes ``error`` instead,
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
    """The run's argument ``name`` (``AGENT_UE_ARG_<NAME>``, as ``ue.run_script`` passes it), or ``default``."""
    return os.environ.get("AGENT_UE_ARG_" + name.upper(), default)


# run_file, find_mesh and master_lacks are roundtrip_ue.py's and gym_ue.py's: those files run when loaded.
def run_file(path):
    """Run a Python file as the editor's console would; its globals."""
    namespace = {"__file__": str(path), "__name__": "__agent_import__"}
    exec(compile(Path(path).read_text(encoding="utf-8"), str(path), "exec"), namespace)  # noqa: S102 (the export's own script, or build_toon_master.py)
    return namespace


def find_mesh(destination, kind):
    """The first static or skeletal mesh (``kind``, the manifest's) in the folder ``destination``;
    RuntimeError if there is none."""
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
    """``obj``'s path name, or None for no object."""
    return None if obj is None else obj.get_path_name()


def _readback():
    """The plugin's ``unreal.AgentReadbackLibrary``; RuntimeError, saying to build and enable the
    BlenderAgentRuntime plugin, when this project lacks it."""
    library = getattr(unreal, "AgentReadbackLibrary", None)
    if library is None:
        raise RuntimeError("unreal.AgentReadbackLibrary is missing: build and enable BlenderAgent's "
                           "BlenderAgentRuntime plugin (tools/agent/unreal/Plugins) in this project")
    return library


def read_levels(mesh, kind):
    """Each level's triangles and the material slot of each section the engine draws on it, as the
    renderer resolves it (the plugin's ``get_levels``: 5.9's Python reads no skeletal levels, and
    its slot lookup gives a skeletal material map's INDEX_NONE where the renderer falls back to
    the section's own slot). ``kind`` is the manifest's; both kinds are read the same way."""
    del kind
    return [{"lod": index, "triangles": level.get_editor_property("triangles"),
             "slots": [int(slot) for slot in level.get_editor_property("slots")]}
            for index, level in enumerate(_readback().get_levels(mesh))]


def overlay_dropped(material, kind):
    """Whether Unreal's renderer drops ``material`` as an overlay on a ``kind`` mesh: a skeletal
    mesh's without the skeletal mesh usage (the flags it carries, an instance's own or its
    parent's) is left undrawn (``FSkeletalMeshSceneProxy``), as a cooked game leaves it; the editor
    would set the usage itself where the material lets it. A static mesh's never is (a material
    without its usage is drawn as the default material); no overlay is not."""
    if material is None or kind == "static":
        return False
    return not LIBRARY.has_material_usage(material, unreal.MaterialUsage.MATUSAGE_SKELETAL_MESH)


def read_slots(mesh, kind):
    """Each material slot of the mesh (``kind``, the manifest's): its name, material and overlay
    material (paths, or None), and whether the renderer drops that overlay (``overlay_dropped``),
    read before an actor of the mesh is placed: placing one has the editor set a missing usage."""
    slots = list(mesh.get_editor_property("static_materials" if kind == "static" else "materials"))
    read = []
    for slot in slots:
        overlay = slot.get_editor_property("overlay_material_interface")
        read.append({"slot": str(slot.get_editor_property("material_slot_name")),
                     "material": _path(slot.get_editor_property("material_interface")),
                     "overlay": _path(overlay), "overlay_dropped": overlay_dropped(overlay, kind)})
    return read


def mesh_overlay(mesh, kind):
    """The mesh's own overlay material's path, or None: a static mesh has none of its own in 5.9
    (only its slots' overlays), a skeletal mesh's is its getter's."""
    if kind == "static":
        return None
    return _path(mesh.get_overlay_material())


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


def drawn_materials(slots, overlay, mesh_dropped=False):
    """Each material the mesh draws with (slot materials, then the overlays the renderer keeps of
    theirs, then the mesh's own ``overlay`` unless ``mesh_dropped``), once."""
    kept = [s["overlay"] for s in slots if not s.get("overlay_dropped")]
    paths = []
    for path in [s["material"] for s in slots] + kept + [None if mesh_dropped else overlay]:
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
                    "virtual": bool(texture.get_editor_property("virtual_texture_streaming")),
                    "shared": not texture.get_path_name().startswith(destination.rstrip("/") + "/")}
    return list(textures.values())


def read_hlod(mesh):
    """An actor of the mesh, placed and removed: whether Unreal's HLOD builds take it (the plugin's
    ``is_hlod_relevant``, the engine's own test: never for a skinned mesh), and its HLOD layer."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    actor = actors.spawn_actor_from_object(mesh, unreal.Vector(0.0, 0.0, 0.0))
    if actor is None:
        return {"included": None, "layer": None, "error": "no actor could be placed"}
    try:
        included = bool(_readback().is_hlod_relevant(actor))
        try:
            layer, error = _path(actor.get_editor_property("hlod_layer")), None
        except Exception as ex:  # noqa: BLE001 (unreal raises a bare Exception for a property it does not expose)
            layer, error = None, f"{type(ex).__name__}: {ex}"
        return {"included": included, "layer": layer, "error": error}
    finally:
        actors.destroy_actor(actor)


def read(manifest, destination):
    """The record (module notes) of the mesh the export's script imported into ``destination``,
    the script's ``MANIFEST`` saying what it is."""
    kind, name = manifest["kind"], manifest["name"]
    mesh = find_mesh(destination, kind)
    slots = read_slots(mesh, kind)
    overlay = mesh_overlay(mesh, kind)
    dropped = overlay is not None and overlay_dropped(unreal.load_asset(overlay), kind)
    materials = drawn_materials(slots, overlay, mesh_dropped=dropped)
    return {"format": "AGENT_PERF", "version": 1, "name": name, "kind": kind, "mesh": mesh.get_path_name(),
            "levels": read_levels(mesh, kind), "slots": slots, "mesh_overlay": overlay, "mesh_overlay_dropped": dropped,
            "materials": [read_material(m) for m in materials], "textures": read_textures(materials, destination),
            "nanite": bool(mesh.get_editor_property("nanite_settings").get_editor_property("enabled")),
            "hlod": read_hlod(mesh)}


def write(out, record):
    """``record`` as JSON in the file ``out``."""
    Path(out).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def main(out):
    """Import the export (``script``, ``manifest``; the toon masters first if ``M_AgentToon`` lacks
    the export's contract), then write what its mesh costs to draw to ``out``."""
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
