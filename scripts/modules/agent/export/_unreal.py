# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The Unreal Editor Python script ``export_asset`` writes beside a UE5 export: it imports the files
the manifest lists with the options they need, sets the LOD screen sizes (a skeletal mesh's through
the BlenderAgentRuntime plugin's AgentLodLibrary: 5.9's Python cannot reach them) and the lightmap (the
file's own lightmap UVs when the manifest has them, else generated ones on a free UV channel,
none past Lightmass's 4), adds bone sockets and makes a material instance from the texture set, or for a toon export instances of the toon and
outline master materials with every contract parameter (warning of any the toon master, built
before them, does not declare). With a ragdoll, the physics asset (made through the editor when
the import made none, as 5.9's Interchange import does not) gets the physics JSON's bodies and
joints, in place of those Unreal makes from the bones, through the BlenderAgentRuntime plugin's
``AgentPhysicsLibrary``; without the plugin it keeps Unreal's, and the script says the JSON was not
applied. With springs it imports
``<name>.springs.json`` as ``DA_<name>_Springs`` through the BlenderAgentRuntime plugin's factory
(``tools/agent/unreal/Plugins``), or says the plugin is needed. Each animation with a move gets
its markers and events as Montage Notifies named after them and its cancel windows as Montage
Notify Windows (5.9's Python cannot name skeleton notifies: ``AddAnimationNotifyEvent`` leaves the
name empty and the notifies list is hidden), and root motion is enabled where Blender put the
travel on the root. Each combo file beside it (``AGENT_COMBO``, ``agent.motion.combat.export_combo``)
becomes a montage ``AM_<name>`` with a section per step, through the plugin's ``AgentMontageLibrary``
(5.9's Python can make a montage but not give it sections), or the script says the plugin is needed.

``sequence_script`` is the one ``agent.cinematic.export_sequence`` writes: it builds a Level Sequence
from the sequence file beside it. ``layout_script`` is the one ``agent.export.layout.export_layout``
writes: it places a level's instances as Hierarchical Instanced Static Mesh components.
"""

from __future__ import annotations

import pprint
import re
from collections.abc import Mapping
from typing import Any

__all__ = ("layout_script", "sequence_script", "unreal_script")

# Unreal's Python API (5.x) as documented; the script is generated and compiled here, not run.
_TEMPLATE = '''"""
Import @NAME@ into Unreal Editor 5: its meshes, LOD levels and their screen sizes, collision,
sockets, animations and texture set, as the manifest below lists them. Written by Blender's
agent.export.export_asset. Run it in the Unreal Editor (Python Editor Script Plugin enabled) from
the Output Log's Python console, py "<this file>", or File > Execute Python Script.
"""

import json
import os

import unreal

#: Content folder the assets go to.
DESTINATION = "/Game/@NAME@"
#: A material with texture parameters BaseColor, Normal and ORM to make the material instance
#: from (for example "/Game/Materials/M_Master"); empty: no material instance.
PARENT_MATERIAL = ""
#: The toon master materials (BlenderAgent's tools/agent/unreal/build_toon_master.py makes them).
TOON_MATERIAL = "/Game/BlenderAgent/M_AgentToon"
OUTLINE_MATERIAL = "/Game/BlenderAgent/M_AgentOutline"
#: The folder holding the exported files: this script's own, else where Blender wrote them.
FOLDER = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else @FOLDER@

#: The toon contract (``<name>.toon.json``): the toon material's parameters by name; None when the
#: export is not a toon one.
TOON = @TOON@

MANIFEST = @MANIFEST@

#: Each animation's notifies and notify windows (times in seconds), by its events file.
EVENTS = @EVENTS@
#: The notify track the events go on; events that start together go on NOTIFY_TRACK 2, 3 ...
#: (a re-import replaces these tracks).
NOTIFY_TRACK = "BlenderAgent"


def _path(relative):
    return os.path.join(FOLDER, relative)


def _import(filename, options=None, destination=DESTINATION, name=None, factory=None):
    task = unreal.AssetImportTask()
    task.set_editor_property("filename", filename)
    task.set_editor_property("destination_path", destination)
    task.set_editor_property("automated", True)
    task.set_editor_property("replace_existing", True)
    task.set_editor_property("save", True)
    if options is not None:
        task.set_editor_property("options", options)
    if name is not None:
        task.set_editor_property("destination_name", name)
    if factory is not None:
        task.set_editor_property("factory", factory)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    paths = list(task.get_editor_property("imported_object_paths"))
    if not paths:
        raise RuntimeError("Unreal imported nothing from " + filename)
    return [unreal.load_asset(path) for path in paths]


def _first(assets, kind):
    for asset in assets:
        if isinstance(asset, kind):
            return asset
    raise RuntimeError("no %s among %s" % (kind.__name__, [asset.get_name() for asset in assets]))


def _fbx_options(kind, skeleton=None):
    ui = unreal.FbxImportUI()
    ui.set_editor_property("import_materials", False)
    ui.set_editor_property("import_textures", False)
    ui.set_editor_property("automated_import_should_detect_type", False)
    if kind == "static":
        ui.set_editor_property("import_mesh", True)
        ui.set_editor_property("import_as_skeletal", False)
        ui.set_editor_property("mesh_type_to_import", unreal.FBXImportType.FBXIT_STATIC_MESH)
        data = ui.get_editor_property("static_mesh_import_data")
        data.set_editor_property("combine_meshes", True)
        # The file's UCX_ / UBX_ / USP_ / UCP_ meshes are the collision. Unreal 5.9 imports FBX
        # through Interchange, which drops them unless collision is on; its own shape is only for
        # a file without them (the legacy importer reads them either way).
        data.set_editor_property("auto_generate_collision", bool(MANIFEST.get("collision")))
        data.set_editor_property("import_mesh_lo_ds", False)
        data.set_editor_property("normal_import_method",
                                 unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS_AND_TANGENTS)
    elif kind == "skeletal":
        ui.set_editor_property("import_mesh", True)
        ui.set_editor_property("import_as_skeletal", True)
        ui.set_editor_property("import_animations", False)
        ui.set_editor_property("create_physics_asset", True)  # Interchange ignores it: make_physics_asset
        ui.set_editor_property("mesh_type_to_import", unreal.FBXImportType.FBXIT_SKELETAL_MESH)
        data = ui.get_editor_property("skeletal_mesh_import_data")
        data.set_editor_property("import_morph_targets", True)
        data.set_editor_property("normal_import_method",
                                 unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS_AND_TANGENTS)
    else:  # an animation for an imported skeleton
        ui.set_editor_property("import_mesh", False)
        ui.set_editor_property("import_as_skeletal", True)
        ui.set_editor_property("import_animations", True)
        ui.set_editor_property("skeleton", skeleton)
        ui.set_editor_property("mesh_type_to_import", unreal.FBXImportType.FBXIT_ANIMATION)
        data = ui.get_editor_property("anim_sequence_import_data")
        data.set_editor_property("animation_length", unreal.FBXAnimationLengthImportType.FBXALIT_EXPORTED_TIME)
        # Unreal drops a Blender file's top-level node named Armature from the skeleton, baking its
        # transform (the export's unit scale times the rig's own) into the reference pose's root
        # bone, but keeps the animation's root keys relative to it: they would play at 1/scale of
        # the skeleton's size. The import's offset puts the node's scale back on them (a manifest
        # from before it recorded armature_scale: the unit scale). A node Unreal keeps (UE_ROOT)
        # is a bone of the animation too, and needs none.
        mesh_file = next((entry for entry in MANIFEST["files"] if entry["role"] == "mesh"), {})
        if str(mesh_file.get("armature_node") or "").lower() == "armature":
            scale = mesh_file.get("armature_scale")
            data.set_editor_property("import_uniform_scale",
                                     float(MANIFEST["units"]["per_meter"] if scale is None else scale))
    return ui


def _colour_files():
    """The files the toon contract marks sRGB (base colours, expression atlases): colour textures."""
    if TOON is None:
        return set()
    entries = [TOON] + list(TOON.get("materials", {}).values())
    return {entry["file"] for owner in entries for entry in owner.get("textures", {}).values() if entry.get("srgb")}


def import_textures():
    textures = {}
    colour = _colour_files()
    for key, relative in MANIFEST.get("textures", {}).items():
        texture = _first(_import(_path(relative)), unreal.Texture2D)
        if key == "BC" or relative in colour:
            texture.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_DEFAULT)
            texture.set_editor_property("srgb", True)
        elif key == "N":
            texture.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_NORMALMAP)
            texture.set_editor_property("srgb", False)
        elif key == "SDF" or key.startswith("SDF_"):  # a 16-bit threshold map: 8 bits would band the face shadow
            texture.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_HALF_FLOAT)
            texture.set_editor_property("srgb", False)
        else:
            texture.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_MASKS)
            texture.set_editor_property("srgb", False)
        unreal.EditorAssetLibrary.save_loaded_asset(texture)
        textures[key] = texture
    return textures


def set_lods(mesh, kind):
    lods = MANIFEST.get("lods", [])
    if len(lods) < 2:
        return
    if kind == "static":
        subsystem = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
        # Make the levels with the screen sizes, then put each level's own mesh in place.
        options = unreal.EditorScriptingMeshReductionOptions()
        options.set_editor_property("auto_compute_lod_screen_size", False)
        options.set_editor_property("reduction_settings", [
            unreal.EditorScriptingMeshReductionSettings(percent_triangles=lod["ratio"], screen_size=lod["screen_size"])
            for lod in lods])
        subsystem.set_lods_with_notification(mesh, options, True)
        for lod in lods[1:]:
            if subsystem.import_lod(mesh, lod["level"], _path(lod["file"])) < 0:
                unreal.log_warning("LOD%d of %s did not import" % (lod["level"], mesh.get_name()))
        return
    subsystem = unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem)
    for lod in lods[1:]:
        importer = getattr(subsystem, "import_lod", None) or getattr(unreal.EditorSkeletalMeshLibrary, "import_lod")
        if importer(mesh, lod["level"], _path(lod["file"])) < 0:
            unreal.log_warning("LOD%d of %s did not import" % (lod["level"], mesh.get_name()))
    # 5.9's Python reaches no skeletal LOD info: BlenderAgent's BlenderAgentRuntime plugin sets it.
    library = getattr(unreal, "AgentLodLibrary", None)
    if library is not None and library.set_screen_sizes(mesh, [lod["screen_size"] for lod in lods]):
        return
    try:
        infos = mesh.get_editor_property("lod_info")
        for lod, info in zip(lods, infos):
            info.set_editor_property("screen_size", unreal.PerPlatformFloat(default=lod["screen_size"]))
        mesh.set_editor_property("lod_info", infos)
    except Exception as ex:  # not exposed in every 5.x release
        unreal.log_warning("set the LOD screen sizes of %s by hand, or enable BlenderAgent's BlenderAgentRuntime "
                           "plugin (tools/agent/unreal/Plugins) (%s)" % (mesh.get_name(), ex))


#: The UV channels Lightmass reads (Lightmass::MAX_TEXCOORDS): Unreal clamps a static mesh's
#: lightmap channel below it (UStaticMesh::EnforceLightmapRestrictions).
LIGHTMASS_UV_CHANNELS = 4


def set_lightmap_channel(mesh):
    """With the manifest's ``lightmap`` (Blender's agent.uv.lightmap made them), the file's own
    lightmap UVs are used: none generated on any LOD, the mesh's lightmap channel and resolution
    set from it. Without, generated lightmap UVs go on the first UV channel the file left free,
    on every LOD.
    Unreal picks that channel on a first import only: a re-export that replaces the mesh keeps
    the old one, and the lightmap UVs it generates there would overwrite a channel the material
    reads (a toon face mask, a hair highlight, an alpha). With none of Lightmass's 4 channels
    free, no lightmap UVs are generated: Unreal would point the mesh's lightmap at channel 3
    whatever this set, a channel the file uses."""
    subsystem = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    levels = range(subsystem.get_lod_count(mesh))
    authored = MANIFEST.get("lightmap")
    if authored:
        for level in levels:
            settings = subsystem.get_lod_build_settings(mesh, level)
            settings.set_editor_property("generate_lightmap_u_vs", False)
            subsystem.set_lod_build_settings(mesh, level, settings)
        mesh.set_editor_property("light_map_coordinate_index", authored["uv_index"])
        mesh.set_editor_property("light_map_resolution", authored["resolution"])
        return
    free = max([subsystem.get_num_uv_channels(mesh, level) for level in levels] or [0])
    for level in levels:
        settings = subsystem.get_lod_build_settings(mesh, level)
        if free < LIGHTMASS_UV_CHANNELS:
            # On: an earlier import of more channels may have turned it off, and a reimport keeps that.
            settings.set_editor_property("generate_lightmap_u_vs", True)
            settings.set_editor_property("dst_lightmap_index", free)
        else:
            settings.set_editor_property("generate_lightmap_u_vs", False)
        subsystem.set_lod_build_settings(mesh, level, settings)
    if free < LIGHTMASS_UV_CHANNELS:
        mesh.set_editor_property("light_map_coordinate_index", free)
    else:
        unreal.log_warning("%s uses %d UV channels and Lightmass reads only channels 0 to %d: no lightmap UVs "
                           "generated (light it as a movable mesh)"
                           % (mesh.get_name(), free, LIGHTMASS_UV_CHANNELS - 1))


def add_bone_sockets(mesh):
    for socket in MANIFEST.get("sockets", []):
        if not socket.get("bone"):
            continue
        try:
            made = unreal.new_object(unreal.SkeletalMeshSocket, outer=mesh)
            made.set_editor_property("socket_name", socket["name"])
            made.set_editor_property("bone_name", socket["bone"])
            made.set_editor_property("relative_location", unreal.Vector(*socket["location"]))
            mesh.add_socket(made, False)
        except Exception as ex:
            unreal.log_warning("add socket %s to bone %s by hand (%s)" % (socket["name"], socket["bone"], ex))


def owned_track(name):
    """Whether a notify track is one this script fills: NOTIFY_TRACK, or NOTIFY_TRACK and a number."""
    name = str(name)
    head = NOTIFY_TRACK + " "
    return name == NOTIFY_TRACK or (name.startswith(head) and name[len(head):].isdigit())


def notify_tracks(events):
    """The events file's notifies (name, time, None) and windows (name, time, duration), each with
    the track it goes on: NOTIFY_TRACK, or NOTIFY_TRACK 2, 3 ... for one that starts when an earlier
    one does. Unreal moves a notify off a track that holds one at its time (within 1e-8 s), onto a
    track named by number, which a re-import could not tell from the user's own; here two starts
    under 1e-5 s apart are one time."""
    tracks = []
    placed = []
    entries = [(name, time, None) for name, time in events["notifies"]]
    entries += [(name, time, duration) for name, time, duration in events["windows"]]
    for name, time, duration in entries:
        start = float(time)
        number = 0
        while number < len(tracks) and any(abs(start - other) < 1e-5 for other in tracks[number]):
            number += 1
        if number == len(tracks):
            tracks.append([])
        tracks[number].append(start)
        track = NOTIFY_TRACK if number == 0 else "%s %d" % (NOTIFY_TRACK, number + 1)
        placed.append((name, time, duration, track))
    return placed


def add_notifies(sequence, events):
    """The move's markers and events as Montage Notifies named after them, its cancel windows as
    Montage Notify Windows (a montage's Play Montage node reports both by name), on the tracks
    notify_tracks gives. A re-import first removes the tracks this script made, and no others."""
    library = unreal.AnimationLibrary
    for track in list(library.get_animation_notify_track_names(sequence)):
        if owned_track(track):
            library.remove_animation_notify_track(sequence, track)
    for name, time, duration, track in notify_tracks(events):
        if not library.is_valid_anim_notify_track_name(sequence, track):
            library.add_animation_notify_track(sequence, track)
        if duration is None:
            made = library.add_animation_notify_event(sequence, track, time, unreal.AnimNotify_PlayMontageNotify)
        else:
            made = library.add_animation_notify_state_event(sequence, track, time, duration,
                                                            unreal.AnimNotify_PlayMontageNotifyWindow)
        made.set_editor_property("notify_name", name)


def import_animations(skeleton):
    """Each animation of the manifest, with its notifies and root motion: the sequences by action."""
    sequences = {}
    for animation in MANIFEST.get("animations", []):
        assets = _import(_path(animation["file"]), _fbx_options("animation", skeleton), DESTINATION + "/Animations")
        if not animation.get("events") and not animation.get("root_motion"):
            found = [asset for asset in assets if isinstance(asset, unreal.AnimSequence)]
            if found:
                sequences[animation["action"]] = found[0]
            continue
        sequence = _first(assets, unreal.AnimSequence)
        sequences[animation["action"]] = sequence
        if animation.get("root_motion"):
            sequence.set_editor_property("enable_root_motion", True)
        if animation.get("events"):
            add_notifies(sequence, EVENTS[animation["events"]])
        unreal.EditorAssetLibrary.save_loaded_asset(sequence)
    return sequences


def _combo_problem(data):
    """Why ``data`` (a combo file's) is not a combo a montage can be made of; None when it is."""
    if not isinstance(data.get("name"), str) or not data["name"]:
        return "its name is not a string"
    sections = data.get("sections")
    if not isinstance(sections, list) or not sections:
        return "it has no sections"
    for k, section in enumerate(sections):
        if not isinstance(section, dict) or not all(isinstance(section.get(key), str) and section[key]
                                                    for key in ("name", "action")):
            return "its section %d has no name or no action" % k
    return None


def _combos():
    """The combo files beside this script (``AGENT_COMBO``), by file name. One this script cannot
    read is passed over with a warning naming it."""
    found = {}
    for name in sorted(os.listdir(FOLDER)):
        if not name.endswith(".json"):
            continue
        try:
            with open(_path(name), encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or data.get("format") != "AGENT_COMBO":
            continue
        problem = _combo_problem(data)
        if problem is not None:
            unreal.log_warning("%s is not a combo this script can read (%s): no montage is made from it"
                               % (name, problem))
            continue
        found[name] = data
    return found


def make_montages(sequences):
    """A montage ``AM_<name>`` for each combo file beside this script: a section per step, each
    playing its animation, none leading on to another (gameplay jumps in the cancel windows). The
    engine's Python can make a montage (AnimMontageFactory) but not give it sections: those take the
    BlenderAgentRuntime plugin's AgentMontageLibrary; without it no montage is made (the script says
    so). A montage already there is laid out again."""
    made = []
    for file, combo in _combos().items():
        name = "AM_" + combo["name"]
        steps = [sequences.get(section["action"]) for section in combo["sections"]]
        missing = sorted({section["action"] for section, step in zip(combo["sections"], steps) if step is None})
        if missing:
            unreal.log_warning("%s was not made: %s plays animations this export has not: %s" % (name, file, missing))
            continue
        library = getattr(unreal, "AgentMontageLibrary", None)
        if library is None:
            unreal.log_warning("%s was not made: enable BlenderAgent's BlenderAgentRuntime plugin "
                               "(tools/agent/unreal/Plugins) for a montage with a section per step (the steps and "
                               "their cancel windows are in %s)" % (name, file))
            continue
        path = DESTINATION + "/" + name
        montage = unreal.load_asset(path) if unreal.EditorAssetLibrary.does_asset_exist(path) else None
        if montage is not None and not isinstance(montage, unreal.AnimMontage):
            unreal.log_warning("%s was not made: %s is another kind of asset" % (name, path))
            continue
        if montage is None:
            factory = unreal.AnimMontageFactory()
            factory.set_editor_property("source_animation", steps[0])
            montage = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, DESTINATION, unreal.AnimMontage,
                                                                              factory)
        sections = [section["name"] for section in combo["sections"]]
        if montage is None or not library.set_sections(montage, steps, sections):
            unreal.log_warning("%s: its sections were not laid out (see the warning above)" % name)
            continue
        unreal.EditorAssetLibrary.save_loaded_asset(montage)
        unreal.log("%s: montage %s with sections %s" % (MANIFEST["name"], path, sections))
        made.append(montage)
    return made


def _material_instance(name, parent):
    if unreal.EditorAssetLibrary.does_asset_exist(DESTINATION + "/" + name):
        instance = unreal.load_asset(DESTINATION + "/" + name)
    else:
        instance = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            name, DESTINATION, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    unreal.MaterialEditingLibrary.set_material_instance_parent(instance, parent)
    return instance


def _assign(mesh, kind, instance):
    if kind == "static":
        mesh.set_material(0, instance)
    else:
        materials = list(mesh.get_editor_property("materials"))
        if materials:
            materials[0].set_editor_property("material_interface", instance)
            mesh.set_editor_property("materials", materials)


def make_material_instance(textures, mesh, kind):
    if not PARENT_MATERIAL or not textures:
        return None
    parent = unreal.load_asset(PARENT_MATERIAL)
    if parent is None:
        unreal.log_warning("no material at %s: no material instance made" % PARENT_MATERIAL)
        return None
    instance = _material_instance("MI_" + MANIFEST["name"], parent)
    for key, parameter in (("BC", "BaseColor"), ("N", "Normal"), ("ORM", "ORM")):
        if key in textures:
            unreal.MaterialEditingLibrary.set_material_instance_texture_parameter_value(
                instance, parameter, textures[key])
    unreal.EditorAssetLibrary.save_loaded_asset(instance)
    _assign(mesh, kind, instance)
    return instance


def _slot_key(name):
    """A material or slot name as compared: Unreal may rewrite characters an FBX name carries."""
    return "".join(c if c.isalnum() else "_" for c in str(name)).lower()


def _cut_by_alpha(instance, cut):
    """Blend mode Masked, clip 0.5, where the contract's alpha cuts the surface (the master is
    opaque); the master's own otherwise."""
    overrides = instance.get_editor_property("base_property_overrides")
    overrides.set_editor_property("override_blend_mode", cut)
    overrides.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED if cut else unreal.BlendMode.BLEND_OPAQUE)
    overrides.set_editor_property("override_opacity_mask_clip_value", cut)
    overrides.set_editor_property("opacity_mask_clip_value", 0.5)
    instance.set_editor_property("base_property_overrides", overrides)


def _cut(contract):
    """Whether ``contract``'s alpha cuts the surface: an attribute's or the base colour's."""
    flags = contract["flags"]
    return bool(flags.get("AlphaFromAttribute", False)) or bool(flags.get("AlphaFromBaseColor", False))


def _toon_instance(name, contract, parent, by_file):
    """Material instance ``name`` of ``parent`` with every parameter of ``contract``, cut by its
    alpha when ``AlphaFromAttribute`` or ``AlphaFromBaseColor`` is set."""
    library = unreal.MaterialEditingLibrary
    instance = _material_instance(name, parent)
    for key, entry in contract["textures"].items():
        texture = by_file.get(entry["file"])
        if texture is None:
            unreal.log_warning("toon texture %s (%s) was not imported" % (key, entry["file"]))
            continue
        library.set_material_instance_texture_parameter_value(instance, key, texture)
    for key, value in contract["scalars"].items():
        library.set_material_instance_scalar_parameter_value(instance, key, float(value))
    for key, value in contract["vectors"].items():
        library.set_material_instance_vector_parameter_value(instance, key, unreal.LinearColor(*value))
    for key, value in contract["flags"].items():
        library.set_material_instance_static_switch_parameter_value(instance, key, bool(value))
    _cut_by_alpha(instance, _cut(contract))
    library.update_material_instance(instance)
    unreal.EditorAssetLibrary.save_loaded_asset(instance)
    return instance


def _outline_instance(name, contract, parent, by_file):
    """Material instance ``name`` of ``parent`` with ``contract``'s outline width and colour, cut
    where its surface is (``AlphaFromAttribute``, ``AlphaUV``; ``AlphaFromBaseColor`` and its
    ``BaseColor`` texture)."""
    library = unreal.MaterialEditingLibrary
    outline = _material_instance(name, parent)
    library.set_material_instance_scalar_parameter_value(outline, "AlphaUV", float(contract["scalars"].get("AlphaUV", -1.0)))
    library.set_material_instance_static_switch_parameter_value(
        outline, "AlphaFromAttribute", bool(contract["flags"].get("AlphaFromAttribute", False)))
    from_base = bool(contract["flags"].get("AlphaFromBaseColor", False))
    library.set_material_instance_static_switch_parameter_value(outline, "AlphaFromBaseColor", from_base)
    base = by_file.get(contract["textures"].get("BaseColor", {}).get("file"))
    if from_base and base is not None:
        library.set_material_instance_texture_parameter_value(outline, "BaseColor", base)
    library.set_material_instance_scalar_parameter_value(outline, "OutlineWidth",
                                                         float(contract["scalars"]["OutlineWidth"]))
    library.set_material_instance_vector_parameter_value(outline, "OutlineColor",
                                                         unreal.LinearColor(*contract["vectors"]["OutlineColor"]))
    library.update_material_instance(outline)
    unreal.EditorAssetLibrary.save_loaded_asset(outline)
    return outline


#: The toon contract's parameter groups and the kinds the material library lists them by.
TOON_KINDS = {"scalars": "scalar", "vectors": "vector", "textures": "texture", "flags": "static_switch"}


def _master_lacks(parent, contracts):
    """The parameters of ``contracts`` (the toon contract and its materials' entries) the master
    ``parent`` does not declare: it was built before them, and an instance's values for them do
    nothing."""
    library = unreal.MaterialEditingLibrary
    names = {kind: {str(n) for n in getattr(library, "get_%s_parameter_names" % kind)(parent)}
             for kind in TOON_KINDS.values()}
    return sorted({key for contract in contracts for group, kind in TOON_KINDS.items()
                   for key in contract.get(group, {}) if key not in names[kind]})


def make_toon_instances(textures, mesh, kind):
    """Every material slot of the mesh gets a toon material instance of TOON_MATERIAL: the one its
    material's entry in TOON["materials"] names, with that entry's parameters (MI_<name>, the
    asset's own, for the primary mesh's materials and any slot the contract does not name), and
    <instance>_Outline of OUTLINE_MATERIAL as the slot's overlay. Returns MI_<name>; None
    without the master."""
    parent = unreal.load_asset(TOON_MATERIAL)
    if parent is None:
        unreal.log_warning("no toon master at %s: keeping the PBR material instance" % TOON_MATERIAL)
        return None
    lacking = _master_lacks(parent, [TOON] + list(TOON.get("materials", {}).values()))
    if lacking:
        unreal.log_warning("%s declares no %s: it was built before them, so their values do nothing; run "
                           "build_toon_master.py again" % (TOON_MATERIAL, ", ".join(lacking)))
    outline_parent = unreal.load_asset(OUTLINE_MATERIAL)
    if outline_parent is None:
        unreal.log_warning("no outline master at %s: no outline overlay" % OUTLINE_MATERIAL)
    by_file = {MANIFEST["textures"][key]: texture for key, texture in textures.items()}
    primary = dict(TOON, instance="MI_" + MANIFEST["name"])
    entries = {_slot_key(material): entry for material, entry in TOON.get("materials", {}).items()}
    made = {}

    def pair(entry):
        name = entry["instance"]
        if name not in made:
            outline = (None if outline_parent is None
                       else _outline_instance(name + "_Outline", entry, outline_parent, by_file))
            made[name] = (_toon_instance(name, entry, parent, by_file), outline)
        return made[name]

    instance = pair(primary)[0]
    slots_property = "static_materials" if kind == "static" else "materials"
    slots = list(mesh.get_editor_property(slots_property))
    for slot in slots:
        own, outline = pair(entries.get(_slot_key(slot.get_editor_property("material_slot_name")), primary))
        slot.set_editor_property("material_interface", own)
        if outline is not None:
            try:  # 5.9: an overlay per material slot
                slot.set_editor_property("overlay_material_interface", outline)
            except Exception as ex:  # not exposed the same way in every 5.x release
                unreal.log_warning("set the overlay material of %s to %s by hand (%s)"
                                   % (mesh.get_name(), outline.get_name(), ex))
    mesh.set_editor_property(slots_property, slots)
    return instance


def make_physics_asset(mesh):
    """The physics asset the FBX importer made from the mesh's bones (``<mesh>_PhysicsAsset``):
    Unreal 5.9 imports FBX through Interchange, whose reading of these options never makes one.
    A mesh that has one (a re-import) keeps it."""
    if mesh.get_editor_property("physics_asset") is not None:
        return
    asset = unreal.SkeletalMeshEditorSubsystem.create_physics_asset(mesh, True)
    if asset is None:
        unreal.log_warning("%s: Unreal made no physics asset (see LogSkeletalMeshEditorSubsystem)" % mesh.get_name())
        return
    unreal.EditorAssetLibrary.save_loaded_asset(asset)


def apply_ragdoll(mesh):
    """The ragdoll JSON's bodies and joints on the mesh's physics asset, in place of those Unreal
    made, through BlenderAgent's BlenderAgentRuntime plugin (AgentPhysicsLibrary: Unreal 5.9's
    Python cannot add, remove or shape physics bodies), then the asset saved. Whether it was
    applied: not without the JSON, the asset or the plugin, nor when the plugin refuses the JSON
    (an error: its reason is in LogAgentPhysics)."""
    relative = MANIFEST.get("physics")
    library = getattr(unreal, "AgentPhysicsLibrary", None)
    if not relative or library is None or mesh.get_editor_property("physics_asset") is None:
        return False
    asset = library.build_physics_asset(mesh, _path(relative))
    if asset is None:
        unreal.log_error("%s: the BlenderAgentRuntime plugin refused %s: the physics asset is Unreal's own (the "
                         "reason is in LogAgentPhysics)" % (MANIFEST["name"], relative))
        return False
    unreal.EditorAssetLibrary.save_loaded_asset(asset)
    unreal.log("%s: the physics asset holds %s's bodies and joints" % (MANIFEST["name"], relative))
    return True


def report_physics(mesh, applied):
    """A ragdoll JSON not applied, the script says why: the mesh has no physics asset, or BlenderAgent's
    BlenderAgentRuntime plugin is missing and the mesh keeps the physics asset Unreal made on import
    (Unreal 5.9's Python cannot shape physics bodies). A refusal by the plugin is ``apply_ragdoll``'s
    error."""
    if not MANIFEST.get("physics") or applied:
        return
    asset = mesh.get_editor_property("physics_asset")
    if asset is None:
        unreal.log_warning("%s: %s was not applied: %s has no physics asset" % (MANIFEST["name"], MANIFEST["physics"],
                                                                                 mesh.get_name()))
    elif getattr(unreal, "AgentPhysicsLibrary", None) is None:
        unreal.log_warning("%s: %s was not applied: the physics asset %s is Unreal's own (enable BlenderAgent's "
                           "BlenderAgentRuntime plugin, tools/agent/unreal/Plugins, to build it from the JSON)"
                           % (MANIFEST["name"], MANIFEST["physics"], asset.get_path_name()))


def import_springs():
    """The springs data asset ``DA_<name>_Springs``, for the Spring Bones (BlenderAgent) AnimGraph
    node, imported from the springs JSON with the BlenderAgentRuntime plugin's factory; None
    without springs, or without the plugin (then the script says so)."""
    relative = MANIFEST.get("springs")
    if not relative:
        return None
    factory = getattr(unreal, "AgentSpringDataFactory", None)
    if factory is None:
        unreal.log_warning("%s: %s was not imported: enable BlenderAgent's BlenderAgentRuntime plugin "
                           "(tools/agent/unreal/Plugins) for its springs asset and AnimGraph node"
                           % (MANIFEST["name"], relative))
        return None
    name = "DA_%s_Springs" % MANIFEST["name"]
    (asset,) = _import(_path(relative), name=name, factory=factory())
    unreal.log("%s: springs in %s/%s (the Spring Bones (BlenderAgent) AnimGraph node uses it)"
               % (MANIFEST["name"], DESTINATION, name))
    return asset


def make_post_process(mesh, springs):
    """``ABP_<name>_Post``, an Anim Blueprint holding the Spring Bones (BlenderAgent) node with the
    springs asset, made the mesh's post-process Anim Blueprint by BlenderAgent's
    BlenderAgentRuntime plugin (AgentAnimGraphLibrary: 5.9's Python cannot add AnimGraph nodes),
    so the springs run on every instance of the mesh without wiring; both saved. None without
    springs or the plugin (``import_springs`` says which), or when the plugin refuses (an error:
    its reason is in LogAgentAnimGraph). With no springs in the export at all, the one an earlier
    import set is taken off the mesh (``drop_post_process``)."""
    if not MANIFEST.get("springs"):
        drop_post_process(mesh)
        return None
    library = getattr(unreal, "AgentAnimGraphLibrary", None)
    if springs is None or library is None:
        return None
    blueprint = library.make_post_process_blueprint(mesh, springs)
    if blueprint is None:
        unreal.log_error("%s: the BlenderAgentRuntime plugin made no post-process Anim Blueprint for the springs "
                         "(the reason is in LogAgentAnimGraph)" % MANIFEST["name"])
        return None
    unreal.EditorAssetLibrary.save_loaded_asset(blueprint)
    unreal.EditorAssetLibrary.save_loaded_asset(mesh)
    unreal.log("%s: the springs run in the mesh's post-process Anim Blueprint ABP_%s_Post"
               % (MANIFEST["name"], MANIFEST["name"]))
    for other in springs_elsewhere(springs, blueprint):
        unreal.log_warning("%s: %s also runs these springs (a Spring Bones node wired by hand, gap list 5's way): "
                           "with ABP_%s_Post they run twice, so take the node out of %s"
                           % (MANIFEST["name"], other, MANIFEST["name"], other))
    return blueprint


def drop_post_process(mesh):
    """The springs' post-process Anim Blueprint an earlier import set on ``mesh`` taken off it, and
    the mesh saved: a re-export without springs would leave them running, as Unreal's import keeps
    the mesh's settings. It is ``ABP_<name>_Post``, ``<name>`` the mesh's name without a leading SK_
    (as BlenderAgent's plugin names it); the blueprint itself stays, and another one on the mesh is
    the game's own, left as it is."""
    name = mesh.get_name()
    if name.startswith("SK_"):
        name = name[len("SK_"):]
    current = mesh.get_editor_property("post_process_anim_blueprint")
    if current is None or current.get_name() != "ABP_%s_Post_C" % name:
        return
    mesh.set_editor_property("post_process_anim_blueprint", None)
    unreal.EditorAssetLibrary.save_loaded_asset(mesh)
    unreal.log("%s: no springs, so the mesh no longer runs ABP_%s_Post (the blueprint is kept)" % (MANIFEST["name"], name))


def springs_elsewhere(springs, blueprint):
    """The packages of the Anim Blueprints besides ``blueprint`` that reference ``springs`` (a
    Spring Bones node wired by hand, gap list 5's way), sorted: with the post-process Anim
    Blueprint they would run the springs twice."""
    registry = unreal.AssetRegistryHelpers.get_asset_registry()
    own = blueprint.get_path_name().split(".")[0]
    found = []
    package = springs.get_path_name().split(".")[0]
    for name in registry.get_referencers(package, unreal.AssetRegistryDependencyOptions()) or []:
        name = str(name)
        if name != own and any(str(data.asset_class_path.asset_name) == "AnimBlueprint"
                               for data in registry.get_assets_by_package_name(name) or []):
            found.append(name)
    return sorted(found)


def apply_cloth(mesh):
    """Each cloth of the cloth JSON bound to its material's section at its LOD (the slot found as
    Unreal names it, ``_slot_key``: it rewrites a '.' or space in an FBX name), its max distances
    and backstops painted from the file's points and its preset applied, by BlenderAgent's
    BlenderAgentRuntime plugin (AgentClothLibrary: 5.9's Python cannot make cloth); the mesh saved.
    How many were bound: a cloth the plugin refuses is an error (its reason is in LogAgentCloth);
    without the plugin the script says the file was not applied. A file that cannot be read, or a
    cloth in it the export would never write (a point not of 3 numbers, a value missing), is an
    error naming it, and the import goes on without it: the other cloths, the toon instances and
    the final save are still made. The clothing an earlier import made on a slot the file does not
    name (with no cloth file, on any slot) is removed first, as Unreal's import keeps a mesh's old
    bindings; with a file that cannot be read, nothing is."""
    relative = MANIFEST.get("cloth")
    library = getattr(unreal, "AgentClothLibrary", None)
    if not relative:
        removed = library.remove_cloth_except(mesh, []) if library is not None else 0
        if removed > 0:
            unreal.EditorAssetLibrary.save_loaded_asset(mesh)
            unreal.log("%s: no cloth: the clothing an earlier import made on %d section(s) was removed"
                       % (MANIFEST["name"], removed))
        return 0
    if library is None:
        unreal.log_warning("%s: %s was not applied: enable BlenderAgent's BlenderAgentRuntime plugin "
                           "(tools/agent/unreal/Plugins) to make its cloth" % (MANIFEST["name"], relative))
        return 0
    try:
        with open(_path(relative), encoding="utf-8") as handle:
            cloths = json.load(handle)["cloths"]
        if not isinstance(cloths, list):
            raise ValueError("its cloths are %s, not a list" % type(cloths).__name__)
    except Exception as ex:  # noqa: BLE001 (missing, no JSON, no cloths: the import goes on without cloth)
        unreal.log_error("%s: %s could not be read, so no cloth was made: %s: %s"
                         % (MANIFEST["name"], relative, type(ex).__name__, ex))
        return 0
    slots = {}
    for slot in mesh.get_editor_property("materials"):
        name = slot.get_editor_property("material_slot_name")
        slots.setdefault(_slot_key(name), name)
    kept = [slots.get(_slot_key(cloth["material"]), cloth["material"]) for cloth in cloths
            if isinstance(cloth, dict) and isinstance(cloth.get("material"), str)]
    removed = max(library.remove_cloth_except(mesh, kept), 0)
    if removed:
        unreal.log("%s: the clothing an earlier import made on %d section(s) %s does not name was removed"
                   % (MANIFEST["name"], removed, relative))
    bound = 0
    for index, cloth in enumerate(cloths):
        try:
            points = []
            for point in cloth["points"]:
                if len(point) != 3:
                    raise ValueError("a point holds %d numbers, not 3" % len(point))
                points.append(unreal.Vector(*[float(c) for c in point]))
            # As roundtrip.expected reads it: no LOD or null is 0, a whole number written as a float is it.
            lod = cloth.get("lod")
            lod = 0 if lod is None else lod
            if isinstance(lod, float) and lod.is_integer():
                lod = int(lod)
            if isinstance(lod, bool) or not isinstance(lod, int) or lod < 0:
                raise ValueError("its lod %r is not a whole number 0 or above" % (cloth.get("lod"),))
            arguments = (lod, slots.get(_slot_key(cloth["material"]), cloth["material"]), points,
                         [float(v) for v in cloth["max_distance"]], [float(v) for v in cloth["backstop"]],
                         str(cloth["preset"]))
        except Exception as ex:  # noqa: BLE001 (a cloth the export would never write: the others are still made)
            unreal.log_error("%s: cloths[%d] of %s was not made, the export would never write it: %s: %s"
                             % (MANIFEST["name"], index, relative, type(ex).__name__, ex))
            continue
        if library.create_cloth_from_mask(mesh, *arguments):
            bound += 1
        else:
            unreal.log_error("%s: the BlenderAgentRuntime plugin refused the cloth of %s in %s (the reason is in "
                             "LogAgentCloth)" % (MANIFEST["name"], cloth["material"], relative))
    if bound or removed:
        unreal.EditorAssetLibrary.save_loaded_asset(mesh)
    if bound:
        unreal.log("%s: %d cloth(s) of %s bound" % (MANIFEST["name"], bound, relative))
    return bound


def main():
    kind = MANIFEST["kind"]
    textures = import_textures()
    mesh_file = next(entry for entry in MANIFEST["files"] if entry["role"] == "mesh")
    assets = _import(_path(mesh_file["path"]), _fbx_options(kind))
    mesh = _first(assets, unreal.StaticMesh if kind == "static" else unreal.SkeletalMesh)
    set_lods(mesh, kind)
    if kind == "static":
        set_lightmap_channel(mesh)
    if kind == "skeletal":
        add_bone_sockets(mesh)
        sequences = import_animations(mesh.get_editor_property("skeleton"))
        make_montages(sequences)
        make_physics_asset(mesh)
        report_physics(mesh, apply_ragdoll(mesh))
        make_post_process(mesh, import_springs())
        apply_cloth(mesh)
    if TOON is None or make_toon_instances(textures, mesh, kind) is None:
        make_material_instance(textures, mesh, kind)
    unreal.EditorAssetLibrary.save_loaded_asset(mesh)
    unreal.log("imported %s into %s" % (MANIFEST["name"], DESTINATION))


main()
'''


def unreal_script(manifest: Mapping[str, Any], folder: str, toon: Mapping[str, Any] | None = None,
                  events: Mapping[str, Mapping[str, Any]] | None = None) -> str:
    """The import script for ``manifest`` (written to ``folder``), as text; with ``toon`` (the
    toon contract), it makes the toon material instances; ``events`` are the animations' events
    files (``AGENT_EVENTS``) by name, whose notifies it adds."""
    notifies = {file: {"notifies": [(n["name"], n["time"]) for n in data["notifies"]],
                       "windows": [(w["name"], w["time"], w["duration"]) for w in data["windows"]]}
                for file, data in (events or {}).items()}
    values = {
        "NAME": str(manifest["name"]),
        "FOLDER": repr(folder),
        "TOON": "None" if toon is None else pprint.pformat(dict(toon), width=100, sort_dicts=False),
        "MANIFEST": pprint.pformat(dict(manifest), width=100, sort_dicts=False),
        "EVENTS": pprint.pformat(notifies, width=100, sort_dicts=False),
    }
    # One pass, so nothing a value holds is taken for a placeholder.
    return re.sub(r"@(NAME|FOLDER|TOON|MANIFEST|EVENTS)@", lambda match: values[match.group(1)], _TEMPLATE)


# Unreal's Python API (5.9) as read from its source; the script is generated and compiled here, run
# by tools/agent/validate_gap5_ue.py.
_SEQUENCE_TEMPLATE = '''"""
Build the Level Sequence @ASSET@ in Unreal Editor 5 from @FILE@ beside this script: a spawnable
CineCameraActor per shot (its focal length, filmback and keys), a camera cut per shot, and per
character a spawnable SkeletalMeshActor, placed, playing its animations. Written by Blender's
agent.cinematic.export_sequence. Run the characters' own import scripts first, then this one in the
Unreal Editor (Python Editor Script Plugin enabled): py "<this file>". Run again, it lays the
sequence out afresh.
"""

import json
import os

import unreal

#: Content folder the Level Sequence goes to, and its name.
DESTINATION = "/Game/Cinematics"
ASSET = @ASSET_REPR@
#: The folder holding the sequence file (this script's own when run as a file).
FOLDER = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else @FOLDER@
SEQUENCE_FILE = @FILE_REPR@
TRANSFORM = ("Location.X", "Location.Y", "Location.Z", "Rotation.X", "Rotation.Y", "Rotation.Z")


def load():
    """The sequence file (AGENT_SEQUENCE)."""
    with open(os.path.join(FOLDER, SEQUENCE_FILE), encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict) or data.get("format") != "AGENT_SEQUENCE":
        raise RuntimeError("%s is not a sequence file (AGENT_SEQUENCE)" % SEQUENCE_FILE)
    return data


def level_sequence():
    """The Level Sequence ASSET: made, or emptied when it is there."""
    path = DESTINATION + "/" + ASSET
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        sequence = unreal.load_asset(path)
        if not isinstance(sequence, unreal.LevelSequence):
            raise RuntimeError("%s is another kind of asset" % path)
        for binding in sequence.get_bindings():
            binding.remove()
        for track in sequence.get_tracks():
            sequence.remove_track(track)
        return sequence
    return unreal.AssetToolsHelpers.get_asset_tools().create_asset(ASSET, DESTINATION, unreal.LevelSequence,
                                                                   unreal.LevelSequenceFactoryNew())


def spawnable(sequence, kind, name):
    """A binding that spawns an actor of ``kind``, named ``name``. 5.9's LevelSequenceEditorSubsystem
    call needs the sequence open in Sequencer; the sequence's own (deprecated in 5.5) does not."""
    binding = unreal.MovieSceneSequenceExtensions.add_spawnable_from_class(sequence, kind)
    binding.set_display_name(name)
    return binding


def key_transform(binding, keys, first, last):
    """A transform track over ``first`` to ``last``: each key ``[frame, x, y, z, forward (3), up (3)]``
    its place and the rotation its forward (the actor's X) and up (its Z) make."""
    track = binding.add_track(unreal.MovieScene3DTransformTrack)
    section = track.add_section()
    section.set_range(first, last + 1)
    channels = {str(channel.channel_name): channel for channel in section.get_all_channels()}
    previous = None
    for key in keys:
        rotation = unreal.MathLibrary.make_rot_from_xz(unreal.Vector(*key[4:7]), unreal.Vector(*key[7:10]))
        angles = [rotation.roll, rotation.pitch, rotation.yaw]
        if previous is not None:  # never the long way round between two frames
            angles = [a + 360.0 * round((p - a) / 360.0) for a, p in zip(angles, previous)]
        previous = angles
        time = unreal.FrameNumber(int(key[0]))
        for name, value in zip(TRANSFORM, list(key[1:4]) + angles):
            channels[name].add_key(time, value)
    return section


def add_camera(sequence, shot):
    """A shot's camera: a spawnable CineCameraActor with its lens and sensor, keyed."""
    binding = spawnable(sequence, unreal.CineCameraActor, shot["camera"])
    # The template is a property copy of a new actor: its camera_component is the copy's, while
    # get_cine_camera_component() still names the original's, discarded (None here).
    camera = binding.get_object_template().get_editor_property("camera_component")
    filmback = camera.get_editor_property("filmback")
    filmback.set_editor_property("sensor_width", shot["sensor"][0])
    filmback.set_editor_property("sensor_height", shot["sensor"][1])
    camera.set_editor_property("filmback", filmback)
    camera.set_editor_property("current_focal_length", shot["focal_length"])
    key_transform(binding, shot["keys"], shot["start"], shot["end"])
    return binding


def find_asset(folder, stem, kind, others=()):
    """The asset of ``kind`` in ``folder`` named after a file's stem: the one of that very name, else
    one Unreal named with the take's name added (``<stem>_<take>``) that no longer stem among
    ``others`` (the actor's other files) names: A_Walk_Fast is not a take of A_Walk."""
    longer = [other for other in others if other != stem and other.startswith(stem + "_")]
    exact, takes = [], []
    for path in sorted(p.split(".")[0] for p in unreal.EditorAssetLibrary.list_assets(folder, recursive=False)):
        leaf = path.rsplit("/", 1)[-1]
        if leaf == stem:
            exact.append(path)
        elif leaf.startswith(stem + "_") and not any(leaf == o or leaf.startswith(o + "_") for o in longer):
            takes.append(path)
    for path in exact + takes:
        asset = unreal.load_asset(path)
        if isinstance(asset, kind):
            return asset
    return None


def add_actor(sequence, actor, first, last):
    """A character: a spawnable SkeletalMeshActor with its mesh, placed, and a skeletal animation
    section per animation over its own frames; None (and a warning) when its mesh is not imported."""
    mesh = find_asset(actor["destination"], actor["mesh"], unreal.SkeletalMesh)
    if mesh is None:
        unreal.log_warning("%s: no skeletal mesh %s in %s: run its character's import script first"
                           % (actor["name"], actor["mesh"], actor["destination"]))
        return None
    binding = spawnable(sequence, unreal.SkeletalMeshActor, actor["name"])
    component = binding.get_object_template().get_editor_property("skeletal_mesh_component")
    component.set_editor_property("skeletal_mesh_asset", mesh)
    key_transform(binding, [[first] + actor["location"] + actor["forward"] + actor["up"]], first, last)
    track = binding.add_track(unreal.MovieSceneSkeletalAnimationTrack)
    for animation in actor["animations"]:
        clip = find_asset(actor["destination"] + "/Animations", animation["file"], unreal.AnimSequence,
                          [other["file"] for other in actor["animations"]])
        if clip is None:
            unreal.log_warning("%s: no animation %s in %s/Animations: run its character's import script first"
                               % (actor["name"], animation["file"], actor["destination"]))
            continue
        section = track.add_section()
        section.set_range(animation["start"], animation["end"] + 1)
        params = section.get_editor_property("params")
        params.set_editor_property("animation", clip)
        section.set_editor_property("params", params)
    return binding


def cut_ranges(shots):
    """Each shot's camera cut: from its first frame to the next shot's first (through a gap the
    earlier camera stays on, as Blender's camera markers keep it), the last to the frame after its
    end."""
    return [(shot["start"], shots[k + 1]["start"] if k + 1 < len(shots) else shot["end"] + 1)
            for k, shot in enumerate(shots)]


def main():
    data = load()
    sequence = level_sequence()
    sequence.set_display_rate(unreal.FrameRate(*data["rate"]))
    first, last = data["frames"]
    sequence.set_playback_start(first)
    sequence.set_playback_end(last + 1)
    cuts = sequence.add_track(unreal.MovieSceneCameraCutTrack)
    for shot, (start, end) in zip(data["shots"], cut_ranges(data["shots"])):
        binding = add_camera(sequence, shot)
        cut = cuts.add_section()
        cut.set_range(start, end)
        cut.set_camera_binding_id(sequence.get_binding_id(binding))
    actors = [actor for actor in data["actors"] if add_actor(sequence, actor, first, last) is not None]
    unreal.EditorAssetLibrary.save_loaded_asset(sequence)
    unreal.log("%s: Level Sequence %s/%s, %d shots and %d actors" % (data["name"], DESTINATION, ASSET,
                                                                    len(data["shots"]), len(actors)))


main()
'''


def sequence_script(name: str, file: str, folder: str) -> str:
    """The Unreal script building the Level Sequence ``LS_<name>`` (any character but a letter,
    digit or ``_`` made ``_``: an asset name) from the sequence file ``file``
    (``agent.cinematic.export_sequence``'s, in ``folder``), as text."""
    asset = "LS_" + re.sub(r"[^A-Za-z0-9_]", "_", name)
    # Values go into the script as literals (repr), or made safe for its docstring.
    values = {"ASSET": asset, "ASSET_REPR": repr(asset), "FOLDER": repr(folder),
              "FILE": re.sub(r"[^A-Za-z0-9_.-]", "_", file), "FILE_REPR": repr(file)}
    # One pass, so nothing a value holds is taken for a placeholder.
    return re.sub(r"@(ASSET_REPR|ASSET|FOLDER|FILE_REPR|FILE)@", lambda match: values[match.group(1)],
                  _SEQUENCE_TEMPLATE)

# Unreal's Python API (5.9) as read from its source (SubobjectDataSubsystem, InstancedStaticMeshComponent).
_LAYOUT_TEMPLATE = '''"""
Place the instances of @FILE@ (beside this script) in the open Unreal level: per cell of its grid
an actor @NAME@_<x>_<y> at the cell's corner, holding one Hierarchical Instanced Static Mesh
component per asset with an instance per placement. Each asset's static mesh loads from the path
the layout's "content" names, where that asset's own import script (beside its manifest, written
by Blender's agent.export.export_asset) puts it: import the assets first. Written by Blender's
agent.export.layout.export_layout. Run it in the Unreal Editor (Python Editor Script Plugin
enabled): py "<this file>". Run again, it places them again: delete the earlier actors first.

The actors and their components are Static, as level geometry is: the HLOD builder merges only
Static components, and a Static component cannot sit under the Movable root a spawned actor has.
"""

import unreal

NAME = @NAME_REPR@
LAYOUT = @LAYOUT@


def _component(subsystem, root, mesh):
    """A Hierarchical Instanced Static Mesh component showing ``mesh``, added under ``root``."""
    library = unreal.SubobjectDataBlueprintFunctionLibrary
    params = unreal.AddNewSubobjectParams(parent_handle=root,
                                          new_class=unreal.HierarchicalInstancedStaticMeshComponent)
    handle, reason = subsystem.add_new_subobject(params)
    if not library.is_handle_valid(handle):
        raise RuntimeError("%s: no component added for %s (%s)" % (NAME, mesh.get_name(), reason))
    component = library.get_object(library.get_data(handle))
    component.set_mobility(unreal.ComponentMobility.STATIC)  # its root was made Static first
    component.set_static_mesh(mesh)
    return component


def _transform(placement):
    moved = placement["transform"]
    x, y, z, w = moved["rotation"]
    return unreal.Transform(location=unreal.Vector(*moved["location"]), rotation=unreal.Quat(x, y, z, w).rotator(),
                            scale=unreal.Vector(*moved["scale"]))


def main():
    meshes = {}
    for asset, path in sorted(LAYOUT["content"].items()):
        meshes[asset] = unreal.EditorAssetLibrary.load_asset(path)
        if meshes[asset] is None:
            unreal.log_warning("%s: %s is not in the project: run %s's import script first; its instances "
                               "are left out" % (NAME, path, asset))
    cells = {}
    for placement in LAYOUT["placements"]:
        if meshes.get(placement["asset"]) is not None:
            cells.setdefault(tuple(placement["cell"]), {}).setdefault(placement["asset"], []).append(
                _transform(placement))
    origins = {tuple(cell["cell"]): cell["origin"] for cell in LAYOUT["cells"]}
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    subsystem = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    placed = 0
    for cell in sorted(cells):
        origin = unreal.Vector(*origins[cell])
        actor = actors.spawn_actor_from_class(unreal.Actor, origin)
        actor.set_actor_label("%s_%d_%d" % (NAME, cell[0], cell[1]))
        actor.root_component.set_mobility(unreal.ComponentMobility.STATIC)
        root = subsystem.k2_gather_subobject_data_for_instance(actor)[0]
        components = {asset: _component(subsystem, root, meshes[asset]) for asset in sorted(cells[cell])}
        actor.set_actor_location(origin, False, False)  # its root at the cell's corner
        for asset, component in components.items():
            component.add_instances(cells[cell][asset], False, True)  # world-space transforms
            placed += len(cells[cell][asset])
    unreal.log("%s: placed %d instances in %d cells" % (NAME, placed, len(cells)))


main()
'''


def layout_script(layout: Mapping[str, Any], file_name: str, name: str) -> str:
    """The Unreal Editor script placing ``layout`` (``agent.export.layout``'s, written as
    ``file_name``), whose actors are named ``<name>_<x>_<y>``, as text. The names go into its
    docstring with anything but letters, digits, ``_``, ``.`` and ``-`` made ``_`` (a file name
    can hold quotes and line breaks, which would end the docstring)."""
    values = {
        "FILE": re.sub(r"[^A-Za-z0-9_.-]", "_", file_name),
        "NAME": re.sub(r"[^A-Za-z0-9_]", "_", name),
        "NAME_REPR": repr(name),
        "LAYOUT": pprint.pformat(dict(layout), width=100, sort_dicts=False),
    }
    return re.sub(r"@(FILE|NAME_REPR|NAME|LAYOUT)@", lambda match: values[match.group(1)], _LAYOUT_TEMPLATE)
