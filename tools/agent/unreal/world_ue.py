# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The Unreal Editor side of ``world.py`` (gap list 6, G67a), run headless by ``world.build`` with
``AGENT_UE_ARG_SPEC`` (``world.plan``'s plan, JSON), ``AGENT_UE_ARG_OUT`` (the record to write)
and ``AGENT_UE_ARG_MODE``:

- ``make``: delete the level at the plan's ``map`` if there is one, make it again from the plan's
  ``template``, load every actor, delete the template's landscape and HLOD actors, make the
  landscape from the heightmap and paint its layers, run the asset exports' import scripts, make
  the two HLOD layers and put them in the level's HLOD setup (``unreal.AgentWorldLibrary``), place
  the actors, and save. Record: ``map`` (None unless all of it was done), ``errors``,
  ``landscape``, ``layers``, ``imported``, ``setups`` (``set_hlod_layers``'s answer), ``actors``
  and ``placed``.
- ``read``: open the level, load every actor and read it back. Record: ``map``, ``errors``,
  ``partitioned``, ``landscape`` (``resolution``, ``bounds``, ``heights``: ``min`` and ``max``,
  and ``layers``: per target layer ``info`` (its layer info is in the level's folder) and
  ``mean``), ``placements`` (each placement actor's ``label``, ``hlod_layer``, ``meshes``:
  instances per mesh package, ``transforms``: per mesh package each instance's world ``location``,
  ``rotation``, a quaternion x, y, z, w, and ``scale``, ``mobility`` and ``bounds``: ``min`` and
  ``max``, its instanced components'), ``setups`` (``read_hlod_setups``'s) and ``hlod_actors``
  (each HLOD actor's ``label``, ``folder`` and ``bounds``, from its descriptor; ``loaded``, as the
  editor loaded it or else from its package (the editor loads no Instancing layer's spatially
  loaded HLOD actor), and what the loaded actor holds:
  ``meshes``, its static mesh components showing a mesh, and ``instances``, an instanced
  component's instances or 1 for each other).

The steps run on editor ticks: a level is deleted a few seconds after the editor starts, and
made again on a later tick. The record is written once, at the end, also after an error.
"""

import json
import os
import time
import traceback
from pathlib import Path

import unreal

SPEC = json.loads(Path(os.environ["AGENT_UE_ARG_SPEC"]).read_text(encoding="utf-8"))
OUT = os.environ["AGENT_UE_ARG_OUT"]
MODE = os.environ["AGENT_UE_ARG_MODE"]
#: Seconds after the start before the first step, and between steps.
SETTLE = 3.0

assets = unreal.EditorAssetLibrary
record = {"map": None, "errors": []}
state = {}


def say(message):
    """``message`` logged after ``world_ue:``."""
    unreal.log(f"world_ue: {message}")


def editor_world():
    """The editor's world: the level open in it."""
    return unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()


def descs():
    """The open level's World Partition actor descriptors: each actor it holds, loaded or not."""
    got = unreal.WorldPartitionBlueprintLibrary.get_actor_descs()
    return list(got[1] if isinstance(got, tuple) else got)


def class_of(desc):
    """The name of the native class of the actor ``desc`` describes."""
    return str(desc.get_editor_property("native_class").get_name())


def load_all():
    """Load every actor of the open partitioned level; their count."""
    found = descs()
    unreal.WorldPartitionBlueprintLibrary.load_actors([desc.get_editor_property("guid") for desc in found])
    return len(found)


def package(path):
    """An object path's package: ``/Game/A/SM_A.SM_A`` is ``/Game/A/SM_A``."""
    return path.split(".")[0]


# --------------------------------------------------------------------------------------------
# make


def delete_old():
    """The level at the plan's ``map`` deleted, if there is one; RuntimeError if it stays."""
    level = SPEC["map"]
    if assets.does_asset_exist(level):
        if not assets.delete_asset(level) or assets.does_asset_exist(level):
            raise RuntimeError(f"the earlier level {level} could not be deleted")
        say(f"deleted the earlier {level}")


def make_level():
    """The plan's ``map`` made again from its ``template``, every actor loaded, and the template's
    landscape and HLOD actors deleted; RuntimeError if Unreal makes no level, or the new one holds
    an earlier build's placements."""
    levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if not levels.new_level_from_template(SPEC["map"], SPEC["template"]):
        raise RuntimeError(f"no level made at {SPEC['map']} from {SPEC['template']}")
    stale = [str(desc.get_editor_property("label")) for desc in descs()
             if class_of(desc) == "Actor" and str(desc.get_editor_property("label")).startswith(f"{SPEC['name']}_")]
    if stale:
        raise RuntimeError(f"the new level holds placements of an earlier build: {', '.join(sorted(stale)[:5])}")
    load_all()
    lands = unreal.get_editor_subsystem(unreal.LandscapeEditorSubsystem)
    for landscape in lands.get_landscapes():
        lands.delete_landscape(landscape)
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    hlods = [actor for actor in actors.get_all_level_actors() if actor.get_class().get_name() == "WorldPartitionHLOD"]
    if hlods:
        actors.destroy_actors(hlods)
    say(f"made {SPEC['map']} from the template, its landscape and {len(hlods)} HLOD actors deleted")


def make_landscape():
    """The plan's landscape made from its heightmap and labelled ``<name>_Landscape``, and each layer
    painted from its weightmap with its layer info (an earlier build's, else a new one, saved): the
    record's ``landscape`` and ``layers``."""
    lands = unreal.get_editor_subsystem(unreal.LandscapeEditorSubsystem)
    land = SPEC["landscape"]
    landscape = lands.create_landscape(unreal.Vector(*land["centre"]), unreal.Rotator(0.0, 0.0, 0.0),
                                       unreal.Vector(*land["scale"]), unreal.IntPoint(*land["components"]),
                                       land["sections"], land["quads"], None, land["grid"])
    landscape.set_actor_label(f"{SPEC['name']}_Landscape")
    lands.import_heightmap_from_file(landscape, land["edit_layer"], land["file"], False, False)
    record["landscape"] = landscape.get_path_name()
    painted = []
    for layer in SPEC["layers"]:
        if assets.does_asset_exist(layer["info"]):
            info = assets.load_asset(layer["info"])  # an earlier build's: the level was deleted, not its folder
        else:
            info = lands.create_target_layer_info(layer["name"], SPEC["folder"])
        lands.add_target_layer(landscape, layer["name"], info)
        lands.import_weightmap_from_file(landscape, land["edit_layer"], layer["name"], layer["file"],
                                         layer["resample"], False)
        assets.save_loaded_asset(info)
        painted.append(layer["name"])
    record["layers"] = painted
    say(f"made the landscape and painted {len(painted)} layers")


def run_file(script):
    """Run an export's import script as the editor's console would."""
    namespace = {"__file__": script, "__name__": "__agent_import__"}
    exec(compile(Path(script).read_text(encoding="utf-8"), script, "exec"), namespace)  # noqa: S102 (the export's own script)


def import_assets():
    """Each asset export's import script run; their count in the record's ``imported``."""
    for item in SPEC["assets"]:
        run_file(item["script"])
    record["imported"] = len(SPEC["assets"])


def hlod_layers():
    """The plan's HLOD layers (an earlier build's, else new) typed and saved, then put in the level's
    HLOD setup (``AgentWorldLibrary.set_hlod_layers``, whose answer is the record's ``setups``) and
    noted in ``state``; RuntimeError when it took them into none."""
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    made = {}
    for layer in SPEC["hlod_layers"]:
        path = package(layer["path"])
        if assets.does_asset_exist(path):
            found = assets.load_asset(path)  # an earlier build's
        else:
            found = tools.create_asset(layer["name"], SPEC["folder"], unreal.HLODLayer, unreal.HLODLayerFactory())
        if found is None:
            raise RuntimeError(f"no HLOD layer {path}")
        found.set_editor_property("layer_type", getattr(unreal.HLODLayerType, layer["type"]))
        assets.save_loaded_asset(found)
        made[layer["name"]] = found
    setups = json.loads(unreal.AgentWorldLibrary.set_hlod_layers(editor_world(), list(made.values())))
    record["setups"] = setups
    if not setups.get("ok"):
        raise RuntimeError(f"the HLOD layers are in no HLOD setup: {'; '.join(setups.get('errors', []))}")
    state["hlod_layers"] = made


def _component(subsystem, root, mesh):
    """A Hierarchical Instanced Static Mesh component showing ``mesh``, added under ``root``."""
    library = unreal.SubobjectDataBlueprintFunctionLibrary
    params = unreal.AddNewSubobjectParams(parent_handle=root,
                                          new_class=unreal.HierarchicalInstancedStaticMeshComponent)
    handle, reason = subsystem.add_new_subobject(params)
    if not library.is_handle_valid(handle):
        raise RuntimeError(f"no component added for {mesh.get_name()} ({reason})")
    component = library.get_object(library.get_data(handle))
    # Static: an instanced static mesh component is Movable by default, and a Movable component is
    # no HLOD source (UStaticMeshComponent::IsHLODRelevant), so its actor would get no HLOD actor.
    # Its parent must be Static first: a Static component is not attached under a Movable one.
    component.set_mobility(unreal.ComponentMobility.STATIC)
    component.set_static_mesh(mesh)
    return component


def _transform(moved):
    """A planned instance's ``Transform``: its ``location``, ``rotation`` (a quaternion x, y, z, w) and
    ``scale``."""
    x, y, z, w = moved["rotation"]
    return unreal.Transform(location=unreal.Vector(*moved["location"]), rotation=unreal.Quat(x, y, z, w).rotator(),
                            scale=unreal.Vector(*moved["scale"]))


def place():
    """Each planned actor placed: labelled at its origin, its root Static, an instanced component per
    mesh holding that mesh's planned instances, in its HLOD layer; the record's ``actors`` and
    ``placed``. RuntimeError, with nothing placed, naming each mesh that is not in the project."""
    meshes = {}
    for actor in SPEC["actors"]:
        for path in actor["meshes"]:
            if path not in meshes:
                meshes[path] = assets.load_asset(path) if assets.does_asset_exist(path) else None
    missing = sorted(path for path, mesh in meshes.items() if mesh is None)
    if missing:
        raise RuntimeError(f"no static mesh at {', '.join(missing)}: pass its export in assets, or import it first")
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    subsystem = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    labels, placed = [], 0
    for planned in SPEC["actors"]:
        origin = unreal.Vector(*planned["origin"])
        actor = actors.spawn_actor_from_class(unreal.Actor, origin)
        actor.set_actor_label(planned["label"])
        # The spawned actor's root (DefaultSceneRoot) is Movable: made Static, so that the Static
        # components below stay attached to it.
        actor.root_component.set_mobility(unreal.ComponentMobility.STATIC)
        root = subsystem.k2_gather_subobject_data_for_instance(actor)[0]
        components = {path: _component(subsystem, root, meshes[path]) for path in planned["meshes"]}
        actor.set_actor_location(origin, False, False)
        for path, component in components.items():
            component.add_instances([_transform(moved) for moved in planned["meshes"][path]], False, True)
            placed += len(planned["meshes"][path])
        actor.set_editor_property("hlod_layer", state["hlod_layers"][planned["hlod_layer"]])
        labels.append(planned["label"])
    record["actors"], record["placed"] = labels, placed
    say(f"placed {placed} instances in {len(labels)} actors")


def save():
    """Every dirty package (the level and its actors) saved, and the record's ``map`` set;
    RuntimeError if not all were saved."""
    if not unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True):
        raise RuntimeError("the level and its actors were not all saved")
    record["map"] = SPEC["map"]


# --------------------------------------------------------------------------------------------
# read


def open_level():
    """The plan's ``map`` opened and every actor loaded: the record's ``map``, and ``partitioned``
    (whether it has actor descriptors). RuntimeError if it does not open."""
    levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if not levels.load_level(SPEC["map"]):
        raise RuntimeError(f"the level {SPEC['map']} did not open")
    record["map"] = SPEC["map"]
    record["partitioned"] = load_all() > 0


def vector(value):
    """A vector's components as a list: [x, y, z]."""
    return [value.x, value.y, value.z]


def placed(component, index):
    """An instance's world transform: ``location``, ``rotation`` (x, y, z, w) and ``scale``."""
    moved = component.get_instance_transform(index, True)
    turn = moved.rotation
    return {"location": vector(moved.translation), "rotation": [turn.x, turn.y, turn.z, turn.w],
            "scale": vector(moved.scale3d)}


def bounds(components):
    """The bounds of a placement actor's instanced ``components``, its instances: ``min`` and ``max``
    (None when none holds one). Not ``get_actor_bounds``, which counts the editor-only sprite its
    root shows at the actor's origin, a cell's corner, far from the instances an HLOD actor covers;
    nor a component holding no instance, whose bounds Unreal gives as that point too."""
    low = high = None
    for component in components:
        if component.get_instance_count() == 0:
            continue
        origin, extent, _ = unreal.SystemLibrary.get_component_bounds(component)
        first, last = vector(origin - extent), vector(origin + extent)
        low = first if low is None else [min(a, b) for a, b in zip(low, first)]
        high = last if high is None else [max(a, b) for a, b in zip(high, last)]
    return {"min": low, "max": high}


def read_landscape():
    """The level's landscape read back into the record's ``landscape`` (module notes); RuntimeError
    unless the level holds exactly one."""
    lands = unreal.get_editor_subsystem(unreal.LandscapeEditorSubsystem)
    found = list(lands.get_landscapes())
    if len(found) != 1:
        raise RuntimeError(f"the level holds {len(found)} landscapes, not 1")
    landscape, layer = found[0], SPEC["landscape"]["edit_layer"]
    resolution = lands.get_landscape_resolution(landscape)
    bounds = landscape.get_loaded_bounds()
    heights = lands.get_heightmap_data(landscape, layer)
    layers = {}
    for name in [str(name) for name in lands.get_target_layer_names(landscape)]:
        weights = lands.get_weightmap_data(landscape, layer, name)
        layers[name] = {"info": assets.does_asset_exist(f"{SPEC['folder']}/{name}_LayerInfo"),
                        "mean": sum(weights) / len(weights) if len(weights) else None}
    record["landscape"] = {"resolution": [resolution.x, resolution.y],
                           "bounds": {"min": vector(bounds.min), "max": vector(bounds.max)},
                           "heights": {"min": min(heights), "max": max(heights)}, "layers": layers}


def read_placements():
    """Each placement actor (an ``Actor`` labelled ``<name>_*`` with instanced components) read back
    into the record's ``placements``, by label (module notes)."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    found = []
    for actor in actors.get_all_level_actors():
        label = actor.get_actor_label()
        components = actor.get_components_by_class(unreal.HierarchicalInstancedStaticMeshComponent)
        if actor.get_class().get_name() != "Actor" or not components or not label.startswith(f"{SPEC['name']}_"):
            continue
        meshes, transforms = {}, {}
        mobility = set()
        for component in components:
            mesh = component.get_editor_property("static_mesh")
            key = package(mesh.get_path_name()) if mesh is not None else "None"
            meshes[key] = meshes.get(key, 0) + component.get_instance_count()
            transforms.setdefault(key, []).extend(placed(component, index)
                                                  for index in range(component.get_instance_count()))
            mobility.add(str(component.get_editor_property("mobility").name))
        layer = actor.get_editor_property("hlod_layer")
        found.append({"label": label, "hlod_layer": layer.get_path_name() if layer is not None else None,
                      "meshes": meshes, "transforms": transforms, "mobility": sorted(mobility),
                      "bounds": bounds(components)})
    record["placements"] = sorted(found, key=lambda item: item["label"])


def held(actor):
    """What an HLOD actor holds: its static mesh components showing a mesh, and their instances (an
    instanced component's, else 1 each)."""
    meshes = instances = 0
    for component in actor.get_components_by_class(unreal.StaticMeshComponent):
        if component.get_editor_property("static_mesh") is None:
            continue
        meshes += 1
        instances += (component.get_instance_count()
                      if isinstance(component, unreal.InstancedStaticMeshComponent) else 1)
    return meshes, instances


def unloaded(desc):
    """The HLOD actor ``desc`` describes, from its package, or None: the editor loads no spatially
    loaded HLOD actor of an Instancing layer (the layers' default editor loading behaviour), so what
    one holds is read from its package, loaded here and never saved."""
    unreal.load_package(str(desc.get_editor_property("actor_package")))
    return unreal.find_object(None, str(desc.get_editor_property("actor_path")))


def read_hlods():
    """The level's HLOD setups (``AgentWorldLibrary.read_hlod_setups``) and each HLOD actor read back
    into the record's ``setups`` and ``hlod_actors`` (module notes). An actor's label, folder and
    bounds come from its descriptor; what it holds, from the actor as the editor loaded it, or else
    from its package (``unloaded``)."""
    record["setups"] = json.loads(unreal.AgentWorldLibrary.read_hlod_setups(editor_world()))
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    loaded = {actor.get_actor_label(): actor for actor in actors.get_all_level_actors()
              if actor.get_class().get_name() == "WorldPartitionHLOD"}
    found = []
    for desc in descs():
        if class_of(desc) != "WorldPartitionHLOD":
            continue
        label, box = str(desc.get_editor_property("label")), desc.get_editor_property("bounds")
        actor = loaded.get(label) or unloaded(desc)
        meshes, instances = held(actor) if actor is not None else (None, None)
        found.append({"label": label, "folder": str(desc.get_editor_property("folder_path")),
                      "bounds": {"min": vector(box.min), "max": vector(box.max)}, "loaded": actor is not None,
                      "meshes": meshes, "instances": instances})
    record["hlod_actors"] = sorted(found, key=lambda item: item["label"])


# --------------------------------------------------------------------------------------------
# The ticks


STEPS = {"make": [[delete_old], [make_level, make_landscape, import_assets, hlod_layers, place, save]],
         "read": [[open_level], [read_landscape, read_placements, read_hlods]]}[MODE]
start = time.monotonic()
due = [SETTLE]


def finish():
    """The tick unregistered, the record written to ``OUT`` (in ``make``, its ``map`` None after any
    error) and the editor let quit."""
    unreal.unregister_slate_post_tick_callback(handle)
    if record["errors"] and MODE == "make":
        record["map"] = None
    Path(OUT).write_text(json.dumps(record, default=str), encoding="utf-8")
    unreal.EditorPythonScripting.set_keep_python_script_alive(False)


def tick(_delta):
    """Each editor tick once ``due``: the next group of ``STEPS`` run, the one after it due ``SETTLE``
    seconds on; an error is recorded and ends the steps; with none left, ``finish``."""
    if time.monotonic() - start < due[0]:
        return
    try:
        for step in STEPS.pop(0):
            step()
    except Exception as error:  # noqa: BLE001 - the record says what failed, and the run ends
        record["errors"].append(f"{error} {traceback.format_exc()[-1200:]}")
        unreal.log_error(f"world_ue: {error}")
        STEPS.clear()
    due[0] = time.monotonic() - start + SETTLE
    if not STEPS:
        finish()


unreal.EditorPythonScripting.set_keep_python_script_alive(True)
handle = unreal.register_slate_post_tick_callback(tick)
