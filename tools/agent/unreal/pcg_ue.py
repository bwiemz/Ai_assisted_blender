# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The Unreal Editor side of ``pcg.py`` (gap list 6, G67b), run headless by ``pcg.build`` with
``AGENT_UE_ARG_SPEC`` (``pcg.plan``'s plan, JSON) and ``AGENT_UE_ARG_OUT`` (the record to write).

On editor ticks: delete the plan's level and graphs if the editor still finds any (``pcg.build``
deletes their files before it starts); make the level (not partitioned); run the asset exports'
import scripts; check every mesh the graphs spawn is in the project; per graph make the graph asset
(an Agent JSON node reading the file, then per branch an attribute filter, Kind equal to the
branch's kind, and a Static Mesh Spawner, its output the graph's) and a PCG volume holding it,
generated on demand; start every volume's generation (``unreal.AgentPCGLibrary``: Python cannot);
wait until each has generated, or the plan's ``timeout`` has passed; count each volume's instances
per static mesh; save the level and graphs.

Record: ``map`` (None unless all of it was done), ``errors``, ``imported`` and ``graphs``: per
graph name its ``generated``, ``meshes`` (instances per mesh package), ``transforms`` (per mesh
package each instance's world ``location``, ``rotation``, a quaternion x, y, z, w, and ``scale``),
``seconds`` (from the start of the generation until it was seen done; None if it never was) and
``brush`` (its volume's brush bounds: ``origin`` and ``extent``). The record is written once, at the
end, also after an error.
"""

import json
import os
import time
import traceback
from pathlib import Path

import unreal

SPEC = json.loads(Path(os.environ["AGENT_UE_ARG_SPEC"]).read_text(encoding="utf-8"))
OUT = os.environ["AGENT_UE_ARG_OUT"]
#: Seconds after the start before the first step, and between steps.
SETTLE = 3.0
#: Seconds between looks at the generation.
POLL = 0.5

assets = unreal.EditorAssetLibrary
pcg_library = unreal.AgentPCGLibrary
record = {"map": None, "errors": [], "graphs": {}}
state = {"volumes": {}, "done": {}}


def say(message):
    """``message`` logged after ``pcg_ue:``."""
    unreal.log(f"pcg_ue: {message}")


def package(path):
    """An object path's package: ``/Game/A/SM_A.SM_A`` is ``/Game/A/SM_A``."""
    return path.split(".")[0]


def vector(value):
    """A vector's components as a list: [x, y, z]."""
    return [value.x, value.y, value.z]


def placed(component, index):
    """An instance's world transform: ``location``, ``rotation`` (x, y, z, w) and ``scale``."""
    moved = component.get_instance_transform(index, True)
    turn = moved.rotation
    return {"location": vector(moved.translation), "rotation": [turn.x, turn.y, turn.z, turn.w],
            "scale": vector(moved.scale3d)}


def delete_old():
    """The plan's level and graphs deleted where the editor still finds them; RuntimeError for one
    that stays."""
    for path in [SPEC["map"]] + [graph["path"] for graph in SPEC["graphs"]]:
        if assets.does_asset_exist(path):
            if not assets.delete_asset(path) or assets.does_asset_exist(path):
                raise RuntimeError(f"the earlier {path} could not be deleted")
            say(f"deleted the earlier {path}")


def make_level():
    """The plan's ``map`` made a new level (not partitioned); RuntimeError if Unreal makes none."""
    levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if not levels.new_level(SPEC["map"], False):
        raise RuntimeError(f"no level made at {SPEC['map']}")
    say(f"made {SPEC['map']}")


def run_file(script):
    """Run an export's import script as the editor's console would."""
    namespace = {"__file__": script, "__name__": "__agent_import__"}
    exec(compile(Path(script).read_text(encoding="utf-8"), script, "exec"), namespace)  # noqa: S102 (the export's own script)


def import_assets():
    """Each asset export's import script run; their count in the record's ``imported``."""
    for item in SPEC["assets"]:
        run_file(item["script"])
    record["imported"] = len(SPEC["assets"])


def check_meshes():
    """RuntimeError naming each mesh a graph spawns (its ``expected``) that is not in the project."""
    missing = sorted({mesh for graph in SPEC["graphs"] for mesh in graph["expected"] if not assets.does_asset_exist(mesh)})
    if missing:
        raise RuntimeError(f"no static mesh at {', '.join(missing)}: pass its export in assets, or import it first")


def filter_by_kind(graph, kind):
    """An attribute filter node keeping the points whose Kind is ``kind``, read back: a filter
    selecting another attribute fails open (its points all pass, with a warning), so it is an error."""
    node, settings = graph.add_node_of_type(unreal.PCGAttributeFilteringSettings)
    settings.set_editor_property("operator", unreal.PCGAttributeFilterOperator.EQUAL)
    # The selector helpers take the selector by reference. Called on the helpers' class, Python
    # returns a changed copy (of the base selector type, or None when nothing changed) and leaves
    # the one passed as it was; called as the selector's own method, it changes it in place.
    target = settings.get_editor_property("target_attribute")
    target.set_attribute_name("Kind")
    settings.set_editor_property("target_attribute", target)
    settings.set_editor_property("use_constant_threshold", True)
    constant = settings.get_editor_property("attribute_types")
    constant.set_editor_property("type", unreal.PCGMetadataTypes.STRING)
    constant.set_editor_property("string_value", kind)
    settings.set_editor_property("attribute_types", constant)
    helpers = unreal.PCGAttributePropertySelectorBlueprintHelpers
    held, threshold = settings.get_editor_property("target_attribute"), settings.get_editor_property("attribute_types")
    selects = (str(helpers.get_selection(held)), str(helpers.get_attribute_name(held)))
    if helpers.get_selection(held) != unreal.PCGAttributePropertySelection.ATTRIBUTE or selects[1] != "Kind":
        raise RuntimeError(f"the {kind} filter selects {selects}, not the Kind attribute")
    if threshold.get_editor_property("type") != unreal.PCGMetadataTypes.STRING or \
            threshold.get_editor_property("string_value") != kind:
        raise RuntimeError(f"the {kind} filter compares with {threshold}, not the string {kind!r}")
    return node


def spawner(graph, branch):
    """A Static Mesh Spawner node: of the branch's mesh, or of each point's mesh attribute."""
    node, settings = graph.add_node_of_type(unreal.PCGStaticMeshSpawnerSettings)
    if "attribute" in branch:
        settings.set_mesh_selector_type(unreal.PCGMeshSelectorByAttribute)
        settings.get_editor_property("mesh_selector_parameters").set_editor_property("attribute_name",
                                                                                     branch["attribute"])
    else:
        settings.set_mesh_selector_type(unreal.PCGMeshSelectorWeighted)
        entry = unreal.PCGMeshSelectorWeightedEntry()
        descriptor = entry.get_editor_property("descriptor")
        descriptor.set_editor_property("static_mesh", assets.load_asset(branch["mesh"]))
        entry.set_editor_property("descriptor", descriptor)
        settings.get_editor_property("mesh_selector_parameters").set_editor_property("mesh_entries", [entry])
    return node


def make_graph(planned):
    """The graph asset ``planned`` names, made and saved: an Agent JSON node reading its file, then per
    branch a Kind filter and a Static Mesh Spawner into the graph's output (module notes)."""
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    graph = tools.create_asset(planned["name"], SPEC["folder"], unreal.PCGGraph, unreal.PCGGraphFactory())
    if graph is None:
        raise RuntimeError(f"no PCG graph made at {planned['path']}")
    reader, settings = graph.add_node_of_type(unreal.PCGAgentJsonSettings)
    settings.set_editor_property("file_path", planned["file"])
    output = graph.get_output_node()
    for branch in planned["branches"]:
        kept, spawned = filter_by_kind(graph, branch["kind"]), spawner(graph, branch)
        edges = [graph.add_edge(reader, "Out", kept, "In"), graph.add_edge(kept, "InsideFilter", spawned, "In"),
                 graph.add_edge(spawned, "Out", output, "Out")]
        if not all(edges):
            raise RuntimeError(f"{planned['name']}: the {branch['kind']} branch's edges were not all made")
    if not assets.save_loaded_asset(graph):
        raise RuntimeError(f"{planned['path']} was not saved")
    return graph


def make_graphs():
    """Each planned graph made, with a PCG volume holding it (placed, scaled and labelled as planned,
    generated on demand), noted in ``state``."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for planned in SPEC["graphs"]:
        graph = make_graph(planned)
        volume = actors.spawn_actor_from_class(unreal.PCGVolume, unreal.Vector(*planned["volume"]["location"]))
        volume.set_actor_scale3d(unreal.Vector(*planned["volume"]["scale"]))
        volume.set_actor_label(planned["label"])
        component = volume.get_component_by_class(unreal.PCGComponent)
        component.set_graph(graph)
        component.set_editor_property("generation_trigger", unreal.PCGComponentGenerationTrigger.GENERATE_ON_DEMAND)
        state["volumes"][planned["name"]] = (volume, component)
    say(f"made {len(SPEC['graphs'])} graphs and their volumes")


def generate():
    """Every volume's generation started (``AgentPCGLibrary.generate``) and the time noted;
    RuntimeError for one that does not start."""
    for name, (_volume, component) in state["volumes"].items():
        if not pcg_library.generate(component, True):
            raise RuntimeError(f"{name}: its generation did not start")
    state["started"] = time.monotonic()


def done(component):
    """Whether ``component`` has generated and is not generating now."""
    return bool(component.get_editor_property("generated")) and not pcg_library.is_generating(component)


def generated():
    """True once every volume has generated, or the plan's timeout has passed; False to look again."""
    waited = time.monotonic() - state["started"]
    for name, (_volume, component) in state["volumes"].items():
        if name not in state["done"] and done(component):
            state["done"][name] = round(waited, 2)
    pending = sorted(set(state["volumes"]) - set(state["done"]))
    if pending and waited < SPEC["timeout"]:
        return False
    if pending:
        say(f"{', '.join(pending)} not generated after {SPEC['timeout']} s")
    return True


def count():
    """Each volume's record (module notes): whether it generated, its instances and their transforms
    per mesh package, the seconds it took and its brush's bounds."""
    for name, (volume, component) in state["volumes"].items():
        meshes, transforms = {}, {}
        for instanced in volume.get_components_by_class(unreal.InstancedStaticMeshComponent):
            mesh = instanced.get_editor_property("static_mesh")
            key = package(mesh.get_path_name()) if mesh is not None else "None"
            meshes[key] = meshes.get(key, 0) + instanced.get_instance_count()
            transforms.setdefault(key, []).extend(placed(instanced, index)
                                                  for index in range(instanced.get_instance_count()))
        brush = volume.get_component_by_class(unreal.BrushComponent)
        bounds = unreal.SystemLibrary.get_component_bounds(brush) if brush is not None else None
        record["graphs"][name] = {"generated": done(component), "meshes": meshes, "transforms": transforms,
                                  "seconds": state["done"].get(name),
                                  "brush": {"origin": vector(bounds[0]), "extent": vector(bounds[1])} if bounds else None}
        say(f"{name}: {meshes}")


def save():
    """Every dirty package (the level and its graphs) saved, and the record's ``map`` set;
    RuntimeError if not all were saved."""
    if not unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True):
        raise RuntimeError("the level and its graphs were not all saved")
    record["map"] = SPEC["map"]


# --------------------------------------------------------------------------------------------
# The ticks


STEPS = [[delete_old], [make_level, import_assets, check_meshes, make_graphs, generate], [generated, count, save]]
start = time.monotonic()
due = [SETTLE]


def finish():
    """The tick unregistered, the record written to ``OUT`` (its ``map`` None after any error) and the
    editor let quit."""
    unreal.unregister_slate_post_tick_callback(handle)
    if record["errors"]:
        record["map"] = None
    Path(OUT).write_text(json.dumps(record, default=str), encoding="utf-8")
    unreal.EditorPythonScripting.set_keep_python_script_alive(False)


def tick(_delta):
    """Each editor tick once ``due``: the first group of ``STEPS`` run in order (a step that returns
    False runs again ``POLL`` seconds on), the next group due ``SETTLE`` seconds after; an error is
    recorded and ends the steps; with none left, ``finish``."""
    if time.monotonic() - start < due[0]:
        return
    try:
        group = STEPS[0]
        while group:
            if group[0]() is False:  # not yet: look again a moment later
                due[0] = time.monotonic() - start + POLL
                return
            group.pop(0)
        STEPS.pop(0)
    except Exception as error:  # noqa: BLE001 - the record says what failed, and the run ends
        record["errors"].append(f"{error} {traceback.format_exc()[-1200:]}")
        unreal.log_error(f"pcg_ue: {error}")
        STEPS.clear()
    due[0] = time.monotonic() - start + SETTLE
    if not STEPS:
        finish()


unreal.EditorPythonScripting.set_keep_python_script_alive(True)
handle = unreal.register_slate_post_tick_callback(tick)
