# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Import a level's gameplay markers and a vehicle into Unreal Editor 5.9 through the BlenderAgentRuntime
plugin's factories, ask its traversal library the given queries and set a Chaos vehicle up with the
vehicle, and report what came back, for ``tools/agent/validate_gap6_ue.py``'s ``gameplay`` check. Run
inside the editor, with the plugin built and enabled, with these arguments
(``ue.run_script(..., args=...)``):

- ``gameplay``: an ``AGENT_GAMEPLAY`` file for UE5 (``agent.gameplay.export_gameplay``), absolute.
- ``vehicle``: an ``AGENT_VEHICLE`` file for UE5 (``agent.vehicle.export_vehicle``), absolute.
- ``queries``: a JSON file of queries (``validate_gap6_ue.gameplay_queries``): each one's ``kind``
  (``ledge``, ``vault`` or ``grapple``), ``location`` and ``reach`` (cm).
- ``sight``: a JSON file: the district (``script``, its asset's import script, written by
  ``agent.export.export_asset``) and its sight ``pairs`` (``validate_gap6_ue.sight_pairs``: each
  one's ``point`` and ``eye``), or null for none.
- ``folder``: the content folder the two are imported into (not saved).

Each file is imported by an automated ``AssetImportTask`` naming no factory: the editor picks the
one that takes it, as it would for a file dragged into the Content Browser.

Reports through ``AGENT_UE {json}`` log lines (``ue.results``):

- ``imported``: per file (``gameplay``, ``vehicle``) the asset made (``path``, ``class``) and what
  it holds: the gameplay data's count of each list, the vehicle data's wheels (``slot``, ``bone``,
  ``position``, ``radius``, ``width``), ``forward``, ``mass`` and ``center_of_mass``.
- ``queries``: per query, in order, what ``unreal.AgentTraversalLibrary`` answered: None, or the
  ledge's or vault's ``object``, ``start`` and ``end``, or the grapple point's ``position``.
  Grapple points are asked here with no world, so every point counts as seen.
- ``sight``: the district imported with its own script and stood at the editor level's origin (a
  Static Mesh Actor), its ``bounds`` there (``min``, ``max``), and per sight pair, in order, what
  the library answered asked for a grapple point within 1 cm of the pair's point, seen from its
  eye, with the editor's world as the world context: None, or the grapple point's ``position``.
  The actor is destroyed after.
- ``vehicle``: a car spawned in the editor's level, its movement component set up by the vehicle
  data's ``apply_to`` (``applied``), then read back: its wheel setups (each one's ``bone`` and
  wheel ``class``), ``mass``, ``override`` (the centre of mass override's switch) and
  ``center_of_mass``. The car is a Blueprint of ``WheeledVehiclePawn`` made in ``folder`` (not
  saved), as a game makes its car: the C++ class is abstract. It is destroyed after.

The editor quits when it is done (``-ExecutePythonScript``'s runner quits once the script returns,
with exit code 1 when it raised).
"""

# pyright: basic

import json
import os
from pathlib import Path

import unreal


def report(**values):
    """One ``AGENT_UE {json}`` line for ``ue.results``."""
    unreal.log("AGENT_UE " + json.dumps(values, sort_keys=True))


def argument(name):
    """The run's argument ``name`` (``AGENT_UE_ARG_<NAME>``, as ``ue.run_script`` passes it);
    RuntimeError when it is missing or empty."""
    value = os.environ.get("AGENT_UE_ARG_" + name.upper())
    if not value:
        raise RuntimeError(f"no {name}: pass it as AGENT_UE_ARG_{name.upper()}")
    return value


def vector(value):
    """A vector's components as a list: [x, y, z]."""
    return [value.x, value.y, value.z]


def imported(filename, folder):
    """The asset an automated import of ``filename`` into ``folder`` made (None if it made none)."""
    task = unreal.AssetImportTask()
    for key, value in (("filename", filename), ("destination_path", folder), ("automated", True),
                       ("replace_existing", True), ("save", False)):
        task.set_editor_property(key, value)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    paths = list(task.get_editor_property("imported_object_paths") or [])
    return unreal.load_asset(paths[0]) if paths else None


def asset_record(asset):
    """``asset``'s package path and class name (both None for no asset)."""
    if asset is None:
        return {"path": None, "class": None}
    return {"path": asset.get_path_name().split(".")[0], "class": asset.get_class().get_name()}


def read_gameplay(data):
    """The ``imported`` record of the gameplay data (module notes): ``asset_record``'s, and the count of
    each of its lists when it is ``AgentGameplayData``."""
    found = asset_record(data)
    if isinstance(data, unreal.AgentGameplayData):
        found.update({key: len(data.get_editor_property(key))
                      for key in ("ledges", "vaults", "grapple_points", "climbable", "tagged")})
    return found


def read_vehicle(data):
    """The ``imported`` record of the vehicle data (module notes): ``asset_record``'s, and its wheels,
    forward, mass and centre of mass when it is ``AgentVehicleData``."""
    found = asset_record(data)
    if isinstance(data, unreal.AgentVehicleData):
        found.update({
            "wheels": [{"slot": str(w.get_editor_property("slot")), "bone": str(w.get_editor_property("bone")),
                        "position": vector(w.get_editor_property("position")),
                        "radius": w.get_editor_property("radius"), "width": w.get_editor_property("width")}
                       for w in data.get_editor_property("wheels")],
            "forward": vector(data.get_editor_property("forward")), "mass": data.get_editor_property("mass"),
            "center_of_mass": vector(data.get_editor_property("center_of_mass"))})
    return found


def ask(data, query):
    """The traversal library's answer to ``query``: None, or what it found."""
    library = unreal.AgentTraversalLibrary
    at, reach = unreal.Vector(*query["location"]), float(query["reach"])
    if query["kind"] == "ledge":
        found = library.find_nearest_ledge(data, at, reach)
    elif query["kind"] == "vault":
        found = library.find_vault(data, at, reach)
    elif query["kind"] == "grapple":
        found = library.find_grapple_point(None, data, at, reach, at)
    else:
        raise RuntimeError(f"no query of kind {query['kind']!r}")
    if found is None:
        return None
    if query["kind"] == "grapple":
        return {"position": vector(found.get_editor_property("position"))}
    return {"object": str(found.get_editor_property("object")), "start": vector(found.get_editor_property("start")),
            "end": vector(found.get_editor_property("end"))}


def run_import(script):
    """Run an asset's import script as the editor's console would; its globals."""
    namespace = {"__file__": script, "__name__": "__agent_import__"}
    exec(compile(Path(script).read_text(encoding="utf-8"), script, "exec"), namespace)  # noqa: S102 (the export's own script)
    return namespace


def look(data, sight):
    """The district stood at the origin, its bounds and the library's answer to each sight pair."""
    namespace = run_import(sight["script"])
    path = f"{namespace['DESTINATION']}/SM_{namespace['MANIFEST']['name']}"
    mesh = unreal.load_asset(path)
    if mesh is None:
        raise RuntimeError(f"the district's mesh {path} did not import")
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    district = actors.spawn_actor_from_object(mesh, unreal.Vector(0.0, 0.0, 0.0))
    if district is None:
        raise RuntimeError(f"no actor of {path} spawned")
    try:
        world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        middle, extent = district.get_actor_bounds(False)
        answers = []
        for pair in sight["pairs"]:
            found = unreal.AgentTraversalLibrary.find_grapple_point(
                world, data, unreal.Vector(*pair["point"]), 1.0, unreal.Vector(*pair["eye"]))
            answers.append(None if found is None else {"position": vector(found.get_editor_property("position"))})
        return {"bounds": {"min": vector(middle - extent), "max": vector(middle + extent)}, "answers": answers}
    finally:
        actors.destroy_actor(district)


def car_class(folder):
    """A Blueprint of WheeledVehiclePawn (abstract in C++) made in ``folder``: its generated class."""
    factory = unreal.BlueprintFactory()
    factory.set_editor_property("parent_class", unreal.WheeledVehiclePawn)
    blueprint = unreal.AssetToolsHelpers.get_asset_tools().create_asset("BP_GameplayCheckCar", folder, unreal.Blueprint,
                                                                        factory)
    if blueprint is None:
        raise RuntimeError(f"no Blueprint of WheeledVehiclePawn made in {folder}")
    made = unreal.EditorAssetLibrary.load_blueprint_class(blueprint.get_path_name().split(".")[0])
    if made is None:
        raise RuntimeError(f"{blueprint.get_path_name()} has no generated class")
    return made


def set_up_vehicle(data, folder):
    """A car's movement component set up with ``data``, read back."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    pawn = actors.spawn_actor_from_class(car_class(folder), unreal.Vector(0.0, 0.0, 0.0))
    if pawn is None:
        raise RuntimeError("no car spawned")
    try:
        component = pawn.get_component_by_class(unreal.ChaosWheeledVehicleMovementComponent)
        if component is None:
            raise RuntimeError("the WheeledVehiclePawn has no ChaosWheeledVehicleMovementComponent")
        applied = data.apply_to(component)
        setups = [{"bone": str(setup.get_editor_property("bone_name")),
                   "class": (setup.get_editor_property("wheel_class").get_name()
                             if setup.get_editor_property("wheel_class") is not None else None)}
                  for setup in component.get_editor_property("wheel_setups")]
        return {"applied": bool(applied), "setups": setups, "mass": component.get_editor_property("mass"),
                "override": bool(component.get_editor_property("enable_center_of_mass_override")),
                "center_of_mass": vector(component.get_editor_property("center_of_mass_override"))}
    finally:
        actors.destroy_actor(pawn)


def main():
    """Both files imported into ``folder`` and reported; then, of what imported as the plugin's data,
    the queries asked, the sight pairs looked along and the car set up, each reported (module notes)."""
    folder = argument("folder")
    gameplay = imported(argument("gameplay"), folder)
    vehicle = imported(argument("vehicle"), folder)
    report(step="imported", gameplay=read_gameplay(gameplay), vehicle=read_vehicle(vehicle))
    queries = json.loads(Path(argument("queries")).read_text(encoding="utf-8"))
    sight = json.loads(Path(argument("sight")).read_text(encoding="utf-8"))
    if isinstance(gameplay, unreal.AgentGameplayData):
        report(step="queries", answers=[ask(gameplay, query) for query in queries])
        if sight is not None:
            report(step="sight", **look(gameplay, sight))
    if isinstance(vehicle, unreal.AgentVehicleData):
        report(step="vehicle", **set_up_vehicle(vehicle, folder))


try:
    main()
except Exception as ex:  # reported; raised again, the runner quits with exit code 1
    unreal.log_error(f"check_gameplay_import failed: {type(ex).__name__}: {ex}")
    report(step="import", ok=False, error=f"{type(ex).__name__}: {ex}")
    raise
