# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Import a level layout into Unreal Editor 5.9 with its own scripts and report what it placed, for
``tools/agent/validate_gap5_ue.py``'s ``layout`` check. Run inside the editor with these arguments
(``ue.run_script(..., args=...)``):

- ``assets``: the assets' ``import_<name>.py`` scripts (``agent.export.export_asset``), joined by
  the path separator, run first.
- ``layout``: the layout's ``import_<name>.py`` (``agent.export.layout.export_layout``).
- ``name``: the layout's name: its actors are ``<name>_<x>_<y>``.
- ``probe``: a point ("x,y,z") in the ``probe_mesh``'s own space, and ``probe_mesh`` the static
  mesh's package path (``/Game/<name>/SM_<name>``) whose instances place it.

Reports through ``AGENT_UE {json}`` log lines (``ue.results``):

- ``assets``: per asset script, its static mesh's package path, whether it loads, and each texture
  of its manifest with whether the texture asset is in its destination.
- ``layout``: each actor labelled ``<name>_*``: its label, location, its root's ``mobility``
  (``STATIC``, ``STATIONARY`` or ``MOVABLE``; None without a root) and, per Hierarchical Instanced
  Static Mesh component, its mesh's package path, its instance count, its ``mobility`` and, for
  ``probe_mesh``, where each instance puts the probe in the world (``MathLibrary.transform_location``
  of the instance's world transform: Unreal's own reading of the rotation).
- ``error``: what raised, when the run did (``ok`` False).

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


def argument(name, default=None):
    """The run's argument ``name`` (``AGENT_UE_ARG_<NAME>``, as ``ue.run_script`` passes it), or ``default``."""
    return os.environ.get("AGENT_UE_ARG_" + name.upper(), default)


def run_import(script):
    """Run an import script as the editor's console would; its globals."""
    namespace = {"__file__": script, "__name__": "__agent_import__"}
    exec(compile(Path(script).read_text(encoding="utf-8"), script, "exec"), namespace)  # noqa: S102 (the export's own script)
    return namespace


def vector(value):
    """A vector's components as a list: [x, y, z]."""
    return [value.x, value.y, value.z]


def read_asset(namespace):
    """The ``assets`` record of an asset whose import script left ``namespace``: its name, its static
    mesh's package path and whether it loads, and per texture of its manifest whether it is there."""
    manifest = namespace["MANIFEST"]
    destination = namespace["DESTINATION"]
    mesh = f"{destination}/SM_{manifest['name']}"
    textures = {}
    for key, relative in manifest.get("textures", {}).items():
        stem = Path(relative).stem
        textures[key] = unreal.EditorAssetLibrary.does_asset_exist(f"{destination}/{stem}")
    return {"name": manifest["name"], "mesh": mesh, "loads": unreal.load_asset(mesh) is not None,
            "textures": textures}


def mobility(component):
    """``component``'s mobility by name (``STATIC``, ``STATIONARY`` or ``MOVABLE``); None for no component."""
    return None if component is None else component.get_editor_property("mobility").name


def read_layout(name, probe, probe_mesh):
    """Each actor labelled ``<name>_*``, sorted by label: its location, its root's mobility and its
    Hierarchical Instanced Static Mesh components, with where each instance of ``probe_mesh`` puts
    ``probe`` (module notes)."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()
    found = []
    for actor in actors:
        label = actor.get_actor_label()
        if not label.startswith(name + "_"):
            continue
        components = []
        for component in actor.get_components_by_class(unreal.HierarchicalInstancedStaticMeshComponent):
            mesh = component.get_editor_property("static_mesh")
            path = mesh.get_path_name().split(".")[0] if mesh is not None else None  # its package
            entry = {"mesh": path, "count": component.get_instance_count(), "mobility": mobility(component)}
            if path == probe_mesh:
                entry["probes"] = [
                    vector(unreal.MathLibrary.transform_location(component.get_instance_transform(i, True), probe))
                    for i in range(entry["count"])]
            components.append(entry)
        found.append({"label": label, "location": vector(actor.get_actor_location()),
                      "mobility": mobility(actor.root_component), "components": components})
    return sorted(found, key=lambda actor: actor["label"])


def main():
    """The assets' scripts run and their records reported, then the layout's script run and its
    actors reported (module notes)."""
    scripts = [s for s in argument("assets", "").split(os.pathsep) if s]
    assets = [read_asset(run_import(script)) for script in scripts]
    report(step="assets", assets=assets)
    run_import(argument("layout"))
    probe = unreal.Vector(*(float(v) for v in argument("probe", "0,0,0").split(",")))
    report(step="layout", actors=read_layout(argument("name"), probe, argument("probe_mesh")))


try:
    main()
except Exception as ex:  # reported; raised again, the runner quits with exit code 1
    unreal.log_error(f"check_layout_import failed: {type(ex).__name__}: {ex}")
    report(step="error", ok=False, error=f"{type(ex).__name__}: {ex}")
    raise
