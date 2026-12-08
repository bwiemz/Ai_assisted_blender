# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Import a combat export into Unreal Editor 5.9 with its own script and report what it made, for
``tools/agent/validate_gap5_ue.py``'s ``combat`` check. Run inside the editor, with the
BlenderAgentRuntime plugin built and enabled, with this argument (``ue.run_script(..., args=...)``):

- ``script``: the export's ``import_<name>.py`` (absolute), with a combo file
  (``agent.motion.combat.export_combo``) beside it. It runs here as it would from the editor's
  Python console.

Reports through ``AGENT_UE {json}`` log lines (``ue.results``):

- ``sequences``: each animation of the manifest as imported, by action: its asset path, whether
  root motion is on, its notifies (each one's class, ``notify_name``, trigger time and
  duration), read back through ``AnimationLibrary`` (the notifies list itself is hidden from
  Python), and its float curves (a morph target's among them), each one's key ``times`` and
  ``values``.
- ``morphs``: the morph target names of each skeletal mesh in the destination folder.
- ``montages``: for each combo file beside the script, the montage ``AM_<name>`` (None when it was
  not made): its sections' names (``get_section_name``), its first slot track's segments (each
  one's sequence and start) and its length. Section times and links are not readable from Python:
  the plugin's automation test ``BlenderAgent.Montage.Sections`` checks those.

The editor quits when it is done (``-ExecutePythonScript``'s runner quits once the script returns,
with exit code 1 when it raised).
"""

# pyright: basic

import json
import os
from pathlib import Path

import unreal

LIBRARY = unreal.AnimationLibrary


def report(**values):
    """One ``AGENT_UE {json}`` line for ``ue.results``."""
    unreal.log("AGENT_UE " + json.dumps(values, sort_keys=True))


def argument(name, default=None):
    """The run's argument ``name`` (``AGENT_UE_ARG_<NAME>``, as ``ue.run_script`` passes it), or ``default``."""
    return os.environ.get("AGENT_UE_ARG_" + name.upper(), default)


def run_import(script):
    """Run the export's import script as the editor's console would; its globals."""
    namespace = {"__file__": script, "__name__": "__agent_import__"}
    exec(compile(Path(script).read_text(encoding="utf-8"), script, "exec"), namespace)  # noqa: S102 (the export's own script)
    return namespace


def read_notifies(sequence):
    """Each notify of ``sequence``: its class, name, trigger time and duration."""
    found = []
    for event in LIBRARY.get_animation_notify_events(sequence):
        notify = event.get_editor_property("notify") or event.get_editor_property("notify_state_class")
        name = notify.get_editor_property("notify_name") if notify is not None and hasattr(notify, "notify_name") else None
        found.append({"class": notify.get_class().get_name() if notify is not None else None,
                      "name": str(name) if name is not None else None,
                      "time": LIBRARY.get_anim_notify_event_trigger_time(event),
                      "duration": LIBRARY.get_anim_notify_event_duration(event)})
    return sorted(found, key=lambda n: (n["time"], str(n["name"])))


def read_sequences(destination, manifest):
    """Each of the manifest's animations as imported: the sequence in ``<destination>/Animations``
    named after its file (Unreal may add the take's name)."""
    folder = f"{destination}/Animations"
    paths = [p.split(".")[0] for p in unreal.EditorAssetLibrary.list_assets(folder, recursive=False)]
    found = {}
    for animation in manifest.get("animations", []):
        stem = Path(animation["file"]).stem
        named = [p for p in paths if p.rsplit("/", 1)[-1] == stem or p.rsplit("/", 1)[-1].startswith(stem + "_")]
        sequence = unreal.load_asset(named[0]) if named else None
        if not isinstance(sequence, unreal.AnimSequence):
            found[animation["action"]] = {"path": f"{folder}/{stem}", "missing": True, "found": paths}
            continue
        path = named[0]
        found[animation["action"]] = {"path": path, "root_motion": bool(sequence.get_editor_property("enable_root_motion")),
                                      "length": sequence.get_play_length(), "notifies": read_notifies(sequence),
                                      "curves": read_curves(sequence)}
    return found


def read_curves(sequence):
    """Each float curve of ``sequence``: its keys' ``times`` and ``values``."""
    found = {}
    for name in LIBRARY.get_animation_curve_names(sequence, unreal.RawCurveTrackTypes.RCT_FLOAT):
        times, values = LIBRARY.get_float_keys(sequence, name)
        found[str(name)] = {"times": [float(t) for t in times], "values": [float(v) for v in values]}
    return found


def read_morphs(destination):
    """The morph target names of each skeletal mesh in ``destination``."""
    found = {}
    for path in unreal.EditorAssetLibrary.list_assets(destination, recursive=False):
        asset = unreal.load_asset(path)
        if isinstance(asset, unreal.SkeletalMesh):
            found[path.split(".")[0]] = sorted(str(name) for name in asset.get_all_morph_target_names())
    return found


def read_montages(destination, combos):
    """The montage each combo file names: sections, segments and length (None when not made)."""
    found = {}
    for file, combo in combos.items():
        path = f"{destination}/AM_{combo['name']}"
        montage = unreal.load_asset(path) if unreal.EditorAssetLibrary.does_asset_exist(path) else None
        if not isinstance(montage, unreal.AnimMontage):
            found[file] = None
            continue
        tracks = montage.get_editor_property("slot_anim_tracks")
        segments = []
        if tracks:
            for segment in tracks[0].get_editor_property("anim_track").get_editor_property("anim_segments"):
                reference = segment.get_editor_property("anim_reference")
                segments.append({"sequence": reference.get_path_name().split(".")[0] if reference else None,
                                 "start": segment.get_editor_property("start_pos")})
        found[file] = {"path": path, "sections": [str(montage.get_section_name(k)) for k in range(montage.get_num_sections())],
                       "segments": segments, "length": montage.get_play_length()}
    return found


def main():
    """The export imported by its own ``script``, then its sequences, morph targets and montages
    reported (module notes)."""
    script = argument("script")
    if not script:
        raise RuntimeError("no script: pass the export's import_<name>.py as AGENT_UE_ARG_SCRIPT")
    namespace = run_import(script)
    manifest, destination = namespace["MANIFEST"], namespace["DESTINATION"]
    report(step="sequences", sequences=read_sequences(destination, manifest))
    report(step="morphs", morphs=read_morphs(destination))
    report(step="montages", plugin=hasattr(unreal, "AgentMontageLibrary"),
           montages=read_montages(destination, namespace["_combos"]()))


try:
    main()
except Exception as ex:  # reported; raised again, the runner quits with exit code 1
    unreal.log_error(f"check_combat_import failed: {type(ex).__name__}: {ex}")
    report(step="import", ok=False, error=f"{type(ex).__name__}: {ex}")
    raise
