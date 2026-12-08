# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Import a cutscene export into Unreal Editor 5.9 with its own scripts and report the Level Sequence
it made, for ``tools/agent/validate_gap5_ue.py``'s ``cinematic`` check. Run inside the editor with
these arguments (``ue.run_script(..., args=...)``):

- ``character``: the character's ``import_<name>.py`` (``agent.export.export_asset``), run first.
- ``sequence``: the sequence's ``import_<name>_sequence.py`` (``agent.cinematic.export_sequence``),
  run twice, as a second run lays the sequence out afresh.

Reports through ``AGENT_UE {json}`` log lines (``ue.results``):

- ``character``: the character script's destination.
- ``sequence``: the Level Sequence the script names (its ``ASSET``: ``LS_<name>``, any character
  but a letter, digit or ``_`` made ``_``) as the second run left it (``found`` False when it is
  not there): its display rate and playback range; each binding's display name, its template's
  class, the camera's focal length and filmback or the character's skeletal mesh, its transform
  keys (``[frame, x, y, z, forward (3), up (3)]``, forward and up read back from the keyed rotation
  through ``MathLibrary``) and skeletal animation sections (animation, start and end frames); and
  each camera cut's start and end frames and the display name of the binding it shows.

The editor quits when it is done (``-ExecutePythonScript``'s runner quits once the script returns,
with exit code 1 when it raised).
"""

# pyright: basic

import json
import os
from pathlib import Path

import unreal

TRANSFORM = ("Location.X", "Location.Y", "Location.Z", "Rotation.X", "Rotation.Y", "Rotation.Z")


def report(**values):
    """One ``AGENT_UE {json}`` line for ``ue.results``."""
    unreal.log("AGENT_UE " + json.dumps(values, sort_keys=True))


def argument(name, default=None):
    """The run's argument ``name`` (``AGENT_UE_ARG_<NAME>``, as ``ue.run_script`` passes it), or ``default``."""
    return os.environ.get("AGENT_UE_ARG_" + name.upper(), default)


def run_import(script):
    """Run an export's import script as the editor's console would; its globals."""
    namespace = {"__file__": script, "__name__": "__agent_import__"}
    exec(compile(Path(script).read_text(encoding="utf-8"), script, "exec"), namespace)  # noqa: S102 (the export's own script)
    return namespace


def vector(value):
    """A vector's components as a list: [x, y, z]."""
    return [value.x, value.y, value.z]


def read_transform(section):
    """A transform section's keys, by frame: place, and the forward and up its rotation makes."""
    channels = {str(channel.channel_name): channel for channel in section.get_all_channels()}
    values = {}
    for name in TRANSFORM:
        for key in channels[name].get_keys():
            values.setdefault(key.get_time().frame_number.value, {})[name] = key.get_value()
    keys = []
    for frame in sorted(values):
        found = values[frame]
        if len(found) != len(TRANSFORM):
            keys.append([frame, "missing " + ", ".join(n for n in TRANSFORM if n not in found)])
            continue
        rotation = unreal.Rotator(roll=found["Rotation.X"], pitch=found["Rotation.Y"], yaw=found["Rotation.Z"])
        keys.append([frame, *(found[n] for n in TRANSFORM[:3]), *vector(unreal.MathLibrary.get_forward_vector(rotation)),
                     *vector(unreal.MathLibrary.get_up_vector(rotation))])
    return {"start": section.get_start_frame(), "end": section.get_end_frame(), "keys": keys}


def asset_path(asset):
    """``asset``'s package path (its object path without the object's name), or None for no asset."""
    return asset.get_path_name().split(".")[0] if asset is not None else None


def read_binding(binding):
    """A binding's name, template, transform and animation sections."""
    template = binding.get_object_template()
    found = {"name": str(binding.get_display_name()),
             "class": template.get_class().get_name() if template is not None else None,
             "transforms": [], "animations": []}
    if isinstance(template, unreal.CineCameraActor):
        camera = template.get_editor_property("camera_component")  # (get_cine_camera_component() is None on a template)
        filmback = camera.get_editor_property("filmback")
        found.update({"focal_length": camera.get_editor_property("current_focal_length"),
                      "sensor": [filmback.get_editor_property("sensor_width"),
                                 filmback.get_editor_property("sensor_height")]})
    elif isinstance(template, unreal.SkeletalMeshActor):
        component = template.get_editor_property("skeletal_mesh_component")
        found["mesh"] = asset_path(component.get_editor_property("skeletal_mesh_asset"))
    for track in binding.get_tracks():
        for section in track.get_sections():
            if isinstance(track, unreal.MovieScene3DTransformTrack):
                found["transforms"].append(read_transform(section))
            elif isinstance(track, unreal.MovieSceneSkeletalAnimationTrack):
                params = section.get_editor_property("params")
                found["animations"].append({"animation": asset_path(params.get_editor_property("animation")),
                                            "start": section.get_start_frame(), "end": section.get_end_frame()})
    return found


def read_sequence(path):
    """The Level Sequence at ``path``: rate, playback range, bindings and camera cuts."""
    sequence = unreal.load_asset(path) if unreal.EditorAssetLibrary.does_asset_exist(path) else None
    if not isinstance(sequence, unreal.LevelSequence):
        return {"path": path, "found": False}
    rate = sequence.get_display_rate()
    cuts = []
    for track in sequence.find_tracks_by_type(unreal.MovieSceneCameraCutTrack):
        for section in track.get_sections():
            shown = unreal.MovieSceneSequenceExtensions.resolve_binding_id(sequence, section.get_camera_binding_id())
            cuts.append({"start": section.get_start_frame(), "end": section.get_end_frame(),
                         "camera": str(shown.get_display_name())})
    return {"path": path, "found": True, "rate": [rate.numerator, rate.denominator],
            "playback": [sequence.get_playback_start(), sequence.get_playback_end()],
            "bindings": [read_binding(b) for b in sequence.get_bindings()],
            "cuts": sorted(cuts, key=lambda c: c["start"])}


def main():
    """The character's script run and its destination reported, then the sequence's run twice and
    the Level Sequence it names reported (module notes)."""
    character, script = argument("character"), argument("sequence")
    if not character or not script:
        raise RuntimeError("pass the character's and the sequence's import scripts as AGENT_UE_ARG_CHARACTER "
                           "and AGENT_UE_ARG_SEQUENCE")
    report(step="character", destination=run_import(character)["DESTINATION"])
    run_import(script)
    namespace = run_import(script)  # again: the sequence is laid out afresh, not added to
    report(step="sequence", **read_sequence(f"{namespace['DESTINATION']}/{namespace['ASSET']}"))


try:
    main()
except Exception as ex:  # reported; raised again, the runner quits with exit code 1
    unreal.log_error(f"check_sequence_import failed: {type(ex).__name__}: {ex}")
    report(step="import", ok=False, error=f"{type(ex).__name__}: {ex}")
    raise
