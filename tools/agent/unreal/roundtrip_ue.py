# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Import a UE5 export into Unreal Editor 5.9 with its own script and read back what the engine
holds, for ``roundtrip.py``'s ``run``. Run inside the editor with the BlenderAgentRuntime plugin
built and enabled (its ``AgentReadbackLibrary`` reads what 5.9's Python cannot: a skeletal mesh's
levels, every level's screen size, which levels each morph target has data on, physics bodies,
collision by shape, a static mesh's sockets, clothing and what a post-process Anim Blueprint does in a
play), with
these arguments (``ue.run_script(..., args=...)``):

- ``script``: the export's ``import_<name>.py``; ``manifest``: its ``manifest.json``;
- ``out``: the JSON file to write (``roundtrip.json``);
- ``shot`` (optional): a PNG for a screenshot of the mesh from its front (the manifest's
  ``axes.front``), taken ``wait`` seconds (default 90) after the import so the shaders compile,
  lit by a sun toward ``light`` ("x,y,z" in Unreal's axes). It needs a renderer.

A toon export needs the toon masters: when ``/Game/BlenderAgent/M_AgentToon`` is missing, this
builds them first with ``build_toon_master.py`` beside it (a renderer is needed for that too).

``out`` gets (format ``AGENT_ROUNDTRIP``): ``name``, ``kind``, ``mesh``; ``lods`` (each
``level``, ``triangles``, ``bounds`` in centimetres, ``morph_targets``, ``screen_size``);
``bones`` (``count``, ``roots``, ``names``, ``parents``: each bone's, None at a root); ``sockets`` (each ``name``, ``bone``, ``location``);
``materials`` (``slots``: each ``slot``, ``material``, ``overlay``; ``instances`` by name, every
material instance in the destination: ``parent``, ``scalars``, ``vectors``, ``textures``,
``flags``, ``masked``); ``collision`` (static: by shape); ``physics`` (skeletal: ``asset``, its
``bodies`` and ``joints``, ``read_physics``'); ``animations`` by action (``path``, ``keys``, ``length``, ``root_motion``,
``notifies``); ``lightmap`` (static: ``uv_index``, ``resolution``, ``generated``: the levels that
generate lightmap UVs); ``springs`` (``asset``, ``springs``, ``colliders``; None without
springs); ``cloth`` (skeletal: each clothing asset's ``name``, ``lod``, ``section``, ``material``,
``vertices``, its masks and Chaos settings, ``read_cloth``'s); ``post_process`` (with springs:
``blueprint``, ``animation``, ``motion``, ``read_post_process``'); ``render`` (``file``, ``error``). A failure writes ``error`` instead, and raises: the
runner quits with exit code 1.

Reports through ``AGENT_UE {json}`` log lines (``ue.results``): ``roundtrip`` (ok once the readback
is written, False with the failure's ``error``) and, with ``shot``, ``render`` (``file``, ``error``;
ok unless the screenshot failed).
"""

# pyright: basic

import contextlib
import json
import math
import os
import time
from pathlib import Path

import unreal

HERE = Path(__file__).resolve().parent
TOON_MATERIAL = "/Game/BlenderAgent/M_AgentToon"
LIBRARY = unreal.MaterialEditingLibrary
#: Montage Notify and Montage Notify Window, the classes the import gives events and windows.
NOTIFY_CLASSES = ("AnimNotify_PlayMontageNotify", "AnimNotify_PlayMontageNotifyWindow")
#: The most seconds the screenshot may take to be written.
SHOT_TIMEOUT = 120.0
#: Seconds the mesh plays for the post-process readback.
PLAY_SECONDS = 2.0


def report(**values):
    """One ``AGENT_UE {json}`` line for ``ue.results``."""
    unreal.log("AGENT_UE " + json.dumps(values, sort_keys=True))


def argument(name, default=None):
    """The run's argument ``name`` (``AGENT_UE_ARG_<NAME>``, as ``ue.run_script`` passes it), or ``default``."""
    return os.environ.get("AGENT_UE_ARG_" + name.upper(), default)


def run_file(path):
    """Run a Python file as the editor's console would; its globals."""
    namespace = {"__file__": str(path), "__name__": "__agent_import__"}
    exec(compile(Path(path).read_text(encoding="utf-8"), str(path), "exec"), namespace)  # noqa: S102 (the export's own script, or build_toon_master.py)
    return namespace


def _path(obj):
    """``obj``'s path name, or None for no object."""
    return None if obj is None else obj.get_path_name()


def _vector(value):
    """A vector's components as a list: [x, y, z]."""
    return [value.x, value.y, value.z]


def _readback():
    """The plugin's ``unreal.AgentReadbackLibrary``; RuntimeError, saying to build and enable the
    BlenderAgentRuntime plugin, when this project lacks it."""
    library = getattr(unreal, "AgentReadbackLibrary", None)
    if library is None:
        raise RuntimeError("unreal.AgentReadbackLibrary is missing: build and enable BlenderAgent's "
                           "BlenderAgentRuntime plugin (tools/agent/unreal/Plugins) in this project")
    return library


def find_mesh(destination, kind):
    """The first static or skeletal mesh (``kind``, the manifest's) in the folder ``destination``;
    RuntimeError if there is none."""
    cls = unreal.StaticMesh if kind == "static" else unreal.SkeletalMesh
    for path in unreal.EditorAssetLibrary.list_assets(destination, recursive=False):
        asset = unreal.load_asset(path)
        if isinstance(asset, cls):
            return asset
    raise RuntimeError(f"no {cls.__name__} in {destination}")


def read_levels(mesh):
    """Each LOD level (``AgentReadbackLibrary.get_levels``: 5.9's Python reads no skeletal levels or screen sizes)."""
    levels = []
    for index, level in enumerate(_readback().get_levels(mesh)):
        has = level.get_editor_property("has_bounds")
        levels.append({"level": index, "triangles": level.get_editor_property("triangles"),
                       "vertices": level.get_editor_property("vertices"),
                       "bounds": [_vector(level.get_editor_property("min")), _vector(level.get_editor_property("max"))]
                       if has else None,
                       "morph_targets": sorted(str(n) for n in level.get_editor_property("morph_targets")),
                       "screen_size": level.get_editor_property("screen_size"),
                       "render_screen_size": level.get_editor_property("render_screen_size")})
    return levels


def read_bones(mesh):
    """The mesh's bones (the plugin's ``get_bones``): their ``count``, the ``roots``, the ``names`` in
    order and each one's parent (None at a root)."""
    bones = [(str(b.get_editor_property("name")), str(b.get_editor_property("parent")))
             for b in _readback().get_bones(mesh)]
    return {"count": len(bones), "roots": sorted(name for name, parent in bones if parent == "None"),
            "names": [name for name, _ in bones],
            "parents": {name: None if parent == "None" else parent for name, parent in bones}}


def read_sockets(mesh):
    """Each socket, its bone "" on a static mesh (a static mesh's sockets are protected from 5.9's Python)."""
    found = []
    for socket in _readback().get_sockets(mesh):
        bone = str(socket.get_editor_property("bone"))
        found.append({"name": str(socket.get_editor_property("name")), "bone": "" if bone == "None" else bone,
                      "location": _vector(socket.get_editor_property("location"))})
    return found


def read_instance(instance):
    """A material instance's parent, every parameter it has with its value, and whether it is Masked."""
    values = {"scalars": {}, "vectors": {}, "textures": {}, "flags": {}}
    for name in LIBRARY.get_scalar_parameter_names(instance):
        values["scalars"][str(name)] = LIBRARY.get_material_instance_scalar_parameter_value(instance, name)
    for name in LIBRARY.get_vector_parameter_names(instance):
        colour = LIBRARY.get_material_instance_vector_parameter_value(instance, name)
        values["vectors"][str(name)] = [colour.r, colour.g, colour.b, colour.a]
    for name in LIBRARY.get_texture_parameter_names(instance):
        values["textures"][str(name)] = _path(LIBRARY.get_material_instance_texture_parameter_value(instance, name))
    for name in LIBRARY.get_static_switch_parameter_names(instance):
        values["flags"][str(name)] = bool(LIBRARY.get_material_instance_static_switch_parameter_value(instance, name))
    overrides = instance.get_editor_property("base_property_overrides")
    masked = (bool(overrides.get_editor_property("override_blend_mode"))
              and overrides.get_editor_property("blend_mode") == unreal.BlendMode.BLEND_MASKED)
    return {"parent": _path(instance.get_editor_property("parent")), "path": instance.get_path_name(), **values,
            "masked": masked}


def read_materials(mesh, kind, destination):
    """``mesh``'s slots (each ``slot``, ``material`` and ``overlay``; ``kind`` the manifest's) and every
    material instance in ``destination`` by name (``read_instance``'s)."""
    slots = list(mesh.get_editor_property("static_materials" if kind == "static" else "materials"))
    each = [{"slot": str(slot.get_editor_property("material_slot_name")),
             "material": _path(slot.get_editor_property("material_interface")),
             "overlay": _path(slot.get_editor_property("overlay_material_interface"))} for slot in slots]
    instances = {}
    for path in unreal.EditorAssetLibrary.list_assets(destination, recursive=False):
        asset = unreal.load_asset(path)
        if isinstance(asset, unreal.MaterialInstanceConstant):
            instances[asset.get_name()] = read_instance(asset)
    return {"slots": each, "instances": instances}


def _shapes(counts):
    """Shape counts (a body's, or a static mesh's collision) by kind: BOX, SPHERE, CAPSULE and CONVEX."""
    return {"BOX": counts.get_editor_property("boxes"), "SPHERE": counts.get_editor_property("spheres"),
            "CAPSULE": counts.get_editor_property("capsules"), "CONVEX": counts.get_editor_property("convexes")}


def _element(element):
    """One capsule or box of a ragdoll body, in component space at rest."""
    return {"shape": str(element.get_editor_property("shape")), "radius": element.get_editor_property("radius"),
            "length": element.get_editor_property("length"), "size": _vector(element.get_editor_property("size")),
            "center": _vector(element.get_editor_property("center")), "axis": _vector(element.get_editor_property("axis"))}


def _joint(joint):
    """One constraint: its bones, each angle's motion and limit, the offset its frames have at rest
    (degrees on the child frame's twist, swing 2 and swing 1 axes), both frames' places, and the
    child frame's twist and swing 1 axes, in component space at rest."""
    return {"bone": str(joint.get_editor_property("bone")), "parent": str(joint.get_editor_property("parent")),
            "motions": {angle: str(joint.get_editor_property(f"{angle}_motion")) for angle in ("swing1", "swing2", "twist")},
            "limits": {angle: joint.get_editor_property(f"{angle}_limit") for angle in ("swing1", "swing2", "twist")},
            "offset": _vector(joint.get_editor_property("offset")),
            "position": _vector(joint.get_editor_property("position")),
            "parent_position": _vector(joint.get_editor_property("parent_position")),
            "twist_axis": _vector(joint.get_editor_property("twist_axis")),
            "swing1_axis": _vector(joint.get_editor_property("swing1_axis"))}


def read_physics(mesh):
    """The mesh's physics asset: each body's shapes by kind (``get_bodies``), and its mass (None when
    Unreal works it out) and capsules and boxes; each constraint (``get_ragdoll``: 5.9's Python
    reaches neither list)."""
    asset = mesh.get_editor_property("physics_asset")
    if asset is None:
        return {"asset": None, "bodies": [], "joints": []}
    ragdoll = _readback().get_ragdoll(mesh)
    held = {str(body.get_editor_property("bone")): body for body in ragdoll.get_editor_property("bodies")}
    bodies = []
    for body in _readback().get_bodies(asset):
        bone = str(body.get_editor_property("bone"))
        own = held.get(bone)
        mass = own.get_editor_property("mass") if own is not None else -1.0
        bodies.append({"bone": bone, "shapes": _shapes(body.get_editor_property("shapes")),
                       "mass": mass if mass >= 0.0 else None,
                       "elements": [] if own is None else [_element(e) for e in own.get_editor_property("elements")]})
    return {"asset": asset.get_path_name(), "bodies": bodies,
            "joints": [_joint(joint) for joint in ragdoll.get_editor_property("joints")]}


def read_notifies(sequence):
    """Each notify of ``sequence``: its class, name, trigger time, duration and track, in time order."""
    library = unreal.AnimationLibrary
    found = []
    for track in library.get_animation_notify_track_names(sequence):
        for event in library.get_animation_notify_events_for_track(sequence, track):
            found.append(_notify(library, event, str(track)))
    return sorted(found, key=lambda n: (n["time"], str(n["name"])))


def _notify(library, event, track):
    """One notify ``event`` of ``track``: its class, name, trigger time, duration and track."""
    notify = event.get_editor_property("notify") or event.get_editor_property("notify_state_class")
    name = notify.get_editor_property("notify_name") if notify is not None and hasattr(notify, "notify_name") else None
    return {"class": notify.get_class().get_name() if notify is not None else None,
            "name": str(name) if name is not None else None,
            "time": library.get_anim_notify_event_trigger_time(event),
            "duration": library.get_anim_notify_event_duration(event), "track": track}


def named_after(paths, stem, others):
    """The ``paths`` named after a file's stem: the one of that very name first, then those Unreal
    named with a take's name added (``<stem>_<take>``) that no longer stem among ``others`` names
    (A_Walk_Fast is not a take of A_Walk)."""
    longer = [other for other in others if other != stem and other.startswith(stem + "_")]
    exact = [p for p in paths if p.rsplit("/", 1)[-1] == stem]
    takes = sorted(p for p in paths if (leaf := p.rsplit("/", 1)[-1]).startswith(stem + "_")
                   and not any(leaf == o or leaf.startswith(o + "_") for o in longer))
    return exact + takes


def pose_size(sequence):
    """The size ``sequence`` plays at, against its skeleton's: at its start, the median of its
    bones' world scales (each the mean of its axes) over the reference pose's. 1 when the import
    put the reference pose's root offset on its root keys, 1/100 when not (see the import
    script's animation options)."""
    poses = unreal.AnimPoseExtensions
    pose = poses.get_anim_pose_at_time(sequence, 0.0, unreal.AnimPoseEvaluationOptions())
    world = unreal.AnimPoseSpaces.WORLD
    ratios = []
    for bone in poses.get_bone_names(pose):
        posed = poses.get_bone_pose(pose, bone, world).scale3d
        rest = poses.get_ref_bone_pose(pose, bone, world).scale3d
        size = (abs(rest.x) + abs(rest.y) + abs(rest.z)) / 3.0
        if size > 0.0:
            ratios.append((abs(posed.x) + abs(posed.y) + abs(posed.z)) / 3.0 / size)
    ratios.sort()
    return ratios[len(ratios) // 2] if ratios else None


def read_animations(destination, manifest):
    """Each of the manifest's animations as imported: the sequence in ``<destination>/Animations``
    named after its file (Unreal may add the take's name)."""
    folder = f"{destination}/Animations"
    paths = ([p.split(".")[0] for p in unreal.EditorAssetLibrary.list_assets(folder, recursive=False)]
             if unreal.EditorAssetLibrary.does_directory_exist(folder) else [])
    found = {}
    stems = [Path(animation["file"]).stem for animation in manifest.get("animations", [])]
    for animation in manifest.get("animations", []):
        stem = Path(animation["file"]).stem
        named = named_after(paths, stem, stems)
        sequence = unreal.load_asset(named[0]) if named else None
        if not isinstance(sequence, unreal.AnimSequence):
            found[animation["action"]] = {"path": f"{folder}/{stem}", "missing": True}
            continue
        found[animation["action"]] = {"path": named[0], "keys": unreal.AnimationLibrary.get_num_keys(sequence),
                                      "length": sequence.get_play_length(),
                                      "root_motion": bool(sequence.get_editor_property("enable_root_motion")),
                                      "size": pose_size(sequence), "notifies": read_notifies(sequence)}
    return found


def read_lightmap(mesh):
    """A static mesh's lightmap UV channel (``uv_index``) and ``resolution``, and the levels that
    generate lightmap UVs (``generated``)."""
    subsystem = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    generated = [level for level in range(subsystem.get_lod_count(mesh))
                 if subsystem.get_lod_build_settings(mesh, level).get_editor_property("generate_lightmap_u_vs")]
    return {"uv_index": mesh.get_editor_property("light_map_coordinate_index"),
            "resolution": mesh.get_editor_property("light_map_resolution"), "generated": generated}


def read_springs(destination, name):
    """The springs asset ``<destination>/DA_<name>_Springs``: each spring's name, bones and settings,
    and each collider's bone, radius, head and tail; None and no springs when it is not there."""
    path = f"{destination}/DA_{name}_Springs"
    asset = unreal.load_asset(path) if unreal.EditorAssetLibrary.does_asset_exist(path) else None
    if asset is None:
        return {"asset": None, "springs": [], "colliders": []}
    springs = [{"name": str(c.get_editor_property("name")), "bones": [str(b) for b in c.get_editor_property("bones")],
                "stiffness": c.get_editor_property("stiffness"), "drag": c.get_editor_property("drag"),
                "gravity_power": c.get_editor_property("gravity_power"),
                "gravity_dir": _vector(c.get_editor_property("gravity_dir")),
                "hit_radius": c.get_editor_property("hit_radius")} for c in asset.get_editor_property("springs")]
    colliders = [{"bone": str(c.get_editor_property("bone")), "radius": c.get_editor_property("radius"),
                  "head": _vector(c.get_editor_property("head")), "tail": _vector(c.get_editor_property("tail"))}
                 for c in asset.get_editor_property("colliders")]
    return {"asset": asset.get_path_name(), "springs": springs, "colliders": colliders}


def read_cloth(mesh):
    """The mesh's clothing assets (the plugin's get_cloth: 5.9's Python reaches neither their
    binding nor their masks): each one's section, slot (None when bound to none), simulated
    vertices in component space at rest, masks and Chaos settings."""
    found = []
    for cloth in _readback().get_cloth(mesh):
        material = str(cloth.get_editor_property("material"))
        found.append({"name": str(cloth.get_editor_property("name")), "lod": cloth.get_editor_property("lod"),
                      "section": cloth.get_editor_property("section"),
                      "material": None if material == "None" else material,
                      "vertices": [_vector(v) for v in cloth.get_editor_property("vertices")],
                      **{key: list(cloth.get_editor_property(key))
                         for key in ("max_distance", "backstop_distance", "backstop_radius")},
                      **{key: cloth.get_editor_property(key)
                         for key in ("edge_stiffness", "bending_stiffness", "damping", "gravity_scale")}})
    return found


def read_post_process(mesh, animations):
    """The mesh's post-process Anim Blueprint (its class's path, or None), and how far it moved
    each bone (centimetres, ``motion``) while the mesh played the first of ``animations`` the import
    made, or its reference pose without one, for PLAY_SECONDS (the plugin's play_post_process)."""
    blueprint = mesh.get_editor_property("post_process_anim_blueprint")
    if blueprint is None:
        return {"blueprint": None, "animation": None, "motion": {}}
    path = next((found["path"] for found in animations.values() if not found.get("missing")), None)
    sequence = unreal.load_asset(path) if path else None
    motion = _readback().play_post_process(mesh, sequence, PLAY_SECONDS)
    return {"blueprint": blueprint.get_path_name(), "animation": path,
            "motion": {str(m.get_editor_property("bone")): m.get_editor_property("max_displacement") for m in motion}}


def read_back(manifest, destination):
    """The readback of the export ``manifest`` names, imported into ``destination`` (module notes), its
    ``render`` None as yet; a part its kind or manifest lacks is None."""
    kind, name = manifest["kind"], manifest["name"]
    mesh = find_mesh(destination, kind)
    static = kind == "static"
    animations = read_animations(destination, manifest)
    return {"format": "AGENT_ROUNDTRIP", "version": 1, "name": name, "kind": kind, "mesh": mesh.get_path_name(),
            "lods": read_levels(mesh), "bones": None if static else read_bones(mesh),
            "sockets": read_sockets(mesh), "materials": read_materials(mesh, kind, destination),
            "collision": _shapes(_readback().get_collision(mesh)) if static else None,
            "physics": None if static else read_physics(mesh),
            "animations": animations,
            "lightmap": read_lightmap(mesh) if static else None,
            "springs": read_springs(destination, name) if manifest.get("springs") else None,
            "cloth": None if static else read_cloth(mesh),
            "post_process": None if static or not manifest.get("springs") else read_post_process(mesh, animations),
            "render": None}


def write(out, record):
    """``record`` written to the JSON file ``out``."""
    Path(out).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


class Shot:
    """A screenshot of ``mesh`` from its front, taken ``wait`` seconds on (editor ticks), then the
    readback written with it."""

    def __init__(self, mesh, record, out, file, wait, light, front):
        self.record, self.out, self.file, self.wait = record, out, Path(file), wait
        self.task, self.taken_at = None, None
        self.camera = self.stage(mesh, light, front)
        self.start = time.monotonic()
        if self.file.exists():
            self.file.unlink()
        # The -ExecutePythonScript runner quits the editor on the tick after the script returns,
        # unless it is kept alive; finish() lets it quit.
        unreal.EditorPythonScripting.set_keep_python_script_alive(True)
        self.handle = unreal.register_slate_post_tick_callback(self.tick)

    @staticmethod
    def stage(mesh, light, front):
        """The mesh at the origin, a movable sun toward ``light``, fixed exposure, a camera on ``front``."""
        actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        for actor in actors.get_all_level_actors():
            if isinstance(actor, unreal.DirectionalLight):
                actors.destroy_actor(actor)
        _ = actors.spawn_actor_from_object(mesh, unreal.Vector(0.0, 0.0, 0.0))
        bounds = mesh.get_bounds()
        target, radius = bounds.origin, bounds.sphere_radius
        sun = actors.spawn_actor_from_class(unreal.DirectionalLight, target + unreal.Vector(0.0, 0.0, 4.0 * radius),
                                            unreal.MathLibrary.make_rot_from_x(unreal.Vector(-light[0], -light[1], -light[2])))
        component = sun.get_component_by_class(unreal.DirectionalLightComponent)
        component.set_mobility(unreal.ComponentMobility.MOVABLE)
        component.set_intensity(math.pi)  # the view's light colour is intensity / pi: 1
        try:
            volume = actors.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0.0, 0.0, 0.0))
            volume.set_editor_property("unbound", True)
            settings = volume.get_editor_property("settings")
            for key, value in (("auto_exposure_method", unreal.AutoExposureMethod.AEM_MANUAL), ("auto_exposure_bias", 0.0),
                               ("auto_exposure_apply_physical_camera_exposure", False)):
                settings.set_editor_property("override_" + key, True)
                settings.set_editor_property(key, value)
            volume.set_editor_property("settings", settings)
        except Exception as ex:  # noqa: BLE001 (any 5.9 API difference here only loses the fixed exposure)
            unreal.log_warning(f"exposure left automatic: {ex}")
        fov = 30.0
        distance = 1.15 * radius / math.tan(math.radians(fov / 2.0))
        place = target + unreal.Vector(front[0] * distance, front[1] * distance, front[2] * distance)
        camera = actors.spawn_actor_from_class(unreal.CameraActor, place,
                                               unreal.MathLibrary.find_look_at_rotation(place, target))
        view = camera.get_component_by_class(unreal.CameraComponent)
        view.set_editor_property("field_of_view", fov)
        view.set_editor_property("constrain_aspect_ratio", False)
        return camera

    def tick(self, _delta):
        """Each editor tick until done: ``step``; if it raises, ``done`` with no file and the error."""
        if self.handle is None:  # done: a tick Unreal has not let go of yet
            return
        try:
            self.step()
        except Exception as ex:  # noqa: BLE001 (a tick that raises must still write the readback and quit)
            self.done(None, f"{type(ex).__name__}: {ex}")

    def step(self):
        """The screenshot taken once ``wait`` has passed; then ``done`` once its file is there, or with an
        error after ``SHOT_TIMEOUT``."""
        now = time.monotonic()
        if self.taken_at is None:
            if now - self.start >= self.wait:
                self.task = unreal.AutomationLibrary.take_high_res_screenshot(1024, 1024, str(self.file), self.camera)
                self.taken_at = now
            return
        if self.file.exists():
            self.done(str(self.file), "")
        elif now - self.taken_at > SHOT_TIMEOUT:
            finished = self.task is not None and self.task.is_task_done()
            self.done(None, f"no offscreen device: {self.file.name} was not written in {SHOT_TIMEOUT:.0f} s "
                            f"(task done: {finished})")

    def done(self, file, error):
        """The readback written with its ``render`` (``file`` and ``error``), the ``roundtrip`` step
        reported (ok: the readback is written) and the ``render`` step (ok unless ``error``; neither
        when writing raised); then, whatever those raised, the tick unregistered and the editor let
        quit, last."""
        handle, self.handle = self.handle, None
        with contextlib.ExitStack() as last:
            last.callback(unreal.EditorPythonScripting.set_keep_python_script_alive, False)
            if handle is not None:
                last.callback(unreal.unregister_slate_post_tick_callback, handle)
            self.record["render"] = {"file": file, "error": error}
            write(self.out, self.record)
            report(step="roundtrip", ok=True, render=self.record["render"])
            report(step="render", ok=not error, file=file, error=error)


def main(out):
    """The export imported by its own ``script`` (the toon masters built first when it needs them and
    they are missing) and read back: written to ``out`` at once (None), or with ``shot`` after the
    screenshot (the ``Shot``)."""
    script, manifest_file = argument("script"), argument("manifest")
    if not script or not manifest_file:
        raise RuntimeError("pass the export's import_<name>.py and manifest.json as AGENT_UE_ARG_SCRIPT and "
                           "AGENT_UE_ARG_MANIFEST")
    _ = _readback()
    manifest = json.loads(Path(manifest_file).read_text(encoding="utf-8"))
    if manifest.get("toon") and not unreal.EditorAssetLibrary.does_asset_exist(TOON_MATERIAL):
        _ = run_file(HERE / "build_toon_master.py")
    namespace = run_file(script)
    record = read_back(namespace["MANIFEST"], namespace["DESTINATION"])
    shot = argument("shot")
    if not shot:
        write(out, record)
        report(step="roundtrip", ok=True)
        return None
    light = [float(v) for v in argument("light", "1,0.3,0.4").split(",")]
    front = [float(v) for v in manifest.get("axes", {}).get("front", [0.0, 1.0, 0.0])]
    mesh = find_mesh(namespace["DESTINATION"], manifest["kind"])
    return Shot(mesh, record, out, shot, float(argument("wait", "90")), light, front)


_out = argument("out")
try:
    if not _out:
        raise RuntimeError("no out: pass the readback's JSON file as AGENT_UE_ARG_OUT")
    _shot = main(_out)
except Exception as ex:  # written and reported; raised again, the runner quits with exit code 1
    unreal.log_error(f"roundtrip_ue failed: {type(ex).__name__}: {ex}")
    if _out:
        write(_out, {"format": "AGENT_ROUNDTRIP", "version": 1, "error": f"{type(ex).__name__}: {ex}"})
    report(step="roundtrip", ok=False, error=f"{type(ex).__name__}: {ex}")
    raise
