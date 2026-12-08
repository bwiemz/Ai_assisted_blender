# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The Unreal side of the lookdev gym (``gym.run``), run in Unreal Editor 5.9 with a renderer by
``ue.run_script``: import an export with its own script, then shoot it from each view with an
orthographic camera, lit under a lighting preset, then with every material slot and overlay set
to ``M_AgentMask`` (unlit white) on black; write where the shots are.

Arguments (``AGENT_UE_ARG_<NAME>``): ``script`` and ``manifest`` (the export's); ``out`` (the JSON
this writes: ``format`` ``AGENT_GYM_UE``, ``shots`` (per shot ``view``, ``time`` (None but for a
strip), ``lit`` and ``mask``, PNG paths) and ``error``); ``shots`` (the folder for the PNGs);
``views`` (JSON: per view ``view``, ``direction`` toward the camera and ``up``, in Unreal's axes);
``centre`` (JSON) and ``radius`` (centimetres: the sphere to frame); ``size`` (pixels a side);
``lighting`` (the preset, JSON, as ``gym.lighting_preset`` gives it); ``wait`` (seconds before the
first shot, for the import's shaders to compile). Each camera sits on its direction at twice the
radius from the centre and sees ``ORTHO_SCALE`` radii to each side, as ``agent.snapshot`` frames a
view.

For a contact strip (``gym.strip``), also ``animation`` (the manifest's action) and ``times``
(JSON, seconds): the one view is shot at each time of the action's sequence, played on the
skeletal mesh actor in single-node mode, not playing, at that position.

The masters (``build_toon_master.py``) are built first when ``M_AgentToon``, ``M_AgentMask`` or
``M_AgentPostOutline`` is missing or was built by another ``build_toon_master.py`` than the one
beside this file (``stale_masters``: each master carries its builder's digest as the asset
metadata tag ``BlenderAgentBuilder``; an older one's HLSL or parameters would be kept), or, for a
toon export, ``M_AgentToon`` declares no parameter of the export's toon contract (a master built
before the parameter existed: the instance's value would do nothing).

The level's directional lights are replaced by the preset's key (its sun), with forward-shading
priority 1; an unbound post-process volume holds the preset's settings. A toon rig also replaces
the level's sky lights by its fill (a movable sky light on the engine's ``FILL_CUBEMAP``, tinted),
grades colour (``color_saturation`` and ``color_contrast``: (1, 1, 1, value)) and, with its
outline on, puts a dynamic instance of ``M_AgentPostOutline`` in the volume with its parameters.
Its rim, a movable directional light lighting specular only (diffuse scale 0, no shadows, not the
atmosphere's sun), is added ``RIM_AFTER`` seconds later: the toon master reads the view's main
directional light, which Unreal takes to be the first movable or stationary one added to the
scene, and never chooses again when one is removed, so the key must be in place, done, first.
Then the lights and the volume are read back into the record's ``lighting`` (``gym.applied``
judges it): ``directional_lights`` (in the level), ``key``, ``fill`` and ``rim`` (``direction``
toward an aimed light, ``intensity``, ``color`` linear, the rim's ``diffuse_scale`` and
``specular_scale``), ``post`` (each preset setting, None unless overridden), ``grading``,
``outline`` (its ``weight`` in the volume and parameters), ``blendables`` (every blendable in the
volume: its ``name``, ``weight`` and whether it is the ``outline``), and ``view_mode``. Before the mask
shots the volume goes neutral: exposure 2^0 (an unlit white at 1), no grading, no outline. The
meshes show their first LOD whatever their size on screen, as Blender draws the export's
full-detail objects, and posed by the animation alone, as Blender shoots the skinned mesh: no
cloth simulation (``bDisableClothSimulation``) and no post-process Anim Blueprint (the springs',
``bDisablePostProcessBlueprint``).

The shots are taken in the Lit view mode. A level viewport locked to an orthographic camera (as
``take_high_res_screenshot`` locks it) is an orthographic viewport, whose view mode is Unlit by
default; Unlit turns the Lighting show flag off, and then Unreal ignores the volume's exposure (2^0
whatever its bias) and draws no light but the view's main one, which the toon master reads itself.
So the first camera is piloted, the viewport's view mode set to Lit (its orthographic one, as the
viewport is then orthographic) and read back into ``view_mode``, and the pilot ejected; the
shots lock each camera to the viewport again, so ``view_mode`` is read once more while the first
lit shot is taken, its camera locked, and recorded as the shot's.
"""

# pyright: basic

import contextlib
import hashlib
import json
import os
import time
from pathlib import Path

import unreal

HERE = Path(__file__).resolve().parent
TOON_MATERIAL = "/Game/BlenderAgent/M_AgentToon"
MASK_MATERIAL = "/Game/BlenderAgent/M_AgentMask"
POST_OUTLINE = "/Game/BlenderAgent/M_AgentPostOutline"
#: The masters' builder, and the metadata tag it stamps each master with: its own digest.
BUILDER = HERE / "build_toon_master.py"
BUILDER_TAG = "BlenderAgentBuilder"
#: The fill's sky: an engine cubemap, tinted by the fill's colour.
FILL_CUBEMAP = "/Engine/MapTemplates/Sky/DaylightAmbientCubemap"
#: Seconds after the key before the rim is added (several frames: the key's render state settles).
RIM_AFTER = 1.0
#: Radii the camera sees to each side of the centre (``agent.snapshot``'s framing).
ORTHO_SCALE = 1.05
#: The most seconds a screenshot may take to be written.
SHOT_TIMEOUT = 120.0
#: Seconds after the mask goes on before its first shot, for its shader to compile.
MASK_WAIT = 20.0
#: Seconds the viewport shows a camera before its shot (temporal anti-aliasing settles).
SETTLE = 1.0
#: Seconds a written file must keep its size before it counts as done.
STEADY = 0.5


def report(**values):
    """One ``AGENT_UE {json}`` line for ``ue.results``."""
    unreal.log("AGENT_UE " + json.dumps(values, sort_keys=True))


def argument(name, default=None):
    """The run's argument ``name`` (``AGENT_UE_ARG_<NAME>``, as ``ue.run_script`` passes it), or ``default``."""
    return os.environ.get("AGENT_UE_ARG_" + name.upper(), default)


def needed(name):
    """The run's argument ``name``; RuntimeError when it is missing or empty."""
    value = argument(name)
    if not value:
        raise RuntimeError(f"pass {name} as AGENT_UE_ARG_{name.upper()}")
    return value


#: The toon contract's parameter groups and the kinds the material library lists them by.
_KINDS = {"scalars": "scalar", "vectors": "vector", "textures": "texture", "flags": "static_switch"}


def master_lacks(manifest_path, manifest):
    """The parameters of the export's toon contract ``M_AgentToon`` does not declare (all of them
    when there is no M_AgentToon); none for an export without a toon contract."""
    if not manifest.get("toon"):
        return []
    contract = json.loads((Path(manifest_path).parent / manifest["toon"]).read_text(encoding="utf-8"))
    material = unreal.load_asset(TOON_MATERIAL) if unreal.EditorAssetLibrary.does_asset_exist(TOON_MATERIAL) else None
    names = {}
    if material is not None:
        names = {kind: {str(n) for n in getattr(unreal.MaterialEditingLibrary, f"get_{kind}_parameter_names")(material)}
                 for kind in _KINDS.values()}
    return sorted(key for group, kind in _KINDS.items() for key in contract.get(group, {}) if key not in names.get(kind, ()))


def stale_masters():
    """The masters this script uses (by name) that are missing or were not built by ``BUILDER`` as
    it is now (their ``BUILDER_TAG`` is not its digest: the first 16 hex digits of its SHA-256)."""
    digest = hashlib.sha256(BUILDER.read_bytes()).hexdigest()[:16]
    assets = unreal.EditorAssetLibrary
    return [path.rsplit("/", 1)[-1] for path in (TOON_MATERIAL, MASK_MATERIAL, POST_OUTLINE)
            if not assets.does_asset_exist(path) or assets.get_metadata_tag(unreal.load_asset(path), BUILDER_TAG) != digest]


# run_file, find_mesh and named_after are roundtrip_ue.py's: that file runs its round-trip when loaded.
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


def write(out, record):
    """``record`` written to the JSON file ``out``."""
    Path(out).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def _vector(values):
    """The first three of ``values`` as a ``Vector``."""
    return unreal.Vector(float(values[0]), float(values[1]), float(values[2]))


def _colour(values):
    """The first three of ``values`` as an opaque ``LinearColor``."""
    return unreal.LinearColor(float(values[0]), float(values[1]), float(values[2]), 1.0)


def _linear(colour):
    """An 8-bit sRGB ``Color`` (a light's) as linear RGB."""
    def channel(value):
        """An 8-bit sRGB channel ``value`` as linear, 0 to 1."""
        c = value / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return [channel(colour.r), channel(colour.g), channel(colour.b)]


def _plain(value):
    """A post-process setting as JSON: an enum by its name."""
    return value if isinstance(value, (bool, int, float, str)) else getattr(value, "name", str(value))


def directional(light, priority):
    """A movable directional light toward ``light``'s direction (from the light), its intensity and colour."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    actor = actors.spawn_actor_from_class(unreal.DirectionalLight, unreal.Vector(0.0, 0.0, 0.0),
                                          unreal.MathLibrary.make_rot_from_x(-_vector(light["direction"])))
    component = actor.get_component_by_class(unreal.DirectionalLightComponent)
    component.set_mobility(unreal.ComponentMobility.MOVABLE)
    component.set_intensity(float(light["intensity"]))
    component.set_light_color(_colour(light["color"]))
    component.set_editor_property("forward_shading_priority", priority)
    return actor


def stage(mesh, preset):
    """The mesh at the origin at its first LOD, the preset's key (and a rig's fill), and its
    post-process volume (module notes); the rig, whose ``finish`` adds the rim later."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for actor in actors.get_all_level_actors():
        if isinstance(actor, unreal.DirectionalLight) or (preset.get("fill") and isinstance(actor, unreal.SkyLight)):
            actors.destroy_actor(actor)
    shown = actors.spawn_actor_from_object(mesh, unreal.Vector(0.0, 0.0, 0.0))
    for component in shown.get_components_by_class(unreal.MeshComponent):
        if isinstance(component, unreal.SkinnedMeshComponent):
            component.set_forced_lod(1)  # 1 is LOD 0; 0 lets the screen size choose
            if isinstance(component, unreal.SkeletalMeshComponent):  # the animation alone, as Blender shoots it
                component.set_editor_property("disable_cloth_simulation", True)
                component.set_editor_property("disable_post_process_blueprint", True)
        elif isinstance(component, unreal.StaticMeshComponent):
            component.set_forced_lod_model(1)
    key = directional(preset["key"], 1)
    fill = None
    if preset.get("fill"):
        fill = actors.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(0.0, 0.0, 0.0))
        sky = fill.get_component_by_class(unreal.SkyLightComponent)
        sky.set_mobility(unreal.ComponentMobility.MOVABLE)
        sky.set_editor_property("source_type", unreal.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP)
        sky.set_cubemap(unreal.load_asset(FILL_CUBEMAP))
        sky.set_intensity(float(preset["fill"]["intensity"]))
        sky.set_light_color(_colour(preset["fill"]["color"]))
        sky.recapture_sky()
    volume = actors.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0.0, 0.0, 0.0))
    volume.set_editor_property("unbound", True)
    settings = volume.get_editor_property("settings")
    for name, value in preset["post"].items():
        if name == "auto_exposure_method":
            value = getattr(unreal.AutoExposureMethod, value)
        settings.set_editor_property("override_" + name, True)
        settings.set_editor_property(name, value)
    grading = preset.get("grading")
    if grading:
        for name, part in (("color_saturation", "saturation"), ("color_contrast", "contrast")):
            settings.set_editor_property("override_" + name, True)
            settings.set_editor_property(name, unreal.Vector4(1.0, 1.0, 1.0, float(grading[part])))
    outline = None
    if preset.get("outline") and preset["outline"]["enabled"]:
        world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        outline = unreal.MaterialLibrary.create_dynamic_material_instance(world, unreal.load_asset(POST_OUTLINE))
        for name, part in (("Width", "width"), ("DepthThreshold", "depth_threshold"),
                           ("NormalThreshold", "normal_threshold")):
            outline.set_scalar_parameter_value(name, float(preset["outline"][part]))
        outline.set_vector_parameter_value("Color", _colour(preset["outline"]["color"]))
        settings.set_editor_property("weighted_blendables", unreal.WeightedBlendables(
            array=[unreal.WeightedBlendable(weight=1.0, object=outline)]))
    volume.set_editor_property("settings", settings)
    return shown, Rig(preset, key, fill, volume, outline)


class Rig:
    """The preset staged in the level (module notes): ``finish`` adds the rim and reads it all
    back into ``staged``; ``neutral`` readies the volume for the mask shots."""

    def __init__(self, preset, key, fill, volume, outline):
        self.preset, self.key, self.fill, self.volume, self.outline = preset, key, fill, volume, outline
        self.rim, self.staged, self.view_mode = None, None, None
        self.rim_at = time.monotonic() + RIM_AFTER

    def finish(self):
        """The rim added when the preset has one (specular only: module notes), then the staged lighting
        read back into ``staged``."""
        if self.preset.get("rim"):
            self.rim = directional(self.preset["rim"], 0)
            component = self.rim.get_component_by_class(unreal.DirectionalLightComponent)
            for name, value in (("diffuse_scale", 0.0), ("specular_scale", 1.0), ("cast_shadows", False),
                                ("atmosphere_sun_light", False)):
                component.set_editor_property(name, value)
        self.staged = self.read()

    def light(self, actor, kind, aimed):
        """The intensity and linear colour of ``actor``'s ``kind`` light, and, ``aimed``, the direction
        toward it."""
        component = actor.get_component_by_class(kind)
        found = {"intensity": component.get_editor_property("intensity"),
                 "color": _linear(component.get_editor_property("light_color"))}
        if aimed:
            forward = actor.get_actor_forward_vector()
            found["direction"] = [-forward.x, -forward.y, -forward.z]
        return found

    def read(self):
        """The staged lights and volume read back: the record's ``lighting`` (module notes)."""
        actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        settings = self.volume.get_editor_property("settings")
        found = {"view_mode": self.view_mode,
                 "directional_lights": sum(isinstance(a, unreal.DirectionalLight) for a in actors.get_all_level_actors()),
                 "key": self.light(self.key, unreal.DirectionalLightComponent, True),
                 "fill": self.light(self.fill, unreal.SkyLightComponent, False) if self.fill is not None else None,
                 "rim": None, "grading": None, "outline": None, "blendables": [],
                 "post": {name: _plain(settings.get_editor_property(name))
                          if settings.get_editor_property("override_" + name) else None
                          for name in self.preset["post"]}}
        if self.rim is not None:
            rim = self.rim.get_component_by_class(unreal.DirectionalLightComponent)
            found["rim"] = {**self.light(self.rim, unreal.DirectionalLightComponent, True),
                            "diffuse_scale": rim.get_editor_property("diffuse_scale"),
                            "specular_scale": rim.get_editor_property("specular_scale")}
        if self.preset.get("grading"):
            found["grading"] = {part: ([v.x, v.y, v.z, v.w] if settings.get_editor_property("override_" + name) else None)
                                for name, part in (("color_saturation", "saturation"), ("color_contrast", "contrast"))
                                for v in [settings.get_editor_property(name)]}
        for entry in settings.get_editor_property("weighted_blendables").get_editor_property("array"):
            held = entry.get_editor_property("object")
            mine = self.outline is not None and held == self.outline
            found["blendables"].append({"name": held.get_path_name() if held is not None else None,
                                        "weight": entry.get_editor_property("weight"), "outline": mine})
            if mine:
                ink = held.get_vector_parameter_value("Color")
                found["outline"] = {"weight": entry.get_editor_property("weight"),
                                    "width": held.get_scalar_parameter_value("Width"),
                                    "depth_threshold": held.get_scalar_parameter_value("DepthThreshold"),
                                    "normal_threshold": held.get_scalar_parameter_value("NormalThreshold"),
                                    "color": [ink.r, ink.g, ink.b]}
        return found

    def neutral(self):
        """The volume for the mask shots: exposure 2^0, no grading, no outline."""
        settings = self.volume.get_editor_property("settings")
        for name, value in (("auto_exposure_method", unreal.AutoExposureMethod.AEM_MANUAL),
                            ("auto_exposure_apply_physical_camera_exposure", False), ("auto_exposure_bias", 0.0),
                            ("color_saturation", unreal.Vector4(1.0, 1.0, 1.0, 1.0)),
                            ("color_contrast", unreal.Vector4(1.0, 1.0, 1.0, 1.0))):
            settings.set_editor_property("override_" + name, True)
            settings.set_editor_property(name, value)
        settings.set_editor_property("weighted_blendables", unreal.WeightedBlendables(array=[]))
        self.volume.set_editor_property("settings", settings)


def camera(view, centre, radius):
    """An orthographic camera on ``view``'s direction at twice ``radius`` from ``centre``, framing the sphere."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    toward = _vector(view["direction"]).normal()
    place = centre + toward * (2.0 * radius)
    shot = actors.spawn_actor_from_class(unreal.CameraActor, place,
                                         unreal.MathLibrary.make_rot_from_xz(-toward, _vector(view["up"])))
    lens = shot.get_component_by_class(unreal.CameraComponent)
    lens.set_editor_property("projection_mode", unreal.CameraProjectionMode.ORTHOGRAPHIC)
    lens.set_editor_property("ortho_width", 2.0 * ORTHO_SCALE * radius)
    lens.set_editor_property("auto_calculate_ortho_planes", False)
    lens.set_editor_property("ortho_near_clip_plane", 0.0)
    lens.set_editor_property("ortho_far_clip_plane", 4.0 * radius)
    lens.set_editor_property("constrain_aspect_ratio", False)
    return shot


def lit_view(shot):
    """The level viewport's view mode, seen through the orthographic camera ``shot``, set to Lit
    (module notes); the mode read back by name while it is piloted."""
    level = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    level.pilot_level_actor(shot)
    try:
        unreal.AutomationLibrary.set_editor_active_viewport_view_mode(unreal.ViewModeIndex.VMI_LIT)
        return _plain(unreal.AutomationLibrary.get_editor_active_viewport_view_mode())
    finally:
        level.eject_pilot_level_actor()


def named_after(paths, stem, others):
    """The ``paths`` named after a file's stem: the one of that very name first, then those Unreal
    named with a take's name added (``<stem>_<take>``) that no longer stem among ``others`` names
    (A_Walk_Fast is not a take of A_Walk)."""
    longer = [other for other in others if other != stem and other.startswith(stem + "_")]
    exact = [p for p in paths if p.rsplit("/", 1)[-1] == stem]
    takes = sorted(p for p in paths if (leaf := p.rsplit("/", 1)[-1]).startswith(stem + "_")
                   and not any(leaf == o or leaf.startswith(o + "_") for o in longer))
    return exact + takes


def sequence_of(manifest, action, destination):
    """The imported sequence of the manifest's ``action``: in ``<DESTINATION>/Animations``, named
    after its file (Unreal may add the take's name), as ``roundtrip_ue.read_animations`` finds it."""
    animations = manifest.get("animations", [])
    entry = next((a for a in animations if a["action"] == action), None)
    if entry is None:
        raise RuntimeError(f"the manifest has no animation {action!r}")
    folder = f"{destination}/Animations"
    paths = [p.split(".")[0] for p in unreal.EditorAssetLibrary.list_assets(folder, recursive=False)]
    stems = [Path(a["file"]).stem for a in animations]
    named = named_after(paths, Path(entry["file"]).stem, stems)
    sequence = unreal.load_asset(named[0]) if named else None
    if isinstance(sequence, unreal.AnimSequence):
        return sequence
    raise RuntimeError(f"no sequence of {action!r} in {folder}")


def posed_at(shown, sequence, time):
    """Poses ``shown``'s skeletal meshes: ``sequence`` in single-node mode, not playing, at ``time``
    seconds. OverrideAnimationData ticks the animation once and refreshes the bones itself, which
    an editor world (where animation does not tick) needs. Its SetAnimationMode initialises the
    instance with the new position only when the mode changes, so a component already in
    single-node mode would keep its first time: each pose leaves that mode first."""
    def pose():
        """``shown``'s skeletal meshes posed: out of single-node mode, then ``sequence`` at ``time`` seconds."""
        for component in shown.get_components_by_class(unreal.SkeletalMeshComponent):
            component.set_animation_mode(unreal.AnimationMode.ANIMATION_BLUEPRINT)
            component.override_animation_data(sequence, False, False, float(time), 0.0)
    return pose


def mask(shown, material):
    """Every material slot and the overlay of ``shown``'s meshes set to ``material``."""
    for component in shown.get_components_by_class(unreal.MeshComponent):
        for index in range(component.get_num_materials()):
            component.set_material(index, material)
        component.set_overlay_material(material)


class Shots:
    """Each job lit, then each masked, a screenshot at a time on editor ticks; then the record
    written. A job is ``view``, ``time`` (None but for a strip), ``camera`` and ``pose`` (None, or
    what poses the mesh before its shots)."""

    def __init__(self, shown, jobs, folder, size, wait, out, rig):
        self.shown, self.jobs, self.rig = shown, jobs, rig
        self.folder, self.size, self.out = Path(folder), size, out
        self.queue = [("lit", index) for index in range(len(jobs))] + [("mask", index) for index in range(len(jobs))]
        self.masked, self.pending, self.files, self.seen_mode = False, None, {}, False
        self.ready_at = time.monotonic() + wait
        # The -ExecutePythonScript runner quits the editor on the tick after the script returns,
        # unless it is kept alive; done() lets it quit.
        unreal.EditorPythonScripting.set_keep_python_script_alive(True)
        self.handle = unreal.register_slate_post_tick_callback(self.tick)

    def tick(self, _delta):
        """Each editor tick until done: ``step``; if it raises, ``done`` with the error."""
        if self.handle is None:  # done: a tick Unreal has not let go of yet
            return
        try:
            self.step()
        except Exception as ex:  # noqa: BLE001 (a tick that raises must still write the record and quit)
            self.done(f"{type(ex).__name__}: {ex}")

    def step(self):
        """The next thing due: the rim added and the lighting read back once ``rim_at`` is reached; the
        pending shot checked; once ready, the queue's next job posed and shot (the mask put on, the
        volume made neutral and ``MASK_WAIT`` waited before the first masked one); with none left,
        ``done``."""
        now = time.monotonic()
        if self.rig.staged is None:  # the rim after the key, then the lighting read back
            if now >= self.rig.rim_at:
                self.rig.finish()
            return
        if self.pending is not None:
            self.check(now)
            return
        if now < self.ready_at:
            return
        if not self.queue:
            self.done("")
            return
        kind, index = self.queue[0]
        if kind == "mask" and not self.masked:
            mask(self.shown, unreal.load_asset(MASK_MATERIAL))
            self.rig.neutral()
            self.masked, self.ready_at = True, now + MASK_WAIT
            return
        self.queue.pop(0)
        job = self.jobs[index]
        if job["pose"] is not None:
            job["pose"]()
        file = self.folder / f"{kind}_{index:02d}.png"
        file.unlink(missing_ok=True)
        unreal.AutomationLibrary.take_high_res_screenshot(self.size, self.size, str(file), job["camera"],
                                                          delay=SETTLE)
        self.pending = {"kind": kind, "index": index, "file": file, "since": now, "size": -1, "steady": None}

    def check(self, now):
        """Done with the pending shot once its file keeps its size for ``STEADY`` seconds. While
        the first lit shot is taken, its camera locked to the viewport, the view mode is read
        into the record's ``view_mode`` (module notes)."""
        shot = self.pending
        if shot["kind"] == "lit" and not self.seen_mode:
            self.rig.staged["view_mode"] = _plain(unreal.AutomationLibrary.get_editor_active_viewport_view_mode())
            self.seen_mode = True
        size = shot["file"].stat().st_size if shot["file"].exists() else 0
        if size > 0 and size == shot["size"]:
            if shot["steady"] is not None and now - shot["steady"] >= STEADY:
                self.files[(shot["kind"], shot["index"])] = str(shot["file"])
                self.pending = None
            elif shot["steady"] is None:
                shot["steady"] = now
            return
        shot["size"], shot["steady"] = size, None
        if now - shot["since"] > SHOT_TIMEOUT:
            raise RuntimeError(f"no offscreen device: {shot['file'].name} was not written in {SHOT_TIMEOUT:.0f} s")

    def done(self, error):
        """The record written (its shots, none on an ``error``, and the lighting read back) and the
        ``gym`` step reported (not when writing raised); then, whatever those raised, the tick
        unregistered and the editor let quit, last."""
        handle, self.handle = self.handle, None
        with contextlib.ExitStack() as last:
            last.callback(unreal.EditorPythonScripting.set_keep_python_script_alive, False)
            if handle is not None:
                last.callback(unreal.unregister_slate_post_tick_callback, handle)
            shots = [] if error else [{"view": job["view"], "time": job["time"], "lit": self.files[("lit", index)],
                                       "mask": self.files[("mask", index)]} for index, job in enumerate(self.jobs)]
            write(self.out, {"format": "AGENT_GYM_UE", "version": 1, "shots": shots, "error": error,
                             "lighting": self.rig.staged})
            report(step="gym", ok=not error, error=error, shots=len(shots))


def main(out):
    """The masters built when stale or lacking the export's toon parameters, the export imported by
    its own script and staged, and a job made per view (for a strip, per time of the one view):
    the ``Shots`` taking them."""
    manifest_path = needed("manifest")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    views = json.loads(needed("views"))
    if not views:
        raise RuntimeError("no views to shoot")
    centre, radius = _vector(json.loads(needed("centre"))), float(needed("radius"))
    preset = json.loads(needed("lighting"))
    lacking, stale = master_lacks(manifest_path, manifest), stale_masters()
    if lacking or stale:
        reasons = ([f"{', '.join(stale)} missing or built by another build_toon_master.py"] if stale else []) \
            + ([f"M_AgentToon declares no {lacking}"] if lacking else [])
        unreal.log(f"gym: building the masters: {'; '.join(reasons)}")
        _ = run_file(BUILDER)
    namespace = run_file(needed("script"))
    shown, rig = stage(find_mesh(namespace["DESTINATION"], manifest["kind"]), preset)
    action = argument("animation")
    if action:  # a contact strip: the one view at each time
        if len(views) != 1 or manifest["kind"] != "skeletal":
            raise RuntimeError(f"a strip shoots one view of a skeletal mesh, not {len(views)} of a {manifest['kind']} one")
        sequence = sequence_of(manifest, action, namespace["DESTINATION"])
        shot = camera(views[0], centre, radius)
        jobs = [{"view": views[0]["view"], "time": float(time), "camera": shot, "pose": posed_at(shown, sequence, time)}
                for time in json.loads(needed("times"))]
    else:
        jobs = [{"view": view["view"], "time": None, "camera": camera(view, centre, radius), "pose": None}
                for view in views]
    if not jobs:
        raise RuntimeError("no shots to take")
    rig.view_mode = lit_view(jobs[0]["camera"])
    return Shots(shown, jobs, needed("shots"), int(argument("size", "512")), float(argument("wait", "90")), out, rig)


_out = argument("out")
try:
    if not _out:
        raise RuntimeError("no out: pass the record's JSON file as AGENT_UE_ARG_OUT")
    _shots = main(_out)
except Exception as ex:  # written and reported; raised again, the runner quits with exit code 1
    unreal.log_error(f"gym_ue failed: {type(ex).__name__}: {ex}")
    if _out:
        write(_out, {"format": "AGENT_GYM_UE", "version": 1, "shots": [], "error": f"{type(ex).__name__}: {ex}"})
    report(step="gym", ok=False, error=f"{type(ex).__name__}: {ex}")
    raise
