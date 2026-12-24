# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The Unreal side of the animation setup (``anim.setup``), run in Unreal Editor 5.9 by
``ue.run_script``: import an export (and the export it retargets from) with its own script, then
build, from its ``<name>.chains.json`` (``agent.rig.export_chains``), in its folder:

- ``IK_<name>`` (an IK Rig, ``IKRigController``): its skeletal mesh, the chains' root as the
  retarget root, a full-body IK solver from it with its root pinned to its input (``pin_root``),
  one goal per limb (``<bone>_goal``, on the limb's last bone) and a retarget chain per chain;
- with a source, ``IK_<source>`` in the source's folder too, and ``RTG_<source>_to_<name>`` (an
  IK Retargeter, ``IKRetargeterController``): Unreal's default ops, its Pelvis Motion op scaled by
  the legs' lengths rather than the pelvis heights (``pelvis_scale``), the source's chains mapped
  to the target's by name, and every animation of the source's manifest retargeted
  (``IKRetargetBatchOperation``) into ``<folder>/Animations/<source>``;
- ``CR_<name>`` (a Control Rig): the mesh's bones; an FK control per bone (``<bone>_fk``, parented
  as the bones are, at rest where its bone is); per limb an IK control on its last bone
  (``<bone>_ik``), a pole control (``<bone>_pole``, out from its middle bone the way the limb
  bends) and a 0-1 blend control (``<chain>_IK``, 0: FK); Forward Solve sets every bone to its FK
  control, then solves each limb's two-bone IK toward its IK control, weighted by its blend.
- with ``locomotion`` (each of Idle, Walk and Run mapped to an action), of those clips (each
  action's retargeted copy, else the export's own import of it): ``ABP_<name>_Locomotion``
  (``AgentAnimGraphLibrary.MakeLocomotionBlueprint``: a Locomotion state machine Idle, Walk, Run
  on a Speed variable, compiled), played from rest at each of ``SPEEDS``; and ``PSS_<name>`` and
  ``PSD_<name>`` (``AgentMotionMatchingLibrary.MakeMotionDatabase``: a schema of the feet's
  places and velocities and the pelvis's path, a database of the clips, its index built), searched
  with each clip's first pose (``MatchPose``).

Each asset is made again when an earlier setup made it, and saved: the IK rigs and retargeter in
place (their chains, goals, solvers and ops replaced); the Control Rig deleted and made anew, as
5.9 crashes removing an element from a loaded rig (``_fresh_control_rig``).

Arguments (``AGENT_UE_ARG_<NAME>``): ``script``, ``manifest`` and ``chains`` (the export's import
script, manifest and chains file); ``source_script``, ``source_manifest`` and ``source_chains``
(the export retargeted from; none: no retargeting); ``locomotion`` (JSON: state to action; none:
no locomotion); ``out`` (the JSON this writes).

``out`` gets (format ``AGENT_ANIM``): ``name``, ``source``; ``ik_rig`` and ``source_ik_rig``
(``path``, ``root``, ``root_behavior``, ``chains``, ``goals``, ``valid``, ``errors``, ``warnings``:
``validate_ik_rig``'s); ``retargeter`` (``path``, ``ops``, ``pelvis`` (``pelvis_scale``'s, or None:
Unreal's own scaling kept), ``chain_map`` (target chain to source chain), ``ready``,
``errors``, ``warnings``, ``ops_that_cannot_run``: ``validate_retargeter``'s); ``clips`` (each
source animation: ``action``, ``source``, ``path`` (the retargeted copy, or None), ``status``,
``reason``, and ``source_pose`` and ``pose``: ``sample``'s); ``legs`` (each leg chain's
``start``, ``mid`` and ``end``, the source's and the target's); ``control_rig`` (``path``,
``fk_controls``, ``ik_controls``, ``pole_controls``, ``blend_controls``, ``nodes``, ``compiled``,
and ``check``: ``check_control_rig``'s); ``locomotion`` (None without it: ``path``, ``machine``,
``states``, ``clips`` (each state's sequence player's), ``wanted`` (the clip each state was given),
``actions`` (each state's action, as given), ``imported`` (the target's own imports, their object
paths by action), ``transitions`` (``from``, ``to``, ``rule``, ``blend``), ``compiled``, ``play``
(``speeds`` and the ``states`` reached)); ``motion`` (None without it: ``path``, ``schema``,
``pelvis``, ``feet``, ``channels``, ``clips``, ``poses``, ``built``, ``matches`` (per state: the
query's ``clip``, ``time`` and the clip's ``length`` in seconds, the pose ``found`` (its clip),
``found_time``, ``cost`` and ``pose``)). A failure writes ``error`` instead, and raises: the
runner quits with exit code 1.
"""

# pyright: basic

import json
import math
import os
from pathlib import Path

import unreal

HERE = Path(__file__).resolve().parent
ANIM_FORMAT = "AGENT_ANIM"
TOON_MATERIAL = "/Game/BlenderAgent/M_AgentToon"
#: The full-body IK solver every IK rig gets.
FBIK = "/Script/IKRig.IKRigFullBodyIKSolver"
#: Control Rig units, by short name.
UNITS = {name: f"/Script/ControlRig.RigUnit_{name}" for name in (
    "BeginExecution", "GetTransformItemArray", "SetTransformItemArray", "GetTransform", "GetControlFloat",
    "TwoBoneIKSimplePerItem")}
#: Centimetres the self-check moves each IK control toward its limb's first bone.
IK_REACH = 10.0
#: Degrees the self-check turns an arm's FK control.
FK_TURN = 30.0
#: Forward Solve, the event Control Rig runs each frame.
FORWARD = "Forwards Solve"
#: The event that copies the blueprint's hierarchy into a rig instance.
CONSTRUCTION = "Construction"
#: The retargeter op that places the target's pelvis, by its controller's class.
PELVIS_OP = "IKRetargetPelvisMotionController"
#: The least pelvis height and leg length (cm) the pelvis op is scaled by.
MIN_LENGTH = 1.0
#: Speeds (cm/s) the locomotion Anim Blueprint is played at from rest, and the seconds of each play.
SPEEDS = (0.0, 9.0, 11.0, 299.0, 301.0, 1000.0)
PLAY_SECONDS = 1.0


def report(**values):
    """One ``AGENT_UE {json}`` line for ``ue.results``."""
    unreal.log("AGENT_UE " + json.dumps(values, sort_keys=True))


def argument(name, default=None):
    """The run's argument ``name`` (``AGENT_UE_ARG_<NAME>``, as ``ue.run_script`` passes it), or ``default``."""
    return os.environ.get("AGENT_UE_ARG_" + name.upper(), default)


# run_file, find_mesh and named_after are roundtrip_ue.py's: that file runs when loaded.
def run_file(path):
    """Run a Python file as the editor's console would; its globals."""
    namespace = {"__file__": str(path), "__name__": "__agent_import__"}
    exec(compile(Path(path).read_text(encoding="utf-8"), str(path), "exec"), namespace)  # noqa: S102 (the export's own script, or build_toon_master.py)
    return namespace


def find_mesh(destination):
    """The first skeletal mesh in the folder ``destination``; RuntimeError if there is none."""
    for path in unreal.EditorAssetLibrary.list_assets(destination, recursive=False):
        asset = unreal.load_asset(path)
        if isinstance(asset, unreal.SkeletalMesh):
            return asset
    raise RuntimeError(f"no SkeletalMesh in {destination}")


def named_after(paths, stem, others):
    """The ``paths`` named after a file's stem: the one of that very name first, then those Unreal
    named with a take's name added that no longer stem among ``others`` names."""
    longer = [other for other in others if other != stem and other.startswith(stem + "_")]
    exact = [p for p in paths if p.rsplit("/", 1)[-1] == stem]
    takes = sorted(p for p in paths if (leaf := p.rsplit("/", 1)[-1]).startswith(stem + "_")
                   and not any(leaf == o or leaf.startswith(o + "_") for o in longer))
    return exact + takes


def imported(script, manifest_file):
    """The export at ``manifest_file`` imported by its own ``script`` (the toon masters built
    first when a toon export needs them): its manifest, its folder and its skeletal mesh."""
    manifest = json.loads(Path(manifest_file).read_text(encoding="utf-8"))
    if manifest.get("toon") and not unreal.EditorAssetLibrary.does_asset_exist(TOON_MATERIAL):
        _ = run_file(HERE / "build_toon_master.py")
    namespace = run_file(script)
    destination = namespace["DESTINATION"]
    return namespace["MANIFEST"], destination, find_mesh(destination)


def asset(path, cls, factory):
    """The ``cls`` asset at ``path``, made with ``factory`` when there is none."""
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        found = unreal.load_asset(path)
        if not isinstance(found, cls):
            raise RuntimeError(f"{path} is a {found.get_class().get_name()}, not a {cls.__name__}")
        return found
    folder, name = path.rsplit("/", 1)
    made = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, folder, cls, factory)
    if made is None:
        raise RuntimeError(f"Unreal made no {cls.__name__} at {path}")
    return made


def save(*assets):
    """Each of ``assets`` saved, dirty or not; RuntimeError for one Unreal does not save."""
    for item in assets:
        if not unreal.EditorAssetLibrary.save_loaded_asset(item, False):
            raise RuntimeError(f"Unreal did not save {item.get_path_name()}")


def pin_root(ctl, solver, name):
    """The IK rig's (``name``, its controller ``ctl``) full-body IK solver ``solver`` with its root
    pinned to its input: the retargeter's pelvis op has placed the pelvis, which Unreal's default
    (pre-pull) would drag toward stretched goals. The name of the behaviour it kept."""
    wanted = unreal.PBIKRootBehavior.PIN_TO_INPUT
    solver_ctl = ctl.get_solver_controller(solver)
    settings = solver_ctl.get_solver_settings()
    settings.set_editor_property("root_behavior", wanted)
    solver_ctl.set_solver_settings(settings)
    kept = solver_ctl.get_solver_settings().get_editor_property("root_behavior")
    if kept != wanted:
        raise RuntimeError(f"{name}: Unreal did not pin its full-body IK solver's root to its input (it kept {kept})")
    return kept.name


def make_ik_rig(destination, name, mesh, chains):
    """``IK_<name>`` made (again) from ``chains``: its record (module notes) and the asset."""
    rig = asset(f"{destination}/IK_{name}", unreal.IKRigDefinition, unreal.IKRigDefinitionFactory())
    ctl = unreal.IKRigController.get_controller(rig)
    for chain in list(ctl.get_retarget_chains()):
        ctl.remove_retarget_chain(chain.chain_name)
    for goal in list(ctl.get_all_goals()):
        ctl.remove_goal(goal.goal_name)
    while ctl.get_num_solvers():
        ctl.remove_solver(0)
    if not ctl.set_skeletal_mesh(mesh):
        raise RuntimeError(f"IK_{name}: Unreal refused {mesh.get_path_name()} as its skeletal mesh")
    root = chains["root"]
    if not ctl.set_retarget_root(root):
        raise RuntimeError(f"IK_{name}: {mesh.get_name()} has no bone {root!r} for the retarget root")
    solver = ctl.add_solver(FBIK)
    if solver < 0 or not ctl.set_start_bone(root, solver):
        raise RuntimeError(f"IK_{name}: Unreal made no full-body IK solver from {root!r}")
    behaviour = pin_root(ctl, solver, f"IK_{name}")
    goals = []
    for item in chains["chains"]:
        goal = ""
        if item.get("goal"):
            goal = str(ctl.add_new_goal(f"{item['goal']}_goal", item["goal"]))
            if goal in ("", "None") or not ctl.connect_goal_to_solver(goal, solver):
                raise RuntimeError(f"IK_{name}: no IK goal on {item['goal']!r} (chain {item['name']!r})")
            goals.append(goal)
        made = str(ctl.add_retarget_chain(item["name"], item["start"], item["end"], goal))
        if made != item["name"]:
            raise RuntimeError(f"IK_{name}: chain {item['name']!r} ({item['start']} to {item['end']}) was not "
                               f"added (Unreal gave {made!r}): {mesh.get_name()} lacks a bone, or they are no line")
    validation = ctl.validate_ik_rig(mesh)
    save(rig)
    return {"path": rig.get_path_name(), "root": root, "root_behavior": behaviour,
            "chains": [str(c.chain_name) for c in ctl.get_retarget_chains()],
            "goals": goals, "valid": bool(validation.is_valid), "errors": [str(e) for e in validation.errors],
            "warnings": [str(w) for w in validation.warnings]}, rig


def rest_places(mesh, bones):
    """Each of ``bones`` where the reference pose of ``mesh``'s skeleton puts it, in component space."""
    poses = unreal.AnimPoseExtensions
    pose = poses.get_reference_pose(mesh.skeleton)
    world = unreal.AnimPoseSpaces.WORLD
    return {bone: _vector(poses.get_ref_bone_pose(pose, bone, world).translation) for bone in bones}


def pelvis_scale(rests, chains):
    """The Pelvis Motion op's settings that move the target's pelvis by the source's motion times
    their legs' ratio (``K``: thigh to calf to foot at rest, each side's legs averaged), not their
    pelvis heights' (``h_s``, ``h_t``: each root's height at rest), which Unreal's op scales by:
    ``rests`` and ``chains`` are each a (source, target) pair of ``rest_places`` and chains files.
    ``leg_ratio`` (K), ``heights`` ([h_s, h_t]), ``scale`` (c = K / (h_t / h_s), for both axes)
    and ``offset`` (global, cm: [0, 0, h_t (1 - c)], which keeps the target's pelvis at its own
    height at rest); None when either side has no leg chain, or a pelvis height or leg shorter
    than ``MIN_LENGTH``."""
    heights, legs = [], []
    for rest, item in zip(rests, chains, strict=True):
        _, limbs = chain_bones(item)
        lengths = [math.dist(rest[leg["start"]], rest[leg["mid"]]) + math.dist(rest[leg["mid"]], rest[leg["end"]])
                   for leg in limbs]
        height = rest[item["root"]][2]
        if not lengths or min(lengths) < MIN_LENGTH or height < MIN_LENGTH:
            return None
        heights.append(height)
        legs.append(sum(lengths) / len(lengths))
    ratio = legs[1] / legs[0]
    scale = ratio / (heights[1] / heights[0])
    return {"leg_ratio": ratio, "heights": heights, "scale": scale, "offset": [0.0, 0.0, heights[1] * (1.0 - scale)]}


def scale_pelvis(ctl, pelvis):
    """The retargeter's (its controller ``ctl``) Pelvis Motion op set to ``pelvis_scale``'s
    ``pelvis``: its scale on both axes and its global offset."""
    ops = [ctl.get_op_controller(i) for i in range(ctl.get_num_retarget_ops())]
    op = next((o for o in ops if o is not None and o.get_class().get_name() == PELVIS_OP), None)
    if op is None:
        raise RuntimeError("the retargeter has no Pelvis Motion op to scale")
    settings = op.get_settings()
    settings.set_editor_property("scale_horizontal", pelvis["scale"])
    settings.set_editor_property("scale_vertical", pelvis["scale"])
    settings.set_editor_property("translation_offset_global", unreal.Vector(*pelvis["offset"]))
    op.set_settings(settings)
    back = op.get_settings()
    offset = back.get_editor_property("translation_offset_global")
    kept = [back.get_editor_property("scale_horizontal"), back.get_editor_property("scale_vertical"),
            offset.x, offset.y, offset.z]
    if any(abs(k - w) > 1e-6 for k, w in zip(kept, [pelvis["scale"], pelvis["scale"], *pelvis["offset"]], strict=True)):
        raise RuntimeError(f"Unreal's Pelvis Motion op has not kept the leg-length scale (it holds {kept})")


def make_retargeter(destination, source_name, name, rigs, meshes, chains):
    """``RTG_<source>_to_<name>`` made (again) for the source and target IK rigs, meshes and chains
    files (each a (source, target) pair), its pelvis op scaled by their legs (``pelvis_scale``):
    its record (module notes) and the asset."""
    rtg = asset(f"{destination}/RTG_{source_name}_to_{name}", unreal.IKRetargeter, unreal.IKRetargetFactory())
    ctl = unreal.IKRetargeterController.get_controller(rtg)
    ctl.remove_all_ops()
    sides = (unreal.RetargetSourceOrTarget.SOURCE, unreal.RetargetSourceOrTarget.TARGET)
    for side, rig, mesh in zip(sides, rigs, meshes, strict=True):
        ctl.set_ik_rig(side, rig)
        ctl.set_preview_mesh(side, mesh)
    ctl.add_default_ops()
    for side, rig in zip(sides, rigs, strict=True):
        ctl.assign_ik_rig_to_all_ops(side, rig)
    ctl.auto_map_chains(unreal.AutoMapChainType.EXACT, True)
    pelvis = pelvis_scale(tuple(rest_places(m, chain_bones(c)[0]) for m, c in zip(meshes, chains, strict=True)), chains)
    if pelvis is not None:
        scale_pelvis(ctl, pelvis)
    validation = ctl.validate_retargeter(meshes[0], meshes[1])
    save(rtg)
    return {"path": rtg.get_path_name(), "ops": [str(ctl.get_op_name(i)) for i in range(ctl.get_num_retarget_ops())],
            "pelvis": pelvis,
            "chain_map": {str(k): str(v) for k, v in ctl.get_chain_map().items()},
            "ready": bool(validation.is_ready), "errors": [str(e) for e in validation.errors],
            "warnings": [str(w) for w in validation.warnings],
            "ops_that_cannot_run": [str(o) for o in validation.ops_that_cannot_run]}, rtg


def _vector(v):
    """A vector's components as a list: [x, y, z]."""
    return [v.x, v.y, v.z]


def sample(sequence, bones):
    """Each of ``bones`` in each frame of ``sequence``, in component space: ``frames`` (the frame
    count, the last frame included), ``positions`` and ``scales`` (per bone, per frame: the
    smallest of its scale's axes, absolute), and ``rest`` (per bone, the reference pose's place)."""
    poses = unreal.AnimPoseExtensions
    world = unreal.AnimPoseSpaces.WORLD
    options = unreal.AnimPoseEvaluationOptions()
    count = unreal.AnimationLibrary.get_num_frames(sequence) + 1
    positions = {bone: [] for bone in bones}
    scales = {bone: [] for bone in bones}
    pose = None
    for frame in range(count):
        pose = poses.get_anim_pose_at_frame(sequence, frame, options)
        for bone in bones:
            placed = poses.get_bone_pose(pose, bone, world)
            positions[bone].append(_vector(placed.translation))
            s = placed.scale3d
            scales[bone].append(min(abs(s.x), abs(s.y), abs(s.z)))
    rest = {bone: _vector(poses.get_ref_bone_pose(pose, bone, world).translation) for bone in bones} if pose else {}
    return {"frames": count, "positions": positions, "scales": scales, "rest": rest}


def source_clips(manifest, destination):
    """Each animation of ``manifest`` as imported: (action, sequence path or None)."""
    folder = f"{destination}/Animations"
    paths = ([p.split(".")[0] for p in unreal.EditorAssetLibrary.list_assets(folder, recursive=False)]
             if unreal.EditorAssetLibrary.does_directory_exist(folder) else [])
    stems = [Path(a["file"]).stem for a in manifest.get("animations", [])]
    found = []
    for animation in manifest.get("animations", []):
        named = named_after(paths, Path(animation["file"]).stem, stems)
        found.append((animation["action"], named[0] if named else None))
    return found


def retarget_clips(source, target, rtg, bones):
    """Every animation of the source export retargeted into ``<target folder>/Animations/<source
    name>`` (copies made before replaced): each clip's record (module notes). ``source`` and
    ``target`` are (manifest, destination, mesh); ``bones`` (source bones, target bones) are
    sampled."""
    manifest, destination, source_mesh = source
    _, target_destination, mesh = target
    clips = source_clips(manifest, destination)
    found = [(action, path) for action, path in clips if path]
    records = [{"action": action, "source": None, "path": None, "status": "Missing",
                "reason": "the source's import made no animation for it"} for action, path in clips if not path]
    if not found:
        return records
    inputs = unreal.IKRetargetBatchOperationInputs()
    inputs.set_editor_properties({
        "assets_to_retarget": [unreal.EditorAssetLibrary.find_asset_data(path) for _, path in found],
        "source_mesh": source_mesh, "target_mesh": mesh, "ik_retarget_asset": rtg,
        "target_path": f"{target_destination}/Animations/{manifest['name']}", "use_source_path": False,
        "include_referenced_assets": False, "overwrite_existing_files": True})
    results = {str(r.source_asset.package_name): r for r in
               unreal.IKRetargetBatchOperation.run_batch_retarget_with_results(inputs)}
    for action, path in found:
        result = results.get(path)
        copy = None
        if result is not None and str(result.retargeted_asset.package_name) not in ("", "None"):
            copy = unreal.load_asset(str(result.retargeted_asset.package_name))
        record = {"action": action, "source": path, "path": copy.get_path_name() if copy else None,
                  "status": str(result.status).rsplit(".", 1)[-1].split(":")[0] if result is not None else "Missing",
                  "reason": str(result.reason) if result is not None else "the batch returned nothing for it"}
        if copy is not None:
            save(copy)
            record["source_pose"] = sample(unreal.load_asset(path), bones[0])
            record["pose"] = sample(copy, bones[1])
        records.append(record)
    return records


def _key(kind, name):
    """The rig element key of ``kind`` named ``name``."""
    return unreal.RigElementKey(kind, name)


def _depth(hierarchy, key):
    """How many parents ``key`` has above it in ``hierarchy`` (0 for a root)."""
    depth = 0
    parent = hierarchy.get_first_parent(key)
    while parent.name != "None" and str(parent.name):
        depth += 1
        parent = hierarchy.get_first_parent(parent)
    return depth


def _identity():
    """A Euler transform control value at rest: no move, no turn, scale 1."""
    return unreal.RigHierarchy.make_control_value_from_euler_transform(
        unreal.EulerTransform(unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0), unreal.Vector(1, 1, 1)))


def _control(hc, hierarchy, name, parent, kind, offset, value):
    """A control ``name`` under ``parent`` (a key; an empty key: none) of ``kind`` at ``offset``
    (global when it has no parent, else relative to its parent), holding ``value``."""
    settings = unreal.RigControlSettings()
    settings.control_type = kind
    settings.animation_type = unreal.RigControlAnimationType.ANIMATION_CONTROL
    if kind == unreal.RigControlType.FLOAT:
        settings.minimum_value = unreal.RigHierarchy.make_control_value_from_float(0.0)
        settings.maximum_value = unreal.RigHierarchy.make_control_value_from_float(1.0)
    key = hc.add_control(name, parent, settings, value)
    if str(key.name) != name:
        raise RuntimeError(f"Control Rig: no control {name!r} (Unreal gave {key.name})")
    if offset is not None:
        for initial in (True, False):
            hierarchy.set_control_offset_transform(key, offset, initial, True)
    for kind_of_value in (unreal.RigControlValueType.INITIAL, unreal.RigControlValueType.CURRENT):
        hierarchy.set_control_value(key, value, kind_of_value)
    return key


def _unit(v):
    """``v`` scaled to length 1, or None when it has (next to) no length."""
    size = math.sqrt(sum(c * c for c in v))
    return [c / size for c in v] if size > 1e-9 else None


def _sub(a, b):
    """``a`` minus ``b``, component by component."""
    return [x - y for x, y in zip(a, b, strict=True)]


def _pole(start, mid, end, fallback):
    """The way a limb bends: from its start-end line to its middle joint, or ``fallback`` when it is
    straight; and its reach (half its length)."""
    line = _sub(end, start)
    size = math.sqrt(sum(c * c for c in line)) or 1.0
    along = sum(a * b for a, b in zip(_sub(mid, start), line, strict=True)) / size / size
    foot = [s + along * c for s, c in zip(start, line, strict=True)]
    bend = _unit(_sub(mid, foot))
    if bend is None or math.dist(mid, foot) < 0.1:
        bend = fallback
    reach = (math.dist(start, mid) + math.dist(mid, end)) / 2.0
    return bend, reach


def _vec_text(v):
    """A vector as a pin's default value text: ``(X=...,Y=...,Z=...)``."""
    return f"(X={v[0]:.9g},Y={v[1]:.9g},Z={v[2]:.9g})"


def _item_text(kind, name):
    """A rig element key as a pin's default value text: ``(Type=<kind>,Name="<name>")``."""
    return f'(Type={kind},Name="{name}")'


def _fresh_control_rig(path):
    """A new Control Rig blueprint at ``path``; one an earlier run left there is deleted first.
    A loaded rig is never cleared in place: 5.9's ``RemoveElement`` mutates the hierarchy's
    topology while the loaded blueprint shares it, and the editor asserts and crashes."""
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        old = unreal.load_asset(path)
        if not isinstance(old, unreal.ControlRigBlueprint):
            raise RuntimeError(f"{path} is a {old.get_class().get_name()}, not a Control Rig")
        if not unreal.EditorAssetLibrary.delete_asset(path):
            raise RuntimeError(f"Unreal did not delete the earlier run's Control Rig at {path}")
        unreal.SystemLibrary.collect_garbage()
    bp = unreal.ControlRigBlueprintFactory.create_new_control_rig_asset(path)
    if bp is None:
        raise RuntimeError(f"Unreal made no Control Rig at {path}")
    return bp


def make_control_rig(destination, name, mesh, chains, front):
    """``CR_<name>`` made (again: ``_fresh_control_rig``) for ``mesh`` from ``chains`` (``front``:
    the engine's front, the knees' fallback bend): its record (module notes) and the asset."""
    bp = _fresh_control_rig(f"{destination}/CR_{name}")
    hc = bp.get_hierarchy_controller()
    hierarchy = bp.get_hierarchy()
    model = bp.get_default_model()
    vm = bp.get_controller(model)
    for node in list(model.get_nodes()):
        vm.remove_node(node, False, False)
    hc.import_bones_from_skeletal_mesh(mesh, "", True, True, False, False, False)
    bp.set_preview_mesh(mesh)
    bones = sorted(hierarchy.get_bones(), key=lambda k: _depth(hierarchy, k))
    bone_type = unreal.RigElementType.BONE
    identity = _identity()
    fk = {}
    for key in bones:
        parent = hierarchy.get_first_parent(key)
        under = fk.get(str(parent.name))
        offset = hierarchy.get_local_transform(key, True) if under is not None else hierarchy.get_global_transform(key, True)
        fk[str(key.name)] = _control(hc, hierarchy, f"{key.name}_fk", under or unreal.RigElementKey(),
                                     unreal.RigControlType.EULER_TRANSFORM, offset, identity)
    limbs = [item for item in chains["chains"] if item.get("kind") == "limb"]
    ik, poles, blends, axes = {}, {}, {}, {}
    for item in limbs:
        start, mid, end = (hierarchy.get_global_transform(_key(bone_type, item[k]), True) for k in ("start", "mid", "end"))
        places = [_vector(t.translation) for t in (start, mid, end)]
        fallback = list(front) if "Leg" in item["name"] else [-c for c in front]
        bend, reach = _pole(*places, fallback)
        ik[item["name"]] = _control(hc, hierarchy, f"{item['end']}_ik", unreal.RigElementKey(),
                                    unreal.RigControlType.EULER_TRANSFORM, end, identity)
        pole = unreal.Transform(location=unreal.Vector(*[m + reach * b for m, b in zip(places[1], bend, strict=True)]))
        poles[item["name"]] = _control(hc, hierarchy, f"{item['mid']}_pole", unreal.RigElementKey(),
                                       unreal.RigControlType.POSITION, pole,
                                       unreal.RigHierarchy.make_control_value_from_vector(unreal.Vector(0, 0, 0)))
        blends[item["name"]] = _control(hc, hierarchy, f"{item['name']}_IK", unreal.RigElementKey(),
                                        unreal.RigControlType.FLOAT, None,
                                        unreal.RigHierarchy.make_control_value_from_float(0.0))
        # The IK node's axes in the first bone's own frame: along the limb, and toward the bend.
        axes[item["name"]] = (start.inverse_transform_direction(unreal.Vector(*_sub(places[1], places[0]))),
                              start.inverse_transform_direction(unreal.Vector(*bend)))
    nodes = []

    def unit(kind, node_name, x, y):
        """A ``kind`` unit node (``UNITS``) named ``node_name`` at (``x``, ``y``) in the graph, its name noted
        in ``nodes``; RuntimeError if Unreal makes none."""
        made = vm.add_unit_node_from_struct_path(UNITS[kind], "Execute", unreal.Vector2D(x, y), node_name)
        if made is None:
            raise RuntimeError(f"Control Rig: Unreal made no {kind} node")
        nodes.append(node_name)
        return made

    def pin(path_, value):
        """Pin ``path_``'s default set to ``value``; RuntimeError if Unreal refuses it."""
        if not vm.set_pin_default_value(path_, value, True, False, False, False):
            raise RuntimeError(f"Control Rig: pin {path_} refused {value[:80]!r}")

    def link(a, b):
        """A link from pin ``a`` to pin ``b``; RuntimeError if Unreal makes none."""
        if not vm.add_link(a, b, False, False):
            raise RuntimeError(f"Control Rig: no link from {a} to {b}")

    unit("BeginExecution", "ForwardSolve", 0, 0)
    unit("GetTransformItemArray", "FKControls", 300, 200)
    unit("SetTransformItemArray", "FKBones", 700, 0)
    ordered = [str(k.name) for k in bones]
    pin("FKControls.Items", "(" + ",".join(_item_text("Control", f"{b}_fk") for b in ordered) + ")")
    pin("FKBones.Items", "(" + ",".join(_item_text("Bone", b) for b in ordered) + ")")
    for node_name in ("FKControls", "FKBones"):
        pin(f"{node_name}.Space", "GlobalSpace")
    pin("FKBones.bPropagateToChildren", "False")
    link("ForwardSolve.ExecutePin", "FKBones.ExecutePin")
    link("FKControls.Transforms", "FKBones.Transforms")
    previous = "FKBones.ExecutePin"
    for index, item in enumerate(limbs):
        chain, y = item["name"], 400 + 300 * index
        unit("GetTransform", f"Goal_{chain}", 700, y)
        unit("GetTransform", f"Pole_{chain}", 700, y + 100)
        unit("GetControlFloat", f"Blend_{chain}", 700, y + 200)
        unit("TwoBoneIKSimplePerItem", f"IK_{chain}", 1100, y)
        pin(f"Goal_{chain}.Item", _item_text("Control", f"{item['end']}_ik"))
        pin(f"Pole_{chain}.Item", _item_text("Control", f"{item['mid']}_pole"))
        for node_name in (f"Goal_{chain}", f"Pole_{chain}"):
            pin(f"{node_name}.Space", "GlobalSpace")
        pin(f"Blend_{chain}.Control", f"{chain}_IK")
        pin(f"IK_{chain}.ItemA", _item_text("Bone", item["start"]))
        pin(f"IK_{chain}.ItemB", _item_text("Bone", item["mid"]))
        pin(f"IK_{chain}.EffectorItem", _item_text("Bone", item["end"]))
        primary, secondary = axes[chain]
        pin(f"IK_{chain}.PrimaryAxis", _vec_text(_unit(_vector(primary)) or [1.0, 0.0, 0.0]))
        pin(f"IK_{chain}.SecondaryAxis", _vec_text(_unit(_vector(secondary)) or [0.0, 1.0, 0.0]))
        link(f"Goal_{chain}.Transform", f"IK_{chain}.Effector")
        link(f"Pole_{chain}.Transform.Translation", f"IK_{chain}.PoleVector")
        link(f"Blend_{chain}.FloatValue", f"IK_{chain}.Weight")
        link(previous, f"IK_{chain}.ExecutePin")
        previous = f"IK_{chain}.ExecutePin"
    bp.recompile_vm()
    compiled = bp.get_editor_property("status") == unreal.BlueprintStatus.BS_UP_TO_DATE
    save(bp)
    check = check_control_rig(bp, limbs, fk, axes) if compiled else None
    return {"path": bp.get_path_name(), "fk_controls": len(fk), "ik_controls": len(ik), "pole_controls": len(poles),
            "blend_controls": len(blends), "nodes": len(nodes), "compiled": compiled, "check": check}, bp


def _instance(bp):
    """A new instance of ``bp``'s rig, set up and run once at rest. Only the construction event
    copies the blueprint's hierarchy into an instance (``request_init`` and the forward solve
    leave it empty, and every bone then reads at the origin); it returns false for a rig with no
    construction graph, having copied it."""
    rig = unreal.new_object(bp.generated_class())
    rig.request_init()
    rig.execute(CONSTRUCTION)
    held, wanted = len(rig.get_hierarchy().get_bones()), len(bp.get_hierarchy().get_bones())
    if held != wanted:
        raise RuntimeError(f"{bp.get_name()}: its instance holds {held} of its {wanted} bones after the construction event")
    if not rig.execute(FORWARD):
        raise RuntimeError(f"{bp.get_name()} did not run {FORWARD}")
    return rig


def _place(hierarchy, kind, name, initial=False):
    """Where the ``kind`` element ``name`` is in ``hierarchy``, in global space: now, or with ``initial``
    at its initial transform."""
    return _vector(hierarchy.get_global_transform(_key(kind, name), initial).translation)


def _turn(along):
    """An FK control's value turned ``FK_TURN`` degrees about the axis of its own frame least
    along its limb (``along``, in that frame), so the turn is no twist."""
    axis = min(range(3), key=lambda i: abs(along[i]))
    angles = [0.0, 0.0, 0.0]
    angles[axis] = FK_TURN
    return unreal.RigHierarchy.make_control_value_from_euler_transform(
        unreal.EulerTransform(unreal.Vector(0, 0, 0), unreal.Rotator(*angles), unreal.Vector(1, 1, 1)))


def check_control_rig(bp, limbs, fk, axes):
    """Run ``bp``'s rig: ``rest`` (the farthest any bone is from its reference pose at rest, cm);
    ``fk`` (each arm's last bone moved, in cm, when its first bone's FK control turns ``FK_TURN``
    degrees, not about the arm: ``axes`` holds each limb's direction in its first bone's frame);
    ``ik`` (per limb, how far its last bone ends from its IK control once that moves ``IK_REACH``
    cm toward the limb's first bone, its blend at 1)."""
    bone, control = unreal.RigElementType.BONE, unreal.RigElementType.CONTROL
    rig = _instance(bp)
    hierarchy = rig.get_hierarchy()
    rest = max(math.dist(_place(hierarchy, bone, name), _place(hierarchy, bone, name, True)) for name in fk)
    result = {"rest": rest, "fk": {}, "ik": {}}
    for item in limbs:
        rig = _instance(bp)
        hierarchy = rig.get_hierarchy()
        before = _place(hierarchy, bone, item["end"])
        if "Arm" in item["name"]:
            turned = _turn(_vector(axes[item["name"]][0]))
            hierarchy.set_control_value(_key(control, f"{item['start']}_fk"), turned, unreal.RigControlValueType.CURRENT)
            rig.execute(FORWARD)
            result["fk"][item["name"]] = math.dist(before, _place(hierarchy, bone, item["end"]))
            rig = _instance(bp)
            hierarchy = rig.get_hierarchy()
        toward = _unit(_sub(_place(hierarchy, bone, item["start"]), before))
        if toward is None:
            raise RuntimeError(f"{item['name']}: {item['start']} and {item['end']} are at one point in {bp.get_name()}")
        goal = [b + IK_REACH * t for b, t in zip(before, toward, strict=True)]
        key = _key(control, f"{item['end']}_ik")
        moved = hierarchy.get_global_transform(key, False)
        moved.translation = unreal.Vector(*goal)
        hierarchy.set_global_transform(key, moved, False, True)
        hierarchy.set_control_value(_key(control, f"{item['name']}_IK"),
                                    unreal.RigHierarchy.make_control_value_from_float(1.0),
                                    unreal.RigControlValueType.CURRENT)
        rig.execute(FORWARD)
        result["ik"][item["name"]] = math.dist(goal, _place(hierarchy, bone, item["end"]))
    return result


def locomotion_clips(states, retargeted, own):
    """Each state's clip path: its action's retargeted copy (``retarget_clips``' records), else
    the export's own import of it (``source_clips``' pairs)."""
    copies = {r["action"]: r["path"] for r in retargeted if r.get("path")}
    imports = {action: path for action, path in own if path}
    found = {}
    for state, action in states.items():
        path = copies.get(action) or imports.get(action)
        if not path:
            raise RuntimeError(f"locomotion: no clip of {action!r} (for {state}) was retargeted or imported")
        found[state] = path
    return found


def motion_bones(chains):
    """The bones the motion-matching schema matches: the chains' root (the pelvis), and each leg
    chain's end (the feet)."""
    _, legs = chain_bones(chains)
    if not legs:
        raise RuntimeError("motion matching needs the feet: the chains have no leg (a limb chain named ...Leg)")
    return chains["root"], [leg["end"] for leg in legs]


def object_path(package):
    """A package path's main asset's object path: ``/Game/A/B`` as ``/Game/A/B.B`` (an object
    path as it is)."""
    return package if "." in package.rsplit("/", 1)[-1] else f"{package}.{package.rsplit('/', 1)[-1]}"


def _sequences(clips):
    """``clips``' paths loaded, by state."""
    loaded = {state: unreal.load_asset(path) for state, path in clips.items()}
    missing = [clips[state] for state, seq in loaded.items() if not isinstance(seq, unreal.AnimSequence)]
    if missing:
        raise RuntimeError(f"locomotion: no animation sequence at {missing[0]}")
    return loaded


def make_locomotion(mesh, clips):
    """``ABP_<name>_Locomotion`` made (``AgentAnimGraphLibrary.MakeLocomotionBlueprint``) of
    ``clips`` (path by state), saved, read back and played from rest at each of ``SPEEDS``: its
    record (module notes)."""
    sequences = _sequences(clips)
    library = unreal.AgentAnimGraphLibrary
    blueprint = library.make_locomotion_blueprint(mesh.skeleton, sequences)
    if blueprint is None:
        raise RuntimeError("Unreal made no locomotion Anim Blueprint (LogAgentAnimGraph's warning says why)")
    save(blueprint)
    read = library.read_locomotion(blueprint)
    reached = library.play_locomotion(mesh, blueprint, list(SPEEDS), PLAY_SECONDS)
    return {"path": blueprint.get_path_name(), "machine": str(read.machine), "states": [str(s) for s in read.states],
            "clips": [str(c) for c in read.clips], "wanted": {s: q.get_path_name() for s, q in sequences.items()},
            "transitions": [{"from": str(x.from_state), "to": str(x.to_state), "rule": str(x.rule), "blend": x.blend}
                            for x in read.transitions],
            "compiled": bool(read.compiled), "play": {"speeds": list(SPEEDS), "states": [str(s) for s in reached]}}


def make_motion(mesh, chains, clips):
    """``PSS_<name>`` and ``PSD_<name>`` made (``AgentMotionMatchingLibrary.MakeMotionDatabase``)
    of ``clips`` (path by state) on the pelvis and feet (``motion_bones``), saved, read back, and
    searched with each clip's first pose: their record (module notes)."""
    pelvis, feet = motion_bones(chains)
    sequences = _sequences(clips)
    library = unreal.AgentMotionMatchingLibrary
    database = library.make_motion_database(mesh.skeleton, list(sequences.values()), pelvis, feet)
    if database is None:
        raise RuntimeError("Unreal made no motion-matching database (LogAgentMotionMatching's warning says why)")
    save(database.get_editor_property("schema"), database)
    read = library.read_motion_database(database)
    matches = []
    for state, sequence in sequences.items():
        match = library.match_pose(database, sequence, 0.0)
        matches.append({"state": state, "clip": sequence.get_path_name(), "time": 0.0,
                        "length": sequence.get_play_length(), "found": str(match.clip) or None,
                        "found_time": match.time, "cost": match.cost, "pose": match.pose})
    return {"path": database.get_path_name(), "schema": str(read.schema), "pelvis": pelvis, "feet": feet,
            "channels": [str(c) for c in read.channels], "clips": [str(c) for c in read.clips], "poses": read.poses,
            "built": bool(read.built), "matches": matches}


def chain_bones(chains):
    """The bones ``sample`` reads: the root, and each leg's start, middle and end."""
    legs = [item for item in chains["chains"] if item.get("kind") == "limb" and "Leg" in item["name"]]
    return [chains["root"], *dict.fromkeys(item[k] for item in legs for k in ("start", "mid", "end"))], legs


def main(out):
    """The setup (module notes): the export imported, its IK rig and Control Rig made; with a source,
    the source's IK rig, the retargeter and the retargeted clips; with ``locomotion``, the Anim
    Blueprint and the motion database. The record written to ``out``."""
    script, manifest_file, chains_file = argument("script"), argument("manifest"), argument("chains")
    if not script or not manifest_file or not chains_file:
        raise RuntimeError("pass the export's import_<name>.py, manifest.json and <name>.chains.json as "
                           "AGENT_UE_ARG_SCRIPT, AGENT_UE_ARG_MANIFEST and AGENT_UE_ARG_CHAINS")
    chains = json.loads(Path(chains_file).read_text(encoding="utf-8"))
    manifest, destination, mesh = imported(script, manifest_file)
    name = manifest["name"]
    record = {"format": ANIM_FORMAT, "version": 1, "name": name, "source": None, "source_ik_rig": None,
              "retargeter": None, "clips": [], "legs": None, "locomotion": None, "motion": None}
    record["ik_rig"], rig = make_ik_rig(destination, name, mesh, chains)
    source_script = argument("source_script")
    if source_script:
        source_chains = json.loads(Path(argument("source_chains")).read_text(encoding="utf-8"))
        source_manifest, source_destination, source_mesh = imported(source_script, argument("source_manifest"))
        source_name = source_manifest["name"]
        record["source"] = source_name
        record["source_ik_rig"], source_rig = make_ik_rig(source_destination, source_name, source_mesh, source_chains)
        record["retargeter"], rtg = make_retargeter(destination, source_name, name, (source_rig, rig),
                                                    (source_mesh, mesh), (source_chains, chains))
        source_bones, source_legs = chain_bones(source_chains)
        target_bones, target_legs = chain_bones(chains)
        record["legs"] = {"source": source_legs, "target": target_legs,
                          "source_root": source_chains["root"], "target_root": chains["root"]}
        record["clips"] = retarget_clips((source_manifest, source_destination, source_mesh),
                                         (manifest, destination, mesh), rtg, (source_bones, target_bones))
    front = manifest.get("axes", {}).get("front", [0.0, 1.0, 0.0])
    record["control_rig"], _ = make_control_rig(destination, name, mesh, chains, front)
    states = argument("locomotion")
    if states:
        actions, own = json.loads(states), source_clips(manifest, destination)
        clips = locomotion_clips(actions, record["clips"], own)
        record["locomotion"] = make_locomotion(mesh, clips)
        record["locomotion"].update(actions=actions, imported={action: object_path(path) for action, path in own if path})
        record["motion"] = make_motion(mesh, chains, clips)
    Path(out).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    report(step="anim", ok=True)


_out = argument("out")
try:
    if not _out:
        raise RuntimeError("no out: pass the setup's JSON file as AGENT_UE_ARG_OUT")
    main(_out)
except Exception as ex:  # written and reported; raised again, the runner quits with exit code 1
    unreal.log_error(f"anim_ue failed: {type(ex).__name__}: {ex}")
    if _out:
        Path(_out).write_text(json.dumps({"format": ANIM_FORMAT, "version": 1, "error": f"{type(ex).__name__}: {ex}"})
                              + "\n", encoding="utf-8")
    report(step="anim", ok=False, error=f"{type(ex).__name__}: {ex}")
    raise
