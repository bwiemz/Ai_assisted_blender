# Gap list 6: decisions made while building it

The plan is [2026-12-05-gap-list-6-plan.md](2026-12-05-gap-list-6-plan.md); the spec is
[2026-12-05-gap-list-6-spec.md](2026-12-05-gap-list-6-spec.md). Where the plan left a choice open, or turned out
wrong, the builder decided and recorded the decision with what it costs if wrong. This document starts with
Brandon's answers at the plan's licence stops (Tasks 134 and 148). The rulings, the discovery steps and the
deferred minors are added as the phases close.

## Licence stops

### Task 134: the critic's models (answered 2026-12-05)

Brandon confirmed facebook/dinov2-base, google/siglip2-base-patch16-224, THUDM/ImageReward (Decision 2, option b:
the aesthetic slot), yejunliang23/Reward3D and the bert-base-uncased tokenizer. yuvalkirstain/PickScore_v1 stays
unconfirmed and is never fetched. The weights were fetched and sha256-verified (5.1 GB under
`~/BlenderAgent/models`); `tools/agent/critic/licences.json` pins each revision.

### Task 148: the hero base's assets (answered 2026-12-06)

Brandon confirmed all three downloads, on the condition that each source still states its terms, needs no login,
and has about the listed size. Each was checked again on 2026-12-06, before downloading:

| Source | What was checked | Licence |
|---|---|---|
| MPFB2 2.0.18, the add-on's source at tag `v2.0.18` of `github.com/makehumancommunity/mpfb2` (the GitHub release has no zip; the extension site refuses scripted clients) | `src/mpfb/blender_manifest.toml`: version 2.0.18, `blender_version_min = "4.2.0"`, no maximum. `LICENSE.md` at the tag: source GPL-3.0-or-later; assets CC0 1.0; "the MakeHuman team makes no claim whatsoever over output such as: Exports to files … Saved model files". | Code GPL-3.0-or-later. It runs only in a scratch Blender whose user resources are a scratch folder; none of its code enters this repo. |
| MakeHuman system assets, `makehuman_system_assets_cc0.zip` from `files.makehumancommunity.org` | The pack's page lists every asset in it as CC0, 267 MB; the file is 280,737,770 bytes. `static.makehumancommunity.org/about/license.html`: "All core assets are shared under Creative Commons, CC0". | CC0 1.0. No community pack is used (about 30 are CC-BY). |
| Human Base Meshes v1.4.1, `human_base_meshes/human_base_meshes_bundle.blend` from Blender's own repository `projects.blender.org/studio/asset-bundles` (blender.org's download pages refuse scripted clients) | The blender.org listing: v1.4.1, 49 MB, CC0, Blender 4.2 LTS or newer. The repository's LFS object is 49,423,697 bytes, sha256 `5fb27e381f878720099b2eeacaa7092b26d375f42dd97c269b537b2da92e3fc9`, the same at the 2025-09-29 and 2026-01-20 commits and at `main`. Inside, the README says "Version 1.4 … All provided assets are public domain under the CC0 license", and the `Head - Stylized` asset's metadata gives author Julien Kaspar, licence CC0. A stray text block, "License", says "The Rain Rig is released under the Creative Commons Attribution 4.0 license"; the bundle holds no Rain Rig data, and nothing of Rain is used. | CC0 1.0. Only the stylized head is used. |

The downloads are kept under `~/BlenderAgent/asset_sources/`, outside the repository. The system-assets pack
turned out unused: MPFB2's default body is its bundled base mesh at the default macros, and the build targets are
bundled too (both CC0 under MPFB2's `LICENSE.md`, part C). What enters the repository is
`scripts/modules/agent/hero/data/hero_base.blend`, made by `tools/agent/hero/build_base.py`: MPFB2's default body
cut below the head, with 20 build targets as shape keys, and the Human Base Meshes stylized head, its neck opened. Each object
records its source, version, licence and URL (`agent_provenance`), and `hero/data/LICENSES.md` quotes the terms.

## Discovery: what Unreal 5.9's Python reaches (Phase D)

Each Phase D gap starts by reading the 5.9 source (`~/UE5.9-src`, read only) for what its Python reaches; the
plan's C++ fallbacks are built only where it reaches nothing.

### Task 156 (G62): performance budgets

| Value | What 5.9's Python reaches | Used |
|---|---|---|
| Shader instructions and samplers | `MaterialEditingLibrary.get_statistics(material)` (BlueprintCallable) gives `FMaterialStatistics`: the most pixel and vertex shader instructions over the representative shaders, the samplers, the texture samples. It compiles the material first; it raises without a renderer and on a compile error. | Python. The plan's C++ `GetMaterialStats` is not built: `perf.report` runs the editor with a renderer. |
| Texture memory | `Texture.get_memory_size()` (`Blueprint_GetMemorySize`) counts only the mips resident now (`TMC_ResidentMips`), which streaming decides. | C++: `AgentReadbackLibrary.GetTextureMemory`, every mip (`CalcTextureMemorySizeEnum(TMC_AllMips)`), after the texture's compilation finishes. |
| Sections per LOD | `StaticMesh.get_num_sections(lod)` (BlueprintPure); `SkeletalMeshEditorSubsystem.get_num_sections(mesh, lod)` (the LOD's render sections, disabled ones included, which the renderer skips). | C++, after the G62 review: the level readback's `Slots`, one per section the engine draws. |
| Each section's material slot | `StaticMeshEditorSubsystem.get_lod_material_slot` and `SkeletalMeshEditorSubsystem.get_lod_material_slot`. The skeletal one returns a material map's `INDEX_NONE` entry as it is, where the renderer uses the section's own slot, which Python cannot read. | C++: `Slots` resolves each drawn section's slot as the scene proxies do, for both kinds. A draw call more for each section whose slot, or whose skeletal mesh, has an overlay material. |
| Triangles per LOD | No skeletal levels. | C++, read where the round-trip reads them (`GetLevels`). |
| Nanite | `nanite_settings` is a property of both mesh classes (`FMeshNaniteSettings.enabled`). | Python. |
| HLOD | No mesh asset holds HLOD state. Whether a placed actor goes into HLODs is `AActor::IsHLODRelevant`, which is no UFUNCTION: never for a skinned mesh; for a static one, its flags and mobility. The component's "Include Component in HLOD" flag alone is true by default on every mesh. The actor's HLOD layer is a property. | C++ `IsHLODRelevant`, on an actor of the mesh placed in the editor's world, then removed; the layer from Python. Reported, not budgeted. |

The validation run of 2026-12-06 (`validate_gap6_ue.py --only perf`, Lyra and a kit wall) confirmed each Python path:
- `get_statistics` read the compiled toon instance's 710 pixel and 374 vertex instructions.
- The section and slot reads gave one section per LOD, on slot 0.
- `nanite_settings` read off.
- The HLOD reading, first taken from the component's flag, said "included" for Lyra too. The G62 review caught it; `IsHLODRelevant` reads Lyra out and the kit wall in, both with no layer.
- `GetTextureMemory` read 2.67 MiB for Lyra's 2048 px base colour: BC1's 2 MiB, plus a third for its mips.

Two of `get_statistics`' counts proved unusable here, and neither is budgeted:
- Its samplers read 0 for every material.
- Its texture-sample estimate does not see the samples a Custom node takes. The toon master samples its textures in Custom nodes.

### Task 157 (G63): physics bodies from the ragdoll JSON

| Value | What 5.9's Python reaches | Used |
|---|---|---|
| Making the asset | `SkeletalMeshEditorSubsystem.create_physics_asset(mesh, set_to_mesh)` makes `<mesh>_PhysicsAsset` with bodies Unreal fits to the mesh; `assign_physics_asset` and `is_physics_asset_compatible` also exist. | Python, as before: the import makes the asset when the mesh has none. |
| Bodies and their shapes | `UPhysicsAsset::SkeletalBodySetups` is a bare `UPROPERTY(instanced)`: no edit or Blueprint flag, so Python cannot list, add or remove bodies. A body's `AggGeom` is editable, but Python cannot reach the body that holds it. | C++: `AgentPhysicsLibrary.BuildPhysicsAsset` (`FPhysicsAssetUtils::CreateNewBody`, then the shape in the body's bone space). |
| Masses | `FBodyInstance.MassInKgOverride` is BlueprintReadOnly, on bodies Python cannot reach. | C++: `SetMassOverride` on each body. |
| Constraints and limits | `UPhysicsAsset::ConstraintSetup` is also a bare `UPROPERTY(instanced)`. | C++: `FPhysicsAssetUtils::CreateNewConstraint`, with the child bone as `ConstraintBone1` and its parent as `ConstraintBone2`; frames from the JSON's position and axes; limits by kind. |
| Reading them back | Neither list is visible to Python. | C++: `AgentReadbackLibrary.GetRagdoll(mesh)`. It reads each body's shapes and each joint's frames and limits in component space at rest, from the mesh's reference pose. |

Unreal's constraint conventions, from `ConstraintTypes.h` and `PhysicsAssetUtils.cpp`:
- Twist is about the joint frame's X axis, swing 1 about its Z axis and swing 2 about its Y axis.
- Every limit is symmetric about the frames' rest alignment.
- `AngularRotationOffset` only feeds a placed `UPhysicsConstraintComponent`'s frames. In a physics asset, any offset is the difference between the two frames.

So the build makes each joint frame from the JSON's axes: X is `twist_axis`, Z is `swing1_axis` and Y is `swing2_axis`. In engine coordinates the exporter's axes form exactly that right-handed set.

A HINGE, from 0 to `swing1`, becomes a swing-1 limit of `swing1 / 2`. Its parent's frame is the child's frame turned `swing1 / 2` about the swing-1 axis, so the symmetric range spans 0 to `swing1`. Swing 2 and twist are locked.

A CONE limits each angle at its own value, and locks any angle whose limit is 0. A LOCKED joint locks all three.

Bodies are built as follows:
- A capsule's axis is its shape's Z axis, laid on the JSON's `y` axis.
- A BOX body is an `FKBoxElem`, `2 * radius` across and `length + 2 * radius` along that axis, as the JSON's conventions define it.

Bones scaled at rest. Unreal's import scales a Blender rig's bones 100 times at rest: it bakes the armature object's ×100 into the root bone (bugs.md, 2026-12-05). Every bone of Lyra's export carries a component-space scale of 100. At run time Unreal scales each body's shapes by its bone's scale. `FKSphylElem::GetScaledRadius` takes the larger of X and Y; `ScalePosition` scales the joint frames' positions.
- A bone scaled the same on every axis keeps the file's numbers. The asset stores each shape's sizes divided by the scale, and its place and the joint frames in the bone's space, where the position is already divided by it. Unreal multiplies them back.
- A bone scaled unevenly, or mirrored, is refused: Unreal would stretch a capsule's radius by the larger scale and no stored size gives the file's shape.
- `GetRagdoll` reads the sizes the asset holds, scaled as Unreal scales them: a capsule's radius by the larger of the X and Y scales and its length by Z, a box by each axis. Unreal's run-time floors are left out (`GetScaledCylinderLength` never goes below 0.1 cm), so a sphere-like capsule (Lyra's `spine_01`) reads length 0, as its JSON says.


### Task 158 (G64): cloth from the cloth masks, and springs that run themselves

| Value | What 5.9's Python reaches | Used |
|---|---|---|
| The cloth route | Two exist. The Chaos Cloth Asset (`UChaosClothAsset`) is an asset of its own: a Dataflow graph builds it, and a component of its own draws it beside the mesh. The older clothing asset (`UClothingAssetCommon`, with a `UChaosClothConfig`) binds to a section of the skeletal mesh, and the mesh's own component simulates it with Chaos. | The clothing asset. The brief binds the cloth to the mesh's section, so every instance of the mesh carries it, with no second component to place. |
| Making it | No UFUNCTION makes one. The factory comes from `FClothingSystemEditorInterfaceModule::GetClothingAssetFactory()`, a module interface. Its `CreateFromSkeletalMesh` takes `FSkeletalMeshClothBuildParams`, a plain struct. `SkeletalMesh.get_mesh_clothing_assets()` lists a mesh's clothing assets, but not their data. | C++: `AgentClothLibrary.CreateClothFromMask`. |
| Painting the masks | `UClothingAssetCommon::LodData` is a bare `UPROPERTY()`. So are each `FPointWeightMap`'s `Values`, `CurrentTarget` and `bEnabled`. | C++: the max distance, backstop distance and backstop radius maps are set, then `ApplyParameterMasks` copies them into the simulation mesh. |
| The preset | `ClothConfigs` is readable (`VisibleAnywhere`, `BlueprintReadOnly`) and a `UChaosClothConfig`'s fields are editable, but only on an asset Python cannot make. | C++: the Chaos config's edge and bending stiffness, damping and gravity scale, set from the preset. |
| Binding to a section | `FSkelMeshSection` is not a USTRUCT, so neither its `ClothingData` nor the binding is visible. | C++: `FSkeletalMeshClothingSystemUtilities::AssignClothingToSection`. |
| Reading it back | None of the above. | C++: `AgentReadbackLibrary.GetCloth(mesh)` reads each asset's section, slot, simulation vertices, masks and Chaos settings. |
| The post-process Anim Blueprint | `PostProcessAnimBlueprint` is `EditAnywhere`, so Python can set it, and `AnimBlueprintFactory` can make an empty one. But no Python call adds an AnimGraph node or wires a pin: `AnimationGraph.get_graph_nodes_of_class` only reads. | C++: `AgentAnimGraphLibrary.MakePostProcessBlueprint` makes the blueprint, wires Input Pose → Spring Bones → Output Pose, compiles it and sets it on the mesh. |
| Playing it | No Python call ticks a component's animation outside a running world. | C++: `AgentReadbackLibrary.PlayPostProcess(mesh, animation, seconds)`, in a preview scene. |

How the factory builds the simulation mesh, from `ClothingAssetFactory.cpp`:
- It welds the section's vertices by exact position. A section has duplicates wherever a UV seam or hard edge splits a vertex.
- It fails the whole build on any triangle whose cross product has a squared length of `SMALL_NUMBER` or less, which is an area under 5×10⁻⁵ cm².
- `CreateClothFromMask` checks both conditions first and refuses with the reason, leaving the mesh unchanged.

The cloth JSON carries a position for each vertex, not an index:
- Unreal orders a section's vertices its own way, and its import splits them at seams.
- Each simulation vertex takes the values of its nearest point within 0.5 cm, the lowest index among equals.
- The round-trip compare finds the same point by the same rule.

The backstop:
- The file's backstop is a sphere with the max distance's radius, touching the vertex's rest position from behind.
- So Unreal's backstop radius gets the file's value, and its backstop distance gets 0.

The spring node runs in component space:
- Moving the component does not move the springs. Only the parents' animation, gravity or wind do, and Lyra's springs have no gravity.
- So `PlayPostProcess` plays one animation on two components, one with the post-process Anim Blueprint and one without.
- It reads, for each bone, the furthest it gets from itself in the other component. That distance is what the springs add.

One slot: Lyra's six Blender slots share one material, so Unreal gives her one section.
- A cloth binds to a whole section, so her cloth is her whole mesh. Every vertex that no coat spring bone weighs is pinned at 0.
- This binds and simulates, but Chaos then carries tens of thousands of fixed particles.
- A garment meant to be cloth should have a material of its own, so it gets a section of its own.

### Task 159 (G65a): IK rigs, retargeting and a Control Rig from the chains

| Value | What 5.9's Python reaches | Used |
|---|---|---|
| The IK rig | `IKRigDefinitionFactory` makes one. `IKRigController.get_controller(rig)` sets its mesh and retarget root, adds the full-body IK solver (`add_solver("/Script/IKRig.IKRigFullBodyIKSolver")`), its start bone, goals (`add_new_goal`, `connect_goal_to_solver`) and retarget chains (`add_retarget_chain(name, start, end, goal)`), and removes each of them. `validate_ik_rig(mesh)` gives `is_valid`, `errors` and `warnings`. | Python. |
| The retargeter | `IKRetargetFactory` makes one. `IKRetargeterController` sets its source and target IK rigs and preview meshes, replaces its ops (`remove_all_ops`, `add_default_ops`: pelvis motion, FK chains, run IK rig, root motion, remap curves), gives every op the IK rigs (`assign_ik_rig_to_all_ops`) and maps the chains by name (`auto_map_chains(AutoMapChainType.EXACT, True)`). `validate_retargeter` gives `is_ready`, `errors`, `warnings` and `ops_that_cannot_run`. | Python. |
| Retargeting the clips | `IKRetargetBatchOperation.run_batch_retarget_with_results(IKRetargetBatchOperationInputs)` retargets a list of sequences into a folder and reports each one's status and reason. | Python: every clip the source's import made, into `Animations/<source>/` beside the target, copies made before replaced. |
| Reading the clips | `AnimPoseExtensions.get_anim_pose_at_frame`, `get_bone_pose` and `get_ref_bone_pose`, in world (component) space. `AnimationLibrary.get_num_frames` gives the intervals, one less than the keys. | Python: the root's and the legs' bones in each frame. |
| The Control Rig | `ControlRigBlueprintFactory.create_new_control_rig_asset(path)`. Its hierarchy controller imports the mesh's bones and adds controls with settings, offsets and values. Its graph controller adds unit nodes by struct path, sets pin defaults (arrays and items as text) and links pins. `recompile_vm` compiles it; the blueprint's `status` says whether it is up to date. | Python. |
| Running the Control Rig | `unreal.new_object(bp.generated_class())` makes an instance (5.9's Python has no `get_transient_package`). It holds an empty hierarchy until `execute("Construction")` copies the blueprint's in (`ResetToDefault`, then the initial pose; it returns False for a rig with no construction graph, after copying). Then `execute("Forwards Solve")` runs it. Its hierarchy's controls can be set and its bones read. | Python: the rest, FK and IK checks, after checking the instance holds the blueprint's bones. |
| Remaking the Control Rig | `get_hierarchy_controller().remove_element` on a rig loaded from disk asserts `IsTopologyExclusivelyOwned()` (its topology is shared) and the editor dies (exit 139). A rig made in the same session mutates fine. | Python: an existing `CR_<name>` is deleted (`delete_asset`, then `collect_garbage`) and made anew. The IK rigs and retargeter clear in place. |
| The IK solver's root | `IKRigController.get_solver_controller(i)` gives the solver's controller (`IKRigFBIKController`). Its `get_solver_settings` and `set_solver_settings` read and write `root_behavior` (`PBIKRootBehavior`: `PRE_PULL` by default, `PIN_TO_INPUT`, `FREE`). | Python: pinned to its input (below). |
| The pelvis op | `IKRetargeterController.get_op_controller(i)` gives each op's controller. The pelvis op's (`IKRetargetPelvisMotionController`) `get_settings` and `set_settings` read and write `scale_horizontal`, `scale_vertical`, `translation_offset_global`, `affect_ik_horizontal` and `affect_ik_vertical`. | Python: scaled by the legs (below). |
| Reference poses | `AnimPoseExtensions.get_reference_pose(mesh.skeleton)`, then `get_ref_bone_pose(pose, bone, WORLD)`. | Python: the legs' lengths and the pelvis heights. |

No C++ fallback is needed: the plan's fallback (a function library for the IK rig and retargeter) was not built.

The rig's chains come from Blender:
- `agent.rig.export_chains` names them from `mocap.characterize`'s slots, the same names for every rig it reads. So the retargeter maps them by exact name, with no table.
- `agent.export.export_asset(chains=True)` writes them as `<name>.chains.json` (UE5 only) and names the file in the manifest.

How the Control Rig works:
- Each bone gets an FK control, parented as the bones are.
  - Its offset is the bone's initial local transform (global for the root), so at value identity it sits on the bone.
  - The graph copies every FK control's global transform onto its bone (Get/SetTransformItemArray, global space, no propagation).
- Each limb then gets a two-bone IK on top:
  - Its effector is the IK control, its pole the pole control.
  - Its weight is the blend control (0 at first, so FK rules until it is raised).
  - Its axes come from the reference pose: the primary axis is the start bone's local direction to the middle joint, the secondary the bend.

The check holds the pelvis path to the source's, scaled by leg length:
- Each pelvis is measured from its first frame. The largest distance between the target's path and the source's scaled one must be at most 5 % of the scaled path's extent.
- The extent is the path's farthest point from its first frame, at least 1 cm, so a still source holds the target still within 0.05 cm.

The retargeter strips bone scale, so skeletons need unit-scale bones:
- The batch retarget reads the source in component space and sets every bone's scale to 1 (`IKRetargetBatchOperation.cpp`). The processor strips scale from its global retarget pose too (`IKRetargetProcessor.cpp`).
- A UE5 export put the unit scale (100) on the armature node, which Unreal drops, keeping the 100 on the root bone. So the first walk retargeted to Lyra came out at 1/100 of her size.
- Neither the Root Motion op's settings nor disabling it changed that.
- `export_asset(unit_bones=True)` (UE5 skeletal assets only, off by default) writes the skeleton in centimetres with scale 1 on the armature node and every bone. Each bone stays where it was; the meshes and animations are as before; the manifest's `units` says `unit_bones` and `armature_scale` is 1. `verify` checks every bone's scale in the file.
- `anim.setup` refuses an export without unit bones.
- How the export does it: Blender's FBX exporter takes every node transform it writes (rest pose, bind pose, skin clusters, baked animation) from one method, `ObjectWrapper.fbx_object_matrix`. For the length of the write, `agent.export._unit_bones.scaled` wraps it so the skeleton's frames are rescaled. The scene is not touched, and the method is put back afterwards, also when the write fails.
- Moving the unit scale into the file's UnitScaleFactor ("FBX All") was not used. It would leave the conversion to the importer: the FBX SDK's `ConvertScene` (5.9's default parser) or ufbx's adjust transforms (opt-in). With centimetre bones and UnitScaleFactor 1 there is nothing to convert.

What the walk needs from its source:
- No IK controls. `build_rig`'s IK constraints on the legs would override the FK keys `agent.motion` writes, pinning the feet. The validation builds the mannequin with `controls=False`. The motion module ignoring those constraints is its own task after Phase D.
- The mesh file at rest. `export_asset` writes the skeleton in the scene's current pose, and Unreal takes it as the reference pose; `locomotion` leaves its action assigned. The validation rests the rig before exporting, as gap list 5's did for Lyra. Exporting mesh files at rest whatever the scene shows is its own task too.
- Fresh asset names. A replacing import keeps an existing Skeleton asset's reference pose (Interchange's `bUpdateSkeletonReferencePose` is off; the mesh's own is always updated). Lyra's and the mannequin's earlier imports hold the scaled root, so the validation imports them as `AnimLyra` and `AnimMannequin`.

The pelvis follows the source's motion times the legs' ratio:
- With unit bones, run 5 retargeted the walk at full size, but its pelvis strayed from the scaled path by 55 % of its extent. Probe 5 found two causes.
- The full-body IK solver's default root behaviour, pre-pull, moves its root toward stretched goals, dragging the pelvis off the place the pelvis op gave it. Pinned to its input, the error fell to 9.5 %.
- Unreal's pelvis op moves the target's pelvis by the source's motion times the ratio of their pelvis heights: h_t / h_s, 1.079 for Lyra over the mannequin. The plan scales by the legs' lengths: K, 0.986. The two differ by the ankles' heights and the hips' depths.
- `anim_ue.pelvis_scale` sets both of the op's scales to c = K / (h_t / h_s) and its global offset to (0, 0, h_t (1 − c)). The target's pelvis then rests at its own height and moves by K times the source's motion. The error fell to 0.0 %.
- `affect_ik_vertical` (how much the op's change moves the IK goals, 0 by default) gave 0.0 % either way, with the feet within 1 cm of each other. It keeps Unreal's default.
- A skeleton with no leg chains, or with a pelvis or leg shorter than 1 cm, keeps Unreal's own scaling. The record's `pelvis` is then None.
- The lengths and heights come from the Skeleton asset's reference pose, which a fresh import makes the mesh's (see fresh asset names, above).

### Task 160 (G65b): A locomotion Anim Blueprint and a motion-matching database

| Value | What 5.9's Python reaches | Used |
|---|---|---|
| The locomotion Anim Blueprint | `AnimBlueprintFactory` makes one, but Python can neither add nodes to its AnimGraph nor wire them (Task 158): `BlueprintEditorLibrary`'s 143 functions link no pins. A state machine, its states and its transitions are editor graph nodes with graphs of their own. | C++, as the plan names it: `UAgentAnimGraphLibrary::MakeLocomotionBlueprint`, with `ReadLocomotion` and `PlayLocomotion` to read and play it. |
| PoseSearch from Python | With the plugin enabled, Python sees 89 PoseSearch names (classes, structs, factories, libraries). | — |
| The schema and the database | `PoseSearchSchemaFactory` and `PoseSearchDatabaseFactory` return None from `create_asset`: their `TargetSkeleton` and `TargetSchema` are plain `UPROPERTY()`s a dialog sets in `ConfigureProperties`. A database's animations (`DatabaseAnimationAssets`) are a plain `UPROPERTY()`, and `AddAnimationAsset` is C++ only. | C++: `UAgentMotionMatchingLibrary::MakeMotionDatabase`. |
| Building the index | `FAsyncPoseSearchDatabasesManagement::RequestAsyncBuildIndex(database, NewRequest \| WaitForCompletion)`, C++ only. | C++. |
| Searching | `UPoseSearchLibrary::MotionMatch` (Blueprint-callable) needs an anim instance with a pose history collector. `UPoseSearchDatabase::Search(FSearchContext&)` takes any `IPoseHistory`; an `FArchivedPoseHistory` filled with a clip's component-space poses works. C++ only. | C++: `MatchPose`. |

The engine's PoseSearch is of an older build:
- The engine's PoseSearch, Chooser, AnimationWarping and BlendStack binaries carry BuildId 41100368; the engine's is c9088317. The editor skips them ("Skipping out-of-date modules"), then cannot load ChooserUncooked and quits.
- Rebuilding them in `~/UE5.9-src` is off limits. A project plugin wins over a disabled engine plugin of the same name, so `ue.make_project` copies into the project each engine plugin its plugins need, directly or not, whose BuildId is not the engine's (`ue.stale_engine_plugins`); the project's build builds them. The first build takes several minutes. Rebuilding those four in the engine would make the copies unnecessary.

Motion matching is a plugin of its own, `BlenderAgentMotionMatching` (an editor module that needs PoseSearch). In `BlenderAgentRuntime` it would make every project importing springs enable PoseSearch and the six plugins it needs.

The locomotion Anim Blueprint:
- `ABP_<name>_Locomotion` (name: the skeleton's, without `SK_` and `_Skeleton`) beside the skeleton, for it.
- A `Speed` variable (a float, cm/s) for game code to set.
- Its AnimGraph's Output Pose is a state machine `Locomotion`: Idle, Walk and Run, each a sequence player of its clip (looping); the entry goes to Idle.
- Its transitions: Idle to Walk when `Speed > 10`, back when `Speed < 10`; Walk to Run when `Speed > 300`, back when `Speed < 300` (Kismet's `Greater_DoubleDouble` and `Less_DoubleDouble` on the variable and a threshold); each a 0.2 s cross-fade.
- Made again, it is rebuilt in place: its AnimGraph cleared but for the Output Pose, its `Speed` kept.
- `PlayLocomotion` plays it from rest on a preview component of the mesh for a second at each speed and reads the machine's state: at 0 and 9 cm/s Idle, at 11 and 299 Walk, at 301 and 1000 Run.

The motion-matching database:
- `PSS_<name>`, its schema: 30 samples a second; each foot's place and velocity now; the pelvis's place 0.4 s and 0.2 s before and now, and its velocity.
- The plan's "pelvis trajectory" is the pelvis's path, past only. A bone channel at a later time cannot be built from a pose history (a query knows only the past). PoseSearch's own trajectory channel reads where the character moves (root motion), and in-place clips have none.
- Each channel's query comes from the character's pose (`UseCharacterPose`), not from the pose playing.
- `PSD_<name>`, its database: the clips, searched by brute force (exact; the default PCA KD-tree is approximate, and these databases are small).
- Made again, both are rebuilt in place: the schema's skeletons and channels emptied (they are private: through their reflected properties), the database's animations removed and added again.
- `MatchPose` builds a query as motion matching builds one from a character's pose history: the clip's component-space poses over the 0.5 s up to the time (a looping clip wrapped), the character standing still. It returns the pose found, its clip, time and cost.

`anim.setup(..., locomotion={"Idle": <action>, "Walk": <action>, "Run": <action>})` names each state's action. Each state plays the action's retargeted copy if the setup made one, else the target's own import of it. An action that neither the source's nor the target's export holds is refused before Unreal starts.

### Task 161 (G66): Niagara systems from the VAT, flipbook and trail files

| Value | What 5.9's Python reaches | Used |
|---|---|---|
| A system | `AssetTools.create_asset(name, folder, NiagaraSystem, NiagaraSystemFactoryNew())` makes an empty one; its factory never opens the template dialog from Python. | Python. |
| Its emitters | `EmitterHandles` is read-only to Python, and nothing Python reaches adds an emitter or copies one from a template. | C++. |
| A module's inputs | Python reaches no stack: rapid-iteration parameters, override pins, dynamic inputs and data interfaces on a module input are all C++ (`FNiagaraStackGraphUtilities`, part exported). | C++. |
| Renderers | An emitter's renderer list is a bare `UPROPERTY` of its versioned data; `FNiagaraMeshMaterialOverride` is not a Python type. | C++. |
| Compiling and its result | `RequestCompile` and the scripts' last compile status and errors are C++ only. | C++. |
| Playing at a time | `NiagaraComponent` reaches `activate`, `advance_simulation_by_time` and `set_paused`: a fresh component advanced to an age and paused draws that age in the headless editor. It also reaches `set_age_update_mode(DESIRED_AGE)` and `set_desired_age`, but a component sought from age to age did not land its particles on the ages asked (below). | Python, in `fx_ue.py`. |
| Morph curves | `AnimationLibrary.get_animation_curve_names(sequence, RCT_FLOAT)` and `get_float_keys`; `SkeletalMesh.get_all_morph_target_names`. | Python, in `check_combat_import.py`. |

5.9 has an editor API for editing a system from outside its editor: `UNiagaraExternalEditUtilities` (NiagaraEditor, `NIAGARAEDITOR_API` statics, marked experimental). It adds an emitter from an asset, sets a module input to a local value, a linked parameter, an HLSL expression, a dynamic input or a data interface (by the names its stack shows), turns modules on and off, adds, removes and edits renderers (their properties as JSON), and reads a system back. The `NiagaraToolsets` plugin wraps it for `unreal.ToolsetRegistry`; it is off by default and experimental too.

The plan's fallback is a C++ function in `BlenderAgentRuntimeEditor`, and that is where it is: `UAgentFxLibrary` (`EditFxSystem`, `ReadFxSystem`, `CompileFxSystem`), a thin JSON bridge to `UNiagaraExternalEditUtilities`. `BlenderAgentRuntime` now depends on the Niagara plugin. Writing the edits against `FNiagaraStackGraphUtilities` instead would mean reimplementing the parts it does not export (`CreateRapidIterationParameter`, `FindAffectedScripts`); the external utilities are the same code Niagara's own editor runs. If an engine update changes them, the plugin's tests (`Fx.Edit`, `Fx.Compile`) fail first.
- Its wrapper structs (`FNiagaraExt_StackInputData_*`) are found by name: on Linux their `StaticStruct` is not exported from NiagaraEditor. The dynamic-input chain reader (`GetDynamicInputChain`) is exported.
- An enum input takes an entry's name or its display name ("Self", "Multiple").
- Each operation gets its own `FNiagaraExternalEditContext`. A context's view model caches the stack, so after an operation changes a static switch (`Loop Behavior` to `Multiple`), the input it reveals (`Loop Count`) still reads as hidden to the same context; a new context sees it. `Fx.Edit` sets three such inputs in one list.
- An array dynamic input's sampling mode is named by its entry's display name: `Random`, `Direct Set` or `Interpolate`.
- A renderer property gated by an edit condition is set only once its gate is, in an earlier call: in one `renderer` operation, the mesh renderer's `OverrideMaterials` fails ("disabled by its EditCondition (bOverrideMaterials); set the values it depends on in an earlier call") even with `bOverrideMaterials` beside it. The VAT plan sets the mesh and the gate in one operation and the material in the next.
- `EditFxSystem` stops at the first failed operation and keeps the ones before it. `fx_ue.py` makes `NS_<name>` afresh each run: the last one is loaded when the script starts and deleted on an editor tick five seconds later, then the plan's edits make the system from nothing, and it is saved only once it compiles with no error. A failed build is not saved, so it leaves no `NS_<name>` (the last one is gone by then). The probes ruled out the other ways:
  - A saved system edited again in place (cleared, its emitter added anew) compiles and reads back as planned, but its component stays inactive and draws nothing; made afresh at the same path, the same edits draw.
  - An asset deleted within the `-ExecutePythonScript` script's own call, or on the tick it was loaded, leaves its file on disk and its registry entry, so its name stays taken (`CreateAsset` and `RenameAsset` refuse it). Loaded first and deleted on a tick seconds later, it is gone. So a scratch build renamed over `NS_<name>` cannot work, and a scratch kept beside it guards nothing once the last system must go first.

The templates (`/Niagara/DefaultAssets/Templates/`, all emitters, CPU):
- VAT: `Emitters/SingleLoopingParticle` (one burst particle, its lifetime the loop's). Its life cycle is set to the emitter's own (`Self`), its loop behaviour to `Infinite` and the loop to the VAT's length, so the VAT plays again each loop. `Self` reveals the template's `Once`, and a finite loop stops the emitter while its component seeks an age (the probe's `NS_Flag` was inactive at 0.27 s while `SM_Flag` wearing the same instance drew); its sprite renderer is replaced by a mesh renderer of the imported mesh with `MI_<name>_VAT`.
- Flipbook: `BehaviorExamples/SubUVAnimation` (a sprite, its SubUV module playing the cells over the particle's life). The loop and lifetime are the sheet's `seconds`, the size `fx.SPRITE_SIZE`; the renderer's sub-image grid is the sheet's, unblended, with `MI_<name>_Flipbook`.
- Trail: `BehaviorExamples/RibbonLinkOrder` (a ribbon of burst particles ordered by a link-order attribute). One burst of every point, each particle living the trail's length (its points over its frame rate), the emitter looping once that length as the template loops. Each point's position offset, ribbon width and facing vector are Niagara's `Select ... From Array` dynamic inputs in `Direct Set` mode, read at `ReturnExecIndex` (the particle's place in its burst, which the template's link order, `ReturnNormalizedExecIndex`, already follows), on array data interfaces holding the file's points. The template's spawn location is turned off. The renderer faces along a custom side vector, with Niagara's default ribbon material, its U flipped (`UV0Settings` scale −1, offset 1) to run from the newest point.
  - 5.9's default ribbon material is additive and colours by UV. With U from the oldest point, only the older half of a ribbon drew (the probe's arcs and line all stopped at their middle point); flipped, the whole trail draws, brightest at the blade and fading out at its oldest point.
  - The trail is drawn whole, not grown a point a frame. Growing it needs an emitter that loops once a frame a finite number of times, and an emitter with a finite loop count stopped while its component sought an age (`DESIRED_AGE`): the probe's was inactive at its shot and drew nothing. Drawn whole and looping, the trail plays on its own wherever the system is placed.
  - `Particles.UniqueID` as the arrays' index put every particle of a burst at the same point (the probe drew each particle as a sprite too); the exec index puts each at its own.
- The spec offered a curve data interface or a Blueprint feeding user parameters for the trail. Arrays on the emitter's own inputs need neither a component nor game code: the system plays its trail on its own wherever it is placed.

Shooting a system at a time: `fx_ue.py` places a fresh component for each shot, activates it, advances it to the shot's time in steps of `fx_ue.SEEK` (1/240 s) and pauses it. The probe shot the VAT's mask three ways and matched each shot against Blender's 12 frames:
- one component sought to 0.02, 0.27, 0.48 s and again (`DESIRED_AGE`, seek delta 1/240 s): frames 3, 6, 7, 7, 8, 8, drifting from shot to shot (fx's own run drew 3, 4, 5 for 0, 6, 11, and still passed the IoU floor);
- the instance's `Frame` set to 0, 6, 11: frames 0, 6, 11 (IoU 0.994 or better), so the textures, index UVs and material are right;
- one component reset, advanced by time and paused: 0, 6, 11, then 11 for 0.02 s after 0.48 s (two particles drawn: the reset left the last one), then 6, 11. A fresh component per shot has no last particle.

The masters `M_AgentVAT` and `M_AgentFlipbook` are made by `build_toon_master.py`, beside the toon masters:
- `M_AgentVAT` reads its frame from the particle's age (`ParticleRelativeTime`, so a VAT plays once over the particle's life) unless `Frame` is set, and the texel at the index UV moved down that frame's rows. Offsets and normals are turned into Unreal's axes and units by the export's matrices (`OffsetX..Z`, `NormalX..Z`), then from the particle's local space to the world's. `Mask` at 1 makes it unlit white, for the silhouette shot.
- `M_AgentFlipbook` is translucent and unlit: a SubUV sample of the sheet times the particle colour.

The VAT's silhouettes are judged inside Blender only: the reference is Blender's drawing of `decode_vat`'s positions, so `fx.build` run outside Blender reports the Unreal checks and no IoU.

After the review:
- `fx.build` reads only files beside the manifest: the import script it runs in Unreal and the VAT file must be named there plainly, with no folders.
- `fx.evaluate` checks every input the plan sets (`inputs`). Each is read back by `ReadFxSystem` and compared with the plan:
  - a value's fields, within `PARAMETER_TOLERANCE`;
  - an enum's entry, by its name or display name;
  - a dynamic input's script;
  - a data interface's arrays, read from its properties' JSON, keys in any case.

  An input it cannot read back (an HLSL expression) fails the check.
- `EditFxSystem` refuses a local value that does not name every field of its type, and names the ones missing. Unreal's JSON converter skips a field it is not given, so a misspelt `{"Valu": 0.5}` left the input as it was. Its own strict mode refuses that value too, but logs an engine error that fails any automation test running the edit.

### Task 162 (G67a): Landscape, World Partition and HLOD layers

Discovery (Unreal 5.9 source and four probes in AgentCheck, 2026-12-07). What Python reaches:

| Step | Python in 5.9 | How |
|---|---|---|
| A World Partition level from the Open World template | yes | `LevelEditorSubsystem.new_level_from_template(path, "/Engine/Maps/Templates/OpenWorld")`. It refuses a path that holds an asset. |
| Load every actor of a partitioned level | yes | `WorldPartitionBlueprintLibrary.get_actor_descs()` and `load_actors(guids)` |
| Make a landscape, import heights and weights | yes | `LandscapeEditorSubsystem` (new in 5.9, experimental): `create_landscape`, `import_heightmap_from_file`, `create_target_layer_info`, `add_target_layer`, `import_weightmap_from_file`, `get_heightmap_data`, `get_weightmap_data`, `delete_landscape` |
| HLOD layer assets | yes | `AssetTools.create_asset(name, folder, HLODLayer, HLODLayerFactory())`, then `layer_type` (`INSTANCING`, `MESH_MERGE`). Setting it replaces the builder settings. |
| An actor's HLOD layer | yes | `actor.set_editor_property("hlod_layer", layer)` |
| Placements | yes | Instanced-mesh components, as `export_layout`'s own script places them |
| HLOD actors per layer, after the build | yes | Actor descriptors: an HLOD actor is labelled `<layer>/<cell>`, in folder `HLOD/<layer>` |
| The runtime hash's HLOD setups | **no** | `FRuntimePartitionHLODSetup` and `FRuntimePartitionDesc` are plain USTRUCTs whose fields are not BlueprintVisible, so Python exports neither. `AddHLODSetup` and `SetHLODSetupLayers` are C++ only (ENGINE_API). |

So the plan's fallback (`AgentWorldLibrary::ImportLandscape`) is not needed: Python makes the landscape. The one C++ piece is `UAgentWorldLibrary::SetHLODLayers` and `ReadHLODSetups`, in `BlenderAgentRuntimeEditor`, for the HLOD setups.

Findings from the probes:
- The Open World template brings its own landscape: 64 streaming proxies, 2 km a side, and 64 HLOD actors. `world.build` loads every actor, deletes that landscape (`delete_landscape`) and the HLOD actors, then makes its own. The template's sky, lights, fog, player start and mini-map stay.
- `create_landscape` takes the landscape's centre; the actor lands on its minimum corner (−32000, −22000 for a 640 × 440 m landscape). Its z is the height stored as 32768, the sidecar's location z. A 505 × 505 heightmap of a ramp, imported with no resampling, read back exactly: 200 and 1200 cm, as the sidecar's formula gives.
- A World Partition landscape made this way has at most 16 components per axis. `export_heightmap`'s sizes of 505, 1009 and 2017 fit; 4033 and 8129 do not, and `world.build` refuses them.
- Weightmaps must be 8-bit PNGs (`export_masks(..., bit_depth=8)`); a mask the size of the field, not of the landscape, is resampled on import.
- An actor whose HLOD layer is in no HLOD setup of the level's runtime hash set gets no HLOD actor: the HLOD builder built only the map's default layer (`<map>_HLOD0_Instancing`, which the template duplicates into the map's folder), 4 actors over the landscape, and none for the two test actors in `HL_Instanced` and `HL_Merged`.
- The HLOD builder runs sandboxed as a commandlet: `-run=WorldPartitionBuilderCommandlet <map> -Builder=WorldPartitionHLODsBuilder -AllowCommandletRendering -RenderOffscreen -SCCProvider=None`. The first run took 225 s, most of it compiling shaders for the commandlet.
- Deleting a map: `delete_asset` removed the map, its external objects and 10 of its 32 external actors; `delete_directory` refused the other 22. `new_level_from_template` at the same path cleared them: the new map held the template's 138 actors only. `world_ue.py` still checks after remaking that no placement of an earlier build is left.
- A landscape layer info made by `create_target_layer_info` has BlendMethod None in 5.9 (no weight blending), so each mask's weights are stored as given and read back as given.
- An instanced static mesh component is Movable by default (its constructor sets it), and `UStaticMeshComponent::IsHLODRelevant` refuses a Movable component; an actor whose only components are such is no HLOD source. The first full validation run built HLODs and made no HLOD actor for either layer. Setting the components Static was not enough: an actor spawned from the `Actor` class gets a Movable `DefaultSceneRoot`, and a Static component is not attached under a non-Static parent (`USceneComponent::AttachToComponent`: "is not static, cannot attach ... Aborting"), so the components came back Movable (probe 5). `world_ue.py` makes the root Static first, then its components. `export_layout`'s own layout script makes Movable instanced components too, so its actors are no HLOD sources either.
- The template's runtime hash set has two HLOD setups, `HLOD0` (spatially loaded) and `None` (the persistent one, made when explicit HLOD layer assignment is required). `SetHLODLayers` puts the layers in the first spatially loaded setup.
- The plugin's editor module builds as one unity file: helpers in anonymous namespaces clash between .cpp files, so the world library's helpers are in named namespaces.

### Task 163 (G67b): PCG graphs that read our exports

Discovery (Unreal 5.9 source and a probe in AgentCheck, 2026-12-07). What Python reaches:

| Step | Python in 5.9 | How |
|---|---|---|
| A PCG graph asset | yes | `AssetTools.create_asset(name, folder, PCGGraph, PCGGraphFactory())` |
| Nodes and their settings | yes | `graph.add_node_of_type(settings_class)` returns `(node, settings)`; settings by `set_editor_property` |
| Edges | yes | `graph.add_edge(from_node, "Out", to_node, "In")`. The attribute filter's outputs are `InsideFilter` and `OutsideFilter`; the output node (`graph.get_output_node()`) takes `Out`. |
| Filter by an attribute | yes | `PCGAttributeFilteringSettings`: `operator`, `target_attribute`, `use_constant_threshold`, `attribute_types` (`type`, `string_value`, `double_value`). The selector property is read as a copy. The selector helpers (`set_attribute_name`, `set_from_string`) take it by `UPARAM(ref)`: called on `PCGAttributePropertySelectorBlueprintHelpers`, Python leaves the argument as it was and returns a changed copy, of the base selector type, or None when nothing changed. Called as the selector's own method (`selector.set_attribute_name("Kind")`), it changes the selector in place. Then it is set back. |
| Static Mesh Spawner | yes | `set_mesh_selector_type(PCGMeshSelectorWeighted)` or `(PCGMeshSelectorByAttribute)`, then its `mesh_selector_parameters`: `mesh_entries` (`PCGMeshSelectorWeightedEntry`, its `descriptor.static_mesh`) or `attribute_name` |
| A PCG volume holding the graph | yes | `spawn_actor_from_class(PCGVolume, location)`, then its `PCGComponent`: `set_graph`, `generation_trigger` |
| Start a generation | **no** | `UPCGComponent::Generate` and `GenerateLocal` are BlueprintCallable but ScriptNoExport. The probe got "'PCGComponent' object has no attribute 'generate_local'". `IsGenerating` is not a UFUNCTION. |
| Whether a component generated | yes | Its `generated` property (`bGenerated`, BlueprintReadOnly) |

So the plan's fallback is used for one step only: `UAgentPCGLibrary::Generate` and `IsGenerating`, in `BlenderAgentRuntimeEditor`. The brief puts the Agent JSON node, `UPCGAgentJsonSettings`, in the runtime module. `BlenderAgentRuntime` now depends on PCG, and its `.uplugin` enables the PCG plugin.

Findings:
- In 5.9, `FJsonObject::Values` is keyed by `UE::TSharedString`, not `FString`. A range-for over it with `const TPair<FString, ...>&` builds a temporary pair per item. Clang's `-Wrange-loop-construct` refuses that, and UBT's `-Werror` makes it an error. The node reads each key through `Field.Key.ToView()`.
- 5.9's point data: `UPCGBasePointData` and its value ranges (`SetNumPoints`, `AllocateProperties`, `GetTransformValueRange`, `GetSeedValueRange`, `GetMetadataEntryValueRange`). The node makes its output with `FPCGContext::NewPointData_AnyThread`. `UPCGPointArrayData` is MinimalAPI, so a plugin cannot construct it directly.
- The node's element is not cacheable (`IsCacheable` false): the file can change while the settings stay the same, and a cached result would hide the change.
- Every point the node makes has a `Kind`: `placement` for a layout; `ledge`, `vault`, `grapple`, `climbable` or `tag` for gameplay markers; for points, their own Kind attribute, or `point` when they have none. Each graph filters on `Kind`, the one attribute every format has.
- The node reads only files written for UE5. A file's positions are in its target engine's axes and units (`export.to_engine`). The node takes them as Unreal's, so another engine's file would be placed wrongly.
- A PCG volume spawned from Python has a brush: a 200 cm cube, its extent 100 cm times its scale (run 1). `pcg.plan` sizes each volume to its file's points with that in mind.
- An attribute filter that cannot compare warns and passes every point to `InsideFilter`, so a broken filter fails open. In run 1, every filter still selected `$Density`, a Double, against a String constant. `pcg_ue.py` reads back each filter's attribute and constant, and raises unless they hold Kind and the branch's string.
- `delete_asset` on run 1's level failed in run 2. That level is not partitioned and holds PCG volumes. The editor loaded it, force-deleted it and cleaned up its world, yet `ForceDeleteObjects` deleted nothing and the `.umap` stayed on disk. The log gives no reason. `pcg.build` therefore deletes the earlier level's and graphs' files (its own paths only) just before Unreal starts. It does so after the plugin build and the Zen check, so a rerun that stops at either keeps the earlier level (G67 review).
- Three graphs (7, 472 and 16 instances) were all seen generated at the first look, 3 s after generation started.

### Task 164 (G68): toon lighting rigs, the post-process outline and exposure

Discovery (the Unreal 5.9 source, 2026-12-07). Python reaches every step, so no C++ fallback is needed:

| Step | Python in 5.9 | How |
|---|---|---|
| Key and rim directional lights | yes | `spawn_actor_from_class(DirectionalLight, location, make_rot_from_x(-toward))`; on its component: `set_mobility`, `set_intensity`, `set_light_color` (stored as 8-bit sRGB), and `diffuse_scale`, `specular_scale`, `cast_shadows`, `atmosphere_sun_light` and `forward_shading_priority` by `set_editor_property` |
| Fill sky light | yes | `SkyLight`: `source_type` by `set_editor_property` (there is no setter), then `set_cubemap`, `set_intensity`, `set_light_color` and `recapture_sky` |
| Exposure and grading | yes | The post-process volume's `settings`: each `override_<name>` and its value; `color_saturation` and `color_contrast` are `Vector4`s |
| A post-process material | yes | `material_domain` `MD_POST_PROCESS`, `blendable_location`, `MaterialExpressionSceneTexture` (`scene_texture_id`), a Custom node, and `MaterialExpressionSubstratePostProcess` into the front material |
| Its parameters in the volume | yes | `unreal.MaterialLibrary.create_dynamic_material_instance` (5.9's Python name for `UKismetMaterialLibrary`, as `UKismetMathLibrary` is `unreal.MathLibrary`), then `weighted_blendables`. The dynamic instance's getters are `get_scalar_parameter_value` and `get_vector_parameter_value` (their ScriptName). |
| The Lit view for orthographic shots | yes | `LevelEditorSubsystem.pilot_level_actor(camera)`, then `AutomationLibrary.set_editor_active_viewport_view_mode(VMI_LIT)`, read back with `get_editor_active_viewport_view_mode`, then `eject_pilot_level_actor` |

Findings:
- **The toon master reads the main directional light.** `M_AgentToon` reads `ResolvedView.DirectionalLightDirection` and `DirectionalLightColor`, which come from `Scene->SimpleDirectionalLight`.
  - That light is the first movable or stationary directional light added to the scene (`RendererScene.cpp`, `AddLightSceneInfo_RenderThread`).
  - Removing it clears the choice, and no later removal chooses again. Only the next light added becomes the main light.
  - So a rig's rim is added `RIM_AFTER` (1 s) after the key, once the key's render state has settled, and the key is never re-registered afterwards.
- **Forward shading picks its own light.** Forward shading and translucency choose by `ForwardShadingPriority`, then by intensity (`LightGridInjection.cpp`). The key gets priority 1, the rim 0.
- **Manual exposure, physical camera off.** The white point is `EV100ToLuminance(LuminanceMax, 0)`. `LuminanceMax` is 1 in AgentCheck: its `r.DefaultFeature.AutoExposure.ExtendDefaultLuminanceRange` is 0, which fixes it at 1, and with the extended range it would be `0.78 / r.EyeAdaptation.LensAttenuation`, also 1 at the default attenuation of 0.78.
  - The image is therefore scaled by 2^`auto_exposure_bias`, and a rig's EV100 is applied exactly as `auto_exposure_bias = -EV100`.
  - The toon master's colour is the authored colour times the view's light colour (lux / pi). A rig's EV100 of log2(key lux / pi) therefore shows the toon colours as authored. Each rig's EV100 is within 0.01 of that.
- **The mask shots go neutral.** `M_AgentMask` is unlit white at 1, so under `toon_day`'s EV100 of 14.54 it would show at 4e-5, black. Before the mask shots the volume goes neutral: exposure 2^0, grading off, outline off.
- **Normals under Substrate.** A post-process lookup of `PPI_WorldNormal` reads the first BSDF's Substrate GBuffer for formats 0 and 1 (`MaterialTemplate.ush`). AgentCheck sets `r.Substrate.ProjectGBufferFormat=0`.
- **Where the outline is drawn.** `M_AgentPostOutline` is drawn after tonemapping (`BL_SceneColorAfterTonemapping`), so its `Color` is display RGB, untouched by exposure and grading. The scene textures it samples are wired into the Custom node as inputs, so the shader binds them.
- **The gym's orthographic shots were Unlit.** `take_high_res_screenshot` locks the level viewport to the shot's camera. A viewport locked to an orthographic camera reports itself as orthographic (`FLevelEditorViewportClient::GetViewportType`: `LVT_OrthoFreelook`), and an orthographic viewport uses its orthographic view mode, Unlit by default (`SLevelViewport.cpp`).
  - Unlit turns the Lighting show flag off. Unreal then treats the view as a debug view (`IsAutoExposureDebugMode`) and sets the exposure compensation to 1, so the volume's bias does nothing. No light reaches the materials either.
  - The toon master still shaded, because it reads the view's main light itself. Gap list 5's sun preset (bias 0) therefore looked right: exposure 2^0 is what Unlit gives.
  - Under a rig, the hero came out white: 400 lux / pi at exposure 1 instead of 2^-7.
  - The gym now pilots its first camera, sets the view mode to Lit (the orthographic one, as the viewport is then orthographic), reads it back into `view_mode`, and ejects the pilot. `gym.applied` fails a run whose view mode is not Lit.
- **How it was found.** Five probes on 2026-12-07, each run alone in AgentCheck:
  - A lit cube and then the toon master (tinted grey), shot through a perspective camera, kept their colour from pi lux at bias 0 to 400 lux at bias -7 (123 and 122 of 255). The rim, the fill and the grading changed nothing.
  - Through the gym itself, a sun preset at 8 pi lux with bias -3 burnt out. A rig at pi lux with EV100 0 matched Blender within 0.019 in every view.
- **The outline's thresholds.** On a flat slope the Sobel gives `depthEdge = 8 x slope per texel x Width / depth`. In the gym's framing (0.53 cm a pixel, the hero about 224 cm away) a face at 45 degrees gives 0.028 at Width 1.5, so 0.02 would ink whole slanted faces.
  - A silhouette over another part (a step of about 20 cm) gives about 0.36.
  - The normal Sobel is about 4 x the normals' difference across a crease: a 20 degree crease gives 1.4 and a 90 degree one 5.7. The head's curvature gives about 0.54.
  - The rigs use a depth threshold of 0.1 and a normal threshold of 1.5.
- **The gym shows the animation alone.** Blender's gym renders the skinned mesh, with no cloth simulation and no springs. Unreal's shots now match that: skeletal meshes are shot with `bDisableClothSimulation` and `bDisablePostProcessBlueprint` (the springs' post-process Anim Blueprint from Task 158, which moved Lyra's skirt and hair tips out of Blender's silhouette).
  - The masters are built with the clothing usage. Without it, Unreal sets the usage when a material goes on a cloth character and recompiles, drawing the default material meanwhile.
  - In the old Unlit view that fallback drew light grey and cleared the mask threshold. That is how the strip had passed.

### Task 165 (G69): gameplay data assets, traversal queries, ability and vehicle stubs

Discovery (the Unreal 5.9 source, 2026-12-07). Python cannot define the runtime pieces, so they are C++ in the plugin, as the brief's file list says. Python drives and reads them in the check:

| Step | Python in 5.9 | How |
|---|---|---|
| Data assets for the two files | no | Python cannot define a class that saves as an asset and loads in a packaged game. `UAgentGameplayData` and `UAgentVehicleData` (`UDataAsset`) are in the runtime module. |
| Importing the files | no | Python cannot define a `UFactory`. `UAgentGameplayDataFactory` and `UAgentVehicleDataFactory` are in the editor module. Each takes a `.json` whose "format" is its own (`FactoryCanImport`), at `DefaultImportPriority + 1`, ahead of the engine's JSON factories. An `AssetImportTask` naming no factory picks them. |
| Traversal queries | no (game code) | Blueprint-callable statics in `UAgentTraversalLibrary`. Python calls them as `unreal.AgentTraversalLibrary.find_nearest_ledge` and so on. A `bool` return with an out parameter comes back as the struct, or None when nothing is in reach. |
| Abilities | no | `UGameplayAbility` subclasses in a new runtime module, `BlenderAgentAbilities`, which depends on GameplayAbilities. |
| A Chaos vehicle's setup | partly | Python can set `wheel_setups`, `mass`, `enable_center_of_mass_override` and `center_of_mass_override`, but not the wheels' radius and width (below). `UAgentVehicleData::ApplyTo` does it all in C++. |
| Reading it back | yes | `get_editor_property` on the component and the data assets. |

Findings:
- **Chaos simulates a wheel from its class default, not from the wheel object.** (Corrected after the G69 review. As first written, this finding had the wheel objects' size reaching the simulation. It does not.)
  - `FChaosWheelSetup` holds only the class, the bone and an offset.
  - When physics starts, Chaos builds the simulated vehicle first (`SetupVehicle`). Each simulated wheel points at its class default's setup (`WheelClass.GetDefaultObject()->GetPhysicsWheelConfig()`: 32 cm radius and 20 cm width unless the class says otherwise). Chaos then writes the drive (`EngineEnabled`, `TorqueRatio`) into that shared setup.
  - Only then does Chaos make the wheel objects (`CreateWheels`: `NewObject(WheelClass)`, then `Init`). A wheel object's own size never reaches the simulation by itself.
  - So `ApplyTo` records the sizes on the component (`UAgentVehicleWheelSizes`, asset user data) and makes each setup's class `UAgentVehicleWheel`.
  - Its `Init` takes its size from that record, by its bone. It then points the simulated wheel at a setup of its own: a copy of Chaos's (which keeps the drive) at that radius and width. It does this with `UChaosVehicleSimulation::InitializeWheel`, which Chaos's own `SetWheelClass` uses. Chaos has not yet handed the vehicle to the physics thread when it makes the wheels.
  - `SetWheelClass` would not do: it also points the suspension at a fresh setup, which loses the damping and resting force Chaos computed from the sprung masses. `SetWheelRadius` sets only the rolling radius; the suspension still reads the setup's.
  - The component keeps the simulation protected (`VehicleSimulationPT`, with no getter). The plugin reaches it through a pointer to the member, formed in a derived class.
  - `BlenderAgent.Vehicle.Apply` reads the simulated wheels in a game world, the only place Chaos makes vehicles.
  - A game's own subclass of `UAgentVehicleWheel` (for steering or brakes) is kept, and so is a setup's offset.
- **The centre of mass override is in the root body's frame.** Chaos applies `CenterOfMassOverride` as the local centre of mass of the body it moves: the root body of the skeletal mesh (`FindRootBodyIndex`, the first bone in bone order with a body). The file's centre of mass is in the mesh's component space, so `ApplyTo` moves it into that bone's rest frame. The frame is the bone's place and turn, not its scale (the Phase D review): Chaos moves bodies unscaled, and Unreal's import scales a Blender rig's root 100 times, so dividing by the bone's scale put a car's mass near its floor.
- **Chaos drives along +X.** A vehicle moves along its component's +X.
  - `vehicle.rig`'s default forward, Blender's -Y, is Unreal's +Y: such a car would drive sideways.
  - `ApplyTo` sets it up all the same and warns. The check's car is rigged facing +X.
- **5.9's JSON objects key on shared strings.** `FJsonObject::Values` maps `UE::TSharedString` (read with `ToView()`), not `FString`.
- **UHT names.** A class and a struct may not share an engine name: `UAgentVehicleWheel` and `FAgentVehicleWheel` clashed, so the wheel struct is `FAgentWheel`.
- **Abilities.**
  - `NonInstanced` is deprecated since 5.5, so the stubs are `InstancedPerActor`.
  - `UGameplayAbility::ActivateAbility` runs a Blueprint subclass's `ActivateAbility` event only if no C++ class overrides it. The stubs therefore hand over to it themselves, once a target is found, with `LastTarget` set.
- **Gap list 5 wrote no district gameplay export.** The gameplay check makes one: the district's middle block, as Task 162 builds it.

### Task 166: Phase D closed

- **Niagara draws nothing until its PSOs compile.** `UNiagaraComponent::CreateSceneProxy` returns no proxy while the system's pipeline states are still compiling (`r.PSOPrecache.ProxyCreationStrategy` 1, the default; the variable is read-only, set only at startup). Precaching starts when a component of the system first appears. So the first component spawned after a system is made can be invisible for a few slow frames. `fx_ue.Shots` therefore poses the system once at the start of its wait for shaders.
- **UBT can crash in UBA's trace.** One plugin build of the run segfaulted (exit code 139) in `libUbaHost.so` `Trace_TaskEnd`, on a .NET thread-pool worker. The build keeps UBA. Task 166 named `-NoUBA` (`BuildConfiguration.bAllowUBAExecutor`) to turn it off should the crash recur; in 5.9 that flag only turns detouring off (see Phase E's close).

### Phase E closed: the Unreal checks again

- **Screen-space AO darkens the toon master in the Lit view.** Task 164 put the gym in the Lit view mode. Without
  Lumen's screen-probe gather (AgentCheck sets no global illumination method), Unreal's indirect-lighting
  composite (`DiffuseIndirectComposite.usf`) computes `lerp(1, MaterialAO x SSAO, AmbientOcclusionStaticFraction)`
  and multiplies the whole scene colour by it, the base pass's emissive included. The toon master's colour is
  its emissive (its Substrate Toon BSDF's base, metallic and specular are black), so every crease went darker
  than Blender's TOON draws it: by up to a quarter in the three-quarter view, at the engine's default AO
  intensity of 0.5 and static fraction of 1. The Unlit view skips the composite. Unlit materials (`M_AgentMask`)
  fail its `IsValid` test and are untouched, so the mask shots never changed. With Lumen the composite leaves
  scene colour alone ("Lumen handles material AO internally").
  - `toon_default` now sets `ambient_occlusion_intensity` 0. The lookdev rigs keep the default; the README
    lists the limit.
- **How it was found.** `polish.gym` failed: 41 and 92 of Unreal's pixels worn against Blender's 107 and 251.
  The polished hero's inputs matched Task 154's passing run exactly (the mask's texels, the FBX, the texture).
  - Bisecting with the tools at older commits, copied into scratch by `git archive`: f5fabeb1's parent passed
    (61 and 235), f239ac8b failed.
  - Four probes on 2026-12-08 shot the same staged hero, front and three-quarter, alone: Unlit 63 and 211; Lit
    41 and 92; Lit with local exposure neutral 40 and 90; Lit with the AO off 71 and 193. Lit over Unlit, per
    pixel in linear light, ran from 0.73 to 1.0, darkest at creases; with the AO off it was 1.0 at the quartiles.
- **No flag keeps the Build Accelerator out of a 5.9 build.** UBT's dotnet segfaulted in UBA's trace code
  (`libUbaHost.so`, `Trace_TaskEnd`) a second time, in the polish re-run's plugin build. Task 166 named `-NoUBA`
  for that, but `ExecutorFactory.GetUBAExecutor` always returns the UBA executor and `-NoUBA`
  (`bAllowUBAExecutor` false) only turns detouring off: the build log still read "Using Unreal Build Accelerator
  local executor". `ue.build_plugins` instead runs a dry run or build whose UBT crashed (139, or -11) once more.
- **The editor can crash before startup.** perf.lyra's editor segfaulted (exit code 139) in
  `FLLMAllocator::Clear`, under `FLLMGlobals::ProcessCommandLineInner` in
  `FEngineLoop::PreInitPreStartupScreen`, before any script ran. The kit's editor in the same check started,
  and the re-run passed. The validator reports it as the step's failure.
