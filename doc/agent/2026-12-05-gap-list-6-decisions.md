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
