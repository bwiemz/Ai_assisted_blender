# Gap list 5: decisions made while building it

The plan is [2026-12-04-gap-list-5-plan.md](2026-12-04-gap-list-5-plan.md). Where it left a choice open, or turned out
wrong, the builder decided and recorded the decision with what it costs if wrong. Those are the rulings below, in
the order they were made, labelled by task or by a gap's review (G25–G46). The discovery steps (Tasks 88, 107, 111,
112) first record what Unreal Engine 5.9's Python can reach, below.

## Discovery: Unreal Engine 5.9 (`~/UE5.9-src`, 5.9.0-preview-1)

### Task 88: the Substrate Toon BSDF and the toon masters

- **The Substrate Toon BSDF's pins** (`MaterialEditingLibrary.get_material_expression_input_names` on a new
  `MaterialExpressionSubstrateToonBSDF`, matching its header): BaseColor, Metallic, Specular, Roughness, Normal,
  EmissiveColor, PatternUVs, Anisotropy, Tangent, ToonProfile. The node is marked Experimental.
- **The ToonProfile** reaches that pin through a `MaterialExpressionSubstrateToonProfileParameter` (`toon_profile`,
  `parameter_name`), as Wanderlight found; with no profile the BSDF uses the default one. `unreal.ToonProfileFactory`
  makes `ToonProfile` assets; their ramp curves (`DiffuseRamp`, `SpecularRamp`: `FRuntimeCurveLinearColor`) are not
  writable from Python, so ramp tints stay material parameters (`RampTint0`–`RampTint3`).
- **No Slab fallback was needed:** the node and its pins are the plan's.
- **Compiling:** `MaterialEditingLibrary.recompile_material` returns the compile errors in 5.9 (empty when it
  compiled), waits for the shader map, and raises without a renderer (`-nullrhi`): the masters are built with
  `-RenderOffscreen`.
- **Pins by name:** `connect_material_expressions` matches an input's script name, then its display name ("True" and
  "False" on a static switch); an empty name is the first input or output.
- **The main directional light in a shader:** `ResolvedView.DirectionalLightDirection` (toward the light) and
  `ResolvedView.DirectionalLightColor` (= transmittance × colour × intensity / π) come from the scene's first movable
  or stationary directional light (`Scene->SimpleDirectionalLight`), black without one. Unreal's axes mirror Blender's
  (y negated), so the character's left is `cross(forward, up)` there.
- **Overlay materials:** a static mesh has one per material slot (`static_materials[i].overlay_material_interface`), a
  skeletal mesh one for the mesh (`set_overlay_material`).
- **UV channels and lightmaps:** the FBX import keeps the exported UV maps in order (UVMap 0, FaceMask 1) and, on a
  first import, puts the generated lightmap UV in a new channel after them (2), so `FaceMaskUV` survives. A re-import
  over an existing mesh keeps that mesh's lightmap channel (`InterchangeStaticMeshFactory.cpp` sets
  `DstLightmapIndex` and `LightMapCoordinateIndex` only when `!bIsAReimport`): a re-export with more UV channels had
  its face mask overwritten by lightmap UVs (Phase B's validation). The generated import script therefore sets both,
  on every LOD, to `get_num_uv_channels` (the source mesh description's count, which never holds the generated
  channel). Lightmass reads only UV channels 0–3, and Unreal clamps a mesh's lightmap channel to 3
  (`UStaticMesh::EnforceLightmapRestrictions`). A mesh that already uses 4 channels (a toon hair's alpha is on 3)
  therefore gets no lightmap UVs and a warning: light it as movable. Half-float textures
  (`TC_HALF_FLOAT`) always build as R16F, one channel (`Texture.cpp`), so a shader reads their red channel: read as
  `.rgb` they give (v, 0, 0).
- **Screenshots:** `unreal.AutomationLibrary.take_high_res_screenshot(w, h, file, camera)` works in an offscreen editor
  (`-RenderOffscreen`) when called from a Slate post-tick callback. No Python hook waits for shader compiles, so the
  check takes two shots 30 s apart and compares them.
- **Headless runs:** the full editor (`UnrealEditor`, not `-Cmd`) with `-ExecutePythonScript=<absolute path>
  -RenderOffscreen -unattended -nosplash -nopause -stdout -FullStdOutLogOutput -log -NoZenAutoLaunch=127.0.0.1:8559`;
  the script quits the editor itself (`unreal.SystemLibrary.quit_editor()`). 5.9's `-ExecutePythonScript` runner (`EditorPythonExecuter.cpp`, UE59_COMPAT) quits the editor on the
  tick after the script returns, with exit code 1 when it raised; a script that works on later ticks keeps it open
  with `unreal.EditorPythonScripting.set_keep_python_script_alive(True)`. A new project's first run built the masters
  in 358 s (global shaders; the own Zen cache was warm from Wanderlight), later runs in 16 s; the import with its
  screenshots takes 136 s (a 90 s wait and a 30 s gap).

### Task 107: physics assets

Read from the 5.9 source. 5.9's Python wraps a property only when it is `BlueprintVisible` (or carries Python
metadata), and `get_editor_property`/`set_editor_property` reach `Edit` ones; it wraps a struct only when it is
`BlueprintType` or has such a property (`PyGenUtil.cpp`: `IsScriptExposedProperty`, `ShouldExportStruct`).

- **Not reachable: the bodies.** `UPhysicsAsset::SkeletalBodySetups` and `ConstraintSetup` are `UPROPERTY(instanced)`
  with neither flag. A body's shapes, `UBodySetup::AggGeom`, are `EditAnywhere`, but `FKAggregateGeom`,
  `FKSphylElem` and `FKBoxElem` are plain `USTRUCT()`s with no Blueprint-visible field, so Python cannot hold them.
  `UPhysicsAssetFactory` has no `UFUNCTION`; its `CreatePhysicsAssetFromMesh` is C++ only. Python can therefore
  neither add, remove nor shape a body.
- **Reachable.** `SkeletalMeshEditorSubsystem.create_physics_asset(mesh, set_to_mesh, lod)` makes UE's own physics
  asset, as the FBX import's `create_physics_asset` does. On an existing constraint,
  `PhysicsAsset.get_constraint_by_bone_names(child, parent)` and `ConstraintInstanceBlueprintLibrary.set_angular_limits`
  set symmetric swing and twist limits. `BodyInstance.mass_in_kg_override` is `BlueprintReadOnly`.
- **What the import script does:** the brief's fallback. The import makes UE's own physics asset, and the script logs
  that `<name>.physics.json` was not applied. The JSON stays the contract, for a C++ or editor-utility importer.

### Task 109: building and running code against the shared engine

- **The engine is shared, and its build products follow the last project built.** Other projects build
  their editor targets against `~/UE5.9-src` (ResonantHorizon's, without `-NoEngineChanges`), so the engine's
  intermediates (unity files, link response files) match their environment. Building with `-NoEngineChanges`
  leaves engine files out of the adaptive unity working set (5.9's patch), regroups engine modules' unity files,
  and would remake them: UBT rewrote `.rsp` and unity files of Engine, RHI, HairStrandsCore and MeshBuilder
  before compiling anything. Without it, the plugin's 6 actions are the only outdated ones.
- **Every Unreal process runs in an overlay of the engine.** `tools/agent/unreal/ue.py` runs UBT and the editor
  under `bwrap --overlay-src <engine> --tmp-overlay <engine>`: they see a writable engine, their writes go to a
  throwaway tmpfs, and the engine folder is never written (0 changed files after a build, the springs tests and
  the toon check). A dry run (`-WriteOutdatedActions`) refuses a build that would make or remake any engine file.
- **What the editor writes in its engine when left alone:** for a project with code, UBT target queries
  (`Engine/Programs/UnrealBuildTool/Log_QueryTargets.*`, `Trace.uba`), whose log rotation deletes older backups;
  for `Automation RunTests`, the bytecode of every engine plugin's Python test module it imports to list the
  tests; and `Engine/Saved/Config/LinuxEditor/EditorSettings.ini`. The first unsandboxed springs runs did all
  three (115 new files, one rewritten, one old trace backup deleted).
- **The C++ solver matches Blender's** to 0.00001 cm after 120 steps, without and with a collider
  (`BlenderAgent.Springs.Settle`, `.Collide`).

### Task 111: montages and their sections

Read from the 5.9 source.

- **Python can make a montage but not lay it out.** `AnimMontageFactory` makes one from a sequence, and
  `AnimMontage.get_num_sections`, `get_section_name` and `get_play_length` read it. But `UAnimMontage::CompositeSections`
  is `UPROPERTY()` with no Blueprint flag, `SlotAnimTracks` is `BlueprintReadOnly`, and no `UFUNCTION` adds, times or
  links a section, so Python cannot give a montage a section per move. Section times and links cannot be read back
  from Python either.
- **What the import script does:** `AgentMontageLibrary.SetSections`, a `UFUNCTION` in the BlenderAgentRuntime
  plugin's editor module, lays the montage out: a slot segment and a section per move, each section leading on to
  none. The plugin's automation test `BlenderAgent.Montage.Sections` checks the times and links. Without the plugin
  the script makes no montage and says the plugin is needed, as it does for springs.
- **Checked in 5.9:** `AM_Fighter` has sections `Slash_H` and `Slash_V`, segments at 0 and 0.8667 s, and is as long as
  both slashes.

### Task 112: Level Sequences

Read from the 5.9 source, then checked by `validate_gap5_ue.py --only cinematic`.

- **Headless means the sequence's own calls.** `LevelSequenceEditorSubsystem.add_spawnable_from_class` and
  `create_camera` work on the sequence open in Sequencer, and a headless editor has none.
  `MovieSceneSequenceExtensions.add_spawnable_from_class` (deprecated in 5.5) calls the sequence's `CreateSpawnable`
  directly, which makes a spawnable actor binding and its spawn track; the script uses it.
- **A spawnable's template is a property copy.** 5.9 makes the template of a spawnable actor binding by creating an
  actor of the class and copying its properties into a second one (`MakeSpawnableTemplateFromInstance`). Pointers
  that are not properties are left naming the first actor's components: `CineCameraActor.get_cine_camera_component()`
  returns None on the template. The script reads the camera through the `camera_component` property.
- **Plugins.** The scripting calls live in the SequencerScripting plugin, which LevelSequenceEditor (enabled by
  default) depends on. A stock project needs nothing more.
- **What the script keys.** Cameras and characters are keyed from the sequence file, not imported from the camera
  FBX (`SequencerTools.import_level_sequence_fbx` would apply its own axis conversion; every number in the file has
  gone through `export.to_engine`). Transform channels are named `Location.X/Y/Z`, `Rotation.X` (roll), `.Y` (pitch)
  and `.Z` (yaw). `add_key(FrameNumber, value)` keys at display-rate frames, and the rotation is
  `MathLibrary.make_rot_from_xz(forward, up)`, unwrapped from key to key. A camera cut shows its camera through
  `MovieSceneCameraCutSection.set_camera_binding_id(sequence.get_binding_id(binding))`. A character's clip is
  `MovieSceneSkeletalAnimationSection.params.animation`.
- **Checked in 5.9** (`--only cinematic`): `LS_Walkby` at 30 fps, playback 1 to 50, three CineCameraActors at their
  focal lengths and filmback, keyed at the file's frames to 0.001 cm and 0.0001 in forward and up; the walker a
  SkeletalMeshActor of `SK_Walker`, placed and turned as in Blender, playing `A_Walk` over frames 1 to 49; a camera
  cut per shot; a second run left three cameras and one actor. The check takes 8 s in the editor, and the engine
  folder is not written.

## Rulings

The ledger (`.superpowers/sdd/2026-12-04-gap-list-5-plan/progress.md`) holds the rulings as they are made; they are
copied here when the plan closes (Task 122).
