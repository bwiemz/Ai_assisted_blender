# BlenderAgent, gap list 5: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give an AI what it still lacks in BlenderAgent to make AAA anime game characters and environments, of the kind in Wuthering Waves, Silver Palace and Ananta. First it must see and judge the anime look, then build characters, then environments, then the engine-facing rest.

**Architecture:** The same layers as the earlier plans ([gap list 1](2026-12-01-blender-agent-plan.md), [2](2026-12-02-gap-list-2-plan.md), [3](2026-12-02-gap-list-3-plan.md), [4](2026-12-03-gap-list-4-plan.md)).
- **One C++ change (Task 84).** `_agent.raster_view` writes a visibility buffer: per pixel, the triangle, its barycentric weights and the object. All toon shading is then numpy on that buffer: deterministic, headless, with no GPU.
- **New Python modules in `agent`,** listed in `agent.SUBMODULES`:
  - `toon`, `style`, `eyes`, `expressions`, `kit`, `building`, `city`, `dressing`, `decals`;
  - `cinematic`, `variants`, `gameplay`, `vehicle`, `library`, `rocks`, `water`;
  - plus submodules `garment.details`, `motion.combat`, `rig.physics`, `export.hlod`, `export.impostor` and `export.layout`.
- **The Unreal side.** It lives in `tools/agent/unreal/`:
  - a headless UE 5.9 runner;
  - master materials;
  - one C++ runtime plugin, for spring bones;
  - a round-trip check.

  It is run against a scratch project outside the repo, never Wanderlight's.

**Tech Stack:**
- Blender 5.3.0 Python API: bmesh, `mathutils.bvhtree`, drivers, geometry nodes, shader node groups, Cycles bakes, asset catalogs, and `bpy.data.libraries.write`.
- `_agent` (C++, Task 84 only).
- Python 3.13 with the bundled numpy, OpenImageIO, MaterialX, `pxr` and `opentimelineio`. There is no scipy. unittest.
- Unreal Engine 5.9 from source at `~/UE5.9-src` (`UnrealEditor-Cmd`), with editor Python, Substrate and one C++ plugin.

**Spec:** the gap list Brandon asked for on 2026-12-04 ("give me a list of gaps … to make aaa grade characters and environments like … wuthering waves, silver palace, anata"). He then said "go ahead and plan these in the order you recommended as gap list 5". The order is 1–3, 8, 4–7, 13–16, then the rest in list order.

- **Seeing and judging the look:**
  1. A toon preview in Blender. ILM, face SDF, outline width and outline normals are authored, but nothing renders them.
  2. An engine toon material. The UE import makes a material instance from BaseColor, Normal and ORM only.
  3. Art-direction QA: palette, value structure, line weight, proportions, and a style guide as data.
- **Characters:**
  - 4: anime eyes and expression textures, and brows drawn over hair.
  - 5: stylized face shapes, and corrective shapes keyed to the view angle.
  - 6: hair shading data: angel-ring UVs and texture, hair shadow on the face, tip alpha.
  - 7: outfit detail generators: pleats, frills, bows, belts, buttons, lace.
  - 8: character LODs that keep their shape keys. `export/lod.py` drops them today.
  - 9: engine physics: ragdoll bodies, cloth masks, and spring bones the engine runs.
  - 10: combat animation: move timing, events, root motion, smears, trails, held "on twos" timing, combos.
  - 11: cutscenes: cameras, shots, a timeline, dialogue.
  - 12: crowd variants on a shared skeleton, crowd LODs, vertex-animated crowds.
- **Environments:**
  - 13: modular kits.
  - 14: facades and buildings from rules, Victorian and modern, with interiors.
  - 15: city layout: roads, blocks, lots, road meshes on terrain, street furniture, bridges, rail lines.
  - 16: set dressing by context, decals, and blend masks painted in vertex colour.
  - 17: large worlds: lightmap UVs, HLOD proxies, impostors, a placement export.
  - 18: stylized nature. A correction found while planning: `foliage.build_tree(crown_normals=True)` already bends leaf normals to the crown ellipsoid, so soft canopies exist. What's left is painted leaf textures, faceted rocks and cliffs, and water flow maps with shoreline masks.
  - 19: gameplay metadata: ledges, climbable surfaces, grapple and swing points, vaults, tags.
  - 20: vehicles: rig, wheel detection, the vehicle's numbers.
- **Pipeline:**
  - 21: an asset library: catalogs, tags, local search.
  - 22: an engine round-trip: import into UE and read back what the engine has.

Out of scope:
- Generating concept art or textures with networked models. Toolkit code makes no network calls.
- Engine gameplay code beyond the one spring-bone runtime node (Task 109). The gameplay and vehicle JSON are contracts for game code.
- Unity and Godot material setups. Only the toon contract JSON is engine-neutral.

## Global Constraints

- Everything in the earlier plans' Global Constraints still holds, except the branch. Work in worktree W (`~/BlenderAgent/blender/.claude/worktrees/agent`, which `~/BlenderAgent/build` compiles) on branch `feat/gap-list-5`, made from local `main` at 218a928e.
- **Never write to:**
  - the stock install, its config, `~/.local/bin/blender` or the `blender` MCP entry;
  - Wanderlight or ResonantHorizon: read their assets from scratch copies only;
  - `~/UE5.9-src`: only run its binaries.
- **Never bind 9876 or 9877 in tests.** A BlenderAgent window Brandon has open on 9877 is never touched.
- **Code rules:**
  - Python is typed, clean under ruff and basedpyright, and depends on nothing Blender does not bundle.
  - Every public function has a docstring. Dict results use `@returns`, directly on the function.
  - Results are deterministic, with `seed` where randomness is involved.
  - Wrong input raises `TypeError` or `ValueError` naming the input. MCP callers send any JSON type. Numbers go through `agent._numbers` (`number`, `whole`, `finite`, `as_float`); a 10**400 inside a list is refused like a lone one.
  - A failed call leaves the scene as it was: run it in a `checkpoint.transaction()`, or create nothing until every input has been checked.
- **Additive changes only.** No existing function, parameter or result key is removed or renamed.
- **No network calls** in toolkit code.
- **Image arrays** keep the toolkit's convention, bottom row first. Functions that take images from outside take an explicit `origin`.
- **Transforms:** lengths are world units, converted by the object's scale. Rotated, scaled and parented objects are honoured.
- **Engine axes and units.** Every JSON written for an engine goes through the axis and unit conversion `export.engines` already uses (`_to_engine`). UE: centimetres, Z up, left-handed. No module does its own conversion.
- **Unreal Engine:**
  - It runs headless from `~/UE5.9-src/Engine/Binaries/Linux/UnrealEditor-Cmd` with absolute script paths.
  - The scratch project is `~/BlenderAgent/ue/AgentCheck/AgentCheck.uproject`, made by Task 88 and never committed.
  - UE runs alone: never next to the test suite, a validation or another UE process. It needs 10–20 GB of RAM.
  - The first start compiles global shaders, about 9 minutes.
- **Commits** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. This is the fork; upstream submissions carry no AI trailer.

## Review Focus

1. **Objects no generator expected.** Checked by:
   - Task 86, `test_toon_view_defaults`: no UVs, several UV maps, no material, an empty mesh, a non-mesh object.
   - Task 85, `test_setup_without_outline_attribute`: the outline normals are missing.

   `toon.setup`, the TOON view and `style.check` use defaults or refuse with a named error, never a traceback from inside numpy.
2. **Heads that are not the template.** `eyes.build`, `add_anime_shapes` and `add_view_correctives` need `obj["agent_landmarks"]` and the template's vertex groups. A sculpt without them raises `ValueError` naming `agent_landmarks`. Existing shape keys and their drivers survive. Tests: Task 92 `test_eyes_need_landmarks`; Task 94 `test_existing_keys_kept`.
3. **Transformed and parented objects.** Kits, dressing, decals, gameplay tags and vehicles work in world space. Tests:
   - Task 100, `test_check_rotated_piece`;
   - Task 105, `test_candidates_on_scaled_room`;
   - Task 106, `test_decal_on_rotated_target`;
   - Task 118, `test_ledges_on_parented_building`;
   - Task 119, `test_rig_rotated_car`.
4. **Generators re-run and failing midway.** A second call never overwrites an object of the same name: names get `.001` the Blender way. A call that fails after creating data leaves nothing behind. Tests: Task 98 `test_failed_detail_leaves_nothing`; Task 101 `test_facade_twice`; Task 104 `test_failed_roads_leave_nothing`.
5. **Scale.** Each of these finishes inside a budget, measured in its test on this machine:
   - a 2 km × 2 km city (`road_network` + `blocks` + `lots`): under 10 s;
   - 10,000 dressing candidates: under 5 s;
   - a 300k-triangle character's `make_lods` with 52 shape keys: under 60 s.

   Tests: Task 103 `test_city_scale`; Task 105 `test_many_candidates`; Task 91 `test_lod_keys_scale`.

---

# Phase A: Seeing and judging the anime look

## G25: Toon look-dev

### Task 84: A visibility buffer from the rasterizer

**Files:**
- Modify `source/blender/python/agent/agent_raster_view.cc`: `raster_view` gains three optional writable buffers.
- Modify `scripts/modules/agent/snapshot.py`: add `gbuffer` and `GBuffer`.
- Test: `tests/python/agent/test_snapshot.py`.

**Interfaces:**
- `_agent.raster_view(..., tri_buffer=None, bary_buffer=None, object_buffer=None)`:
  - `tri_buffer`: int32, w·h, the corner-triangle (`mesh.loop_triangles`) index, −1 where empty.
  - `bary_buffer`: float32, w·h·2, the weights of the triangle's 2nd and 3rd corners; the 1st is 1 − u − v.
  - `object_buffer`: int32, w·h, the call's `id_seed`, −1 where empty.

  They are written exactly where the colour and depth are (same depth test), rows bottom first. Without them, behaviour and colour are bit-identical to today.
- `snapshot.gbuffer(objects, view: str = "front", *, size: int = 384, light: Sequence[float] | None = None) -> GBuffer` is the same framing as `view_pixels`, with no scene changes.
- `GBuffer` is a frozen dataclass:
  - fields: `tri`, `bary`, `object`, `depth`, all (H, W); `names: list[str]`; `view_matrix` and `projection`, 4×4;
  - `corner_values(index: int, values: np.ndarray) -> np.ndarray`, for (C, k) per-corner arrays such as UVs, custom normals and colours;
  - `point_values(index, values)` and `face_values(index, values)`;
  - `world_positions() -> (H, W, 3)`;
  - `mask(index) -> (H, W) bool`.

  The evaluated meshes' triangle tables are kept inside, so interpolation needs no scene access.

- [ ] Tests:
  - `test_gbuffer_plane`: a 1 m plane facing −Y at 64 px.
    - `tri` ≥ 0 exactly where CLAY's alpha is set.
    - `corner_values` of `UVMap` gives u rising left to right, within 1/64 of the pixel's x share.
    - `world_positions` lies on the plane within 1e-5.
  - `test_gbuffer_two_objects`: overlapping cubes. `object` names the nearer one, and `depth` equals DEPTH mode's buffer.
  - `test_colour_unchanged_with_buffers`: CLAY pixels with and without the buffers are byte-equal.
- [ ] Build (`tools/agent/build.sh`), run, commit.

### Task 85: `agent.toon`: settings, EEVEE material, outline shell

**Files:**
- Create `scripts/modules/agent/toon.py`.
- Test: `tests/python/agent/test_toon.py`.

**Interfaces:**
- `ToonSettings` is a frozen dataclass, JSON-able with `to_dict` and `from_dict`. Fields:
  - **Textures:** `base_color: str | tuple[float, float, float, float]` (image name or linear RGBA); `ilm: str | None` (the `ANIME_LIGHTMAP` packing: R specular mask, G shadow threshold, B metallic, A ramp id); `sdf: str | None`; `uv_map: str | None`.
  - **Face shadow:** `face_group: str | None`; `forward=(0, -1, 0)`; `up=(0, 0, 1)`.
  - **Shading:** `shadow_tint=(0.62, 0.56, 0.72, 1.0)`; `shadow_softness=0.02`; `specular_size=0.08`; `rim=0.0`; `ramp_tints: tuple[RGBA, ...] = ()`, up to 4, picked by the ramp id.
  - **Outline:** `outline_width=0.002` m; `outline_color=(0.12, 0.09, 0.1, 1.0)`; `outline_attribute="OutlineNormal"`.
  - **Later gaps:** `highlight: str | None = None`, `highlight_uv: str = "HighlightUV"`, `alpha_attribute: str | None = None` (G31); `hair_shadow: str | None = None` (Task 97); `draw_over: bool = False` (Task 93).
- `toon.setup(obj, settings: ToonSettings | Mapping | None = None, **overrides) -> ToonSettings`.
  - **Base colour default:** the first material's Principled Base Color image, else its colour.
  - **Stores:** the settings as JSON in `obj["agent_toon"]`, and the original material per slot in `obj["agent_toon_original"]`.
  - **Material:** each slot gets `AgentToon_<obj>`, built around one shared node group `AgentToon` (Shader to RGB, threshold, tints, specular, SDF branch).
  - **Outline:** a geometry-nodes modifier `AgentOutline` builds an inverted hull. Points move along the object-space outline normal × `outline_width` × the attribute's alpha (default 1); faces are flipped; material `AgentOutline` uses emission `outline_color` and backface culling.
  - **Without the outline attribute:** it uses smoothed point normals, and the returned settings record `outline_attribute=None`.
- `toon.light(direction=(0.4, -0.6, 0.7), *, name="AgentToonLight") -> bpy.types.Object` is a sun. Drivers on the `AgentToon` group's light-vector input read the sun's matrix, so every toon material follows one light.
- `toon.remove(obj) -> None` restores the original materials and removes the modifier and the property.
- `toon.settings_of(obj) -> ToonSettings | None`.

- [ ] Tests:
  - `test_setup_and_remove`: a UV sphere with a Principled image material.
    - After setup: node group `AgentToon`, modifier `AgentOutline`, and `settings_of` equals the given settings.
    - After remove: the original material is back and no modifier or property is left.
  - `test_outline_shell`:
    - the evaluated mesh has 2× the faces;
    - the shell's points sit `outline_width` × alpha from the source, within 1e-5, with alpha painted 0.5 on half the points (`normals.paint_attribute`);
    - the shell's normals point inward.
  - `test_setup_without_outline_attribute` (Review Focus 1): the shell still builds, and `outline_attribute` is None in the result.
  - `test_light_drives_all`: two toon objects, and moving the sun changes both groups' light input (drivers evaluated).
  - `test_bad_settings`:
    - `outline_width=-1` raises ValueError naming it;
    - `ramp_tints` with 5 entries raises ValueError;
    - an unknown `ilm` image raises ValueError naming `ilm`.
- [ ] Implement, run, commit.

### Task 86: The TOON view and light sweeps

**Files:**
- Modify `scripts/modules/agent/snapshot.py`:
  - `MODES` gains `"TOON"`;
  - `view_pixels`, `multiview`, `poses` and `expressions` gain `light: Sequence[float] | None = None`, used by TOON only.
- Modify `scripts/modules/agent/toon.py`: add `shade`, `light_sweep` and `render_eevee`.
- Test: `tests/python/agent/test_toon.py`.

**Interfaces:**
- `toon.shade(gbuffer: GBuffer, *, light=(0.4, -0.6, 0.7)) -> np.ndarray` returns (H, W, 4) uint8. It shades each object from its `settings_of`, or from the defaults.
  - **Lit:** `smoothstep(t − s, t + s, 0.5·N·L + 0.5)`, where N is the interpolated corner normal (custom normals respected), t is the ILM G channel (default 0.5) and s is `shadow_softness`.
  - **Face group triangles:** lit comes from the SDF instead. The light's angle in the head's forward/right plane is compared with the SDF value at the UV, mirrored in u when the light is on the left.
  - **Colour:** base × (lit ? ramp tint : `shadow_tint` × ramp tint), plus specular (ILM R × [N·H > 1 − `specular_size`]).
  - **Outline:** pixels where the object id, depth (relative jump > 2 %) or normal (angle > 60°) changes, widened to `max(1, round(outline_width / pixel_size))` px in `outline_color`.
- `mode="TOON"` in `view_pixels` and `multiview` is `gbuffer` plus `shade`.
- `toon.light_sweep(objects, *, azimuths=(-90, -45, 0, 45, 90), elevation=30.0, view="front", size=256, filepath=None) -> dict` returns a labelled sheet (`snapshot.sheet`), one panel per light. It is how an AI checks a face SDF.
- `toon.render_eevee(objects, *, view="front", size=512, light=None, filepath=None) -> np.ndarray | None` renders the toon materials with EEVEE through a temporary camera, scene and view layer. It returns None when no GPU context can be made; the docstring says so.

- [ ] Tests:
  - `test_toon_sphere_two_tones`: a sphere lit from the left (−X).
    - Over 90 % of lit pixels lie in the left half.
    - Interior pixels use at most 3 colours: lit, shadow, specular.
    - Every silhouette border pixel is `outline_color`.
  - `test_toon_face_sdf`: `retopo.anime_head`, with `face_sdf.bake` and `toon.setup(face_group="face")`.
    - At azimuth +45° the lit share of the face is ≥ 0.6 on the light's side.
    - The shadow is at most 2 connected components on the face (no speckle).
  - `test_toon_view_defaults` (Review Focus 1): objects with no UVs, two UV maps, no material, an empty mesh, and an empty object. Each renders or is skipped as `view_pixels` skips today, with no exception.
  - `test_light_sweep_sheet`: 5 panels with labels.
  - `test_render_eevee`: when not None, the image's left half is brighter than its right for a light from the left. Skipped with a message when None.
- [ ] Implement, run, commit. Then review G25 (Tasks 84–86) and fix.

## G26: The engine toon material (UE 5.9)

### Task 87: The toon contract and its export

**Files:**
- Modify `scripts/modules/agent/toon.py`: add `contract`.
- Modify `scripts/modules/agent/export/engines.py`: `export_asset(..., toon: bool = False)`.
- Modify `scripts/modules/agent/export/_unreal.py`: add the toon branch.
- Test: `tests/python/agent/test_export_toon.py`.

**Interfaces:**
- `toon.contract(obj, *, target="UE5") -> dict` is `{"schema": "agent_toon/1", "textures": {...}, "scalars": {...}, "vectors": {...}, "flags": {...}}`.
  - **Textures:** `BaseColor`, `ILM`, `SDF`, `Highlight`, `HairShadow` and `ExpressionAtlas` when set. Each is `{"file", "srgb"}`; only BaseColor is sRGB.
  - **Scalars:** `ShadowSoftness`, `SpecularSize`, `Rim`, `OutlineWidth` (in engine units).
  - **Vectors:** `ShadowTint`, `OutlineColor`, `RampTint0..3`, and `FaceForward`/`FaceUp` in engine axes.
  - **Flags:** `FaceSDF`, `DrawOverHair`, `OutlineFromVertexColor`.

  Later gaps add keys; none is ever renamed.
- `export_asset(..., toon=True)`:
  - needs `textures` with the `UE_ANIME` set (`BC`, `N`, `ORM`, `ILM`, `SDF`) and objects with `agent_toon` settings;
  - bakes the outline normals into vertex colour (`normals.smooth_normals_to_attribute(for_unreal=True)`) on the export copy;
  - writes `<name>.toon.json` and lists it under the manifest's `"toon"`.
- The Unreal script gains `TOON_MATERIAL = "/Game/BlenderAgent/M_AgentToon"` and `OUTLINE_MATERIAL = "/Game/BlenderAgent/M_AgentOutline"`. With a toon file present:
  - it makes `MI_<name>` parented to `TOON_MATERIAL` and sets every contract parameter by name;
  - it makes `MI_<name>_Outline` from `OUTLINE_MATERIAL`, with `OutlineWidth` and `OutlineColor`, set as the mesh asset's overlay material.

  A missing master logs a warning and keeps today's PBR instance.
- `verify` reports `"toon": {"present": bool, "missing_textures": [...]}`.

- [ ] Tests:
  - `test_contract_keys`: from a `toon.setup` with ILM and SDF, exactly the expected keys, sRGB only on BaseColor, and FaceForward in UE axes.
  - `test_export_writes_toon_json`: the manifest lists it, and `verify` finds no missing textures.
  - `test_unreal_script_toon_branch`: the generated script compiles (`compile()`) and names every contract parameter.
  - `test_toon_requires_settings`: `toon=True` on an object without settings raises ValueError naming the object.
- [ ] Implement, run, commit.

### Task 88: UE master materials and the headless runner

**Files:**
- Create `tools/agent/unreal/ue.py`:
  - `find_editor() -> Path` (`BLENDER_AGENT_UE_ROOT`, default `~/UE5.9-src`);
  - `make_project(path: Path) -> Path` (a blank, content-only `.uproject`, Substrate on, and `/Game/BlenderAgent`);
  - `run_script(project: Path, script: Path, *, args: Mapping[str, str] = {}, render: bool = False, timeout: float = 3600) -> UERun`.
- Create `tools/agent/unreal/build_toon_master.py`, run inside UE.
- Create `tools/agent/validate_gap5_ue.py`.
- Create `tools/agent/unreal/test_ue_runner.py`: a Blender-free unittest of argument building and log parsing.

**Interfaces:**
- `UERun(returncode: int, log: Path, errors: list[str], warnings: list[str], seconds: float)`.
  - Errors are the log lines matching `Error:` or `LogPython: Error`.
  - `run_script` passes `-ExecutePythonScript=<abs> -unattended -nosplash -nopause -stdout`, adding `-RenderOffscreen` when `render=True`, else `-nullrhi`.
  - Arguments reach the script through the environment as `AGENT_UE_ARG_<KEY>`.
- `build_toon_master.py` makes `/Game/BlenderAgent/M_AgentToon` and `/Game/BlenderAgent/M_AgentOutline`.
  - **M_AgentToon:** a Substrate Toon BSDF fed by Custom HLSL nodes that apply the ILM threshold and the SDF face shadow the same way as `toon.shade`. Every contract parameter appears by name. The ToonProfile is a default `unreal.ToonProfileFactory` asset; ramp curves need C++ (Wanderlight's notes), so tints come from parameters.
  - **M_AgentOutline:** a masked overlay. World-position offset moves along the vertex-colour normal (decoded the way `for_unreal` encodes it) × `OutlineWidth`, and the opacity mask is `TwoSidedSign < 0`, so only back faces show.
  - **First step:** list the Substrate Toon BSDF node's pins in 5.9 (`dir()` and `get_editor_property` on a new `MaterialExpressionSubstrateToonBSDF`) and record them in the decisions doc.
  - **Fallback:** if the node or its pins differ from the plan, the master uses a Substrate Slab with toon shading through Custom HLSL. Record that as a ruling.

- [ ] Tests:
  - `test_ue_runner` (unit, no UE): the command line for render on and off, and errors parsed from a fixture log.
  - `validate_gap5_ue.py --only toon` (UE, run alone):
    - `make_project`, then `build_toon_master` exits 0 and both materials compile with no errors in the log;
    - the Task 87 export of a toon `anime_head` imports with `MI_<name>` holding every contract parameter (read back with `get_material_instance_*_parameter_value`) and the overlay set.
    - With `render=True` working: a `HighResShot` of the head lit from the left is brighter on the left. Otherwise this is recorded as "no offscreen device".
- [ ] Implement, run, commit. Then review G26 (Tasks 87–88) and fix.

## G27: Art-direction QA

### Task 89: Style guides as data, and checks against them

**Files:**
- Create `scripts/modules/agent/style.py`.
- Test: `tests/python/agent/test_style.py`.

**Interfaces:**
- `ClassRules`, a frozen dataclass; each range is `(min, max)`, and None means not checked:
  - `triangles`;
  - `texel_density` (px/m);
  - `outline_width` (m);
  - `value_shares`: target light, mid and dark shares of the TOON view's luminance (bands split at 0.33 and 0.66), each ± `value_tolerance=0.1`;
  - `heads_tall`;
  - `eye_height_ratio`: eye height over face height (from landmarks).
- `Guide`, a frozen dataclass:
  - `name: str`;
  - `palette: tuple[RGB, ...]` (sRGB 0..1);
  - `palette_tolerance: float = 12.0` (CIE76 ΔE in Lab, D65);
  - `palette_share: float = 0.85`;
  - `classes: Mapping[str, ClassRules]`.
- `style.load(path) -> Guide`; `style.save(guide, path) -> None`. Unknown keys raise ValueError naming them.
- `style.palette_from_images(images: Sequence[str | np.ndarray], k: int = 8, *, origin: str | None = None, seed: int = 0) -> list[RGB]` runs k-means++ in Lab on opaque pixels, sorted by share.
- `style.check(objects, guide: Guide, asset_class: str, *, views=("front", "right"), size=256) -> dict` returns `{"passed": bool, "checks": [{"name", "passed", "value", "expected", "detail"}]}`, with checks named `triangles`, `texel_density`, `palette`, `value_shares`, `outline_width`, `heads_tall` and `eye_height_ratio`.
  - **palette:** the share of the TOON view's opaque, non-outline pixels within tolerance of the nearest palette colour.
  - **heads_tall:** height over the head's height, measured on `characterize`'s head bone when there is an armature, else on the `face` vertex group's bounding box.
  - **eye_height_ratio:** skipped (`passed: None`) when there are no landmarks.

- [ ] Tests:
  - `test_palette_from_images`: a synthetic 4-colour image gives those 4 colours, within ΔE 1, in share order.
  - `test_check_triangles_and_palette`:
    - a 12-triangle cube against class triangles (100, 5000) fails `triangles`;
    - painted in palette colours, it passes `palette`;
    - one face recoloured off-palette (30 % of the pixels) fails it.
  - `test_guide_round_trip_and_errors`: JSON round-trip; `{"classes": {"prop": {"triangle": ...}}}` raises ValueError naming `triangle`.
  - `test_heads_tall`: a mannequin-proportioned rig gives a value within 0.2 of 7.5.
- [ ] Implement, run, commit.

### Task 90: Comparing with concept art, and the MCP tools

**Files:**
- Modify `scripts/modules/agent/style.py`: add `compare`.
- Modify `tools/agent/mcp_server/blmcp/tools/`: add the tools `agent_toon_snapshot` and `agent_style_check` (style of the existing `agent_reference_match`).
- Modify `tools/agent/mcp_smoke.py`.
- Test: `tests/python/agent/test_style.py`.

**Interfaces:**
- `style.compare(objects, concept: str | np.ndarray, *, view="front", origin: str | None = None, size=512, light=None) -> dict` returns `{"palette", "values", "proportions", "line_weight", "overall"}`, each 0..1, plus `"detail"`.
  - **Figure cut:** the concept figure is cut by alpha, or by keying out the corner colour, and aligned to the model's TOON view by silhouette bounding box (`reference.match`'s alignment).
  - **palette:** 1 − mean nearest ΔE between the two images' 8-colour palettes / 50, clamped.
  - **values:** 1 − ½·L1 distance of the 3-band luminance shares.
  - **proportions:** the width-profile score from `reference.match` (16 bands).
  - **line_weight:** 1 − |outline share − concept dark-edge share| / max(both).
  - **overall:** the mean.
- `agent_toon_snapshot(objects, views, size, light)` returns the image. `agent_style_check(objects, guide_path, asset_class)` returns the dict.

- [ ] Tests:
  - `test_compare_self`: the model against its own TOON render scores overall ≥ 0.95.
  - `test_compare_recoloured`: hue rotated 120° gives palette < 0.6 while proportions stay ≥ 0.9.
  - mcp_smoke calls both tools on a cube.
- [ ] Implement, run, commit. Then review G27 (Tasks 89–90) and fix.

## G28: Character LODs that keep their faces

### Task 91: Shape keys and anime attributes through LOD decimation

**Files:**
- Modify `scripts/modules/agent/export/lod.py`: `make_lods(..., shape_keys: bool = True)`.
- Modify `scripts/modules/agent/export/engines.py`: per-level `morph_targets` in the manifest, and in `verify`.
- Test: `tests/python/agent/test_export_lod.py`.

**Interfaces:**
- **Keys:** with `shape_keys=True` and a source with shape keys, each LOD gets every key: same name, `relative_key`, `slider_min`/`slider_max`, `vertex_group`, `mute`.
  - **Delta:** each LOD vertex is mapped to the nearest point of the source's basis surface (`mathutils.bvhtree.BVHTree.FromPolygons` on the basis triangles; barycentric weights in the found triangle). Its key position = LOD basis + Σ wᵢ · (keyᵢ − basisᵢ).
  - **Drivers:** shape-key drivers on the source's Key (RBF pose drivers, lip sync) are copied to each LOD's Key, with targets unchanged.
- **Attributes:** colour attributes (`OutlineNormal` and paint masks) and UV maps survive (decimate interpolates corner data). The result lists any attribute it lost under `obj["agent_lod"]["lost_attributes"]`.
- **Manifest:** each level lists `morph_targets: [names]`. `verify` flags a level whose names differ from LOD0's as `MORPH_MISMATCH`.
- `shape_keys=False` is today's behaviour.

- [ ] Tests:
  - `test_lod_keeps_arkit_keys`: `anime_head` + `add_arkit_shapes`, then `make_lods(ratios=(1, 0.5, 0.25))`.
    - Every level has all 52 keys.
    - At `jawOpen` = 1, each LOD vertex lies within 2 mm of the source's evaluated jawOpen surface (BVH distance).
  - `test_lod_copies_key_drivers`: an `rbf.add_pose_driver` corrective is still driven on LOD1.
  - `test_lod_keys_scale` (Review Focus 5): a 300k-triangle subdivided head with 52 keys finishes under 60 s.
  - `test_manifest_morph_targets`: an export lists the same names per level, and `verify` is clean.
- [ ] Implement, run, commit. Then review G28 and fix.
- [ ] **Phase A close:**
  - run the full suite, `typecheck.sh`, `build.sh` and `install.sh`;
  - run `validate_gap5_ue.py --only toon` alone;
  - review the whole phase (`feature-dev:code-reviewer`) and fix what is high priority;
  - ask Brandon whether to merge Phase A into local `main`.

---
# Phase B: Characters

## G29: Anime eyes and expression textures

### Task 92: Eyes that fit the head

**Files:**
- Create `scripts/modules/agent/eyes.py`.
- Test: `tests/python/agent/test_eyes.py`.

**Interfaces:**
- `eyes.texture(size: int = 512, *, iris_color=(0.25, 0.45, 0.85), iris_dark=(0.05, 0.1, 0.3), pupil_shape: str = "ROUND", pupil_scale: float = 0.35, highlights: Sequence[tuple[float, float, float]] = ((0.64, 0.7, 0.11), (0.4, 0.38, 0.05)), limbal_ring: float = 0.08, lid_shadow: float = 0.35, filepath: str | None = None) -> np.ndarray` returns RGBA float32, bottom row first.
  - **Pupil:** `pupil_shape` is one of `ROUND`, `SLIT`, `STAR`, `HEART`.
  - **Iris:** a disc at the centre, radius 0.45, dark at the top (the upper-lid shadow, `lid_shadow`) and lighter at the bottom.
  - **Highlights:** given as (u, v, radius), drawn white.
- `eyes.build(head_obj, *, sides=("L", "R"), depth=0.004, segments=24, texture: str | np.ndarray | None = None, name: str | None = None) -> list[bpy.types.Object]`.
  - **Needs:** `head_obj["agent_landmarks"]` (eye_inner, eye_outer, eye_top and eye_bottom for each side) and the `eye_ring_*` groups.
  - **Shape:** each eye is a concave ellipse surface closing the eye hole, `depth` behind the lid ring at its centre. UVs are planar, with the landmarks' centre at (0.5, 0.5) and the iris diameter set to 0.62 of the opening's height.
  - **Material:** `AgentEye`, with a Mapping node driven by the eye object's custom properties `look_x` and `look_y` (−1..1, ± 0.15 in UV).
  - **Parenting and toon:** each eye is parented to the head (to its armature's head bone when the head is skinned) and gets `toon.setup(draw_over=False)`.
- `eyes.highlights(eye_obj, spots=((0.64, 0.7, 0.11),), *, offset=0.0008) -> bpy.types.Object` makes small emissive quads in front of the eye surface, with `toon` `draw_over=True`.

- [ ] Tests:
  - `test_eyes_on_template`:
    - `anime_head` gets two eyes;
    - each boundary vertex lies within 1 mm of its eye-hole ring;
    - the eye centre sits `depth` ± 0.5 mm behind the ring's plane;
    - the centre's UV is (0.5, 0.5) ± 0.02.
  - `test_look_moves_iris`: `look_x=1` moves the darkest pixel (the pupil) of a TOON render outward by ≥ 2 px at 256 px.
  - `test_eye_texture`: the centre pixel is the darkest, highlight pixels are white, and each pupil shape differs from ROUND by ≥ 5 % of the iris pixels.
  - `test_eyes_need_landmarks` (Review Focus 2): a plain UV sphere raises ValueError naming `agent_landmarks`.
- [ ] Implement, run, commit.

### Task 93: Expression textures, overlays, drawing over hair

**Files:**
- Create `scripts/modules/agent/expressions.py`.
- Modify `scripts/modules/agent/image.py`: add `atlas`.
- Modify `scripts/modules/agent/toon.py`: honour `draw_over` in `shade`.
- Modify `scripts/modules/agent/toon.py` `contract`: `ExpressionAtlas` and `expressions` keys.
- Test: `tests/python/agent/test_expressions.py`.

**Interfaces:**
- `image.atlas(cells: Mapping[str, np.ndarray | str], *, columns: int = 4, cell_size: int = 256, origin: str | None = None, filepath: str | None = None) -> tuple[np.ndarray, dict[str, tuple[int, int]]]` lays out cells left to right and top row first, and returns the layout `{name: (column, row)}`.
- `expressions.eye_cells(size: int = 256, **texture_args) -> dict[str, np.ndarray]` returns `NORMAL`, `CLOSED`, `CLOSED_HAPPY` (^ arcs), `STAR`, `HEART`, `SWIRL`, `WIDE` (small pupil) and `TEARY` (extra highlights), all built on `eyes.texture`.
- `expressions.texture_swap(obj, layout: Mapping[str, tuple[int, int]], *, columns: int, rows: int, property: str = "expr_eye") -> None` adds an int custom property (the cell's index in layout order). Drivers move the material's Mapping node to that cell.
- `expressions.overlay(head_obj, kind: str, *, image: str | np.ndarray | None = None, scale: float = 1.0) -> str` returns the shape key name `ovl_<kind>`.
  - **Kinds:** `BLUSH`, `SHADOW_LINES`, `SWEAT`, `ANGER_MARK`, `TEARS`.
  - **Placement:** from landmarks: cheeks, under the eyes, temple and forehead.
  - **Geometry:** the overlay's faces are added to the head mesh in a new material slot (alpha-clipped, `draw_over`), 0.5 mm off the surface. In the basis they are collapsed to their centre (zero area); the key grows them to full size. Engines get one morph target on the head.
- **Drawing over hair:** `toon.shade` draws an object, or a material slot whose material has `agent_draw_over`, over hair objects (any object with the `hair_strand` attribute) at 50 % where the hair hides it.
- **Contract:** `textures.ExpressionAtlas`, plus `expressions: {"property", "columns", "rows", "layout"}`.

- [ ] Tests:
  - `test_atlas_layout`: 8 cells in 4 columns give a 1024×512 image, with the cells' pixels equal to their sources.
  - `test_texture_swap`: setting `expr_eye` to STAR's index moves the Mapping node to STAR's cell (read after a depsgraph update).
  - `test_overlay_key`:
    - at value 0 the overlay faces have total area 0;
    - at 1 they lie 0.5 mm ± 0.2 mm off the cheek;
    - the head's other keys are untouched.
  - `test_draw_over_hair`: a fringe ribbon covers a brow. The brow's covered pixels in TOON blend 50 % with the hair colour with `draw_over`, and are the pure hair colour without it.
- [ ] Implement, run, commit. Then review G29 (Tasks 92–93) and fix.

## G30: Stylized face shapes

### Task 94: Anime mouths, eyes and brows as shape keys

**Files:**
- Modify `scripts/modules/agent/rig/face_shapes.py`: add `ANIME_SHAPES` and `add_anime_shapes`.
- Modify `scripts/modules/agent/lipsync/keys.py`: `key(..., shapes: str = "ARKIT")`.
- Test: `tests/python/agent/test_face_shapes.py`.

**Interfaces:**
- `ANIME_SHAPES = ("mouthTriangle", "mouthCat", "mouthWavy", "mouthSmallO", "mouthGrinWide", "mouthPout", "eyeHappyL", "eyeHappyR", "eyeClosedFlatL", "eyeClosedFlatR", "eyeWideL", "eyeWideR", "browSadL", "browSadR", "browAngryL", "browAngryR")`.
- `add_anime_shapes(head_obj, *, intensity: float = 1.0, only: Sequence[str] | None = None) -> list[str]` is built like `add_arkit_shapes`: landmarks and the template groups, the same requirements and errors.
  - **mouthTriangle:** a straight upper lip and the lower lip pulled to a point.
  - **mouthCat:** ω, with the upper lip raised at its centre and at both corners and lowered in between.
  - **eyeHappy:** lower lid up into an upward arc, upper lid down: ^.
- `lipsync.key(..., shapes="ANIME")` keys visemes onto anime mouths: AA→mouthTriangle, O/U→mouthSmallO, E/I→mouthGrinWide, closed→none. `"ARKIT"` stays the default.

- [ ] Tests:
  - `test_anime_shapes_exist_and_mirror`: all 16 are created. Each L/R pair mirrors in X within 1e-4.
  - `test_mouth_triangle`: the upper-lip vertices' z spread is < 1 mm, and the lower lip's middle sits ≥ 6 mm below its corners at intensity 1.
  - `test_mouth_cat`: the upper lip's z at the centre and at ±½ half-width is above its z at ±¼ half-width.
  - `test_existing_keys_kept` (Review Focus 2): ARKit keys and an RBF driver added first are unchanged.
  - `test_lipsync_anime`: an alignment keyed with `shapes="ANIME"` animates only anime mouth names.
- [ ] Implement, run, commit.

### Task 95: Corrective shapes keyed to the view angle

**Files:**
- Modify `scripts/modules/agent/rig/face_shapes.py`: add `add_view_correctives`, `drive_view_correctives` and `view_corrective_table`.
- Modify `scripts/modules/agent/toon.py` `contract`: a `view_correctives` key.
- Test: `tests/python/agent/test_face_shapes.py`.

**Interfaces:**
- `add_view_correctives(head_obj, *, strength: float = 1.0) -> list[str]`:
  - `viewNose3QL` and `viewNose3QR`: the nose tip slides 30 % of its depth toward the far cheek, and the bridge flattens;
  - `viewJaw3QL` and `viewJaw3QR`: the far jaw angle is pulled in 4 mm and the near cheek rounds out;
  - `viewNoseProfile`: the nose tip is lifted 2 mm.
- `drive_view_correctives(head_obj, *, camera: bpy.types.Object | None = None, forward=(0, -1, 0)) -> None` adds drivers.
  - The yaw is between the camera's view direction and the head's forward, from their world matrices; camera None uses the scene camera.
  - The 3/4 keys ramp 0 at 15°, 1 at 35–55°, 0 at 75°, with L for positive yaw.
  - Profile ramps 0 at 60° to 1 at 90°.
- `view_corrective_table(head_obj) -> dict` returns `{shape: {"yaw": [a0, a1, a2, a3], "side": "L" | "R" | "BOTH"}}`, a trapezoid in degrees. It goes into the toon contract for engines to drive from camera yaw.

- [ ] Tests:
  - `test_view_drivers`:
    - camera at yaw +45° gives `viewNose3QL` ≈ 1 (± 0.01) and `R` = 0;
    - 0° gives all 0;
    - 90° gives `viewNoseProfile` = 1.
  - `test_view_table_round_trip`: the table matches the drivers' ramps.
  - `test_view_deltas_local`: deltas only move vertices in the `nose`, `cheek_*` and `jaw` groups.
- [ ] Implement, run, commit. Then review G30 (Tasks 94–95) and fix.

## G31: Hair shading data

### Task 96: Angel-ring UVs and texture, tip alpha

**Files:**
- Modify `scripts/modules/agent/hair.py`: add `highlight_uvs`, `highlight_texture` and `tip_alpha`.
- Modify `scripts/modules/agent/toon.py`: `shade` draws `highlight` and alpha.
- Modify `contract`: `Highlight` and `AlphaFromAttribute`.
- Test: `tests/python/agent/test_hair.py`.

**Interfaces:**
- `hair.highlight_uvs(hair_obj, head_obj: bpy.types.Object | None = None, *, uv_map: str = "HighlightUV", center: Sequence[float] | None = None, up=(0, 0, 1)) -> str`. Around the centre (the head's bounding-box centre, else the hair's):
  - **u** is the azimuth / 2π;
  - **v** is the elevation, normalised over the hair's own range.

  So a horizontal band in the texture forms one ring across every strand.
- `hair.highlight_texture(size: int = 256, *, band=(0.62, 0.72), softness: float = 0.15, breakup: float = 0.5, seed: int = 0, filepath: str | None = None) -> np.ndarray` returns a grey band with jagged strand breakup along u, bottom row first.
- `hair.tip_alpha(hair_obj, *, start: float = 0.75, name: str = "hair_alpha") -> str` makes a point float: 1 up to `start` along `hair_root_distance`, then falling linearly to 0 at the tip.
- **In `toon.shade`:**
  - the highlight is added on lit pixels, sampled through `highlight_uv`;
  - `alpha_attribute` < 0.5 is cut, an alpha test the way engines do it.

- [ ] Tests:
  - `test_highlight_uvs_ring`: 30 strands on a sphere head.
    - HighlightUV v correlates with world z at > 0.99.
    - The band pixels in a TOON front view form one connected component spanning ≥ 80 % of the hair's width.
  - `test_highlight_texture`: the band's rows are bright, rows outside it dark, and the breakup is the same for the same seed.
  - `test_tip_alpha`: 1 at the root, 0 at the tip, 1 at `root_distance` = 0.7.
- [ ] Implement, run, commit.

### Task 97: Hair shadow on the face

**Files:**
- Modify `scripts/modules/agent/hair.py`: add `shadow_mask`.
- Modify `scripts/modules/agent/texture/mesh_maps.py`: add the public `texel_samples(obj, *, size: int, uv_map: str | None = None) -> dict`. It returns `{"position": (H, W, 3), "normal": (H, W, 3), "mask": (H, W)}` in world space, from the native `_agent.bake_mesh_maps` POSITION and WORLD_NORMAL maps, with no images made.
- Modify `scripts/modules/agent/toon.py`: `hair_shadow` darkens the lit term.
- Modify `contract`: `HairShadow`.
- Test: `tests/python/agent/test_hair.py`.

**Interfaces:**
- `hair.shadow_mask(head_obj, hair_obj, *, size: int = 1024, light=(0.0, -1.0, 0.35), softness: float = 0.004, uv_map: str | None = None, filepath: str | None = None, image_name: str = "HairShadow") -> bpy.types.Image`. White is lit.
  - For each of the head's texels (`texture.mesh_maps.texel_samples`), a ray goes toward the light against a BVH of the hair. It starts 1 mm along the texel's normal.
  - The mask is blurred by `softness` in world units: texel size from the UV and world areas.

- [ ] Tests:
  - `test_shadow_from_fringe`: a fringe over the forehead and light from the front-top.
    - Forehead texels are below 0.3, cheek texels above 0.9.
    - With light from below, the forehead is above 0.9.
  - `test_shadow_needs_uvs`: a head without UVs raises ValueError naming `uv_map`.
- [ ] Implement, run, commit. Then review G31 (Tasks 96–97) and fix.

## G32: Outfit details

### Task 98: Pleats, frills, ruffles

**Files:**
- Create `scripts/modules/agent/garment/details.py`.
- Modify `scripts/modules/agent/garment/__init__.py`: export `details`.
- Test: `tests/python/agent/test_garment_details.py`.

**Interfaces:**
- `details.pleated_skirt(waist: float = 0.68, hip: float = 0.92, length: float = 0.45, *, pleats: int = 16, depth: float = 0.025, kind: str = "KNIFE", flare: float = 0.2, segments_per_pleat: int = 4, rows: int = 12, name: str = "PleatedSkirt") -> bpy.types.Object`.
  - **Kinds:** `KNIFE` or `BOX`. Each pleat gets `segments_per_pleat` ≥ 3 (2 for KNIFE).
  - **Shape:** a loft of zig-zag rings. Its circumference at the waist is `waist` and at the hip depth (0.18 m) is `hip`, flaring by `flare` toward the hem.
  - **Data:** UVs give one straight strip per pleat; the face int `pleat_index`; vertex group `waist` on the top ring.
- `details.frill(path: Sequence[Sequence[float]] | bpy.types.Object, *, width: float = 0.04, waves: int | None = None, amplitude: float = 0.012, gather: float = 1.6, rows: int = 3, name: str = "Frill") -> bpy.types.Object` is a quad strip whose outer edge waves. The default `waves` is round(length × gather / width). UVs are straight.
- `details.ruffle_on_edge(garment_obj, *, boundary: str = "HEM", width: float = 0.04, **frill_args) -> bpy.types.Object`.
  - **HEM:** the lowest boundary loop. **TOP:** the highest.
  - The frill is offset 1 mm outward along the loop's normals.
- All three build only once every argument has passed its checks.

- [ ] Tests:
  - `test_pleated_skirt`:
    - KNIFE with 16 pleats: the cross-section ring has 16 × 2 vertices, alternating `depth` ± 1 mm in radius;
    - the waist circumference is `waist` ± 1 %;
    - all quads, and `uv.distortion` < 0.05 per pleat island.
  - `test_frill_waves`: along a 1 m line, waves × 2 alternating extrema, and the outer edge within ± `amplitude`.
  - `test_ruffle_on_skirt_hem`: the frill's inner edge follows the hem within 1.5 mm.
  - `test_failed_detail_leaves_nothing` (Review Focus 4): `rows=0` leaves the scene's object and mesh counts unchanged.
- [ ] Implement, run, commit.

### Task 99: Bows, belts, buttons, lace

**Files:**
- Modify `scripts/modules/agent/garment/details.py`.
- Test: `tests/python/agent/test_garment_details.py`.

**Interfaces:**
- `details.bow(location, *, width: float = 0.08, loop_height: float = 0.04, tails: int = 2, tail_length: float = 0.06, thickness: float = 0.006, normal=(0, -1, 0), up=(0, 0, 1), name: str = "Bow") -> bpy.types.Object` makes two loops (`shapes.sweep` of a flat profile on a teardrop path), a knot and the tails.
- `details.belt(body_obj, *, height: float, width: float = 0.04, thickness: float = 0.004, offset: float = 0.003, buckle: str | None = "RECT", forward=(0, -1, 0), name: str = "Belt") -> bpy.types.Object`.
  - **Path:** the body's cross-section at world z = `height` (numpy edge–plane intersection of the evaluated mesh). Its outer hull loop, moved out by `offset`, is swept with a `width` × `thickness` profile.
  - **Buckle:** `RECT`, `ROUND` or None, a part made with `hardsurface.chamfer`, centred where the loop is furthest along `forward`.
- `details.buttons(target, points: Sequence[Sequence[float]], *, radius: float = 0.006, holes: int = 4, mode: str = "JOIN", name: str = "Buttons") -> bpy.types.Object` builds a lathe button part with holes and places it with `insert.place` at each point, along the target's normal.
- `details.lace(path, *, width: float = 0.03, pattern: str = "SCALLOP", texture_size: int = 512, filepath: str | None = None, name: str = "Lace") -> bpy.types.Object`.
  - **Patterns:** `SCALLOP` or `EYELET`.
  - **Texture:** drawn in numpy, with alpha holes.
  - **Strip:** u runs along it in texture repeats, v from 0 to 1 across. The material is alpha-clipped.

- [ ] Tests:
  - `test_belt_around_body`:
    - on a cylinder body of radius 0.15, every belt inner vertex lies 0.15 + `offset` ± 1 mm from the axis;
    - the buckle's centre has the smallest y.
  - `test_bow_symmetric`: mirrored across its up axis within 1e-4.
  - `test_buttons`: 5 points give 5 buttons, each 1 mm ± 0.2 off the surface.
  - `test_lace_alpha`: alpha-0 share between 0.3 and 0.7, and v spans 0..1.
- [ ] Implement, run, commit. Then review G32 (Tasks 98–99) and fix.
- [ ] **Phase B close:**
  - the full suite and typecheck;
  - a validation on a scratch copy of a ResonantHorizon character: eyes, anime shapes, hair data and outfit details, with a `toon.light_sweep` sheet recorded in `validation.md`;
  - a phase review;
  - ask Brandon whether to merge Phase B.

---
# Phase C: Environments

## G33: Modular kits

### Task 100: Kit grid, pieces, checks, assembly

**Files:**
- Create `scripts/modules/agent/kit.py`.
- Test: `tests/python/agent/test_kit.py`.

**Interfaces:**
- `KitSpec`, a frozen dataclass:
  - `length=4.0`, `height=4.0`, `thickness=0.25`, `snap=0.5` (m);
  - `pivot="CORNER"`: min x, min y (the outer face) and min z;
  - `texel_density=512.0` px/m;
  - `trim_rows: Sequence[uv.TrimRow] = ()`;
  - `opening` (door 1.2 × 2.4 m, window 1.4 × 1.6 m, sill 1.0 m).
- `KINDS = ("WALL", "WALL_DOOR", "WALL_WINDOW", "WALL_HALF", "CORNER_OUT", "CORNER_IN", "FLOOR", "CEILING", "PILLAR", "STAIR", "TRIM", "ROOF_EDGE")`.
- `kit.piece(kind: str, spec: KitSpec = KitSpec(), *, style: Mapping[str, Any] | None = None, name: str | None = None) -> bpy.types.Object`.
  - **Geometry:**
    - walls with openings are grid lofts with the opening's quads left out;
    - frames sweep a molding profile (`style["frame_profile"]`, default a 6 cm step) around each opening;
    - STAIR comes from `shapes.stairs` at the spec height.
  - **UVs:** world-aligned at `texel_density`. Trims go to `trim_rows` through `uv.trim_align` when given.
  - **Origin:** set to the pivot. `obj["agent_kit"]` holds kind and spec.
- `kit.edge_signature(obj, side: str) -> tuple` lists the vertices on a connection plane (`"-X"`, `"+X"`, `"-Z"`, `"+Z"`), rounded to 0.1 mm in the plane's own coordinates and sorted.
- `kit.check(pieces, spec: KitSpec) -> dict` returns `{"passed", "issues": [{"object", "code", "detail"}]}`. Codes:
  - `OFF_GRID_BOUNDS`: a world bound is not a multiple of `snap`;
  - `PIVOT`;
  - `EDGE_MISMATCH`: a wall's −X and +X signatures differ from WALL's;
  - `TEXEL_DENSITY`: off by over 10 %;
  - `NON_MANIFOLD`;
  - `UV_OUT_OF_TRIM`.
- `kit.assemble(layout: Mapping[tuple[int, int, int], tuple[str, int]], pieces: Mapping[str, bpy.types.Object], *, spec: KitSpec = KitSpec(), name: str = "Kit") -> bpy.types.Collection`.
  - **Layout:** a cell (ix, iy, iz) maps to (kind, quarter turns).
  - **Placement:** each placed piece is a collection instance of its piece (`scene_scale` style).

- [ ] Tests:
  - `test_every_kind_passes_check`.
  - `test_walls_connect`: WALL, WALL_DOOR and WALL_WINDOW share their ±X signatures.
  - `test_off_grid_and_pivot`: a wall moved by 0.1 m raises `OFF_GRID_BOUNDS`; its origin moved raises `PIVOT`.
  - `test_check_rotated_piece` (Review Focus 3): a WALL turned 90° about Z at a grid point passes.
  - `test_assemble_room`: a 3 × 3 room layout gives 12 wall instances and 4 corners; neighbours' world bounds touch within 1e-5.
- [ ] Implement, run, commit. Then review G33 and fix.

## G34: Facades and buildings

### Task 101: The facade grammar and two styles

**Files:**
- Create `scripts/modules/agent/building/__init__.py`, `building/grammar.py`, `building/facade.py` and `building/styles.py`.
- Test: `tests/python/agent/test_building.py`.

**Interfaces:**
- **Rules,** in `grammar.py`. A rule is JSON-able: `{"split": "X" | "Y", "parts": [{"size": "<m>m" | "<w>r" | "~<m>m", "rule": name}]}`.
  - `m` is a fixed size; `r` is a relative weight; `~` repeats a size as often as it fits, stretching to fill.
  - A terminal is one of `WALL`, `WINDOW`, `DOOR`, `ARCH_WINDOW`, `BAY_WINDOW`, `CORNICE`, `BALCONY`, `SHOPFRONT`, `PILLAR`, `SIGN`, `CURTAIN_WALL`.
  - `grammar.evaluate(rules: Mapping[str, Mapping], start: str, width: float, height: float, *, seed: int = 0) -> list[Cell]`, where `Cell(rule, x, y, w, h)`. Unknown rules raise ValueError naming the rule.
- `styles.STYLES: dict[str, dict]` holds the rule sets.
  - **VICTORIAN:** a rusticated ground floor with a shop front or door, upper floors of `ARCH_WINDOW` bays with keystones, a `CORNICE` per floor, a `BAY_WINDOW` every 3rd bay, floors 3.6 m.
  - **MODERN:** a glazed ground floor with a `SIGN` band, upper floors of `CURTAIN_WALL` with mullions every 1.5 m, a parapet, floors 3.4 m.
- `building.facade(width: float, height: float, *, style: str | Mapping = "VICTORIAN", seed: int = 0, name: str = "Facade") -> bpy.types.Object`.
  - **Mesh:** each terminal is built with `shapes` (arch, sweep, railing).
  - **Material slots:** `wall`, `trim`, `glass`, `frame`, `sign`.
  - **UVs:** world-aligned at 512 px/m.
  - **Data:** face int `facade_cell`, and `obj["agent_facade"]` holding the cells.

- [ ] Tests:
  - `test_victorian_facade_counts`: 12 m × 14.4 m gives 4 floors; window count = upper bays × 3; every window has glass faces.
  - `test_modern_mullions`: the curtain wall's mullions fall every 1.5 m ± 1 cm.
  - `test_facade_deterministic`: the same seed gives an equal mesh hash, a different seed differs.
  - `test_facade_twice` (Review Focus 4): a second call gives `Facade.001` and leaves the first unchanged.
  - `test_bounds`: the bounds are width × height, with projections ≤ 0.4 m.
- [ ] Implement, run, commit.

### Task 102: Buildings from footprints, interiors

**Files:**
- Create `scripts/modules/agent/building/mass.py` and `building/interior.py`.
- Modify `scripts/modules/agent/shapes/architecture.py`: `roof(kind="MANSARD")`, additive.
- Test: `tests/python/agent/test_building.py`.

**Interfaces:**
- `building.mass(footprint: Sequence[Sequence[float]], *, floors: int, floor_height: float | None = None, style: str | Mapping = "VICTORIAN", roof: str = "FLAT", seed: int = 0, name: str = "Building") -> bpy.types.Collection`.
  - **Facades:** one per footprint edge, with corner pillars or quoins where edges meet. The corner vertices are shared within 1e-4.
  - **Roof:** `shapes.roof` on the footprint at the top. `roof` is one of `FLAT` (with parapet), `GABLE`, `HIP`, `MANSARD`.
- `shapes.roof(kind="MANSARD")`: a steep lower slope (70°) to a curb at 70 % of the roof height, then a low hip (20°).
- `building.interior_cards(building: bpy.types.Collection, *, depth: float = 3.0, atlas_cells: int = 8, seed: int = 0) -> bpy.types.Object`: one back card per window, `depth` behind the glass, with the face int `room_cell` (0..cells−1, by seed) for an interior-mapping atlas.
- `building.floor_plan(footprint, *, rooms: int, min_room: float = 2.5, wall: float = 0.12, door_width: float = 0.9, seed: int = 0, name: str = "FloorPlan") -> bpy.types.Object`.
  - **Rooms:** split by BSP into `rooms` rooms, none narrower than `min_room`; the ValueError names `rooms` when that cannot fit.
  - **Doors:** placed so every room is reachable.
  - **Data:** face int `room` on the floor faces, and `obj["agent_floor_plan"] = {"rooms", "doors"}`.

- [ ] Tests:
  - `test_mass_rectangle`: 10 × 8 m and 3 floors.
    - 4 facades meet with shared corner vertices.
    - The roof's base is at 3 × `floor_height` ± 1 mm.
    - MANSARD has the curb at 70 %.
  - `test_interior_cards`: the card count equals the window count, and each card sits `depth` behind its window.
  - `test_floor_plan_reachable`: 5 rooms in 12 × 10 m; the door graph connects every room; impossible counts raise ValueError naming `rooms`.
- [ ] Implement, run, commit. Then review G34 (Tasks 101–102) and fix.

## G35: City layout

### Task 103: Road networks, blocks, lots

**Files:**
- Create `scripts/modules/agent/city/__init__.py`, `city/roads.py` and `city/layout.py`.
- Test: `tests/python/agent/test_city.py`.

**Interfaces:**
- `RoadGraph`, a dataclass: `nodes: np.ndarray` (N, 2) in m; `edges: list[Road]`, where `Road(a: int, b: int, width: float, klass: str)`; `to_dict` and `from_dict`.
- `city.road_network(bounds: tuple[float, float, float, float], *, kind: str = "GRID", block=(80.0, 60.0), main_every: int = 3, widths: Mapping[str, float] = {"MAIN": 16.0, "STREET": 10.0, "ALLEY": 5.0}, jitter: float = 0.0, seed: int = 0) -> RoadGraph`.
  - **GRID:** a lattice; every `main_every`-th line is MAIN.
  - **RADIAL:** rings every block length plus 8 spokes.
  - **ORGANIC:** a jittered grid, with edges removed at random while the graph stays connected.
- `city.blocks(graph: RoadGraph) -> list[np.ndarray]`: the bounded faces of the planar graph, counter-clockwise, each inset by half the adjoining roads' widths.
- `city.lots(block: np.ndarray, *, frontage: float = 12.0, depth: float | None = None, seed: int = 0) -> list[np.ndarray]`: recursive oriented-bounding-box splits (Parish and Müller). Every lot keeps an edge on the block's boundary.

- [ ] Tests:
  - `test_grid_blocks`: bounds (0, 0, 400, 300) with block (80, 60) gives 5 × 5 blocks; every block point is ≥ width/2 − 1e-6 from each road centreline.
  - `test_lots_partition`: the lots' areas sum to the block area ± 0.1 %, and each lot touches the block boundary.
  - `test_graph_connected_organic`.
  - `test_city_scale` (Review Focus 5): a 2 km × 2 km GRID takes under 10 s for network, blocks and lots.
- [ ] Implement, run, commit.

### Task 104: Road meshes on terrain, furniture, bridges, rails, filling lots

**Files:**
- Create `scripts/modules/agent/city/meshes.py`.
- Test: `tests/python/agent/test_city.py`.

**Interfaces:**
- `city.conform_terrain(hf: terrain.Heightfield, graph: RoadGraph, *, margin: float = 4.0, max_grade: float = 0.08) -> terrain.Heightfield` returns a new heightfield.
  - **Road heights:** each road's centreline profile is the terrain sampled along it, smoothed until no grade exceeds `max_grade`.
  - **Terrain:** set to the road's height under it, and blended back over `margin`.
- `city.road_mesh(graph: RoadGraph, *, heightfield: terrain.Heightfield | None = None, sidewalk: float = 3.0, curb: float = 0.15, markings: bool = True, name: str = "Roads") -> list[bpy.types.Object]` returns the objects `Roads`, `Sidewalks` and `Markings`.
  - **Road surfaces:** each road's surface plus the intersection polygons: the union of the road ends meeting at a node.
  - **Sidewalks:** raised by `curb`, with a curb face.
  - **UVs:** u across the road from 0 to 1, v along it in metres / road width.
- `city.furniture(graph: RoadGraph, props: Mapping[str, bpy.types.Object], *, rules: Mapping[str, Mapping[str, Any]] = {"lamp": {"spacing": 25.0, "side": "BOTH", "offset": 0.6}}, heightfield=None, seed: int = 0) -> bpy.types.Collection` places instances along the sidewalks, facing the road. It keeps clear of intersections by `max(widths)`.
- `city.bridge(path: Sequence[Sequence[float]], *, width: float = 10.0, deck: float = 0.6, supports_every: float = 20.0, railing: bool = True, ground: terrain.Heightfield | None = None, name: str = "Bridge") -> bpy.types.Object`: a deck swept along the path, piers down to the ground every `supports_every` (or to z = 0), and railings from `shapes.railing`.
- `city.rail(path: Sequence[Sequence[float]], *, gauge: float = 1.435, sleeper_spacing: float = 0.6, ballast: bool = True, ground: terrain.Heightfield | None = None, name: str = "Rail") -> bpy.types.Object`: two rails (a `shapes.sweep` of a rail profile) at `gauge`, sleepers every `sleeper_spacing`, and a ballast bed fitted to the ground.
- `city.populate(lots: Sequence[np.ndarray], *, style: str | Mapping = "VICTORIAN", floors=(2, 6), seed: int = 0) -> bpy.types.Collection` makes one `building.mass` per lot.

- [ ] Tests:
  - `test_roads_flat`: road z is 0 and sidewalks sit at `curb`.
  - `test_roads_on_slope`: a road's centreline z equals the conformed terrain ± 1 cm, and its grade is ≤ `max_grade` + 1e-3.
  - `test_lamp_spacing`: 25 ± 0.5 m, none inside an intersection radius.
  - `test_rail_gauge`: the rails' inner faces are `gauge` ± 1 mm apart along the whole path, and sleepers are `sleeper_spacing` ± 1 cm apart.
  - `test_populate_one_per_lot`.
  - `test_failed_roads_leave_nothing` (Review Focus 4): a bad `sidewalk` leaves the scene unchanged.
- [ ] Implement, run, commit. Then review G35 (Tasks 103–104) and fix.

## G36: Set dressing and decals

### Task 105: Placement by context, blend masks

**Files:**
- Create `scripts/modules/agent/dressing.py`.
- Test: `tests/python/agent/test_dressing.py`.

**Interfaces:**
- `Candidate`, a frozen dataclass: `position`, `normal`, `tangent`, `object: str`, `kind: str`.
- `dressing.candidates(objects, kind: str, *, floor_z: float | None = None, min_area: float = 0.04, spacing: float = 0.3, wall_distance: float = 0.3, seed: int = 0) -> list[Candidate]`.
  - `TOP`: upward faces above the floor (the lowest upward face unless `floor_z` is given) with room above them.
  - `FLOOR_WALL`: floor points within `wall_distance` of a wall, tangent along it.
  - `CORNER`: concave corners.
  - `WALL`: vertical faces, at 1.2 m.
  - `CEILING`: downward faces.

  Positions are Poisson-disc spaced by `spacing`.
- `dressing.place(props: Mapping[str, bpy.types.Object], candidates: Sequence[Candidate], rules: Sequence[Mapping[str, Any]], *, seed: int = 0, avoid_overlap: bool = True, collection: bpy.types.Collection | None = None) -> list[bpy.types.Object]`.
  - **Rules:** a rule is `{"prop": name, "count" | "density": per m², "kinds": [...], "cluster": radius, "align": "SURFACE" | "WALL" | "RANDOM_YAW", "scale": [lo, hi]}`.
  - **Placement:** linked duplicates. Oriented bounding boxes are rejected when they overlap anything already placed or existing scene geometry.
- `dressing.blend_mask(obj, kind: str, *, attribute: str | None = None, up_bias: float = 0.6, ao: bool = True, curvature: bool = True, noise_scale: float = 0.5, seed: int = 0) -> str` writes a point colour attribute named `blend_<kind>` (R), for `texture.layers`' `VERTEX_COLOR` mask.
  - **Kinds:** `MOSS`, `DIRT`, `WET`, `SNOW`.
  - **Weights:** up-facing for MOSS and SNOW, the crevices (from AO) for DIRT, low z for WET.

- [ ] Tests:
  - `test_top_candidates`: a room with a table gives TOP candidates only on the table top.
  - `test_floor_wall`: every candidate lies within 0.3 m of a wall.
  - `test_place_no_overlap`: 20 crates have no pairwise OBB overlap, and the same seed gives the same layout.
  - `test_candidates_on_scaled_room` (Review Focus 3): a room scaled 2× and rotated gives world-space candidates.
  - `test_many_candidates` (Review Focus 5): 10,000 in under 5 s.
  - `test_blend_mask_moss`: a cube's top is near 1 and its bottom 0.
- [ ] Implement, run, commit.

### Task 106: Mesh decals

**Files:**
- Create `scripts/modules/agent/decals.py`.
- Test: `tests/python/agent/test_decals.py`.

**Interfaces:**
- `decals.textures(kind: str, size: int = 512, *, seed: int = 0) -> np.ndarray` returns RGBA bottom-first: noise-built grime, cracks, puddles, a poster frame, or graffiti strokes.
  - **Kinds:** `GRIME`, `CRACK`, `PUDDLE`, `POSTER`, `GRAFFITI`.
- `decals.project(target, location, normal, *, size=(1.0, 1.0), angle: float = 0.0, image: str | np.ndarray | None = None, cell: tuple[int, int, int, int] | None = None, offset: float = 0.002, max_angle: float = 80.0, name: str | None = None) -> bpy.types.Object`.
  - **Faces:** the target faces inside the decal box, facing within `max_angle` of `normal`, clipped to the box (Sutherland–Hodgman in decal space).
  - **Placement:** moved `offset` along their own normals.
  - **UVs:** from decal space, inside the atlas `cell` (columns, rows, column, row) when given.
  - **Material:** alpha-clipped. The target is not changed.
- `decals.scatter(target, atlas: tuple[np.ndarray, Mapping[str, tuple[int, int]]], *, rules: Sequence[Mapping[str, Any]], seed: int = 0) -> list[bpy.types.Object]`.
  - **Rules:** a rule is `{"kind", "count", "where": "EDGES" | "BASE" | "WALLS" | "GROUND", "size": [lo, hi]}`.
  - **EDGES** places by `texture.mesh_maps` curvature; **BASE** within 0.5 m of the ground.
  - The atlas comes from `image.atlas`.

- [ ] Tests:
  - `test_decal_on_corner`:
    - the vertices lie in the box;
    - each is ≥ `offset` − 1e-5 off the surface;
    - the UVs fall in their cell;
    - faces beyond `max_angle` are excluded;
    - the target's mesh hash is unchanged.
  - `test_decal_on_rotated_target` (Review Focus 3).
  - `test_scatter_base`: every BASE decal centre has z < 0.5 above the ground; deterministic.
- [ ] Implement, run, commit. Then review G36 (Tasks 105–106) and fix.
- [ ] **Phase C close:**
  - the full suite and typecheck;
  - a validation: a 600 × 400 m district (GRID, VICTORIAN) on a conformed terrain, with furniture and decals, and a dressed interior. Record times, triangles and a TOON sheet in `validation.md`.
  - a phase review;
  - ask Brandon whether to merge Phase C.

---
# Phase D: The engine-facing rest

## G37: Physics in the engine

### Task 107: Ragdoll bodies, joint limits, cloth masks

**Files:**
- Create `scripts/modules/agent/rig/physics.py`.
- Modify `export/engines.py`: `export_asset(..., physics: bool = False)`.
- Modify `export/_unreal.py`.
- Test: `tests/python/agent/test_rig_physics.py`.

**Interfaces:**
- `Body`, a frozen dataclass: `bone`, `shape` (`CAPSULE` or `BOX`), `center` (bone-local), `radius`, `length`, `mass`.
- `Joint`, a frozen dataclass: `bone`, `parent`, `kind` (`HINGE`, `CONE` or `LOCKED`), `swing1`, `swing2`, `twist` (degrees).
- `physics.ragdoll(armature, mesh, *, bones: Sequence[str] | None = None, shape: str = "CAPSULE", total_mass: float = 70.0) -> list[Body]`.
  - **Default bones:** `mocap.character.characterize`'s pelvis, spine, chest, head, upper and lower arms, thighs and calves: 15 bodies.
  - **Shapes:** fitted as `springbone.fit_capsules` fits them.
  - **Masses:** de Leva's segment shares (`mocap.physics`).
- `physics.joint_limits(armature, bodies) -> list[Joint]`:

  | Joint | Kind | Limits (degrees) |
  |---|---|---|
  | Knee | HINGE | 0..150 |
  | Elbow | HINGE | 0..145 |
  | Shoulder | CONE | 90 / 70 / 45 |
  | Hip | CONE | 80 / 45 / 30 |
  | Spine | CONE | 30 / 30 / 20 |
  | Neck | CONE | 45 / 45 / 30 |
- `physics.cloth_mask(mesh, *, pinned_group: str, max_distance: float = 0.15, attribute: str = "cloth_max_distance") -> str`: a point float growing from 0 at the pinned group to `max_distance` at the furthest point (geodesic along edges). It is also copied into the R channel of the colour attribute `ClothMask`, which FBX carries.
- `physics.export_physics(armature, bodies, joints, filepath, *, target="UE5") -> dict` is JSON in engine axes and units.
- `export_asset(physics=True)` writes `<name>.physics.json` and the manifest key `"physics"`. The Unreal script makes the PhysicsAsset from these bodies.
  - **First step:** check that 5.9's Python can add bodies and constraints (`unreal.PhysicsAssetFactory`, `SkeletalBodySetup`, `PhysicsConstraintTemplate`). Record what is reachable in the decisions doc.
  - **Fallback:** if they cannot be set from Python, the script imports with UE's own physics-asset generation and logs that the JSON was not applied, which is a ruling. The JSON stays the contract.

- [ ] Tests:
  - `test_ragdoll_mannequin`:
    - 15 bodies, masses summing to `total_mass` ± 1e-6;
    - each capsule's radius ≤ the limb's cross-section radius × 1.1;
    - the knee is a HINGE 0..150.
  - `test_cloth_mask`: 0 on the waist ring, rising toward the hem, at most `max_distance`.
  - `test_physics_json_axes`: a known bone position converts as `_to_engine` does.
- [ ] Implement, run, commit.

### Task 108: Spring bones in glTF (VRM extension) and as engine data

**Files:**
- Modify `export/engines.py`: `export_asset(..., springs: bool = False)`.
- Modify `rig/springbone.py`: `export_springbones` writes the `VRMC_springBone` extension into an existing glTF file.
- Test: `tests/python/agent/test_springbone.py`.

**Interfaces:**
- `export_asset(springs=True)`:
  - **UE5:** writes `<name>.springs.json` in the `AGENT_UE` format.
  - **GODOT** (glTF): adds `VRMC_springBone` to the `.gltf` or `.glb` JSON chunk: `extensionsUsed`, plus node indices resolved by bone name.
  - **UNITY:** writes `<name>.springs.json` in the `VRMC_springBone` format. Unity's FBX path has no glTF extension; UniVRM reads glTF.
- `export_springbones(armature, filepath, *, format="VRMC_springBone", into_gltf: str | None = None)`, additive: with `into_gltf` it patches that file in place, keeping every other chunk byte-identical.

- [ ] Tests:
  - `test_vrm_extension_in_glb`: after a GODOT export with springs, reading the GLB gives `extensionsUsed` containing `VRMC_springBone`, joints naming the right node indices, and the binary chunk unchanged.
  - `test_springs_json_for_ue`: matches `export_springbones(format="AGENT_UE")`.
- [ ] Implement, run, commit.

### Task 109: A UE runtime node for spring bones

**Files:**
- Create the UE C++ plugin `tools/agent/unreal/Plugins/BlenderAgentRuntime/`:
  - `BlenderAgentRuntime.uplugin`;
  - `Source/BlenderAgentRuntime/` with `AgentSpringData.h/.cpp` and `AnimNode_AgentSpringBones.h/.cpp`;
  - `Source/BlenderAgentRuntimeEditor/` with `AnimGraphNode_AgentSpringBones.h/.cpp` and `AgentSpringDataFactory.h/.cpp`.
- Create `Private/Tests/AgentSpringTest.cpp`.
- Modify `tools/agent/unreal/ue.py`: `make_project(..., plugins=("BlenderAgentRuntime",))` links the plugin into the scratch project.

**Interfaces:**
- `UAgentSpringData` (a DataAsset) holds chains, colliders and settings from the `AGENT_UE` JSON. Its factory imports `.springs.json`.
- `FAnimNode_AgentSpringBones` (AnimGraph, post-process) runs the VRM spring-bone algorithm, matching `springbone.simulate_springs`: Verlet steps, stiffness toward the rest direction, gravity, drag, sphere and capsule colliders, and joint length kept.
- The Unreal import script, when `<name>.springs.json` is present, imports it as `DA_<name>_Springs` next to the mesh.

- [ ] Tests:
  - A UE automation test, `BlenderAgent.Springs.Settle`: a 4-joint chain under gravity settles. Its tip after 120 steps is within 5 % (of the chain length) of the position Blender's `simulate_springs` gives for the same chain and settings. The expected position is checked into the test as a constant, from a Blender run recorded in the test's comment.
  - `validate_gap5_ue.py --only springs` (run alone): builds the plugin (UBT, project editor target) and runs the automation test.
- [ ] Implement, build, run, commit. Then review G37 (Tasks 107–109) and fix.

## G38: Combat animation

### Task 110: Move timing, events, root motion, held timing

**Files:**
- Create `scripts/modules/agent/motion/combat.py`.
- Modify `export/engines.py` and `export/_unreal.py`: an events sidecar, notifies, and root motion.
- Test: `tests/python/agent/test_combat.py`.

**Interfaces:**
- `Move`, a frozen dataclass, JSON-able:
  - `name`, `startup`, `active`, `recovery` (frames);
  - `cancel_windows: tuple[tuple[int, int, tuple[str, ...]], ...]`;
  - `hit_frames: tuple[int, ...]`;
  - `events: tuple[tuple[int, str, Mapping[str, Any]], ...]`.
- `combat.mark(action, move: Move) -> None` writes pose markers (`startup`, `active`, `recovery`, `hit`, `ev:<name>`) and stores the move as JSON in `action["agent_move"]`.
- `combat.attack(armature, kind: str, *, weapon_bone: str | None = None, startup: int = 8, active: int = 4, recovery: int = 14, hitstop: int = 0, intensity: float = 1.0, fps: float | None = None, name: str | None = None) -> bpy.types.Action`.
  - **Kinds:** `SLASH_H`, `SLASH_V`, `THRUST`, `PUNCH`, `KICK`, `SPIN`.
  - **Poses:** from `motion.block`, with anticipation in the startup and overshoot in the recovery. `hitstop` repeats the first active pose that many frames.
  - Then `mark` is called.
- `combat.root_motion(action, armature, *, mode: str = "EXTRACT", axes: str = "XY", root: str = "root") -> dict` returns `{"distance", "turn"}`. EXTRACT moves the pelvis's travel on `axes` onto `root`. IN_PLACE removes that travel.
- `combat.on_twos(action, *, step: int = 2, bones: Sequence[str] | None = None) -> int`: keys resampled every `step` frames, CONSTANT interpolation.
- **Export:**
  - each animation with an `agent_move` writes `<name>@<action>.events.json`;
  - the Unreal script adds AnimNotifies by name at each time (`unreal.AnimationLibrary.add_animation_notify_event`);
  - it sets `enable_root_motion` on actions that hold root motion.

- [ ] Tests:
  - `test_attack_windows`:
    - SLASH_H at 30 fps has its markers at 0, 8, 12 and 26;
    - the weapon tip's speed peaks inside the active window.
  - `test_root_motion_extract`: a walk keeps the pelvis's world XY within 1 cm of its start, and the root moves by the original travel ± 1 cm.
  - `test_on_twos`: keys every 2 frames, all CONSTANT.
  - `test_events_export`: the JSON is written, and the generated script names each notify.
- [ ] Implement, run, commit.

### Task 111: Smears, weapon trails, combos

**Files:**
- Modify `scripts/modules/agent/motion/combat.py`.
- Test: `tests/python/agent/test_combat.py`.

**Interfaces:**
- `combat.smear(mesh_obj, armature, action, *, frames: Sequence[int] | None = None, stretch: float = 1.0, name: str = "smear") -> str` returns the shape key's name.
  - The key moves each vertex on the trailing side by −velocity × (1 / fps) × `stretch`. The trailing side is where (vertex − bone centre) · velocity < 0.
  - Its value is keyed 1 on `frames` (default: the active window) and 0 elsewhere.
- `combat.weapon_trail(armature, action, *, bone: str, base: float = 0.0, tip: float = 1.0, frames: Sequence[int] | None = None, name: str = "Trail") -> bpy.types.Object`.
  - A ribbon whose columns are the blade segment (from `base` to `tip` along the bone) at each frame.
  - UVs: u = time, v = along the blade. The alpha falls with age, in the attribute `trail_alpha`.
- `combat.combo(steps: Sequence[tuple[bpy.types.Action, Move]], *, blend: int = 3) -> dict` returns `{"sections": [...], "transitions": [{"from", "to", "frame"}]}`. Each transition sits in the source move's cancel window; it raises ValueError naming the step when there is none.
- `combat.export_combo(combo, filepath) -> dict` writes JSON. The Unreal script makes an AnimMontage with one section per step (`unreal.AnimMontageFactory`; checked in 5.9 first, with JSON-only as the ruled fallback).

- [ ] Tests:
  - `test_smear_on_active_frames`: the key is non-zero only in the window, and its offsets oppose the velocity.
  - `test_trail_follows_blade`: the trail's columns equal the blade positions at each frame within 1e-5.
  - `test_combo_transitions`: transitions fall inside cancel windows; a missing window raises ValueError.
- [ ] Implement, run, commit. Then review G38 (Tasks 110–111) and fix.

## G39: Cutscenes

### Task 112: Cameras, shots, timeline, dialogue

**Files:**
- Create `scripts/modules/agent/cinematic.py`.
- Modify `export/_unreal.py`: a `sequence_script`.
- Test: `tests/python/agent/test_cinematic.py`.

**Interfaces:**
- `cinematic.shot(subject: bpy.types.Object, *, bone: str | None = None, framing: str = "MCU", angle=(20.0, 5.0), move: str = "STATIC", start: int = 1, end: int = 48, lens: float | None = None, seed: int = 0, name: str | None = None) -> bpy.types.Object` returns a camera.
  - **Framing:** the subject's head (the bone, else the top 1/7 of the bounding box) fills a fixed share of the frame height:

    | Framing | Share |
    |---|---|
    | ECU | 0.9 |
    | CU | 0.6 |
    | MCU | 0.38 |
    | MS | 0.25 |
    | FS | 0.12 |
    | WS | 0.05 |

  - **angle:** yaw and pitch, in degrees, from the subject's front.
  - **move:** `STATIC`, `DOLLY` (10 % in), `ORBIT` (20°), `CRANE` (0.5 m up), or `HANDHELD` (seeded noise, 0.5° and 5 mm).
- `cinematic.sequence(shots: Sequence[bpy.types.Object], *, name: str = "Sequence") -> dict` binds timeline markers to the cameras, so the active camera switches at each shot's start. It returns `{"shots": [{"camera", "start", "end"}]}`.
- `cinematic.dialogue(lines: Sequence[Mapping[str, Any]], *, blink_every: float = 3.5, seed: int = 0) -> dict`.
  - **Lines:** each is `{"head": obj, "alignment": ... | "text": str, "start": frame}`.
  - **Keys:** lip sync through `lipsync.track_from_alignment` and `lipsync.key`, plus blinks (`eyeBlink*`) and look-at keys toward the listener (eye `look_x` and `look_y`, Task 92).
- `cinematic.export_otio(sequence: dict, filepath: str) -> str` writes an `opentimelineio` timeline: one clip per shot, named by camera.
- `cinematic.export_sequence(sequence, out_dir, *, target="UE5") -> dict`.
  - **Writes:** camera FBX animations, plus `<name>.sequence.json`.
  - **Unreal:** the script builds a LevelSequence with CineCameraActors, a camera-cut track and skeletal animation tracks (`unreal.LevelSequenceEditorBlueprintLibrary` and `MovieSceneSequenceExtensions`).

- [ ] Tests:
  - `test_framing_mcu`: the head's projected height is 0.38 ± 0.04 of the frame.
  - `test_sequence_switches`: the scene camera at each shot's start frame is that shot's camera.
  - `test_otio_round_trip`: reading the file gives the names and durations.
  - `test_dialogue_keys`: mouth keys only inside spoken ranges, and blinks every 3.5 s ± 1 s.
- [ ] Implement, run, commit. Then review G39 and fix.

## G40: Crowds and variants

### Task 113: Variants on a shared skeleton

**Files:**
- Create `scripts/modules/agent/variants.py`.
- Test: `tests/python/agent/test_variants.py`.

**Interfaces:**
- `variants.outfit_set(armature, parts: Mapping[str, Sequence[bpy.types.Object]]) -> dict`.
  - **Slots:** `hair`, `top`, `bottom`, `shoes`, `accessory`, `body`.
  - Each part must be skinned to `armature` with vertex groups that are a subset of its bones; ValueError names the part.
- `variants.palette_variants(obj, palettes: Sequence[Mapping[str, RGB]] | int, *, regions: str = "MATERIAL", guide: style.Guide | None = None, seed: int = 0) -> list[bpy.types.Material]`.
  - **Regions:** `MATERIAL` (slot names) or `ID` (a `bake_groups` ID map).
  - **Recolour:** in Lab, keeping each texel's L*.
  - **Generated palettes** (an int): harmonious hue rotations, kept inside the guide's palette when given.
- `variants.body_morphs(body_obj, *, shapes: Sequence[str] = ("height", "weight", "muscle", "shoulders", "hips")) -> list[str]`: scaling regions from `rig.markers`, symmetric, as shape keys.
- `variants.generate(n: int, outfits: dict, *, seed: int = 0, join: bool = False, guide: style.Guide | None = None) -> list[bpy.types.Collection]` makes `n` combinations with no repeats, while there are enough. With `join`, each variant's parts are merged into one skinned mesh, influences ≤ 8.

- [ ] Tests:
  - `test_generate_deterministic`: 10 variants from the same seed are the same.
  - `test_joined_variant`: one mesh on the same armature, with ≤ 8 influences.
  - `test_palette_keeps_value`: L* within 2 per texel.
  - `test_body_morphs_symmetric`.
  - `test_bad_part`: a part with a foreign bone group raises ValueError naming it.
- [ ] Implement, run, commit.

### Task 114: Crowd LODs and vertex-animated crowds

**Files:**
- Modify `scripts/modules/agent/variants.py`.
- Test: `tests/python/agent/test_variants.py`.

**Interfaces:**
- `variants.crowd_lods(variant: bpy.types.Collection, *, ratios=(1.0, 0.4, 0.15)) -> list[bpy.types.Object]`: the joined mesh's `make_lods`, which keeps shape keys (G28).
- `variants.vat_crowd(variant_meshes: Sequence[bpy.types.Object], actions: Sequence[bpy.types.Action], *, fps: float = 30.0, out_dir: str) -> dict`.
  - Each action's evaluated vertex positions go through `vfx.export_vat`, stacked into one texture.
  - It returns `{"clips": {action: {"start_row", "frames"}}, "files": {...}}`.

- [ ] Tests:
  - `test_crowd_lods_keep_keys`.
  - `test_vat_round_trip`: `vfx.decode_vat` matches the evaluated positions within 1 mm at three frames of each clip.
- [ ] Implement, run, commit. Then review G40 (Tasks 113–114) and fix.

## G41: Large worlds

### Task 115: Lightmap UVs and HLOD proxies

**Files:**
- Modify `scripts/modules/agent/uv.py`: add `lightmap`.
- Create `scripts/modules/agent/export/hlod.py`.
- Modify `export/_unreal.py`: lightmap index and resolution.
- Test: `tests/python/agent/test_uv.py` and `tests/python/agent/test_hlod.py`.

**Interfaces:**
- `uv.lightmap(obj, *, uv_map: str = "Lightmap", resolution: int = 64, padding: int = 2, source: str | None = None) -> dict` returns `{"uv_map", "islands", "min_gap_texels", "utilization"}`.
  - **Islands:** copied from `source` (the active UV map), each rescaled to its world area.
  - **Packing:** with `padding` texels at `resolution`, no overlaps. The map goes second in the UV list.
- `hlod.merge_proxy(objects, *, ratio: float = 0.1, bake_size: int = 1024, name: str = "HLOD") -> bpy.types.Object`.
  - **Mesh:** joined copies, voxel-remeshed and closed, then collapse-decimated to `ratio` of the source triangles.
  - **Texture:** `uv.unwrap`, then the base colour baked from the sources (`ingest.texture.transfer`). One material.
- **Export:** the Unreal script sets `light_map_coordinate_index=1` and `light_map_resolution` from the manifest when a `Lightmap` UV map exists.

- [ ] Tests:
  - `test_lightmap_uv`: `uv.overlaps` is 0, every gap between islands is ≥ `padding` texels at 64, and the map is index 1.
  - `test_hlod_proxy`:
    - triangles = `ratio` × source ± 5 %, one material;
    - a front CLAY snapshot's silhouette IoU against the sources is ≥ 0.9;
    - the mean ΔE of the baked colour is < 5.
- [ ] Implement, run, commit.

### Task 116: Impostors and the placement export

**Files:**
- Create `scripts/modules/agent/export/impostor.py` and `export/layout.py`.
- Modify `export/_unreal.py`: add `layout_script`.
- Test: `tests/python/agent/test_impostor.py` and `test_layout.py`.

**Interfaces:**
- `impostor.octahedral(objects, *, frames: int = 8, size: int = 2048, hemisphere: bool = False, out_dir: str, name: str) -> dict` returns `{"files": {"BaseColor", "Normal", "Depth"}, "frames", "card": obj}`.
  - **Views:** `frames` × `frames` views on an octahedral map, rendered through `snapshot.gbuffer`.
  - **Base colour:** from each object's base-colour image or colour, through `corner_values`.
  - **Normals and depth:** normals from the buffer in world space; depth normalised to the bounding sphere.
- `layout.export_layout(objects_or_collection, filepath: str, *, target: str = "UE5", cell_size: float = 128.0) -> dict` returns `{"assets": {name: count}, "placements": [{"asset", "transform", "cell"}]}`.
  - **Asset:** a collection instance's instanced collection, else the object's mesh name.
  - **Transform:** in engine axes and units.
  - **Unreal:** the script spawns one HISM component per asset (`unreal.HierarchicalInstancedStaticMeshComponent`) on an actor per cell, with assets loaded from the manifest folder.

- [ ] Tests:
  - `test_impostor_views`: the frame looking straight down the +Y axis matches a direct `gbuffer` render of that view with silhouette IoU ≥ 0.95.
  - `test_layout_axes`: an instance at Blender (1, 2, 3), rotated 90° about Z, converts as `_to_engine` does; cells are floor(position / cell_size).
  - `test_layout_script_compiles`.
- [ ] Implement, run, commit. Then review G41 (Tasks 115–116) and fix.

## G42: Stylized nature

### Task 117: Painted leaves, faceted rocks, terraces, water

**Files:**
- Create `scripts/modules/agent/foliage/textures.py`, `scripts/modules/agent/rocks.py` and `scripts/modules/agent/water.py`.
- Modify `scripts/modules/agent/terrain.py`: add `terrace` and `flow_map`.
- Test: `tests/python/agent/test_nature.py`.

**Interfaces:**
- `foliage.textures.leaf_atlas(kind: str = "ROUND", cells=(2, 2), size: int = 1024, *, base=(0.18, 0.42, 0.16), tip=(0.55, 0.75, 0.3), seed: int = 0, filepath: str | None = None) -> np.ndarray` returns painted leaf clusters with alpha and a base-to-tip gradient, one cluster per cell, in the layout `build_tree`'s `leaf_atlas` uses.
  - **Kinds:** `ROUND`, `MAPLE`, `NEEDLE`, `BLOSSOM`.
- `rocks.rock(kind: str = "BOULDER", *, size=(1.0, 1.0, 0.8), facets: int = 24, chisel: float = 0.3, seed: int = 0, name: str = "Rock") -> bpy.types.Object`.
  - **Kinds:** `BOULDER`, `CLIFF`, `SLAB`.
  - **Shape:** the convex hull of seeded points, then `facets` planar cuts (`bmesh.ops.bisect_plane` with clear outer), with each cut's depth = `chisel` × the radius × a random share.
  - **Shading:** soft custom normals (`normals.from_proxy("ELLIPSOID")`).
  - **UVs:** box projection per facet.
- `terrain.terrace(hf, *, steps: int = 8, sharpness: float = 0.7) -> Heightfield` makes stylized stepped cliffs.
- `terrain.flow_map(hf, eroded_maps: Mapping[str, np.ndarray] | None = None) -> np.ndarray` returns (H, W, 2) unit vectors downhill, smoothed. Where `masks()`' flow is present, it follows the flow.
- `water.river(hf, *, threshold: float = 0.6, width: float = 6.0, depth: float = 0.5, name: str = "River") -> tuple[bpy.types.Object, dict]` returns the river surface and `{"flow": path, "shore": path}`.
  - **Course:** traced from the flow mask above `threshold`.
  - **Mesh:** a strip with v along the flow.
  - **Textures:** a flow-map PNG, and a shoreline mask PNG (1 at the bank, 0 at the centre) for foam.

- [ ] Tests:
  - `test_leaf_atlas`: alpha coverage per cell between 0.3 and 0.8, and green rises from base to tip.
  - `test_rock_facets`:
    - face-normal clustering finds `facets` ± 30 % planar regions;
    - watertight (`health.report`);
    - deterministic.
  - `test_terrace_steps`: the height histogram has `steps` peaks.
  - `test_flow_downhill`: the flow · (−∇h) > 0 on 95 % of river texels.
  - `test_shore_mask`: 1 at the bank and 0 at the centre ± 0.05.
- [ ] Implement, run, commit. Then review G42 and fix.

## G43: Gameplay metadata

### Task 118: Ledges, climbable surfaces, grapple points, vaults, tags

**Files:**
- Create `scripts/modules/agent/gameplay.py`.
- Test: `tests/python/agent/test_gameplay.py`.

**Interfaces:**
- `gameplay.ledges(objects, *, min_length: float = 0.5, min_drop: float = 1.5, clearance: float = 1.0) -> list[dict]`. Each `{"start", "end", "normal", "object"}` is a convex horizontal edge with:
  - a walkable face above it (normal·up > cos 35°) with `clearance` of free space;
  - a drop of at least `min_drop` below, by ray test.
- `gameplay.climbable(objects, *, min_height: float = 2.0, max_overhang: float = 10.0, attribute: str = "climbable") -> int`: a face bool on near-vertical faces (within `max_overhang`° past vertical) belonging to walls at least `min_height` tall. It returns the face count.
- `gameplay.grapple_points(objects, *, min_height: float = 4.0, spacing: float = 8.0, from_ground: float = 1.7, samples: int = 64, seed: int = 0) -> list[dict]`.
  - Anchors on roof edges, corners and poles above `min_height`, spaced ≥ `spacing`.
  - Each is visible by ray test from at least one of `samples` ground points within 30 m.
  - Each is `{"position", "normal", "visible_from": n}`.
- `gameplay.vaults(objects, *, heights=(0.5, 1.3), max_depth: float = 1.0) -> list[dict]`.
- `gameplay.tag(obj, kind: str, **data) -> None` stores `obj["agent_gameplay"]`.
  - **Kinds:** `INTERACTABLE`, `NAV_BLOCKER`, `COVER`, `SPAWN`, `TRIGGER`.
- `gameplay.export_gameplay(objects, filepath, *, target: str = "UE5") -> dict` writes everything in engine axes and units. It is a contract for game code; the doc string states the schema.

- [ ] Tests:
  - `test_roof_ledges`: a 10 m box building gives 4 roof ledges and none at its base.
  - `test_grapple_points`: roof corners are found, spaced ≥ `spacing`, each visible from the street.
  - `test_vaults`: a 1 m wall is found, a 3 m wall is not.
  - `test_ledges_on_parented_building` (Review Focus 3).
  - `test_export_axes`.
- [ ] Implement, run, commit. Then review G43 and fix.

## G44: Vehicles

### Task 119: Vehicle rig and report

**Files:**
- Create `scripts/modules/agent/vehicle.py`.
- Test: `tests/python/agent/test_vehicle.py`. The test car is built from `shapes`: a box body plus 4 tube wheels.

**Interfaces:**
- `vehicle.find_wheels(obj_or_parts, *, forward=(0, -1, 0)) -> list[dict]`. Each is `{"part", "center", "radius", "width", "axle", "slot"}`.
  - **Detection:** loose parts or objects whose shape is a near-cylinder (two principal extents equal within 10 %, the third smaller) in the lower 40 % of the vehicle.
  - **Slots** `FL`, `FR`, `RL`, `RR` come from `forward` and up. Six-wheel vehicles add `ML` and `MR`.
- `vehicle.rig(body, wheels: Sequence[dict] | None = None, *, doors: Sequence[bpy.types.Object] = (), forward=(0, -1, 0), name: str | None = None) -> bpy.types.Object` makes the armature.
  - **Bones:** `root`, `body`, `wheel_<slot>` at each wheel's centre with its axis along the axle, and `door_<i>` at each door's hinge (its bounding box's forward-most vertical edge).
  - **Skinning:** each part is weighted 1.0 to its bone.
- `vehicle.report(armature, *, density: float = 150.0) -> dict` returns `{"wheelbase", "track_front", "track_rear", "wheel_radius", "wheel_width", "mass", "center_of_mass"}`. Mass is the closed volume × `density`. It's for a ChaosWheeledVehicle setup; the JSON goes with the export.

- [ ] Tests:
  - `test_find_four_wheels`: slots by position, centres within 1 mm, axles within 1°.
  - `test_rig_weights`: each wheel's vertices are 1.0 on their bone.
  - `test_report_wheelbase`: the distance between axles ± 1 mm.
  - `test_rig_rotated_car` (Review Focus 3): a car turned 30° about Z gives the same slots.
- [ ] Implement, run, commit. Then review G44 and fix.

## G45: Asset library

### Task 120: Catalog, tags, local search

**Files:**
- Create `scripts/modules/agent/library.py`.
- Modify `tools/agent/mcp_server/blmcp/tools/`: add the tool `agent_library_search`.
- Test: `tests/python/agent/test_library.py`.

**Interfaces:**
- `Library(root: str)`:
  - **Root folder:** holds `index.json`, `blender_assets.cats.txt`, `assets/<name>.blend` and `thumbs/<name>.png`.
  - `add(objects_or_collection, *, name: str, kind: str, tags: Sequence[str] = (), description: str = "", catalog: str | None = None) -> dict`:
    - marks the assets and writes them with `bpy.data.libraries.write`;
    - makes a TOON thumbnail;
    - records `triangles`, `bounds`, `materials`, the images it depends on, and a geometry hash. The hash rejects duplicates.
  - `search(query: str = "", *, kind: str | None = None, tags: Sequence[str] = (), max_triangles: int | None = None, size: tuple[float, float] | None = None, limit: int = 20) -> list[dict]` ranks by TF-IDF over name, tags and description, then the filters.
  - `similar(entry_or_objects, *, k: int = 5) -> list[dict]` compares bounding-box ratios and silhouette Hu moments.
  - `load(name: str, *, link: bool = True) -> bpy.types.Collection`.
  - `remove(name: str) -> None`.
- `agent_library_search(root, query, kind, tags, limit)`.

- [ ] Tests:
  - `test_add_and_search`: 5 assets; "street lamp" ranks the street lamp first; kind and tag filters work.
  - `test_duplicate_rejected`: the same geometry again raises ValueError naming the existing entry.
  - `test_load_links`.
  - `test_catalog_readable`: Blender's asset catalog parser reads the file (a library preference pointed at the root, then `bpy.ops.asset.catalogs_save` round-trips).
  - mcp_smoke runs a search.
- [ ] Implement, run, commit. Then review G45 and fix.

## G46: Engine round-trip

### Task 121: Import into UE and read back what the engine has

**Files:**
- Create `tools/agent/unreal/roundtrip.py`.
- Create `tools/agent/unreal/roundtrip_ue.py`, which runs in UE.
- Modify `export/engines.py`: `verify(manifest, *, unreal: bool = False)`, additive.
- Extend `tools/agent/validate_gap5_ue.py` (`--only roundtrip`).

**Interfaces:**
- `roundtrip.run(manifest_path: str, *, project: Path | None = None, render: bool = False) -> dict`:
  - runs the export's Unreal import script, then `roundtrip_ue.py`, in one headless UE run;
  - writes `roundtrip.json`, holding:
    - per LOD: triangles, bounds (cm), morph targets;
    - bones, sockets, materials and their parameters, collision, physics bodies, notifies, the overlay material, lightmap settings, and the springs data asset;
  - compares each field with the manifest and returns `{"passed", "mismatches": [{"field", "expected", "got"}], "render": path | None}`.
- **Render:** with `render=True` (when offscreen works), a front HighResShot is placed beside Blender's TOON snapshot on a `snapshot.sheet`.
- `verify(unreal=True)` calls `roundtrip.run` and merges its mismatches into the report.

- [ ] Tests:
  - `test_roundtrip_compare` (unit, no UE): with fixture JSONs, an equal pair passes and a changed triangle count is reported.
  - `validate_gap5_ue.py --only roundtrip` (UE, run alone), with zero mismatches for:
    - a static prop with LODs, collision and a lightmap;
    - a skinned toon character with morphs, springs, physics and events.
- [ ] Implement, run, commit. Then review G46 and fix.

---

# Close

### Task 122: Docs, real-asset validation, review, handover

- [ ] Add the new modules to `agent.SUBMODULES`. Check that `agent.docs()`, `agent_api_rst.py` and `test_api_rst` cover them and their declared result keys.
- [ ] Update `doc/agent/README.md`:
  - module rows;
  - the new MCP tools (`agent_toon_snapshot`, `agent_style_check`, `agent_library_search`);
  - the UE tooling and its environment variables;
  - "The fifth gap list" status.

  Known limits:
  - the TOON view has no anti-aliasing;
  - facade styles are two;
  - organic road networks are perturbed grids;
  - the physics-asset and montage fallbacks, if their rulings were taken.

  Update the MCP server's instructions text to match.
- [ ] Finish `tools/agent/validate_gap5.py` (Blender) and `validate_gap5_ue.py` (UE, run alone). Record the results in `validation.md`:
  - a ResonantHorizon character, on scratch copies, through: toon setup, eyes, anime shapes, hair data, details, LODs with keys, physics, springs, an attack with events, export, and the UE round-trip;
  - the Phase C district and an interior;
  - the step timings, and the `style.check` report against a guide built with `palette_from_images` from the character's concept art.
- [ ] Run a whole-branch review (`feature-dev:code-reviewer`) of the phases not yet merged. Fix what is high priority.
- [ ] Run the full suite with `AGENT_CHECK_RESULTS=1`, `mcp_smoke.py` and `typecheck.sh`, then build and install. Update memory (project, bugs, API notes, UE facts). Hand over, and ask Brandon whether to merge.

## Execution notes

- **Order:** Phase A, B, C, D, then the close, in task order. Each gap ends with a `feature-dev:code-reviewer` pass on that gap's files.
- **Phases ship on their own.** At the end of each phase:
  - run the full suite, typecheck, build and install, and that phase's validation;
  - run a review of the whole phase;
  - ask Brandon whether to merge the phase into local `main`. With 39 tasks, one branch held to the end would be too large to review well.
- **C++:**
  - Task 84 is the only Blender C++ change: `tools/agent/build.sh`, then `install.sh`.
  - Task 109 is the only Unreal C++: built by UBT inside the scratch project, never inside `~/UE5.9-src`.
- **Running things:**
  - Heavy validations and every UE run go alone, never next to the suite or each other. UE takes 10–20 GB; this machine has 60 GB, shared with other sessions.
  - Tests that start bridges or jobs use private ports and private job folders, never 9876 or 9877.
- **Other projects:** Gemini works in ResonantHorizon, and Wanderlight is Brandon's game. Read their assets only from scratch copies, and edit nothing in either.
- **Discovery steps** (Tasks 88, 107, 111, 112) record what UE 5.9's Python can reach in the decisions doc before building on it. Their fallbacks are already ruled here; use them only if discovery shows the plan's API is missing, and ledger the ruling.
