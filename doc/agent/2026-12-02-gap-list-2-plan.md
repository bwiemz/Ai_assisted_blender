# BlenderAgent, gap list 2: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close Brandon's second gap list, "Specialized Asset & Environment Tools Missing in Blender", in BlenderAgent. Each gap gets a headless, measurable toolkit an agent can drive over MCP, built for anime game assets.

**Architecture:** Same three layers as the first plan ([2026-12-01-blender-agent-plan.md](2026-12-01-blender-agent-plan.md)):
- New native kernels go into `_agent`: XPBD solver, 2D texture kernels, bake extensions, erosion, voxel hulls and region extraction.
- New workflow modules go into `agent`, listed in `agent.SUBMODULES` so `agent.docs()`, the RST reference and MCP's doc tools reach them.
- No new MCP tools are needed: every module is reached through `execute_blender_code` and the API reference.

Bundled libraries are used where 5.3 already ships them:
- `pxr` for USD;
- `MaterialX` for shader documents;
- `io_anim_bvh` and `io_scene_fbx` for mocap and engine files;
- the Mesh Cache modifier (PC2) and the GN Import PLY node for cache playback;
- Cycles for billboards and flipbooks.

**Tech Stack:**
- Blender 5.3.0 C++ (BLI BVH, KD-tree, `threading::parallel_for`) and the CPython C-API;
- Python 3.13 with the bundled numpy, `pxr` and `MaterialX`;
- unittest.

**Spec:** the pasted list (2026-12-01) and its ten rows. Quoted capability claims are the target; each task's tests pin what "closed" means:
1. 2D pattern garments (Marvelous / CLO): panels, seams, fabric tension and shrinkage, draping layered outfits on an avatar.
2. Tiling 2D texture graphs (Designer): fixed-resolution tiling graphs, tile sampler, flood fill, slope blur, parameterised packages with sliders in engines.
3. Interactive baking (Marmoset): live previews, bake groups by name without exploding, a cage view, skew maps.
4. Terrain and erosion (Gaea / World Machine): hydraulic, thermal and sediment erosion into 16-bit heightmaps, with flow, deposition and slope masks.
5. Foliage and wind (SpeedTree): growth rules, LOD and billboard chains, junction blending, trunk/branch/leaf wind weights for engines.
6. VFX and procedural scale (Houdini): multi-solver sims with per-frame disk caches, a compiled VEX-like attribute language, a PDG-like batch graph.
7. Mocap (MotionBuilder / Cascadeur): characterisation and retargeting across mismatched rigs and stylised proportions, take splicing, physics and ballistic posing.
8. Game-engine export hub: UE scale and axes, root bone, split animation exports, LOD chains, collision hulls, sockets, MaterialX.
9. USD: multi-artist layering, variant sets, Hydra lookdev.
10. Dense meshes and massive scenes: edit-mode cost on dense meshes, scenes with thousands of linked assets and rigs.

## Global Constraints

- Everything in the first plan's Global Constraints still holds:
  - worktree W and branch `feat/agent-toolkit`;
  - never write to the stock install, config, `~/.local/bin/blender` or the `blender` MCP entry; never bind 9876 or 9877 in tests;
  - `blender::agent` C++ that validates and raises `TypeError` or `ValueError`;
  - typed, ruff-clean and basedpyright-clean Python, with no dependency beyond what Blender bundles;
  - every public function has a docstring;
  - determinism with `seed`;
  - commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Engine conventions are stated per export, never assumed:
  - Unreal: centimetres, Z up, X forward, `SOCKET_` / `UCX_` / `UBX_` / `USP_` / `UCP_` prefixes, landscape Z scale = range in cm / 512.
  - Unity: metres, Y up, Mask Map = R metal, G AO, B detail mask, A smoothness.
  - Godot: glTF, metres, Y up, ORM.
- What could not be checked here is said in the docs. Example: the engine import itself; no engine runs in the tests.
- Wanderlight assets are read-only: copy them to scratch first.
- Performance claims come from a timed run on this machine (Ryzen 7 9800X3D, 16 threads) and are recorded in `doc/agent/validation.md`.

## Review Focus

1. **Degenerate inputs**: a panel with fewer than 3 points or self-crossing outline; a seam between edges of different lengths; a graph cycle; an empty mask; a mocap take shorter than the blend; an action on bones the rig lacks. Each must raise `ValueError` naming the input. Tests in Tasks 27, 30, 41, 43.
2. **Transforms**: an avatar, a collider, a low/high pair or a rig that is rotated, scaled or parented. World space must be honoured. Tests in Tasks 28, 33, 41, 45.
3. **Tiling**: every 2D texture op and generator must wrap. Test: shifting the evaluation domain by half a tile equals `np.roll` of the output (Task 30).
4. **Engine round trips**: after an export, re-importing into a scratch scene must show the scale, axes, names and counts the manifest claims (Task 46).
5. **Scale**: a 1 M-face mesh in region editing (Task 48); 20 k garment particles × 400 steps in under 60 s (Task 26); a 2049² erosion in under 30 s (Task 35).

---

## G1 — Pattern garments

### Task 26: XPBD solver core (C++)

**Files:** Create `source/blender/python/agent/agent_xpbd.cc`; modify `CMakeLists.txt` and `agent_py_module.{hh,cc}`. Test: `tests/python/agent/test_xpbd.py`.

**Interfaces:**
- Produces `_agent.xpbd_solve(positions, inv_mass, *, edges, edge_rest, edge_compliance, bends=None, bend_rest=None, bend_compliance=0.0, attach=None, attach_rest=None, attach_compliance=0.0, attach_ramp=0, pins=None, pin_targets=None, colliders=(), thickness=0.005, friction=0.3, self_radius=0.0, gravity=(0,0,-9.81), dt=1/60, substeps=10, steps=60, damping=0.01, velocities=None) -> dict`.
  - `positions` is a writable float32 buffer, updated in place.
  - Each collider is `(positions float32 (V*3), tris int32 (T*3))` in world space, or the same with `end_positions` for one moving over the steps.
  - The dict holds: `steps`, `max_edge_strain`, `mean_edge_strain`, `max_attach_gap`, `min_collider_distance`, `penetrations`, `seconds`.
- The solver is small-step XPBD: one iteration per substep. Constraints are greedy graph-coloured, and each colour runs in `parallel_for`.
- Bending is the distance between the two wing vertices of each interior edge.
- `attach` pairs pull to `attach_rest`. Their compliance ramps from loose to the given value over `attach_ramp` steps; this is the sewing.
- Collisions:
  - Colliders: nearest-surface projection by BVH, out to `thickness` along the face normal, then Coulomb friction.
  - Self-collision: a spatial hash with radius `self_radius`; 1-ring neighbours are skipped.

- [ ] Test `test_hanging_cloth_stretch_is_bounded`: a 30×30 grid pinned on one row falls; the max edge strain stays within 5%, and the lowest row has dropped.
- [ ] Test `test_attach_pulls_pairs_together`: two strips with attach pairs 0.2 m apart close to within 2 mm.
- [ ] Test `test_collider_keeps_points_outside`: cloth dropped onto a rotated, scaled sphere collider. No vertex ends inside the sphere's radius minus half the thickness.
- [ ] Test `test_self_collision_separates_layers`: two stacked sheets dropped on a plane stay at least `self_radius` apart.
- [ ] Test `test_deterministic`: two runs give identical bytes.
- [ ] Test `test_bad_arguments`: wrong lengths, an index out of range, negative compliance, `substeps < 1`. Each raises `ValueError` naming the argument.
- [ ] Test `test_speed`: 20 k particles × 400 steps (substeps 10) take under 60 s. This is skipped, with a printed message, when built in debug.
- [ ] Implement, build, install, run `test_xpbd`, and commit.

### Task 27: Pattern panels, seams, triangulation, SVG

**Files:** Create `scripts/modules/agent/garment/__init__.py` and `pattern.py`. Test: `tests/python/agent/test_garment_pattern.py`.

**Interfaces:**
- Produces:
  - `Panel(name, outline: Sequence[tuple[float,float]] (metres, CCW), grain: float = 0.0, fabric: str = "cotton")`;
  - `Seam(a: str, a_edge: tuple[int,int], b: str, b_edge: tuple[int,int], reverse: bool = True)`. Edges are outline vertex index ranges, walked CCW from start to end.
  - `build_pattern(panels, seams, *, edge_length=0.015, name="Garment") -> bpy.types.Object`.
- `build_pattern` makes one mesh with:
  - a vertex group per panel;
  - UV map `Pattern`: pattern metres normalised into 0..1 by the largest side, with uniform scale;
  - a float2 point attribute `pattern_co` in metres;
  - an int point attribute `panel`;
  - a custom property `agent_seams`: a list of vertex pairs.
- Seam edges are resampled to the same count by arc length. Interiors are filled by `mathutils.geometry.delaunay_2d_cdt` with jittered grid points at `edge_length`.
- Templates:
  - `skirt(waist, hip, length, flare=0.3, panels=2)`;
  - `top(chest, waist, length, neck=..., armhole=...)`;
  - `sleeve(upper_arm, wrist, length)`;
  - `pants(waist, hip, inseam, outseam, ...)`.

  Each returns `(panels, seams)`.
- `to_svg(panels, seams, filepath) -> Path`: the pattern sheet, with seams numbered.

- [ ] Test `test_triangulation_area_matches_outline`: the triangle areas sum to the shoelace area within 1%.
- [ ] Test `test_seam_counts_match`: every seam pair has equal vertex counts, and both sides' arc lengths match the drawn edge lengths.
- [ ] Test `test_uv_is_pattern`: the UVs are proportional to `pattern_co`, with one scale for all panels.
- [ ] Test `test_bad_panels`: fewer than 3 points, a self-crossing outline, a seam edge index out of range, an unknown panel name. Each raises `ValueError`.
- [ ] Test `test_templates_build`: each template builds, and its seams join edges of near-equal length (ratio between 0.95 and 1.05 unless the template eases on purpose, with the ease documented).
- [ ] Test `test_svg_written`: the file parses as XML and has one path per panel.
- [ ] Implement, run, commit.

### Task 28: Arrangement, fabrics, draping, layering, binding

**Files:** Create `scripts/modules/agent/garment/fabric.py` and `drape.py`. Test: `tests/python/agent/test_garment_drape.py`.

**Interfaces:**
- Consumes `_agent.xpbd_solve` and `build_pattern`.
- Produces:
  - `FABRICS: dict[str, Fabric]`: cotton, denim, silk, chiffon, leather, wool, knit. Each `Fabric` has `stretch_warp`, `stretch_weft`, `shear`, `bend`, `density` (kg/m²), `thickness`, `friction`, `shrink_warp`, `shrink_weft` and `damping`.
  - `arrange(garment, panel, *, around: Object, axis_from: Vector, axis_to: Vector, side: float (radians around the axis, 0 = front), clearance=0.03, height: float = 0.0)`: wraps one panel onto a cylinder fitted around the avatar between two world points. The cylinder's radius comes from BVH rays and is padded by `clearance`.
  - `arrange_humanoid(garment, armature, avatar, slots: Mapping[str, str])`, with slots `torso_front`, `torso_back`, `hips_front`, `hips_back`, `sleeve_l`, `sleeve_r`, `leg_l_front` and so on, read from UE mannequin bone names.
  - `drape(garment, avatar, *, colliders=(), layer=0, sew_steps=120, settle_steps=180, gravity=9.81, substeps=10, fabric=None (per-panel from Panel.fabric)) -> dict`. Draped positions go to the mesh, and the dict is the solver report plus `seam_gap_max`.
  - `weld_seams(garment) -> int`: merges the seam pairs at their midpoints and returns how many were merged. UV seams are kept.
  - `bind_to_avatar(garment, avatar, armature, *, smooth=2)`: copies weights from the nearest body surface, smooths them, and adds an Armature modifier.
- Rest lengths come from `pattern_co`, scaled by `1 - shrink` along the grain (warp) and across it (weft). Stretch compliance blends warp, weft and shear by the edge's angle to the grain.
- Layering: lower-layer garments in `colliders` become colliders with `thickness × (layer + 1)`.

- [ ] Test `test_skirt_drapes_on_body`: a two-panel skirt on a capsule "body" (rotated 10°, scale 1.2), sewn and settled. Requirements:
  - max seam gap below 3 mm;
  - no vertex inside the body;
  - the hem below the waist;
  - mean strain within 5%.
- [ ] Test `test_shrink_tightens`: a top with `shrink_weft` 0.1 ends with a smaller mean distance to the body than with 0.
- [ ] Test `test_layers_do_not_interpenetrate`: a shirt (layer 0) then a vest (layer 1). Each vest vertex stays outside the shirt by at least half the thickness.
- [ ] Test `test_weld_and_bind`: after the weld, the garment is one connected piece, and its weights follow the body's bones. Posing the armature moves the garment with the body: the max distance change to the body is under 2 cm.
- [ ] Implement, run, commit. Then review G1, fix, and record lessons.

## G2 — Tiling texture graphs

### Task 29: 2D texture kernels (C++)

**Files:** Create `source/blender/python/agent/agent_tex2d.cc`. Test: `tests/python/agent/test_tex2d.py`.

**Interfaces:** All functions take and return row-major float32 (H, W[, C]) buffers with periodic (wrap) boundaries.
- `_agent.tex_tile_sample(width, height, pattern (h,w) buffer, *, x_count, y_count, scale, scale_random, rotation_random, offset_random, position_random, mask_probability, luminance_random, seed, blend: "MAX"|"ADD"|"ALPHA") -> bytes` (H*W float32).
- `_agent.tex_flood_fill(mask (H*W float32), width, height, *, threshold=0.5) -> dict` with:
  - `ids` (int32);
  - `count`;
  - `random` (float32 per pixel, one value per island, seeded);
  - `bbox_uv` (float32 ×2: the position within the island's wrapped bounding box);
  - `size` (float32: island pixel count / total).
- `_agent.tex_slope_blur(image, slope, width, height, *, intensity, samples, mode: "BLUR"|"MIN"|"MAX") -> bytes`.
- `_agent.tex_distance(mask, width, height, *, max_distance) -> bytes`: a wrapped Euclidean distance, in pixels.
- `_agent.tex_noise(width, height, *, kind: "PERLIN"|"CELLS_F1"|"CELLS_F2"|"CELLS_F2F1"|"CELL_ID", scale: int, octaves, roughness, seed) -> bytes`. Periodic because the lattice wraps at `scale`.

- [ ] Tests:
  - `test_noise_is_periodic`: a different `seed` changes the output, the same seed gives the same output, and the left/right and top/bottom seams wrap. The mean |Δ| across a seam is at most 1.5× the interior mean |Δ|.
  - `test_tile_sampler_count_and_wrap`: a disc pattern 4×4 with no randomness gives 16 equal blobs, one blob crossing the edge wraps, and mask probability 0.5 drops about half of them.
  - `test_flood_fill_wraps`: a ring of islands touching the image edges counts wrapped islands once; ids are stable for the same input.
  - `test_slope_blur_moves_along_gradient`.
  - `test_distance_wraps`.
  - `test_bad_sizes`.
- [ ] Implement, build, run, commit.

### Task 30: Graph engine, node library, outputs, packages

**Files:** Create `scripts/modules/agent/texgraph/__init__.py`, `graph.py`, `ops.py` and `package.py`. Test: `tests/python/agent/test_texgraph.py`.

**Interfaces:**
- Produces:
  - `evaluate(graph: Mapping, *, size: int | None = None, params: Mapping | None = None) -> dict[str, np.ndarray]`. The graph is JSON-able:
    - `{"size", "seed", "params": {name: {"default", "min", "max", "doc"}}, "nodes": {id: {"op", ...fields, inputs by id}}, "outputs": {"basecolor"|"normal"|"height"|"roughness"|"metallic"|"ao"|"opacity"|"emissive"|<any>: node id}}`.
    - A field value `"$name"` reads a parameter.
  - `OPS`: a mapping of op name to a docstring'd function.
  - `describe_ops() -> str`.
  - `write_outputs(results, out_dir, *, bit_depth=16) -> dict[str, Path]`.
  - `to_material(results_or_paths, name) -> bpy.types.Material`: tiling image textures into a Principled BSDF, with the normal map in OpenGL convention.
  - `export_package(graph, out_dir, *, presets: Mapping[str, Mapping] = {}, size=None, engines=("UE5","UNITY","GODOT")) -> Path`. It writes:
    - `graph.json`;
    - one folder of maps per preset;
    - `material.mtlx`: MaterialX `standard_surface` with an interface of runtime sliders (`tint`, `roughness_scale`, `roughness_offset`, `normal_strength`, `height_scale`, `tiling`);
    - per-engine texture sets via `agent.texture.pack`;
    - `package.json`, which lists which parameters are runtime sliders and which need a re-bake.
- The node library:
  - generators: `uniform`, `noise`, `cells`, `bricks`, `tiles`, `shape`, `gradient`, `checker`, `white_noise`;
  - pattern: `tile_sampler`, `flood_fill`, `flood_fill_random`, `flood_fill_gradient`;
  - filters: `blur`, `slope_blur`, `directional_blur`, `warp`, `directional_warp`, `transform`, `levels`, `curve`, `invert`, `clamp`, `histogram_scan`, `histogram_range`, `edge_detect`, `distance`, `bevel`, `blend` (copy, add, subtract, multiply, screen, overlay, min, max, switch; with opacity and mask), `gradient_map`, `hsl`;
  - material: `height_to_normal` (OpenGL or DirectX), `height_to_ao`, `normal_to_curvature`, `height_blend`.

- [ ] Test `test_every_op_tiles`: for every generator and filter, evaluating the graph on a domain shifted by half a tile equals `np.roll` of the output, within 1e-4. Generators take an `offset` field for this.
- [ ] Test `test_params_drive_output`: changing `$brick_count` changes the number of flood-fill islands to match.
- [ ] Test `test_cycle_and_unknown_op_raise`.
- [ ] Test `test_normal_from_height_matches_analytic`: a sine height gives the analytic normal within 2°.
- [ ] Test `test_package`:
  - `graph.json` round-trips to the same maps;
  - `material.mtlx` validates with `MaterialX.Document.validate()` and exposes its six sliders;
  - each engine's files are present.
- [ ] Ship three example graphs in `texgraph/examples/`: `stone_tiles.json`, `wood_planks.json` and `anime_grass.json`. Test `test_examples_evaluate`: each evaluates at 256 with no NaN.
- [ ] Implement, run, commit. Then review G2 and fix.

## G3 — Interactive baking

### Task 31: Baker extensions (C++)

**Files:** Modify `agent_mesh_maps.cc`, and `agent_uv_raster.{hh,cc}` if needed. Test: extend `tests/python/agent/test_mesh_maps.py`.

**Interfaces:**
- `_agent.bake_mesh_maps` gains these keywords:
  - `cage_positions` (float32 V×3 world-space, the low's topology): a ray goes from the cage point toward the low point;
  - `skew` (float32 per low corner, 0..1): ray direction = normalize(lerp(interpolated smooth normal, face normal, skew));
  - `high_ids` (int32 per high triangle) for the `ID` map;
  - `high_colors` (float32 per high corner ×4) for `COLOR`.
- New maps: `MISSED` (1 where no hit), `ID` (a distinct colour per id, golden-ratio hues) and `COLOR`.
- With `padding=0`, uncovered texels stay NaN, so Python can composite several lows.
- `_agent.uv_dilate(pixels, width, height, channels, padding) -> bytes` fills NaN texels from their nearest covered texels.

- [ ] Test `test_cage_mesh_reaches_where_push_misses`: one low vertex's cage is pulled far out. An auto push misses a tall high spike (MISSED > 0 there); the explicit cage hits it.
- [ ] Test `test_skew_straightens_projection`: a flat low quad with smoothed bevel normals over a high carrying a vertical pillar. With `skew` 1 on the flat part, the pillar's baked footprint lands within 1 texel of its true UV position; with skew 0 it is offset.
- [ ] Tests:
  - `test_id_and_color_maps`;
  - `test_padding_zero_leaves_nan`;
  - `test_uv_dilate_fills_from_nearest`.
- [ ] Implement, build, run, commit.

### Task 32: Bake groups, previews, cage view

**Files:** Create `scripts/modules/agent/texture/bake_groups.py`; export it from `agent.texture`. Test: `tests/python/agent/test_bake_groups.py`.

**Interfaces:**
- Produces:
  - `match_groups(objects, *, low_suffixes=("_low","_lo",".low"), high_suffixes=("_high","_hi",".high")) -> dict[str, BakeGroup]`. `BakeGroup` has `name`, `lows`, `highs` and `cage` (an object `<base>_cage`, if present).
  - `bake_groups(groups, *, size=2048, maps=..., uv_map=None, samples=64, cage_extrusion="AUTO", skew: float | str (vertex group or attribute name) = 0.0, preview=False, name, out_dir) -> dict[str, Image]`:
    - Each group's lows ray-cast only their own highs; the joined, evaluated highs are taken in world space.
    - All lows are baked into one shared image set, composited by coverage, then padded once.
    - `preview=True` bakes at `size // 4` with 4 samples, and records the time in each image's `agent_mesh_map`.
  - `cage_view(group, *, size=512, views=("FRONT","SIDE","TOP")) -> Path`: a snapshot sheet of the low with the cage as wire. Faces are coloured by their share of missed rays, from a quick MISSED bake.
- [ ] Test `test_groups_do_not_bleed`: two groups overlap in space, a bumpy plane and a bevelled cube. Each low's tangent normal shows only its own high's detail. The same scene baked as one group does bleed, which proves grouping matters.
- [ ] Test `test_match_by_name`: suffix variants, a missing high, and a high without a low. The two missing cases raise `ValueError` that lists the unmatched names.
- [ ] Test `test_preview_is_quick_and_consistent`: the preview maps, upscaled, are within a tolerance of the full maps, and the preview ran faster.
- [ ] Test `test_cage_view_written`.
- [ ] Implement, run, commit. Then review G3 and fix.

## G4 — Terrain and erosion

### Task 33: Erosion and flow kernels (C++)

**Files:** Create `source/blender/python/agent/agent_terrain.cc`. Test: `tests/python/agent/test_terrain_kernels.py`.

**Interfaces:**
- `_agent.terrain_hydraulic(height (H*W float32, writable), width, height, *, cell_size, droplets, max_steps, inertia, capacity, min_slope, erode, deposit, evaporate, gravity, radius, seed) -> dict`.
  - Droplet erosion with brush radius `radius`.
  - Returns `flow`, `erosion`, `deposition` (float32 bytes) and `sediment_left`.
- `_agent.terrain_thermal(height, width, height, *, cell_size, talus_angle, iterations, strength) -> dict` returns `talus` (the material moved).
- `_agent.terrain_flow(height, width, height, *, cell_size) -> bytes`: D8 flow accumulation, after depressions are filled with a priority flood.

- [ ] Test `test_hydraulic_conserves_mass`: Σ before = Σ after + `sediment_left` + evaporated sediment, within 1e-3 of the total.
- [ ] Test `test_hydraulic_carves_channels`: on a cone, the top 5% of the flow cells carry more than 40% of the flow, and the erosion sits along the flow lines.
- [ ] Test `test_thermal_limits_slope`: after enough iterations, no slope exceeds talus + 1°.
- [ ] Tests `test_flow_on_ramp`, `test_deterministic` and `test_bad_arguments`.
- [ ] Implement, build, run, commit.

### Task 34: Terrain module

**Files:** Create `scripts/modules/agent/terrain.py`. Test: `tests/python/agent/test_terrain.py`.

**Interfaces:**
- Produces:
  - `Heightfield(data: np.ndarray (H,W) metres, cell_size: float)`.
  - `generate(size, *, cell_size, kind="MOUNTAINS"|"HILLS"|"DUNES"|"PLATEAU", height_range, octaves, warp, seed) -> Heightfield`.
  - `erode(hf, *, hydraulic=..., thermal=..., passes) -> tuple[Heightfield, dict[str, np.ndarray]]`.
  - `masks(hf, eroded_maps) -> dict[str, np.ndarray]`: `slope`, `flow`, `deposition`, `erosion`, `talus`, `curvature`, `aspect`, `height`, all 0..1.
  - `export_heightmap(hf, path, *, engine="UE5"|"UNITY"|"RAW16", resample_to: int | None = None) -> dict`:
    - a 16-bit PNG, or r16 little-endian;
    - UE sizes from `UE_LANDSCAPE_SIZES` (505, 1009, 2017, 4033, 8129);
    - a manifest with UE location/scale XYZ (Z = range_cm / 512), or Unity's terrain size and height.
  - `export_masks(masks, out_dir, *, bit_depth=16)`.
  - `to_mesh(hf, *, name, lod_step=1, material_masks=True) -> Object`: a grid with UVs. With `material_masks`, the masks are stored as colour attributes.
  - `scatter(hf, mask, *, density, min_distance, seed) -> np.ndarray (N,3)`: Poisson-disc points weighted by the mask.
- [ ] Tests:
  - `test_generate_deterministic_and_ranged`;
  - `test_slope_mask_matches_ramp`;
  - `test_heightmap_roundtrip_16bit`: decoded within 1/65535 of the range;
  - `test_ue_manifest`: size snapping and the Z-scale formula;
  - `test_to_mesh_dims`;
  - `test_scatter_respects_mask_and_spacing`.
- [ ] Implement, run, commit. Then review G4 and fix.

## G5 — Foliage and wind

### Task 35: Growth, branch meshes, junctions, leaves

**Files:** Create `scripts/modules/agent/foliage/__init__.py`, `growth.py` and `mesh.py`. Test: `tests/python/agent/test_foliage.py`.

**Interfaces:**
- Produces:
  - `Species` (a dataclass of growth rules):
    - `levels`;
    - per-level `length`, `children`, `angle`, `angle_random`;
    - `phyllotaxis` (137.5°);
    - `gravitropism`, `phototropism`;
    - `apical_dominance`;
    - `radius_exponent` (da Vinci rule, 2.0);
    - `crown_shape` ("CONE"|"SPHERE"|"CYLINDER"|"FLAME"|"INVERSE_CONE");
    - `prune`;
    - leaf settings: `leaf_size`, `leaves_per_twig`, `leaf_kind` ("CARD"|"CLUSTER").
  - `SPECIES`: `broadleaf`, `conifer`, `sakura`, `bush`, `grass_clump`.
  - `grow(species, *, height, seed) -> Skeleton`: branches as polylines with per-point radius, parent index and parent parameter.
  - `build_tree(skeleton, *, name, ring_segments=8, bark_texel_density=..., leaf_atlas=(2,2), junction_blend=True) -> Object`:
    - bark tubes with UV u around and v along, at uniform texel density;
    - a projected flare: a child's base ring is projected onto the parent tube;
    - leaf cards UV'd into atlas cells;
    - stylised crown normals on the leaves (via `agent.normals`, from a crown ellipsoid).
- [ ] Tests:
  - `test_da_vinci_rule`: at each fork, Σ r_child^e is within 15% of r_parent^e.
  - `test_deterministic`.
  - `test_junction_ring_on_parent`: every child base vertex lies within 2 mm of the parent's tube surface.
  - `test_leaf_uvs_in_cells`.
  - `test_bark_texel_density_uniform`: coefficient of variation below 0.1.
  - `test_species_build`: each species builds a valid mesh with no NaNs, through `agent.health`.
- [ ] Implement, run, commit.

### Task 36: LOD chains, billboards, wind data

**Files:** Create `scripts/modules/agent/foliage/lod.py` and `wind.py`. Test: `tests/python/agent/test_foliage_lod.py`.

**Interfaces:**
- Produces:
  - `make_lods(tree_obj, skeleton, *, levels=4, budgets=(None, 0.5, 0.2, "BILLBOARD")) -> list[Object]`:
    - LOD1 drops the thinnest twigs and halves the rings;
    - LOD2 keeps the trunk and main branches with cluster cards;
    - LOD3 is a billboard.
  - `bake_billboard(tree_obj, *, views=8, size=256, out_dir) -> dict`: Cycles renders an atlas (albedo with alpha, plus a normal atlas) and builds a camera-facing quad or crossed quads.
  - `wind_weights(tree_obj, skeleton) -> None`. It writes:
    - colour attribute `Wind` = R trunk weight, G branch weight, B leaf flutter, A per-branch phase;
    - UV maps `WindPivot` (branch pivot XY) and `WindPivotZ` (pivot Z, level);
    - float attributes of the same.
  - `preview_wind(tree_obj, *, strength, time) -> np.ndarray`: the deformed positions, for checks and snapshots.
  - `WIND_LAYOUT`: the documented layout for UE and Unity shaders.
- [ ] Tests:
  - `test_lod_triangles_decrease_and_meet_budgets`;
  - `test_billboard_atlas_coverage`: each view has alpha coverage between 5% and 95%;
  - `test_wind_weights_ranges_and_monotonic`: trunk weight rises with height; branch weight rises along each branch; the root is 0;
  - `test_preview_wind_moves_tips_more_than_base`.
- [ ] Implement, run, commit. Then review G5 and fix.

## G6 — VFX, wrangles, batch graphs

### Task 37: Wrangle language compiled to Geometry Nodes

**Files:** Create `scripts/modules/agent/wrangle.py`. Test: `tests/python/agent/test_wrangle.py`.

**Interfaces:**
- Produces:
  - `compile_wrangle(source: str, *, name="Wrangle", domain="POINT") -> bpy.types.NodeTree`;
  - `add_wrangle(obj, source, *, name, domain) -> bpy.types.NodesModifier`;
  - `WRANGLE_FUNCTIONS`.
- The source is a VEX-like subset, parsed by Python's `ast` after `@` sugar is rewritten:
  - attributes: `@P`, `@N`, `@ptnum`, `@Frame`, `@Time`; `f@x`, `v@x`, `i@x`, `b@x` reads and writes;
  - locals, `+= -= *= /=`, component access and assignment (`@P.z`);
  - `if`/`else`, compiled into Switch nodes per assigned variable;
  - functions: `sin cos tan abs floor ceil frac sqrt pow exp log min max clamp lerp fit smoothstep length normalize dot cross distance noise(p, scale) rand(seed) vector(x,y,z)`;
  - `chf("name", default)`: a group input slider.
- The output is a node group built with `agent.schema`'s validated builder. Writes become Set Position (for `@P`) or Store Named Attribute.
- [ ] Tests:
  - `test_wave`: `@P.z += sin(@P.x * 3.0) * 0.1` on a grid; the evaluated z equals numpy within 1e-5;
  - `test_attribute_write_and_branch`: `if @P.x > 0: f@mask = 1 else: f@mask = 0.25`;
  - `test_chf_slider`;
  - `test_errors_point_at_source`: an unknown function, an unknown attribute type, or a syntax error raises `ValueError` with line and column.
- [ ] Implement, run, commit.

### Task 38: Batch task graph (PDG-like)

**Files:** Create `scripts/modules/agent/pdg.py`. Test: `tests/python/agent/test_pdg.py`.

**Interfaces:**
- Produces:
  - `Task(name, script: str (path to a .py whose run(item: dict, inputs: dict) -> dict runs in a worker), items: Sequence[dict] | None = None, upstream=(), timeout=600, retries=0)`;
  - `run_graph(tasks, *, cache_dir, workers=4, blender=None (default: this binary), env=None) -> dict`.
- Workers are `blender -b --factory-startup --python <runner> -- <json>` subprocesses.
- Each item's cache key is SHA-256 of: the script bytes, the item, the upstream results, and the runner version.
- `manifest.json` records each item's status: `done`, `cached`, `failed` (with the stderr tail) or `skipped` (an upstream failed).
- [ ] Tests:
  - `test_fan_out_and_cache`: 4 items on 2 workers; a second run is all `cached`;
  - `test_change_reruns_dependents_only`;
  - `test_failure_is_isolated`;
  - `test_timeout`;
  - `test_cycle_raises`.
- [ ] Implement, run, commit.

### Task 39: Solvers and per-frame caches

**Files:** Create `scripts/modules/agent/sim.py`; the solver itself is extended in `agent_xpbd.cc`. Test: `tests/python/agent/test_sim.py`.

**Interfaces:**
- `_agent.xpbd_solve` gains `volume` constraints (closed-mesh pressure for soft bodies), `radius` per particle with particle–particle contacts (grains), and `frames_out`: a callback per frame step that receives the positions.
- Produces `Sim(fps=24, substeps=10, gravity=...)` with:
  - `add_cloth(obj, fabric=...)`;
  - `add_softbody(obj, pressure, stiffness)`;
  - `add_grains(points | obj (filled), radius, friction)`;
  - `add_strands(curves_obj, stiffness)`;
  - `add_collider(obj)`: animated colliders are re-evaluated every frame;
  - `run(frame_start, frame_end, cache_dir) -> dict`.
- Caches:
  - fixed-topology bodies go to `<name>.pc2`, played back by an added Mesh Cache modifier;
  - grains go to `<name>_####.ply`, played back by a Geometry Nodes Import PLY tree keyed on the frame.
- Wrappers:
  - `fluid(domain_obj, *, kind="SMOKE"|"FIRE"|"LIQUID", resolution, cache_dir, frames)` sets up and bakes Mantaflow headlessly;
  - `rigid_bodies(objs, *, ground=None, frames, cache_dir)` bakes Bullet and writes per-frame transforms as JSON.
- [ ] Tests:
  - `test_grains_pile_without_overlap`: min pair distance ≥ 1.8 r;
  - `test_cloth_cache_plays_back`: the evaluated positions at frame k equal the cached frame k;
  - `test_softbody_keeps_volume`: within 10%;
  - `test_rigid_bake_moves`;
  - `test_fluid_bake_writes_cache`: 16³, 3 frames, skipped with a message if Mantaflow is disabled in the build.
- [ ] Implement, build, run, commit.

### Task 40: Game VFX outputs — VAT and flipbooks

**Files:** Create `scripts/modules/agent/vfx.py`. Test: `tests/python/agent/test_vfx.py`.

**Interfaces:**
- Produces:
  - `export_vat(obj, *, frame_start, frame_end, out_dir, mode="SOFT" (fixed topology)) -> dict`. It writes:
    - a position-offset texture (EXR half, plus a 16-bit PNG option);
    - a normal texture;
    - a manifest with `bounds_min`, `bounds_max`, `frame_count`, `fps` and the UV channel holding the vertex index;
    - the mesh with that UV channel added.
  - `decode_vat(manifest) -> np.ndarray (F,V,3)`.
  - `render_flipbook(scene_or_obj, *, frame_start, frame_end, columns, rows, cell=256, out_path, engine="CYCLES", samples=16, transparent=True) -> dict`.
- [ ] Tests:
  - `test_vat_roundtrip`: decoded positions are within 1e-3 of the bounds' size of the evaluated ones;
  - `test_flipbook_layout`: atlas dims; each cell's alpha differs, so the frames progress.
- [ ] Implement, run, commit. Then review G6 and fix.

## G7 — Mocap

### Task 41: Characterisation and retargeting

**Files:** Create `scripts/modules/agent/mocap/__init__.py`, `character.py` and `retarget.py`. Test: `tests/python/agent/test_mocap_retarget.py`.

**Interfaces:**
- Produces:
  - `SLOTS`: `hips`, `spine` (chain), `neck` (chain), `head`, `clavicle_l/r`, `upperarm_l/r`, `forearm_l/r`, `hand_l/r`, `thigh_l/r`, `calf_l/r`, `foot_l/r`, `toe_l/r`, and fingers `thumb_l_1..3` and so on.
  - `characterize(armature) -> Characterization`, a slot→bone(s) mapping:
    - by name patterns for UE mannequin, Mixamo, BVH/CMU, VRM, Rigify `DEF-` and MotionBuilder;
    - else by topology: legs are the longest downward chains from the root, arms the sideways chains from the upper spine;
    - it raises `ValueError` listing the unresolved required slots.
  - `t_pose_rotations(armature, ch) -> dict[str, Quaternion]`: each bone's canonical T-pose world rotation.
  - `retarget(source, target, action, *, frame_range=None, root_motion="SCALED"|"IN_PLACE"|"NONE", foot_ik=True, name=None) -> bpy.types.Action`.
- How `retarget` works:
  - It applies `q_tgt = Δ ⋅ q_tgt_T` per slot, where `Δ = q_src ⋅ q_src_T⁻¹` per frame.
  - Chains of different length are distributed by slerp fractions.
  - Hips translation is scaled by the ratio of leg lengths.
  - With `foot_ik`, two-bone IK places the feet at the scaled source feet, using the knee pole from the source.
- [ ] Test `test_name_patterns`: UE, Mixamo and BVH-style rigs characterise fully.
- [ ] Test `test_topology_fallback`: bones named `b0..bn` still resolve legs and arms.
- [ ] Test `test_retarget_arm_raise_across_rest_poses`:
  - the source is a T-pose with a 3-bone spine; the target is an A-pose with a 5-bone spine, scaled 0.6 with chibi proportions and rotated 90° at the object level;
  - a 90° abduction on the source gives the same world arm direction on the target, within 5°.
- [ ] Test `test_foot_ik_plants_feet`: the target's feet land within 1 cm of the scaled source feet.
- [ ] Test `test_bvh_import_and_retarget`: write a tiny BVH, import it with `io_anim_bvh`, then characterise and retarget it.
- [ ] Implement, run, commit.

### Task 42: Cleanup and take splicing

**Files:** Create `scripts/modules/agent/mocap/cleanup.py` and `splice.py`. Test: `tests/python/agent/test_mocap_edit.py`.

**Interfaces:**
- Produces:
  - `detect_contacts(armature, action, bones, *, height=0.05, speed=0.15) -> dict[str, list[tuple[int,int]]]`;
  - `foot_lock(armature, action, contacts, *, blend=3)`;
  - `smooth(action, *, cutoff=6.0 (Hz, one-euro min cutoff), beta) -> None`, quaternion-safe, with hemisphere continuity first;
  - `reduce_keys(action, *, tolerance=0.001 (rad or m)) -> int`;
  - `Clip(action, start, end, *, speed=1.0)`;
  - `splice(armature, clips, *, blend=8, align_root=True, name=None, as_nla=False) -> bpy.types.Action`. Each clip's root XY and yaw are aligned to the previous clip's end pose, the rotations are slerp-crossfaded over `blend` frames, and the root translation is made continuous.
- [ ] Tests:
  - `test_contacts_on_synthetic_walk`;
  - `test_foot_lock_removes_slide`: the foot moves under 5 mm during contact;
  - `test_smooth_removes_jitter_keeps_motion`;
  - `test_reduce_keys_within_tolerance`;
  - `test_splice_continuity`: no root jump, and no rotation step above twice the clips' own max step;
  - `test_splice_blend_longer_than_clip_raises`.
- [ ] Implement, run, commit.

### Task 43: Physics posing

**Files:** Create `scripts/modules/agent/mocap/physics.py`. Test: `tests/python/agent/test_mocap_physics.py`.

**Interfaces:**
- Produces:
  - `SEGMENT_MASS`: de Leva's mass fractions per slot;
  - `center_of_mass(armature, ch, *, frame=None, total_mass=60.0) -> Vector`;
  - `com_track(armature, action) -> np.ndarray (F,3)`;
  - `airborne_ranges(armature, action, contacts) -> list[tuple[int,int]]`;
  - `ballistic_fix(armature, action, *, ranges=None, gravity=9.81) -> dict`. During each flight range it shifts the root so the CoM follows the parabola through takeoff and landing; limbs are unchanged. It reports the before/after error;
  - `jump_arc(armature, action, takeoff_frame, landing_frame, *, apex_height=None) -> None`: keys the root along a ballistic arc;
  - `balance_report(armature, action, contacts) -> dict`: per-frame CoM ground projection inside or outside the support polygon, with the margin.
- [ ] Tests:
  - `test_com_of_symmetric_pose_on_axis`;
  - `test_ballistic_fix_gives_constant_g`: the fitted vertical acceleration of the CoM during flight is −g within 2%;
  - `test_jump_arc_hits_apex`;
  - `test_balance_detects_lean`.
- [ ] Implement, run, commit. Then review G7 and fix.

## G8 — Game export hub

### Task 44: Pre-flight checks, LOD chains, collision, sockets

**Files:** Create `scripts/modules/agent/export/__init__.py`, `checks.py`, `lod.py` and `collision.py`; add `source/blender/python/agent/agent_voxel_hull.cc` (`_agent.voxelize`). Test: `tests/python/agent/test_export_prep.py`.

**Interfaces:**
- Produces:
  - `check(objects, *, target="UE5"|"UNITY"|"GODOT") -> list[Issue]`. `Issue` has `code`, `object`, `message` and `fix`. It checks:
    - unapplied, negative or non-uniform scale;
    - an armature not at the origin;
    - several root bones;
    - leaf bones;
    - more than 4 (Unity) or 8 (UE) influences;
    - unweighted vertices;
    - missing UVs;
    - n-gons;
    - naming prefixes;
    - texture sizes that are not powers of two.
  - `fix(issues) -> list[Issue]`: fixes the safe ones and returns what is left.
  - `make_lods(obj, *, ratios=(1.0, 0.5, 0.25, 0.125), screen_sizes=None) -> list[Object]`: Decimate collapse with UV seams kept; triangle counts are checked.
  - `make_collision(obj, *, kind="CONVEX"|"BOX"|"SPHERE"|"CAPSULE", max_hulls=8, resolution=64, max_hull_verts=32) -> list[Object]`. These are named `UCX_<name>_NN`, `UBX_`, `USP_` or `UCP_`.
    - The convex decomposition is a simplified V-HACD: solid voxels from `_agent.voxelize`, recursively split on the axis plane that most reduces concavity (hull volume minus voxel volume), until `max_hulls` or a concavity below 2%.
  - `add_socket(obj, name, *, location=None, bone=None) -> Object`: a `SOCKET_<name>` empty.
  - `_agent.voxelize(mesh, matrix, resolution) -> dict` returns `occupancy` (uint8 bytes), `origin`, `cell` and `dims`, decided by winding number.
- [ ] Tests:
  - `test_checks_find_and_fix`;
  - `test_lods_decrease`;
  - `test_hulls_are_convex_and_cover`: each UCX is convex (every vertex is on or behind each face plane, within 1e-5), and the union contains at least 97% of an L-shaped mesh's vertices with 2 or more hulls;
  - `test_box_sphere_capsule_fit`;
  - `test_socket_names`.
- [ ] Implement, build, run, commit.

### Task 45: Engine exporters, MaterialX, manifests, round-trip verification

**Files:** Create `scripts/modules/agent/export/engines.py` and `materialx.py`. Test: `tests/python/agent/test_export_engines.py`.

**Interfaces:**
- Produces:
  - `TARGETS`: a dict of FBX/glTF settings per engine, with comments citing each engine's convention.
  - `export_asset(objects, *, target, out_dir, name=None, lods=True, collision=None, sockets=(), animations=None, textures=None, check_first=True) -> dict`. It writes:
    - the mesh and skeleton file;
    - one file per action (`A_<name>.fbx`, deform bones only, baked);
    - LOD files or LOD groups;
    - `manifest.json`;
    - for UE5, `import_<name>.py`: an Unreal Editor Python script that imports with the right options, sets the LOD screen sizes and makes Material Instances from the manifest's texture sets.
  - `verify(manifest_path) -> dict`: re-imports each file into a temporary scene and checks scale (a 1 m cube reads 100 UE units in FBX for UE5, metres for glTF), the forward axis (via a marker), names, bone count, the root bone, LOD and hull counts. Every check passes or names what differs.
  - `export_materialx(material_or_texture_set, path) -> Path`: `standard_surface` with image nodes, validated.
- [ ] Tests:
  - `test_static_mesh_ue5_roundtrip`;
  - `test_skeletal_with_split_animations`: the actions export to separate files; each re-imports with the right frame count and no mesh;
  - `test_godot_gltf_roundtrip`;
  - `test_unity_mask_map_packing`;
  - `test_ue_script_compiles`: `compile()` it, no engine;
  - `test_materialx_validates`.
- [ ] Implement, run, commit. Then review G8 and fix.

## G9 — USD

### Task 46: Layered USD assets, variants, overrides, lookdev

**Files:** Create `scripts/modules/agent/usd.py`. Test: `tests/python/agent/test_usd.py`.

**Interfaces:**
- Produces:
  - `export_asset(name, out_dir, *, departments: Mapping[str, Sequence[Object]] (model/look/rig/anim), variants: Mapping[str, Mapping[str, Sequence[Object] | Collection]] = {}, default_variants=None) -> Path`. It writes:
    - `<name>.usda`: `kind=component`, `assetInfo`, `defaultPrim`, the department layers sublayered strongest first, variant sets referencing per-variant layers;
    - one layer per department, from Blender's USD exporter.
  - `override_layer(base_path, edited_objects, out_path, *, department) -> Path`. It diffs the composed base stage against the edited export and authors only `over` opinions: xforms, attribute values, visibility, material bindings.
  - `inspect(path) -> dict`: the layer stack, prims, variant sets and their selections, references, payloads, and composition errors.
  - `set_variant(path, prim, variant_set, selection, *, out=None)`.
  - `flatten(path, out)`.
  - `import_variant(path, selections) -> list[Object]`: through a session stage.
  - `render_storm(path, out_png, *, camera=None, size=512) -> Path | None`: Hydra Storm lookdev render. It returns None, with the reason logged, when Storm has no GPU context in background mode. Check this, then document it.
- [ ] Tests:
  - `test_layer_stack_and_kind`;
  - `test_variants_switch_geometry`;
  - `test_override_layer_has_only_overs_and_recomposes`;
  - `test_inspect_reports_composition`;
  - `test_import_variant`;
  - `test_storm_render_or_reason`.
- [ ] Implement, run, commit. Then review G9 and fix.

## G10 — Dense meshes and massive scenes

### Task 47: Measure the ceilings

**Files:** Create `tools/agent/bench_dense.py`. Results go to `doc/agent/validation.md`.

- [ ] Measure on 250 k, 1 M and 4 M faces:
  - edit-mode enter and exit;
  - one `bmesh` round trip;
  - a select-all transform;
  - a depsgraph update after a position edit;
  - for scenes of 500, 2,000 and 5,000 linked unique meshes plus 50 armatures, depsgraph evaluation time with rigs on and off.
- [ ] Profile the worst operation with `perf`. Decide on a core fix only if one contained function takes 30% or more and a safe change exists. Record the decision with numbers.
- [ ] Commit the bench script and the numbers.

### Task 48: Region editing and bulk ops without edit mode

**Files:** Create `source/blender/python/agent/agent_dense.cc` and `scripts/modules/agent/dense.py`. Test: `tests/python/agent/test_dense.py`.

**Interfaces:**
- Produces:
  - `extract_region(obj, *, faces=None, vertex_group=None, sphere=None, box=None, name=None) -> Object`: a patch mesh carrying `agent_src_vert` and `agent_src_face` int attributes and the source's name. The patch is small, so edit mode on it is fast.
  - `merge_region(patch, *, delete_patch=True) -> dict`:
    - If the topology did not change, positions and attributes are written back.
    - Otherwise, the region's faces are replaced: the old faces are deleted, the patch faces appended, and boundary vertices welded through `agent_src_vert`. The result is checked with `agent.health`.
  - `select(obj, *, where: str (a wrangle-style expression over P, N and attributes)) -> np.ndarray[bool]`.
  - `transform(obj, mask, matrix)`, `smooth(obj, mask, iterations, factor)` (C++ Laplacian, parallel), `delete(obj, mask)`, and `fill_attribute(obj, name, mask, value)`. These use array writes, with no BMesh.
- [ ] Tests:
  - `test_roundtrip_positions`;
  - `test_topology_change_merges_watertight`: a subdivided patch merges back with no new boundary edges;
  - `test_speed_vs_edit_mode`: on 1 M faces, extract → edit → merge for a 5 k-face region takes under 25% of a full edit-mode round trip. Record both times.
- [ ] Implement, build, run, commit.

### Task 49: Massive-scene tools

**Files:** Create `scripts/modules/agent/scene_scale.py`. Test: `tests/python/agent/test_scene_scale.py`.

**Interfaces:**
- Produces:
  - `audit(scene) -> dict`: unique meshes, total triangles, instances, linked libraries, armatures with active modifiers, the heaviest objects, and depsgraph evaluation time.
  - `dedupe_meshes(objects, *, tolerance=0.0) -> int`: identical geometry (hash of positions, topology and UVs) shares one mesh datablock.
  - `to_collection_instances(objects, *, by="MESH") -> int`.
  - `display_budget(scene, *, camera=None, max_triangles=5_000_000, far=100.0) -> dict`: bounds display for far or small objects, simplify, and armature modifiers off in the viewport beyond `far`; reversible through `restore(token)`.
  - `freeze_rigs(objects) / thaw_rigs(token)`.
- [ ] Tests:
  - `test_dedupe_shares_data`;
  - `test_display_budget_reversible`;
  - `test_audit_counts`;
  - `test_freeze_rigs_speeds_eval`: depsgraph time with 50 rigs frozen is below that with them live.
- [ ] Implement, run, commit. Then review G10 and fix.

## Close

### Task 50: Docs, reference, real-asset validation, review, handover

- [ ] Add every new module to `agent.SUBMODULES`. Check that `agent.docs()`, `agent_api_rst.py` and `test_api_rst` cover them.
- [ ] Update `doc/agent/README.md`: the module table, the gap list status and known limits.
- [ ] Run Phase-D steps on a scratch copy of Lyra, and record them in `validation.md`:
  - drape a skirt on the body;
  - retarget a BVH walk onto the skeleton;
  - export to UE5 and verify the round trip;
  - export layered USD.
- [ ] Run a whole-branch review (`feature-dev:code-reviewer`), fix what is high priority, and repeat until clean.
- [ ] Full suite, mcp_smoke, build and install. Update memory. Hand over.

## Execution notes

- Native execution in this session, in task order. Each gap ends with a `feature-dev:code-reviewer` pass on that gap's files.
- Python changes need no reinstall for the tests. C++ changes need `tools/agent/build.sh` and then `install.sh`.
- Where 5.3 already has a feature, the task builds on it and says so in the docstring: the GN XPBD solver, Mantaflow, Bullet, the USD exporter, Hydra Storm and the BVH importer. Our XPBD is the garment- and agent-oriented solver; Blender's node remains for interactive GN setups.
