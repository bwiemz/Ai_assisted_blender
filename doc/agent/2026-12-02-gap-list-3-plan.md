# BlenderAgent, gap list 3: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close five gaps in BlenderAgent: the four commercial-tool gaps Brandon chose on 2026-12-02 (the "top group" of the comparison half of his first paste), plus sculpting at 50–100M polygons, which he added the same day. Each gap gets a headless, measurable toolkit that an agent can drive over MCP. The 50–100M sculpting also covers his own sculpting in sculpt mode.

**Architecture:** The same three layers as the earlier plans ([2026-12-01-blender-agent-plan.md](2026-12-01-blender-agent-plan.md), [2026-12-02-gap-list-2-plan.md](2026-12-02-gap-list-2-plan.md)).
- Four new Python modules go in `agent`, listed in `agent.SUBMODULES`: `anim_layers`, `modstack`, `hardsurface` and `insert`. The VDM tools join `agent.sculpt`.
- G11–G14 need no new C++: every kernel there is numpy-sized or uses 5.3's own evaluators (NLA, Geometry Nodes, the Bevel and Weighted Normal modifiers, Boolean). If one becomes too slow on a 1 M-vertex mesh, it moves into `_agent` like the earlier kernels.
- G15 is C++: a persistent sculpt index in `_agent`, and changes in Blender's sculpt and draw code where measurements show the time goes.
- Where 5.3 has the feature, the module builds on it and its docstring says so.

**Tech Stack:**
- Blender 5.3.0 Python API: NLA, Geometry Nodes (Extrude Mesh, Mesh Bevel, Scale Elements, Delete Geometry, Store Named Attribute and others), the Bevel and Weighted Normal modifiers, the Boolean modifier, and sculpt Brush and Texture data.
- Python 3.13 with the bundled numpy; `bmesh`; unittest.

**Spec:** the comparison table pasted on 2026-12-01 ("What Commercial Tools Have That Blender 5.3 Still Lacks"). Brandon picked the top group on 2026-12-02. Rows, quoted:
1. **Animation layers (Maya):** "Native Animation Layers: Still in development on Blender's roadmap; Maya's non-linear animation layering and override workflows remain the studio benchmark."
2. **Non-destructive stack (3ds Max):** "Non-destructive parametric stack: Stackable Edit Poly modifiers and instanced modifier references let artists alter topology mid-stack without destroying downstream bevels or UVs."
3. **Chamfer and weighted normals (3ds Max):** "superior chamfer/weighted-normal modifiers" (from the CAD and architectural row; only this part was chosen).
4. **VDM and insert-mesh brushes (ZBrush):** "deep IMM/VDM brush ecosystems" (from the sculpt layers and HD Geometry row; only this part was chosen).
5. **Sculpting at 50–100M polygons (ZBrush):** "Extreme polycount engine: Handles 50 to 100+ million polygons smoothly via its CPU-based architecture, whereas Blender slows sharply at high Multires/Dyntopo counts." Brandon's answers on 2026-12-02:
   - both paths: the agent's headless strokes over MCP, and his own sculpting in sculpt mode;
   - a single dense mesh, not Multires levels;
   - benchmark windows on his desktop are fine at any time.

Out of scope (not chosen):
- HD Geometry, Sculptris Pro, ZModeler;
- muscle and tissue solvers, GPU rig evaluation, NURBS, USD shot assembly;
- CAD parametric splines, architectural scatter;
- Multires subdivision levels at 50–100M (Brandon chose a single dense mesh).

## Global Constraints

- Everything in the earlier plans' Global Constraints still holds:
  - Work in worktree W on branch `feat/agent-toolkit`.
  - Never write to the stock install, its config, `~/.local/bin/blender` or the `blender` MCP entry. Never bind 9876 or 9877 in tests.
  - Python must be typed, clean under ruff and basedpyright, and depend on nothing Blender does not bundle.
  - Every public function has a docstring.
  - Results are deterministic, with `seed` where randomness is involved.
  - Wrong input raises `TypeError` or `ValueError` naming the input. MCP callers send any JSON type.
  - Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Wanderlight assets are read-only: copy them to scratch first.
- Lengths are in world units and converted by the object's scale, as `sculpt.stroke` does.
- Rotated, scaled or parented objects are honoured.
- 5.3 limits that this plan builds around:
  - An Action has one layer (`rna_action.cc`: "An Action may not have more than one layer"), so animation layers are NLA tracks.
  - The Bevel modifier picks edges by angle, by vertex group or by a float edge attribute (`edge_weight`).
  - Blender's VDM brushes read an image texture in `AREA_PLANE` mapping, with `use_color_as_displacement` on a Draw brush.

## Review Focus

1. **Exporting a layered rig.** The engine export must not ship an additive layer action as a take. It must not export the base action alone while unmuted layers play over it. Both are refused with "merge first". Test in Task 52: `test_export_refuses_layers`.
2. **Rigs layers cannot handle.** These must raise `ValueError` naming the bone or track, not key wrong values:
   - bones in axis-angle rotation;
   - NLA tracks the module does not manage;
   - an object in NLA tweak mode.

   Test in Task 51: `test_refusals`.
3. **Transforms.** A rotated, scaled or parented target must be honoured:
   - for a VDM stamp, the footprint is in world units (Task 56, `test_stamp_on_scaled_rotated_target`);
   - for an insert, the part's +Z follows the world normal (Task 58, `test_place_on_transformed_target`);
   - for a chamfer, `width` is in world units (Task 55, `test_width_is_world_units`).
4. **Selections that match nothing.** An edit, instance or chamfer whose selection selects nothing on some object reports `selected: 0` with a warning naming the object. It never silently does nothing. Tests: Task 53 `test_empty_selection_warns`, Task 54 `test_instance_without_tag_warns`.
5. **Meshes with shape keys.**
   - `modstack.collapse` and `insert.place(mode="UNION")` refuse them, naming the keys.
   - `insert.place(mode="JOIN")` adds the part to every key at its basis position.
   - `sculpt.vdm_stamp` writes into `layer_key` the way `stroke` does.

   Tests: Task 54 `test_collapse_refuses_shape_keys`, Task 58 `test_join_keeps_shape_keys`, Task 56 `test_stamp_into_layer`.
6. **Small meshes after the dense work.** Below `sculpt.DENSE_FACES`, strokes give exactly the results they gave before G15, and sculpt mode's results on small meshes are unchanged by the core changes.
   - Task 60: `test_dense_stroke_matches_small_path`.
   - Task 62: the full suite and Blender's own sculpt tests (`ctest -R bl_sculpt` (six tests, run from `~/BlenderAgent/build`)) pass, before and after.

---

## G11: Animation layers (Maya)

### Task 51: Layer stack, keying through the blend

**Files:** Create `scripts/modules/agent/anim_layers.py`. Test: `tests/python/agent/test_anim_layers.py`.

**Interfaces:**
- Consumes `agent.mocap._pose`: `armature`, `action_slot`, `channelbag`, `bone_path` and `write_keys`.
- Produces, for armature objects:
  - `MODES = ("OVERRIDE", "ADDITIVE")`.
  - `layers(obj) -> list[dict]`, bottom first. Each entry: name, mode, weight, mute, solo, lock, bones (mask or None), action name.
  - `add_layer(obj, name, *, mode="ADDITIVE", weight=1.0, bones=None, index=None) -> str`.
  - `set_layer(obj, name, *, mode=None, weight=None, mute=None, solo=None, lock=None, bones=None) -> dict`.
  - `remove_layer(obj, name) -> None`.
  - `key(obj, layer, frame, pose=None, *, bones=None) -> dict`. `pose` is `{bone: {"location", "rotation" (quaternion wxyz or euler xyz in the bone's mode), "scale"}}`. The default is the pose bones' current values.
  - `evaluate(obj, frame, *, upto=None) -> dict[str, dict]`, the same shape as `pose`.
  - `set_weight(obj, layer, weight, *, frame=None) -> None`. With `frame` it keys the weight; without, it sets it flat.

Design decisions:
- **Tracks and strips.** A layer is one NLA track with one action strip.
  - The strip's action carries the record `agent_anim_layer = {"layer", "mode", "bones"}`, written with `export._records.record` (the same mechanism as `agent_lod`).
  - The first `add_layer` pushes the object's active action into a bottom track named `Base` (OVERRIDE, weight 1, extrapolation `HOLD`) and clears `animation_data.action`. A rig with no action gets an empty `Base`.
  - Other layers use extrapolation `NOTHING`. Every strip maps action frames 1:1 (scale 1, repeat 1). After each write, `_sync` widens the strip and its action range to cover the scene range and every key.
- **Blend types.** OVERRIDE is NLA `REPLACE`. ADDITIVE is NLA `COMBINE`, which adds location, multiplies quaternions and multiplies scale, so additive rotations compose the way Maya's do. Weight is the strip influence; when keyed, `use_animated_influence`.
- **What `key` writes.** It writes the layer values that make the stack, up to and including this layer, evaluate to `pose`. Layers above still apply on top, as in Maya.
  - "below" is evaluated by temporarily muting this layer and all layers above, calling `frame_set(frame)`, and reading the pose bones. All mutes are restored in `finally`.
  - Inverse blend with weight w > 0 (w == 0 raises: a key would not show):
    - OVERRIDE, per channel: `v = (t - (1 - w) * b) / w`. Quaternion components are first sign-aligned to b.
    - ADDITIVE location: `v = (t - b) / w`.
    - ADDITIVE euler: `v = (t - b) / w`.
    - ADDITIVE scale: `v = (t / b) ** (1 / w)`.
    - ADDITIVE quaternion: `v = (b⁻¹ @ t) ** (1 / w)`, taking the power through axis-angle.
- **Bone masks.** `bones` limits which bones a layer may key: `key` raises for others. An OVERRIDE layer only replaces the channels it holds, as NLA does.
- **Refusals, with `ValueError` naming the culprit:**
  - axis-angle bones;
  - NLA tracks without the record;
  - tweak mode;
  - an unknown layer;
  - a duplicate name;
  - `key` on a locked or muted layer.

- [ ] Tests:
  - `test_add_layer_pushes_base`: the active action becomes `Base` and `layers()` lists it. The evaluated pose at frames 1 and 12 is unchanged by the push (atol 1e-6).
  - `test_key_hits_target`: for each mode in `MODES` and weight in (1.0, 0.5), at frame 10, keying a target pose makes `evaluate(obj, 10)` equal it (location and scale atol 1e-5; quaternion angle < 1e-4 rad). Frames without keys are unchanged where the layer has no keys in range.
  - `test_layers_above_still_apply`: an ADDITIVE layer above the keyed one adds its offset on top. With it muted, the target is hit exactly.
  - `test_override_masks_channels`: an OVERRIDE layer keyed on `spine` only leaves `head` as in `Base`. `bones=["spine"]` refuses a key on `head`.
  - `test_weight_and_solo`: animating the weight 0 to 1 over frames 1–10 scales the offset proportionally (ADDITIVE location at frame 5.5 is half). Solo plays only `Base` plus the soloed layer.
  - `test_refusals` (Review Focus 2).
- [ ] Implement, run `tools/agent/run_tests.sh test_anim_layers`, commit.

### Task 52: Merge, extract, export guard

**Files:** Modify `scripts/modules/agent/anim_layers.py` and `scripts/modules/agent/export/engines.py` (`_actions`). Test: `test_anim_layers.py` and `test_export_engines.py`.

**Interfaces:**
- Produces:
  - `merge(obj, layers=None, *, name=None, step=1, keep_keys=False) -> bpy.types.Action`. It bakes what the chosen layers play into one action and replaces them with one layer (with the mode of the lowest merged layer). `layers=None` means every unmuted layer. Merging every layer removes the NLA layers and assigns the result as the active action, so a plain export works.
    - It samples every `step` frames over the union of their strip ranges.
    - `keep_keys=True` samples only at the union of the merged layers' key frames, like Maya's smart bake.
    - The other layers are muted while sampling.
  - `extract(obj, take, *, name, mode="ADDITIVE", frames=None) -> str`. It makes a new layer that turns the current stack into `take` (an action on the same rig) at the sampled frames, by calling `key` per frame.
  - `export.export_asset` and `_actions`:
    - Enumeration (`animations=None`) skips actions recorded as non-Base layers.
    - Naming one raises `ValueError` "… is an animation layer of 'X': merge it with agent.anim_layers.merge first".
    - Exporting an armature whose layer stack has unmuted non-Base layers raises the same "merge first" for its `Base`.

- [ ] Tests:
  - `test_merge_all_matches_stack`: three layers (Base, an ADDITIVE sway, an OVERRIDE arm fix). The pose evaluated at every frame 1–24 before `merge` equals the pose after (atol 1e-5). Afterwards the object has no NLA tracks and an active action.
  - `test_merge_keep_keys`: the merged action's key frames equal the union of the layers' key frames, and poses match at those frames.
  - `test_extract_round_trip`: take a copy of Base, edit three frames, and `extract` it. Then the stack equals the edited take at every sampled frame.
  - `test_export_refuses_layers` (Review Focus 1). Merge, and the same export passes.
- [ ] Implement, run, commit. Then review G11 (`feature-dev:code-reviewer` on the G11 files) and fix what it finds.

## G12: Non-destructive Edit Poly stack (3ds Max)

### Task 53: Edits as Geometry Nodes groups, stable selections

**Files:** Create `scripts/modules/agent/modstack.py`. Test: `tests/python/agent/test_modstack.py`.

**Interfaces:**
- Consumes `agent.schema.build_node_tree`, which validates every node, socket and enum against this build.
- Produces:
  - `OPS = ("EXTRUDE", "INSET", "BEVEL", "DELETE", "TRANSFORM", "MATERIAL", "SHADE", "FLIP", "TAG")`.
  - `tag(obj, name, *, domain="FACE", indices=None, select=None) -> int`. It stores the bool attribute `agent_tag:<name>` on the base mesh from `indices` or a selection spec evaluated now, and returns the count.
  - `edit(obj, op, *, select, name=None, index=None, **params) -> dict` returns `{"name", "faces_before", "faces_after", "selected", "warning"?}`.
    - `index` is the position in the modifier stack. The default is the top.
    - Params per op:
      - EXTRUDE: `distance`, `individual`.
      - INSET: `amount` (0..1 scale toward each face centre) and `depth`.
      - BEVEL: `width`, `segments`, `shape`, `affect` ("EDGES" or "VERTICES").
      - DELETE: `domain` and `mode` ("ALL", "ONLY_FACE", "EDGE_FACE").
      - TRANSFORM: `translate`, `rotate` (euler, degrees), `scale`, `pivot` ("CENTER" or "ORIGIN").
      - MATERIAL: `material`.
      - SHADE: `smooth`.
      - FLIP: no params.
      - TAG: `tag`, `domain`, `type` ("BOOLEAN" or "FLOAT").
  - `update(obj, name, **params) -> dict`, the same report shape.
  - Selection specs:
    - `{"tag": name}`;
    - `{"made_by": edit, "part": "top" | "side" | "faces"}`;
    - `{"normal": [x, y, z], "angle": deg}`;
    - `{"edge_angle": deg}`;
    - `{"material": name}`;
    - `{"box": [[min], [max]]}` (object space);
    - `{"all": true}`;
    - `{"and": [...]}`, `{"or": [...]}`, `{"not": spec}`.

    A face selection given to an edge op means the edges of those faces.

Design decisions:
- **Each edit is one GN modifier with its own node group,** named `AgentEdit.<op>.<name>`.
  - The group's interface is Geometry in and out only. Its parameters live inside the group as value nodes named `param:<key>`.
  - So the node group is the edit's single source of truth, and instancing (Task 54) is sharing the group.
- **Selections never use element indices.** They are built from named attributes and fields, so they survive topology changes above them.
  - Tags are mesh data, carried through edit-mode operations and GN operations by attribute propagation.
  - Every edit stores what it made as bool attributes `agent_made:<edit>:<part>`. EXTRUDE and INSET store top and side; BEVEL stores the GN Bevel "Edge Face" output as faces.
  - A later edit can therefore select "the faces the extrude made" whatever happens upstream.
- **Reports.** `selected` comes from the evaluated mesh: each edit also stores `agent_sel:<edit>`, and the report counts it. Zero selected sets `warning`.
- **Errors.** Unknown ops, params, spec keys, a missing `made_by` edit, or a `made_by` edit that sits above this one raise `ValueError`.

- [ ] Tests:
  - `test_extrude_then_bevel_survives_upstream_change`:
    - Setup: a 2 m cube with a UV map. Tag `top` (normal +Z). E1 = EXTRUDE `{"tag": "top"}` with distance 0.5. E2 = BEVEL `{"made_by": E1, "part": "side"}` with width 0.05 and 2 segments.
    - `update(E1, distance=1.0)`: the evaluated max z is 2.0, and E2's `selected` is unchanged.
    - Then subdivide one side face of the base mesh in edit mode: E2 still bevels the same 4 extruded side quads (`selected` unchanged).
    - The evaluated UV map has no NaN, and the UVs of the base mesh's untouched faces are unchanged.
  - `test_each_op`: each op on a cube changes face and vertex counts as Blender's own node does (counts measured once and pinned). TRANSFORM rotates the selection about its centre.
  - `test_selection_specs`: `and`, `or`, `not`, `normal`, `box` and `material` select the expected face counts on a cube with two materials.
  - `test_empty_selection_warns` (Review Focus 4).
  - `test_bad_specs_raise`.
- [ ] Implement, run, commit.

### Task 54: Stack control, instanced edits, collapse

**Files:** Modify `scripts/modules/agent/modstack.py`. Test: `test_modstack.py`.

**Interfaces:**
- Produces:
  - `stack(obj) -> list[dict]`: every modifier, bottom first, with name, type, enabled, the edit op if it is an edit, and `instances` (other objects sharing its group).
  - `move(obj, name, index) -> None`, `enable(obj, name, on=True) -> None`, `remove(obj, name) -> None`.
  - `instance(source, name, targets, *, index=None) -> list[dict]`: adds the same group to each target and returns one edit report per target.
  - `make_unique(obj, name) -> str`: copies the group; returns the new edit name.
  - `collapse(obj, upto=None) -> int`: applies modifiers bottom-up through `upto` (all if None) into the mesh, like Max's "Collapse To", and returns how many it applied. Groups other objects still use are kept. `agent_made:*` and `agent_sel:*` attributes that no remaining edit reads are removed.

- [ ] Tests:
  - `test_instanced_edit_updates_all`: one EXTRUDE instanced on three cubes. `update` on any of them changes all three; `make_unique` on one decouples it.
  - `test_instance_without_tag_warns` (Review Focus 4).
  - `test_move_enable_remove`.
  - `test_collapse_to`: collapse up to E1. Then the mesh holds E1's result, E2 still evaluates on top, and the evaluated result is unchanged (positions atol 1e-6).
  - `test_collapse_refuses_shape_keys` (Review Focus 5).
- [ ] Implement, run, commit. Then review G12 and fix.

## G13: Chamfer and weighted normals (3ds Max)

### Task 55: Mid-poly chamfer, weighted normals, shading metrics

**Files:** Create `scripts/modules/agent/hardsurface.py`. Test: `tests/python/agent/test_hardsurface.py`.

**Interfaces:**
- Consumes `modstack.tag` and selection specs (Task 53). For a tag or `made_by` selection it uses a TAG edit with `type="FLOAT"` on edges.
- Produces:
  - `chamfer(obj, *, edges="ANGLE", angle=30.0, width=0.02, segments=2, profile=0.5, corners="PATCH", clamp=True, name=None) -> dict`.
    - `edges` is "ANGLE", "SHARP" (marked sharp, the counterpart of smoothing-group borders), "SEAM", or a selection spec.
    - `corners`: "PATCH" maps to `vmesh_method` ADJ with `miter_outer` ARC; "CUTOFF" maps to CUTOFF.
    - It adds a Bevel modifier with `face_strength_mode` AFFECTED and `harden_normals` off. For SHARP, SEAM and specs, it uses limit_method WEIGHT with `edge_weight="agent_chamfer:<name>"`, fed by a TAG edit placed just below.
    - It returns `{"name", "edges", "faces_added", "quads", "tris", "ngons"}`.
  - `weighted_normals(obj, *, mode="FACE_AREA", weight=50, threshold=0.01, keep_sharp=True, face_influence=True, name=None) -> str`: a Weighted Normal modifier kept above every chamfer.
  - `mid_poly(obj, **chamfer_args) -> dict`: chamfer, then weighted normals, then `shading_report`.
  - `shading_report(obj, *, triangulate=False) -> dict`. On the evaluated mesh:
    - each face's deviation is the largest angle, in degrees, between its corner normals and its face normal;
    - "flat" faces are those the bevel marked STRONG in `__mod_weightednormals_faceweight` (originals), or every face when there is no bevel;
    - it returns `{"flat": {"count", "p50_deg", "p95_deg", "max_deg"}, "chamfer": {...}, "faces_over_2deg", "triangles"}`.
    - `triangulate=True` measures after a Triangulate modifier with `keep_custom_normals`.

- [ ] Tests:
  - `test_mid_poly_cube_shades_flat`: a 2 m cube with `mid_poly(width=0.1, segments=2)` gives flat `p95_deg < 0.5` and `max_deg < 1.0`. The same chamfer with plain smooth shading and no weighted normals gives flat `p95_deg > 10`. `ngons == 0`.
  - `test_chamfer_selections`:
    - "SHARP" chamfers only marked-sharp edges.
    - "ANGLE" at 30 does not chamfer a 20° crease.
    - A modstack tag selection chamfers only tagged edges, and still does after an upstream edit.
  - `test_width_is_world_units` (Review Focus 3): on a cube scaled 2, `width=0.1` gives a 0.1 m world-space chamfer.
  - `test_report_survives_triangulation`: the triangulated flat `p95_deg` is within 0.1° of the untriangulated one.
- [ ] Implement, run, commit. Then review G13 and fix.

## G14: VDM and insert-mesh brushes (ZBrush)

### Task 56: Vector-displacement stamps and local densify

**Files:** Modify `scripts/modules/agent/sculpt.py`. Test: `tests/python/agent/test_sculpt_vdm.py`.

**Interfaces:**
- Produces:
  - `vdm_stamp(obj, vdm, location, radius, strength=1.0, *, normal=None, up=None, angle=0.0, densify=True, layer_key=None, use_mask=True) -> dict`. `vdm` is an Image, an image path or an (h, w, 3) float array. It returns `{"verts_moved", "max_displacement", "verts_added", "target"}`.
  - `densify(obj, location, radius, edge_length) -> int`: splits edges longer than `edge_length` with a vertex inside the sphere, repeatedly, using `bmesh.ops.subdivide_edges`, until none are longer. Returns the number of vertices added. Attributes, UVs and shape keys are carried, as bmesh does.

Design decisions:
- **VDM convention: Blender's own,** so stamps and Blender's interactive VDM Draw brush agree. This is per `sculpt.cc`'s Area Plane sampling and `calc_vertex_displacement`.
  - The image spans the brush square [-1, 1]² centred on the stamp.
  - RGB is the displacement in brush space, in units of the radius: R along the tangent ("right"), G along the bitangent ("up"), B along the normal.
- **The frame.** The normal comes from the surface around `location` (area-weighted over 0.5 × radius) unless `normal` is given. The tangent is `up` (default world +Z) projected and crossed, falling back to world +X when parallel, then rotated by `angle` about the normal.
- **The footprint.** Each vertex's rest position is projected onto the brush plane, as Area Plane mapping does. Vertices outside the square are skipped. Displacement is sampled bilinearly. A vertex moves by `strength * radius * (R t + G b + B n)`.
- **Densify.** `densify=True` first runs `densify` with `edge_length = 2 * radius / min(128, image side)`. `densify=False` on a coarse mesh adds `warning` when fewer than 64 vertices fall in the square.
- **Writes.** Positions or shape keys are written the way `stroke` writes them, sharing `_target_name` and the mask rule.

- [ ] Tests:
  - `test_stamp_matches_vdm`: an analytic VDM (a dome plus a lateral overhang) stamped on a dense flat grid at radius 0.5. Every vertex inside the square moves by the analytic displacement (atol 2 % of the radius). Vertices outside do not move.
  - `test_stamp_on_scaled_rotated_target` (Review Focus 3).
  - `test_densify_local`: edges outside the sphere are untouched, edges inside end at or below `edge_length`, and UVs stay finite.
  - `test_stamp_into_layer` (Review Focus 5).
- [ ] Implement, run, commit.

### Task 57: Baking VDMs and Blender brushes

**Files:** Modify `scripts/modules/agent/sculpt.py`. Test: `test_sculpt_vdm.py`.

**Interfaces:**
- Produces:
  - `vdm_grid(name, resolution=128) -> bpy.types.Object`: a 2 × 2 grid in XY (normal +Z, radius 1), `resolution` quads a side, UV 0..1, with its rest positions stored in the point attribute `agent_vdm_rest`. Sculpt it with `stroke` or `vdm_stamp`.
  - `bake_vdm(grid, *, resolution=None, path=None) -> bpy.types.Image`.
    - It makes a float RGB image of the grid's displacement (position minus `agent_vdm_rest`, in units of the radius), using the convention from Task 56.
    - Vertex (i, j) is texel (i, j), so the grid's topology must be untouched: same vertex count and the rest attribute present, otherwise `ValueError` "re-make the grid".
    - Another `resolution` resamples bilinearly.
    - `path` saves an OpenEXR (float, ZIP).
  - `vdm_brush(image, name, *, radius=None) -> bpy.types.Brush`: a sculpt Draw brush using `image` as its texture, with map mode `AREA_PLANE` and `use_color_as_displacement` on, so the same stamp works interactively in Blender's sculpt mode.

- [ ] Tests:
  - `test_bake_round_trip`: shape a `vdm_grid` with an overhanging bump (positions set directly), bake it, and stamp it on a fresh grid at radius 1. Positions match the sculpted grid (atol 1e-3).
  - `test_bake_refuses_changed_grid`.
  - `test_vdm_brush_settings`: the brush is DRAW, `use_color_as_displacement` is on, the texture's image is the baked one, and the map mode is `AREA_PLANE`.
- [ ] Implement, run, commit.

### Task 58: Insert mesh (IMM) and curve inserts

**Files:** Create `scripts/modules/agent/insert.py`. Test: `tests/python/agent/test_insert.py`.

**Interfaces:**
- Produces:
  - `place(target, part, location, *, normal=None, up=None, angle=0.0, scale=1.0, offset=0.0, mode="JOIN", name=None) -> dict`.
    - `part` is a mesh object. Its origin is the attach point and its local +Z points out of the surface.
    - Modes:
      - "SEPARATE": a new object parented to `target`, like a ZBrush subtool.
      - "JOIN": the part's geometry is added to the target.
      - "UNION": an exact Boolean union, applied.
    - The surface point is the closest point to `location` on the evaluated target in world space. The normal and tangent frame follow the rule from Task 56.
    - JOIN and UNION give the new faces a fresh face set (`.sculpt_face_set`, so sculpt mode shows a polygroup) and the int face attribute `agent_insert` = insert id.
    - It returns `{"id", "object", "faces_added", "face_set", "manifold"}`.
  - `along(target, part, points, *, spacing=None, mode="JOIN", deform=False, offset=0.0, name=None) -> dict`, the curve insert.
    - The world-space path is projected onto the surface.
    - Copies sit every `spacing`. The default is the part's length along its local +Y, which is laid along the path tangent; +Z follows the surface normal.
    - `deform=True` lays one continuous chain instead: an array of the part bent along the path, then fitted to the surface (a temporary curve object and Curve modifier, applied), as ZBrush curve IMMs do for zips, stitches and belts.
    - It returns `{"ids", "copies", "faces_added", "max_surface_gap"}`.

- [ ] Tests:
  - `test_place_on_sphere`: the part's +Z matches the sphere normal (angle < 1e-3 rad) and the attach point lies on the surface. Under JOIN, the face set id is new and `agent_insert` marks exactly the part's faces.
  - `test_place_on_transformed_target` (Review Focus 3).
  - `test_union_is_manifold`: two manifold inputs give a manifold result (`agent.health` reports 0 non-manifold edges).
  - `test_along_cylinder`:
    - Copies: `copies == floor(length / spacing) + 1`, and each copy's +Y is within 1° of the path tangent.
    - With `deform=True`: one connected component, and `max_surface_gap <= offset + 1e-3`.
  - `test_join_keeps_shape_keys` (Review Focus 5); UNION with shape keys raises.
- [ ] Implement, run, commit. Then review G14 and fix.

## G15: Sculpting at 50–100M polygons (ZBrush)

All numbers are for a single dense quad mesh on this machine: Ryzen 7 9800X3D (16 threads), 60 GB RAM, RTX PRO 4500 32 GB. "Possible" means these targets hold at 100M faces.

| Path | Step | Target at 100M faces |
|---|---|---|
| Agent | first `sculpt.stroke` (builds the index) | ≤ 15 s |
| Agent | a stroke after that: 20 dabs, brush covering ≤ 200k vertices | ≤ 1 s |
| Agent | `vdm_stamp` covering ≤ 500k vertices, no densify | ≤ 1 s |
| Agent | `health.report` / `snapshot.multiview` (4 views) | ≤ 10 s each |
| Agent | checkpoint push + restore around a stroke | ≤ 2 s, extra memory ≤ one positions array |
| Both | peak RSS through make, sculpt, checkpoint, save | ≤ 40 GB |
| Both | save and reload the .blend | ≤ 90 s each |
| By hand | enter sculpt mode | ≤ 20 s |
| By hand | dab latency, Draw brush covering ≤ 500k vertices | median ≤ 33 ms, p95 ≤ 50 ms |
| By hand | viewport while orbiting, solid shading | ≤ 50 ms a frame (20 fps) |
| By hand | undo one stroke | ≤ 1 s; undo memory ≤ 3× the touched nodes' data |
| By hand | exit sculpt mode | ≤ 10 s |

If a target needs more than a contained change, measure the number, find where the time goes, and record both in `validation.md` and the README's known limits. Treat it as Task 47 was treated: a reported decision, not a silent miss.

### Task 59: Measure 50–100M sculpting, headless and by hand

**Files:**
- Create `tools/agent/bench_sculpt.py` (headless) and `tools/agent/bench_sculpt_gui.py`. The GUI script runs inside a Blender window and quits when done.
- Add `_agent.make_dense(mesh, faces, *, shape="SPHERE", spatial_order=True)` in `source/blender/python/agent/agent_dense.cc`. It writes a quad cube-sphere of about `faces` faces straight into `mesh`, vertices and faces in spatial (Morton) order unless told otherwise.

Measure:
- Every row of the table, at 25M, 50M and 100M faces.
- For the GUI rows:
  - strokes come from `bpy.ops.sculpt.brush_stroke` with a stroke list under a VIEW_3D `temp_override`;
  - viewport time comes from `bpy.ops.wm.redraw_timer(type='DRAW_WIN', iterations=60)` while the view orbits;
  - undo is `bpy.ops.ed.undo`;
  - memory is `VmHWM` and `VmRSS` from `/proc/self/status`.

Then profile every step over its target with `eu-stack` sampling (perf is not installed), as Task 47 did. Rank the contained functions by their share of the step.

Candidates to confirm or rule out:
- the global-undo memfile push when entering sculpt mode;
- `pbvh::Tree::from_mesh` versus `from_spatially_organized_mesh`;
- draw-cache creation for every node at once;
- whole-mesh normal recalculation;
- copying positions that are shared with an undo step or the evaluated mesh;
- per-stroke KD-tree, corner-tri BVH and vertex-to-edge map builds in `agent_sculpt.cc`.

- [ ] Record the baseline table and the ranked profile in `validation.md` under "Sculpting at 50–100M". Commit the tools and numbers. No product change yet.

### Task 60: A persistent index for agent strokes

**Files:**
- Create `source/blender/python/agent/agent_sculpt_index.{hh,cc}`.
- Modify `agent_sculpt.cc` and `scripts/modules/agent/sculpt.py`.
- Test: `tests/python/agent/test_sculpt_dense.py`, using 2M-face meshes so the suite stays fast.

**Interfaces:**
- Produces:
  - `sculpt.DENSE_FACES = 2_000_000`. At or above it, strokes and stamps use the index.
  - `sculpt.index_info(obj) -> dict` with built, nodes, bytes and build_seconds.
  - `sculpt.drop_index(obj) -> None`.
  - `_agent.sculpt_query(mesh, center, radius) -> np.ndarray` of vertex indices, used by `vdm_stamp` on dense meshes.

Design decisions:
- **The cache.** `_agent` caches one `bke::pbvh::Tree::from_mesh` per mesh (by session UID). It uses `from_spatially_organized_mesh` when the mesh is spatially organized.
  - It stays valid while the topology arrays (face offsets, corner vertices) are the same shared data.
  - Positions edited outside agent strokes are detected by a sampled hash (4096 positions plus the bounds), which refreshes all node bounds.
- **A stroke on the index:**
  - queries nodes by sphere;
  - snaps to the surface with a node-local triangle search;
  - updates bounds and normals only for touched nodes;
  - never copies the whole positions array when the mesh owns it alone.
- **Smoothing** uses the vertex-to-edge topology cached alongside the tree.

- [ ] Tests:
  - `test_dense_stroke_matches_small_path` (Review Focus 6): every brush, with the threshold lowered for the test, matches the per-call path (positions atol 1e-6).
  - `test_index_cached_across_strokes`: the second stroke's time is under a quarter of the first's, and `index_info` reports built.
  - `test_index_invalidates_on_topology_change`: an edit-mode extrude rebuilds the index.
  - `test_index_refreshes_after_outside_edit`: moving vertices with `foreach_set` is seen; a stroke there acts on the new positions.
- [ ] Rerun `bench_sculpt.py`. The agent rows must hold at 100M, or the reason is recorded. Commit.

### Task 61: Dense-safe checkpoints, health and snapshots

**Files:** Modify the checkpoint code (`agent_checkpoint.cc`, `checkpoint.py`) and whatever Task 59 ranked under `health` and `snapshot`. Test: `test_sculpt_dense.py`.

Design decisions (choose by Task 59's numbers):
- If global-undo memfiles already share unchanged mesh arrays (implicit sharing), the fix is the size accounting: count shared arrays once against the 4 GiB checkpoint limit, and document the cost (one positions-array copy per checkpoint once a stroke writes).
- Otherwise, add a positions-delta checkpoint for meshes at or above `DENSE_FACES` whose topology is unchanged between push and restore. It covers positions, the sculpt mask and the active shape key. Every other data-block still goes through the memfile.
- `health.report` and `snapshot.multiview` get only the fixes their profile calls for.

- [ ] Tests:
  - `test_checkpoint_dense_round_trip`: a stroke inside `checkpoint.transaction` that raises restores the positions exactly. The checkpoint's reported size is at most one positions array.
  - `test_checkpoint_limit_counts_shared_once`.
- [ ] Rerun the benchmark and commit. Then review G15's agent half and fix.

### Task 62: Sculpt mode at 50–100M (Blender core)

**Files:** Blender's sculpt, paint-BVH, draw and undo sources, as Task 59's profile names them. Each change carries a `/* BlenderAgent: ... */` comment so a later rebase on a newer Blender finds it.

- [ ] Fix the ranked bottlenecks one at a time, in order, until the "by hand" rows hold or the next one needs more than a contained change.
- [ ] For each change: measure the step before and after at 25M and 100M, and keep it only for a gain of 30 % or more on that step.
- [ ] Agent tools that make dense meshes (`make_dense`, `sculpt.remesh`, `dense` merges) leave them spatially organized when that is what makes sculpt mode's build fast. Test: `test_remesh_output_is_spatially_organized`.
- [ ] Full suite, `ctest -R bl_sculpt` (six tests, run from `~/BlenderAgent/build`) and `tools/agent/bench_sculpt_gui.py`, before and after (Review Focus 6). Commit each change on its own.

### Task 63: Validate at 100M, record, review

- [ ] Rerun both benchmarks at 25M, 50M and 100M. Record the baseline and final tables side by side in `validation.md`, and any target still missed, with its reason, in the README's known limits.
- [ ] Review G15 (`feature-dev:code-reviewer` on the C++ diff and the Python changes) and fix.

## Close

### Task 64: Docs, real-asset validation, review, handover

- [ ] Add `anim_layers`, `modstack`, `hardsurface` and `insert` to `agent.SUBMODULES`. Check that `agent.docs()`, `agent_api_rst.py` and `test_api_rst` cover them and the new `sculpt` functions.
- [ ] Update `doc/agent/README.md`: module rows, "The third gap list" status and known limits.
- [ ] Write `tools/agent/validate_gap3.py`, a sibling of `validate_gap2.py`, run it on scratch copies, and record the results in `validation.md`:
  - Lyra (`SK_Lyra.fbx`):
    - Retarget the BVH walk, add an ADDITIVE "arm swing" layer and an OVERRIDE head-turn layer, then merge.
    - Export UE5 and run `export.verify`.
    - Report the pose match before and after the merge.
  - `SM_Chest_Base.fbx`:
    - A modstack of tag, extrude and bevel. Change the upstream edit and check the downstream bevel holds.
    - `mid_poly`, with shading reports before and after.
    - Export UE5.
  - `SM_Shrine.fbx`: a baked VDM stamp (an ornament) and a curve insert of studs along an edge path, with face sets shown in a snapshot.
  - A 100M-face `make_dense` sphere: an agent stroke, a VDM stamp and a checkpoint rollback, with timings, plus the G15 tables from Task 63.
  - Timings for each step.
- [ ] Run a whole-branch review (`feature-dev:code-reviewer`) of the G11–G15 commits plus the export change. Fix what is high priority, and repeat until clean.
- [ ] Run the full suite and mcp_smoke, then build and install. Update memory (project, bugs, API notes) and hand over.

## Execution notes

- Native execution in this session, in task order. Each gap ends with a `feature-dev:code-reviewer` pass on that gap's files.
- G11–G14 are Python only, so their tests need no rebuild. G15 changes C++: run `tools/agent/build.sh` and `install.sh` before its tests and benchmarks. Task 64 builds and installs at the end either way.
- GUI benchmarks (Tasks 59, 62, 63) may open Blender windows on Brandon's desktop at any time; he allowed it on 2026-12-02.
- G15 benchmarks at 100M use up to about 40 GB of RAM: run them one at a time, never next to the test suite.
- The GN groups and Bevel and Weighted Normal setups are made with 5.3's own nodes and modifiers, so `.blend` files saved with them open in stock 5.3. Only the `agent` helpers are custom.
