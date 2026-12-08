# Gap list 6's debt: closed buildings and the deferred minors (Tasks 176-191)

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (native). Each task's
> brief is its section here plus the decisions doc lines it names.

**Goal:** generated buildings pass Gate 1's `manifold` check, and every minor gap list 6 deferred is
fixed under a test or ruled on.

**Architecture:** facades become closed solids (a wall slab with holes, each terminal's pieces
closed and welded on their own); the minors are fixed where they live, one task per area, the
Unreal ones verified in the scratch project alone.

**Spec:** Brandon's answers of 2026-12-08 ("close the facades", "go ahead and tackle all of the
deferred stuff") and `doc/agent/2026-12-05-gap-list-6-decisions.md`, "## Deferred minors"
(lines 1084-1219; numbered D1-D135 below in their order there, the G64 graded note at 1163 not
counted).

## Global Constraints

The gap list 6 plan's code rules hold: additive API, no network calls in toolkit code, a docstring
on every public function, wrong input raises TypeError or ValueError naming it, a failed call
leaves the scene and files unchanged, engine JSON through `export.to_engine`, numbers through
`agent._numbers`, Unreal runs alone through `ue.sandboxed()` under the 20 GB cap with the engine
and config markers at 0, the engine's own Zen on 8559, tests never bind 9876 or 9877, labels under
a temporary `BLENDER_AGENT_LABELS`. No paid calls. Ruff and `typecheck.sh` clean.

## Review Focus

1. A facade of every style and seed, at small and odd sizes, is closed: no boundary edge and no
   edge of three faces, and still not see-through.
2. A building at a concave (L-shaped) corner and on a regular polygon closes with its slabs
   mitred, and its gable, flat deck, parapet and turned cornices close too.
3. A door's clear opening and every style's parts and materials read as before (Gate 1's
   `size`, `test_style_parts`).
4. A minor's fix changes no behaviour its own tests and the suite do not pin.
5. Unreal-side fixes are verified in Unreal, not by reading.

---

### Task 176: Closed facades and buildings

**Files:** `scripts/modules/agent/building/facade.py`, `mass.py`, `_plan.py`; `tests/python/agent/test_building.py`.

- **The wall is a slab.** `facade` builds the wall as one closed solid 0.3 m thick (`WALL_DEPTH`)
  behind the wall face: a grid on every opening cell's edges and the facade's, its front at
  y = 0, its back at y = WALL_DEPTH, the sides where a hole or the rim meets it. Opening cells
  (WINDOW, ARCH_WINDOW, DOOR, SHOPFRONT, CURTAIN_WALL, LATTICE_WINDOW, TRACERY_WINDOW,
  POINTED_DOOR, STEEL_WINDOW, ROLLER_DOOR and a rusticated WALL) are holes through it; the hole's
  sides are the reveals.
- **Every terminal builds closed solids,** each welded only with itself (no weld across pieces):
  boxes always with their backs; glass and leaves as panes 0.01 m thick; frames and bars as boxes;
  tracery rings and tile ridges given bottoms; a rusticated wall as course prisms with chamfered
  edges (the V grooves); the wall fronts terminals drew behind projections dropped (the slab is
  there).
- **Corners.** `facade(..., ends=(start, end))` (keyword, default square) mitres the slab's back
  edge; `mass` gives each side its corners' mitres (convex: shorter; concave: longer), clamped to
  the first and last solid column. The corner object's turned bands get end caps, the gables are
  prisms 0.3 m deep, the FLAT roof's deck is a slab inside the facades' slabs, and its parapet
  and coping are closed.
- **Tests:** every style's facade (seeds 0-3, and 3 x 4 m, 5 x 6 m, 12 x 15 m) has no open edge;
  `mass` of every style on a rectangle, an L and a hexagon, every roof kind, has no open edge per
  object; `test_new_styles` and the T2 building gate pass whole (manifold included);
  `test_facades_are_not_see_through`, `test_style_parts` and the door size checks still pass; the
  face count of a 12 x 15 m VICTORIAN facade stays within twice today's.

### Task 177: Parts and garments (D1-D5)

`insert` leaves the scene unchanged when `carry` fails after the join (D1); garment pattern
stamps inside its try (D2); `check_name` caps a part name at 58 characters (D3); `vehicle.rig`
warns when it replaces hand-stamped parts (D4); `transfer`'s nearest-face search goes through a
BVH or KD tree (D5).

### Task 178: Gate 1 and the diagnostic sheet (D6-D11, D26)

`gate.check`'s store writes in one transaction, the roots' properties written first (D6); `_cast`
counts past 64 stacked cards (D7); the named test gaps (D8, D9); `_largest_region` and `_deepest`
scan the part's bounds (D10); huge azimuths, `part=""`, the MCP sheet's matcap and a zero-face
part's legend (D11); `_overlap` names a slot past the mesh's as Blender draws it (D26).

### Task 179: The critic, taste and labels (D15, D16, D23-D25, D27-D31)

A load-time refusal answers 4xx (D15); `launch.start` waits on what it kills and knows its own
worker (D16, D30); the labels panel tags after the label is written (D23); `taste.train` with no
training rows (D24) and a cache keyed on the panels' contents (D25); one encoder's failure keeps
the others' scores (D27); taste trained and scored on the same panels (D28); the lookdev pass at
the az views (D29); a PER_ASSET worker scores every copy (D31).

### Task 180: Critique packets (D17-D22, D51)

`pair`'s empty question raises ValueError (D17); `rank` names the bad packet and reads a and b
from the pair file (D18); candidates deduped by resolved path (D19); close-up labels once (D20);
folders made after the work that can fail (D21); a resubmitted packet replaces its rows (D22);
the MCP `agent_critique_packet` takes `asset_id` (D51).

### Task 181: Polish operators and defects (D32-D42)

`ao` cost (D32); degenerate faces in `_masks` (D33); `place_seams`' fallback packs only the part
(D34); the large-mesh scaling (D35); shared Principled materials, objects with nothing to render,
linked duplicates, long node names and `_write`'s references (D36-D39); `tried` validated (D40);
severity 3 and 1 parameters (D41, D42).

### Task 182: The loop (D43-D50)

A failure after the operators counts as a try (D43); the status assigned after the store write
(D44); abandon keeps a paid regeneration (D45); the router compares at Gate 1's aligned fit (D46);
the MCP wrappers read their pictures before the state changes (D47); Edit mode refused before a
try (D48); abandon logs a waiting step (D49); the loop validator checks each replayed question's
identity (D50).

### Task 183: The hero (D52-D73)

Malformed landmarks and sliders named (D52, D60); the Task 150 cost corrected in the decisions doc
(D53); `_closed_loops` (D54); the style minors (D55); `keys.json` validation (D56, D57); `set`'s
report (D58); the test gaps (D59, D64); `to_concept`'s default views (D61); `measure` in the
body's frame (D62); a curated `keys=None` (D63); `_monotone` (D65); an empty part named (D66);
`_remove`'s maps (D67); custom normals only where changed (D68); `_trim_crowded` and island
seams (D69); non-mesh drawn objects (D70); `_read_old` (D71); the validator's stale objects
(D72); the neck seam smoothed before the join (D73).

### Task 184: Export, perf, physics and cloth; the strip (D12-D14, D74-D76, D78, D79, D82-D84)

The strip resolves the slot and rig as the export does (D12) and checks Blender's preconditions
before Unreal shoots (D13), its clip planes Unreal's (D14); perf's overlay count, named file errors,
docstrings and test gaps (D74-D76); `_ragdoll` names the physics file (D78); the blank lines (D79);
`apply_cloth` guarded (D82); `export_asset(cloth=)` on a static asset (D83); `_cloth`'s validation
(D84).

### Task 185: Animation and the Unreal runner (D85-D88, D121, D122, D131)

`_copy_plugin` by the .uplugin's own name (D85); stale plugin copies refreshed or removed (D86);
a retarget that shadows an import reported (D87); `anim.__all__` (D88); the cloth case on its own
path (D121); a raising run clears the old results (D122); `_ubt` keeps the crashed log and records
the retry (D131).

### Task 186: Effects (D90-D100)

`Afresh.end` and `Shots.done` in try/finally (D90); gc before each delete retry (D91); the out
folder checked first (D92); short VATs (D93); SEEK by fps, a cap on seconds (D94); evaluate's gaps
(D95); `verify` refuses a flat smear curve (D96); `find_mesh` by name (D97); the HDR fallback
logged (D98); FREE_DELAY, the smear's Edit-mode guard, `export_trail`'s TypeError (D99); VAT
bounds from the offsets (D100).

### Task 187: World, PCG and gameplay (D101-D105, D116, D117)

`_MESH` fullmatch (D101); `_placements` in one pass (D102); one validation for the tools and the
node (D103); transforms judged (D104); tighter HLOD checks (D105); tag quaternions normalised or
refused (D116); the gameplay check's vaults, walls and grapple sight (D117); `export_layout`'s
instanced components Static (Task 162's note).

### Task 188: The lighting gym (D107-D115)

`mcp_smoke`'s retention by finish order (D107); an off outline sees stray blendables (D108); light
colours above 1 refused (D109); `judge_post_outline`'s compile evidence (D110); a stale
`M_AgentPostOutline` rebuilt (D111); the hard-coded sun (D112); the applied test gaps (D113); the
view mode re-read at the shot (D114); `_real`'s error (D115).

### Task 189: The Unreal plugin's C++ (D77, D80, D81, D89, D106, D118-D120, D123)

`BuildPhysicsAsset` checks it may create bodies first (D77); a dropped garment's old cloth removed
(D80); a failed `AssignClothingToSection` leaves no asset (D81); `PlayLocomotion` refuses NaN (D89);
`SetHLODLayers` transactional (D106); the Blueprint target struct (D118); one segment distance
(D119); wheel sizes transactional (D120); the test ability in an editor-only module (D123). Each
with a plugin automation test, built and run in AgentCheck alone.

### Task 190: Toon, snapshot, export and the small ones (D124-D130, D132-D135)

UE-side helper docstrings (D124); a digest test for aa=1 (D125, D129); the city docstring (D126,
D132); `_staged.move_in` for the sequence and publish replaces (D127); `_write_asset`'s rename in
its try (D128); `_check_aa` checks size first (D130); the tests' temporary folders cleaned (D133);
the gaze paused in `_dropped_deformers` (D134); `_keep_originals` per object (D135).

### Task 191: Close

The full suite, typecheck and ruff; `install.sh`; `validate_gap6_ue.py` and gap list 5's Unreal
checks, alone; `validation.md`'s section for this work; the decisions doc's rulings copied; a fresh
whole-branch review and its fix pass; Brandon's merge answer.
