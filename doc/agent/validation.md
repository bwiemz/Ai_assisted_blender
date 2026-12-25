# Validation on a real character

The unit tests use small, purpose-built meshes. This page records what happened when the
toolkit ran over a shipped game character, what that run found wrong, and what it still finds
wrong. All numbers come from `tools/agent/validate_hero.py` on 2026-12-02, at commit 0bb17d98.

The measurements on this page were taken on the Blender 5.3 build of the toolkit unless a section
says otherwise. The commands name the 5.4 install, which runs the same scripts.

## The character

Lyra from the Wanderlight project (`SK_Lyra.fbx`), copied to scratch first; the original was
only read. It is a UE-ready export:

- 54,802 vertices and 48,063 faces (46,577 quads, 1,486 triangles, no n-gons);
- 88 bones with UE mannequin names: 67 deform bones, the UE IK bones (`ik_hand_root`,
  `ik_foot_root` and their children), `interaction` and `center_of_mass`;
- six materials: Body, Face, Eye, Hair, Sheer, Outline.

It was imported without automatic bone orientation, the way the FBX importer is used for UE
round trips. Every bone's tail then points along +Y, at about two thirds of the true limb's
length, and the rolls are arbitrary. Several of the findings below come from that.

## Running it

```sh
~/BlenderAgent/install/blender-5.4-agent/blender -b --factory-startup \
    --python tools/agent/validate_hero.py -- <character.fbx> <out_dir> [--blend]
```

The script reads the FBX and writes everything to `out_dir`. `results.json` holds each step's
status, time and numbers, or the step's error. The other outputs are the snapshot sheets, the
bakes, the engine texture set, the spring-bone exports and, with `--blend`, the scene. A step
that fails is recorded and the next step still runs. The exit code is 0 only when every step
passes. The script expects UE mannequin bone names and materials named Body, Face and Hair;
`--body`, `--face` and `--hair` name other materials.

It runs on the worktree's `scripts/modules`, not the installed copy, so it checks the code
beside it.

## What the run found and what changed

| Finding | Fix | Before | After |
|---|---|---|---|
| Range-of-motion poses turned bones about their local axes. On this rig those axes are arbitrary, so most poses moved limbs the wrong way. | cee6bc77: poses are anatomical motions (flex, abduct, twist and so on), resolved per rig from the skeleton's layout | 2 of 8 probes moved the limb the right way | 10 of 10 |
| The layer stack read the albedo with its alpha premultiplied into the colour. Cycles stores straight-alpha colour images associated, and this texture's alpha is a mask, not coverage. | ba1a5174: layer images are read as Channel Packed, so their alpha is a channel of its own | baked BC mean 0.029, source 0.676 | BC mean 0.62. Median ratio to the source is 0.96; the Cavity layer darkens creases on purpose. Mean absolute difference 0.059 |
| The face SDF broke at u = 0.5. The back of the head shares the face's UVs, and whichever triangle the rasterizer drew last won the texel. | 9b1d59cd: `uv_rasterize` takes `face_priority`, and the face SDF gives each texel to the face turned most toward the front | mean error 0.213, p95 0.926, 63% within 0.05, right half biased −0.37 | mean error 0.022, p95 0.133, 87% within 0.05, halves +0.02 / −0.02 |
| The body is an open mesh: it is split from the head by material, and its vertices are split at UV seams. Voxel flooding leaked out through the openings, so the spine bones read as outside the body. | e3af63e3: winding-number sealing of holes | `pelvis`, `spine_01`–`03`, `spine_05` outside | only `ball_l` outside, plus the non-deform roots |
| Bind gave weight to the IK bones. In the bind pose those bones sit on the hands and feet. | 95fce75c: a bone whose head lies on a deeper bone of another branch counts as a helper, and is left out of the default bone set | `ik_hand_l` and `ik_hand_r` took the hand weights | five helpers left out (`ik_foot_l`/`_r`, `ik_hand_gun`, `ik_hand_l`/`_r`) |
| Bind took limb segments from the bones' tails, which the importer had set arbitrarily. The upper arm's segment ran into the back. | 0bb17d98: segments come from the skeleton (child heads) wherever a tail does not follow the bone | see the table below | see the table below |

The face SDF is measured at each front-facing face's UV centre. The expected value there is
(φ + 90°) / 180°, where φ is the face normal's horizontal angle from the front. Faces that
cannot own a texel are counted but not measured: those turned away from the front (810), those
with no UV area (210) and those near vertical (16). That leaves 970 measured faces. Both maps
were measured the same way.

![Face SDF, before (left) and after (right)](img/validation_face_sdf.png)

## Auto-bind against the artist's weights

The test strips the body's own vertex groups, binds it with `agent.skin.bind` and poses it
through `ROM_HUMANOID`. Each column below is the 99th-percentile edge stretch, posed length over
rest length; 1.00 is no stretch.

| Pose | Artist weights | Bind, before fixes | + helpers left out | + limbs from skeleton (now) | Auto-orient import | Bind max (now) | Artist max |
|---|---|---|---|---|---|---|---|
| arms_up | 1.00 | 2.64 | 1.95 | 1.63 | 1.67 | 11.2 | 1.72 |
| arms_forward | 1.00 | 2.54 | 1.94 | 1.51 | 1.51 | 8.2 | 1.72 |
| arms_down | 1.00 | 1.54 | 1.27 | 1.19 | 1.18 | 4.3 | 1.45 |
| elbow_bend_140 | 1.00 | 1.54 | 1.14 | 1.09 | 1.10 | 2.1 | 1.38 |
| wrist_bend_70 | 1.00 | 1.00 | 1.00 | 1.00 | 1.08 | 1.2 | 1.36 |
| knee_bend_140 | 1.00 | 3.25 | 1.60 | 1.13 | 1.14 | 1.6 | 1.68 |
| hip_flex_90 | 1.06 | 5.24 | 1.74 | 1.70 | 1.67 | 24.6 | 1.67 |
| hip_abduct_45 | 1.18 | 3.15 | 1.82 | 1.61 | 1.56 | 12.2 | 2.72 |
| spine_twist_45 | 1.06 | 1.44 | 1.14 | 1.14 | 1.17 | 4.1 | 1.17 |
| spine_bend_30 | 1.16 | 1.26 | 1.18 | 1.16 | 1.21 | 3.0 | 1.29 |
| neck_turn_70 | 1.06 | 1.07 | 1.07 | 1.05 | 1.06 | 2.0 | 1.28 |
| neck_tilt_30 | 1.01 | 1.03 | 1.03 | 1.02 | 1.02 | 1.2 | 1.14 |
| finger_curl_90 | 1.03 | 1.21 | 1.21 | 1.14 | 1.13 | 2.0 | 1.35 |
| squat | 1.24 | 2.86 | 1.96 | 1.78 | 1.78 | 26.6 | 1.74 |

The "Auto-orient import" column is the same bind on an import with automatic bone orientation,
where the tails are right. Bind on the plain import now matches it, so bind no longer depends on
how the FBX was imported.

How to read the table:

- Bind is not as good as the artist. The p99 is about 1.5–1.8 on the big joints, against the
  artist's 1.0–1.24.
- The max column is dominated by the skirt (see the limits below).
- The p99 is still a fair first pass for an agent to refine. The worst-vertex lists in
  `check_deformation` show where to start.

The two sheets below colour each vertex by its worst error over all poses, on a blue-to-red
ramp. Each sheet runs from its own smallest error to its own largest, so the colours show
where each mesh is worst; they do not compare across the two sheets.

![Deformation error, artist weights](img/validation_deform_artist.png)
![Deformation error, auto-bind](img/validation_deform_bind.png)

## Known limits

**The skirt between the legs.** Bind's max stretch is 24.6 on hip_flex_90 and 26.6 on squat;
the artist's is 1.67 and 1.74. The worst edges are on the skirt between the legs. Binding by
nearness through the volume weights neighbouring skirt vertices to opposite thighs, so the
legs pull the skirt apart. Raising the voxel resolution (128–384) or the falloff
(4–12) did not change the p99. The fix needs cloth-aware weighting, such as skirt bones or
smoothing across the legs, and is not done.

**Bind coverage.**

- 175 of the 8,636 body vertices were reached by no bone through the volume. They are weighted
  by straight-line distance instead.
- 21% of the volume came from sealing holes.
- `ball_l` lies outside the sealed volume, so it gets no weight. `ball_r` is inside. The artist
  weights both.

**Mesh health on game exports needs reading in context.** On the whole import:

- 14,316 boundary edges, from vertices split at UV seams and hard edges;
- 105,451 self-intersecting face pairs. These include the inverted-hull Outline shell, which
  overlaps the body by design;
- 45,589 overlapping and 20,557 flipped UV faces, from mirrored and stacked UVs.

These describe the export format. They are not defects. `mesh_health` reports them without
judging them.

**Overlapping UVs need a priority.** On this character, the back of the head and the face share
UV space. Any per-texel bake over such a mesh needs `face_priority`, or a texel goes to whichever
triangle is drawn last. The face SDF passes a priority. Mesh maps on the body (coverage 0.847)
do not yet.

**The pose probes are coarse.** A probe agrees when its limb moves within 60° of the expected
direction (cosine > 0.5). Two probes pass with little margin: elbow_flex_90 has cosine 0.79 and
spine_twist_45 has 0.71. The probes catch a limb that moves the wrong way. They do not show
that an angle is exact.

**Face SDF residuals.** The worst faces are on the silhouette (φ ≈ ±90°), where the map steps
from 0 to 1, and at the bottom of the face's UV island (v ≈ 0.21–0.24). 87% of faces are
within 0.05.

## Timings

The run used a 1024² bake size and 256-pixel snapshot cells, on the CPU (Ryzen 7 9800X3D,
16 threads). The whole run took 24 s.

| Step | Seconds | Notes |
|---|---|---|
| import | 0.11 | |
| health | 0.91 | including self-intersections |
| snapshot | 0.13 | 4 views × 3 modes |
| pose_sanity | 0.01 | |
| bind | 0.08 | 67 bones, 16 twist bones shared |
| deformation (each) | 0.18 | 14 poses |
| face_sdf | 0.29 | 1024² |
| hair_chains | 0.55 | 129 chains, 645 bones |
| springs | 0.75 | VRMC_springBone 242 KB, UE JSON 67 KB, 63 capsules |
| simulate | 15.75 | 60 frames, 129 chains; max penetration 2.2 cm, max angle 132.7° |
| mesh_maps | 3.59 | AO, curvature, thickness at 1024², 32 samples |
| bake_channels | 0.75 | |
| texture_set | 0.20 | BC, N, ORM, ILM, SDF |
| uv | 0.04 | |

The spring simulation is most of the run. It steps in Python, chain by chain, evaluates the
body each frame, and keys the result (`bake=True`).

# Dense meshes and massive scenes

Gap list 2, Task 47: where the Agent build slows down on dense meshes and big scenes, measured
before building anything for them. `tools/agent/bench_dense.py` reproduces every number here.

## Setup

- Blender 5.3.0 Agent, build 02f0899d78e3, Release.
- Ryzen 7 9800X3D, 16 threads, 60 GB.
- Background mode (`blender -b`).

Background mode has no viewport, so these times leave out drawing: building GPU batches and the
edit-mesh draw cache. An interactive session pays that on top. Each figure is the median of
three runs (two at 4 M faces).

```sh
blender -b --factory-startup --python tools/agent/bench_dense.py -- bench --json results.json
python3 tools/agent/bench_dense.py profile edit_toggle --faces 4000000
```

## Dense meshes

The meshes are grids of quads, rippled so their normals vary.

| Faces | Edit enter | Edit exit | BMesh round trip | Select all + move | foreach_set positions | Depsgraph update after | Evaluated normals after |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 250,000 | 48 ms | 11 ms | 35 ms | 26 ms | 25 ms | 0.1 ms | 1.8 ms |
| 1,000,000 | 242 ms | 48 ms | 222 ms | 118 ms | 97 ms | 0.3 ms | 5.5 ms |
| 4,000,000 | 1,488 ms | 319 ms | 1,179 ms | 720 ms | 387 ms | 0.9 ms | 29 ms |

What each column measures:

- **Edit enter** and **Edit exit**: the `mode_set` operator plus the evaluation after it.
- **Select all + move**: `mesh.select_all` followed by `transform.translate`, in Edit mode.
- **foreach_set positions**: a full position write from NumPy.

The depsgraph update after a position edit is almost free, because a mesh with no modifiers
evaluates to a shared copy. The cost appears when something first reads the evaluated mesh: its
normals (last column), a draw, or a bake.

What costs is the conversion to and from BMesh. A 4 M-face mesh takes 1.5 s to enter Edit mode,
and an agent's every BMesh edit pays the 1.2 s round trip, whatever the size of the edit.

## Scenes

Each scene holds the stated number of objects, each with its own 512-face mesh, plus 50
armatures. Each armature has a 24-bone chain and an animated action, and deforms a mesh of
32,768 faces (a game character's weight).

"Frame" is a `frame_set` with full evaluation. "Rigs off" means the armature modifiers are
disabled in the viewport; poses still evaluate.

| Objects (own mesh) | + rigs (faces each) | Faces | First evaluation | Frame, rigs on | Frame, rigs off |
|---:|---:|---:|---:|---:|---:|
| 500 | 50 (32,768) | 1,894,400 | 15 ms | 4.1 ms | 0.6 ms |
| 2,000 | 50 (32,768) | 2,662,400 | 67 ms | 5.3 ms | 1.2 ms |
| 5,000 | 50 (32,768) | 4,198,400 | 187 ms | 12 ms | 4.2 ms |

With light characters (2,048 faces) the rigs barely register: 0.8 ms on and 0.6 ms off at 500
objects, 5.0 ms and 4.1 ms at 5,000.

What this shows:

- **Evaluation is not the ceiling here.** Deforming the rigs dominates frame time up to a few
  thousand objects. Past that, the per-frame walk over 5,000 objects takes 4 ms even with nothing
  animated.
- **The real cost is drawing,** which background mode cannot show. Task 49's display budget and
  rig freezing target that cost, and also the evaluation cost seen here.

## Profile: entering and leaving Edit mode at 4 M faces

`perf` is not installed on this machine, and installing it needs root. `bench_dense.py profile`
uses `eu-stack` from elfutils instead:

- It runs the build in a loop of the operation.
- The build calls `prctl(PR_SET_PTRACER)` so a sibling process may attach. Yama's ptrace scope
  stays 1.
- It samples every thread's stack 150 times.

The build's binary keeps its symbols, so frames carry function names.

Share of the main thread's samples (enter + exit is the loop):

| Function | Inclusive | Self |
|---|---:|---:|
| `editmode_enter_ex` → `BKE_mesh_to_bmesh_ex` | 80% | |
| `BM_mesh_bm_from_me` | 61% | 19% |
| `BM_edge_create` → `bmesh_disk_edge_append` | 21% | 21% |
| `BM_mesh_create` → `BLI_mempool_create` | 19% | 17% |
| `BM_vert_select_set` | | 11% |
| `bm_face_loop_table_build` | | 9% |
| `editmode_exit_ex` → `BM_mesh_bm_to_me` | 17–18% | |

Over all threads the picture is the same; the multithreaded part of the exit and the normals are
small.

**Decision: no core change.** The plan's bar was one contained function taking 30% or more, with
a safe change available. Nothing clears it:

- **`bmesh_disk_edge_append` (21%)** links each edge into its vertices' disk cycles. It is
  serial by construction.
- **`BLI_mempool_create` (17%)** pre-fills the free lists of the vertex, edge, loop and face
  pools, about 32 M elements here, on one thread.
- **`BM_mesh_bm_from_me`** has no single loop above 30%. The conversion as a whole is spread
  over several loops.

Changing mempool pre-allocation or BMesh construction would touch every BMesh user in Blender,
which is not a safe change for a fork. The answer is to leave the conversion out:

- **Task 48:** extract a region into a small patch mesh and merge it back, and do bulk edits as
  array operations.
- **Task 49:** scene budgets.

## Region editing and scene tools

What Tasks 48 and 49 gained, as their tests measure it. Same machine and background mode; the
two runs on 2026-12-02 are both given, because the times vary between runs:

| Test | Measure | Result |
|---|---|---|
| `test_dense.test_speed_vs_edit_mode` | 1 M faces: one full Edit-mode round trip (enter and leave) | 294–418 ms |
| | the same mesh: `extract_region` of a ~4,500-face patch, Edit mode on the patch, `merge_region` | 27–29 ms (7–9%; the bar was 25%) |
| `test_scene_scale.test_freeze_rigs_speeds_eval` | 50 rigs, each deforming a mesh: one frame, rigs live | 0.75–1.52 ms |
| | the same scene with `freeze_rigs` | 0.28–0.33 ms |

`merge_region` wrote values back in place here, since the edit did not change the patch's
topology. A merge that does change topology rebuilds the region's faces. That costs more, but
still stays clear of the whole-mesh BMesh conversion.

# The second gap list on a real character

Task 50 ran gap list 2's character steps on the same scratch copy of Lyra:

- drape a skirt on her body;
- retarget a BVH walk onto her skeleton;
- export her for UE5 and check the round trip;
- write her as a layered USD asset with an outfit variant set.

`tools/agent/validate_gap2.py` reproduces every number here. They come from a run on
2026-12-02, on the code at commit 6f80cab3 (the script itself came in the next commit).

## Running it

```sh
~/BlenderAgent/install/blender-5.4-agent/blender -b --factory-startup \
    --python tools/agent/validate_gap2.py -- <character.fbx> <out_dir> \
    [--name NAME] [--body Body] [--cell 320] [--blend]
```

It follows `validate_hero.py`'s rules:

- `results.json` records each step's status, time and numbers, or its error.
- A failed step is recorded, and the next one still runs.
- The exit code is 0 only when every step passes.
- It runs the worktree's `scripts/modules`, not the installed copy.

The character needs UE mannequin bone names, must face −Y, and needs a body material (`--body`,
default Body).

The steps:

1. **skirt.**
   - Measure the waist and hip girths from the body, as convex hulls of 3 cm slabs.
   - Draft a two-panel A-line skirt (`garment.skirt`), write its pattern sheet, and mesh it.
   - Raise the upper arms 35°. In the rest A-pose the hands hang beside the hips, in the
     skirt's way.
   - Arrange the panels on `hips_front` and `hips_back`, drape, weld the seams, and bind to the
     body.
   - Put the arms back as they were, also when a step fails. Check the weights, then check
     deformation over the 14 `ROM_HUMANOID` poses.
2. **walk.**
   - No motion capture ships with Lyra and none is on this machine, so the step makes a take: a
     CMU-named skeleton keyed with the mocap tests' planted walk (six steps of 12 frames).
   - Write it with Blender's BVH exporter and read it back with its importer.
   - Characterise both skeletons, then retarget.
3. **export_ue5.**
   - Run `export.check` and mend only over-limit influences.
   - Export the skeletal mesh with the walk (`export_asset`), then read the files back with
     `verify`.
4. **usd.**
   - Write the departments model, look, rig and anim.
   - Write an `outfit` variant set: Navy (the skirt) and Red (a red copy).
   - Read the asset back with `inspect`, and render it with Hydra Storm.

## What the run found and what changed

| Finding | Fix | Before | After |
|---|---|---|---|
| The UE5 export was refused. Lyra's armature has five root bones: `pelvis`, the two IK roots, `interaction` and `center_of_mass`. That is the UE mannequin's own layout under its `root` bone. In the FBX, that bone is the armature's node: Unreal keeps a top node unless it is named `Armature`. | 32cf21b6: for UE5, an armature whose FBX holds several root bones, with none named `root`, is written with its node named `root`. The pre-flight check then passes it. Unity and Godot still need one root bone. | refused (`MULTIPLE_ROOT_BONES`) | exported; `verify` passes 22 checks |
| Retargeting took the floor from the lowest bone head or tail. On this import the tails point along fixed axes, and `ball_r`'s points down through the floor. | e089e5ce: a skeleton whose foot and toe joints stand on z = 0, or less than a quarter of a leg below it, stands on z = 0. Bone ends count only for a skeleton resting below the floor, as a BVH's does. | planted feet 5.9 cm off the ground; pelvis up to 1.067 m (rest 0.987 m); 2 of 3 right contacts | pelvis 0.914–0.963 m; 3 of 3 contacts on each foot |
| The character's up axis came from the spine, which leans about 1°. Retargeted root motion climbed along that tilt. | e089e5ce: up snaps to the nearest armature axis when it is within 15°. | the pelvis rose 1.8 cm a step | flat: the regression test holds the pelvis within 2 mm between frames 1 and 25 |
| The retarget's T-pose aimed each bone along its tail. Here tails are arbitrary, so the arms and the spine came out about 90° off. | e089e5ce: each bone aims at the next joint of its chain: the next spine bone, the next limb segment, the hand's finger bases. A bone with no joint after it (a head, a fingertip) uses its tail, unless the tail turns more than 60° from the way its parent leads into it. | arms and spine about 90° off | the mid-stride snapshot is right; the test's limb directions are within 5° of the source's |
| The USD model layer was written posed. Blender's USD exporter writes the evaluated mesh, and after the walk the rig was posed. Skinning on top of that deformed the character twice. | 01fcbdcf: every department but anim is written with editable armatures at rest. | the Storm render showed a crushed torso and head | the body's skinned points, by UsdSkel on the composed asset, match Blender's to 0.0 mm |
| The outfit variant was written as geometry and materials only, so in USD the skirt stayed at rest while the body walked. | f21ca890: `bind_to_avatar` parents the garment to the armature, as `skin.bind` does. 01fcbdcf: a variant whose objects an armature of the rig department deforms is written with its skinning, reduced to what it adds. | skirt 0.56 m behind the body at frame 19 | skirt's skinned points match Blender's to 0.0 mm |

The USD checks compare points, not pictures. On the composed asset, `UsdSkel.BakeSkinning`
gives the body's and the skirt's points at frame 19, and they match Blender's evaluated meshes
to 0.0 mm. Every joint matches as well, at frames 1 and 19. Blender's USD importer, which `render_storm`
goes through, reproduces the same pose. The Storm render below shows the walk's first frame
from the front right. From that angle the stride reads as crossed legs, and Storm and Workbench
show the same thing when they render the original Blender scene.

![The skirt at rest (top: front, right, back) and mid-stride (bottom)](img/validation_gap2_skirt.png)

![The layered USD asset, Navy outfit, rendered by Hydra Storm at the walk's first frame](img/validation_gap2_usd.png)

## The numbers

**Skirt.**

- Measured from the body: waist 0.709 m, hips 1.142 m, hip depth 0.195 m (waist at
  z = 1.039 m). Skirt length 0.409 m.
- Pattern: 2 panels, 2,518 vertices, 4,758 faces.
- Drape: 120 sewing steps in 2.69 s. Edge strain is 0.011 on average and 0.28 at most. The seam
  gap before welding is 2 mm, and 62 vertex pairs were welded.
- Bind: 2,456 vertices on 8 bones. No vertex is unnormalised, over four influences or
  unweighted. 6 edges jump more than 0.5 in weight between neighbours.
- 112 skirt vertices end inside the body, the deepest by 9.0 cm. They are at the back, where
  Lyra's own dress has a back panel. The skirt and the dress claim the same space; see the
  limits below.

The drape is sensitive to its input. Blender's FBX importer leaves float noise in 86 of the 88
bones' rest pose: quaternion parts of about 1e-8. An earlier version of the script zeroed those
rotations before draping. With them zeroed, 77 vertices ended inside, the deepest by 10.7 cm,
and the bind used 9 bones. The region was the same.

Deformation, as stretch (posed edge length over rest):

| Pose | p99 | Max | Edges over the limit |
|---|---:|---:|---:|
| arms, elbows, wrists, knees, neck, fingers (9 poses) | 1.00 | 1.00 | 0 |
| spine_bend_30 | 1.24 | 1.55 | 0 |
| spine_twist_45 | 1.25 | 2.57 | 18 |
| hip_abduct_45 | 4.00 | 14.6 | 431 |
| hip_flex_90 | 6.18 | 16.2 | 566 |
| squat | 6.68 | 17.5 | 597 |

The skirt follows the thighs it takes its weights from. Where the legs part, they pull it apart:
the same limit as the body's own skirt in the first validation.

**Walk.**

| Measure | Value |
|---|---|
| BVH | 25 bones, 73 frames, 108 KB |
| Characterised | both by names; Lyra's spine is `spine_01`–`spine_05` |
| Retarget | 0.05 s |
| Foot slide while planted | 0.0 cm on each foot |
| Root motion | Lyra travels 3.33 m: the source's 3.47 m scaled by her leg ratio 0.96 (agreement 1.000) |
| Pelvis height | 0.914–0.963 m; rest 0.987 m |
| Contacts found | 3 of 3 on each foot |
| Static balance | never balanced; worst margin −0.23 m, at frame 1 |

The balance result belongs to the test motion, not the retarget. The source walk scores the
same: worst margin −0.235 m at frame 1, and about −0.07 m through each stance on the source
against −0.10 m on Lyra. The synthetic walk keeps the hips centred between the feet, with no
sway over the standing foot and a frame between steps with neither foot down. Its centre of mass
stays about 10 cm beside the standing foot. A captured walk would sway; `balance_report`'s
docstring already says walking leaves static balance by design.

**UE5 export.** `check` reports 8 naming notes and an unapplied object scale. The scale is the
FBX import's 0.01 and is not an error. The export writes `SK_Lyra.fbx` and `A_Lyra_Walk.fbx`,
and `verify` passes all 22 checks.

**USD.** Seven layers: the asset, model, look, rig, anim and the two outfit variants. The
asset has 29 prims, and `inspect` finds no errors. The model layer is 28 MB because it is
written as text (`.usda`).

## Timings

| Step | Seconds | Notes |
|---|---:|---|
| import | 0.14 | |
| skirt | 2.95 | the drape is 2.69 |
| walk | 0.26 | the retarget is 0.05 |
| export_ue5 | 0.66 | |
| usd | 2.27 | export 1.16, Storm render 0.91 |

# Sculpting at 50–100M

Gap list 3, Task 59 measures sculpting on one dense mesh at 25M, 50M and 100M faces, through
the agent tools and by hand in a window, before anything changes for it. The plan's G15 section
holds the targets. `tools/agent/bench_sculpt.py` (headless) and `tools/agent/bench_sculpt_gui.py`
(a Blender window) reproduce every number here.

## Setup

- Blender 5.3.0 Agent, build 02f0899d78e3, Release, with `_agent.make_dense`.
- Hardware:
  - Ryzen 7 9800X3D, 16 threads.
  - 60 GB of RAM. Other applications held about half of it during these runs: 30–35 GB was
    available.
  - RTX PRO 4500 Blackwell, 32 GB. Other applications held 5.2 GB of it.
- Vulkan, Blender's default GPU backend here. `--gpu-backend opengl` was not measured.
- The mesh is `_agent.make_dense(mesh, faces)`:
  - a quad cube-sphere of radius 1, closed;
  - spatially organized with `bke::mesh_apply_spatial_organization`, the order Blender's
    remeshers leave.
- Each headless step runs in a fresh process after making the mesh, so the memory it reports is
  its own plus the mesh's.
- The bench skips a step whose projected peak is above what is available, less 3 GB of
  headroom. The projection is the mesh plus the step's own overhead, scaled from the largest
  size it ran at.

```sh
python3 tools/agent/bench_sculpt.py bench --json agent.json   # headless, 25M 50M 100M
python3 tools/agent/bench_sculpt.py gui --json gui.json       # one window per size
python3 tools/agent/bench_sculpt.py profile stroke --faces 25000000
python3 tools/agent/bench_sculpt.py profile enter_sculpt --faces 25000000   # in a window
```

## Agent tools (headless)

The brush sizes:
- A stroke has 20 dabs, with a radius that covers 200k vertices: 2√(200k / V) on the unit
  sphere's area. "A stroke after that" is the median of three.
- A stamp's square covers 500k vertices.

| Step | Target | 25M faces | 50M faces | 100M faces |
|---|---|---|---|---|
| make the sphere (and evaluate it) | — | 2.91 s | 5.82 s | 13.06 s |
| first `sculpt.stroke` | ≤ 15 s | 8.41 s | 17.41 s ✗ | not run (memory) |
| a stroke after that (20 dabs, 200k verts) | ≤ 1 s | 8.62 s ✗ | 16.69 s ✗ | not run (memory) |
| `vdm_stamp`, 500k verts, no densify | ≤ 1 s | 46.94 s ✗ | not run (memory) | not run (memory) |
| `health.report` | ≤ 10 s | 15.41 s ✗ | 32.21 s ✗ | not run (memory) |
| `health.report`, no self-intersections | ≤ 10 s | 1.27 s | 2.31 s | 5.84 s |
| `snapshot.multiview`, 4 views | ≤ 10 s | 16.68 s ✗ | 29.39 s ✗ | 60.27 s ✗ |
| checkpoint push + restore around a stroke | ≤ 2 s | 0.03 s | 0.06 s | not run (memory) |
| checkpoint memory held through a stroke | ≤ one positions array | 0.28 GB (1.01×) | 0.56 GB (1.01×) | not run (memory) |
| one positions array | — | 0.28 GB | 0.56 GB | 1.12 GB |
| save the .blend | ≤ 90 s | 0.19 s | 0.55 s | 1.55 s |
| reload the .blend (and evaluate it) | ≤ 90 s | 0.27 s | 0.62 s | 1.58 s |
| peak resident memory (largest step run) | ≤ 40 GB | 17.30 GB | 23.84 GB | 21.35 GB |

The mesh itself is resident at 2.1, 3.7 and 6.6 GB. Each step's own memory above it, in GB:

| Faces | first stroke | stroke | `vdm_stamp` | health | health, no self-isect | snapshot | checkpoint | reload |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 25M | 9.3 | 10.0 | 15.2 | 8.2 | 0.9 | 3.9 | 10.2 | 3.0 |
| 50M | 18.8 | 19.9 | — | 16.2 | 1.7 | 7.6 | 20.5 | 5.9 |
| 100M | — | — | — | — | 3.5 | 14.7 | — | 11.9 |

The checkpoint's held memory is what dropping it frees after a stroke, without restoring. That
is the array the stroke stopped sharing with it, one positions array, plus the memfile's few MB
of its own. It is stable to 2 MB across runs.

`checkpoint.list()` reports 0.54 GB at 25M, more than the checkpoint holds: it counts the
arrays it shares with the live file as its own. RSS differences around the stroke itself are
noise, because a stroke allocates and frees gigabytes the allocator keeps.

## By hand (in a window)

Each size runs in one Blender window: a 2100 × 1233 3D view in solid shading, with the sphere
filling the view from the front. The steps run in order: make the sphere, enter sculpt mode,
30 dabs, 60 orbit frames, undo one dab, exit.

How each step is measured:
- **Dab:** `sculpt.brush_stroke` with one sample of the Draw brush, sized to cover 500k
  vertices, then `ed.undo_push` (a stroke made by hand pushes its undo step when it ends),
  then one window draw (`wm.redraw_timer`; `DRAW_WIN` until Task 62, which found that on Vulkan
  it never submits the frame, and switched to `DRAW_WIN_SWAP` with VSync off). The median and
  95th percentile leave out the first dab.
- **Orbit:** each frame turns the view 3° and draws.
- **Exit:** `mode_set`, then an evaluation and a draw.
- **GPU memory:** `nvidia-smi` after each step. Other applications' share at the start is
  subtracted.

| Step | Target | 25M faces | 50M faces | 100M faces |
|---|---|---|---|---|
| make the sphere (and evaluate it) | — | 3.07 s | 6.31 s | 12.66 s |
| enter sculpt mode (to the first frame) | ≤ 20 s | 1.24 s | 2.52 s | crashes |
| dab latency, Draw covering 500k verts, median | ≤ 33 ms | 11.38 ms | 26.74 ms | — |
| dab latency, 95th percentile | ≤ 50 ms | 23.21 ms | 47.24 ms | — |
| frame while orbiting, median | ≤ 50 ms | 9.01 ms | 19.42 ms | — |
| frame while orbiting, 95th percentile | ≤ 50 ms | 15.81 ms | 22.06 ms | — |
| undo one stroke | ≤ 1 s | 0.02 s | 0.06 s | — |
| undo memory kept per dab | ≤ 3× the brush's positions (17 MB) | 15.25 MB | 40.67 MB ✗ | — |
| exit sculpt mode | ≤ 10 s | 0.35 s | 1.45 s | — |
| peak resident memory | ≤ 40 GB | 9.07 GB | 21.52 GB | 17.99 GB (make only) |
| GPU memory, Blender's, object mode after make | — | 4.19 GB | 8.28 GB | 16.47 GB |
| GPU memory, Blender's, most at any step | — | 15.65 GB | 26.11 GB | — |

Notes on these numbers:
- **Undo memory kept per dab** is the resident growth over the 30 dabs, divided by 30. The
  plan's bound is 3× the touched nodes' data. The positions under the brush (500k × 12 B) are a
  lower bound for that data. The figure is noisy: 15–22 MB at 25M across three runs.
- **Run to run,** the 25M dab 95th percentile varied from 23 to 32 ms.

**At 100M faces, entering sculpt mode crashes Blender** (SIGSEGV), every time, in its first
frame. The crash is in the NVIDIA driver, under `VmaAllocator_T::AllocateVulkanMemory`, reached
from `extract_positions` → `gather_to_corner_gpu`. The cause is GPU memory:
- Object-mode batches take 0.165 GB per million faces.
- Sculpt mode adds 6.9 GB at 25M and 13.5 GB at 50M (0.27 GB per million), on top of the
  object-mode batches, which stay resident.
- At 100M, 16.5 GB plus about 27 GB, plus the 5.2 GB other applications hold, is past the
  card's 32 GB.
- The 50M run already filled the card (32.08 of 32.62 GB, sampled once a second).

The driver crashes instead of returning out-of-memory.

Without spatial order, entering sculpt mode at 25M took 1.69 s instead of 1.24 s, and
`mode_set` alone 1.06 s instead of 0.44 s. The difference is `pbvh::Tree::from_mesh` building
the tree. The other rows did not change.

## Where the time goes

`eu-stack` sampling, as Task 47 did it. Each step loops at 25M faces and is sampled 150 times,
every 50 ms. The shares are of the main thread's samples. "Busy" counts every thread's samples
outside waits.

**A later agent stroke (8.6 s):** the corner-triangle BVH that `agent::run_stroke` builds for
every stroke.

| Function | Inclusive | Self |
|---|---:|---:|
| `bke::bvhtree_from_mesh_corner_tris_ex` → `create_tree_from_tris` | 87% | 5% |
| `BLI_bvhtree_balance` → `non_recursive_bvh_div_nodes_task_cb` | 41% | 41% (79% of busy samples, all threads) |
| `BLI_bvhtree_new`: `calloc` and `memset` of the tree | 23% | 23% |
| `BLI_bvhtree_insert` → `create_kdop_hull` | 17% | 17% |
| `bke::mesh::normals_calc_verts` | | 3% of busy samples |
| `agent::gather` (copying positions) | 5% | 1% |
| the KD-tree (`KDTreeNew`, `TreeBuilder`) | 1–2% | |

The BVH is also the stroke's memory: 10 GB above the mesh at 25M and 20 GB at 50M.

**`vdm_stamp` (47 s):** Python and NumPy over whole-mesh arrays.

| Function | Inclusive |
|---|---:|
| the interpreter and NumPy (frames without symbols) | 90% (55% self) |
| `memmove`: copying arrays | 35% self |
| `foreach_getset` | 16% |
| per-element RNA iteration (`Mesh_loops_next`, `rna_raw_access`) | 12% |

The stamp moves 531k vertices. To do that it reads every position and corner, and computes an
area vector for all 25M faces. It holds 15 GB above the mesh while doing so.

**`health.report` (15.4 s):** the self-intersection test.
- `BLI_bvhtree_overlap_self` → `tree_overlap_traverse_cb`: 73% inclusive, 45% of busy samples.
- `agent::self_isect_cb`: 19%.
- The corner-triangle BVH build: 4%.
- The rest of the report takes 1.27 s.

**`snapshot.multiview` (16.7 s):** the wireframe pass of the agent rasterizer.
- `agent::draw_wire`: 77% inclusive, 73% self. It runs mostly on one thread and walks every
  edge in every view.
- `agent::rasterize`: 17%.
- `agent::clip_triangles`: 5%.

**Entering sculpt mode, in a window (1.2 s at 25M):** GPU buffer creation for the paint-BVH draw
cache.

| Function | Inclusive |
|---|---:|
| `workbench::Instance::sculpt_sync` → `pbvh::DrawCacheImpl::ensure_tris_batches` → `flush_vbo_data` | 67% |
| `VKVertexBuffer::allocate` | 55% |
| `VKStagingBuffer::VKStagingBuffer` | 24% |
| `VKIndexBuffer::allocate`, at the first draw | 21% |
| `ioctl`, inside VMA's `AllocateDedicatedMemory` | 97% self |

Every node's buffers get their own device allocation, all at once on entering.

## The plan's candidates

| Candidate | Verdict | Evidence |
|---|---|---|
| The global-undo memfile push when entering sculpt mode | Ruled out | Encoding a memfile of the 25M file takes 1–4 ms. A checkpoint push uses the same encoder, and shares the mesh's arrays instead of copying them. No memfile frame appears in the profile of entering. |
| `pbvh::Tree::from_mesh` versus `from_spatially_organized_mesh` | Minor | About 0.6 s of entering at 25M without spatial order. It is not in the profile with spatial order. A .blend saved and reopened loses its spatial groups (they are runtime data), so it takes the slower path. |
| Draw-cache creation for every node at once | **Confirmed** | All of entering's time at 25M. Its GPU memory, beside the object-mode batches, is what crashes 100M. |
| Whole-mesh normal recalculation | Minor | 3% of a stroke's busy samples. Not seen by hand. |
| Copying positions shared with an undo step or the evaluated mesh | Ruled out as a cost | A checkpoint holds exactly one positions array (1.01×) through a stroke. `agent::gather` is 5% of a stroke. |
| Per-stroke KD-tree, corner-tri BVH and vertex-to-edge map in `agent_sculpt.cc` | **Confirmed** for the BVH | 87% of a stroke, and 10–20 GB of its memory. The KD-tree takes 1–2%. The Draw brush builds no vertex-to-edge map (Smooth does; not profiled). |

Four costs are outside the candidates: `vdm_stamp`'s whole-mesh Python, health's
self-intersection traversal, snapshot's single-threaded wireframe, and the GPU memory.

## What stops 100M

- **Agent tools: memory.**
  - Strokes, stamps, health and checkpoints each add their own large structures above the mesh,
    in proportion to it.
  - At 100M their projected peaks are 45–69 GB. This machine has about 30 GB available, and
    the plan's target is 40 GB. So the bench did not run them.
  - The steps that did run at 100M were reload, save, snapshot and health without
    self-intersections. All fit, with peaks of 6.6–21.4 GB.
- **By hand: GPU memory.** Sculpt mode keeps the object-mode batches and adds every node's
  buffers. At 100M that needs more than the 32 GB card, and the Vulkan driver crashes instead
  of failing.

Where each finding is picked up:
- **Task 60's persistent index:** the stroke's BVH. `vdm_stamp` gets `_agent.sculpt_query`.
- **Task 61:** the checkpoint's size accounting, since memfiles already share the mesh's arrays,
  and the health and snapshot costs above.
- **Task 62:** the GPU memory and per-node allocation when entering sculpt mode.

## With the sculpt index (Task 60)

At or above `sculpt.DENSE_FACES` (2M faces), `sculpt.stroke` and `vdm_stamp` work on a sculpt
index kept with the mesh between calls. The index is the paint BVH that sculpt mode builds
(`pbvh::Tree::from_mesh`). A call reads only the leaves it reaches:
- The first call on a mesh builds the index.
- Each call after that hashes the positions to notice edits made by anything else.

The results equal the per-call path's: `test_sculpt_dense` compares every brush, a sculpt layer,
n-gons, a concave quad and both stamp paths at 1e-6.

The same bench, rerun after Task 60:

| Step | Target | 25M faces | 50M faces | 100M faces |
|---|---|---|---|---|
| first `sculpt.stroke` (builds the index) | ≤ 15 s | 0.63 s | 1.40 s | 3.99 s |
| a stroke after that (20 dabs, 200k verts) | ≤ 1 s | 0.18 s | 0.19 s | 0.19 s |
| first `vdm_stamp` (builds the index) | ≤ 15 s | 1.00 s | 2.02 s | 3.65 s |
| `vdm_stamp` after that, 500k verts, no densify | ≤ 1 s | 0.18 s | 0.24 s | 0.32 s |
| memory a stroke adds above the mesh | — | 1.4 GB | 2.8 GB | 5.6 GB |
| memory a stamp adds above the mesh | — | 1.2 GB | 2.0 GB | 3.4 GB |
| peak resident memory (largest step) | ≤ 40 GB | 10.32 GB | 20.00 GB | 21.63 GB |

Before the index, the corresponding numbers were:
- A stroke after the first: 8.62 s and 16.69 s, and not run at 100M (projected 45 GB).
- A stamp: 46.94 s at 25M, and not run at 50M or 100M.

A stroke after the first no longer depends on the mesh's size. Hashing every position costs
hundredths of a second: such a stroke takes 0.18 s at 25M and 0.19 s at 100M. The index's build
does grow with the mesh (0.9 s at 50M).

At 50M the index holds 0.8 GB, plus the mesh's vertex-to-face map that normals use. Smoothing
adds a vertex-to-edge map, about 2 GB at 100M.

The bench's stamp row is now timed as the stroke rows are: the first stamp on its own row, then
the median of three after it. The first stamp builds the index (1.63 s at 50M, of which the build
is 0.91 s; the stamps after it took 0.23–0.27 s). The rest of the table (health, snapshot,
checkpoint, save, reload) is unchanged. `bench-out/task60_agent.{md,json}` has it in full.

Known limits:
- `vdm_stamp(densify=True)` on a dense mesh still splits edges through bmesh, over the whole
  mesh, and the new topology rebuilds the index.
- A dab exactly equidistant from two surface points, such as one on a mirror plane, may snap to
  the other one than the per-call path picks.
- Up to three indexes are kept. One whose mesh was removed or rebuilt is let go at the next stroke.

## Checkpoints, health and snapshots (Task 61)

**Checkpoints.** A memfile already shares a mesh's arrays with the file instead of copying them,
so a checkpoint of a dense mesh costs almost nothing until an edit replaces an array. Only the
sizes were wrong. A checkpoint's size counted each shared array at the size it had when pushed,
divided among its users then, and the size never changed afterwards. So a 25M-face checkpoint read
as tens of MB while holding nothing extra, and one pushed before a remesh read as half of what it
kept.

A size is now the memory the checkpoint holds:
- its own records (about 0.4 MB for an empty file, whatever the mesh's size);
- the arrays that only checkpoints still keep, each split between the checkpoints holding it.

`checkpoint.list()` reports these sizes, and the 4 GiB limit sums them when a checkpoint is
pushed. A stroke makes each checkpoint taken before it hold one positions array: 1.12 GB at 100M
faces, reported and measured alike (1.00×). Memfiles did not keep the sizes of the arrays they
share, so `writefile.cc` now records them (two lines, marked `BlenderAgent`).

**Health.** Self-intersections used to build and cache one binary BVH over the whole mesh (7 GB
at 25M). Its overlap ran on two threads, one per child of the root. `health.report` now tests
triangles leaf by leaf over a paint BVH:
- It uses the sculpt index's tree when the mesh has one, and otherwise builds a tree for the call.
- Each leaf's triangles get a small BVH. That BVH is tested against itself, and against the
  triangles of each later leaf that reach into the leaf's bounds.
- The pairs are exactly those one whole-mesh BVH finds (`test_self_intersections_across_leaves`
  checks crossing grids against their known pairs, including pairs across leaves).
- The leaves run on every thread: 9× the single-threaded speed on this 16-thread machine.
- Nothing stays cached afterwards.

At 25M, the report without self-intersections takes 1.15 s. Self-intersections add 1.3 s with the
index already built, and about 0.15 s more without it.

**Snapshots.** At 25M, three quarters of `snapshot.multiview`'s time went to drawing the wire.
That wire covered every pixel of the mesh, so the bench's sheets were black discs. Now an object
with more edges than a cell has pixels is drawn shaded, without its wire, and the result names it
in `wire_skipped` (also in the MCP snapshot). Binning triangles into bands and clipping them at the
near plane now run in ordered chunks on every thread. Each band keeps the serial order, so where
two triangles are at exactly the same depth the earlier one still wins
(`test_raster_ties_keep_mesh_order`).

The bench, rerun after Task 61 (`bench-out/task61_agent.{md,json}`):

| Step | Target | 25M faces | 50M faces | 100M faces |
|---|---|---|---|---|
| `health.report` | ≤ 10 s | 3.03 s | 6.75 s | 16.09 s ✗ |
| `health.report`, no self-intersections | ≤ 10 s | 1.18 s | 2.47 s | 5.50 s |
| `snapshot.multiview`, 4 views | ≤ 10 s | 1.69 s | 3.49 s | 6.56 s |
| checkpoint push + restore | ≤ 2 s | 0.00 s | 0.01 s | 0.04 s |
| checkpoint memory held through a stroke | ≤ one positions array + 64 MB | 0.28 GB (1.01×) | 0.56 GB (1.01×) | 1.12 GB (1.00×) |
| checkpoint size reported through a stroke | ≤ one positions array + 64 MB | 0.28 GB (1.00×) | 0.56 GB (1.00×) | 1.12 GB (1.00×) |
| peak resident memory (largest step) | ≤ 40 GB | 5.81 GB | 10.90 GB | 20.78 GB |

Before Task 61:
- `health.report` took 14.57 s at 25M and 32.16 s at 50M. It was not run at 100M, where its peak
  was projected at 40 GB; it now peaks at 11.7 GB there.
- `snapshot.multiview` took 14.18 s, 26.94 s and 56.84 s.

The stroke, stamp, save and reload rows are unchanged within noise.

Known limits:
- `health.report` at 100M takes 16 s, over the 10 s target:
  - 5.5 s for the report without self-intersections, which no profile has looked at yet;
  - building a tree when no stroke has built the index;
  - about 7 s of leaf work.
- A dense mesh's wire is never drawn in a snapshot. `_agent.raster_view(wire=True)` still draws it.
- The 4 GiB limit is checked when a checkpoint is pushed. A checkpoint whose arrays the file
  stops using after that is not dropped until the next push.

## Sculpt mode at 50–100M (Task 62)

**The window bench drew nothing on the GPU.** On Vulkan, `wm.redraw_timer(type='DRAW_WIN')`
records a frame but never submits it; only a draw that swaps does. So Task 59's window rows timed
the CPU's half of each frame. Worse, a GPU buffer freed by a draw is destroyed only after a
submission, so GPU memory only grew: each rebuild of the object's batches added 4.1 GB at 25M.
The bench now draws with `DRAW_WIN_SWAP`, launched with `--gpu-vsync off` so a presented frame is
not rounded up to the display's refresh. The "before" figures below are Task 59's build, rerun on
the fixed bench (`bench-out/task62_before3_gui.{md,json}`).

**Why 100M crashed.** Its first sculpt-mode frame held all of these at once:
- the object-mode batches, which stay resident in sculpt mode;
- every node's vertex and index buffers;
- a staging copy of each of those buffers, in device memory (with resizable BAR, VMA puts
  staging there), alive until the frame completes;
- the face-corner positions buffer, rebuilt because the wireframe overlay asks every mesh for
  its loose-edges batch, even a mesh with no loose edges.

Two changes, each its own commit and marked `BlenderAgent` in the source:
- **Write in place** (`vk_buffer.cc`, `vk_vertex_buffer.cc`, `vk_index_buffer.cc`). When the
  device's host-visible device-local memory spans its largest device-local heap (resizable BAR),
  vertex buffers with data and index buffers are allocated mappable. Their first upload is then a
  direct write, with no staging copy. Later uploads, and buffers a frame may still be reading,
  go through staging as before. Without resizable BAR nothing changes.
- **No loose-edges batch without loose edges** (`draw_cache_impl_mesh.cc`). A plain mesh whose
  `loose_edges()` is empty gets no batch. Sculpt mode no longer extracts the corner positions.
  A mesh with loose edges still draws them.

GPU memory in the first sculpt-mode frame:

| First sculpt-mode frame | 25M faces | 50M faces |
|---|---|---|
| above the start, before | 9.24 GB | 18.36 GB |
| above the start, with write in place | 6.33 GB (−31%) | 12.80 GB (−30%) |
| above the start, with both | 4.61 GB | 9.29 GB |
| added over object mode, before → with both | 5.07 → 1.69 GB | 10.06 → 3.57 GB |

The loose-edges change cuts the total above the start by 27%, below the brief's 30% line,
because that total includes the object-mode batches it does not touch. It halves what sculpt mode
adds (−51%, −50%), which is the memory it targets. It was kept on that figure, as a ruling in the
ledger.

The window steps after Task 62 (`bench-out/task62_loose_gui.{md,json}`):

| Step | Target | 25M faces | 50M faces | 100M faces |
|---|---|---|---|---|
| make the sphere (and evaluate it) | — | 3.28 s | 6.73 s | 13.21 s |
| enter sculpt mode (to the first frame) | ≤ 20 s | 0.93 s | 2.15 s | 5.78 s |
| dab latency, Draw covering 500k verts, median | ≤ 33 ms | 26.02 ms | 45.98 ms ✗ | 91.04 ms ✗ |
| dab latency, 95th percentile | ≤ 50 ms | 39.02 ms | 67.18 ms ✗ | 120.63 ms ✗ |
| frame while orbiting, median | ≤ 50 ms | 20.79 ms | 41.08 ms | 79.29 ms ✗ |
| frame while orbiting, 95th percentile | ≤ 50 ms | 24.72 ms | 47.37 ms | 87.77 ms ✗ |
| undo one stroke | ≤ 1 s | 0.03 s | 0.07 s | 0.12 s |
| undo memory kept per dab | ≤ 3× the brush's positions (17 MB) | 14.15 MB | 24.52 MB ✗ | 43.65 MB ✗ |
| exit sculpt mode | ≤ 10 s | 0.37 s | 0.72 s | 1.46 s |
| peak resident memory (largest step) | ≤ 40 GB | 8.27 GB | 14.15 GB | 26.56 GB |
| GPU memory, Blender's, object mode after make | — | 2.92 GB | 5.72 GB | 11.26 GB |
| GPU memory, Blender's, most at any step | — | 5.01 GB | 10.06 GB | 19.86 GB |

Before, at 25M and 50M: entering took 1.11 s and 2.50 s, and Blender's GPU memory peaked at
9.24 GB and 18.36 GB. At 100M, entering sculpt mode crashed the driver. It now enters in 5.8 s,
and Blender's GPU memory peaks at 19.9 GB of the card's 32.6 GB.

**Frame times move with the machine.** The same build measured a 25M orbit median of 16–23 ms
across one afternoon. The user's own GPU applications share the card. The dab and orbit rows
above are slower than the "before" run (17.4 ms orbit at 25M) for that reason, not because of the
changes. An A/B in one sitting, the build without the loose-edges change, gave 23.3 ms orbit and
27.6 ms dab at 25M, against 21.8 ms and 23.1 ms with it.

**What's left: the frame.** At 50–100M the dab and orbit rows are one frame's draw. A dab's
stroke and undo push take about 5 ms. The frame's profile at 50M (`bench-out/profile_orbit_50M_task62.txt`)
is per-leaf work, with no single hotspot:
- 39% in workbench's opaque pass: one indirect draw per leaf, binding its vertex attributes, and
  checking its buffers for uploads;
- 29% waiting for the render graph's submission.

The leaf size is `MESH_LEAF_LIMIT`: 2,500 faces, so at least 20,000 leaves at 50M. It is a
compile-time constant that also sizes every brush's stack buffers, the spatial organizer's
groups, the undo nodes and the agent's sculpt index. Fewer leaves, or several leaves per draw
call, is more than a contained change, so Task 62 stops here. The undo memory kept per dab grows
with the mesh (14, 25 and 44 MB at 25, 50 and 100M; noisy) and is left too.

**Spatial order after merges.** Sculpt mode builds its tree fastest from a mesh's spatial groups
(`from_spatially_organized_mesh`). `make_dense` and `sculpt.remesh` (Blender's voxel remesher)
already leave them. A `merge_region` that replaces faces builds a new mesh, which lost them. At
`sculpt.DENSE_FACES` faces or more it now reorders the result (`_agent.dense_merge(...,
spatial_order=True)`); a merge that writes values in place keeps the groups it had.
`sculpt.index_info()["spatially_organized"]` reports whether a mesh has them
(`test_remesh_output_is_spatially_organized`). At 10M faces, organizing takes 0.67 s and saves
0.25 s for each tree built afterwards: sculpt mode's on each entry, and the sculpt index's.

**The profiler.** `bench_sculpt.py profile` stopped reading Blender's output once the loop
started. A window draw prints a report on every call, so in a looping window step the pipe
filled and Blender's main thread waited in `write()`: three quarters of the samples. It now keeps
reading. The `gui` bench was never affected.

Known limits:
- At 50M a dab takes 46 ms (median) against the 33 ms target. At 100M a dab takes 91 ms and an
  orbit frame 79 ms (about 12 frames a second). Both are the per-leaf cost of drawing a frame.
- Undo memory kept per dab: 25 MB at 50M and 44 MB at 100M, against 17 MB.
- Write in place needs resizable BAR. Without it the staging copies remain, and 100M may not fit a
  32 GB card.

## Final, against the baseline (Task 63)

Both benchmarks rerun on the final build. Each cell is baseline → final.

**Agent tools (headless).** The baseline is Task 59's run, before any G15 change
(`bench-out/task63_final_agent.{md,json}` for the final):

| Step | Target | 25M faces | 50M faces | 100M faces |
|---|---|---|---|---|
| make the sphere (and evaluate it) | — | 2.91 → 3.33 s | 5.82 → 7.02 s | 13.06 → 14.07 s |
| first `sculpt.stroke` | ≤ 15 s | 8.41 → 0.64 s | 17.41 ✗ → 1.48 s | not run (memory) → 4.01 s |
| a stroke after that (20 dabs, 200k verts) | ≤ 1 s | 8.62 ✗ → 0.19 s | 16.69 ✗ → 0.19 s | not run → 0.20 s |
| first `vdm_stamp` (builds the index) | ≤ 15 s | — → 1.86 s | — → 1.90 s | — → 5.05 s |
| `vdm_stamp` after that, 500k verts | ≤ 1 s | 46.94 ✗ → 0.20 s | not run → 0.39 s | not run → 0.96 s |
| `health.report` | ≤ 10 s | 15.41 ✗ → 3.57 s | 32.21 ✗ → 7.45 s | not run → 17.30 s ✗ |
| `health.report`, no self-intersections | ≤ 10 s | 1.27 → 1.50 s | 2.31 → 2.77 s | 5.84 → 6.28 s |
| `snapshot.multiview`, 4 views | ≤ 10 s | 16.68 ✗ → 1.93 s | 29.39 ✗ → 3.68 s | 60.27 ✗ → 7.42 s |
| checkpoint push + restore | ≤ 2 s | 0.03 → 0.01 s | 0.06 → 0.02 s | not run → 0.06 s |
| checkpoint memory held through a stroke | ≤ one positions array + 64 MB | 0.28 → 0.28 GB | 0.56 → 0.56 GB | not run → 1.12 GB |
| save the .blend | ≤ 90 s | 0.19 → 0.22 s | 0.55 → 0.67 s | 1.55 → 1.94 s |
| reload the .blend (and evaluate it) | ≤ 90 s | 0.27 → 0.47 s | 0.62 → 0.86 s | 1.58 → 1.72 s |
| peak resident memory (largest step run) | ≤ 40 GB | 17.30 → 5.74 GB | 23.84 → 11.06 GB | 21.35 → 21.33 GB |

At 100M the baseline's peak covers only the steps that fit. The final's covers every step.

**By hand (in a window).** The baseline is Task 59's build: the three GPU commits of Task 62
reverted, run on the fixed bench in the same sitting as the final, at 25M and 50M
(`bench-out/task63_baseline_gui.*`, `bench-out/task63_final_gui.*`). The bench's memory check
skipped 100M on the day (it projected 26.0 GB against 25.2 GB free). So the final 100M column is
Task 62's run of the same draw and GPU code (`bench-out/task62_loose_gui.*`). The baseline at
100M is Task 59's: entering sculpt mode crashed.

| Step | Target | 25M faces | 50M faces | 100M faces |
|---|---|---|---|---|
| make the sphere (and evaluate it) | — | 3.32 → 3.34 s | 7.25 → 7.17 s | 12.66 → 13.21 s |
| enter sculpt mode (to the first frame) | ≤ 20 s | 1.15 → 0.96 s | 2.73 → 2.27 s | crashes → 5.78 s |
| dab latency, median | ≤ 33 ms | 21.08 → 21.72 ms | 45.19 ✗ → 49.88 ms ✗ | — → 91.04 ms ✗ |
| dab latency, 95th percentile | ≤ 50 ms | 38.03 → 37.61 ms | 63.91 ✗ → 72.07 ms ✗ | — → 120.63 ms ✗ |
| frame while orbiting, median | ≤ 50 ms | 19.22 → 20.43 ms | 43.36 → 42.17 ms | — → 79.29 ms ✗ |
| frame while orbiting, 95th percentile | ≤ 50 ms | 20.85 → 22.01 ms | 47.74 → 47.22 ms | — → 87.77 ms ✗ |
| undo one stroke | ≤ 1 s | 0.04 → 0.03 s | 0.08 → 0.07 s | — → 0.12 s |
| undo memory kept per dab | ≤ 17 MB | 13.95 → 14.93 MB | 27.26 ✗ → 5.54 MB | — → 43.65 MB ✗ |
| exit sculpt mode | ≤ 10 s | 0.37 → 0.37 s | 0.73 → 0.79 s | — → 1.46 s |
| peak resident memory (largest step) | ≤ 40 GB | 8.29 → 8.29 GB | 14.41 → 13.71 GB | — → 26.56 GB |
| GPU memory, Blender's, object mode after make | — | 4.20 → 2.90 GB | 8.30 → 5.69 GB | 16.47 → 11.26 GB |
| GPU memory, Blender's, most at any step | — | 9.28 → 4.98 GB | 18.38 → 10.03 GB | crashes → 19.86 GB |

Dab and orbit times are the same within noise: Task 62 changed GPU memory, not the per-leaf cost
of a frame. The undo memory per dab is noise-dominated at 50M: 5.5 to 29 MB across five runs of
the same steps.

Targets still missed, all recorded in the README's known limits:
- **By hand, frame time at 50–100M.** A dab takes 50 ms at 50M and 91 ms at 100M; an orbit
  frame takes 79 ms at 100M. The cause is the per-leaf cost of drawing a frame (see Task 62).
- **Undo memory per dab at 100M**: 44 MB against 17 MB.
- **`health.report` at 100M**: 17.3 s against 10 s. Of that, 6.3 s is the report without
  self-intersections, which no profile has examined (see Task 61).

G15's review of this half (the GPU and draw changes, the merge's spatial order, the benches)
found one Important issue, now fixed. Blender's spatial organizer moves vertex weights but not
group memberships: writing a weight of 0 only zeroes an entry that exists. So after a merge,
vertices sat in groups they were not in, at weight 0, and members at weight 0 dropped out.
`dense_merge` now moves each vertex's deform data with it
(`test_remesh_output_is_spatially_organized` compares memberships with an unordered merge's).

# The third gap list on real assets

Task 64 ran gap list 3's tools on the Wanderlight assets (copied to scratch first) and on a
dense sphere:

- animation layers over Lyra's retargeted walk, merged and exported for UE5;
- an Edit Poly stack and a mid-poly chamfer on `SM_Chest_Base`, exported for UE5;
- a baked VDM ornament and a row of studs on `SM_Shrine`;
- a stroke, a VDM stamp and a checkpoint rollback on a sphere of 100M faces.

`tools/agent/validate_gap3.py` reproduces every number here. They come from a run on
2026-12-02, on the code at commit 1cb5c2f9 (the script itself came in the next commit), on the
machine of Task 59's setup, with 22.5 GB of RAM available when the sphere was made.

## Running it

```sh
~/BlenderAgent/install/blender-5.4-agent/blender -b --factory-startup \
    --python tools/agent/validate_gap3.py -- <assets_dir> <out_dir> \
    [--dense-faces 100000000] [--cell 320] [--blend]
```

`assets_dir` holds `SK_Lyra.fbx`, `SM_Chest_Base.fbx` and `SM_Shrine.fbx`. The script follows
`validate_gap2.py`'s rules, with two additions:

- A step that cannot run on the machine is recorded as skipped, with the reason. The dense
  steps skip when less than 0.145 GB per million faces, plus 3 GB, is available (17.5 GB at
  100M). The exit code is 0 when no step failed.
- The dense steps run last, after the asset scene is emptied. `--dense-faces 0` leaves them out.

The steps:

1. **Lyra.**
   - Retarget gap 2's BVH walk (73 frames).
   - Add an ADDITIVE layer, `ArmSwing`, masked to the upper arms. Its keys swing them ±20°
     about the side axis on top of what Base plays, changing sides every 12 frames (a step).
   - Add an OVERRIDE layer, `HeadTurn`, at weight 0.75, masked to the head. It looks 35° left,
     then right. Its keys are solved through the weight, so the stack plays the asked pose.
   - Export the walk for UE5 before merging, which must be refused. Then merge every layer into
     one action, export that, and read it back with `verify`.
   - Compare what the stack played with what the merged action plays, at every frame: the
     channels, by `evaluate`, and every bone's head and tail in the world.
2. **Chest.**
   - Tag the lid's top (the faces facing up within 4 mm of the highest point). EXTRUDE it 2 cm
     ("Raise"), then BEVEL the edges of what the extrude made on top ("Round": 6 mm, two
     segments).
   - Raise the extrude to 4 cm with `modstack.update`, and check that the bevel downstream
     follows: the same faces, the top 2 cm higher.
   - `mid_poly` (4 mm, two segments, edges over 30°), with `shading_report` before and after.
   - Export for UE5 and `verify`.
3. **Shrine.**
   - Sculpt an ornament on a `vdm_grid`: a DRAW ring, a DRAW knob inside it, and a GRAB that
     hooks the knob over. `bake_vdm` it to EXR.
   - Stamp it (`vdm_stamp`, densify on, 14 cm) on the basin's front wall, a little below the
     middle.
   - Lay rivets (1.8 cm across, 2 cm tall) with `insert.along` every 12 cm along the rim's
     front edge loop, 5 cm down the wall. The path is read before the stamp splits that wall.
   - Check the mesh's health before and after each step, and snapshot it with the face sets on
     the ramp.
4. **The sphere, 100M faces.**
   - `make_dense`, then two DRAW strokes of 20 dabs. The first builds the sculpt index.
   - Two `vdm_stamp`s of the shrine's ornament over 500k vertices, without densify.
   - Push a checkpoint, stroke, and restore. A BLAKE2 digest of every position, taken before
     the stroke, after it and after the restore, shows what came back.

## What the run found and what changed

The first runs found two defects, and the final review a third in the same BEVEL. All were
fixed before the runs recorded here, each with a test that failed first. The chest's figures are
from a rerun after the third fix (`--dense-faces 0`); the rest are from the full run.

| Finding | Fix | Before | After |
|---|---|---|---|
| A VDM stamp in the middle of one big face did nothing. The shrine's basin wall is one 1.07 × 0.42 m quad. `densify` split only edges with an end inside the stamp's reach, and no edge had one, so the stamp warned and moved nothing. | 820e0801: `densify` splits every long edge that passes within the reach. A face the centre lies over, with every edge out of reach, is split down to the centre. | 0 vertices moved | 6,765 moved; 35,475 added |
| A BEVEL of a face selection's edges tented the chest's lid. The lid's top is four coplanar triangles, so their flat diagonals were bevelled too, and where flat bevelled edges meet the vertex rises by about 0.2 × the width (as the Bevel modifier's does: 1.24 mm at 6 mm). | 1cb5c2f9: a BEVEL of edges leaves out edges whose faces meet at under 0.5°. | the lid's top 2.07 cm above the extrude | flat, at the extrude's height |
| Every BEVEL of edges was 10 cm wide, whatever `width` asked: `width` went to the Mesh Bevel node's `Offset`, which it reads for vertex bevels only. Edge bevels read four per-side offsets, 0.1 by default. The 6 mm "Round" was 10 cm, which is why the tent above rose 2 cm. | c9a0d951: `width` goes to the four edge offsets. | the top face 10 cm in from each edge (clamped) | 6 mm |

![The chest after the stack and mid_poly: clay (top) and normals (bottom), from the front, right and front right](img/validation_gap3_chest.png)

![The basin's front, cropped: the ornament under the rim and the studs along it. Clay (top); face sets on the ramp (bottom), the studs' in red](img/validation_gap3_shrine.png)

![The ornament, cropped: clay (top) and normals (bottom). From the right, the hook overhangs the wall](img/validation_gap3_ornament.png)

## The numbers

**Lyra's layers.**

| Measure | Value |
|---|---|
| Keys | 7 on `ArmSwing`, 4 on `HeadTurn`. The largest gap between a pose asked for and the pose the stack then plays is 1.1e-6. |
| What the layers add | the hands move up to 12.9 cm (left) and 11.8 cm (right); the head's tip 3.5 cm |
| Bones outside the masks | 0.0 mm from the walk alone |
| Export before merging | refused: "'Lyra_Walk' is the Base layer of 'root', under tracks that play (ArmSwing, HeadTurn): merge them with agent.anim_layers.merge first" |
| Merge | 0.09 s. One action, active; no tracks left. |
| Merged against the stack, 73 frames | every channel equal (0.0 m, 0.0°, scale 0.0) and every bone's head and tail 0.0 mm apart |
| UE5 export | `SK_Lyra.fbx` and `A_Lyra_Walk_Layered.fbx`; `verify` passes 18 checks |

`check` reports 6 naming notes and the FBX import's unapplied 0.01 scale, as in gap 2.

**The chest's stack.** The tag takes the lid's four triangles. Raise takes the mesh from 300 to
304 faces, and Round to 312. After the update the top stands at 0.512 m instead of 0.492 m.
The bevel's faces stay 8 and the mesh stays 312 faces. The update takes 0.004 s.

**The chest's mid-poly.** The chamfer takes 338 edges and adds 1,332 faces (1,644 in all).

| Flats (faces the chamfer keeps) | Before | After | After, triangulated as an engine sees it |
|---|---:|---:|---:|
| 95th percentile of the shading's turn | 18.4° | 4.8° | 9.1° |
| Largest turn | 38.3° | 16.9° | 15.0° |
| Flats turning more than 2° | 68 of 312 | 16 of 304 | 27 of 448 triangles |
| Triangles rendered | 448 | 3,112 | 3,112 |

Each of the 16 flats still over 2° borders a crease of 15–23°, which the 30° angle chamfer leaves
alone (a known limit in the README). The chest exports for UE5 as `SM_Chest_Base.fbx`, and
`verify` passes 8 checks. `check` reports 2 naming notes.

**The shrine.**

- The ornament's map is 65 × 65. Along the tangent it reaches 0.30 of the radius, the hook's
  overhang, and along the normal 0 to 0.31.
- The stamp moves 6,765 vertices by up to 6.0 cm and densifies the reach with 35,475 more. The
  shrine goes from 373 to 35,848 vertices and from 408 to 68,888 faces.
- The studs' path is the rim's front half: 4 vertices, 3.21 m. `along` lays 27 studs (378
  faces, 27 insert ids, face set 2). Their bases sit within 1.27 cm of the surface. The
  largest gap is at the octagon's corners, where a stud's flat base spans the 45° turn
  (1.8 cm × sin 45°).
- Health:
  - No step makes a non-manifold edge or a degenerate face.
  - The asset's own 24 boundary edges stay as they were. So do its own 172 intersecting face
    pairs, where its parts overlap.
  - After the studs there are 649 intersecting pairs: those 172, plus 477 between studs and the
    wall. JOIN keeps each stud a closed shell standing on the wall; UNION would merge them. No
    stud touches another.

**The sphere, 100M faces.** The G15 tables, against the baseline, are in
[Final, against the baseline (Task 63)](#final-against-the-baseline-task-63). This run agrees
with them.

| Step | Seconds | Notes |
|---|---:|---|
| make the sphere (and evaluate it) | 13.40 | 99,976,344 faces, spatially organized; 6.9 GB resident |
| first stroke (builds the index) | 4.05 | 20 dabs; 625,579 vertices moved |
| a stroke after that | 0.19 | |
| first `vdm_stamp` of the ornament | 1.35 | 226,857 vertices moved (the map is zero over most of the square) |
| a `vdm_stamp` after that | 0.83 | |
| checkpoint push | 0.006 | |
| checkpoint restore | 0.046 | the stroke changed the digest of the positions; the restore brought back the digest from before the stroke |
| a digest of every position | 4.16 | three in the rollback step |
| memory the checkpoint held through the stroke | — | 1.12 GB: one positions array |
| peak resident memory | — | 14.3 GB |

## Timings

| Step | Seconds | Notes |
|---|---:|---|
| lyra_import | 0.10 | |
| lyra_walk | 0.08 | the retarget is 0.04 |
| lyra_layers | 0.36 | keys 0.06; `evaluate` 2.3 ms a frame |
| lyra_merge | 0.38 | the merge is 0.09; the rest is the refused export and the comparisons |
| lyra_export_ue5 | 0.56 | the export is 0.41 |
| chest_modstack | 0.06 | with the import |
| chest_mid_poly | 0.09 | `mid_poly` is 0.012 |
| chest_export_ue5 | 0.02 | |
| ornament_vdm | 0.01 | |
| shrine_stamp | 0.36 | the stamp is 0.34 |
| shrine_studs | 0.13 | `along` is 0.11 |
| shrine_snapshot | 0.68 | three sheets |
| dense_make | 13.40 | |
| dense_stroke | 4.24 | |
| dense_stamp | 2.19 | |
| dense_rollback | 12.89 | the three digests are 12.5 |

# The fourth gap list on real assets

Task 75 ran `agent.ingest.ingest`, gap list 4's pipeline from a generated mesh to a game mesh,
on two raw generator outputs from ResonantHorizon (copied to scratch first):

- `Lyra_raw.glb`, a Meshy character of 1,006,440 triangles, as a CHARACTER;
- `KarstCliff_Left_raw.glb`, a Tripo cliff of 13,998 triangles, as a PROP (no rig).

`tools/agent/validate_gap4.py` reproduces every number here. They come from a run on
2026-12-03, on the code at fc954783 plus Task 75's pipeline (committed with this section), with
the defaults the script passes (`--target-faces 12000 --texture-size 2048`). Task 83 adds the
rest of gap 4's tools to the script, and a driver that runs the characters as MCP jobs: see
[The rest of the fourth gap list](#the-rest-of-the-fourth-gap-list-task-83).

## Running it

```sh
~/BlenderAgent/install/blender-5.4-agent/blender -b --factory-startup \
    --python tools/agent/validate_gap4.py -- <assets_dir> <out_dir> \
    [--target-faces 12000] [--texture-size 2048] [--height H] [--blend]
```

`assets_dir` holds `Lyra_raw.glb` and `KarstCliff_Left_raw.glb`, which are read, never written.
The script follows `validate_gap3.py`'s rules: each asset is one step, recorded in
`out_dir/results.json` with its status, seconds and numbers (or its error), and the exit code is
0 when no step failed. Each asset starts from an empty file. When a pipeline step fails, the
pipeline rolls it back and skips the rest but its `check`, which still records the health of what
was made before. (Until the final review the pipeline skipped its check too, and the script ran it
alone; it still does for a pipeline that skipped it.)

Per asset it records:

- the source's triangles, each pipeline step's seconds, and the peak resident memory;
- the pipeline's warnings, and the step that failed, if one did;
- per final mesh:
  - faces and quad share, and height;
  - the unwrap: islands, texture used, the 95th percentile of stretch, the seam search's cuts
    and whether it met its target;
  - the bake's missed texels and de-light's lighting fit (R²);
  - `health`'s non-manifold edges, and its overlapping and flipped UV faces;
- for a character, the rig's bones against the UE5 mannequin's, and every final mesh's
  unnormalized vertices.

## What the run found and what changed

The pipeline's own test had already found one defect on the synthetic humanoid before these
runs: `auto_seams` left 498 overlapping faces (fixed in fa232911). The runs on the real assets
found five more. Four were fixed, each with a test that failed first; the fifth is a known limit.

| Finding | Fix | Before | After |
|---|---|---|---|
| Retopo refused Lyra: "edge 135597 has (almost) no length". `quad_remesh` merges vertices closer than 6e-5 of the size, but one pass of Blender's merge welds each cluster into its most central vertex, and can leave a vertex just outside the cluster within the distance of it. One such vertex lay on the symmetry cut, 0.97 of QuadriFlow's limit from its neighbour. | 63209216: the merge repeats until a pass merges nothing. | retopo failed | 10,513 faces, all quads, in 13 s |
| `health` counted 3 of the cliff's UV faces as overlapping, but none overlap: two pairs in one island share an edge or a corner. The test shrank UV triangles by 1e-4 in float32. Near u = 1, on triangles 5e-4 across, that is under half a float step, so neighbours touched. | e55810b7: the shrink and the overlap test are in double precision. | 3 | 0 |
| The rig found "no armpits" on Lyra, who stands in an A-pose. Her dress's hem is 0.31 m from the middle: wider than her shoulders with the arms joined (0.25 m). So the torso never widened where the arms join. The crotch was also taken at the hem. | bbd69a69: the armpit is also where the torso swallows a piece beside it on each side. The crotch is where a piece across the midline holds no other piece (a hem holds the legs). | refused: "no armpits" | the dress is seen through |
| Past the dress, Lyra's twin tails were taken for her arms: shoulders at 0.94 of her height, above the neck, returned without an error. | bbd69a69: a shoulder above the neck raises, naming hair. | a wrong rig | refused: "long hair … beside the arm was taken for it; give markers_from_mesh the body mesh alone" |
| Lyra's unwrap stopped before any cut. Her 2,173 edges over 60° cut her into 99 pieces, 94 under 10 faces (ruffles, hair clumps), which spent the 64 islands. | fc954783: when the creases alone cut more than half of `max_islands` pieces, those around pieces under 1/(4 `max_islands`) of the surface stay uncut. | 95 islands, p95 0.69, 3,513 overlapping faces | 28 islands, p95 0.22, 2,198 overlapping faces |

The fifth: Lyra's unwrap still overlaps on 21 % of her faces. Ten islands fold, and 40 cuts do
not fix them: the thin cloth and hair clumps of a 10k-quad retopology are far from developable.
The pipeline says so in its warnings ("10 islands overlap themselves"), and `health` counts them.
A dressed character's UVs need checking, and its seams fixing by hand or with more iterations.

![Lyra after de-light, checked when the rig was refused: clay (top) and UV checker (bottom), from the front, right, back, left, below and three-quarters](img/validation_gap4_lyra.png)

![The cliff: clay (top) and UV checker (bottom)](img/validation_gap4_karst.png)

## The numbers

| | Lyra (CHARACTER) | Cliff (PROP) |
|---|---:|---:|
| Source triangles | 1,006,440 | 13,998 |
| Final faces (quads) | 10,513 (100 %) | 11,452 (100 %) |
| Height | 1.852 m (source 1.900 m) | 0.999 m |
| UV islands | 28 | 35 |
| Texture used | 0.324 | 0.165 |
| Stretch, 95th percentile (target 0.08) | 0.219 | 0.157 |
| Seam cuts (40 at most) | 40, target not met | 40, target not met |
| Overlapping UV faces | 2,198 | 0 |
| Flipped UV faces | 1 | 0 |
| Non-manifold edges | 1 | 0 |
| Missed texels in the bake | 0.12 % | 0 |
| De-light's lighting fit (R²) | 0.30 | 0.34 |
| Rig | refused (hair beside the arms) | none (a prop) |
| Peak memory | 1.9 GB | 1.9 GB |

- **Height.** Lyra's retopology is 4.8 cm shorter than her source. At 10,513 faces it does not
  follow the thin hair ornaments above her twin tails.
- **De-light.** R² is the share of the colour's brightness variation (in log) that the lighting
  model explains. On both assets it is about a third: most of the variation is in the paint, not
  in light the fit can model.
- **Rig.** To rig Lyra, give `rig.markers_from_mesh` a copy of her body with the twin tails
  deleted, then `rig.build_rig` and `skin.bind` on the final mesh.

## Timings

Seconds per pipeline step, on Task 59's machine:

| Step | Lyra | Cliff |
|---|---:|---:|
| import | 1.16 | 0.02 |
| clean | 7.44 | 0.06 |
| normalize | 2.61 | 0.00 |
| symmetry | 2.35 | 0.48 |
| segment | 5.60 | 0.61 |
| retopo | 12.77 | 4.33 |
| uv | 176.03 | 168.50 |
| transfer | 1.28 | 0.41 |
| delight | 3.20 | 1.61 |
| rig | 0.58 (refused) | — |
| skin | skipped | — |
| check | skipped (run after: about 1 s) | 0.12 |
| **ingest** | **213.04** | **176.13** |

The unwrap is about 80 % of each run, and the trial unwraps are about 80 % of that: 320 calls to
Blender's Minimum Stretch on the cliff (150 s of 187 s in a profile). Each candidate cut is
unwrapped to be judged. Run an ingest of this size as a job (`agent_job_start`).

# The rest of the fourth gap list (Task 83)

Task 83 ran every gap-4 tool on ResonantHorizon's assets, and re-ran the failures its agent had
met before gap list 4, on scratch copies of:

- `Lyra_raw.glb` and `Kaelen_raw.glb`, Meshy characters of 1,006,440 and 825,020 triangles,
  with `concept_lyra_front.png` and `concept_kaelen_front.png`, the front concepts they were
  made from;
- `KarstCliff_Left_raw.glb`, the Tripo cliff of Task 75;
- `env_builder.py`, the project's hand-written Blender builders;
- `SK_Kaelen.fbx`, the project's shipped rig: 138 bones with UE5 mannequin names.

The runs were on 2026-12-04, on Task 82's code (af4b20fa) plus this task's changes. The
characters ran again after the final review's fixes (9cc36c10), and their numbers here come from
that run.

## Running it

Two scripts share the work. The characters run as MCP jobs, as an agent would run them, through
the installed server and the official MCP client; Blender's Python has no MCP client, so the
rest runs in Blender:

```sh
# The no-window start and the characters as jobs (run tools/agent/install.sh first).
~/BlenderAgent/install/mcp_server/.venv/bin/python tools/agent/validate_gap4_mcp.py \
    <assets_dir> <out_dir> [--characters lyra,kaelen]

# The rest, step by step (default: all of them).
~/BlenderAgent/install/blender-5.4-agent/blender -b --factory-startup --python-exit-code 1 \
    --python tools/agent/validate_gap4.py -- <assets_dir> <out_dir> \
    [--only karst,hair,shapes,motion,keys,head] [--env-builder PATH] \
    [--target-faces 12000] [--texture-size 2048] [--blend]
```

Both read `assets_dir` and never write it. Both record each step's status, seconds and numbers
(or its error) in `out_dir`, in `results_mcp.json` and `results.json`, and exit 0 when no step
failed. The MCP driver gives its server a free port (never 9876 or 9877) and one job slot
(`BLENDER_AGENT_MAX_JOBS=1`), so the second character queues behind the first, as an ingest's
memory asks.

## What the runs found and what changed

| Finding | Fix | Before | After |
|---|---|---|---|
| On `SK_Kaelen.fbx` the WALK cycle put the toes' tips 3.5 cm under the floor. Just after toe-off the toe unbends on a fixed schedule, faster than the swinging foot lifts the ball, so a long toe trails below the floor. | The toe's bend never leaves its tip under the floor at the ball's height in that frame (`Rig.toe_floor`). `test_toes_stay_above_the_floor` failed first: a 12 cm toe dipped 1.7 cm, and a toe sloping down from a raised ball 0.7 cm. | lowest toe tip −0.0347 m (rest 0.0005 m) | lowest toe tip 0.0005 m, its rest height |
| Kaelen's rig was refused with "found no armpits: the arms must stand away from the body (A- or T-pose)", though he stands in a T-pose. His one-shoulder cape widens his chest to 0.29 m from the middle at 0.68 of his height, so the torso never widens where his arms join. The message sent an agent to re-pose arms that were already out. | The message also names a cape, a coat or long hair beside the arms, and the remedy that Lyra's message gives: give `markers_from_mesh` the body mesh alone. | refused, naming the pose | refused, naming the cape and the remedy |
| `reference.match` reported both characters' front views as `mirrored`, which its documentation said means a model whose left and right are swapped. Neither is: Kaelen's cape is on his left shoulder in the concept and the model alike. The mirrored concept matched his model 0.698 against 0.691 as drawn, a margin of 0.007. A figure's left and right differ less than a generated model differs from its concept, and the concepts' floor shadows tip the balance. An agent believing the flag would flip a correct model. | Front, back, top and bottom views are compared as drawn. Only side and three-quarter views, which sheets draw facing either way, are tried mirrored. `test_front_view_compared_as_drawn` failed first. | `mirrored` on both | as drawn |
| Importing `env_builder.py` wrote `__pycache__` into the assets folder, which the script promises never to write. Pointed at the project's own folder, it would have written there. | The import writes no bytecode. | `assets/__pycache__` | nothing written |

Two findings are known limits, not defects (see the README):

- Neither character rigs by itself: Lyra's hair beside her arm, and Kaelen's cape, hide the
  body's outline. Both refusals now say what to do.
- The concepts are drawn on a gradient background with a floor shadow, which counts as figure.
  The three bottom bands (14, 13 and 15 of 16) differ most on both characters.

## Gemini's failures, run again

Before gap list 4, ResonantHorizon's agent met four failures that its notes record. Each was run
again as it happened:

| What failed | Now |
|---|---|
| A live tool called with no BlenderAgent window open: no bridge, an error. | The server starts a headless bridge and says so: "Started a headless BlenderAgent bridge (pid …, the startup file). It has no window: screenshot tools are unavailable; use agent_snapshot." The first call takes 0.42 s, the next 0.003 s with no notice. A screenshot tool refuses and names `agent_snapshot` and `render_viewport_to_path`. The bridge ends with the server. |
| Result keys guessed from habit, read as missing or wrong. | `uv.texel_density(...)["median"]` exists (2048.0). `uv.distortion(...)["mean"]` raises "'mean' is not in uv.distortion's result. Keys: area, angle, worst_faces." `skin.check_weights(...)["over_limit"]` raises, listing `unnormalized_verts`, `over_influence_verts` and the rest. `usd.inspect(...)["prim_count"]` exists (7). |
| A snapshot of a head of 45k–75k triangles drawn almost black: the wireframe covered it. | A mesh's wire is left out in a view where its median edge is under 4 pixels on screen (`WIRE_MIN_EDGE_PX`). On heads of 45,000 and 74,999 triangles (67,794 and 112,834 edges; median edge 2.0 and 1.6 pixels) it is left out with `wire=True`, and the clay is shaded: no dark pixels, mean luminance 0.25. 0.02–0.06 s a sheet. |
| An ingest of minutes blocked the session. | Each character runs as a job (below). Live calls answer in 0.002–0.003 s while the jobs run. |

![The 75k-triangle head with wire=True: the wire is left out where it would hide the clay](img/validation_gap4_head75k.png)

## The characters as jobs

`validate_gap4_mcp.py` started both jobs at once. Lyra ran from 0 to 148 s, while Kaelen was
QUEUED, and Kaelen ran from 148 to 295 s. Each job reported its progress ("lyra: ingest",
"lyra: done") and returned its numbers as JSON:

| | Lyra | Kaelen |
|---|---:|---:|
| Source triangles | 1,006,440 | 825,020 |
| Final faces (quads) | 11,049 (100 %) | 10,110 (100 %) |
| UV islands | 30 | 35 |
| Texture used | 0.265 | 0.307 |
| Stretch, 95th percentile (target 0.08) | 0.270 | 0.170 |
| Seam cuts (40 at most) | 37, target not met | 40, target not met |
| Overlapping UV faces | 2,345 (21 %) | 1,590 (16 %) |
| Non-manifold edges | 0 | 0 |
| De-light's lighting fit (R²) | 0.31 | 0.47 |
| Rig | refused (hair beside the arm) | refused (the cape) |
| Concept match, front: IoU | 0.691 | 0.691 |
| Height to width, model and concept | 2.01, 1.41 | 1.82, 1.50 |
| Band width error | 0.205 | 0.119 |
| Peak memory | 2.14 GB | 2.11 GB |
| Ingest | 145.9 s (uv 106.7 s) | 144.8 s (uv 110.2 s) |

The concepts' height-to-width ratios are lower than the models' because the floor shadow widens
the concept's bounds. Lyra's seam search stopped after 37 cuts: no split of the 15 islands still
over the stretch target lowered it. Since the final review her retopology is no longer mirrored
(her symmetry score is over 0.9, but `symmetrize` was not asked for), and the pipeline's own check
ran after the refused rig, in 0.14 s each.

![Kaelen after de-light, checked when the rig was refused: clay (top) and UV checker (bottom)](img/validation_gap4_kaelen.png)

![Kaelen's front against his concept, before the front view stopped being tried mirrored: concept only red, model only cyan; the floor shadow is the red at the bottom](img/validation_gap4_kaelen_match.png)

## Motion on a shipped rig

Neither generated character rigs by itself, so the motion steps ran on `SK_Kaelen.fbx`:

- **Import.** 138 bones; every UE5 mannequin bone the toolkit looks for is there.
- **WALK.** 26 frames a cycle (frames 1–27) at 24 fps, made in 0.018 s. The pelvis bobs 0.084 m
  (its rest height is 1.01 m), and the toes' tips never go below their rest height of 0.0005 m.
- **Range of motion.** `snapshot.poses` drew 14 poses in 0.36 s. The coat tears at
  hip_flex_90, hip_abduct_45 and squat (red: back faces). Those are the FBX's own weights, and
  this sheet is where to see them.

![SK_Kaelen's WALK: four frames from the right and the front](img/validation_gap4_walk.png)

![SK_Kaelen's range of motion](img/validation_gap4_poses.png)

## Hair and lip sync

On `agent.retopo.anime_head` (one subdivision level):

- **Guides.** 32 guides, 318 points, ray-cast over the scalp: down to the brow at the front
  (bangs), below the ears at the sides, and on down past the skull at the back.
- **Hair.** RIBBON cards: 364 faces (91 % quads) in 0.04 s. CLUMP tubes: 1,776 faces (89 %
  quads) in 0.04 s. `hair.check` found no vertex inside the head for either.
- **Face.** 52 ARKit shapes; `lipsync.mouth_interior` added a mouth bag of 73 vertices behind
  the 24-vertex lip loop, with teeth and a tongue.
- **Lip sync.** "mama made a map of the moon" from timed words (`track_from_alignment`) gave 18
  visemes (MBP AA MBP AA MBP E KS AA MBP AA MBP AA FV TH AA MBP U KS), keyed on frames 2–48:
  238 keys over 15 shapes.

![Hair and lip sync: ribbons, ribbons from behind, clumps, ribbon UVs; then the first MBP, AA, E and U of the sentence](img/validation_gap4_hair_lipsync.png)

Red is back faces: the ribbon cards' undersides at the sides, and the parting, where the clumps
start.

## Shapes beside ResonantHorizon's builders

`env_builder.py`'s builders were called as the project's own scenes call them (lines 1911 and
1722), and `agent.shapes` built the nearest equivalent:

- a PAGODA roof on an 8 m octagon, with a 2.4 m overhang (eaves at 10.4 m), the eave's mean slope
  atan(2.3 / 5.4) and the same 1.2 m corner lift;
- a POINTED arch with a 7.6 m opening, a 3.2 m band, 8.2 m to the apex and 5.2 m deep.

ResonantHorizon's eave is a collar round a spire, with ornaments; the agent's is a whole roof.
So the face counts cover different things, but the ratios compare:

| | RH eave | Agent pagoda | RH arch | Agent arch |
|---|---:|---:|---:|---:|
| Faces | 1,080 | 1,344 | 1,134 | 58 |
| Quads | 79 % (192 triangles, 32 n-gons) | 90 % (128 triangles) | 100 % | 100 % |
| UV islands | 244 | 24 | 126 | 6 |
| Texel density, islands' spread | 0.149 | 0.001 | 0.038 | 0 |
| Overlapping / flipped UV faces | 1,079 / 507 | 0 / 0 | 1,134 / 567 | 0 / 0 |
| Seams / sharp edges | 0 / 0 | 296 / 152 | 0 / 0 | 64 / 66 |
| Open edges | 48 | 0 | 0 | 0 |
| Build | 0.024 s | 0.020 s | 0.010 s | 0.001 s |

ResonantHorizon's UVs are planar projections for tiling textures, so they overlap by design.
The agent's builders lay out seams and sharp edges and unwrap without overlaps, at one density.
The RH eave also draws red from above: its faces point down.

![ResonantHorizon's builders beside agent.shapes: clay and UV checker](img/validation_gap4_shapes.png)

## Timings

Seconds per step, on Task 59's machine:

| Step | Seconds |
|---|---:|
| Lyra's ingest (as a job) | 145.9 |
| Kaelen's ingest (as a job) | 144.8 |
| The cliff's ingest | 178.6 |
| WALK on SK_Kaelen | 0.018 |
| `snapshot.poses`, 14 poses | 0.36 |
| Hair: guides, ribbons, clumps (each) | under 0.05 |
| ARKit shapes, mouth interior | 0.04 each |
| Lip-sync track and keys | 0.003 |
| A shape | 0.001–0.024 |
| A snapshot of a 45k–75k-triangle head | 0.02–0.06 |

The unwrap is still most of an ingest: 107–169 s of each.


# The fifth gap list on a real character (Phase B)

Phase B's close ran its character tools (anime eyes, anime face shapes and expression overlays,
hair shading data, outfit details, and the toon light sweep) on ResonantHorizon's Lyra,
`SK_Lyra.fbx`, copied to scratch first. She is one Meshy-made mesh of 34,139 vertices (68,404
triangles), 1.66 m tall, skinned to a UE5 skeleton, with 57 shape keys (ARKit's 52 and a few
more).

`tools/agent/validate_gap5.py` reproduces every number here. They come from a run on 2026-12-04 on
the code at e61d8506 (Unreal's at bb1b0018), with the defaults the script passes. Unreal's half of the phase, the toon
master with hair's parity, ran through `tools/agent/validate_gap5_ue.py` (see
[In Unreal](#in-unreal)).

## Running it

```sh
~/BlenderAgent/install/blender-5.4-agent/blender -b --factory-startup --python-exit-code 1 \
    --python tools/agent/validate_gap5.py -- <assets_dir> <out_dir> \
    [--only head,eyes,shapes,hair,outfit,sweep] [--blend]
```

`assets_dir` holds `SK_Lyra.fbx` and its `SK_Lyra.fbm` textures, which are read, never written.
As in `validate_gap4.py`, each step is recorded in `out_dir/results.json` with its status, seconds
and numbers (or its error); a step that needs an earlier one's result is skipped, and the exit
code is 0 when no step failed.

## Lyra, as a generator made her

Three things about the mesh shaped the run:

- **Her material names do not say what they hold.** All six slots share one texture atlas.
  "Face" holds her bangs and the upper face, "Outfit" the lower face, the jacket and the arms, and
  "Eyes" two cards on her forehead under the bangs. Her eyes are painted on the face.
- **She has no skull.** The hair is the back of the head; the face is a mask in front of it.
- **Her arms hang beside her waist** (an A-pose), 2 cm out from her torso at the waist.

So the run crops her head by position (inside 11 cm of the mid-line, from 3.5 cm below the
mouth up, without the mouth bag and the cards), and her torso likewise (inside 19 cm, from 45 % to
86 % of her height).

## What the run found and what changed

| Finding | What changed | Before | After |
|---|---|---|---|
| Every new shape key came out at value 1. Blender 5.3's `shape_key_add` makes a key at 1, and `add_arkit_shapes` and `add_anime_shapes` never set it back. The fitted head showed all 16 anime shapes at once (closed eyes, a scribbled mouth), and an export would carry them as default morph weights of 1. The ARKit half predates gap list 5. | 3c390c6e: a new key starts at 0; a key made again keeps its value. | every expression on | the head at rest; each shape on its own |
| `retopo.guess_landmarks` cannot read a head whose hair and face are one mesh. It takes the highest point for the crown (a twin tail's ornament) and the most forward for the nose (a bang). 22 of its 24 landmarks scored under 0.5 confidence. Its docstring says it works best on a head without hair. | None: a limit of gap list 2's guess, recorded. The run reads the landmarks off `face_map.png`, a front view of her face in her texture with a centimetre grid, as an AI corrects a guess before fitting. | guesses off by a median of 7.1 cm (13.4 cm at the crown) | the fit lands within 2–5 mm of each landmark read |
| `health` on the toon eyes counted every face twice and found about 120 intersecting pairs per eye. `toon.setup`'s outline is a Geometry Nodes modifier that joins a flipped copy of the mesh, and every tool that reads the evaluated mesh read it too. The phase review found the same shell in the hair shadow bake (faces facing inward, area doubled), `insert.place`, the belt's hull and the hair's scalp. | ab84aeb3: those readers hide the outline while they read. | 288 faces and 119–120 intersecting pairs per eye | 168 faces (with the skirt, below) and 0 pairs |
| Images that earlier gap lists make in memory (`image.to_blender`, `face_sdf` and `mesh_maps` bakes without a `filepath`) are not kept by a save unless they are packed or saved. `to_blender` says so. | None: recorded. Phase B's own images are packed now (dd83974a, below). | — | — |
| Unreal kept Phase A's lightmap channel when the export replaced the mesh. Interchange picks the first free UV channel for generated lightmap UVs on a first import only, so the lightmap went to channel 2, over the face mask. | 32cab30c: the generated import script puts the lightmap on the first free channel on every import, or generates none when all 8 are used. | import failed: the face mask's channel 2 was the lightmap's | every channel a material reads intact |
| After the reimport fix, Unreal still reported the strands' alpha channel (3) as the mesh's lightmap channel. Lightmass reads only UV channels 0–3, and Unreal clamps a mesh's lightmap channel to 3 on every build (`UStaticMesh::EnforceLightmapRestrictions`), whatever the script sets. The lightmap UVs themselves went to channel 4, so nothing was overwritten, but static lighting would have read the alpha mask as lightmap coordinates. | bb1b0018: a mesh that already uses 4 UV channels gets no lightmap UVs, with a warning to light it as movable; the check tests the channels lightmap UVs are written into. | the strands' alpha channel was the lightmap's | 4 channels, none written into |

The phase's review found five more, fixed and tested before this run:

- **Images were lost on save** (dd83974a). The eyes' texture, the overlays, the lace and the hair
  shadow mask lived in memory. They are packed now, and a float image is packed premultiplied as
  Blender writes it, so its colours come back exactly.
- **Lids opened by the face shapes showed the inside of the head** (e61d8506). The eye ended
  exactly at the hole's rim. Each eye now has a skirt reaching 0.6 of the opening's height out
  from the rim and as far back, hidden by the skin at rest. Before it, about 150 of 1,920 rays
  from the front went into the head under `eyeWide`; now none do.
- **A flat-colour toon mesh took the asset's base colour texture in Unreal** (c415a05e). It now
  gets a small texture of its own colour.
- **Lace lost its cut under the toon look** (8a907dc9). `toon.setup(..., alpha_from_base_color=True)`
  cuts a mesh by its base colour image's alpha, in Blender and in Unreal.
- **A saved expression atlas read darker** (25c44278). `image.atlas(..., srgb=True)` writes a
  colour atlas the way Blender and Unreal read it.

![The head: Lyra's cropped head, and retopo.anime_head fitted to it from the front, three-quarters and the side](img/validation_gap5_head.png)

![Where the landmarks were read: her face from the front in her texture, a line every centimetre (brighter every 5 cm, red at x = 0), x from -0.1 to 0.1 m, z from 1.33 to 1.63 m](img/validation_gap5_face_map.png)

## The numbers

**Head.**

- The crop: 13,854 vertices.
- `fit_template` with the 15 landmarks read: 3,906 vertices, 3,824 quads.
  - Every vertex within 0.19 mm of her surface at the 99th percentile; the median is 0.
  - Each landmark 2–5 mm from where it was read (the fit averages left and right about its
    mid-plane; her painted features are up to 3 mm off a mirror image).
- `health` on the fit: 1 degenerate face and 59 intersecting face pairs.

**Eyes.** `eyes.build` closed both eye holes: 169 vertices each (a rim of 24 on the hole, and a
skirt of 24 behind the lids), with a highlight card each and the gaze turned (0.3, 0.1). `health`:
no non-manifold edges, no degenerate faces, no intersections.

**Shapes.**

- `add_anime_shapes`: 16 keys. Their largest moves:
  - 19 mm: `eyeHappy`;
  - 14 mm: `eyeClosedFlat`;
  - 13 mm: `mouthGrinWide`;
  - 8 mm: `mouthTriangle` and `mouthSmallO`;
  - 2–4 mm: the brows, `mouthCat`, `mouthWavy` and `mouthPout`.
- `expressions.overlay(BLUSH)`: the key `ovl_BLUSH`.

**Hair.**

- 36 guides over the fitted head became 395 faces of ribbon.
- `highlight_uvs`, a 256-pixel `highlight_texture`, and `tip_alpha` (`hair_alpha`).
- `shadow_mask` at 1024: the head's mirrored UV islands overlap by 3.9 %, under the 5 % at which
  it warns.
- `hair.check`: 2 vertices of one strand inside the head, by at most 0.73 mm.
- `highlight_uvs` on Lyra's own back hair (35,144 faces), round her head: the angel ring's UVs on
  a generated hair shell.

**Outfit**, on her torso:

| Part | Made | Faces | Quads | Non-manifold edges | Intersecting pairs |
|---|---|---|---|---|---|
| Belt | at her waist (girth 0.747 m), rectangular buckle | 360 | 352 | 0 | 0 |
| Pleated skirt | 24 knife pleats, waist and hip sized from hers | 576 | 576 | 0 | 0 |
| Ruffle | on the skirt's hem | 2,232 | 2,232 | 0 | 0 |
| Lace | SCALLOP, along the hem, 512 px texture, toon-shaded and cut by it | 824 | 824 | 0 | 0 |
| Bow | at her collar | 420 | 420 | 0 | 135 (the knot's shells, by design: Task 99) |
| Buttons | 3, separate, down her front | 624 | 360 | 0 | 1 |

The hip girth (1.126 m) includes her own flared skirt. Nothing was left behind: 0 meshes without
users after the step.

**The look.** `toon.light_sweep` on the head (fitted head, eyes, highlight cards and strands) and
on the body (Lyra and the outfit), at -90°, -45°, 0°, 45° and 90°.

![The QA sheet: the head at three-quarters, with eyeHappy and mouthCat, with eyeWide, with the blush overlay; the outfit from the front and back](img/validation_gap5_lyra.png)

![Light sweep on the head: the terminator crosses the face; the bangs' shadow mask darkens the forehead](img/validation_gap5_sweep_head.png)

![Light sweep on the body and outfit](img/validation_gap5_sweep_body.png)

## In Unreal

`python3 tools/agent/validate_gap5_ue.py --only toon` ran alone in Unreal Engine 5.9 (the source
build, with its own Zen server) on the scratch project `~/BlenderAgent/ue/AgentCheck`. Its scene is a
toon `anime_head` (a painted ILM, a face SDF and a hair shadow mask), with hair strands (an
angel-ring highlight and tip alpha) and lace (cut by its own texture) hidden inside it, exported
with `toon=True`. The asset already held the earlier runs' mesh, so the import was a reimport.

| Step | What it checked | Seconds |
|---|---|---|
| export | `verify` passes; the contract names three instances: `MI_AgentHead`, `MI_AgentHead_Strands` (`AlphaFromAttribute`) and `MI_AgentHead_Lace` (`AlphaFromBaseColor`, with its own base colour texture) | 0.9 |
| master | M_AgentToon and M_AgentOutline compile with no errors; M_AgentToon declares every contract parameter, the new `AlphaFromBaseColor` switch included, and compiles to 684 pixel-shader instructions | 17.1 |
| import | every slot holds its instance and that instance's `_Outline` overlay; the strands' and lace's instances are Masked at 0.5; all 4 UV channels intact, with no lightmap UVs generated (the Lightmass warning) | 148.8 |
| render | the two shots lit from the left agree (0.0002 mean change); the lit half against the other: 1.123 lit from the left (Blender 1.175) and 0.894 from the right (Blender 0.857), within 0.1 | 0.9 |

![The toon head lit from its left and from its right: Blender's TOON view above, Unreal below](img/validation_gap5_ue.png)

## Timings

| Step | Seconds |
|---|---|
| import | 0.65 |
| head | 3.53 |
| eyes | 0.10 |
| shapes | 0.04 |
| hair | 0.38 |
| outfit | 0.30 |
| sweep | 2.60 |
| **all** | **7.61** |

# The fifth gap list on a district and an interior (Phase C)

Phase C's close ran its environment tools (modular kits, buildings, city layout, set dressing and
decals) on a generated district and a generated interior, and looked at them through the toon
view. Nothing in it is read from outside the repository: the terrain, the roads, the buildings and
the props are all made by the run.

`tools/agent/validate_gap5.py` reproduces every number here. They come from a run on 2026-12-05 on the
code at 160f4c92, with the defaults the script passes. Phase C has no Unreal half.

## Running it

```sh
~/BlenderAgent/install/blender-5.4-agent/blender -b --factory-startup --python-exit-code 1 \
    --python tools/agent/validate_gap5.py -- <out_dir> --only district,interior,city_look
```

The three steps need no assets. `district` builds:

- a 600 x 400 m terrain;
- a GRID road network on it, which `conform_terrain` levels for the roads and their sidewalks;
- the road, sidewalk and marking meshes;
- the blocks behind the sidewalks, cut into lots;
- a VICTORIAN building on every lot, standing on the levelled ground;
- lamps and benches along the kerbs, and decals on the middle block's facades and on the roads.

`interior` lays out a 12 x 9 m floor plan of four rooms, 1 km from the district. It then:

- dresses the plan with shelves, barrels, crates, and cups on a table in each room;
- masks its floor with dirt;
- scatters grime, cracks and puddles on it.

`city_look` renders both in the TOON view on one sheet. Results go to `out_dir/results.json` as in
Phase B.

## What the run found and what changed

| Finding | What changed | Before | After |
|---|---|---|---|
| Lots ran onto the sidewalks. `city.blocks` gives the land inside the kerbs, and `road_mesh` lays a 3 m sidewalk inside them. | 25def9f1: `blocks(graph, sidewalk=3.0)` gives the land behind the sidewalks. | 762 of 762 lots on the sidewalk | 0 of 643 |
| Buildings were sunk deep into hills. `populate` stood each building at its lot's own z (0), not on the ground. | 25def9f1: `populate(heightfield=)` stands each building at the lowest ground under its lot's corners. | buried up to 9.89 m (median 5.44 m) | up to 2.73 m (median 0.82 m), the uphill side of a sloping lot |
| Props by walls were refused or left floating. Wall and corner candidates sat up to 0.42 m off the wall, so a prop wider than that band met the wall. | 25def9f1: `place` slides a FLOOR_WALL or CORNER prop back against what is behind it. | crates 1 of 12, barrels 0 of 4 | crates 12 of 12, barrels 3 of 4 (the fourth corner is beside a door) |
| Props stood outside the building, after the slide. A floor plan's floors run under its walls, so some wall candidates lay inside a wall and slid out through it. The phase review found the same (C1). | 986b6c3d: candidates behind their nearest wall face are dropped; a slide that meets the back of a face places nothing. | 3 props outside the outline | 0 |
| Props stood in doorways (all 3 doors). Some candidates sat in an opening against a jamb's edge; some shelves overhung an opening; a barrel stood in a corner beside a door. | 986b6c3d: a prop backed against a wall needs wall behind its whole width, and one in a corner needs both walls. | 3 props in doorways | 0 in an opening; 1 within 0.6 m of one (below) |
| `place` read the whole scene. The 8M-triangle district 1 km away cost 6 s for 34 props. The phase review found it too (I4). | 986b6c3d: `place` reads only scenery within reach of its candidates. | place 6.18 s | place 0.05 s |
| Dirt covered every floor. Occlusion looked a quarter of the plan's diagonal (3.8 m), so a room's middle read as a crevice. | 986b6c3d: MOSS, DIRT and WET look at most 1 m unless given `ao_distance`. | dirt mean 0.49 | dirt mean 0.22, along the walls and in the corners |

The phase's review found six more, fixed and tested before this run:

- **A mirrored room took no props, and a mirrored pillar took them inside it** (I1). `place`'s
  scene kept each triangle's winding under a negative-scale transform.
- **A block with a short side was paved whole** (I2). Where the 3 m sidewalk closed over a
  chamfered corner, the sidewalk ring became one raised slab, and `blocks(sidewalk=)` still gave
  lots on it. The ring now narrows to a point there.
- **The ground came up through the sidewalks on fills** (I3). The ring runs straight from the
  kerb, but the ground under it was levelled only a cell past the road. `conform_terrain` now keeps
  the sidewalk's width level (`sidewalk=3.0`).
- **`decals.scatter` was bounded in count, not in size** (I5). It now refuses, before making
  anything, decals that would clip over 2,000,000 of the target's triangles.
- **Each scatter call made a new 6 MB atlas image** (I6), one per facade at city scale. A sheet's
  image is now made once and shared.
- **`building.mass` and `city.populate` had no per-call limit** (I7). Both now refuse over
  4,000,000 m² of facade.

Two limits, recorded:

- `place` keeps backed props out of openings but does not know doors. A prop against one wall can
  still stand near a door in the wall beside it (here one shelf, its end 0.37 m in front of a door and across 0.2 m of its width). A caller with a floor plan's record
  can drop the candidates near its doors.
- Buildings on slopes stand at the lowest ground under their corners, so their uphill side is
  buried, and BASE decals on those sides land underground. There is no plinth yet.

![Phase C in the TOON view: the district from three-quarters and from above, the middle block with its decals, the interior from above and from three-quarters, and its dirt mask (white is dirt)](img/validation_gap5_city.png)

## The numbers

**District.**

- The network: 72 crossings and 127 roads (GRID, 600 x 400 m). They make 56 blocks behind their
  3 m sidewalks, cut into 643 lots. Every lot was built on and none was skipped.
- Every lot is at least 3.0 m in from its kerb, so none is on a sidewalk.
- No building floats. The most buried stands 2.73 m into its hill, and the median 0.82 m (see the
  limit above).
- 448 lamps line the kerbs.
- 88 decals on the facades of the middle block's 11 buildings, and 30 on the roads, from one
  atlas image shared by all the calls.
- The levelled ground runs from 0.03 to 9.99 m.

| Part | Triangles |
|---|---|
| Ground | 140,800 |
| Roads | 14,002 |
| Sidewalks | 73,236 |
| Markings | 12,852 |
| Buildings | 7,842,047 |
| Lamps | 10,752 |
| Decals | 2,575 |
| **All** | **8,096,264** (4,516 objects) |

The buildings are 97 % of it, about 12,200 triangles each, full detail at every distance. Phase
D's HLOD and impostors are for that.

The lamps' gap to the ground reads 0 by construction. The validation samples the ground the way
`furniture` does, so it cannot see a lamp off the pavement. The same holds for the floating
buildings and `populate`'s samples. Both are recorded as minors. I3's test checks the pavement
against the ground directly.

**Interior.**

- 4 rooms. Candidates: 81 along the walls, 9 in corners and 51 on the tables' tops. The 4 wall and
  4 corner candidates that lay inside walls are gone.
- Placed: 6 of 6 shelves, 12 of 12 crates, 3 of 4 barrels and 12 of 12 cups. None overlaps
  another or a wall, and none is outside the outline. The cups are at 0.75 m, on the tables.
- The dirt mask: 10,136 vertices (the plan subdivided so the mask has a vertex about every 0.5 m),
  mean 0.22.
- 15 decals: grime along the walls' feet, cracks on the walls and puddles on the floors.

| Part | Triangles |
|---|---|
| Plan (subdivided) | 20,160 |
| Tables | 240 |
| Props | 924 |
| Decals | 440 |

## Timings

| Step | Stage | Seconds |
|---|---|---|
| district | network, `conform_terrain`, ground mesh | 0.04 |
| | `road_mesh` | 0.52 |
| | blocks and lots | 0.09 |
| | `populate` (643 buildings) | 109.18 |
| | furniture | 0.05 |
| | decals | 4.48 |
| interior | plan | 0.19 |
| | candidates | 0.02 |
| | `place` | 0.05 |
| | `blend_mask` (and subdividing) | 0.29 |
| | decals | 0.21 |
| city_look | the sheet | 21.34 |
| **all** | | **137.04** |

`populate` took 80.65 s for the same 643 buildings in the run before the fixes. This run shared
the machine with other work (load average 8–11), and its triangles are identical. Each building
takes about 125–170 ms.

# The fifth gap list, closed: Lyra into Unreal (Task 122)

The close took ResonantHorizon's Lyra herself, not a head fitted to her, through Phase D's tools and
into Unreal:
- the toon look;
- a style check against her concept art;
- LODs that keep her face;
- a ragdoll;
- a slash with an event;
- springs on her own hair, scarf and coat tails;
- the UE5 export.

Unreal imported that export with its own script, and what it then held was read back and compared
(`roundtrip.run`). The same run repeats Phase B's steps and Phase C's district and interior, so
every step of the list has a time from one run.

`tools/agent/validate_gap5.py` and `tools/agent/validate_gap5_ue.py --only lyra` reproduce every
number here. They come from runs on 2026-12-05 on the code at 4cdfd63b, with the defaults the scripts
pass, on scratch copies of `SK_Lyra.fbx`, its textures and `concept_lyra_front.png`.

## Running it

```sh
~/BlenderAgent/install/blender-5.4-agent/blender -b --factory-startup --python-exit-code 1 \
    --python tools/agent/validate_gap5.py -- <assets_dir> <out_dir> [--only ...]
python3 tools/agent/validate_gap5_ue.py --only lyra --lyra <out_dir>/ue   # alone, with the engine's own Zen running
```

`assets_dir` holds `SK_Lyra.fbx`, `SK_Lyra.fbm/` and `concept_lyra_front.png`, read and never
written. The Phase D steps are:

| Step | What it does |
|---|---|
| `toon` | `toon.setup` on her body, with her atlas as the base colour, and its UE5 contract. |
| `style` | Builds a `hero` guide (under 100k triangles, 6 to 8 heads tall) whose palette is `palette_from_images` of the concept, with its grey backdrop masked out, then runs `style.check` on her toon look. |
| `lods` | `make_lods` at 1, 0.5 and 0.25, keeping her 57 shape keys. |
| `physics` | `ragdoll` and `joint_limits`. |
| `attack` | `combat.attack` SLASH_H with her `weapon_r`, marked with a sound event two frames after the hit. |
| `springs` | Her 14 chains made springs, colliders fitted to the rest of her, and the springs simulated through the slash. |
| `export` | `export_asset` to UE5 with all of the above and `verify`, then her file saved at rest beside the manifest. |

`validate_gap5_ue.py --only lyra` opens that file and runs `roundtrip.run` with a render.

## What the run found

The Phase D tools ran on her as they were, with one fix to the package. The first sheet put her
guard pose beside Unreal's bind pose, for two reasons:
- The run's own slash and spring steps unassigned their action and left its last pose on her
  bones. The script now puts her at rest before saving.
- `export_asset` did the same. It plays each action it exports and put back only the action, so
  every export with animations left the rig in its last exported pose and lost a pose set by
  hand. 4cdfd63b keeps every pose bone's channels and restores them
  (`test_animation_export_keeps_the_pose`).

- **Her palette is not the concept's.** 63.8 % of her drawn TOON pixels are within ΔE 12 of the
  concept's 8 colours; the guide asks 85 %. The concept had to be masked first: 73.1 % of it is
  backdrop and floor shadow, which `palette_from_images` would otherwise have taken as her
  colours (it reads every opaque pixel). The TOON view puts 55.5 % of her in the dark band
  (light 21.2 %, mid 23.3 %), and the concept is drawn lit from the front.
- **Heads tall reads 8.24 because the measurement fell back to her head bone.** She has no `face`
  vertex group, so `check` measures to the head bone's joint. Meshy's rig puts that joint at
  1.459 m, at her eyes (the eye corners read off her face map are at 1.4575–1.461 m), not at her
  neck. Measured to her chin, read at 1.3775 m, she is 5.9 heads tall, inside the rule. A `face`
  vertex group gives `check` the chin.
- **Her ragdoll follows Meshy's weights, which are lopsided.** Her left upper arm's capsule is
  8.4 cm in radius over 25.5 cm of skin; her right one is 4.9 cm over 14.1 cm. Her left thigh is
  10.2 cm; her right 8.1 cm.
- **Unreal's physics asset has 4 bodies, not 12.** 5.9's Python cannot shape physics bodies.
  The import keeps the physics asset the editor makes from her bones: pelvis, spine_01, spine_05
  and head. Her arms and legs have no bodies there. `Lyra.physics.json` holds all 12, with
  their capsules, masses and 11 joints, for a C++ or editor-utility importer. The round-trip
  records this as a note, not a mismatch.

## The numbers

**Style** (guide from the concept: 8 colours, the darkest a deep violet, the lightest her skin).

| Check | Rule | Measured | Passed |
|---|---|---|---|
| triangles | at most 100,000 | 68,404 | yes |
| palette | 85 % within ΔE 12 | 63.8 % | no |
| heads tall | 6 to 8 | 8.24 (to the head bone; 5.9 to the chin) | no |
| texel density | (none) | 936 px/m | |
| value shares | (none) | light 0.21, mid 0.23, dark 0.56 | |
| outline width | (none) | 2 mm | |

**LODs.**

| Level | Triangles | Shape keys | jawOpen's largest move | Seams | Unreal: triangles, morph targets, screen size |
|---|---|---|---|---|---|
| 0 | 68,404 | 57 | 15.4 mm | kept | 68,404, 56, 1.0 |
| 1 | 34,202 | 57 | 15.4 mm | kept | 34,202, 56, 0.707 |
| 2 | 17,100 | 57 | 15.2 mm | eased | 17,100, 56, 0.5 |

Blender counts the basis among the 57 keys; Unreal's 56 morph targets are the others, the same
names on every level.

**Ragdoll.** 12 capsules, 70 kg (de Leva's shares: the thighs 9.9 kg each, the head 4.9 kg) and
11 joints.

**Attack.** `Lyra_Slash` runs frames 0–26 at 24 fps: 8 startup, 4 active and 14 recovery frames,
with the hit on frame 8 and the sound on frame 10. In Unreal the notifies read back at the same
times. `hit` is on its own track (`BlenderAgent 2`) because it shares a time with `active`.

**Springs.** 14 chains with 73 joints (a tip bone added to each), against 18 colliders:
- 9 chains of hair, the scarf and 5 coat tails;
- the 18 colliders are capsules on her body bones.

Simulated through the slash and 10 frames after it, no joint went into a collider. The most a
joint swung from its rest direction was 60.6°. In Unreal, `DA_Lyra_Springs` holds the same 14
chains, in centimetres (hit radius 1.5).

**Export.**
- Files: the three LOD FBX files, the slash, and the toon set (`T_Lyra_BC`, `_ILM`, `_ORM`).
- `Lyra.toon.json`, `Lyra.physics.json`, `Lyra.springs.json` and the slash's events file.
- `verify` passed every check.
- Unreal's round-trip found no mismatch: 152 bones (her 138 and the 14 tip bones), the toon
  material instance and its outline, the three levels, the springs and the notifies.

![Lyra in Blender's TOON view and in Unreal after the round-trip, both at rest](img/validation_gap5_lyra_unreal.png)

## Timings

One run of every step, Phase B's and C's included, on one machine with other sessions at work:

| Step | Seconds |
|---|---|
| import (68k triangles, 57 keys) | 0.62 |
| head (landmarks, front map, fit) | 3.52 |
| eyes | 0.11 |
| shapes | 0.04 |
| hair | 0.43 |
| outfit | 0.31 |
| sweep (two light sweeps and a sheet) | 3.35 |
| toon | 0.00 |
| style | 1.12 |
| lods | 1.26 |
| physics | 0.05 |
| attack | 1.00 |
| springs (with 36 frames simulated) | 3.45 |
| export | 2.34 |
| district (643 buildings) | 95.84 |
| interior | 0.86 |
| city_look | 21.05 |
| **Blender, all steps** | **135.36** |
| Unreal: `roundtrip.run` (import, readback, render) | 134.3 |

`toon` took 0.002 s here because `sweep` had already set her up. Alone it takes 0.08 s.

# The sixth gap list's art gates on real assets (Phase A)

Phase A's close ran the art-QA gates on real assets:

- G1, the deterministic gate;
- G2c, the encoders;
- G3, the critique packet;
- G4, the taste critic.

The defect benchmark measured each gate's catch rate and false-reject rate.

The assets are scratch copies of six ResonantHorizon meshes, copied out of RH first and only read there:

| Asset | Tier | Kind |
|---|---|---|
| Lyra (the hero, a Meshy mesh) | T1 | character |
| Solstice | T1 | weapon |
| House_A | T2 | building |
| WallSegment | T2 | modular |
| AncientOak | T2 | vegetation |
| SupplyCrates | T3 | prop |

The seventh asset is one block of gap list 5's Phase C district (11 VICTORIAN buildings, T3 building). Three more RH meshes the bench does not use (House_B, Volta, Barricade) make the style bible.

`tools/agent/validate_gap6.py` reproduces every Blender number here, from runs on 2026-12-06 on the code at 9f769ce8. `tools/agent/validate_gap6_ue.py` reproduces the Unreal ones. Credits spent: $0. No step calls Meshy or Tripo, and the spend ledger reads $0.00 for the day and the month, against the $5 and $50 caps.

## Running it

```sh
B=~/BlenderAgent/install/blender-5.4-agent/blender
V="-b --factory-startup --python-exit-code 1 --python tools/agent/validate_gap6.py --"
$B $V <rh_copy> <out> --only import,parts,gate,sheets,bible --no-critic         # part A
BLENDER_AGENT_LABELS=<out>/labels ~/BlenderAgent/install/critic/.venv/bin/python \
    ~/BlenderAgent/install/critic/bible.py add default <out>/bible/*             # the style bible
$B $V <rh_copy> <out> --only encoders,bench --critic-port 9891                   # part B
$B $V <rh_copy> <out> --only bench --answers G3.json --critic-port 9891          # part C
python3 tools/agent/validate_gap6_ue.py --only gym                               # Unreal, alone
```

Part B needs the critic worker running (`launch.py start`, port 9891) with the run's label store (`BLENDER_AGENT_LABELS=<out>/labels`). By default the script writes labels to `<out>/labels`, never the real store, and it never passes `--calibrate`. Seven assets are too few to end a learned model's advisory status.

- **The bench** breaks each asset's largest part by area with each defect, at strengths 0.5 and 1.0 and 2 seeds: 140 broken copies.
- **G3's answers** come from a blind sample, described below.
- **G4** did not run. No taste critic is trained, and training one needs 80 triage labels that do not exist yet.

## What the run found and what changed

| Finding | What changed | Before | After |
|---|---|---|---|
| G1 failed every asset on `uv_overlap`, measured over the whole mesh. Each of Lyra's materials has its own atlas from 0,0, and RH's environment pieces use tiling trims. | UV overlap is measured per material. A material whose faces mostly lie outside 0-1 tiles, and is left out. Vegetation's cards share texels by design and are not judged. | Lyra 75 %. 17 of 17 assets failed G1. | Lyra 2.8 %. House_A, WallSegment, AncientOak and SupplyCrates pass. |
| G1 "caught" 100 % of copies at a 100 % false-reject rate: the gate failed the good assets too. | A gate's catches count only on assets whose good copy it passed. The rest are reported as left out. | G1 100 % / 100 % | G1 15 % / 43 %, 60 copies left out |
| The bench broke the whole mesh, so `proportion_drift` was a uniform scale that no view can see. | It breaks the largest part by area. | whole mesh | one part |
| Then it picked the mesh with the most faces. On the generated building that is the corner quoins, so every defect landed on a 12-vertex box. | It picks the largest part by world area across all of the asset's meshes. | the Block's sheets 0.000-0.003 % changed | the roof: 0.04-11 % |
| Every defect on Lyra changed nothing. She has 57 ARKit shape keys, and a mesh with keys is drawn from them, so writes to its vertices were thrown away. | `defects.inject` breaks the basis key and moves every key by the same offset, as `sculpt`, `retopo` and `rbf` already do. | 0.000 % of her sheet changed, encoder scores identical | 0.4-5.8 % |
| dino never scored. The style bible held only CLAY renders, and dino compares each CLAY and SILHOUETTE panel with the bible's renders of the same pass and view. | The bible is drawn as CLAY and SILHOUETTE from each of `bench_defects.ENCODER_VIEWS`: 48 renders. | dino: no score | dino scores every copy |
| Triage would have queued taste's `panels.json` listings as sheets to show. | Triage shows only picture sheets. `gate.record_sheets` records a tagged asset's diagnostic sheet and its CLAY and TOON panels in one transaction. | — | — |

Five findings about the assets themselves are recorded, not fixed:

- **The generated buildings fail `manifold` and `normals`.** All 11 fail. Their facades are open shells: 832 of Block_0's 1586 facade faces lie on a boundary. The roof slab meets the parapet's outer walls, so four faces share an edge there, though every face points the right way. Whether to close the facades or to allow boundaries for buildings is Brandon's call.
- **Lyra's Meshy mesh** has 36 non-manifold edges and 70 flipped faces, and her front silhouette matches her concept at 0.77, below 0.85.
- **Solstice's UVs are stacked**: 95 % of its faces overlap.
- **Its texel density spreads 4.96 times**, past T1's 2.0.
- **No triangle budget exists for (T3, building), (T2, weapon) or (T2, vegetation).** Those checks are unmeasured.

Four limits of the gates, recorded:

- **No gate can see `plastic`.** It changes a material's roughness and specular. No panel renders the material's own shading: CLAY, MATCAP, SILHOUETTE and WIREFRAME override it, and TOON uses the toon settings. Every plastic copy's sheet and encoder panels are pixel-identical to the good asset's, so all 28 plastic copies count as misses for every gate. Catching it needs a lit material pass in `snapshot` and in the sheet. That is not built here.
- **Lumps are below the sheet's resolution.** `lumpy` at strength 1.0 changes 0.04-1.9 % of a sheet's pixels. G3 caught none.
- **Generic part names.** On meshes without named parts, `parts.auto` names them `part_00` and so on. A critique cannot name the broken part from the sheet alone, which shows no part names.
- **Defects tear interleaved parts.** On Meshy's Lyra, `proportion_drift` scales only the vertices the torso does not share with other parts, so it tears the mesh into spikes rather than resizing the torso.

![The bench's defects at strength 1.0 on their largest part. Top: House_A's base, good, melted, grown and its back flattened. Bottom: Lyra's torso from the back, good, melted, torn by proportion drift, and its back recoloured](img/validation_gap6_defects.png)

## The numbers

**G1 per tier** (part A):

| Tier | Assets | Passed | Failed checks |
|---|---|---|---|
| T1 | 2 | 0 | uv_overlap 2, manifold 1, normals 1, silhouette 1, texel_spread 1 |
| T2 | 3 | 3 | — |
| T3 | 12 | 1 | manifold 11, normals 11 (the block's buildings) |

**The defect benchmark** (part C): 7 good assets, 140 broken copies, none skipped.

| Gate | Catch rate | False-reject rate | Good | Broken | Left out |
|---|---|---|---|---|---|
| G1 | 15 % | 43 % | 7 | 80 | 60 |
| G2c | 11 % | 0 % | 7 | 140 | 0 |
| G3 (blind sample) | 55 % | 0 % | 4 | 20 | 0 |
| G4 | did not run: no taste critic is trained | | | | |

G1's false rejects are real faults in the good assets (above): Lyra, Solstice and the Block.

Catch rate per defect:

| Gate | lumpy | melted_edges | proportion_drift | inconsistent_back | plastic |
|---|---|---|---|---|---|
| G1 | 0 % | 25 % | 50 % | 0 % | 0 % |
| G2c | 14 % | 14 % | 29 % | 0 % | 0 % |
| G3 | 0 % | 100 % | 100 % | 75 % | 0 % |

**G1 is geometric.** It catches what moves its numbers:

- `proportion_drift` through `texel_spread`;
- `melted_edges` through the silhouette.

It cannot see a back that differs in detail or colour.

**G2c at a false-reject rate of 5 % or less** is weak with 7 good assets: no threshold may flag any good one. Each model's threshold and catch rate:

| Model | Threshold | Catch rate |
|---|---|---|
| dino (style distance to the bible) | 0.824 | 1 % |
| siglip | 0.0244 | 6 % |
| aesthetic | -2.280 | 3 % |
| reward3d | -2.944 | 1 % |

G2c flags a copy when any model does, which gives 11 %. The learned gates stay advisory, as the spec has them, until a larger calibration set exists.

**G3, sampled blind.** G3 has no model in Phase A: the agent answers the packet. Here the agent was this session's model. The sample was 4 assets (Lyra, House_A, SupplyCrates, the Block), each with its good copy and each defect at strength 1.0, seed 0: 24 sheets. They were copied under shuffled numbers, and the key was read only after every answer was written. After the injection fixes, Lyra's and the Block's 12 sheets were drawn and sampled again. The other 12 sheets were pixel-identical to the first draw, and their answers stand.

- 11 of the 20 broken copies were flagged, and 0 of the 4 good ones.
- Every flag was on a broken copy.
- Nine named the defect that was injected. Two named another: a melted roof read as oversized, and a torn torso as lumpy.
- Leaving out the four plastic copies, which nothing can see, G3 caught 11 of 16.

Each asset's six copies were in the same sample. A real critique has no such reference, so 55 % is an upper bound.

**How much each defect shows** (share of the sheet's pixels changed against the good copy, strength 1.0, seed 0):

| Asset | lumpy | melted_edges | proportion_drift | inconsistent_back | plastic |
|---|---|---|---|---|---|
| Lyra | 0.42 % | 2.55 % | 5.84 % | 4.03 % | 0 % |
| Solstice | 0.27 % | 1.07 % | 0.94 % | 1.59 % | 0 % |
| House_A | 1.87 % | 10.0 % | 8.95 % | 0.95 % | 0 % |
| WallSegment | 0.06 % | 2.49 % | 11.7 % | 0.33 % | 0 % |
| AncientOak | 0.36 % | 6.28 % | 7.13 % | 0.16 % | 0 % |
| SupplyCrates | 0.24 % | 6.33 % | 6.42 % | 0.85 % | 0 % |
| Block | 0.04 % | 3.06 % | 11.1 % | 0.91 % | 0 % |

**Run 1, before the fixes** (the whole mesh broken, UV overlap measured mesh-wide, no exclusion):

- G1: 100 % caught at 100 % false reject.
- G2c: 9.3 % at 0 %.

The G2c figure is not comparable. Whole-mesh defects change more of every view, and dino did not score then.

## In Unreal

`validate_gap6_ue.py --only gym` ran alone, with the critic worker stopped and the engine's own Zen on 8559. Afterwards no file in the engine tree was newer than the run.

**The turntable gym** used gap list 5's toon hero, TURNTABLE_8, under `toon_default`. It took 162 s. Every view passed: silhouette IoU 0.980-0.988, light, mid and dark share delta at most 0.019.

| View | IoU | Share delta |
|---|---|---|
| az0 | 0.984 | 0.002 |
| az45 | 0.980 | 0.019 |
| az90 | 0.985 | 0.017 |
| az135 | 0.981 | 0.003 |
| az180 | 0.988 | 0.006 |
| az225 | 0.982 | 0.006 |
| az270 | 0.985 | 0.010 |
| az315 | 0.983 | 0.002 |

**The animated strip** played Lyra_Slash from three_quarter at 8 times. It took 170 s.

- Every time passed: IoU 0.969-0.984, against 0.9.
- At no time did Unreal stand still.
- The light, mid and dark shares differ by 0.81-0.86 at every time. They are recorded, not gated: Blender's G-buffer preview draws Lyra's base colour without her textures (Task 132).

## Timings

| Step | Time |
|---|---|
| Import (7 assets and the block) | 0.04-1.0 s each |
| `parts.auto` | 0.2-1.3 s (Lyra 1.3 s, 48 parts; House_A 0.9 s, 494 parts) |
| `gate.check` | 0.2-2.4 s (Lyra 2.4 s); the block's 11 buildings 2.3 s together |
| Diagnostic sheet and panels | 0.6-4.8 s |
| Encoders (critic worker resident; 4 models, taste untrained) | Lyra 8.0 s, the others 0.5-1.1 s |
| The bench (147 copies: G1, a G3 packet and 4 encoders each) | 517 s, about 3.5 s a copy |

# The sixth gap list's refinement loop on seeded defects (Phase B)

Phase B's close ran the refinement loop (G57) over broken copies of real assets. The question was how many seeded defects it fixes without a hard-gate regression, how many tries it spends on a part, and what it spends against the caps.

The assets are Phase A's scratch files: RH's environment and prop pieces (House_A, WallSegment, AncientOak, SupplyCrates), the district block's first building (T3 building), and an `agent.kit` WALL_DOOR (T3 modular). Lyra and Solstice are left to Phase C.

There are 20 cases. Each asset's largest part by area gets each of `lumpy`, `melted_edges` and `proportion_drift`, at strength 1.0 and seed 0. SupplyCrates and the kit piece also get `inconsistent_back`, which routes to the loop's paid regeneration. `plastic` is left out, because no panel shows it (Phase A).

Each case is one loop on the broken part: at most 3 tries, 192 px panels, and the good asset's own silhouettes as its concept.

The critic is a fresh subagent each round, the session's model standing in for the agent. It is shown only the round's folder. Case ids are shuffled, and neither the asset's file nor the defect appears in what it sees.

`tools/agent/validate_gap6_loop.py` reproduces every number here, with the answers in the run's folders. The runs were on 2026-12-06:

- **The main run:** the loop at 3587c560. Rounds 5-6 ran with the pair-title fix applied as well. That fix changes the pair pictures and nothing the loop decides, so 3587c560 replays every round.
- **The melted-edge re-run:** the loop at 1f003522, which holds both the title fix and the try fix, with the harness at 90817a25.

The phase review's fixes (a71f689a) came after both runs and change what the loop tries: a route gives one signed operator at a time, and a failed try spends only the operator that raised. A replay at a71f689a or later asks other questions than the recorded answers were given to, so it does not reproduce these numbers.

Credits spent: $0. A regeneration the loop asks for is counted against its cap and not made, because paid generation comes in at Task 154. The spend ledger reads $0.00 for the day and the month, against the $5 and $50 caps.

## Running it

```sh
B=~/BlenderAgent/install/blender-5.4-agent/blender
V="-b --factory-startup --python-exit-code 1 --python tools/agent/validate_gap6_loop.py --"
$B $V <phaseA_out>/assets <out>                  # writes <out>/rounds/01 for the critic
# the critic writes <out>/rounds/01/answers.json; run again for round 02, and so on
$B $V <phaseA_out>/assets <out> --cases c02,c07  # a subset, under the same ids
```

Each run replays every case from the start with every answer given so far, and stops it at its first unanswered critique or pair. The loop is deterministic, so a replay reaches the same state the critic judged. When no case waits, the run measures each case and writes `results.json` and `report.md`. Each run's label store is `<out>/runs/<NN>/labels`, made fresh.

**The measure.** A defect counts as fixed when two things hold:

- At most 50 % of what it changed in the renders is left. The renders are CLAY and MATCAP in four views, framed on the good part with one fixed sphere for the good, broken and final copies.
- No Gate 1 check that passed on the broken copy fails on the final one.

The part's vertex RMS against the good copy is reported beside it, as `geometry`.

## What the run found and what changed

| Finding | What changed | Before | After |
|---|---|---|---|
| Each side of a pair was titled with its close-up's name ("closeups_0" against "closeups_2_after"). The judge could read which side was the after, so the two-way judgement was not blind. | The title names the part alone. | rounds 1-4: the after named | rounds 5-6 and the re-run: blind |
| A try whose first operator raised marked both of its routed attempts tried, so the second never ran. On a melted part `sharpen_creases` always raises, because melting leaves no crease, so `bevel_hard_edges` was spent unrun. | Only the attempts that ran are marked tried (since a71f689a, only the one that raised). | c07 and c12: `bevel_hard_edges` never ran | the re-run: it ran, and the critic kept it on both |
| The district building's meshes all carry `parts.auto`'s `part_00`, which `loop.begin` refuses. | The harness renames the broken part after its mesh, in the open copy only. | 3 cases failed | 3 cases ran |

Four findings about the loop's operators and router are recorded, not fixed:

- **Melting cannot be undone on low-poly parts.** `melted_edges` smooths every vertex within 2 rings of a hard edge. On a game-resolution mesh, that is every face, so no flat side is left for `sharpen_creases` to fit. `bevel_hard_edges` crisps what edges remain; the critic preferred it in both orders, yet 99-102 % of the render change stayed. `recalc_weighted_normals` changes shading only. None of the six melted cases was fixed.
- **`smooth_lumps` folds a thin slab.** On the kit wall, where every vertex lies on an edge or corner, smoothing pulled the front face through the back. Gate 1's `normals` check failed in every view and the step was rolled back, as designed.
- **The concept gives no direction when the part is the whole figure.** The router compares the part's region area over the figure's height squared, and a uniform scale leaves that ratio nearly unchanged. On the kit wall (c19), the direction came out "larger" for a part grown 20 %. Every signed attempt in a loop goes one way, so the loop could never shrink it.
- **Detection bounds the fix rate.** The first critique named the seeded defect in 9 of 20 cases:

  | Seeded defect | Named in the first critique |
  |---|---|
  | `lumpy` | 1 of 6 |
  | `melted_edges` | 2 of 6 |
  | `proportion_drift` | 5 of 6 |
  | `inconsistent_back` | 1 of 2 |

  Seven cases got no flaw at all, so their loops ended `clean` with nothing tried. Lumps on the roof and on WallSegment changed under 0.1 % of the renders.

![Three cases at three_quarter, CLAY and MATCAP; rows good, broken, final. Left: SupplyCrates' crate grown 20 %, shrunk back by part_scale (c08, 20 % left). Middle: WallSegment grown, shrunk back (c20, 14 % left). Right: House_A's melted base after the re-run's kept bevel (c12): still a pillow](img/validation_gap6_loop.png)

## The numbers

**The main run** (20 cases, 6 rounds, 51 critic answers, none refused):

| Defect | Cases | Visible | Fixed | Share | With a regression |
|---|---|---|---|---|---|
| lumpy | 6 | 4 | 0 | 0 % | 0 |
| melted_edges | 6 | 6 | 0 | 0 % | 0 |
| proportion_drift | 6 | 6 | 2 | 33 % | 0 |
| inconsistent_back | 2 | 2 | 0 | 0 % | 0 |
| **overall** | 20 | 18 | 2 | **11 %** | 0 |

- **The two fixes** are proportion drift: c08 (SupplyCrates, 20 % left, geometry 0.21) and c20 (WallSegment, 14 % left, geometry 0.50). Both came from `adjust_proportion_lattice:-` with `part_scale:-`, on the first try. Since a71f689a the router gives those two one at a time, as two scales in one try compound.
- **The loops ended** 15 `clean` and 5 `exhausted`.
- **Tries per part:** mean 0.95, at most 2. The critique that ends a loop clean is not a try, and no loop reached its third try.
- **The pairs:** 12 judged. 4 were kept and 6 lost to the before. 2 were rolled back for a Gate 1 regression: the oak's silhouette in three views, and the kit wall's normals in six. None was inconsistent between the two orders.
- **Operator failures:** 3 tries failed on an operator. In all three, `sharpen_creases` found no crease.
- **Spend:** the loops asked for 4 regenerations, at most 1 a loop, the cap. None was made: no paid calls and $0.00. A second `melted_subpart` on WallSegment ended its loop `exhausted`, the regeneration already tried.

**The melted-edge re-run** (c02, c07, c12 with the try fix, 5 rounds):

| Case | Asset | Status | Tries | Kept | Left of the render change |
|---|---|---|---|---|---|
| c02 | WallSegment | clean | 1 | 0 | 100 % |
| c07 | SupplyCrates | exhausted | 2 | 1 (`bevel_hard_edges`, `recalc_weighted_normals`) | 99 % |
| c12 | House_A | exhausted | 2 | 1 (`bevel_hard_edges`, `recalc_weighted_normals`) | 102 % |

## Timings

| Step | Time |
|---|---|
| One replay run, 20 cases | 89 s (round 1) to 148 s (round 6) |
| A case's setup: concept, good and broken renders, Gate 1 twice, the loop's first packet | 1.6-13 s (the district building's 13 s) |
| A critic round, 2-17 questions | 15 s (2 pairs) to 18 min (17 critiques) |

# The sixth gap list's hero core on Lyra (Phase C)

Phase C's close (Task 155) made a T1 hero from the parametric base, with Lyra's front concept as its brief, and took it through the hero core end to end:

1. The base was fitted to the concept.
2. It was dressed.
3. Five of its parts were each polished by a loop.
4. One part was regenerated through the paid path (G61).

There were three questions:

- How close does the hero come to the concept?
- What does the loop do on a real hero, rather than on seeded defects?
- What does one paid regeneration cost, and what does it give?

**The concept.** The concept is a scratch copy of RH's `SourceArt/Concepts/concept_lyra_front.png`, a front view of 848 × 1264 px. The agent marked five regions on it:

- the eyes, as one box around both;
- the nose;
- the mouth;
- each hand.

The feet were left out. Her stance is about 60 px a side wider than the base's, and no slider changes it.

The fit reads `fit_mask.png`, not the raw sheet. The mask is the concept's silhouette, read as Gate 1 reads it, with two cuts:

- every row above the head's top (y 75);
- every pixel whose mirror about the eyes' centre (x 424.5) is background.

The cuts remove the hair's crown, the twin tails and the one-sided ornaments, which no body slider can match. The fit holds the view straight on (`yaw_range` 0), because the sheet is drawn without a turn.

**The hero.** The fit covered 8 sliders and used 225 of its 300 renders. The agent judged the 4 best sets in a round robin.

The outfit was hair, a top, a skirt, a belt, a bow, buttons and a pouch. Hair is bangs, side locks, back hair and twin tails. There are no boots, because `outfit` has no footwear template.

Loops ran on the face, torso, left foot, skirt and back hair, in that order, each with at most 3 tries. The face was polished, not the head, because the hair covers the skull.

**The critic.** The critic was this session's model, answering each round's items itself: 26 answers over 21 rounds. It was not blind, as Phase B's subagent was: it knew which loop and which part it was judging.

**Reproducing it.** `tools/agent/validate_gap6_hero.py` reproduces every number here, with the answers in the run's folder. The run was on 2026-12-06, at 1018c791.

The phase review's fixes came after the run (see the findings below). From 50adbcdc on, a replay gives other numbers:
- the base's head weights and UVs differ, and its parts' labels with them (b65289f2);
- the validator asks for the regeneration's crop held straight (1fbe86ce);
- the skirt loop waits for the regeneration's pair (`loop.take_regeneration`), so the run's answers no longer cover it.

**Credits spent: $0.60.** There was one Meshy image-to-3D call: meshy-7.1, 2K texture, GLB, 30 credits. It was reserved first (`agent_spend_reserve`, reservation 1, tier 1) and recorded after. The ledger, read through `agent_spend_status`, stands as follows:

| What it counts | Used | Cap |
|---|---|---|
| Today | $0.60 | $5 |
| This month | $0.60 | $50 |
| The hero's T1 part calls | 1 | 3 |
| The skirt loop's paid regeneration | 1 | 1 |
| T2 generations | 0 | 2 |
| T3 generations | 0 | 1 |

The breaker did not trip.

The first integration of the mesh failed and was rolled back (see below). After the fix, the same mesh was taken in, so there was no second call.

## Running it

```sh
B=~/BlenderAgent/install/blender-5.4-agent/blender
V="-b --factory-startup --python-exit-code 1 --python tools/agent/validate_gap6_hero.py --"
$B $V <concept_lyra_front.png> <out>   # writes <out>/rounds/01 for the critic
# the critic writes <out>/rounds/01/answers.json ({item id: answer}); run again for round 02, and so on
# regen_<part> waits for the agent: reserve, call the service, save the mesh, record it, answer {"mesh": path, ...}
$B -b --factory-startup --python-exit-code 1 --python tools/agent/bench_defects.py -- \
    <out>/bench_assets.json <out>/bench --answers G3.json    # the benchmark on the final hero
$B $V <concept_lyra_front.png> <out>   # once more: the report takes in spend_status.json and the benchmark
```

Each run replays from `dressed.blend` with every answer given so far, and stops at the first unanswered item. Each run's label store is `<out>/runs/<NN>/labels`, made fresh.

The benchmark's assets are the final hero three times, once for each part that takes the defects: the head, the torso and the skirt.

## What the run found and what changed

| Finding | What changed | Before | After |
|---|---|---|---|
| The fit, on the raw sheet, turned the body to fill the twin tails and ornaments. | `hero.fit.to_concept` takes `yaw_range`, and 0 holds a view straight on (0b9350ad). The validator fits to the cut mask. | yaw −15°, IoU 0.43 with the head and neck at their maxima and the legs at their minimum | yaw 0°; IoU 0.408 against the mask |
| The base's face part stopped above the mouth: the mouth and chin were in the neck's faces. | `face` takes the head's and the neck's faces in front of the ears (23a351b4). | the face loop could not reach the mouth | `test_face_part_holds_the_mouth_and_chin` |
| The bundled head was shaded flat and the body smooth, so the face showed facets in every MATCAP panel. | `hero.base_character` shades every face smooth (23a351b4). | facets on the face in every MATCAP panel | `test_shaded_smooth` |
| The weld (`ingest.clean`) closed the paid skirt's 312,024 seam edges and left 2 edges with three faces. QuadriFlow refuses such edges, so the integration raised and was rolled back. | `regen._integrate` keeps the two faces that best continue each other at each such edge, and deletes the rest before remeshing (d79d5a86). | refused, rolled back | 1,626 → 1,394 faces |
| A loop's rollback restores the file. The objects the next loop was given were then stale, and the back-hair loop raised `ReferenceError`. | The validator looks the objects up by name before each loop (1018c791). | run 16 raised | runs 17-22 ran |

Seven findings were recorded, not fixed, in the run. The phase review then fixed 1, 5 and the base's half of 6, and one more of its own (8); each says how.

**1. A regeneration is not paired against the part it replaced.** `loop.rebase` makes the regenerated scene the loop's new base. The later pairs compare tries against it, never against the before, so a worse regeneration becomes the base unjudged. This happened here (see 2).

**Fixed after the run (50adbcdc).** `loop.take_regeneration` judges a regeneration as a step: Gate 1, then a pair against the part it replaced, in both orders. `decide` keeps it only on a win, and otherwise restores the base from before it. `rebase` refuses while a regeneration waits.

**2. The regenerated skirt reads as shorts.** `regen.request` crops the concept around the part's box, and the box holds the thighs. Meshy modelled the legs inside the skirt, so the integrated part is shorts-shaped from behind. The integration's own checks passed: seam gap 0, normal angle 0.

Since 1fbe86ce the validator asks `regen.request` for the view held straight (`yaw_range` 0), and `request` reports the alignment's turn and IoU. Whether a straight crop still holds the thighs is not measured.

**3. Ties end nothing.**
- The round robin's four candidates differ by 1/32 of a slider step, and all six pairs tied. The winner is the fit's best score.
- In the loops, 3 of the 8 pairs tied (the hair's lattice and scale, the skirt's lattice), and a tie is no win.

**4. eye_size went to −1, its floor, though the concept's eyes are large.** The eyes region is one box around both eyes, so it measures their span, not their size.

**5. The face's kept try changes its toon shading.** The face's critique routes to `transfer_normal_cage` with `recalc_weighted_normals`. Together they replace the base's ellipsoid toon normals, so the face shades less flat in TOON. The critic kept the try for the MATCAP panels.

**Fixed after the run (50adbcdc).** The router leaves out the operators that replace custom normals for a part with `face_normals` weight (`keep_normals`).

**6. Gate 1 fails before the polish starts:**
- **On the neutral base:** UV overlap 0.59 (7,755 faces) and texel spread 3.09, both from the body's own UVs. **Fixed after the run (b65289f2):** the neck's bridge is unrolled, and every island is packed at one texel density. UV overlap is now 0 and texel spread 1.00.
- **From the garments:** non-manifold edges (210 dressed, 104 final), and a back normals failure that only the dressed copy has (0.0083 against 0.005).
- **The front silhouette:** 0.51 against 0.85. The concept has the hair's crown, the twin tails, the ornaments and boots, and the hero has none of them.

**7. Two benchmark gates measure nothing here:**
- **G1:** it rejects the good copies already, so every broken copy is left out.
- **G2c and G4:** the critic worker could not start. 21 GB was available, below the 16 GiB kept free plus its 6-8 GB.

**8. A head turn shears the mouth (found in the phase review).** The base skinned the eyes, mouth and chin a third to a half to the neck bones. Turned 30°, the mouth and chin landed 55-60 % of their travel away from where the head carried them.

**Fixed after the run (b65289f2).** The head above the jaw line moves whole with the head bone, blending into the neck below it.

![The final hero: front and back TOON, three-quarter MATCAP and face. The back shows the regenerated skirt's shorts shape](img/validation_gap6_hero.png)

## The numbers

**The fit.** The concept is one front view, so each stage has one IoU, taken against the whole concept, not the cut mask. "Gate 1's" is the IoU at Gate 1's own best turn (−15°); "straight on" holds the view at 0°.

| Stage | Front IoU (Gate 1's) | Straight on |
|---|---|---|
| neutral base | 0.406 | 0.395 |
| fitted | 0.412 | 0.398 |
| dressed | 0.505 | 0.484 |
| final | 0.509 | 0.487 |

- **The fit's own IoU** was 0.408, against the cut mask at 0°.
- **Region IoU:** eyes 0.72, nose 0.65, mouth 0.52, right hand 0.24, left hand 0.24.
- **The slider values the fit found:** arm_length −1, leg_length 0, hand_size 0.19, head_size 0.5, neck_length 0.19, shoulder_width 0, torso_length 0, eye_size −1.
- **heads_tall: 6.55**, against the neutral base's 6.76. That is a head 0.246 m tall on a 1.613 m figure.
- **The other measures:** chest 0.756 m, waist 0.635, hip 0.836, shoulder width 0.275, arm 0.507, leg 0.726.

**The loops:**

| Part | Ended | Tries | Kept | Rolled back | Attempts |
|---|---|---|---|---|---|
| face | done | 3 | 1 | 2 | `transfer_normal_cage` + `recalc_weighted_normals` (kept); `adjust_proportion_lattice:+`; `part_scale:+` |
| torso | clean | 0 | 0 | 0 | — |
| foot_L | clean | 0 | 0 | 0 | — |
| skirt | done | 3 | 0 | 2 | regeneration (paid); `adjust_proportion_lattice:+` (tie); `part_rotate:+` |
| hair_back | done | 3 | 0 | 3 | `adjust_proportion_lattice:+` (tie); `part_scale:+` (tie); `part_translate:+` |

- **The skirt's first critique** named `inconsistent_back`, which routes to a regeneration.
- **Operator failures and refusals:** none.
- **Tries per polished part:** mean 1.8, at most 3.

**The regeneration** was Meshy task 01a24e1f-6a9f-70d3-b62e-f1814b489243:
- **The crop:** 1024 px, framed OK, the subject 78 % of the picture.
- **Taking it in:** 1,626 → 1,394 faces, texel density 1,407, seam gap 0.

**The defect benchmark on the hero's parts.** The final hero was tested three times, once with the defects on the head, the torso and the skirt. That is 3 good copies and 60 broken ones (5 defects at strengths 0.5 and 1.0, 2 seeds each).

| Gate | Catch rate | False-reject rate | Good | Broken | Left out |
|---|---|---|---|---|---|
| G1 | — | 100 % | 3 | 0 | 60 |
| G3 (blind sample) | 60 % | 0 % | 3 | 15 | 0 |
| G2c, G4 | not run: no critic worker | — | — | — | — |

**G3, sampled blind.** The sample was each part's good copy and each defect at strength 1.0, seed 0: 18 sheets.
- The sheets were copied under shuffled numbers. The key was read only after every answer was written.
- The answers came from the sheets and from crops of the same panel across the 18 set side by side.

The results:
- 9 of the 15 broken copies were flagged, and 0 of the 3 good ones. Every flag was on a broken copy.
- 6 flags named the defect that was injected. On the head, lumps and melting were read as each other. The torso's pushed-in back was read as a dent in the skirt over it.
- Leaving out the three plastic copies, which nothing can see, G3 caught 9 of 12.
- The misses were the skirt's lumps, the torso's melting and the head's back. The head's back is under the hair.

| Part | lumpy | melted_edges | proportion_drift | inconsistent_back | plastic |
|---|---|---|---|---|---|
| head | flagged (as melting) | flagged (as lumps) | flagged | missed | missed |
| torso | flagged | missed | flagged | flagged (as the skirt) | missed |
| skirt | missed | flagged | flagged | flagged | missed |

The three good copies are the same file, so their sheets are identical, and each part's copies were in the same sample. A real critique has neither reference, so 60 % is an upper bound.

## Timings

| Step | Time |
|---|---|
| The fit: 8 sliders, 225 renders | 4.3 s (the stage, with its candidate pictures: 11.5 s) |
| Dressing (`hero.outfit.fit`) | 4.5 s |
| One replay run: five loops from `dressed.blend` | 95-100 s (runs 20-30) |
| A loop's replay | face 8.1 s, torso 2.2 s, foot_L 2.1 s, hair_back 7.4 s; skirt 68 s, most of it the regeneration's remesh |
| The benchmark: 63 copies, Gate 1 and a G3 packet each | about 85 s a part, 4.2 min |

# The sixth gap list's engine-side assembly in Unreal 5.9 (Phase D)

Each check runs alone, in AgentCheck, with the engine's own Zen server on port 8559. After each run, no file under `~/UE5.9-src` is newer than the run's start.

## Performance budgets per tier (Task 156)

```bash
python3 tools/agent/validate_gap6_ue.py --only perf --out ~/BlenderAgent/bench-out/gap6_ue_perf
```

The validation measures two exports with `perf.report`:

- **Lyra, at tier T1.** Gap list 5's export, copied first, with its import script written again by this checkout.
- **A kit piece, at tier T2.** A `WALL_WINDOW`, toon-shaded with a 256 px striped base colour, exported with one more LOD at half its triangles.

Each step needs every value measured; whether the asset is within budget is recorded, not required. The run of 2026-12-06, after the G62 review's fixes, measured both in full: Lyra in 63 s, including the plugin's rebuild, and the kit piece in 22 s, after a 1 s export. No engine file was written. The instruction counts are for the editor's shader platform, SM6 on Vulkan under Linux.

| | Lyra (T1) | Kit wall (T2) |
|---|---|---|
| Triangles per LOD | 68,404 / 34,202 / 17,100 | 128 / 64 |
| Sections, draw calls (LOD 0) | 1, 2: the outline overlay draws the section again | 1, 2 |
| Pixel instructions: toon instance, outline | **710**, 24 | **710**, 24 |
| Vertex instructions: toon instance, outline | 374, 403 | 374, 403 |
| Own texture memory, every mip | 8.0 MiB (BaseColor 2.7, ILM 5.3) | 0.13 MiB |
| Shared textures (the master's defaults, not counted) | five 1 KiB defaults | the same five |
| Nanite | off | off |
| HLOD (`IsHLODRelevant`) | not included: Unreal's HLOD builds take no skinned mesh | included, in the world's default layer |
| Verdict | **fails**: pixel instructions 710, budget 400 | **fails**: pixel instructions 710, budget 300 |

Draw calls and texture memory are well within both budgets.

The toon master costs 710 pixel instructions, the most of its representative shaders. That is more than the T1 budget (400), so every toon-shaded asset fails the pixel check at every tier, whatever it is. The kit wall shows the same count as Lyra because its instance compiles the same permutation. Either the master is slimmed (static switches for the features an asset does not use) or the budgets are set from it; that choice is Brandon's.

Two of Unreal's counts are reported but not budgeted, because they are unreliable here:

- **Samplers.** Unreal read 0 for every material, including the ones that sample textures.
- **Texture samples.** Unreal's estimate counts only Sample expressions, and the toon master samples its textures inside Custom HLSL nodes. So its instances read 0, and the outline reads 3.

The full report for each asset is `perf.json` beside its manifest, under `<out>/perf/`.

## The ragdoll built from its JSON (Task 157)

```bash
python3 tools/agent/validate_gap6_ue.py --only roundtrip --out ~/BlenderAgent/bench-out/gap6_ue_roundtrip
```

The check has three steps:

- **Build.** The BlenderAgentRuntime plugin is built into AgentCheck.
- **Tests.** Every plugin automation test runs, `BlenderAgent.Physics.Build` included.
- **Lyra.** Gap list 5's export of Lyra, copied first, gets its import script written again by this checkout. `roundtrip.run` then imports it and compares what Unreal holds against the export.

Each step must pass. Lyra must show no mismatch and must hold every body and joint of her `Lyra.physics.json`.

The run of 2026-12-06 passed all three. The build took 19 s, the nine automation tests 14 s, and Lyra 35 s. No engine file was written.

| | Lyra |
|---|---|
| Physics asset | `SK_Lyra_PhysicsAsset`: Unreal's 4 bodies, replaced by the JSON's |
| Bodies | 12 of 12, all capsules, masses 1.6 to 11.4 kg |
| Joints | 11 of 11: 7 cones (all three angles limited), 4 hinges (swing 1 limited, swing 2 and twist locked) |
| Mismatches | none: per body, shape, mass, radius, length, centre and axis; per joint, motions, limits, both frame positions, twist and swing-1 axes |

Two runs before it failed, and each failure changed the code:

- **Run 1 kept Unreal's 4 bodies.** The plugin refused every bone scaled at rest. But Unreal's import scales a Blender rig's bones 100 times: it bakes the armature object's ×100 into the root. The plugin now stores each shape's sizes divided by its bone's uniform scale, and Unreal multiplies them back. A bone scaled unevenly or mirrored is still refused. `BlenderAgent.Physics.Build` gained a ×100 skeleton that must read back the unscaled numbers.
- **Run 3 had one mismatch.** It read `spine_01`, a sphere-like capsule of length 0, as 0.1 cm: Unreal's run-time floor for a capsule's length. The readback now gives the sizes the asset holds, times the bone's scale. The test fixture's pelvis is a zero-length capsule that must read back 0.

Run 2 was refused before it built. Unreal's build tool would have recompiled the engine's NetCore module. A plugin header had changed, so the dry run ran UnrealHeaderTool. The header tool rewrote `NetCore.init.gen.cpp` in the sandbox with a package CRC other than the engine's, and so NetCore looked outdated. `ue.build_plugins` now runs its dry run a second time before refusing: by then the header tool's output is up to date, and the second dry run lists only the plugin.

The full record is `roundtrip.json`, in `<out>/roundtrip/lyra/`.

## Cloth from the masks, and springs that run themselves (Task 158)

```bash
python3 tools/agent/validate_gap6_ue.py --only cloth --out ~/BlenderAgent/bench-out/gap6_ue_cloth
```

The check has three steps:

- **Build.** The BlenderAgentRuntime plugin is built into AgentCheck.
- **Tests.** Every plugin automation test runs, `BlenderAgent.Cloth.Build`, `BlenderAgent.Cloth.Rebuild` and `BlenderAgent.AnimGraph.PostProcess` included.
- **Lyra.** Gap list 5's export of Lyra is copied first. The installed build opens the copy's `lyra.blend` and pins every vertex of her mesh that no coat spring bone weighs. It makes the coat's mask, 15 cm at the tails, and writes `Lyra.cloth.json` for her one slot, `AgentToon_SK_Lyra`, at the coat preset. It then writes the import script again; the script binds the cloth and gives her mesh the post-process Anim Blueprint. `roundtrip.run` imports her and compares.

Each step must pass. Lyra must meet four conditions:

- No mismatch. Since the G64 review this includes the pose: no bone outside a spring chain may move more than 1e-3 cm when the post-process Anim Blueprint plays.
- Her slot's section holds the cloth, with vertices free to move.
- The post-process Anim Blueprint is set.
- In 2 s of her slash, every hair spring's tip moves more than 1 cm from where it is without the springs.

The run of 2026-12-07 passed all three steps on its first try. The build took 4.8 s, the eleven automation tests 14.6 s, and Lyra 40.8 s. No engine file was written.

| | Lyra |
|---|---|
| Cloth | `AgentToon_SK_Lyra_Cloth_0`, bound to section 0 at LOD 0 |
| Simulation vertices | 34,107: her 34,139 points, less 32 that share a position with another, which Unreal welds |
| Free vertices | 3,561, the coat's, with max distances up to 15 cm. The other 30,546 are pinned at 0. |
| Backstop | radius equal to the max distance and distance 0, at every vertex |
| Preset | coat: edge stiffness 1.0, bending stiffness 0.8, damping 0.03, gravity scale 1.0 |
| Mismatches | none. Each vertex's position, max distance, backstop distance and radius is checked against its nearest point in the JSON, within 1e-3, and so are the preset's settings. |
| Post-process Anim Blueprint | `ABP_Lyra_Post`, set on `SK_Lyra` |
| Hair tips over 2 s of `A_Lyra_Slash` | 7.6 cm (the front fringe, 8 cm long) to 84.7 cm (the back hair, 93 cm long) |

Every hair chain swung by about the same angle at its root, 53° to 54°, from the shortest to the longest. So the springs lag the slash; they do not blow up. No bone outside a spring chain moved. The coat's tips moved 43 to 49 cm and the scarf's 76.5 cm. The play runs with cloth off, so there the springs move the coat. In a game where both run, the cloth simulates on top of the spring-driven skinning.

A dry run of the Blender side, before the first Unreal run, found one bug. `export_cloth` wrote 68,278 points for her 34,139 vertices: it evaluated her toon outline shell, which the exporter leaves out of the files. It now leaves the shell out too, and `test_export_cloth_leaves_the_outline_out` pins the fix.

The full record is `roundtrip.json`, in `<out>/cloth/lyra/`.

### After the G64 review

The review's fix pass changed four things:

- **The import now removes a replaced cloth the way Unreal's own Delete does.** It renames the cloth out of the mesh's package, so the new cloth can take its name, and moves every later section's clothing index down one.
- **The cloth's material is found by Unreal's slot name.** `Coat.001` in Blender is `Coat_001` in Unreal.
- **A mesh with shape keys gives the cloth the same positions FBX writes.** These are the stored positions when only skinning and the outline are on it, and the evaluated positions otherwise.
- **The compare fails a post-process Anim Blueprint that moves bones outside the spring chains.**

`BlenderAgent.Cloth.Rebuild` makes a skirt cloth and a hair cloth, then makes the skirt again, as a re-import does. With the old removal it failed in two ways:

- The mesh held three clothing assets: the replaced one stayed in its package.
- The new skirt cloth was named `Skirt_Cloth_1`, not `Skirt_Cloth_0`.

Its clothing-index checks passed even then. Unreal's mesh build binds every clothing asset again (`FLODUtilities::RestoreClothingFromBackup`), which sets each section's index anew. The fix moves the indices down all the same, as Unreal's Delete does.

The fix's first run failed `Cloth.Build` as well, because it asked `GetClothingAssetsInUse` whether another section still used the old cloth. That call reads the render data, which is rebuilt only when the removal returns. The removal now reads the imported model instead, which the unbind changes at once.

The run of 2026-12-07 after the fix passed all three steps:

| Step | Time |
|---|---|
| Build | 21.3 s |
| Twelve automation tests | 12.7 s |
| Lyra | 50.2 s |

Lyra matched with no mismatch:

- Her cloth, `AgentToon_SK_Lyra_Cloth_0`, has the same 34,107 vertices and 3,561 free ones as before.
- 59 of her 152 bones moved more than 0.5 cm during the play. Every one of them is in or below a spring chain.
- Her hair tips moved 7.6 to 84.7 cm.

No engine file and no Blender config file was written.

## IK rigs, retargeting and a Control Rig from the chains (Task 159)

```bash
python3 tools/agent/validate_gap6_ue.py --only anim --out ~/BlenderAgent/bench-out/gap6_ue_anim
```

The check has two steps:

- **Export.** Gap list 5's export of Lyra is copied first. The installed build opens the copy's `lyra.blend`, rests her rig and exports her skeleton again as `AnimLyra` with unit-scale bones (`export_asset(chains=True, unit_bones=True)`). The export carries her retarget chains and springs, and no LODs or animations. Then, in an empty scene, it builds a mannequin: the test humanoid, remeshed, rigged by `rig.build_rig` without IK controls, and skinned. It gives the mannequin a WALK (`motion.locomotion`), rests it, and exports it as `AnimMannequin` with the walk, its chains and unit bones. `verify` must pass both exports.
- **Setup.** `anim.setup` imports both exports into AgentCheck. It makes `IK_AnimLyra`, `IK_AnimMannequin`, `RTG_AnimMannequin_to_AnimLyra` and `CR_AnimLyra`, retargets the walk onto Lyra and judges what it reads back.

Each step must pass. The setup must meet five conditions:

- Both IK rigs are valid, and the retargeter is ready, with no error.
- The walk is retargeted, with as many frames as the source has.
- The retargeted pelvis path is within 5 % of the source's, scaled by leg length.
- In every frame, every leg bone is a number, scaled above 0 and apart from its neighbours.
- The Control Rig compiles, and three self-checks pass:
  - at rest, no bone leaves its reference pose;
  - turning an arm's FK control moves its hand;
  - each IK control brings its limb's end to it.

The sixth run, on 2026-12-07, passed both steps. The export took 2.4 s and the setup 28.2 s. No engine file and no Blender config file was written.

| | Lyra, from the mannequin |
|---|---|
| IK rigs | `IK_AnimLyra`: 35 chains, goals on both hands and feet, the root `pelvis` pinned to its input. `IK_AnimMannequin`: 21 chains. Both are valid, with no warning. |
| Retargeter | Unreal's five default ops; Lyra's 21 body chains mapped to the mannequin's by name, her 14 spring chains left unmapped; ready, with no warning. |
| Pelvis op | scale 0.9135 and offset 8.26 cm: a leg ratio of 0.986, and pelvis heights of 88.5 cm (mannequin) and 95.5 cm (Lyra) |
| Walk | `RETARGETED`, 27 frames, as many as the source's |
| Pelvis path | 7e-6 cm from the source's path scaled by 0.986, against an extent of 8.57 cm: a share of 1e-6 (limit 0.05) |
| Feet | no bad frame; every leg bone at scale 1 throughout |
| Control Rig | `CR_AnimLyra`: 152 FK controls, plus 4 IK, 4 pole and 4 blend controls, in 19 nodes, compiled. At rest, no bone moved. The FK turn moved each hand 22.1 cm. Each IK control was reached within 5e-7 cm. |

Each of the five runs before it found a problem:

1. **The Control Rig check crashed.** A rig instance holds no bones until its construction event runs. `_instance` now runs that event, and refuses an instance without the blueprint's bones.
2. **The editor crashed (exit code 139) clearing a Control Rig loaded from disk.** 5.9 asserts when an element is removed from a loaded rig. An existing `CR_<name>` is now deleted and made anew.
3. **Every check passed except the pelvis path, at 88 %.** The IK retargeter strips bone scale, so a skeleton with Unreal's ×100 on its root retargets at 1/100 of its size. Brandon chose opt-in unit-scale bones: `export_asset(unit_bones=True)`, which `anim.setup` now requires. The same run showed `build_rig`'s leg IK controls holding the feet still under `agent.motion`'s FK keys, so the mannequin is now built without them. Fixing that in the motion module is its own task after Phase D.
4. **With unit bones, the pelvis path was off by 275 %.** The mannequin's mesh file held the walk's pose, which Unreal took as its reference pose. The validation now rests the rig before exporting. Exporting mesh files at rest, whatever the scene shows, is its own task after Phase D.
5. **The pelvis path was off by 55 %.** The IK solver dragged the pelvis toward the stretched feet, and Unreal's pelvis op scales by pelvis heights, not legs. Probe 5 found the fix: the solver's root pinned to its input, and the pelvis op scaled by the legs. The decisions document gives the details.

The full record is `anim.json`, in `<out>/anim/lyra_unit/`.

## A locomotion Anim Blueprint and a motion-matching database (Task 160)

```bash
python3 tools/agent/validate_gap6_ue.py --only anim --out ~/BlenderAgent/bench-out/gap6_ue_anim
```

The anim case now has four steps:

- **Export.** As in Task 159, but the mannequin carries three clips: an IDLE (`motion.template`), a WALK and a RUN (`motion.locomotion`).
- **Build.** AgentCheck is built with `BlenderAgentRuntime` and `BlenderAgentMotionMatching`. The engine's PoseSearch, Chooser, AnimationWarping and BlendStack are of an older build, so `ue.make_project` copies them into the project, and this build builds them there. The first build of a fresh project takes several minutes.
- **Tests.** Every BlenderAgent automation test runs: the 14 `PLUGIN_TESTS`, the same list the roundtrip and cloth cases run. Each must succeed, and no other may run. Two are new:
  - `AnimGraph.Locomotion` makes the locomotion blueprint for a fixture skeleton, reads it back, plays it at six speeds and makes it again in place. It also checks the refusals: no skeleton, wrong states, a missing clip, a clip of another skeleton.
  - `MotionMatching.Database` makes a database of three fixture clips (idle, walk and run, the feet striding 0, 25 and 50 cm), reads it back and queries it. Each clip's pose at a time finds that clip within 0.1 s. A clip of another skeleton, or a time past the clip's end, finds nothing. Made again, the database is the same.
- **Setup.** `anim.setup(..., locomotion={"Idle": "Idle", "Walk": "Walk", "Run": "Run"})` does what Task 159's did. Then it makes `ABP_AnimLyra_Locomotion`, `PSS_AnimLyra` and `PSD_AnimLyra` from the retargeted clips.

Task 159's five conditions still hold. The setup must also meet these:

- The blueprint compiles. Its state machine `Locomotion` has the states Idle, Walk and Run. Each plays the clip of the action it was given: that action's retargeted copy, else the target's own import of it.
- Its four transitions are `Speed > 10`, `Speed < 10`, `Speed > 300` and `Speed < 300`, each a 0.2 s blend.
- Played from rest for a second at each speed, it ends in the state `anim.state_at` gives for that speed. The speeds must reach all three states.
- The schema has the expected eight channels. The database is built, holds poses, and holds exactly the three clips.
- Each clip's first pose finds a pose of that same clip, within 0.1 s of its start. A looping clip's end counts as its start.
- These checks are made whenever `setup` is given `locomotion`. If the record comes back without locomotion, they all fail.

The seventh run, on 2026-12-07, passed all four steps:
- Times: the export took 2.6 s, the build 26.2 s (the copies were already built), the tests 15.5 s and the setup 29.2 s.
- All 14 plugin tests succeeded.
- No engine file and no Blender config file was written.

| | Lyra, from the mannequin's three clips |
|---|---|
| Blueprint | `ABP_AnimLyra_Locomotion`, compiled; its machine `Locomotion` plays the retargeted `A_Idle`, `A_Walk` and `A_Run` |
| Transitions | Idle→Walk `Speed > 10`, Walk→Idle `Speed < 10`, Walk→Run `Speed > 300`, Run→Walk `Speed < 300`; each 0.2 s |
| Played | at 0 and 9 cm/s Idle, at 11 and 299 Walk, at 301 and 1000 Run |
| Schema | `PSS_AnimLyra`: the place and velocity of `foot_l` and `foot_r`; the place of `pelvis` 0.4 s and 0.2 s before and now, and its velocity |
| Database | `PSD_AnimLyra`: 149 poses of the three clips, built |
| Queries | each clip's first pose found itself, at 0.0 s: Idle at pose 0, Walk at 112, Run at 136, costs 9e-9 to 7e-8 |

The run also found a fault from Task 158. The roundtrip case checks that the build ran exactly its list of tests, and that list lacked Task 158's `Cloth.*` and `AnimGraph.PostProcess` tests, so the case would have failed. All three cases now share `PLUGIN_TESTS`. `test_validate_gap6_ue` holds that list to the tests the plugins' sources declare.

The eighth run, after the G65 review strengthened the checks above, passed the same way:
- Times: the export took 1.8 s, the build 26.0 s, the tests 16.4 s and the setup 27.3 s.
- Each of the three queries found its own clip 0.0 s from its start. The clips are 4.0 s (Idle), 1.08 s (Walk) and 0.71 s (Run) long.
- No engine file and no Blender config file was written.

The full record is `anim.json`, in `<out>/anim/lyra_unit/`: its `locomotion` and `motion` entries.

## Niagara systems from the VAT, flipbook and trail files (Task 161)

```bash
python3 tools/agent/validate_gap6_ue.py --only fx --out ~/BlenderAgent/bench-out/gap6_ue_fx
```

The fx case has these steps:

- **Build and tests.** AgentCheck is built and every BlenderAgent automation test runs (`PLUGIN_TESTS`, now 16). Two are new:
  - `Fx.Edit` adds Niagara's Minimal emitter template to a fresh system, sets a float input to a value and then to a dynamic input (read back with its chain), sets a sprite renderer's grid, adds and removes a mesh renderer, sets an emitter's life cycle, loop behaviour and loop count in one list (each switch revealing the next input), and checks that a failing operation stops the list there, saying which.
  - `Fx.Compile` compiles the template with no error, then breaks an input with a bad HLSL expression and reads the error back.
- **Export.** The installed build opens the `lyra.blend` of Lyra's copy:
  - smears her slash (`combat.smear`, the move's active frames) and re-exports her at rest with it as `SmearLyra` (`verify` must pass);
  - writes the slash's weapon trail on `weapon_r`, from 1 to 12 bone lengths along it;
  - in an empty file, renders a glowing burst into a 4 × 2 flipbook of 128 px cells (Workbench), and bakes a 24 × 12 flag waving for 12 frames into a VAT, exported for UE5 with `vat=True` (`verify` must pass);
  - runs `fx.build("VAT")` there.
- **vat, trail, flipbook.** Each system must pass every check `fx.evaluate` makes. The VAT's silhouette IoU against Blender's `decode_vat` at each of its three frames must be at least 0.9.
- **smear.** `check_combat_import.py` imports `SmearLyra`. Her mesh must have the `smear` morph target, and her slash's `smear` curve, read at each frame, must be over 0.01 on exactly the frames the smear keyed.

Each system is made afresh: the last `NS_<name>` is deleted first. For each shot a fresh component is advanced to the shot's time and paused (`fx_ue.Poser`).

The first run, on 2026-12-07, passed every step:
- Times: the build took 8.2 s, the tests 24.2 s, the export 150.6 s (with the VAT's build and shots), the trail 129.2 s, the flipbook 124.4 s and the smear 24.5 s.
- All 16 plugin tests succeeded.
- No engine file and no Blender config file was written.

| | Made | Shots (pixels apart from the background) | Further |
|---|---|---|---|
| VAT | `/Game/Flag/NS_Flag`: SingleLoopingParticle's emitter, looping 0.5 s, a mesh renderer of `SM_Flag` with `MI_Flag_VAT` | 76912, 76924, 76819 at 0.021, 0.271, 0.479 s | silhouette IoU against `decode_vat` at frames 0, 6, 11: 0.9966, 0.9962, 0.9972 |
| Trail | `/Game/Fx/Slash/NS_Slash`: one ribbon of the slash's 5 points | 20556, 20545, 20522 at 0.035, 0.104, 0.174 s | each array holds 5 points |
| Flipbook | `/Game/Fx/Burst/NS_Burst`: a sprite with `MI_Burst_Flipbook`, 4 × 2 sub-images | 4818, 36223, 70063 at 0.056, 0.167, 0.278 s (the burst growing) | |
| Smear | `SK_SmearLyra` with the `smear` morph target among her 57 | | her slash's `smear` curve is over 0.01 on frames 8, 9, 10, 11, the frames the smear keyed |

Before this run, `fx_ue.py` was fixed against `vat_case.py`, a flag VAT built inside Blender in a scratch folder:
- The VAT system first drew nothing. Once its emitter looped, its silhouettes passed the 0.9 floor (0.91, 0.96, 0.97) while showing the wrong frames. Scored against all 12 of Blender's frames, the masks were frames 3, 4, 5 and the lit shots 0, 2, 2: a component sought from age to age did not land on the ages.
- Shot on a fresh component advanced to each time, every lit and mask shot's best-scoring frame is its planned one (decisions, Task 161).

After the review's fixes, the second run, on 2026-12-07, passed every step:
- Times: the build took 5.1 s, the tests 15.4 s, the export 131.6 s, the trail 123.7 s, the flipbook 132.4 s and the smear 23.3 s.
- All 16 plugin tests succeeded. `Fx.Edit` now also refuses a value that misspells a field ("it names no Value").
- Each system passed the new `inputs` check: every module input its plan sets read back as planned.
- The VAT's IoU was 0.9966, 0.9962 and 0.9972 again. The shots drew 76947, 76866 and 76819 pixels (VAT); 20535, 20537 and 20522 (trail); and 4816, 36233 and 70068 (flipbook). The smear's curve was over 0.01 on frames 8 to 11.
- No engine file and no Blender config file was written.

## A World Partition level with the landscape, placements and HLOD layers (Task 162)

```bash
python3 tools/agent/validate_gap6_ue.py --only world
```

The world case has these steps:

- **Build and tests.** AgentCheck is built and every BlenderAgent automation test runs (`PLUGIN_TESTS`, now 17). One is new: `World.HLODSetup` puts two HLOD layers in a new partitioned world's first spatially loaded HLOD setup and reads the setups back. Setting them again leaves each layer in one setup, and the setup keeps the layers it held. It refuses no world, a world without World Partition, and a missing layer, leaving the setups unchanged.
- **Export.** The installed build makes gap list 5's district and exports, in UE5 axes and units:
  - its ground as a 505 × 505 heightmap with its sidecar (`export_heightmap`), and its `slope` and `height` masks as 8-bit PNGs (`export_masks(..., bit_depth=8)`);
  - the middle block's 11 buildings, each centred on its footprint and exported as `Building00` to `Building10` (`verify` must pass), and gap list 5's street lamp as `Lamp`;
  - the block's layout (`export.layout.export_layout`): the buildings where they stood and the lamps within 10 m of the block, 19 placements in 2 cells.
- **world.** `world.build` makes `/Game/World/District/District` from the Open World template, runs the assets' import scripts, makes the landscape and its two paint layers, places the layout in one actor per cell and HLOD layer, and makes `HL_Instanced` (instancing: the lamp, placed 8 times) and `HL_Merged` (merged mesh: the buildings, each placed once). It then builds HLODs with `WorldPartitionBuilderCommandlet -Builder=WorldPartitionHLODsBuilder`, sandboxed, and opens the level again to read it back. Every check `world.evaluate` makes must pass.

The first run to pass, on 2026-12-07, passed every step:
- Times: the build took 5.1 s, the tests 14.3 s, the export 2.5 s and the world 78.8 s (the HLOD build 17.0 s of it).
- All 17 plugin tests succeeded.
- No engine file and no Blender config file was written.

| Check | Read back | Expected |
|---|---|---|
| Landscape | 505 × 505 (8 × 8 components of one 63-quad section), 640 × 440 m | the sidecar's size and extent: 0.0 % apart |
| Heights | 3.92 to 999.07 cm | the sidecar's 0.039 to 9.991 m: 0.0 % apart |
| Paint layers (mean weight) | `height` 0.4994, `slope` 0.0262 | the masks' 0.5011 and 0.0286 (within 0.05) |
| Placements | 19 instances in 4 actors, every component Static | the layout's 19 |
| HLOD layers | each placement actor in its planned layer; both layers in the main grid's `HLOD0` setup | |
| HLOD actors | `HL_Instanced` 2, `HL_Merged` 2 (one per cell holding placements), all 8 of the level's built and saved | at least 1 per layer |

Earlier runs on the same day found three faults:
- Run 1 stopped in the export: its Blender script called `export_layout` from `agent.export` instead of `agent.export.layout`.
- Runs 2 and 3 passed every check but the HLOD actors: none for either layer. The builder skips an actor with no HLOD-relevant component, and a Movable static mesh component is not relevant. Instanced static mesh components start Movable. Run 3 set them Static and they came back Movable: the spawned actor's root was Movable, and Unreal does not attach a Static component under a Movable one (probe 5, decisions). `world_ue.py` now makes the root Static first.
- Run 2's make log was lost, because the read's log has the same name. `world.build` now keeps each run's log in its `out` folder as `make.log`, `hlods.log` and `read.log`.

## PCG graphs that read the layout, scatter and gameplay exports (Task 163)

```bash
python3 tools/agent/validate_gap6_ue.py --only pcg
```

The pcg case has these steps:

- **Build and tests.** AgentCheck is built and every BlenderAgent automation test runs (`PLUGIN_TESTS`, now 18). The new test, `PCG.Json`, gives the Agent JSON node's reader:
  - a points file of 10 points, which must come back as 10 points with their Kind and Scale;
  - a layout, whose rotated, scaled placement and mesh path must come back;
  - a gameplay file, which must give one point per marker, with its kind and columns;
  - nine bad files, each of which must be refused.
- **Export.** The installed build writes, in UE5 axes and units, into an empty file:
  - two props, `Lamp` and `Crate`, each exported (`verify` must pass), with 7 (4 lamps, 3 crates) linked duplicates placed by `export.layout.export_layout`;
  - 472 points scattered on gap list 5's hills where the ground is gentle, 119 of them props and 353 foliage, each with a Scale (`terrain.export_points`);
  - a blockout's gameplay markers (`gameplay.export_gameplay`): 12 ledges and 4 grapple points, plus a tagged spawn point.
- **pcg.** `pcg.build` makes `/Game/PCG/Exports/Exports`. It runs the props' import scripts, then makes one graph per file: the Agent JSON node, then per Kind a filter and a Static Mesh Spawner. It puts each graph in a PCG volume and generates it. Every check `pcg.evaluate` makes must pass, and each graph must be planned with the count Blender wrote.

The first run to pass, on 2026-12-07, passed every step:
- Times: the build took 4.1 s, the tests 14.0 s, the export 1.0 s and the PCG step 28.1 s.
- All 18 plugin tests succeeded.
- No engine file and no Blender config file was written, and the log holds no PCG warning.

| Graph | Instances | Expected |
|---|---|---|
| `PCG_Exports_Layout` (by each placement's Mesh) | `SM_Lamp` 4, `SM_Crate` 3 | the layout's 7 placements |
| `PCG_Exports_Points` (foliage, prop) | `Cone` 353, `Cylinder` 119 | the 472 points: 353 foliage, 119 props |
| `PCG_Exports_Gameplay` (ledge, grapple) | `Cube` 12, `Sphere` 4 | 12 ledges and 4 grapple points |

Earlier runs on the same day found two faults:
- Run 1 passed the layout but spawned every point in every branch of the other two graphs: 472 cones and 472 cylinders, and 17 cubes and 17 spheres. Each filter still selected `$Density`, its default. A filter that cannot compare a String constant with a Double passes all its points. The selector helpers return a changed copy and leave their argument as it was. `pcg_ue.py` now changes the selector through its own method, then reads back each filter's attribute and constant.
- Run 2 stopped before making anything. Unreal's `delete_asset` unloaded run 1's level but left its file. `pcg.build` now deletes the earlier level's and graphs' files just before Unreal starts, once the plugin has built and the engine's Zen is found running.

## Toon lighting rigs, the post-process outline and exposure (Task 164)

```bash
python3 tools/agent/validate_gap6_ue.py --only lighting
```

The lighting case has these steps:

- **post_outline.** `build_toon_master.py` builds the masters afresh. `M_AgentPostOutline` must compile with no error and declare its parameters: `Width`, `DepthThreshold` and `NormalThreshold` (scalars) and `Color` (a vector).
- **toon_day, toon_dusk, toon_interior.** The installed build makes gap list 5's hero. `gym.run` shoots it under each rig with `TURNTABLE_8`, eight views around it.
  - The rig's lights, its post-process volume and the view mode are read back. `gym.applied` must find nothing staged other than as asked.
  - The editor log must hold no shader compiler error.
  - Every view must keep IoU of at least 0.9.
  - Only `toon_day`'s shares are judged: at most 0.15 against Blender's TOON lit by the same key. The other rigs' shares are recorded.

The first run to pass, on 2026-12-07, passed every step. No engine file and no Blender config file was written.

| Step | Result |
|---|---|
| post_outline | compiled in 19.1 s with no error, 46 pixel-shader instructions, its four parameters declared |
| toon_day | staged as asked, Lit; IoU at least 0.980; shares within 0.034 of Blender's in every view; no outline |
| toon_dusk | staged as asked, Lit, with the outline (Width 1, depth 0.1, normal 1.5); IoU at least 0.980; shares recorded: 0.20 to 0.34 from Blender's, from the low side light's shadow and the ink |
| toon_interior | staged as asked, Lit; IoU at least 0.979; shares within 0.048 of Blender's (recorded) |

The gym case (`--only gym`) reran on the same day, because the gym now shoots in the Lit view mode. Its fifth run passed:
- `gym.character` under `toon_default` kept IoU of at least 0.980, with shares within 0.029 of Blender's.
- `gym.strip`, Lyra's slash shot at eight times, kept IoU of 0.969 to 0.985.

Earlier runs on the same day found these faults:
- **Run 1.**
  - `toon_day` and `toon_dusk` stopped with "module 'unreal' has no attribute 'KismetMaterialLibrary'". 5.9's Python names it `unreal.MaterialLibrary`.
  - `toon_interior` passed its checks, but its Unreal shots were burnt white. The gym's orthographic shots were in the Unlit view mode, where Unreal ignores the volume's exposure: the rig's bias of -7 did nothing. The decisions doc gives the cause and the five probes that found it. The gym now sets the Lit view mode and reads it back.
- **Run 2.**
  - `toon_day`'s shares were 0.33 to 0.45 from Blender's, because its post outline inked every crease of the boxy proxy hero, and Blender's TOON draws none. `toon_day` now has its outline off, and `toon_dusk` draws a one-pixel outline.
  - The strip's masks were empty. Lyra is a cloth character, and `M_AgentMask` lacked the clothing usage, so Unreal recompiled it as it went on and drew the default material meanwhile. That fallback had cleared the mask threshold in the old Unlit view, so the strip had passed by luck. The masters are now built with the clothing usage.
- **Runs 3 and 4.** The strip's IoU was 0.82 to 0.88. Unreal drew the back of Lyra's skirt and the tips of her hair elsewhere.
  - Turning off cloth simulation (run 4) changed nothing.
  - The cause was the springs' post-process Anim Blueprint (Task 158), which runs on the posed mesh. Blender's strip shows the animation alone.
  - The gym now shoots skeletal meshes with neither (`bDisableClothSimulation`, `bDisablePostProcessBlueprint`).
  - The gym case had not run since Task 158 added the springs.

## Gameplay data, traversal queries, abilities and a vehicle (Task 165)

```bash
python3 tools/agent/validate_gap6_ue.py --only gameplay
```

The gameplay case has these steps:

- **Build and tests.** AgentCheck is built and every BlenderAgent automation test runs (`PLUGIN_TESTS`, now 22). The four new tests:
  - `Gameplay.Import`: the gameplay factory takes an AGENT_GAMEPLAY file and leaves other files. The imported asset holds the fixture's counts and fields, and 14 bad files are each refused, naming the field, with the asset unchanged.
  - `Gameplay.Query`: the nearest ledge, vault and grapple point to given points, ties going to the first, nothing beyond reach. In a game world, a pillar hides one grapple point from one viewpoint and not from another.
  - `Vehicle.Apply`: the vehicle factory and the parser's refusals. `ApplyTo` on a bare component sets the setups (a game's wheel subclass and a setup's offset kept), the mass and the centre of mass. The wheels Chaos makes then take the file's radii and widths. With a skeletal mesh, the centre of mass goes into its root body's frame. A car facing other than +X is set up with a warning.
  - `Abilities.Target`: each ability finds its target from its avatar in the owner's data (else the avatar's), records it and ends. With nothing in reach, or no data, it says so. A Blueprint subclass's ActivateAbility event takes over once a target is found.
- **Export.** The installed build makes gap list 5's district middle block (as the world case does) and writes, for UE5:
  - its gameplay markers (`gameplay.export_gameplay`, its climbable walls marked and a spawn point tagged);
  - a car rigged facing +X (`vehicle.rig`) and exported (`vehicle.export_vehicle`).
- **gameplay.** `gameplay_queries` puts 12 queries to the markers: 3 markers of each kind, spread through its list, asked from 40 cm out along their normals, plus one far query per kind. Each query carries the file's own answer. `check_gameplay_import.py` then:
  - imports both files with no factory named;
  - asks the traversal library the queries;
  - sets up a Blueprint car (`WheeledVehiclePawn` is abstract) with `ApplyTo`.

  Each file must come in as the plugin's data asset holding what it says. Each answer must be a marker of the file at the file's nearest distance (within 0.01 cm). The car's setups, mass and centre of mass must be the file's.

The first run to pass, on 2026-12-07, passed every step:
- Times: the build took 5.5 s, the tests 17.0 s, the export 4.9 s and the gameplay step 12.5 s.
- All 22 plugin tests succeeded.
- No engine file and no Blender config file was written, and the log holds no vehicle warning.

| File | Written | Read back in Unreal |
|---|---|---|
| `district_gameplay.json` (66 buildings) | 1706 ledges, 730 vaults, 19 grapple points, 44 climbable, 1 tag | `AgentGameplayData`, the same counts; all 12 queries answered as the file answers them |
| `car_vehicle.json` | 4 wheels (radius 33 cm), forward +X, 1405.4 kg | `AgentVehicleData`, the same; after `ApplyTo` 4 `AgentVehicleWheel` setups on `wheel_FL` to `wheel_RR`, mass 1405.4456 (a float), the centre of mass override on at (0, 0, 88.19) |

An earlier run on the same day stopped at the car: `WheeledVehiclePawn` is abstract and cannot be spawned. The check now makes a Blueprint of it, as a game makes its car.

## Phase D closed: every check, alone (Task 166)

```bash
python3 tools/agent/validate_gap6_ue.py --only perf --only roundtrip --only cloth --only anim --only fx \
    --only world --only pcg --only lighting --only gameplay --out ~/BlenderAgent/bench-out/gap6_ue_phaseD
```

Every Phase D check ran in one validation, on 2026-12-07, alone on the machine. The checks cover:

- performance budgets;
- the exact physics asset;
- cloth and the springs' post-process Anim Blueprint;
- IK rigs, retargeting and the Control Rig;
- the locomotion Anim Blueprint and motion matching;
- Niagara;
- the landscape, World Partition and HLOD;
- PCG;
- the toon rigs;
- gameplay.

The run took 1538 s (25.6 min). 33 of its 35 steps passed. No engine file and no Blender config file was written.

| Check | Steps (seconds) | Result |
|---|---|---|
| perf | export 0.7, lyra **failed** 7.2, kit 25.6 | lyra: the plugin build crashed (see below). The kit wall (T2): 2 draw calls (limit 4), 0.13 MB of textures (limit 32), 710 pixel instructions against 300, recorded (the toon master's, Task 156) |
| roundtrip | build 5.6, tests 14.8, lyra 44.7 | SK_Lyra's physics asset: 12 bodies and 11 joints, as the manifest says |
| cloth | build 5.9, tests 16.0, lyra 57.8 | 34,139 cloth points, 3,561 free, in one section; `ABP_Lyra_Post` runs the springs; the hair tips moved 7.6 to 84.7 cm in 2 s of the slash, as in Task 158 |
| anim | export 2.7, build 6.0, tests 17.6, setup 31.9 | all 34 checks: the clips retargeted (pelvis paths within 2e-6), the Control Rig's IK within 5e-7 cm, the locomotion states and transitions, 149 poses matched |
| fx | build 6.0, tests 15.5, export 147.4, vat (in the export), trail 138.4, flipbook **failed** 144.8, smear 36.8 | VAT IoU 0.9966, 0.9961, 0.9970; the flipbook's first shot drew nothing (see below) |
| world | build 8.2, tests 21.3, export 3.3, world 112.8 | the District level: 505 × 505 landscape, heights and layers as exported, 19 placements, both HLOD layers built |
| pcg | build 8.5, tests 16.3, export 1.2, pcg 35.5 | all three graphs generated their planned meshes |
| lighting | post_outline 24.7, then three gym runs (about 9 min) | `M_AgentPostOutline` 46 instructions. IoU at least 0.979 under every rig. toon_day's shares within 0.031 of Blender's; dusk's 0.20 to 0.34 (its shadow and ink) and interior's within 0.056, recorded |
| gameplay | build 8.1, tests 18.7, export 5.3, gameplay 14.3 | 22 of 22 plugin tests; the district's 1706 ledges, 730 vaults and 19 grapple points read back; 12 of 12 queries answered as the file answers them |

### What the run found and what changed

**The flipbook's first shot drew nothing.** Task 161's two runs drew 4818 and 4816 pixels there, at 0.056 s. 5.9's Niagara gives a component no scene proxy while its system's pipeline states (PSOs) still compile (`UNiagaraComponent::CreateSceneProxy`, under `r.PSOPrecache.ProxyCreationStrategy` 1).

The PSOs began compiling only when the first shot posed the system, after the 90 s wait for shaders. That shot's frames ran at 0.27 s each, against 0.025 s for the later shots, and the screenshot came before the PSOs were ready. Earlier runs had won that race.

`fx_ue.Shots` now poses the system once as it starts, so the PSOs compile during the wait (`test_fx` `ShotsTest`).

**perf.lyra's plugin build crashed (exit code 139).** UnrealBuildTool's dotnet segfaulted inside Unreal Build Accelerator's own trace code (`libUbaHost.so`, `Trace_TaskEnd`, on a .NET thread-pool worker). The plugin was already up to date. Every other build of the run, and of the gap list, succeeded.

The build keeps UBA. The crash came back in Phase E's close, and `-NoUBA` proved no answer: in 5.9 it only turns UBA's detouring off. A crashed UBT now runs once more (below).

**The phase review's four fixes, made before the re-run:**

- **The vehicle's centre of mass.** It went into the root body's frame with the bone's scale. Unreal's import scales a Blender rig's root 100 times, so the mass sat near the floor. The frame is now the bone's place and turn, unscaled, as Chaos moves the body (`Vehicle.Apply`, a root scaled 100).
- **Gap list 5's combat and roundtrip cases.** They required exactly their 8 plugin tests, so the later tests failed them. They now require theirs to run, and every test that ran to pass.
- **`roundtrip.run` and the GPU.** It ran Unreal without holding the GPU. It holds it now, and first asks the critic to unload. The lock is re-entrant within a thread, so a check that holds it already goes straight on.
- **Springs running twice.** Springs wired by hand into a user's own Anim Blueprint ran twice beside the post-process one. The import script now names each such Anim Blueprint in a warning, found through the asset registry.

### The re-run

perf, roundtrip, cloth, fx and gameplay ran again after the fixes, alone. All 20 steps passed, in 775 s. No engine file and no Blender config file was written.

| Step | Result |
|---|---|
| perf.lyra (54.7 s) | T1 skeletal: 3 LODs (68,404, 34,202 and 17,100 triangles), 2 draw calls (limit 8), 8.0 MB of textures (limit 64), no Nanite; 710 pixel instructions against 400, recorded |
| fx.flipbook (132.0 s) | shots 4824, 36115 and 70080 pixels at 0.056, 0.167 and 0.278 s |
| fx.vat, fx.trail | VAT IoU 0.9966, 0.9960, 0.9968; trail shots 20263 to 20659 pixels |
| roundtrip.lyra, cloth.lyra | as in the first run; `roundtrip.run` held the GPU inside the checks that hold it, and the springs check named no other Anim Blueprint |
| gameplay | 22 of 22 plugin tests, the scaled-root centre of mass among them; every query and the car as in the first run |

# The sixth gap list's range and debt (Phase E)

Phase E (Tasks 167-174) widened the generators and paid gap list 5's debt:

- three more facade styles: EAST_ASIAN, GOTHIC and INDUSTRIAL;
- ORGANIC road networks;
- anti-aliasing in the TOON view (`aa`, 2 by default in `agent_toon_snapshot`);
- G71: gap list 5's 149 deferred minors, each fixed under a test or ruled on.

Its own checks are the suite's tests; none needs a real-asset run in Blender. The close ran every Unreal check of the gap list again, alone, to see that the debt work broke nothing there.

## Phase E closed: every Unreal check, alone

```bash
python3 tools/agent/validate_gap6_ue.py --out ~/BlenderAgent/bench-out/gap6_ue_phaseE
```

The run was on 2026-12-08, at 6bcdfaaf, alone on the machine under a 20 GB memory cap. It took 2121 s (35.4 min), and 39 of its 41 steps passed. No engine file and no Blender config file was written.

| Check | Result |
|---|---|
| perf | lyra **failed**: the editor crashed as it started (below). The kit wall (T2): 2 draw calls (limit 4), 0.13 MB of textures (limit 32), 710 pixel instructions against 300, recorded |
| roundtrip | SK_Lyra's physics asset: 12 bodies and 11 joints, as the manifest says |
| cloth | 34,139 cloth points, 3,561 free; `ABP_Lyra_Post` runs the springs; the hair tips moved 7.6 to 84.7 cm in 2 s of the slash, as in Phase D |
| anim | all 34 checks |
| fx | VAT IoU 0.9966, 0.9962 and 0.9973; trail shots of 20,520 to 20,522 pixels; the flipbook's 4,816, 36,214 and 70,065: its first shot drew, as Phase D's PSO fix intends |
| world | the District level: a 505 × 505 landscape, 19 placements, both HLOD layers built |
| pcg | all three graphs generated their planned meshes |
| gym | `gym.character` IoU at least 0.980, shares within 0.028 of Blender's; the strip's IoU 0.969 to 0.984 |
| lighting | `M_AgentPostOutline` 46 instructions; IoU at least 0.980 under every rig; toon_day's shares within 0.033, dusk's 0.20 to 0.34 and interior's within 0.048, recorded |
| gameplay | 23 of 23 plugin tests (Task 173 added `Montage.LongerSlot`); 1706 ledges, 784 vaults, 18 grapple points and 44 climbable walls read back; 12 of 12 queries answered as the file answers them |
| polish | the export and the instance passed; the gym **failed**: the wear showed in too few of Unreal's pixels (below) |

The district's 784 vaults and 18 grapple points differ from Phase D's 730 and 19. Task 174's fix to G43's float edges did that: a vault now counts within 0.1 mm of its heights, and a regular octagon's 45° turns no longer make corners.

### What the run found and what changed

**perf.lyra: the editor crashed as it started** (exit code 139). It segfaulted in `FLLMAllocator::Clear` as it read its command line, before any script of ours ran. The same check's kit editor started normally a minute later. The re-run's perf.lyra passed in 233.4 s:

- 3 LODs (68,404, 34,202 and 17,100 triangles);
- 2 draw calls (limit 8);
- 8.0 MB of textures (limit 64);
- no Nanite;
- 710 pixel instructions against 400, recorded.

The crash is the engine's, and the validator reports it as the step's failure.

**polish.gym: the wear did not show in Unreal.** Blender's shots had 107 worn pixels in the front view and 251 in the three-quarter view. Unreal's had 41 and 92, under the half the check needs. The inputs matched Task 154's passing run exactly: the mask's texels, the FBX and the texture. Bisecting put the change in Phase D: f5fabeb1's parent passed (61 and 235), and f239ac8b failed.

Four probes shot the same staged hero:

| View mode and volume | Worn, front | Worn, three-quarter |
|---|---|---|
| Unlit, as before Task 164 | 63 | 211 |
| Lit, as since Task 164 | 41 | 92 |
| Lit, local exposure neutral | 40 | 90 |
| Lit, ambient occlusion off | 71 | 193 |

Task 164 put the gym in the Lit view mode, and AgentCheck has no Lumen. Without Lumen's screen-probe gather, Unreal's indirect-lighting composite multiplies the whole scene colour by the screen-space AO. The toon master's colour is its emissive, so it is darkened too.

- Every crease came out darker than in Blender's TOON, by up to a quarter in the three-quarter view.
- The worn edges at the shoulder fell under the check's level.
- The Unlit view skips the composite.
- With the AO off, the Lit shots match the Unlit ones: the linear ratio is 1.0 at the quartiles.

The decisions doc gives the shader's line.

`toon_default` is the round-trip light, which shows the toon master's colours as authored. It now turns the AO off (`ambient_occlusion_intensity` 0, 85f47017). The lookdev rigs keep Unreal's default, and the README lists the limit.

**The plugin build crashed in the Build Accelerator again.** The first re-run's polish export stopped: UBT's dotnet segfaulted in UBA's trace code (`libUbaHost.so`, `Trace_TaskEnd`), as it had once in Phase D.

Phase D kept UBA and named `-NoUBA` as the answer if the crash came back. It did not work:
- in 5.9, UBT runs every action through the UBA executor, and `-NoUBA` only turns its detouring off (`ExecutorFactory.GetUBAExecutor`);
- the build log still read "Using Unreal Build Accelerator local executor".

So no flag keeps the trace code from running. The flag was reverted. Instead, `ue.build_plugins` runs a dry run or build whose UBT crashed (exit code 139, or -11) once more, and returns a second crash as it is (0b2a96e9). The build is idempotent: an up-to-date plugin runs 0 actions.

### The re-runs

After the AO fix, polish, gym and fx ran again, alone (`--only polish --only gym --only fx`):

- gym and fx passed whole;
- `gym.character` kept IoU of at least 0.980, with shares within 0.019 of Blender's (0.028 with the AO);
- the strip's IoU was 0.969 to 0.985;
- VAT IoU was 0.9966 to 0.9972, the trail 20,521 to 20,537 pixels, and the flipbook 4,819, 36,217 and 70,065;
- polish's export stopped at the UBA crash.

Then polish ran again alone, and all three of its steps passed:

| Step | Result |
|---|---|
| export (260.2 s) | the four polish operators on `arm_01_L`; the mask's texels as before (wear 8873, AO 14539, breakup 16325, gradient 20268) |
| gym | IoU 0.981 to 0.990, share deltas at most 0.018; worn pixels 56 of Blender's 107 (front) and 210 of 251 (three-quarter) |
| instance | `MI_Hero` holds the polish's five values and `PolishMask` |

The front view's margin is thin: it needs 54, and runs have given 56 to 71. Task 154's passing run gave 61.

No run wrote an engine file or a Blender config file.

**Gap list 5's Unreal checks** ran alone:

```bash
python3 tools/agent/validate_gap5_ue.py --only toon --only springs --only combat --only cinematic --only roundtrip --only layout
```

All 18 steps passed, in 454 s: toon (the head's master, import and render), springs, combat, cinematic, roundtrip (the prop and the character) and layout. The cinematic import logs one engine error that fails nothing.

- `CreatePhysicsAsset` makes no physics asset for the cinematic Walker.
- Since G46, every skeletal import asks Unreal for one (`make_physics_asset`), and the Walker's bones give Unreal nothing to build from.
- The script warns, and the sequence check needs no physics asset.
- No cinematic run had happened between G46 and this one.

Lyra's gap list 5 check is left out. Gap list 6's cloth, anim, roundtrip and perf checks import and run her through the same plugin and project.

# The sixth gap list, closed (Task 175)

Gap list 6 built five things, one per phase:

- the art-QA gates (Phase A);
- the refinement loop (Phase B);
- the hero core with paid part regeneration (Phase C);
- the engine-side assembly in Unreal 5.9 (Phase D);
- the range and debt work (Phase E).

Each phase's section above has its runs, findings and numbers. This is the summary the spec asks for.

**Each gate's catch rate and false-reject rate** come from Phase A's defect benchmark: 7 good assets, 140 broken copies.

| Gate | Catch rate | False-reject rate | Note |
|---|---|---|---|
| G1, deterministic (hard) | 15 % | 43 % | 60 copies left out, their good asset failing G1 itself; the false rejects are real faults in Lyra, Solstice and the block |
| G2c, the encoders (advisory) | 11 % | 0 % | thresholds set so that no good asset is flagged |
| G3, the critique packet (advisory) | 55 % | 0 % | a blind sample of 24 sheets; an upper bound |
| G4, the taste critic | — | — | not trained: it needs 80 triage labels |

No gate sees `plastic`.

**The loop's fixed share** comes from Phase B's 20 seeded defects. It fixed 2, both proportion drift: 11 %, with no Gate 1 regression kept. Two tries that regressed Gate 1 were rolled back.

**The hero's fit** comes from Phase C, on Lyra's front concept. At Gate 1's turn, the front silhouette IoU was:

- 0.412 fitted;
- 0.505 dressed;
- 0.509 final.

The fit's own IoU was 0.408, against the cut mask straight on.

**The Unreal assembly** covers Phases D and E. Every check of `validate_gap6_ue.py` has passed alone, the last of them after the fixes above:

- budgets and the physics asset;
- cloth and springs;
- IK and retargeting;
- locomotion and motion matching;
- Niagara;
- World Partition and HLOD;
- PCG;
- the toon rigs;
- gameplay data;
- the polished hero.

The toon master's 710 pixel instructions stay over every tier's budget, and are recorded.

**Credits spent against every cap**, from the spend ledger, read with `spend.py status` on 2026-12-08:

| What it counts | Used | Cap |
|---|---|---|
| Today | $0.00 | $5 |
| This month | $0.60 | $50 |
| The hero's T1 part calls | 1 | 3 |
| A loop's paid regeneration | 1 (the skirt's) | 1 |
| T2 generations | 0 | 2 |
| T3 generations | 0 | 1 |

The whole gap list spent $0.60, on one Meshy image-to-3D call in Phase C. The breaker never tripped.

**Reproducing it:**

- `tools/agent/validate_gap6.py`: the gates and the benchmark (Phase A);
- `tools/agent/validate_gap6_loop.py`: the loop (Phase B);
- `tools/agent/validate_gap6_hero.py`: the hero (Phase C);
- `tools/agent/validate_gap6_ue.py`: Unreal (Phases A, C, D and E), alone.

# Gap list 6's debt, closed (Task 191)

The debt plan (`doc/agent/2026-12-08-gap6-debt-plan.md`, Tasks 176-191) closed the generated buildings for Gate 1 and every deferred minor of gap list 6, D1-D135. This section is the close: the suite, install, a fresh whole-branch review and both lists' Unreal checks, alone.

**The suite.** `tools/agent/run_tests.sh`, all 132 files, passed in 1227 s. The critic's 40 tests and the full `mcp_smoke` passed after `install.sh`. ruff and the whole-project typecheck read 0 errors and 0 warnings. The typecheck found two warnings that per-file runs had missed: implicit string concatenations in `mcp_smoke.py` (ba897b5f).

**Gap list 5's Unreal checks** ran alone:

```bash
python3 tools/agent/validate_gap5_ue.py --only toon --only springs --only combat --only cinematic --only roundtrip --only layout
```

All 18 steps passed, in 353 s.

**Gap list 6's Unreal checks** ran alone, at ba897b5f:

```bash
python3 tools/agent/validate_gap6_ue.py --out ~/BlenderAgent/bench-out/gap6_debt
```

The run took 1908 s, and 39 of its 41 steps passed. `cloth.lyra` and `world.world` failed (below), were fixed, and passed when re-run alone at 20817bc5 (`--only cloth --only world`, `--out ~/BlenderAgent/bench-out/gap6_debt_rerun`). No run wrote an engine file or a Blender config file.

| Check | Result |
|---|---|
| anim | all 34 checks; 35 chains |
| roundtrip | SK_Lyra's physics asset: 12 bodies and 11 joints, as the manifest says |
| cloth | 34,139 cloth points, 3,561 free, bound at LOD 0; **failed** on the blueprint's name (below); re-run: `ABP_Lyra_Post` runs the springs, and the hair tips moved 7.6 to 84.7 cm, as in Phase E |
| fx | VAT IoU 0.9967, 1.0 and 1.0, its mesh found under the FBX's stem (D97); trail shots of 20,522 to 20,530 pixels; the flipbook's 4,817, 36,221 and 70,065; the smear's morphs |
| world | the District level: a 505 × 505 landscape, 19 placements and their transforms as planned; **failed** the HLOD checks D105 added (below); re-run: both layers' 2 HLOD actors cover every placement and hold their meshes |
| pcg | all three graphs generated their planned meshes |
| gym | `gym.character` IoU at least 0.980, shares within 0.019 of Blender's; the strip's IoU 0.969 to 0.985 |
| lighting | `M_AgentPostOutline` 46 instructions; IoU at least 0.980 under every rig; toon_day's shares within 0.034, dusk's 0.20 to 0.35 and interior's within 0.048, recorded |
| gameplay | 26 of 26 plugin tests; 1469 ledges, 1119 vaults, 16 grapple points and 44 climbable walls read back; 12 of 12 queries and 6 sight traces as the file answers them |
| perf | Lyra: 3 LODs, 2 draw calls (limit 8), 8.0 MB of textures (limit 64), no Nanite; the kit wall: 2 draw calls (limit 4), 0.13 MB (limit 32); 710 pixel instructions against 400 and 300, recorded |
| polish | IoU 0.981 to 0.990; worn pixels 63 of Blender's 107 (front) and 211 of 251 (three-quarter); `MI_Hero` holds the polish's five values and `PolishMask` |

The district's markers differ from Phase E's 1706 ledges, 784 vaults and 18 grapple points. Task 176 closed the generated buildings, so sills and copings now have tops. Every marker the file holds reads back in Unreal, and the queries agree.

The VAT's IoU at frames 6 and 11 rose from Phase E's 0.9962 and 0.9973 to 1.0. The likeliest cause is Task 186's fixed emitter bounds, which stop Unreal culling the flag at its edges.

### What the run found and what changed

**cloth.lyra: the post-process blueprint's name.** The check expected `ABP_LyraCloth_Post`; Unreal made `ABP_Lyra_Post`.

- D121 (Task 185) moved the cloth case to `/Game/LyraCloth` by renaming the manifest, not the export: her files stayed `SK_Lyra*`.
- The plugin names the blueprint after the mesh, and Unreal names the mesh after its file.
- `roundtrip` built the name from the manifest's name, which the export always keeps equal to the files'.

`roundtrip` now expects `ABP_<the mesh file's stem, without SK_>_Post`, the plugin's rule (50c61b0d).

**world.world: the HLOD coverage checks.** D105 (Task 187) added two checks, written without Unreal: every placement's centre inside one of its layer's HLOD actors, and every HLOD actor loaded and holding a mesh. Their first run failed both layers. Probes in AgentCheck found two causes:

| Readback | What Unreal gave | Why |
|---|---|---|
| A placement's bounds | out to its cell's corner, e.g. (-12816, 12816, -16) | `get_actor_bounds` counts the editor-only billboard on the actor's root, at its origin, the cell's corner |
| HL_Instanced's HLOD actors | not loaded | the editor never loads an Instancing layer's spatially loaded HLOD actors (the layer's default editor loading behaviour) |

A placement's bounds now come from its instanced components. An HLOD actor the editor leaves unloaded is read from its package, which the read loads and never saves. Each HL_Instanced actor holds one instanced component with 4 lamps (20817bc5).

Setting the layer's editor loading behaviour in memory before the level opened was also tried. It hung the editor at `load_level`, most likely on a save prompt for the changed layer. Nothing was saved.

**The masters were not rebuilt again.** D124's docstrings changed `build_toon_master.py`, so its digest changed and the masters were due one rebuild. The run's last gym run, polish's, after gym and lighting, logged no rebuild.

## Toon shader variants

Every toon asset compiled the whole shading of `M_AgentToon`: 710 pixel instructions in Unreal, for a hero and for a plain wall. Now each optional part is behind a static switch, and an export turns on what its asset uses (`agent.toon.feature_flags`): the ILM, the ramp, the rim, the highlight, the hair's shadow and the polish, beside the face SDF's own switch. The highlight's UV channels are behind its switch too, so a prop interpolates one UV channel and not four. Each part is on by default, so an instance made by an older export shades as it did.

**This has not been run in Unreal yet.** What is measured here is the shading's own code, compiled alone by DXC, the compiler Unreal uses (not its copy: the one in PyPI's compushady 0.17.5; shader model 6.6, `-O3`) with each switch's constant in place: the SPIR-V instructions, which is what Unreal's count is on Vulkan, and DXIL's.

| Asset | Switches on | SPIR-V | DXIL | Texture reads |
| --- | --- | --- | --- | --- |
| Any, before (no face SDF) | | 152 | 248 | 5 |
| Any, before (face SDF) | | 191 | 327 | 6 |
| Plain building or prop, eyes, foliage | none (foliage: its alpha's) | 49 | 93 | 1 |
| Prop with an ILM | ILM | 68 | 127 | 2 |
| Polished building or prop | polish | 84 | 147 | 2 |
| Clothes, skin | ILM, ramp, rim | 102 | 175 | 2 |
| Hair | ILM, ramp, rim, highlight | 111 | 187 | 3 |
| Face | face SDF, ILM, ramp, hair shadow | 138 | 247 | 4 |
| Everything | all | 191 | 327 | 6 |

- With every switch on the counts are those of the shading before, so an older export pays no more.
- The polish is 35 SPIR-V instructions here. Unreal's own count went from 684 to 710 over the change that added it, so the two scales are close.
- **The switches alone will not meet the budgets.** About 150 of the 710 are the shading. The rest is Unreal's base pass, most of it the Substrate Toon BSDF, whose base colour and specular are black here: the toon colour is all emissive. A plain wall should come to about 600, against 300.
- `tools/agent/unreal/toon_variants.py` settles both in one run on a machine with Unreal. It reports each variant's instructions on `M_AgentToon`, and on `M_AgentToonUnlit`: the same shading on a Substrate Unlit BSDF. An unlit master (the outline's is 24 instructions) could bring every variant under its budget. It also writes no normals for the post-process outline's normal edges, ambient occlusion or Lumen to read. So no export uses it until it has been measured and looked at.

---

# Measured defects: the loop on pieces made here

The loop of Phase B fixed 11 % of its seeded defects. Since then it measures a part's surface and outline itself (`agent.evidence`), tries several repairs of a defect and keeps the one that measures best, and can rebuild a lumpy or melted part from the smooth sides it is made of (`refit_sides`, `recut_edges`). This is what it fixes now, on other assets than Phase B's.

**The two numbers do not compare.** Phase B's assets are not in the repository, so they could not be run again. These cases are pieces this toolkit makes: a wall, an inner corner, a roof edge, two arches and a spiral stair, cut to at most 60,000 faces, about as dense as a generated model. All but the stair have large flat or evenly curved sides, which is what the two new operators look for. An oak or a face has none. The rate on Phase B's 20 cases is not known.

There are 24 cases: each piece's part `base` (its lower 60 %) with each of `lumpy`, `melted_edges` and `proportion_drift`, at strength 1.0 and seed 0, and each piece once with nothing wrong. Each is one loop, at most 3 tries, as in Phase B, with the same measure of fixed: at most half of the render change left, and no Gate 1 check lost.

The critic was a fresh subagent each round, shown only the round's folder. `tools/agent/validate_gap6_loop.py` with `made` for the assets reproduces the numbers from the answers. The run was on 2026-12-24, at 030fabce.

```sh
$B $V made <out>    # B and V as in Phase B; the critic answers <out>/rounds/<NN> between runs
```

## The numbers

7 rounds, 96 critic answers, none refused, nothing spent.

| Defect | Cases | Named by the first critique | Fixed | With a regression |
|---|---|---|---|---|
| lumpy | 6 | 6 | 4 | 0 |
| melted_edges | 6 | 6 | 6 | 0 |
| proportion_drift | 6 | 6 | 6 | 0 |
| **overall** | 18 | 18 | **16 (89 %)** | 0 |
| nothing wrong | 6 | 0 | all 6 left as they were | 0 |

- **Not fixed:** the lumpy stair (c10, 53 % of the change left) and the lumpy roof edge (c17, 52 %). Both came close to the 50 % that counts, and the critic still named lumps at its last look.
- **Only just fixed:** the melted stair (c20, 48 % left) and the inner corner's proportions (c19, 42 %). The other 14 have 0 to 35 % left.
- **Nothing wrong:** five ended `clean`. The stair ended `inconclusive`: its faces lie 0.51 degrees off its sides, and a sound one's may lie 0.5.
- **Tries per part:** mean 2.17, at most 3. The loops ended 3 `clean`, 10 `done` (out of tries) and 5 `exhausted` (nothing left to try), so most fixed parts were not declared clean by the loop itself.
- **The pairs:** 39. 23 were kept, 9 lost to the before, 6 were ties and 1 was rolled back for a Gate 1 regression (`uv_overlap`).
- **Time:** the last run replayed all 24 cases in 750 s on 4 cores.

## What limits them

- The operators and limits were worked out on these same pieces with the same defects, and no others were held back to test on. Take the rate as what the loop does where a part has clear sides, not as what it does on any asset.
- The defects are seeded at full strength, and the critic named every one at its first look. Phase B's critic named 9 of 20.
- The critic is a language model standing in for the agent. In a pair it sees both orders in one sitting, so its two answers are not independent.
- `inconsistent_back` is left out: it routes to a paid regeneration. `plastic` still shows in no panel; `agent.evidence` measures it.

## What the run found

| Finding | What changed |
|---|---|
| The last try of six lumpy parts and a melted one, `recalc_weighted_normals` with `transfer_normal_cage`, lost all 7 times. Both shade the part smooth, and on a flat-shaded part they marked no edge sharp but those where it meets another, so its own hard edges went soft. | They now keep a flat-shaded part's own hard edges sharp (40 degrees and up). This came after the run: the numbers above are without it, and what it does to them was not measured. |
