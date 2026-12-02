# Validation on a real character

The unit tests use small, purpose-built meshes. This page records what happened when the
toolkit ran over a shipped game character, what that run found wrong, and what it still finds
wrong. All numbers come from `tools/agent/validate_hero.py` on 2026-12-02, at commit 0bb17d98.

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
~/BlenderAgent/install/blender-5.3-agent/blender -b --factory-startup \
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
~/BlenderAgent/install/blender-5.3-agent/blender -b --factory-startup \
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
