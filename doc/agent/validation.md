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
