# Gap list 6: the spec

Brandon's request of 2026-12-05, verbatim. The plan is [2026-12-05-gap-list-6-plan.md](2026-12-05-gap-list-6-plan.md); it checks the licence and price claims below against their sources (its "Verified facts" section) before relying on them.

---

New global constraints (on top of gap list 5's)

Models stay out of Blender. ML models (DINOv2, SigLIP 2, PickScore, Reward3D, the taste critic) run in a separate tools-side worker process with local weights. They never run inside Blender's Python or the agent package.

Licences first. No weights are downloaded before a licence-check step has passed and I've confirmed.

Paid generation stays outside the toolkit. Meshy and Tripo are called only at the MCP or agent level, never from toolkit code, and only within the ledger caps below.

Hard gates versus advice. Deterministic checks (mesh health, budgets, silhouette IoU) are hard gates. Learned scores only advise until the defect benchmark has calibrated them on my labels.

Polish operators are bounded. Every operator targets a part ID, has bounded parameters, and leaves the scene unchanged when it fails.

One job on the GPU at a time. The order is Blender edit or bake, then the Unreal render, then critic scoring, then the polish decision. Unreal and the critic never run together; this extends the "Unreal runs alone" rule.

Unreal sandbox rules still apply: own Zen on 8559, the AgentCheck project, ue.sandboxed(), and nothing written to ~/UE5.9-src. Headless lookdev runs add r.Streaming.PoolSize=2048.

Local services. They bind localhost on private ports, never 9876 or 9877. Labels and the spend ledger live in ~/BlenderAgent/labels/, never under ~/.config/blender/5.3.

Decisions already made

Base character.

The body is MPFB2 (CC0 exported assets). The head is a stylized CC0 head from Blender Human Base Meshes (v1.4.1), joined to that body.

We own the locked topology, the face normal cage and the 50–100 shape keys.

VRoid and MetaHuman are out.

The plan verifies each licence claim (the MPFB2 asset/code split, the Human Base Meshes CC0 terms and version).

Joining the two at the neck (matching edge loops, weights and normals) is its own task. Alternatively, rule on using a single base for both.

Models, each on the render passes that suit it.

DINOv2 base or large (Apache 2.0): structure and style bible, on clay and silhouette.

SigLIP 2 base or so400m (Apache 2.0): meaning match, on lookdev only.

PickScore_v1 (MIT): aesthetics, on lookdev only.

Reward3D: multi-view consistency on the turntable, as an offline internal gate. Check its weight-card terms first.

Gate 4: our own small MLP or pairwise ranker on frozen DINOv2 and SigLIP 2 features.

No DINOv3.

None of these models is trusted on toon renders until the defect benchmark has checked it.

Memory and GPU.

The critic worker gets at most 6–8 GB of RAM, and 16–24 GB of the 60 GB stays free.

Detect the VRAM. With 32 GB or more, the models stay loaded during scoring and unload after 30 s idle. With 16 GB, a short-lived worker loads, scores and evicts per asset, exiting between assets, under 4 GB of VRAM.

Labelling.

A localhost triage web app (FastAPI, SQLite, one HTML page) shows the diagnostic sheets in a grid.

Hotkeys: 1 Accept, 2 Needs Polish, 3 Reject. Defect tags: S silhouette, P proportions, T topology, M material, F face or normals.

Two N-panel buttons, "Approve & Export to UE5" and "Reject + Log Defect", write to the same database.

Bootstrap with 80–120 labelled assets. After that, 5 minutes a day of triage: borderline items, loops that hit their iteration cap, and a 5% random audit.

Implicit labels (promoted counts as Accept, regenerated as Reject, an accepted polish step as a pairwise win) are weighted below explicit ones.

FiftyOne is optional, for a weekly look at embedding drift.

Paid generation.

Only for base generation, or for regenerating an isolated part after the local polish operators fail.

Never for UV, remeshing, retexturing or rigging; those run locally.

Caps:

Tier 3 (filler props): 1 generation, no paid retries.

Tier 2 (modular and midground): at most 2 generations.

Tier 1 (hero parts): at most 3 part-level calls per hero.

Within a single polish loop: at most 1 paid regeneration.

Global: $5 a day (about 250 Meshy credits) and $50 a month.

When a cap trips:

Tier 3: the local generator or the triage queue.

Tier 2: freeze the best seed and finish with local polish.

Tier 1: the manual review queue.

The global breaker blocks all calls until I unlock it from the command line.

Enforcement is a PreToolUse hook on mcp__meshy__* and mcp__tripo__* that checks a SQLite ledger. The agent cannot raise or bypass it.

Before any call, a hash check against the local cache and a framing/alpha check on the input image.

I give standing authorization for spend within these caps; record it durably (memory or CLAUDE.md) so you don't stop to ask per call.

Verify current prices, and whether either service has a masked part-edit call. If not, part regeneration means image-to-3D from a cropped reference, followed by the integration work in G61.

Phase A: art-QA gates (measure before polishing)

G47 Part IDs and segmentation. Every generator stamps semantic part IDs (head, hair_bangs, pauldron_L, trim_gold) as an attribute and as vertex groups. Auto-segmentation for imported assets. Everything later depends on this.

G48 Gate 1, deterministic checks. A gate per asset tier, built on mesh health: manifold geometry, normals, non-uniform scale, UV overlap and texel-density spread; real-world size checks, such as door clearance against character height; triangle budgets per tier; silhouette IoU against concept views. Line the cameras up with the concept first. Thresholds are per view and per region (body separate from hair), calibrated from accepted assets, not a flat 0.95.

G49 Gate 2a, diagnostic contact sheet. Extend agent_snapshot with: pure silhouette and wireframe passes, alongside clay/MatCap and the UV checker; a 6–8 angle turntable preset; a part-ID colour overlay with numbered tags, so a critic can name exact regions.

G50 Gate 2b, Unreal lookdev gym. Grow the round-trip render into a turntable under the real toon materials and lighting, plus an animated contact strip. Compare Blender with Unreal per view.

G51 Gate 2c, encoder scoring. The worker process from the decisions, after a licence check. Style-bible distance against 15–30 gold-standard renders. Per-view scores, judged on the worst view. These flag; they don't reject until calibrated.

G52 Gate 3, vision-model critic harness. Yes/no rubric questions tied to specific views, such as melted hard edges on clay, or whether the back detail matches the front. Pairwise A/B tournaments, run in both orders to cancel position bias. The critique format is fixed JSON: {"part", "defect", "severity"}.

G53 Gate 4, taste critic and labelling. The triage app, the N-panel buttons, the label store, and the probe or ranker trainer. Defect benchmark: a fixed set of deliberately broken assets (lumpy, melted edges, proportion drift, inconsistent back, plastic surfaces). It measures each gate's catch rate and false-reject rate, and calibrates the thresholds.

Phase B: polish operators and the refinement loop

G54 Geometry polish operators. 15–25 bounded, part-targeted operators, including: adjust_proportion_lattice and part transforms; smooth_lumps and sharpen_creases (curvature and face-angle masks); bevel_hard_edges; transfer_normal_cage and recalc_weighted_normals; clean_part_topology: weld seams, fill holes, fix normals, place seams on hidden or sharp edges, and bake curvature, cavity and AO masks.

G55 Material polish operators. Edge wear from curvature, shadow tint from AO, roughness breakup and top-down value gradients. Each works on both Blender materials and Unreal material-instance parameters.

G56 Defect router. A fixed table from each defect type to the operators that fix it: proportion or silhouette drift → lattice and part transforms; lumpy shading → normals and creases; plastic surface → material layers; melted sub-part → regeneration (G61).

G57 Refinement loop. Checkpoint, then render part close-ups: clay, wireframe, Unreal lookdev and the ID overlay. Get a one-flaw JSON critique, then apply 1–2 operators. Re-render. Keep the change only if no hard gate regresses and it wins the two-way pairwise judgement; otherwise roll back and try another operator. Stop after 3–5 tries per part. Log every step; accepted steps become implicit labels.

Phase C: parametric hero core

G58 Base character. The MPFB2 body joined to the CC0 stylized head (decision 1). Clean face loops, joints that deform well, the shading-normal cage solved up front. The licence check.

G59 Shape-key library. 50–100 authored keys (eye tilt, brow ridge, cheek fullness, jaw taper, nose profile, build ratios), with ranges and symmetry. A slider API.

G60 Concept fit. Fit the sliders to a concept sheet using silhouette and feature-region IoU plus pairwise judging; anime landmark detection is unreliable. Then fit hair, outfits and accessories around the base with the existing generators, and polish them with Phase B.

G61 Part regeneration. Paid, ledger-capped part replacement (decision 5). Integration: retopology, texture re-projection, texel-density match and seam blending.

Phase D: engine-side assembly (Unreal 5.9)

G62 Performance budgets. Measure per tier in Unreal headless, with a report like style.check's: draw calls and triangles per LOD; shader instruction counts and texture memory; Nanite and HLOD use.

G63 Physics bodies. A C++ plugin function builds the PhysicsAsset from our ragdoll JSON; 5.9's Python can't shape physics bodies. The round-trip then checks bodies exactly.

G64 Cloth and hair. Chaos Cloth assets from our cloth masks, and hair or spring setups beyond the AnimNode.

G65 Animation pipeline. IK Rig and Retargeter, and Control Rig for exported skeletons. An Anim Blueprint with a locomotion state machine. A motion-matching database from exported clips.

G66 Effects. Niagara systems built from our VAT, flipbook and smear exports.

G67 World assembly. Landscape from terrain, World Partition and HLOD layers. PCG graphs that consume the layout, scatter and gameplay exports.

G68 Lighting and look. Toon lighting rigs, post-process outlines and exposure presets, checked in the G50 gym.

G69 Gameplay wiring. Blueprint or Gameplay Ability System stubs that read the ledge, vault, grapple and vehicle data.

Phase E: range and debt

G70 Generator range. More facade styles, organic road networks, and anti-aliasing in the TOON view.

G71 Deferred minors. Gap list 5's deferred minors, in bulk.

Order and validation

Order: A, then B, then C, then D, then E. Measurement comes first, because polish without a trustworthy score chases noise. Phases A and B should get environments, buildings and hard-surface gear close to autonomous; Phase C is what hero characters need. Phase D may run alongside B or C if the plan says so.

Validation per phase: ResonantHorizon assets, on scratch copies only. The Phase C district, and the defect benchmark. Report catch rate and false-reject rate per gate, the share of seeded defects the loop fixes without regressions, and credits spent against the caps.
