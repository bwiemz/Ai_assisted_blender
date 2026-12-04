# BlenderAgent: Blender 5.3 for agent-made game assets

BlenderAgent is a source build of Blender 5.3.0, installed apart from the stock 5.3. It is for
building anime game characters headlessly over MCP, and for checking them by measurement:
modelling, retopology, rigging, skinning, spring bones, texturing and UVs. The second gap list
added the rest of a game's assets: garments, procedural textures, terrain and foliage, VFX,
motion capture, engine export, USD, and meshes and scenes too big for Edit mode. The third
brought tools from Maya, 3ds Max and ZBrush. The fourth made the build easier for an agent to
drive, and added meshes from image-to-3D services, anime hair, animation from intent, lip sync
and shape builders.

It adds the three parts below, and the stock install is untouched. Outside those parts, Blender
itself changes in only two places:

- The version string ends in `Agent`.
- The bundled QuadriFlow takes optional guide and density inputs. Blender's own remesh leaves
  them unset, so it behaves as before.

| Part | Where | What |
|---|---|---|
| `_agent` | `source/blender/python/agent/` | A native module compiled into the binary for the heavy work: mesh health, CPU raster views, memfile checkpoints, a headless sculpt kernel, guided QuadriFlow, UV rasterizing and distance transforms, voxel skinning, mesh-map ray baking, an XPBD cloth and soft-body solver, 2D texture kernels, erosion and flow kernels, dense-mesh region editing |
| `agent` | `scripts/modules/agent/` | A Python package of workflows built on `_agent` and bpy |
| MCP | `scripts/addons_core/agent_bridge/`, `tools/agent/mcp_server/` | A fork of Blender Lab's MCP bridge add-on and server, on port **9877**, with `agent_*` tools and rollback around code execution |

## What the toolkit covers

Call `agent.docs()` for the overview, `agent.docs("skin")` for one module's functions, and
`agent.docs("skin.bind")` for one function. Over MCP, the same text comes from
`agent_api_reference`, `get_python_api_docs("agent.skin.bind")` and `search_api_docs`.

| Module | Covers |
|---|---|
| `health` | Topology, poles, self-intersections, UV overlaps and flips, texel density |
| `snapshot` | Multi-view sheets: clay, normals, attributes, UV checker, islands, depth, wireframe (skipped where edges are under 4 px on screen); labelled QA sheets of poses, expressions and before/after |
| `schema` | Live node and RNA schema reflection, and a validated node-tree builder |
| `checkpoint` | In-memory checkpoints, rollback transactions, and what changed since a checkpoint |
| `sculpt` | Headless sculpt strokes along world-space paths, sculpt layers as shape keys, VDM brushes (bake, stamp, use by hand), and a kept index that makes strokes on 2M+-face meshes cheap |
| `retopo` | Guided quad remesh (loop guides, density), an anime head template, and template fitting |
| `normals` | Stylized custom normals from proxies, and outline normals baked into colours or UVs |
| `face_sdf` | Face shadow SDF threshold maps |
| `rig` | UE5-mannequin rig builder, ARKit-52 face shapes, RBF correctives, secondary chains, spring bones with capsules, VRMC_springBone and UE export, and a preview simulation |
| `skin` | Geodesic voxel binding, weight checks, and range-of-motion deformation checks |
| `texture` | Mesh maps (AO, curvature, thickness, position, normals), layer stacks, one-call multi-channel bakes, channel packing, engine texture sets, trim-sheet kits, and bake groups with quick previews and a cage view |
| `uv` | Islands, texel density, straightening, packing, distortion, trim-sheet alignment, seams cut automatically to a stretch target, and a one-call unwrap at a texel density |
| `garment` | 2D pattern garments: panels and seams, templates, arranging round a body, draping with fabric presets, welding, and binding to the body's skeleton |
| `texgraph` | Tiling texture graphs (Substance-style) evaluated to PBR maps, materials, and packages with MaterialX and engine texture sets |
| `terrain` | Heightfields, hydraulic and thermal erosion, masks, engine heightmaps, terrain meshes and Poisson-disc scattering |
| `foliage` | Trees and plants grown from rules, bark and junctions, leaf cards, LOD chains down to billboards, and wind data |
| `wrangle` | VEX-style attribute snippets compiled to Geometry Nodes modifiers |
| `pdg` | Batch task graphs run in parallel background Blenders, cached by content |
| `sim` | Cloth, soft bodies, grains and strands cached per frame, and headless Mantaflow and Bullet bakes |
| `vfx` | Vertex animation textures (VAT) and flipbook sprite sheets |
| `mocap` | Characterisation, retargeting (BVH included), cleanup, take splicing, and physical checks on motion |
| `export` | Pre-flight checks and fixes, LODs, collision and sockets, and FBX/glTF exports for Unreal, Unity and Godot, verified by reading them back |
| `usd` | Layered USD component assets, variants, override layers, composition checks, and Hydra Storm look-dev renders |
| `dense` | Region edits on dense meshes without Edit mode, and masked bulk operations driven by expressions |
| `scene_scale` | Scene audits, shared meshes and collection instances, a reversible display budget, and frozen rigs |
| `anim_layers` | Maya-style animation layers on NLA tracks: additive and override layers, weights, bone masks, keying, evaluating, merging and extracting |
| `modstack` | A 3ds Max-style edit stack: tagged edits as Geometry Nodes modifiers, instanced across objects, reordered, toggled and collapsed |
| `hardsurface` | Max-style chamfers by angle, sharp, seam or selection, mid-poly setups with weighted normals, and shading reports |
| `insert` | Insert-mesh parts placed on a surface or along a curve: joined with a face set of their own, kept as a separate object, or unioned |
| `job` | Progress, outputs and loading for long jobs (`agent_job_*` tools) |
| `script` | Scripts run with `blender --background --python`: typed `--options`, a clean start, selection, and one result line the MCP server reads |
| `image` | Images as numpy arrays with the row order always stated (`origin`): PNG read and write, image data-blocks, text drawn headless, labelled contact sheets |
| `reference` | Concept turnarounds: split a sheet into its views, render the model's silhouettes, and score the match per view (IoU, proportions, width per height band) with a red/cyan overlay |
| `ingest` | Meshes from image-to-3D services (Meshy, Tripo): imported as one object, cleaned, stood upright at a known height, mirrored to symmetry, split into parts by colour, retopologized with their colour baked across, painted-in lighting taken out, and on to rigging and skinning in one call |
| `hair` | Anime hair from guide curves: ribbons or clumps with the attributes a toon shader and a hair rig read, a check against the head, and a bone chain per strand |
| `motion` | Keyframe animation from intent: pose assets (blended, mirrored), blocking with eases, anticipation, overshoot and holds, walk and run cycles and ready-made actions for any humanoid rig, and follow-through on spring bones |
| `lipsync` | Words to phonemes (no network), viseme tracks from a text-to-speech timing alignment or straight from a WAV file, keyed onto ARKit or viseme shape keys with the sound, and the inside of the mouth |
| `shapes` | Lofts, sweeps, lathes and tubes, and arches, roofs, stairs and railings, as clean quads with UVs, seams and sharp edges laid as they are built; `rebuild` makes one again with new arguments |

The conventions:

- Distances are world-space metres unless a docstring says "object space".
- Images are row-major, with the bottom row first.
- UVs are Blender UVs (v = 0 at the bottom).
- A function that returns a dict declares its keys, and `agent.docs` lists them. Reading a key
  that is not there raises a `KeyError` that lists the keys there are and the nearest one.
  With `AGENT_CHECK_RESULTS=1` (the test runner sets it), every call is checked against its
  declaration.

The MCP server adds these tools to the stock set:

- `agent_mesh_health`
- `agent_snapshot` (returns a PNG)
- `agent_qa_sheet` (a labelled PNG of every range-of-motion pose, or of each shape key, and its panel list)
- `agent_reference_match` (the model's silhouettes against a concept turnaround sheet: an overlay PNG and per-view scores)
- `agent_node_schema`, `agent_rna_schema` and `agent_build_node_tree`
- `agent_checkpoint`
- `agent_api_reference`
- `agent_bridge`: whether a bridge answers and who started it; start a headless one (on a
  .blend file if given) or stop the one the server started
- `agent_job_start`, `agent_job_status`, `agent_job_result` and `agent_job_cancel`: long jobs
  (see below)

`execute_blender_code` also takes `checkpoint`. A failed run then rolls the file back to how it
was before the run. Its response lists the operators that did not finish, or that made reports
(`operators`, and `operators_total` for all that ran). It also warns about each one that was
cancelled without a reason, which usually means the wrong mode, active object or selection.

The bridge runs any code it is sent, so it is locked down in two ways:

- It listens on this machine only: localhost, 127.0.0.1 or ::1.
- It runs only requests that carry a token. Each start writes a fresh token to
  `$XDG_RUNTIME_DIR/blender-agent-bridge-<port>.token`, which only you can read. The MCP server
  reads the token from there, and a process that cannot read your files is refused.

## Where it lives

| What | Path |
|---|---|
| Source (worktree) | `~/BlenderAgent/blender/.claude/worktrees/agent`, branch `feat/agent-toolkit`, based on tag `v5.3.0` |
| Build | `~/BlenderAgent/build` |
| Install | `~/BlenderAgent/install/blender-5.3-agent` (`blender --version` reads `Blender 5.3.0 Agent`) |
| Config | `~/BlenderAgent/install/blender-5.3-agent/portable/`. The stock 5.3's `~/.config/blender/5.3` is never read. |
| Launcher | `~/.local/bin/blender-agent` |
| MCP server | `~/BlenderAgent/install/mcp_server`. Its command is `.venv/bin/blender-agent-mcp`. |

The two builds run side by side:

| | Stock | BlenderAgent |
|---|---|---|
| Launcher | `blender` | `blender-agent` |
| Config | `~/.config/blender/5.3` | `portable/` |
| MCP bridge port | 9876 | 9877 |
| MCP entry | `blender` | `blender-agent` |

The Agent MCP Bridge add-on is enabled in the portable config and starts when the GUI starts.
When no bridge answers, the MCP server's first live call starts a headless one itself:
`blender-agent --background --online-mode --command agent_bridge --port <port>`. The first
response after that carries a `notice` saying so. That bridge has no window, so the screenshot
tools refuse and point to `agent_snapshot`. It belongs to the server, which stops it on exit,
and it also ends if the server is killed. A bridge somebody else started (a window, or one
started by hand) is used as it is and never stopped by the server. `BLENDER_AGENT_AUTOSTART=0`
turns this off; the error then lists the ways to start a bridge. The server reads these too:

| Variable | Default | What |
|---|---|---|
| `BLENDER_MCP_HOST`, `BLENDER_MCP_PORT` | `localhost`, `9877` | The bridge it talks to and starts |
| `BLENDER_PATH` | `blender-agent` | The Blender it starts for a bridge, a job or a `*_for_cli` tool |
| `BLENDER_AGENT_AUTOSTART` | on | `0` never starts a bridge |
| `BLENDER_AGENT_JOBS_DIR` | `$XDG_CACHE_HOME/blender-agent/jobs` | Where jobs keep their folders |
| `BLENDER_AGENT_MAX_JOBS` | `2` | Jobs run at once |

Work that takes minutes runs as a job, in its own `blender-agent --background`, so the live
session stays free. `agent_job_start` takes the same code as `execute_blender_code` (it sets
`result`) and starts it on a `blend_file`, on a copy of the live file, or on an empty file.
In the job, `agent.job.progress(fraction, message)` reports progress and
`agent.job.save(objects)` writes objects to `out_<n>.blend`; `agent.job.load(path)` appends them
to the live file. Each job has a folder under `$XDG_CACHE_HOME/blender-agent/jobs/` (or
`BLENDER_AGENT_JOBS_DIR`) holding `code.py`, `log.txt` and `result.json`; the copy of the live
file is deleted when the job ends, and the last 20 finished jobs are kept. At most
`BLENDER_AGENT_MAX_JOBS` (2) run at once and the rest wait in order; jobs end with the server.

## The second gap list

All ten gaps are closed. The plan is [2026-12-02-gap-list-2-plan.md](2026-12-02-gap-list-2-plan.md).

| Gap | Module |
|---|---|
| G1 Pattern garments | `garment` |
| G2 Tiling texture graphs | `texgraph` |
| G3 Interactive baking | `texture` (bake groups, previews, cage view) |
| G4 Terrain and erosion | `terrain` |
| G5 Foliage and wind | `foliage` |
| G6 VFX, wrangles, batch graphs | `wrangle`, `pdg`, `sim`, `vfx` |
| G7 Mocap | `mocap` |
| G8 Game export hub | `export` |
| G9 USD | `usd` |
| G10 Dense meshes and massive scenes | `dense`, `scene_scale` |

[validation.md](validation.md) has the measurements: the dense-mesh and big-scene ceilings
before and after G10, and the second-gap steps run on a shipped character.

## The third gap list

All five gaps are built. G15 still misses some targets at 50–100M faces; they are listed under
known limits. The plan is [2026-12-02-gap-list-3-plan.md](2026-12-02-gap-list-3-plan.md).

| Gap | Module |
|---|---|
| G11 Animation layers (Maya) | `anim_layers` |
| G12 Non-destructive edit stack with instanced modifiers (3ds Max) | `modstack` |
| G13 Chamfer and weighted normals (3ds Max) | `hardsurface` |
| G14 VDM and insert-mesh brushes (ZBrush) | `sculpt` (VDM), `insert` |
| G15 Sculpting at 50–100M faces (ZBrush) | `sculpt`, `dense`, `health`, `snapshot`, `checkpoint`, and Blender's Vulkan and draw code |

[validation.md](validation.md) has G15's measurements: the agent's steps and sculpt mode by hand
at 25, 50 and 100M faces, baseline beside final, and the third-gap steps run on shipped assets.
The `.blend` files these modules make open in stock 5.3. They use only 5.3's own nodes,
modifiers and NLA. Only the `agent` helpers are custom.

## The fourth gap list

All nine gaps are built. They came from how this build is used on a game project: the notes of
the agent working there, and the Blender scripts it had written by hand for what the toolkit
lacked. The plan is [2026-12-03-gap-list-4-plan.md](2026-12-03-gap-list-4-plan.md), and the
decisions made while building it, with what each costs if wrong, are in
[2026-12-03-gap-list-4-decisions.md](2026-12-03-gap-list-4-decisions.md).

| Gap | Where |
|---|---|
| G16 The MCP server and bridge: a headless bridge on demand, operator results, what changed since a checkpoint, long jobs | MCP server (`agent_bridge`, `agent_job_*`), `checkpoint.diff`, `job` |
| G17 Results an agent cannot misread: declared result keys, a script harness, images with their row order stated | every dict-returning function, `script`, `image` |
| G18 Seeing the work: snapshot wire by density, labelled QA sheets, matching the concept turnaround | `snapshot`, `reference`, `agent_qa_sheet`, `agent_reference_match` |
| G19 Automatic UV seams | `uv.auto_seams`, `uv.unwrap` |
| G20 Image-to-3D meshes (Meshy, Tripo) | `ingest` |
| G21 Anime hair | `hair` |
| G22 Keyframe animation from intent | `motion` |
| G23 Lip sync | `lipsync` |
| G24 Shape builders | `shapes` |

[validation.md](validation.md) has the fourth-gap steps run on that project's generated
characters and props, and its hand-written builders beside `shapes`.

## Building, testing, installing

```sh
cd ~/BlenderAgent/blender/.claude/worktrees/agent
tools/agent/build.sh        # configure on the first run, then Ninja
tools/agent/install.sh      # install, portable config, MCP server copy, API reference
tools/agent/run_tests.sh    # every tests/python/agent/test_*.py; or give one name
tools/agent/typecheck.sh    # basedpyright over the package, tools and MCP server
~/BlenderAgent/install/mcp_server/.venv/bin/python tools/agent/mcp_smoke.py   # end to end over MCP
```

The tests use the worktree's `scripts/modules`, so a Python change needs no reinstall. A C++
change needs `build.sh`, then `install.sh`. `mcp_smoke.py` and the tests bind private ports,
never 9876 or 9877.

`tools/agent/validate_hero.py` runs every stage over a real character. See
[validation.md](validation.md) for what it found on one.

## Switching to BlenderAgent

Until you switch, nothing changes for the stock setup. Switching takes two steps. Each one can be
undone on its own.

1. **The `blender` command.** Point it at this build:
   `ln -sfn ~/BlenderAgent/install/blender-5.3-agent/blender ~/.local/bin/blender`.
   To undo, point the link back at
   `~/Downloads/blender-5.3.0-linux-x64/blender-5.3.0-linux-x64/blender`. You can also skip this
   step and use `blender-agent`.
2. **MCP.** The `blender-agent` entry is registered beside `blender`, at user scope. Open
   BlenderAgent, so its bridge listens on 9877, and use the `blender-agent` tools. To make it
   the only Blender MCP, remove the stock entry (`claude mcp remove blender -s user`). To undo,
   add it back with its old command,
   `~/.config/Claude/Claude Extensions/ant.dir.gh.blender.blender-mcp/.venv/bin/blender-mcp`.

Preferences, add-ons and recent files are not shared: the portable config starts from the
build's defaults. To bring the stock settings across, copy `userpref.blend` from
`~/.config/blender/5.3/config/` into `portable/config/`, then run `install.sh` again. It
reapplies the agent settings (online access, Python auto-exec, the bridge) over the copied file.
Add-ons and extensions installed into the stock config do not come across with it.

## Known limits

- **Guided retopology** does not match ZRemesher. It is QuadriFlow with loop guides and a
  density map: good quads, but edge flow follows the guides you give it.
- **The layer stack is built from node groups.** Blender's Texture Layer System is unreleased.
  Stacks survive copies and renames, but painting happens in images that the stack references.
- **Auto-bind** is a first pass, as measured on a shipped character (see [validation.md](validation.md)):
  - The 99th-percentile stretch is 1.5–1.8 on the big joints. Artist weights reach 1.0–1.24.
  - Skirts between the legs tear on hip flex and squat.
- **Texel density under non-uniform scale differs between two modules.** `health` divides by
  the object's average scale. `uv.texel_density` applies the full world matrix per face.
- **Per-texel bakes over stacked or mirrored UVs** need an ownership rule. The face SDF has one;
  mesh maps do not yet.
- **The spring preview simulation** steps in Python: 129 chains over 60 frames take about 16 s.
  The exported springs are evaluated by the engine at run time and do not depend on this preview.
- **Garments** drape by XPBD with self-collision, as a settle rather than a cloth animation; for
  motion, `sim` runs the same solver per frame. On Lyra (see [validation.md](validation.md)):
  - A skirt copies the body's weights, so it stretches between the legs as the body's own skirt
    does: the 99th-percentile stretch is 6.2 on hip_flex_90 and 6.7 on squat.
  - Panels are arranged round the body, not round clothing modelled into the body mesh. Where
    that clothing stands off the body (Lyra's dress has a back panel), the new garment ends up
    inside it: 112 vertices, up to 9.0 cm deep.
  - The drape is sensitive to its input: rest-pose noise of 1e-8 in the bones' rotations moved
    that count from 77 to 112. Compare drapes by region and depth, not by exact counts.
- **Wrangles** are a subset of VEX: no loops, since a wrangle already runs once per element.
- **Sizes are capped**: terrain generation at 8192 cells a side, VAT textures at 16,777,216
  texels, flipbook sheets at 8192 pixels a side.
- **Engine export** writes per-level LOD files for Unreal and Godot, because Blender's FBX
  exporter has no LodGroup. The Unreal import script is generated and compiled here, but has not
  been run inside Unreal.
- **USD override layers** express edits and removed connections. Removed prims and schemas are
  not expressed. A skinned outfit in a variant must be parented under its armature, as
  `skin.bind` and `garment.bind_to_avatar` leave it; otherwise the export refuses it.
- **Bone tails are not trusted by retargeting, but are still used by the mocap physics.**
  Retargeting aims bones at the next joint, because an FBX read without automatic bone
  orientation points tails along fixed axes. The centre of mass and the balance footprint still
  end the hands, the head and the toes at their tails, and contact detection takes a foot's or
  toe's lowest end. On such a rig these estimates are off.
- **Dense-mesh edits** refuse meshes with shape keys where positions change, and `dense.select`
  reads only point-domain attributes.
- **Animation layers are NLA tracks**, because a 5.3 Action has one layer. Engine exports refuse
  a rig with unmerged layers ("merge first"). Keying, merging and extracting refuse bones in
  axis-angle rotation, NLA tracks the module does not manage, and NLA tweak mode; `evaluate`
  reads an axis-angle bone as (angle, x, y, z).
- **A `modstack` BEVEL leaves flat edges alone** (faces meeting at under 0.5°). Bevelling them
  adds faces and no shape, except where several meet: that vertex rises by about 0.2 × the width
  (as with the Bevel modifier), a tent on a triangulated panel. A BEVEL whose selection holds
  only flat edges warns. To add topology across a flat face, INSET it.
- **Chamfers pick edges** by angle, sharp, seam or a `modstack` selection, because the Bevel modifier
  reads only an angle, a vertex group or a float edge attribute. An angle chamfer at 30° leaves a
  20° crease alone.
- **VDM brushes** use 5.3's own VDM support: an image texture in `AREA_PLANE` mapping on a Draw
  brush. A stamp that needs `densify` adds its vertices before it moves any, so a stamp that then
  fails leaves the added density behind. On a mesh of 2M faces (`DENSE_FACES`) or more a stamp
  densifies only when asked (`densify=True`): densify reads every edge and splits through bmesh
  over the whole mesh.
- **Sculpting at 50–100M faces** works by hand and through the agent. Some targets are still
  missed (see [validation.md](validation.md)):
  - **Frame time in sculpt mode.** A dab takes about 50 ms at 50M and 90 ms at 100M (target
    33 ms). Orbiting at 100M draws about 12 frames a second (target 20). Drawing costs per leaf
    of sculpt mode's tree, and the leaf size is a compile-time constant (2,500 faces).
  - **Undo memory per dab** grows with the mesh: about 44 MB at 100M (target 17 MB).
  - **`health.report` at 100M** takes about 17 s (target 10 s).
  - **100M needs** about 27 GB of free RAM and a 32 GB GPU with resizable BAR. Without resizable
    BAR, every buffer is uploaded through a staging copy and 100M may not fit.
  - **Spatial order** is runtime data. A .blend saved and reopened loses it, and so does any
    topology edit other than `make_dense`, `sculpt.remesh` and `dense.merge_region`. Sculpt mode
    then builds its tree more slowly: about 0.6 s more at 25M.
- **The display budget** changes only the viewport. **Frozen rigs** hold a baked mesh until
  `thaw_rigs`: a render in between shows the frozen pose, and the engine and USD exports refuse
  frozen objects, whose skin would deform the baked pose again.
- **Generated meshes (`ingest`)** are cleaned, oriented and textured by rule, not by a model:
  - `normalize` finds directions by heuristics: up is the longest axis (or one near it, as a
    T-pose's arm span), the bottom is the end whose lowest slice splits into two feet, and
    forward is where the toes reach. A character without two feet at the bottom (a robe to the
    ground, a seated pose) or a prop whose up is not +Z gets a low `confidence` and a warning
    naming the axis to pass.
  - `delight` fits one smooth lighting (second-order spherical harmonics and an ambient-occlusion
    term) and a constant per segment. Hard painted shadows and coloured light stay in the albedo.
    On the validated assets the fit explained 0.31–0.47 of the brightness variation.
  - The rig is refused when long hair, a cape or a coat hangs beside the arms. Both validated
    characters were refused: Lyra's hair beside her left arm was taken for it, and Kaelen's
    one-shoulder cape widened his chest past where his arms join. The error says to give
    `markers_from_mesh` the body mesh alone: delete the hair or cape from a copy to place the
    markers.
- **Automatic seams** judge each candidate cut by unwrapping it, so they take minutes on dense
  meshes: 2–3 minutes on a retopology of 10–12k quads, most of an ingest. Run them as a job.
  On generated assets the layout uses 0.17–0.31 of the texture, and a dressed character's thin
  cloth and hair can still overlap (16–21 % of Kaelen's and Lyra's faces when the seam search
  ends; the result warns).
- **Matching a concept** compares silhouettes. A concept drawn on a gradient background with a
  floor shadow counts the shadow as figure: on both validated concepts the bottom bands came out
  worst. Front and back views are compared as drawn, never mirrored, so a model whose left and
  right are swapped shows only as a lower `iou`.
- **Lip sync from audio** has no transcript, so it tells apart only rest, five vowels, hisses
  and lip closures. A track from timed text (`track_from_alignment`) is much closer. Words become
  phonemes by rules and about 330 exceptions, with no dictionary: about 9 words in 10 of
  ordinary dialogue and 8 in 10 uncommon words come out right.
- **Walk and run cycles** ride the hips as high as the legs reach, so the walk bobs about
  0.09 × the leg length: bouncier than a motion-captured walk.
- **Roofs** go on rectangles (GABLE, HIP) and regular polygons (HIP, PAGODA) only; an L-shaped or
  irregular footprint is refused. SPIRAL stairs are wedges one riser thick, held up only by
  their stringers.
- **Lofts, sweeps and lathes** lay their UVs in straight strips. A texture's grain runs
  straight, but where sections differ in size its density does not hold: on a vase whose neck
  is 0.4 of its belly's width, the checker comes out about 1.5 times finer on the neck. An open
  sheet faces the way its input order turns it (see `loft` and `sweep`).
