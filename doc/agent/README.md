# BlenderAgent: Blender 5.4 for agent-made game assets

**New here?** [First steps](guide.md) shows the panels with pictures, from a first building to a finished scene. This page is
the reference.

BlenderAgent is a source build of Blender 5.4 alpha, installed apart from the stock Blender. It is for
building anime game characters headlessly over MCP, and for checking them by measurement:
modelling, retopology, rigging, skinning, spring bones, texturing and UVs. The second gap list
added the rest of a game's assets: garments, procedural textures, terrain and foliage, VFX,
motion capture, engine export, USD, and meshes and scenes too big for Edit mode. The third
brought tools from Maya, 3ds Max and ZBrush. The fourth made the build easier for an agent to
drive, and added meshes from image-to-3D services, anime hair, animation from intent, lip sync
and shape builders. The fifth took anime characters and places into Unreal with their toon look.
The sixth added gates that judge an asset's art, polish that fixes one part at a time, a hero
character shaped from one base, and the assembly of the exports inside Unreal.

It adds the three parts below, and the stock install is untouched. Outside those parts, Blender
itself changes in only three places:

- The version string ends in `Agent`.
- The bundled QuadriFlow takes optional guide and density inputs. Blender's own remesh leaves
  them unset, so it behaves as before.
- The Minimum Stretch unwrap (SLIM) fits its charts to each other side by side on all cores.
  Each chart comes out as it did.

| Part | Where | What |
|---|---|---|
| `_agent` | `source/blender/python/agent/` | A native module compiled into the binary for the heavy work: mesh health, CPU raster views, memfile checkpoints, a headless sculpt kernel, guided QuadriFlow, UV rasterizing and distance transforms, voxel skinning, mesh-map ray baking, an XPBD cloth and soft-body solver, spring bones, searches over a mesh's edges, trial unwraps side by side, 2D texture kernels, erosion and flow kernels, dense-mesh region editing |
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
| `render` | Renders with the real materials: the GPU found and used when there is one, three qualities (adaptive sampling and denoising), beauty sheets of an asset under studio lights, stills, and frame ranges that resume where they stopped |
| `contact` | How objects sit against each other, measured on their surfaces: what floats, sinks into or almost touches what, faces that flicker (z-fighting), copies left in one place; and setting objects down on what is under them |
| `memory` | Where a file's memory goes, copies of images, materials and meshes merged, unused data and reloadable pixels let go, and textures shrunk |
| `schema` | Live node and RNA schema reflection, and a validated node-tree builder |
| `checkpoint` | In-memory checkpoints, rollback transactions, and what changed since a checkpoint |
| `sculpt` | Headless sculpt strokes along world-space paths, sculpt layers as shape keys, VDM brushes (bake, stamp, use by hand), and a kept index that makes strokes on 2M+-face meshes cheap |
| `retopo` | Guided quad remesh (loop guides, density), an anime head template, and template fitting |
| `normals` | Stylized custom normals from proxies, and outline normals baked into colours or UVs |
| `face_sdf` | Face shadow SDF threshold maps |
| `rig` | UE5-mannequin rig builder, ARKit-52 and anime face shapes, RBF correctives, joints that keep their form when they bend, secondary chains, spring bones with capsules, VRMC_springBone and UE export, a preview simulation, ragdolls with joint limits, and cloth masks |
| `skin` | Geodesic voxel binding, weight checks, and range-of-motion deformation checks |
| `texture` | Mesh maps (AO, curvature, thickness, position, normals), layer stacks, one-call multi-channel bakes, channel packing, engine texture sets, trim-sheet kits, and bake groups with quick previews and a cage view |
| `uv` | Islands, texel density, straightening, packing, distortion, trim-sheet alignment, seams cut automatically to a stretch target, a one-call unwrap at a texel density, and lightmap UVs |
| `garment` | 2D pattern garments: panels and seams, templates, arranging round a body, draping with fabric presets, welding, binding to the body's skeleton, layers that do not come through one another in any pose, and details: pleated skirts, frills and ruffles, bows, belts, buttons and lace |
| `texgraph` | Tiling texture graphs (Substance-style) evaluated to PBR maps, materials, and packages with MaterialX and engine texture sets |
| `terrain` | Heightfields, hydraulic and thermal erosion, masks, engine heightmaps, terrain meshes, Poisson-disc scattering, terraces and flow maps |
| `foliage` | Trees and plants grown from rules, bark and junctions, leaf cards, LOD chains down to billboards, wind data, and painted leaf atlases for the cards |
| `wrangle` | VEX-style attribute snippets compiled to Geometry Nodes modifiers |
| `pdg` | Batch task graphs run in parallel background Blenders, cached by content |
| `sim` | Cloth, soft bodies, grains and strands cached per frame, and headless Mantaflow and Bullet bakes |
| `vfx` | Vertex animation textures (VAT) and flipbook sprite sheets |
| `mocap` | Characterisation, retargeting (BVH included), cleanup, take splicing, and physical checks on motion |
| `export` | Pre-flight checks and fixes, LODs (keeping shape keys), collision and sockets, HLOD proxies, impostors and level layouts, and FBX/glTF exports for Unreal, Unity and Godot (with toon texture sets, ragdolls, springs and combat events), verified by reading them back and, for Unreal, by a round-trip through the editor; and `export.sync`, which keeps a level in Unreal, Godot or Unity the same as the scene (below, "Sending a scene to a game engine") |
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
| `generate` | Pictures to textured 3D models on this computer's own graphics card, in the background (below, "Pictures to 3D") |
| `video_motion` | The movement of somebody in a video put on any humanoid character, on this computer and without markers (below, "Movement from a video") |
| `hair` | Anime hair from guide curves: ribbons or clumps with the attributes a toon shader and a hair rig read, a check against the head, a bone chain per strand, and shading data: angel-ring UVs and texture, tip alpha and shadow masks |
| `hairstyle` | A whole head of anime hair fitted to a character: loose, short, a ponytail, twin tails or bun, in locks that go in clumps and narrow to points, with a fringe, side locks and wisps |
| `motion` | Keyframe animation from intent: pose assets (blended, mirrored), blocking with eases, anticipation, overshoot and holds, walk and run cycles and ready-made actions for any humanoid rig, follow-through on spring bones, and combat moves (attacks with startup, active and recovery frames, cancel windows and events, combos, root motion, animating on twos, smears and weapon trails) |
| `lipsync` | Words to phonemes (no network), viseme tracks from a text-to-speech timing alignment or straight from a WAV file, keyed onto ARKit or viseme shape keys with the sound, and the inside of the mouth |
| `shapes` | Lofts, sweeps, lathes and tubes, and arches, roofs, stairs and railings, as clean quads with UVs, seams and sharp edges laid as they are built; `rebuild` makes one again with new arguments |
| `toon` | Anime cel shading on any mesh, in EEVEE and in a CPU TOON view (`agent_toon_snapshot`) that shades as the engine material does: ILM and face SDF maps, an inverted-hull outline, light sweeps, and the contract the UE5 toon master reads |
| `style` | Style guides as data (a palette and per-class budgets and proportions), palettes proposed from concept art, and checks of an asset against a guide (`agent_style_check`) or a concept |
| `eyes` | Anime eyes: an eye texture (iris, pupil, limbal ring, lid shadow, highlights), eye surfaces that close a head's eye holes, gaze, and highlight cards |
| `expressions` | Expressions drawn as textures: eye expression cells in an atlas the toon material shows one at a time, and overlays a shape key brings on (blush, gloom lines, a sweat drop, an anger mark, tears) |
| `kit` | Modular building kits made to one grid: walls, openings, floors, stairs and pillars with their pivots and world-aligned UVs, checked against the grid and assembled cell by cell |
| `building` | Facades from a split grammar in a style (VICTORIAN, MODERN, EAST_ASIAN, GOTHIC, INDUSTRIAL, COTTAGE, a place's from `themes`, or your own), whole buildings on a footprint with interior cards behind their windows, buildings put together from wall pieces they share, and floor plans of rooms and doors |
| `themes` | Styles for whole places: how houses are built and coloured, how the streets run and the land it all stands in. Nine are ready-made; your own are written out, or taken from what you made, and shared as files (below, "Styles of places") |
| `city` | Road networks (a grid, rings and spokes, or organic streets grown over the terrain), blocks and lots, terrain levelled for the roads, road, sidewalk and marking meshes, street furniture, bridges and railways, a building on every lot, and districts that suit where they lie, each made anew by itself (below, "A town's districts") |
| `dressing` | Set dressing: where props can go (table tops, along walls, corners, walls at hand height, ceilings), props placed there by rules without overlaps, and moss, dirt, wet and snow masks |
| `decals` | Decal pictures (grime, cracks, puddles, posters, graffiti), decals projected onto a mesh, and decals scattered by rules (convex edges, wall bases, walls, ground) |
| `cinematic` | Cutscenes: shots framed on a head by shot size with a camera move, a timeline of shots, dialogue keyed on heads, and their export as OpenTimelineIO and as an Unreal Level Sequence |
| `variants` | Character variants on one skeleton for crowds: outfit parts by slot, recoloured materials, body morphs, generated combinations, LOD chains that keep shape keys, and crowd VAT textures |
| `create` | A town, building, roof, stairs, arch, plant, rock, rock formation, railing, bridge, railway, pipe, character, animal, hair or clothes from a few settings, and changed in place later: what the Create panel makes (below, "The Create panel") |
| `pointing` | What the person at Blender means by "this": what they selected, their viewpoint, and what they circled or drew an arrow to (below, "Showing the AI what you mean") |
| `animal` | Four-legged animals: a dog, cat, horse, cow, deer or bear to start from, a skeleton with controls for any model of one, and gaits that suit its size (below, "Animals") |
| `interior` | Furnished rooms and homes: eleven kinds of room, 64 pieces of furniture in four styles that stand as people place them, and the rooms of a floor plan furnished (below, "Furnished rooms") |
| `lighting` | Twelve moods, from golden hour to horror and product shot, fitted to the subject, the room and the camera, and taken away again without a trace (below, "Light and camera") |
| `shots` | Camera angles found for whatever the scene is about, as thumbnails to choose from (below, "Light and camera") |
| `composition` | Whether a view of a landscape, a town or a room is a good picture: its faults and what helps, a better frame from the same place, and what one sees walking along a path (below, "Is it a good picture?") |
| `checkup` | Everything that is wrong with the models in plain words, from holes and faces inside out to floating objects and a wrong scale, each with its fix (below, "Check and fix") |
| `weather` | Rain, thunderstorms, snow, blizzards and fog over any scene, with wet or white ground, all of it to be keyframed, and taken away again without a trace (below, "Weather") |
| `breaking` | Walls, windows, crates or whole buildings broken into closed pieces that fit, how they come down as keyframes, and files of it for a game engine (below, "Breaking things") |
| `play` | The scene as a small game to walk about in, with solid walls, doors that open and things that break, for a person at the keyboard or an AI that says where to go (below, "Playing the scene") |
| `people` | People who do things in a scene: walk round what is in the way and up stairs, sit down, wave, pick things up, talk to each other; a list of steps, made into keyframes (below, "People who do things and talk") |
| `speech` | A voice for typed lines, made on this computer, or one's own from the microphone, with what the lips do to it (below, "People who do things and talk") |
| `materials` | Finished materials with settings to change: worn paint, rusty iron, mossy stone, wet wood, bricks, cloth and more, weathered as you like, or one made of a photo (below, "Materials") |
| `recipes` | Sequences of steps that worked, kept under a name to be made again with other settings (below, "Recipes") |
| `scenemap` | Where everything is, which places on floors, tables and shelves are free, and where a thing fits (below, "What is where, and what fits") |
| `filmstrip` | An animation in one picture, many frames over a floor that stays still, and measured: sliding feet, joints that jump or shake, a broken loop (below, "Checking an animation") |
| `landscape` | Whole landscapes in a call: mountains to islands with rivers, waterfalls, lakes, caves, the biomes of a climate with their plants, roads, villages and footpaths, after a painted map if you like, through the seasons and hours, and their files for an engine (below, "Landscapes") |
| `geology` | Rock formations: natural arches, hoodoos, buttes, basalt columns, sea stacks and more, by themselves or where a landscape would have them (below, "Rock formations") |
| `rocks` | Faceted stylized rocks: chiselled hulls with soft normals and box-mapped UVs |
| `water` | Rivers on a terrain heightfield: the course along its flow, a water surface that never rises downstream, and flow and shoreline-foam maps |
| `gameplay` | Gameplay metadata for a level: ledges, climbable surfaces, grapple points and vaults, tags, written for an engine in its axes and units |
| `vehicle` | Wheeled vehicles: wheels found on a model, a rig with a bone per wheel and door, and the numbers an engine's vehicle setup asks for |
| `library` | A local asset library: assets added with tags, catalogs and TOON thumbnails, searched by text, kind, tags or shape (`agent_library_search`), and brought into a file |
| `parts` | Part ids: named regions of a mesh (`hair_bangs`, `pauldron_L`) that gates, critics and polish address, kept through joins, LODs, proxies and remeshes; stamped by the generators, found on imported meshes |
| `gate` | Gate 1, the hard checks per tier (T1 heroes, T2 set pieces, T3 filler) and kind: manifold, normals, scale, UV overlap, texel spread, size, triangles, the hero's topology, and the silhouette against a concept, per view and region |
| `critique` | Gate 3: labelled rubric packets a vision critic answers, checked and recorded as advisory, and A/B judgements shown in both orders |
| `defects` | Deliberate defects (lumpy, melted edges, proportion drift, inconsistent back, plastic) on one part, for measuring what each gate catches |
| `evidence` | What can be measured of a part's quality without a critic: how uneven its surface is and where, its outline against a concept, a plastic-looking material; and how far a critic's answers and those measures bear each other out |
| `polish` | Bounded operators that fix one part (shape, surface and topology, material), undone when they fail or touch another part, and the router from a critique's flaw to them |
| `loop` | The refinement loop: critique a part, polish it with the repair that measures best of several, and keep the step only when Gate 1 holds and an A/B judgement in both orders prefers it |
| `hero` | The hero character core: a CC0 base body with a stylised or an anime head, rigged and skinned, 2 to 10 heads tall, with 50-100 shape-key sliders, a fit to a concept or to points marked on it, dressing, and colours picked as for cel shading (below, "Characters") |
| `regen` | Part regeneration: a concept crop for one paid image-to-3D call, and its result integrated in the part's place |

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
- `agent_run`: runs code like `execute_blender_code`, and returns with it what changed in the
  file, a picture of the objects it touched, what is wrong with their meshes, and which of them
  float, sink into or barely miss others. A run that fails is rolled back. One call in place of
  four
- `agent_render` (objects under studio lights, or the scene from its camera, with the real
  materials, as a PNG)
- `agent_contact`: what floats, intersects, almost touches or z-fights, and dropping objects onto
  what is under them
- `agent_memory`: where Blender's memory goes, and freeing it without changing how anything looks
- `agent_qa_sheet` (a labelled PNG of every range-of-motion pose, or of each shape key, and its panel list)
- `agent_reference_match` (the model's silhouettes against a concept turnaround sheet: an overlay PNG and per-view scores)
- `agent_toon_snapshot` (the toon look as the engine material shows it, as a PNG) and `agent_style_check` (an asset
  against a style guide file)
- `agent_library_search` (assets in a local asset library folder, by words, kind and tags)
- `agent_diagnostic_sheet` (one labelled sheet to judge an asset by, every part numbered)
- `agent_encoder_scores` (learned scores from the critic worker, advisory)
- `agent_critique_packet` and `agent_critique_submit` (a rubric sheet for a vision critic, and its
  checked answer), `agent_pairwise_packet` and `agent_pairwise_resolve` (an A/B judgement in both
  orders)
- `agent_loop_begin`, `agent_loop_step`, `agent_loop_decide`, `agent_loop_take_regeneration`,
  `agent_loop_rebase` and `agent_loop_abandon`: the refinement loop (see below)
- `agent_generate_3d`, `agent_generate_status`, `agent_generate_load` and `agent_generate_cancel`: pictures to
  3D models on this computer (see below)
- `agent_video_motion`, `agent_video_motion_status`, `agent_video_motion_load` and `agent_video_motion_cancel`:
  how somebody in a video moves, put on a character (see below)
- `agent_landscape` (a whole landscape, of a kind or after a map), `agent_landscape_change` (its settings,
  season and hour), `agent_landscape_regenerate` (one part of it anew), `agent_landscape_lock` (what stays),
  `agent_landscape_layer` (the ground in layers), `agent_landscape_extend` (another beside it, without a seam),
  `agent_landscape_survey` (what grows on it, looked over and put right), `agent_landscape_path` (footpaths),
  `agent_landscape_walk` (where a character can walk) and `agent_cave` (see below)
- `agent_landmark`: puts a castle, temple, lighthouse and more where it stands best in a landscape, and `agent_ruin` lets
  any building fall into ruin (see below)
- `agent_formation`: puts arches, hoodoos, sea stacks and other rock formations in a landscape, where they would be found (see
  below)
- `agent_create`: makes and changes what the Create panel does, with the same settings (see below)
- `agent_town_district`: lists the districts of a town, makes one anew, or locks one (see below)
- `agent_furnish`: furnishes the rooms of a floor plan (a whole room or home, or one piece of furniture, is made with
  `agent_create`; see below)
- `agent_light`: lights the scene in a mood; `agent_shots`: camera angles for it on one sheet, and `agent_take_shot`
  takes one (see below)
- `agent_weather`: makes it rain, storm, snow or fog over the scene, or changes its weather at a frame (see below)
- `agent_composition`: what is wrong with the view of a landscape, a town or a room, with a sheet to judge it by eye, and
  a better frame; `agent_walk`: what one sees along a path (see below)
- `agent_break`: hits, blows up, drops, brings down or rams something, in pieces that fit, and shows a few frames of it;
  `agent_break_export` writes it for a game engine (see below)
- `agent_checkup`: lists what is wrong with the models and mends it; `agent_material`: puts a finished material on
  things, makes one of a photo, or changes one (see below)
- `agent_sync`: keeps a level in Unreal, Godot or Unity the same as the scene, sending only what changed (see below)
- `agent_play`: plays the scene as a small game, walks about in it itself, opens doors, breaks things and shows what one
  sees there (see below)
- `agent_people`: has a character walk somewhere, sit down, wave, pick something up and more, and shows a few frames of it;
  `agent_talk` has characters talk to each other out loud (see below)
- `agent_animal`: gives a four-legged model a skeleton, or makes a new animal, and has it walk or run (see below)
- `agent_recipes`, `agent_recipe_save`, `agent_recipe_make`: what worked, kept and made again with other settings (see below)
- `agent_scene_map`: the scene's things and its free places, listed and as a numbered plan (see below)
- `agent_find_space`: where a thing fits (against a wall, on a table, near another), and puts it there (see below)
- `agent_film_strip`: an animation as one picture of many frames, with its sliding feet and jumps measured (see below)
- `agent_pointed_at`: what the person selected, sees and has drawn on the model, as a picture and in
  names and face indices (see below)
- `agent_spend_reserve`, `agent_spend_result` and `agent_spend_status`: paid generation, reserved
  first (see below); only where the spend gate is installed, so not in a download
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
| Source | Your checkout of this repository. The scripts find it from where they are. |
| Build | `~/BlenderAgent/build-5.4` |
| Install | `~/BlenderAgent/install/blender-5.4-agent` (`blender --version` reads `Blender 5.4.0 Alpha Agent`) |
| Config | `~/BlenderAgent/install/blender-5.4-agent/portable/`. The stock build's `~/.config/blender/5.4` is never read. |
| Launcher | `~/.local/bin/blender-agent` |
| MCP server | `~/BlenderAgent/install/mcp_server`. Its command is `.venv/bin/blender-agent-mcp`. |
| Critic worker, triage app | `~/BlenderAgent/install/critic`, `~/BlenderAgent/install/triage` |
| Spend gate | `~/BlenderAgent/install/spend` |
| Label store | `~/BlenderAgent/labels` |

The two builds run side by side:

| | Stock | BlenderAgent |
|---|---|---|
| Launcher | `blender` | `blender-agent` |
| Config | `~/.config/blender/5.4` | `portable/` |
| MCP bridge port | 9876 | 9877 |
| MCP entry | `blender` | `blender-agent` |

The folders carry Blender's version, so an install of the 5.3 BlenderAgent stays as it is beside
this one until you delete it (`~/BlenderAgent/build` and `~/BlenderAgent/install/blender-5.3-agent`).

The Agent MCP Bridge add-on is enabled in the portable config and starts when the GUI starts. When
another Blender has its port, the Chat tab uses the next free one for this Blender.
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
The `.blend` files these modules make open in stock Blender of the same version. They use only
its own nodes, modifiers and NLA. Only the `agent` helpers are custom.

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

## The fifth gap list

All twenty-two gaps are built: what an AI needs to make the characters and places of anime
action games (Wuthering Waves and its peers) and take them into the engine. The plan is
[2026-12-04-gap-list-5-plan.md](2026-12-04-gap-list-5-plan.md), and the decisions made while
building it, with what each costs if wrong, are in
[2026-12-04-gap-list-5-decisions.md](2026-12-04-gap-list-5-decisions.md).

| Gap | Where |
|---|---|
| G25 Toon look-dev | `toon`, `agent_toon_snapshot` |
| G26 The engine toon material (UE 5.9) | `tools/agent/unreal` (the `M_AgentToon` and `M_AgentOutline` masters), `export_asset(toon=True)` |
| G27 Art-direction QA | `style`, `agent_style_check` |
| G28 Character LODs that keep their faces | `export.make_lods(shape_keys=True)`, `verify`'s morph-target check |
| G29 Anime eyes and expression textures | `eyes`, `expressions` |
| G30 Stylized face shapes | `rig.add_anime_shapes` |
| G31 Hair shading data | `hair` (angel-ring UVs and texture, tip alpha, shadow masks) |
| G32 Outfit details | `garment.details` |
| G33 Modular kits | `kit` |
| G34 Facades and buildings | `building` |
| G35 City layout | `city` |
| G36 Set dressing and decals | `dressing`, `decals` |
| G37 Physics in the engine | `rig.ragdoll`, `rig.joint_limits`, `rig.cloth_mask`, springs for UE5, the `BlenderAgentRuntime` plugin |
| G38 Combat animation | `motion.combat` |
| G39 Cutscenes | `cinematic` |
| G40 Crowds and variants | `variants` |
| G41 Large worlds | `uv.lightmap`, `export.hlod`, `export.impostor`, `export.layout` |
| G42 Stylized nature | `foliage.textures`, `rocks`, `water`, `terrain.terrace` and `flow_map` |
| G43 Gameplay metadata | `gameplay` |
| G44 Vehicles | `vehicle` |
| G45 Asset library | `library`, `agent_library_search` |
| G46 Engine round-trip | `export.verify(unreal=True)`, `tools/agent/unreal/roundtrip.py` |

Unreal work runs through `tools/agent/unreal/ue.py`, against an Unreal 5.9 build that it never
writes to: every editor and build runs in a sandbox whose writes inside the engine vanish
(bubblewrap), in a scratch project of its own. Where the kernel has no overlay file system (its
module cannot be loaded until a restart, after an update of the system), the engine is read-only
there instead, but for the folders it writes to: these are copies in memory. The engine's own Zen
server must be running (the scripts never start one, so as not to replace a machine's shared one).
These variables point the tooling at things:

| Variable | Default | What |
|---|---|---|
| `BLENDER_AGENT_UE_ROOT` | `~/UE5.9-src` | The Unreal build |
| `BLENDER_AGENT_UE_ZEN_PORT` | `8559` | The engine's own Zen server |
| `BLENDER_AGENT_UE_PROJECT` | `~/BlenderAgent/ue/AgentCheck` | The scratch project imports and round-trips go into |
| `BLENDER_AGENT_UE_TOOLS` | the checkout's `tools/agent/unreal`, else `install/unreal` | Where `verify(unreal=True)` finds `roundtrip.py` |

`tools/agent/validate_gap5.py` (Blender) and `tools/agent/validate_gap5_ue.py` (Unreal, run
alone) reproduce [validation.md](validation.md)'s numbers: a shipped character through every
character tool and into Unreal, a district and an interior, and each engine path checked
against what Unreal holds after its own import.

## The sixth gap list

All twenty-five gaps are built. They judge an asset's art before it ships, polish it one part at
a time and keep only what measurably helps, shape heroes from one base character, and assemble
what the exports carry inside Unreal 5.9. The plan is
[2026-12-05-gap-list-6-plan.md](2026-12-05-gap-list-6-plan.md), and the decisions made while
building it, with what each costs if wrong, are in
[2026-12-05-gap-list-6-decisions.md](2026-12-05-gap-list-6-decisions.md). What the gates catch,
what the loop fixes and how close the hero's fit comes are measured in [validation.md](validation.md).

| Gap | Where |
|---|---|
| G47 Part ids | `parts`: stamped by the generators, found on imported meshes by `parts.auto` |
| G48 Gate 1, deterministic checks | `gate.check` |
| G49 Gate 2a, the diagnostic sheet | `snapshot.diagnostic_sheet`, `agent_diagnostic_sheet` |
| G50 Gate 2b, the Unreal lookdev gym | `tools/agent/unreal/gym.py` |
| G51 Gate 2c, encoder scores | the critic worker (`tools/agent/critic`), `agent_encoder_scores` |
| G52 Gate 3, the critic harness | `critique`, `agent_critique_packet`, `agent_critique_submit`, `agent_pairwise_packet`, `agent_pairwise_resolve` |
| G53 Gate 4, taste and labelling | the taste critic (`tools/agent/critic/taste.py`), the triage app (`tools/agent/triage`), the label store (`agent_labels`) |
| G54 Geometry polish | `polish` (its `shape` and `surface` operators) |
| G55 Material polish | `polish` (its `material` operators) |
| G56 The defect router | `polish.router` |
| G57 The refinement loop | `loop`, `agent_loop_begin` and the other `agent_loop_*` tools |
| G58 The base character | `hero.base`, `hero.base_character` |
| G59 The shape-key library | `hero.sliders` |
| G60 Fitting the concept | `hero.fit`, `hero.outfit` |
| G61 Part regeneration | `regen`, `agent_spend_reserve` and the spend gate |
| G62 Performance budgets per tier | `tools/agent/unreal/perf.py` |
| G63 Physics bodies from the ragdoll | the `BlenderAgentRuntime` plugin, checked by `roundtrip.py` |
| G64 Cloth and springs in Unreal | the export's `<name>.cloth.json`, the plugin's post-process Anim Blueprint |
| G65 IK rigs, retargeting, Control Rig, locomotion, motion matching | `tools/agent/unreal/anim.py` |
| G66 Niagara from VAT, flipbook and trail exports | `tools/agent/unreal/fx.py`, `motion.combat.export_trail` |
| G67 Landscape, World Partition, HLOD and PCG | `tools/agent/unreal/world.py`, `pcg.py`, `terrain.export_points` |
| G68 Toon lighting rigs, the post-process outline, exposure | `tools/agent/unreal/lighting/` |
| G69 Gameplay data, traversal queries, abilities, vehicles | the plugin, `gameplay`, `vehicle` |
| G70 Generator range | `building` (EAST_ASIAN, GOTHIC and INDUSTRIAL facades), `city` (organic roads), `snapshot` (anti-aliased TOON views) |
| G71 Gap list 5's deferred minors | fixed, or ruled on in the decisions document |

### The label store

What the gates, the critics and people decide about an asset goes into one SQLite store in
`~/BlenderAgent/labels` (`BLENDER_AGENT_LABELS` moves it), never under a Blender configuration
folder. Blender, the MCP server, the critic worker and the triage app share it through
`agent_labels`, which needs only the standard library. It holds:

- assets and the sheets they were judged by;
- gate results: Gate 1's checks, and the advisory encoder scores and critic answers;
- labels: explicit ones from the triage app (Accept, Needs Polish, Reject, with tags), and
  implicit ones, weighted less, from what the pipeline did (a polish kept, an asset promoted or
  regenerated);
- A/B pairs, loops and their steps, calibrated thresholds, and the triage queue.

It also holds the GPU lock (`agent_labels.gpu`, a `gpu.lock` file there): one GPU job at a time,
so the critic worker and Unreal never run together. Unreal runs ask the critic to unload its
models first.

### The services

Two local services sit beside Blender and the MCP server. `install.sh` copies each to
`~/BlenderAgent/install` with a venv of its own. Each listens on 127.0.0.1 only, and refuses a
request that names another host.

| Service | Start | Port | What |
|---|---|---|---|
| The critic worker | `python3 ~/BlenderAgent/install/critic/launch.py start` (`stop` stops it); `agent_encoder_scores` starts one when none runs | 9891 (`BLENDER_AGENT_CRITIC_PORT`) | Learned scores (DINOv2, SigLIP 2, ImageReward, Reward3D, and the taste critic once trained) from local weights only. It runs under a RAM cap of 6-8 GB (`BLENDER_AGENT_CRITIC_MEMORY`, 8G by default), and will not start when less than 16 GiB would stay free |
| The triage app | `~/BlenderAgent/install/triage/.venv/bin/python ~/BlenderAgent/install/triage/app.py` | 9892 (`--port`) | One page for labelling assets by their sheets: Accept, Needs Polish or Reject, with tags. Its queue comes most urgent first: the first assets, until enough are labelled; those the spend gate sent for review; borderline gate values; a random audit |

Learned scores only advise: no encoder, critic answer or taste score fails an asset by itself.
Gate 1 is the only hard gate.

### Pictures to 3D

`agent.generate` makes a textured 3D model of a picture on this computer: no paid service, and the
pictures never leave it. It runs [Pixal3D](https://huggingface.co/TencentARC/Pixal3D) in
[ComfyUI](https://github.com/Comfy-Org/ComfyUI), as programs of their own beside Blender, started
for a generation and gone after it, so Blender starts, runs and closes as it did.

**Setting it up, once.** It needs 64-bit Linux, an Nvidia card with driver 580 or newer, `git`,
`uv`, and about 13.4 GB to download (19 GB on the disk, in `~/BlenderAgent/generator`). In the 3D
view's sidebar, Agent tab, open *Picture to 3D* and press *Set Up*; or in a terminal, from the
source tree:

```bash
python3 scripts/modules/agent_generator setup
```

Either shows the licences to agree to before anything is downloaded: ComfyUI is GPL-3.0; the
models are MIT, but for the one that reads the picture, DINOv3, which has
[Meta's own licence](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) (free,
commercially too, but not for weapons, military, nuclear or espionage uses). An agent cannot
agree for you. Add `--views` (5.6 GB more) to use pictures of several sides. A setup that was
stopped goes on where it was; every file is pinned and checked by its sha256. `status` says what
is there and `remove` deletes it.

**Using it.** In the panel, pick a picture and press *Generate 3D Model*: the model appears at the
3D cursor when it is done, and *Earlier Models* lists those made before, also after a restart. An
agent calls `agent_generate_3d`, `agent_generate_status` and `agent_generate_load`
(`agent_generate_cancel` stops one). From Python:

```python
job = agent.generate.start("/path/cup.png", height=0.12)["job"]
agent.generate.status(job)["progress"]
agent.generate.load(job)
```

- **The picture**: one whole object, seen straight on or a little from above. Its background is
  cut away by itself, or by the picture's own transparency. The model of a picture taken from above
  leans by about the angle the camera looked down: things (not a `CHARACTER`) are set upright by
  their walls and floors, and a warning says by how much. `agent.ingest.upright` does it for any mesh.
- **What it cannot see it guesses.** Pictures of more sides (`{"front": ..., "back": ...}`) leave
  less to guess. Another `seed` guesses otherwise.
- **`finish`**: `RAW` is the dense triangles as made (up to 700,000, or 200,000 with `quality`
  `DRAFT`); `GAME_READY` rebuilds them with clean quads, UVs and textures by `agent.ingest`, and
  rigs a `CHARACTER`. The same picture and settings use the model made before, so finishing it
  another way takes little time. When a step does not work out, the model is there as it was before
  that step: the job is `DONE`, but its `failed_step` and its message say where it stopped, and
  `warnings` why.
- **Sharing the computer.** It waits for the graphics card while Unreal or the critic uses it, and
  its memory is capped at what is free less 6 GB (`BLENDER_AGENT_GENERATOR_MEMORY` sets another
  cap, in GB). `BLENDER_AGENT_GENERATOR_MODELS` names a folder of ComfyUI models to use, and add
  to, instead of its own.
- Each generation is a folder in `~/BlenderAgent/generated`, with the model as made (`model.glb`),
  as finished (`model.blend`) and its logs.

### Movement from a video

`agent.video_motion` has a character move like somebody in a video: a clip from a phone is enough, without
markers, a suit or a paid service, and the video never leaves this computer.
[MediaPipe](https://github.com/google-ai-edge/mediapipe) follows 33 points of the body, in a program of its
own beside Blender; `agent.mocap.landmarks` works out how each part turned, where the feet stood and where the
person went, and `agent.mocap` puts that on the character, whatever its bones are called.

**Setting it up, once.** It needs no graphics card: a 64-bit computer with Linux, Windows or macOS (Apple
processors), and about 170 MB to download (400 MB on the disk, in `~/BlenderAgent/tracker`). In the 3D
view's sidebar, Agent tab, open *Movement from a Video* and press *Set Up*; or in a terminal, from the source
tree:

```bash
python3 scripts/modules/agent_tracker setup
```

Either shows the licence (Apache 2.0) to agree to before anything is downloaded; an agent cannot agree for you.
Every package and model is pinned and checked by its sha256. It stays at MediaPipe 0.10.33, the last that
sends no usage figures. `status` says what is there and `remove` deletes it.

**Using it.** In the panel, pick a video and press *Follow the Movement*. When it is done, which takes about
twice as long as the video plays, the panel shows some of its frames with what was followed drawn on them: look
whether it is the right person. Then pick the character (or its rig) and press *Put on the Character*, or
*Make a Stick Figure* to see the movement alone. That takes a moment and can be done again with other
settings, each time in place of the last; *Earlier Videos* lists what was followed before. An agent calls
`agent_video_motion`, `agent_video_motion_status` and `agent_video_motion_load`. From Python:

```python
job = agent.video_motion.start("/path/dance.mp4", who="LEFT")["job"]
agent.video_motion.status(job)["progress"]
agent.video_motion.load(job, "Hero", smoothing=0.6)
```

- **What films well**: the whole body in the picture, feet too, not too small; the camera on a stand or a
  shelf; good light; clothes that show the arms and legs. Side on or at an angle is better than straight on.
- **Several people**: `who` says whom to follow, by their place where it starts; `start` and `end` cut out a part.
- **Feet** that stand are held to the floor and roll over it from heel to toe (`lock_feet`).
- **`path`**: `SCALED` goes where the person went, `IN_PLACE` stays on the spot (for games, and loops), `NONE` holds the hips.
- **`moving_camera`** for a camera that was carried or turned, **`speed`** for slow motion, and **`lens`** when walks
  to and from the camera come out too long or short.
- **Its limits**: one camera sees depth poorly, so what goes across the picture comes out best, and a limb behind the
  body is guessed. Fingers and faces are not followed. Very quick strokes may need a key or two mended:
  `agent.filmstrip` shows where.

### Landscapes

`agent.landscape` builds a landscape in one call, in seconds, with nothing to download: land of a
kind (`MOUNTAINS`, `ALPINE`, `HILLS`, `DUNES`, `PLATEAU`, `CANYON`, `BADLANDS`, `VOLCANO`, `ISLANDS`,
`COAST`), worn down by rain; rivers, lakes and waterfalls where it drains; caves in its hillsides;
and the biomes of a climate, with their trees, plants and rocks. In the 3D view's sidebar, Agent
tab, open *Landscape* and press *Build Landscape*; an agent calls `agent_landscape` (and `agent_cave`
for a cave alone). From Python:

```python
made = agent.landscape.build("ALPINE", size=800, climate="BOREAL", rivers=4, waterfalls=3, caves=2, seed=7)
made["waterfalls"][0]["foot"], made["caves"][0]["mouths"], made["notes"]
```

- **Places decide.** Counts are the most there may be: rivers run where the land drains, a fall is a
  river's steepest run taken in one step, a cave's mouth needs a hillside. `notes` says what found no
  place; another `seed` is another land.
- **After a map.** `painted=[{"what": "MOUNTAINS", "at": (-100, 120), "radius": 90}, {"what": "RIVER",
  "path": [...]}, ...]` puts seas, lakes, rivers, plains, hills, mountains, plateaus, biomes, roads and
  villages where you say, in metres from the middle (`landscape.LEGEND` has the names); or give a picture
  in the legend's colours. In the panel choose *A Painted Map* and *Paint a Map*: pick what to paint,
  paint it on the sheet from above, press *Build Landscape*. The map stays with the landscape, to go on
  painting and build again. What is left unpainted is gentle country.
- **Roads and villages.** `villages`, `houses` and `roads` lay out villages on level ground near water,
  roads between them and out to the edges, with beds cut into the slopes and bridges over the rivers;
  `house_style` is any of `building.STYLES`, or a style of a place ("Styles of places", below).
- **Footpaths.** `landscape.path()` (`agent_landscape_path`) leads paths to the places worth going to: summits, lakes,
  waterfalls, caves, and whatever you put on the land yourself. They go as feet would: from the nearest road or path,
  round what is steep, slantwise up the slopes, one joining another where that is shorter; up stone steps where it cannot
  be helped, over stepping stones where the water is shallow and a footbridge where it is not. A signpost stands where
  one leaves a road, a cairn on each summit. `path("Summit 1")`, `path("Old Tower", start="EAST")` or
  `path(along=curve)` lay the one you mean, `steepest=0.2` makes them wind more, and `build(paths=4)` lays them with
  the land. A path takes a little ground with it, tints it and clears the plants on it; `remove_path` puts all of that
  back, ground and colours to the last bit unless you changed them there since. Locked areas are left alone.
  `places()` lists the places by name. In the panel: *Footpaths*.
- **Where one can walk.** `landscape.walk()` (`agent_landscape_walk`) says which of the places a character can get to on
  foot, how far it is and how long it takes, which stretches are cut off, by steep ground or by water, and which are
  traps: one can slide in and not get out. `walk("Village 1", "Summit 1")` finds the way between two. Give it your
  game's `slope` (degrees) and `wade` (metres of water). `show=True` colours the ground by it: green can be got to,
  orange is cut off, pink is a trap, brown is too steep, blue too deep. It looks at the ground, the waters, the
  houses, and what paths and roads have built; rocks, trees and things of your own do not stand in its way.
- **Changing it.** `landscape.change(villages=2)` (`agent_landscape_change`) builds it again with the
  rest as it was; what you added to its collection stays, and ground you sculpted or layered, areas you
  locked and parts made anew are not undone unless you say so. In the panel, *Take Settings of ...* brings a
  landscape's settings back to change.
- **One part of it.** `landscape.regenerate("LAND", {"at": (-120, 150), "radius": 95})`
  (`agent_landscape_regenerate`) makes that mountain anew and leaves the rest bit for bit as it is, hand work
  too. `LAND`, `PLANTS` and `VILLAGES` make again what is there; `MOUNTAINS`, `HILLS`, `PLAINS`, `PLATEAU`, a
  biome or `VILLAGE` turn the area into that. The area is a shape as a map has them, or an object drawn round
  it. What you approve, `landscape.lock(area, name="Old wood")` (`agent_landscape_lock`) keeps: without an area
  `regenerate` then makes all but the locked areas anew. The waters, the caves and the roads leading out of the
  area stay with the ground they lie on, so a river can hold much of a narrow valley as it is; no new river or
  lake is made. In the panel: *One Part of It*, round the 3D cursor or an object.
- **The ground in layers.** `landscape.layer("Crater", "LOWER", {"at": (60, 80), "radius": 45}, height=12)`
  (`agent_landscape_layer`) lays a hollow over the ground there is; `MOUNTAINS`, `HILLS`, `PLAINS`, `PLATEAU`,
  `RAISE`, `LEVEL`, `SMOOTH` and `TERRACES` lay other things. `change_layer("Crater", on=False)` turns it off, `strength=0.5`
  lays half of it, `remove_layer` takes it away, or with `keep=True` makes it part of the ground. With all of
  them off, the ground and its colours are what they were, to the last bit. `landscape.layer("Mine")` lays an
  empty one: what you sculpt then goes into it. Plants follow the ground; waters, caves, roads, houses and locked
  areas keep theirs, so a layer stops short of them, but what you sculpt under a house does not lift the house.
  Only heights are in layers. In the panel: *Ground Layers*.
- **More land beside it.** `landscape.extend("EAST", "HILLS")` (`agent_landscape_extend`) builds another landscape at
  that side, which runs on from the first: the same heights, colours and warmth all along the edge, the rivers and roads
  that leave there going on, one sea out to the horizon. The first stays exactly as it is, sculpted or not. Go on that way
  as far as you like, a tile at a time, a tile between four others too; each is a landscape of its own, so it can be
  exported, changed, made anew in part or removed alone, and its edges stay as those beside it have them.
  `landscape.tiles()` says where each lies. They must be of one size and detail. A lake at the edge ends there with a
  bank on the other side; and what you sculpt across an edge by hand moves one side only. In the panel: *More Land
  Beside It*.
- **Replacing and removing** take one landscape and what it made, which its collection's record refers to,
  whatever anything is called: `build(replace=True)` that of the very name (not `Landscape.001` for
  `Landscape`), `replace="Landscape.001"` that one. Your own objects and collections in it, copies of its
  objects, and a landscape inside it move to the collection it was in. One built before records held
  references is told by names and marks; what of it has no mark, such as the mist at its falls, stays.
- **Seasons and hours** change at once, without building: `landscape.season("AUTUMN")` (or a month, 1 to
  12) turns the leaves, bares the trees, lays snow and freezes rivers as far as each place's climate has
  it; `landscape.daylight(19.5)` moves the sun, and the moon and stars at night. With `frame=` they are
  keyframed; in the panel, *Month*, *Hour* and *Keyframe Month and Hour*.
- **Climates and biomes.** A climate (`TEMPERATE`, `TROPICAL`, `SAVANNA`, `ARID`, `MEDITERRANEAN`,
  `BOREAL`, `ARCTIC`, or a temperature and a moisture) lays its biomes by height, water and the lee of
  the hills. `biomes=[...]` names them instead, sharing the land evenly, the fantastic ones among
  them: `AUTUMN`, `BLOSSOM`, `MUSHROOM`, `CRYSTAL`, `VOLCANIC`, `BADLANDS`. `regions` puts a biome where
  a painted grid says, and `table` takes biomes of your own (`landscape.Biome`, `landscape.Plant`).
- **What grows minds its place.** With `ecology` (0 to 1, and 1 unless you say otherwise), two biomes on your map that
  never meet in nature get between them what grows between them: steppe and scrub round a desert, tundra and pines round
  the snow, and green along a river through dry land. Old trees stand within a wood and young ones along its border and
  in its gaps; they are shorter towards the cold, on windy crests and where it is dry. Ferns grow in their shade, grass
  and flowers in the light, bushes on the border, reeds in the shallows, and boulders lie below the crags. `transition`
  says how many metres one biome takes to go over into the next, 0 for a cut edge; without it, that follows the climate.
  In the panel: *Ecology* and *Transitions*, and under *What Grows on It* the button that plants a landscape there is
  anew by them, on its ground as it is; from Python `landscape.regenerate("PLANTS", ecology=1)`. A landscape from before
  this stays as it was until you do. With only `biomes=[...]` of yours there is no other to lie between two of them.

  ![The same painted map, without ecology on the left and with it on the right](img/biome_ecology.png)

- **Looked over.** `landscape.survey()` (`agent_landscape_survey`, *Look the Plants Over*) says how much of the land each
  biome holds, where two meet that do not in nature, how much stands under trees, and which plants stand where they
  cannot: in the air after you sculpted, in the water, on a cliff, on a road, or in a climate they do not live in.
  `fix=True` puts those in the air back on the ground and takes the others away; the ground itself it never touches.
- **What it makes** is in a collection of its own: the terrain, one vertex to a cell, with its colours
  in the `ground_colour` attribute; rivers and lakes in one mesh with depth, flow and foam; a sheet
  and spray for each fall; a sea; the caves; and one object of instances for each kind of plant, whose
  few models are shared by every landscape in the file. The water moves with the timeline.
- **Detail**: `LOW` (257 x 257 vertices), `MEDIUM` (513), `HIGH` (1025) and `ULTRA` (2049). Here, on
  four cores, `MEDIUM` takes 8 to 10 seconds and `HIGH` 15 to 19.
- **For an engine**: `export_dir` writes a 16-bit heightmap with its manifest, a weight map for every
  biome and for rock, sand, snow and water, and the plants as points with their kind and height
  (`terrain.export_points`). The caves' and waters' meshes go as any other (`agent.export`).
- **The steps are there alone**: `landscape.carve` puts rivers into any heightfield, `biomes.cover` and
  `biomes.plant` lay and plant biomes, `landscape.dig` digs a cave alone or under a terrain,
  `landscape.read` gives a terrain's heightfield back after it was sculpted, and
  `landscape.remove` takes a landscape away.

![A footpath, a footbridge, steps, and a land coloured by where one can walk](img/footpaths.png)

### Landmarks and ruins

`agent.landmarks` makes what one finds one's way by: `WATCHTOWER`, `CASTLE`, `TEMPLE`, `CHAPEL`, `STONE_CIRCLE`,
`AQUEDUCT`, `OBELISK`, `LIGHTHOUSE`, `WINDMILL`, `TORII`, `PAGODA`, `GATE` and `PYRAMID`, whole or in ruins, and lets any
other building fall into ruin.

![A castle and a lighthouse placed in a landscape, a temple and a town house in ruins](img/landmarks.png)

```python
from agent import landmarks

landmarks.place("CASTLE", ruin=0.5, overgrown=0.5)          # where it stands best in the landscape
landmarks.sites("LIGHTHOUSE", 3)["sites"]                   # the best places, and how much of the land sees each
landmarks.ruin("Landscape House.002", 0.6, overgrown=0.4)   # a village's house
landmarks.ruin("Landscape House.002", 0, overgrown=0)       # and whole again
```

- **Where.** Each kind has places it likes: a castle, a watchtower, a temple, a windmill or a pagoda stands on a height, a
  lighthouse or a torii by the water, a gate or an obelisk at a road, and the rest in the open. Of the places level
  enough, and free of water, roads, houses and what you locked, `place` takes the one that most of the land sees, away from
  the landmarks there are; or give `at`. It levels the ground in a layer of its own (`<name> Ground`, among the *Ground
  Layers*), and takes away the plants in its way. Make the land or its plants anew later, and the ground under it stays
  and nothing grows in it but its own ivy and bushes.
- **Ruins.** `ruin` is how much has come down, 0 to 1: first the roof, then the walls in courses of stone, high here and low
  there. Nothing is left hanging in the air. The stones lie in heaps where they fell, `overgrown` lays moss on the walls and
  ivy, grass, bushes and at last young birches over all of it. The mesh stays closed solids, so it can be exported and cut
  as any other.
- **Any building**: `landmarks.ruin` works on what the building tools make, houses of a town or a village too, and on a mesh
  of your own of closed solids. The whole building is kept in the file: another amount starts from it, and 0 brings it back.
- In the panels: *Landscape > Landmarks* places one; *Create* makes one at the 3D cursor and has *Ruin* and *Overgrown* among
  the settings of a landmark and a building; *Create > Ruins* does it to the building you select. An agent calls
  `agent_landmark` and `agent_ruin`.
- **To delete** one with its rubble and plants, right-click it in the Outliner and choose *Delete Hierarchy*: with **X**
  alone they stay behind.
- **For a game** each is an object with its rubble, ivy and plants as children; levels of detail and collisions come from
  `agent.export` as for any other. A landmark has up to some 10,000 faces, and its
  rubble up to 14,000.

### Rock formations

`agent.geology` makes the rocks that a land is known by: `ARCH`, `HOODOOS`, `BUTTE`, `MESA`, `PINNACLES` (limestone towers),
`COLUMNS` (basalt), `STACK` (in the sea), `TOR`, `HOGBACK` (beds tilted on end) and `MUSHROOM_ROCK`.

![An arch and hoodoos in a canyon, basalt columns on a shore, limestone towers in a jungle](img/formations.png)

```python
from agent import geology

geology.fill(count=8, seed=2)["formations"]      # what the landscape would have, where it would have it
geology.place("STACK")                           # one, at its best place
geology.sites("ARCH", 3)["sites"]                # the best places for a kind, and why
geology.make("COLUMNS", at=(30, 0, 0), size=1.5) # one by itself, without a landscape
```

- **As the weather makes them.** Each is worked out of a block of rock in beds: the soft beds wear back and the hard ones
  stand out, all over it at the same heights, joints open, blocks break off at the edges and lie at the foot. `weathered`, 0 to
  1, is how far that has gone. Each is one mesh of closed solids, and a `seed` always gives the same one.
- **Where.** `fill` chooses by the climate, the shape of the land and its sea: arches, hoodoos, buttes and mushroom rocks where
  it is dry, limestone towers where it is hot and wet, stacks off a coast, columns by a volcano or the sea, tors and hogbacks
  elsewhere. Arches stand along crests, hoodoos on slopes, buttes in the open, tors on heights; none on a road, a house or
  what you locked. Say `kinds` to choose from others, or give `place` an `at`.
- **In the land.** The ground is not changed: the rock goes down into it as it lies, on a steep slope too, and takes its colour
  at the foot. It is of the land's own rock (basalt columns are always basalt), or of any `stone` in `STONES`. The plants in its
  way go; grass, ferns and bushes grow on its ledges as the climate has it (`grown`), and snow lies on it where the ground is
  under snow. The snow of a season falls on it as on the land.
- **After.** Its settings change in the Create panel, or with `create.change`, and it keeps following the ground. After you moved
  one or made it larger, *Fit to the Ground* (`geology.settle`) fits it to where it stands and takes the plants out of its way.
  What is made anew in the landscape round it, and layers you lay, leave the ground under it alone, and nothing is planted
  or built in it. To delete one with what grows on it, right-click it in the Outliner and choose *Delete Hierarchy*: with
  **X** alone its plants stay behind.
- In the panels: *Landscape > Rock Formations* puts several or one in the land, *Create > Rock Formation* makes one at the 3D
  cursor. An agent calls `agent_formation`.
- **For a game** they are dense: some 10,000 faces for basalt columns, 20,000 to 67,000 for the others. `detail` below 1
  makes them lighter, and levels of detail and collisions come from `agent.export` as for any other mesh.

### The Create panel

In the 3D view's sidebar, Agent tab, *Create* makes a furnished room or home, a town, building, building of shared
pieces or the pieces alone, landmark, roof, stairs, arch, plant, rock, rock formation, railing, bridge, railway, pipe, rigged
character, hair or clothes at the 3D cursor (*Add > Agent* has the same). Select what it made and the panel below,
*Change ...*, has its settings:

- Quick things change as you drag a slider. What takes longer than about half a second (a town, a
  character, clothes) waits for *Update*, and *Discard* drops the change.
- It stays the same object: its name, place, modifiers, children and the materials you put on it are
  kept. If you edited its mesh by hand, the panel says so and asks before it makes it anew.
- Railings, bridges, railways and pipes follow a curve: the selected one, or a new one to bend. Bend
  it and press *Update*. Hair and clothes go on the selected character.
- A town is one thing: move its ground and all of it moves, and a house that you moved or
  replaced stays yours. Its *Districts* can be made anew one by one (next section).

An agent uses the same through `agent_create`, and Python through `agent.create`:

```python
house = agent.create.make("BUILDING", {"floors": 3, "roof": "GABLE"}, at=(10, 0, 0))
agent.create.change(house["object"], {"floors": 5})
```

`agent.create.describe()` lists every kind's settings with their ranges and choices. Either of you can
change what the other made.

### Styles of places

A style says what a place is like: its houses' facades, colours and roofs, how its streets run and what grows
along them, and the land around. The same name goes everywhere: the *Style* of a town or building in the Create
panel, the *Houses* of a landscape, and `style=` in `agent.building` and `agent.city`. Ready-made are
`MEDITERRANEAN`, `TIMBER_FRAMED`, `DESERT_TOWN`, `NEON_CITY`, `NORDIC`, `BRICK_TERRACE`, `OLD_JAPAN`, `ART_DECO`
and `DARK_GOTHIC`, beside the six facade styles of `building.STYLES`.

```python
agent.create.make("TOWN", {"style": "MEDITERRANEAN"})   # with its crooked streets, trees and heights
agent.landscape.build(**agent.themes.settings("MEDITERRANEAN", "LANDSCAPE"), size=800)
```

- **What you set comes first.** A style fills in only the settings you do not give. In the panel, choosing one
  moves the others to it; those you changed yourself stay. Beside a landscape's *Houses*, the globe takes the
  land that goes with the style.
- **Your own, from what you made.** Make a town, a building or a landscape, colour it as you like, put materials on
  it, select it and press *Save Its Style* under *My Styles* (`agent.themes.capture`). A town in mixed styles has
  none to take.
- **Your own, written out**, best on top of another, which gives what you leave out:

  ```python
  agent.themes.save({"name": "Ash Town", "based_on": "TIMBER_FRAMED", "floors": [1, 2],
                     "colours": {"wall": ["#5B5754", "#6B6460"], "roof": "#2B2624"},
                     "town": {"tree": "DEAD_TREE"}, "land": {"kind": "VOLCANO", "biomes": ["VOLCANIC"]}})
  ```

  `colours` may have `wall`, `trim`, `glass`, `frame`, `sign`, `roof`, `street`, `pavement` and `yard`: a colour,
  several that houses pick from, a material's name (`"OLD_BRICKS"`), or `{"colour": "#FF2D7E", "glow": 5}`. New
  facades have `start` and `rules` (`agent.building.evaluate`). It is tried before it is kept: what cannot be built
  is an error, and `too_narrow` lists the widths of house it does not suit.
- **Sharing.** Each is a JSON file in a folder of your Blender's data (`themes.folder()`; `AGENT_STYLES` in the
  environment names another, such as one a team shares). *Write to a File* and *Add From a File* pass one on, whole.
  A .blend file carries the styles of yours that were used in it, so it can be changed on a computer without them.
- An agent does all of this but removing with `agent_styles`.

**Buildings of shared pieces.** `agent.building.modular` (*Modular Building* in the panel) puts a building together
from wall pieces one bay wide and one storey high, cut by the style's own rules, with corner pieces and a roof:

```python
block = agent.building.modular([(0, 0), (12, 0), (12, 9), (0, 9)], floors=4, style="ART_DECO")
```

Equal pieces are one mesh in all buildings of the file: 15 styles took 11 to 24 meshes for 98 to 217 pieces. So a
street of them costs an engine little, and a piece you change by hand changes in every building, and in those made
later. `building.pieces("ART_DECO")` (*Building Kit*) lays the pieces side by side to work on. The outline needs right
angles, and is fitted to whole bays, so a side can come out up to half a bay longer or shorter. `agent.kit` is
something else: plain walls, floors and stairs to put on a grid yourself.

### A town's districts

By itself a town is one kind of street throughout. With *Districts* (`districts=`) it has a market in the middle with a
church or town hall by it, shops round them, homes further out, a park, villas on one side, works on the other and
farms at its rim: a *Market Town*. A *Village* is smaller things with more fields, a *City* has towers in its middle, a
*Factory Town* more works. Works never stand beside villas or the hall; every seed lays the districts out otherwise.

![A market town, the same town with two of its districts made anew, its market, and its fields](img/districts.png)

| Kind | What stands there |
| --- | --- |
| `MARKET` | An open square: stalls, benches, a fountain, trees round it |
| `CIVIC` | One large hall with a tower, free on a paved square |
| `SHOPS` | Tall narrow houses wall to wall, a shop in each |
| `TOWERS` | Modern towers of 8 to 16 floors, free on paving |
| `HOMES` | The town's own houses, their gardens fenced behind them |
| `VILLAS` | Houses standing free in hedged gardens |
| `PARK` | Lawns, paths, benches and trees round a pond, a fountain or a bandstand |
| `WORKS` | Large sheds in walled yards with chimneys, tanks and crates |
| `FARMS` | A farmhouse and a barn among fenced fields |

Each is made anew by itself, and nothing else in the town changes, neither what you moved nor what you added. In the
panel, *Change Town > Districts* has a row for each: its name selects all of it, then come another one of its kind,
*Change District* (its kind, style and floors), and the lock for one you are pleased with. An agent has
`agent_town_district`, and Python:

```python
from agent import city

town = city.town((420, 340), districts="MARKET_TOWN", seed=6)
[(d["name"], d["houses"]) for d in city.districts(town)]    # Market, Civic, Shops, Works, Farms, Villas, ...
city.renew("Villas", "WORKS", town=town)                    # another kind of place on the same land
city.renew("Shops", style="GOTHIC", floors=(2, 3))          # the same kind with other houses
city.lock_district("Market")                                # not made anew until unlocked

# The shares of the blocks yourself, homes having the rest, and districts where you say.
city.town((500, 420), districts={"MARKET": 0.03, "PARK": 0.15}, places=[{"what": "WORKS", "at": (180, 90), "radius": 60}])
```

- A town of 250 houses takes about 6 seconds here, on four cores, and one district 0.1 to 4: building the houses'
  models is what takes time (*Different Houses*, `variety`).
- Other town settings (its lamps, trees or style) keep the districts that you changed or locked. Other streets,
  other districts or another seed have other blocks: it says so then, and asks before it drops them.
- What a district holds is in a collection of its own, and every object in it has its name in `agent_district`.
- In a place's style ("Styles of places", above) the shops, homes, villas, farms and the hall are all built in it, and its
  squares are paved as its pavements are. The works stay works, and so do the towers unless the style has some of its own
  (`NEON_CITY`, `ART_DECO`). *Change District* and `renew(style=...)` take any style, yours as well.
- The villages of a landscape have no districts; they stay as *Landscapes* above has them.

### Furnished rooms

*Create > Room* makes a living room, bedroom, kitchen, dining room, bathroom, study, tavern, library, classroom, shop
or hall, *Home* a whole flat, and *Furniture* one piece, in one of four styles (modern, classic, rustic, industrial).
Choose the size, how full it is and a seed; every seed is another arrangement.

![Six rooms made and lit with one call each](img/rooms.png)

```python
from agent import building, interior

interior.room("TAVERN", width=9, depth=7, seed=4)
interior.home(width=12, depth=9.5, bedrooms=2, style="CLASSIC")
interior.furniture("ARMCHAIR", style="RUSTIC", at=(2, 0, 0))

plan = building.floor_plan([(0, 0), (12, 0), (12, 9), (0, 9)], rooms=5)
interior.furnish(plan, ["LIVING_ROOM", "KITCHEN", "BEDROOM", "BATHROOM", "HALL"])   # or without: it chooses by size
```

- **It is laid out as people do it**: beds with their head to a wall, sofas facing the television or the fire, chairs
  pushed in, the cooker beside the counter, the sink under the window. Doors can open, nothing stands in another thing,
  and there is a way to walk to everything. What does not fit is left out, so a small room has less in it.
- **Everything is a thing of its own**, hung on the room: move a chair and it moves, move the room and all of it moves.
  Pieces that are alike share one mesh. A changed setting makes the room anew; when you moved something in it by hand,
  the panel says so and asks first.
- **You can see in.** The wall and ceiling towards you are not drawn, in renders and, with *See Into Rooms*, in the
  viewport. Turn *See In* off for walls that are there from both sides.
- **The lamps work**, and a mood dims them or turns them up.

### Light and camera

*Light & Camera*, in the same sidebar, lights the scene and finds angles for it.

**Moods**: golden hour, bright day, overcast, misty, blue hour, moonlight, cozy, dramatic, horror, neon, product shot
and portrait. Each is fitted to what the scene is about: its lights grow with the subject and stand as a photographer
would put them to the camera's side; in a room the sun comes in at a window and the room's own lamps take part, and
the exposure is measured. The sliders turn the light round, brighten, warm, add haze and set the lamps, at once.
*Remove Mood* puts back the world, lamps and view settings that were there before. Your own loose lights are switched
off meanwhile, not deleted.

**Shots**: *Suggest Shots* shows thumbnails; click one and the camera is there. Which shots depends on the subject: a
thing from its three-quarter view and from low down, a character from full figure to close-up, a room from its corners
and opened like a dollhouse, a landscape from where there is a view and never past its edge. Something in front of
the subject, or a wall, rules a place out. Your own camera is not moved: the shots have theirs.

```python
from agent import lighting, shots

shots.suggest(sheet="/tmp/shots.png")["shots"]          # numbered on one picture; subject="Chair" for one thing
shots.take(2)                                           # or by name: shots.take("Low Hero")
lighting.light("GOLDEN_HOUR")                           # after the camera: it is lit for the camera
lighting.light("GOLDEN_HOUR", direction=40, warmth=0.3, haze=0.2)
lighting.clear()
```

The exposure indoors is measured with a very small Cycles render, up to two seconds the first time. EEVEE shows less of
the light that walls throw back, so a room lit by its window alone is darker in it.

### Weather

*Weather*, in the same sidebar, makes it overcast, rain, thunder, snow, blow a blizzard or turn foggy over whatever the
scene is, a landscape, a town or your own models; *After the Rain* leaves the wet ground and breaks the clouds.

- **What falls** is before the camera wherever it goes, slants with the wind, stops at roofs and splashes where it
  lands. Rooms stay dry, and one sees it through their windows.
- **The ground** under the open sky gets wet, darker and shinier, with puddles on what is level and rings in them; or
  snow settles on it, on roofs, ledges and leaves, but not under them. Your own materials do this, without being changed
  for good; lakes and rivers are ruffled.
- **The sky** you have clouds over and its sun goes dim, at any hour and in any mood of *Light & Camera*; a scene that has
  no sky gets one. Lightning strikes far off and lights everything for a moment.

*Strength* sets it all; below it is each number of its own, with Blender's dots for keyframes beside them. To have a
storm come up, choose *Clear* and press *Keyframe*, go to a later frame and click *Thunderstorm*: once there is one
keyframe, each click makes another. Nothing is simulated, so any frame can be looked at first. After adding houses
or materials press *Fit Again*. The cross takes all of it away.

```python
from agent import weather

weather.make("RAIN", strength=0.8, wind=6, wind_from=300)   # degrees clockwise from north, which is Y
weather.make("CLEAR", frame=1)
weather.make("STORM", strength=0.9, frame=120)              # comes up over 120 frames
weather.change({"puddles": 1.0, "fog": 0.0})                # single numbers, from weather.SETTINGS
weather.refresh()                                           # after something was added or moved
weather.clear()
```

The number of drops does not grow with the scene, and a town takes three seconds or so to fit. Fog renders slowest, the
rest hardly slower than the scene itself. Things that move, and leaves, do not keep the rain off; materials linked from
another file stay dry and are named, and characters that are drawn rather than lit keep the look they were drawn with.

### Is it a good picture?

*Light & Camera > Is It a Good Picture?* looks through the scene's camera at a landscape, a town or a room, says what is wrong
with the picture in plain words, the worst first, and what helps.

![A canyon seen from a camera that was turned away, with three faults, and the frame that was found from the same place](img/composition.png)

- **Judge the View** renders the view small and measures it. *The camera*: a tilted horizon, next to nothing to see, the end
  of the ground, something in the way. *The light*: burnt out, too dark, no lights and darks, things that melt into what is
  behind them. *Where things lie*: nothing that draws the eye, or something at the edge that draws it out; a line through
  the middle; all on one side; even bands; an empty near ground. Set to *Selected*, the selected things are what the
  picture is of, and it also says whether they are hidden, cut off, too small, faint or outshone. One thing by itself before a
  backdrop is judged as a picture of that thing, not of a place.
- **Show the Sheet** opens the picture beside its lights and darks, what draws the eye, and what is near and far. An agent
  gets the same sheet, to judge by eye what no number tells.
- **Better Frame** turns the camera a little, levels it and brings the lens closer where that leaves less wrong, and leaves
  it alone where nothing is gained. It stays where it stands: for other places there is *Suggest Shots*. A camera that is
  animated or follows a constraint is not touched.
- **Walk Along** a curve or a road tells what somebody on foot gets to see: where nothing new comes into sight for more than
  90 m, where they are shut in, where a view opens, and where a landmark shows for the first time or is out of sight for
  long. The button beside each takes the 3D view there.

```python
from agent import composition

found = composition.evaluate(subject="Castle", sheet="/tmp/picture.png")
[(fault["what"], fault["says"], fault["fix"]) for fault in found["faults"]]
composition.reframe(subject="Castle")                  # apply=False only tells what it would come to
composition.walk("Road", watch="Castle", pictures="/tmp/way.png")["stretches"]
```

**What the score is.** 100 less the points of each fault: it is about faults that can be measured, and a picture without
any is not yet a beautiful one. It has not been compared with what people like. How it was checked: 14 views of seven
scenes (mountains, hills, a volcano, islands, a canyon, a town, a tavern) were each spoiled in up to six ways: tilted, turned to
the sky, lifted off the ground, blocked, burnt out, darkened. All 80 were given the right fault, and none of 42 unspoiled
views one of these that it did not have. Those scenes also served to set the limits, so expect a little less of others: of the
three that were added last, 34 of 36 were right at first, before the rule for dark pictures was changed. *Better Frame* was
tried on 18 views of six of the scenes. It left them all alone as they were; turned away and tilted, it found for each a frame
that a fresh render scored 18 to 52 points higher. A higher score is not always the better picture: one of those frames hid the
end of the ground, but cut the tops off the trees.

In a window it renders with the scene's own engine. Without one, or without a graphics card, it uses Cycles, as EEVEE takes
minutes there: about 8 seconds for a view of a landscape, 15 for a better frame.

### Characters

For a finished heroine in one step see `figure` under [Working by hand](#working-by-hand); what follows makes figures of many kinds.

*Create > Character*, *Hair* and *Clothes* make a whole dressed anime figure. In Python there is more to set:

```python
from agent import hairstyle, hero, skin

made = hero.base_character(style="ANIME", height=1.6, face={"jaw": 0.3, "eye_height": 1.1})
body, rig = bpy.data.objects[made["mesh"]], bpy.data.objects[made["armature"]]
hero.proportions.set(body, heads_tall=6.5)       # 2.5 is a chibi, 8 a hero; {"legs": 1.1} sets one part
hair = hairstyle.build(body, style="TWIN_TAILS", bangs="PARTED")
skin.attach(hair, rig)
hero.looks.shade(body, skin=(0.93, 0.68, 0.56))  # what suits each surface's colour: shadow, outline, shine
```

- **The head** (`style="ANIME"`) is made for drawing: large eye openings and a small mouth in rings of quads, a point of a
  nose, a pointed chin, simple ears. It has eyes in layers, lashes, lid creases and brows that follow the face, and
  takes the same face shapes, expressions and lip sync as any template head. `style="BASE"` is the plain one.
- **The mouth** shows a dark inside with teeth and a tongue when it opens, drawn flat behind the lips (`hero.drawn.mouth` sets
  the colours, or leaves out the teeth). For a modelled one take it off with `hero.drawn.erase(body)` and use
  `lipsync.mouth_interior`.
- **Proportions** lengthen, widen or enlarge the parts of the body along their bones. The skeleton, the shape keys, the
  eyes, and the hair and clothes it wears go along, and it can be set again at any time.
- **From drawings**: mark where the chin, eye corners, shoulders, knees and so on are, in one view or several, and
  `hero.marks.fit(body, marks)` finds the proportions and sliders that put them there in all of them at once. It draws nothing,
  and hair, a skirt or a hat do not mislead it. It says which marks contradict the others. `hero.marks.names(body)` lists
  what can be marked. `hero.fit.to_concept(body, concept, marks=marks)` starts from there and goes on to the outline.
- **Joints** keep their thickness. The skin of the shoulders, elbows, hips and knees has shapes the bones bring on, so that a
  bent knee is not thin and a raised arm does not stretch the shoulder. `rig.joints.correct` gives them to any skinned
  mesh, and `rig.joints.follow` to what is worn on it. They are exported as other pose drivers are.
- **Clothes** are cut and draped on the figure as it is built, then fitted over one another: `garment.layers.clear` presses
  cloth out where the skin or a shirt is too near, and `garment.layers.tuck` draws in what is covered, as far as it would come
  through in a set of poses. `garment.layers.check` counts what still shows. `hero.outfit.fit` does it all.

### People who do things and talk

Select a person and open *People* in the same sidebar. Each button is something to do: press it, then click in the view where
they go, what they sit on or whom they wave at. The next one comes after that, and so a list grows.

![Two people talking in a living room, with what one of them does listed beside it](img/people.png)

- **Go To** finds a way round the furniture, through doors, which they open, and up stairs. It can be a stroll or a run.
- **Sit On** a chair, a sofa, a bench or a bed: they walk there, pull a chair out from its table and in again. **Get Up** comes by
  itself when they are to go on.
- **Pick Up** and **Put Down**: they bend down to what lies low, take what is large in both hands, and carry it along.
- **Wave At**, **Point At** and **Look At** follow what they are for when it moves. *At the Same Time* waves while they walk.
- A step that cannot be done says why, and the others go on without it. Click on a step to change, move or remove it.
- *Update* appears when something they have to do with was moved since: it finds the way anew.
- *Put It Back* appears when somebody was deleted who had moved something or spoken: it goes back to its place, and their
  voice goes too. In a script, `people.update()` does both.

The movement is ordinary keyframes: it plays, renders and exports as any animation does. *Clear* puts everybody and
everything back as it was. *Keep as Keys*, under *More*, ends the list and leaves the keys, to change them by hand.

It works with any character that has a human skeleton, whatever its bones are called. Lips and blinking need a face that has
shapes for them, as those of the *Create* panel have, or one with ARKit's.

**Talking.** Type what they say and press *Say It*, or press the microphone and say it yourself, or take a sound file. The lips
move to it, the eyes are on whom they speak to, who looks back and nods now and then, and the hands go along. Who answers
waits for the other to finish. The lines are sounds in Blender's *Video Editing* and are kept in the .blend file, so it plays
on other computers too.

The voices have to be set up once: *Set Up the Voices* says what is downloaded (about 200 MB, 290 MB on the disk, in
`~/BlenderAgent/speaker`) and the licences to agree to. Or in a terminal, from the source tree:

```bash
python3 scripts/modules/agent_speaker setup
```

They are the voices of [Kitten TTS 2 Mini](https://huggingface.co/KittenML/kitten-tts-2-mini) (KittenML), and
[eSpeak NG](https://github.com/espeak-ng/espeak-ng) knows how words are pronounced. They speak 15 languages, without a graphics
card or an account, in a program of its own beside Blender; nothing that is typed or recorded leaves this computer. A line
takes about half as long to make as to say. That program takes some 300 MB of memory, and is put away after ten minutes
without a line. Without it the lips move all the same, and nothing is heard until it is there.

```python
from agent import people

people.do("Anna", "SIT", "Armchair")
people.script("Ben", [{"do": "GO", "target": "Anna"}, {"do": "WAVE", "target": "Anna", "together": True}])
people.talk([{"person": "Ben", "to": "Anna", "text": "Good morning! Did you sleep well?"},
             {"person": "Anna", "text": "I did, thank you."}])
people.voice("Anna", "Serena")                                  # agent.speech.voices() lists them
people.film("/tmp/talk.png")                                    # a few frames of it, to look at
people.change("Ben", 0, settings={"pace": "RUN"})               # the first step, another way
people.clear("Ben")
```

People go round somebody who stands or sits in their way, but two who are both walking do not dodge each other. A
recording fits the lips best with its words typed.

### Breaking things

*Break*, in the same sidebar, breaks what is selected: a wall, a window, a crate, a vase, a statue, or an empty with a whole
building under it.

- **Hit** and **Blast**: click on it where that is. A wall gets a hole and stands, or comes down if too little is left to
  carry what is above.
- **Drop**: it falls and breaks where it lands. **Collapse**: it gives way at the bottom and comes down on itself.
- **Ram**: something that is animated goes through it, such as a car or a ball. Select that first and then, with Shift, what
  it breaks.
- **Only Pieces**: no movement; do with the pieces what you like.

How it breaks goes by what its materials are called: stone and concrete in rough lumps, bricks along their joints, panes
in a web around the blow, wood in splinters, pots in shards, ice in blocks; metal and cloth only come apart into the parts
they were made of. *Breaks Like* says otherwise. Broken faces get a material of their own, the outside keeps what it has.

It breaks at the current frame. Until then the whole is seen, so there are no cracks to notice beforehand. The movement is
ordinary keyframes, with nothing to simulate again, and the same settings always give the same break. If too little comes
off, raise *Strength*; *Keep These Pieces* tries another blow quickly. *Mend* takes it all away: the original was only
hidden.

**For a Game** writes it for Unreal, Unity or Godot, with its materials as pictures: as an *Animation* that plays there as it
does here (one model with a bone for each piece), or as *Loose Pieces* with colliders for the game's own physics. A file
`<name>.pieces.json` beside them has each piece's weight, friction and joints, with the blow that breaks each joint.

```python
from agent import breaking

broken = breaking.smash("Wall", "HIT", pieces=200, at=(0, 0, 1.5), frame=20)["broken"]
breaking.film(broken, "/tmp/wall.png")                          # four frames of it, to look at
breaking.simulate(broken, "BLAST", strength=2)                  # the same pieces, another way
breaking.smash("Tower", "COLLAPSE", pieces=600, seconds=6)      # an empty: all that is under it
breaking.export(broken, "//wall", target="UE5")                 # or what="PIECES"
breaking.mend(broken)
```

A wall of 150 pieces takes a few seconds, a building of 700 about half a minute. Pieces do not bend, and there is no dust.
The files were read back and checked here, but not yet in the engines themselves.

### Check and fix

*Check & Fix*, in the same sidebar, looks over the whole scene or what is selected and lists what is wrong with it,
worst first, in plain words. The button under each mends it (*Fill Them*, *Turn Them Round* ...), the arrow beside it
takes you there with the faces selected, and the cross says that it is meant to be so. *Fix All* mends everything whose
fix cannot take away something you meant; what may be meant (a floating object, a stray part, an open edge) has its own
button and waits for you.

- **It finds** holes, faces inside out or there twice, hidden walls, unjoined edges, loose points, stray bits, smeared
  or faceted shading, missing pictures and UV maps, scales that are uneven, mirrored or not applied, models a hundred
  times too large or small, copies in the same place, flickering and floating objects, origins far away, too many
  triangles, and scenes without a camera or a light.
- **Say what it is for**: *Pictures*, *A Game* (what the engine's importer would trip over, with your limit of
  triangles) or *3D Printing* (one closed solid, with walls thick enough for your printer).
- **It judges what you see**, modifiers included, and says when a fault comes from a modifier and cannot be mended in
  the mesh. Nothing is changed until you press a button, and Undo takes a fix back.

```python
from agent import checkup

report = checkup.look()                     # or look(["Chair"], use="GAME", budget=20_000)
for found in report["findings"]:
    print(found["object"], found["title"], found["fix"])
checkup.fix("SAFE")                         # or "HOLES", or one finding's id: "HOLES:Chair"
```

### Sending a scene to a game engine

*Send to Game Engine*, in the same sidebar, keeps a level in Unreal, Godot or Unity the same as the scene: change
something in Blender and see it change in the engine, without exporting again. Choose the engine and the folder and press
the button. The first time it writes everything, after that only what changed. With *Send As I Work* it sends a moment
after each change, until you close the file; with *Send When Saving*, whenever you save.

- **What goes**: every mesh you see, once however often it stands there; where each of them is; armatures with their
  meshes and actions; and materials. To Godot and Unity also lights and empties. Cameras, fog, hair and particles do not,
  nor what is hidden in renders, nor keyframes of objects; the answer names what was left out.
- **What a change costs**: moving a tree sends where it is, a new colour sends that material, sculpting a rock sends the
  rock. A 400 m landscape with a village, 20,000 plants and 35 materials takes 4 s the first time and 0.8 s with nothing
  changed. Names stay as the engine first got them when you rename something in Blender.
- **Materials** go as colours, numbers and image files, each in the slot it has in Blender. Leaves and the like stay cut
  out by their picture, and an anime character's eyes and face keep their pictures, lit by the engine like the rest.
  Materials that only Blender can draw (noise, wood, brick, wear along edges, so most of the materials made here) are
  drawn onto pictures for Godot and Unity, model by model: colour, bumps, how rough and how metallic, glow, and what is
  cut out. That takes seconds for a model, once; it is done again only when something that shows on it changes. The
  models go first, in one colour, and the pictures follow while you go on working. *Materials* in the panel says how
  fine they are: 256 pixels per metre up to 2048 wide, half or twice that, or none. A furnished room takes most of a
  minute, a 100 m landscape one or two. Copies of one model get one look: leaves whose colour differs from tree to tree
  get the mean. A model's own UV map is used where its faces lie on it apart; if not, the copy that is sent gets
  another. Your scene is not touched. To Unreal such materials go as the picture beneath those nodes, else as one
  colour, and the answer lists them under `approximate`: bake the ones that matter (*Pictures for a Game...* in
  *Materials*, or `texture.bake.bake_channels`).

**Godot (4.3 or later) and Unity (2021.3 or later).** The folder is your project's. The level goes to `blender/<name>` in it
(Unity: `Assets/Blender/<name>`), as one file to drag into a scene: `<name>.blenderlevel`. Everything stands under its
name in Blender there. The first time, a small link for the editor is put into the project (`addons/blender_link`, or
`Assets/BlenderLink`; MIT licensed, so that it can stay in your game's repository). While the editor is open it takes in
each send within a second or two.

- **What you change where you use the level stays**: nodes you moved, added or gave a script in your scene, as with any
  imported model. In Godot a material that you changed in its file stays too, and the panel names it. In Unity put a
  material of your own on the thing instead: those of the level are Blender's.
- **Lights** are as strong as Blender shows them where an engine's own units allow it. In Unity, take its *Directional Light*
  out of the scene when Blender has a sun, or you have two. Area lights become wide spots (Godot 4.8 has them as they are),
  and with Unity's HDRP how bright it looks depends on its exposure.
- **Solid**: one can walk on the models and bump into them, or, where a model has collision of its own, into that. What one
  object scattered in great numbers, such as grass, is not solid. In Godot it is drawn as one (`MultiMesh`); in Unity each
  is a game object of its own.

**Unreal.** The folder is any you like. *Copy Command* gives the line to type in Unreal's Output Log with the level open,
which takes what was sent. With *Watch*, typed once, Unreal takes every later send by itself.

- A landscape's ground becomes an Unreal landscape. Lights stay behind.
- **World Partition**: things are put together in squares of 128 m, each an actor of its own that Unreal streams in and
  out. Only the squares that changed are loaded and saved.
- **What you do in Unreal stays.** What was moved, added to, deleted or given another material there is left so, and the
  panel names it, also when Blender has changed the same thing since. *Take Blender's Instead* gives the command that
  overwrites it. No asset is ever deleted; what the scene has no more is listed as `unused`.

```python
from agent.export import sync

sync.send(engine="GODOT", folder="/games/harbour", name="Harbour")   # the first time; later just send()
sync.send(engine="UNREAL", folder="//unreal", name="Harbour")
sync.send(dry_run=True)["sent"]                   # what would go
sync.send(options={"Hero": {"lods": False}})      # how one thing is exported, as export_asset takes it
sync.send(detail="HIGH", patience=30)["waiting"]  # finer pictures of materials, for 30 s; call again for the rest
sync.status()["answer"]                           # what the engine took, and could not do
```

`tools/agent/unreal/sync.py` does the Unreal side without a window, for a build machine: `take(folder,
"/Game/Maps/Harbour")`.

### Playing the scene

*Play Your Scene*, in the same sidebar, opens the scene as a small game: you walk about in it at eye level, walls and floors
are solid, doors open, small things can be pushed, picked up and thrown, and what is brittle breaks. Press *Play*. The first
time that takes a minute or so, as the materials are drawn for it; after a change in Blender, *Update* takes a moment and
leaves you where you stand.

It runs in [Godot](https://godotengine.org), a free game engine, 4.4 or later. If there is none on your computer, *Get
Godot...* downloads it (about 70 MB, from Godot's own releases) once you agree; *I Have Godot...* points to yours. The scene
does not leave your computer, and nothing in it is changed.

| Keys | Do |
|---|---|
| **W A S D**, mouse | Walk, look around; **Shift** runs, **Space** jumps, **C** crouches. In deep water you swim |
| **E** | Open or shut a door, pick something up, put it down |
| Click | Hit what is before you, or throw what you hold |
| **F** | Fly through everything, and back |
| **R**, **H**, **Esc** | Back to the start, the keys on the screen, let go of the mouse |

A game controller works too.

![A bedroom made by the Create panel, as one sees it in the game: a vase before a round mirror, which shows the armchair and the lamp behind one](img/play.png)

- **What each thing does** follows from its name, shape and material. What is called a door and is shaped like one turns on
  its hinge. What is smaller than 1.7 m, lighter than 30 kg and stands on something is loose. Glass and crockery break at
  a knock, wood and stone need more, into the pieces that `agent.breaking` cuts. One walks through leaves and grass, not
  through trunks. The last row of the panel names what is selected and says otherwise of it: *Stays*, *Opens*, *Can Be
  Pushed*, *Breaks*, *Walk Through*. *Begins Here* starts the game at an object.
- **Where it begins**: at an object called *Player Start*, else at the camera, else at a free place. Or where you are looking
  from in the 3D view, at the 3D cursor or at the active object.
- **Sky and light** are the scene's. Without a lamp or a sky of its own it is played by daylight.
- **It is not the render**: flat mirrors show the room, but other reflections are simpler, and glass is thin. Weather is a
  grey sky only: rain does not fall, and the ground gets neither wet nor white. Smoke and hair are left out, and what is
  keyframed or simulated stands still.
- **The project** is in `play` in BlenderAgent's folder, one for each scene. For a game of your own, send the scene to a
  project of yours with *Send to Game Engine*.

An AI plays it with `agent_play`. It says where to go, and the player walks there as a person would, around the furniture
and opening doors on the way. That shows a place at eye level, and proves that one gets through it:

```python
from agent import play

play.start()["doors"]                           # what opens; also: loose, breaks, waiting, failed
found = play.act("WALK", to="Sofa")             # or a point (x, y, z)
found["ok"], found["why"], found["stuck_at"]    # whether it got there; if not, why, and what was in the way
play.act("USE", "Front Door")
play.act("HIT", "Window")["now"]["broken"]
play.act("PICTURE", filepath="/tmp/seen.png")
play.mark("Vase", "STAYS")                      # then play.start() again
play.stop()
```

### Materials

*Materials*, in the same sidebar, shows 39 finished materials as pictures. Pick one and press *Put on Selected*; in Edit
Mode it goes on the selected faces. Then change it with sliders: its colours, how worn, tarnished, cracked or
polished it is, and under *Weather* the dirt, dust, moss, water and snow on it.

![Twelve materials: six ready ones, and one brick wall in six kinds of weather](img/materials.png)

- **No UV map and no pictures are needed.** The patterns are worked out in space, in metres, so a brick is as large on
  a chimney as on a town hall. Metal and stone fit themselves to the size of what they go on, wood runs along
  its longest side, snow and dust lie on top, dirt gathers in the corners and paint chips at the edges.
- **From a photo**: *From a Photo...* makes a material of any picture of a surface. The light on it is evened
  out, its edges are cut so that it repeats without a seam, and light and dark become relief. Say how wide the piece
  is in life. It works best with a photo taken straight on, in the shade; a wall taken from the side can be
  straightened by its four corners (`corners`, through Python or an agent).
- **One material, many objects**: a change shows on all of them. *On 5* beside its name gives what is selected its own.
- **For a game**, *Pictures for a Game...* bakes what it looks like to colour, roughness, metal and normal pictures,
  as engines cannot read Blender's patterns. The glow of lava and what is seen through glass are not in them.
- What costs render time (worn edges, moss, dirt) costs nothing while its slider is at 0. The first look in EEVEE waits
  for Blender to compile the material, once for each.

```python
from agent import materials

made = materials.make("MOSSY_STONE", {"moss": 0.4, "wet": 0.3}, on="Statue")
materials.change(made["material"], {"snow": 0.5})
materials.make("WORN_PAINT", on=door, faces=[4, 5])
materials.from_photo("wall.jpg", width=2.5, on="House", corners=[(0.1, 0.2), (0.9, 0.1), (0.9, 0.95), (0.1, 0.8)])
materials.to_pictures("Statue", out_dir="textures", size=2048)
materials.describe("STONE")                 # its settings; without a name, all there are
```

### Animals

A model of a four-legged animal, bought, sculpted or made of a picture, gets a skeleton and walks. Select it and
open *Animal* in the 3D view's *Agent* tab: *Give It a Skeleton*, then *Walk*, *Trot*, *Pace*, *Canter*, *Gallop* or
*Stand*. *Create > Animal* makes a plain dog, cat, horse, cow, deer or bear to start from. An agent calls
`agent_animal`; in Python:

```python
from agent import animal

made = animal.rig(bpy.data.objects["Fox"], "DOG")  # the kind most like it; told from its legs if left out
rig = bpy.data.objects[made["armature"]]
animal.gait(rig, "TROT")                           # a loop, at the speed that suits its size
animal.gait(rig, "WALK", speed=0.8, in_place=False)  # going on over the ground
```

- **The model** stands on its four feet, legs apart, in one object, any size and facing any way. Its feet, the
  slices of its legs, the line of its back and the way to its nose and its tail's tip give the joints; the kind
  gives what a skin does not show. A tail may stand up, reach back or hang, also to one side.
  `rig(joints={"stifle_l": (x, y, z)})` puts one right.
- **The skeleton** has 30 or so bones that move the skin, those of the belly and ribs among them, and controls: a box at
  each foot, a ring to lift its heel, balls the knees and elbows point to, and a box for the body, which moves
  while the feet stay. Turn the back's, neck's, head's, ears' and tail's bones themselves (*Pose It*).
- **The gaits** key those controls, one stride as a loop that goes on for ever. Which foot lands when is the gait;
  stride and pace follow from the legs' length, as in real animals, so a cat's steps are quick and a horse's long.
  Feet on the ground stay exactly where they are, the trunk sinks as far as the legs need, and the back bends as a
  cat's or a horse's does. Without `in_place=False` it stays in its place, for games: the action's `agent_speed` is the
  speed to move it at.

### Recipes

When something came out well, it can be kept: `agent_recipe_save` takes the numbers of the requests that made it (the
bridge remembers what worked, so no code is sent twice), says which numbers in them are settings, and gives it a name.
`agent_recipe_make` then makes it in one call, with other settings, in any file, and changes one that is there. A
person has them in the **Recipes** panel (3D view sidebar, *Agent* tab), with a picture of each, and sliders for the
one that is selected. In Python:

```python
from agent import recipes

recipes.steps()                                   # what worked so far, numbered
recipes.save("Market Stall", steps=[4, 5, 7], about="A stall with a striped awning",
             settings={"width": {"low": 1, "high": 8}, "rows": {"default": 3, "low": 1, "high": 9}},
             edits=[("range(3)", "range(rows)")])  # "width = 2.0" in the code is that setting's default
made = recipes.make("Market Stall", {"width": 3.5}, at=(4, 0, 0))
recipes.change(bpy.data.objects[made["object"]], {"rows": 5})   # made again where it stands
```

A recipe is **tried before it is kept**, in a separate Blender: in an empty file, twice over, beside something that is
none of its business, and with each setting at the ends of its range. So one that needs something from the old file,
clears the scene, reaches for `bpy.data.objects` as a whole or cannot be made twice is refused, with the line; and a
setting that changes nothing, or fails at an end of its range, is told. Names of things already in the file do not
get in a recipe's way.

Each recipe is one Python file with its settings at the head, in `agent_recipes` in Blender's user data folder (or
where `AGENT_RECIPES` in the environment says). Reading the list runs none of them, and a .blend holds only a
recipe's name, never its code. Making one runs its code: put only recipes there that you trust.

### What is where, and what fits

An agent that places things by guessed numbers puts chairs into tables. `agent_scene_map` tells it in one answer what
is where and what is free, and `agent_find_space` where a thing fits. In Python:

```python
from agent import scenemap

seen = scenemap.survey()                              # seen["items"], seen["floors"], a plan at seen["filepath"]
scenemap.survey(near="Table", reach=2.0)              # only what is around the table
scenemap.fit("Sofa", against="WALL", place=True)      # its back to a wall, and put there
scenemap.fit("Vase", on="Bookcase")["spots"]          # where on the shelves there is height for it
scenemap.fit((1.2, 0.6, 2.2), against="WALL", front=0.7)  # a wardrobe's size, with room for its doors
```

- **`items`**: each thing with its place, its size along its own axes, what it stands on (or hangs from), and what is
  next to it, how far off and which way. A rig with its figure, a made house or an imported chair's parts under an
  Empty are one thing; four or more alike are one entry. The numbers are those on the plan.
- **`floors`**: all that can be stood on, table tops and shelves too, with how much of it is free, how high, and the
  largest empty rectangles. The inside of a solid thing, a wall or a lake is no free place.
- **The plan** is seen from above, with metres along its sides, and cut open under a ceiling; free floor is blue.
- **`fit`** looks for places square to the walls (whichever way the room is turned) that are level, clear on all
  sides and high enough. It tells how far it is to what is on each side; when nothing fits, `why` tells the largest
  place there is. A thing's front is its -Y side. Grass is not in a house's way; trees are.

### Checking an animation

One screenshot does not show whether an animation is good. `agent_film_strip` draws many of its frames in one
picture and measures every frame; in Python:

```python
from agent import filmstrip

seen = filmstrip.strip("Hero")                  # seen["filepath"], seen["problems"]
filmstrip.strip("Hero", frames=[14, 15, 16, 17])  # the frames of a problem, close together
filmstrip.measure("Hero", action="Run")["ok"]   # only the numbers
```

- **The picture** has a cell for each frame. The floor's lines stay where they are in the scene (under a figure that
  walks on the spot, they run by as the ground would), so a foot that stands stays by its line. A blue dot is a
  foot that stands, an orange one a foot that slides, an orange ring a joint that jumps or shakes. The time line
  under the cells shows when each foot stands, and when something goes wrong.
- **`problems`**, the worst first, each says what, where, when and how much: `SLIDE` (`agent.mocap.foot_lock` holds a
  foot still), `TWITCH` (one frame out of line), `JUMP` (from one frame to the next), `SHAKE` (`agent.mocap.smooth`
  calms it), `STEPS` (the pose holds and jumps), `UNDER` (the ground) and `LOOP` (the last frame of a cycle is not its
  first). What is too small to see for the figure's size is left out, and so is what is fast all along.
- **Every frame is played** as the scene has it, so constraints, drivers, NLA strips and physics count. A humanoid's
  and an `agent.animal`'s feet are known; name another rig's with `feet=[...]`.

### The chat

Talk to the AI without leaving Blender: open the 3D view's sidebar (`N`), *Chat* tab, type what you
want and press Enter (Shift+Enter begins a new line). It works in the file you have open, and you see
the scene change while it does.

![The Chat tab](img/chat.png)

(The answer in this picture was written for it.)

The chat runs your own [Claude Code](https://code.claude.com/docs/en/quickstart), with the account you
signed in to it. Install it and run `claude` once in a terminal to sign in; the tab says so when it is
missing or signed out. BlenderAgent asks for no key and keeps none. What you type, the pictures you add
and what the tools tell about your file go to Claude, as they do when you use Claude Code.

- **"This" and "here"** are what you have selected or drawn on the model (below). With each message goes
  a line about the file: its name, the mode, the frame, and what is active and selected.
- **Pictures**: the button beside *Send* adds photos or drawings of what you want.
- **Speaking** instead of typing: hold F8 and say it (below).
- **What it did**: under each answer stands what is different in the file, measured and not taken from
  what the AI says. The arrow beside your message goes back to how the file was before it, for the last
  six messages; what you did yourself since then is undone too, and Ctrl+Z brings it back. An answer
  that changed something is also one step of Blender's undo.
- **It asks first** before it runs code it wrote itself, writes files to a place of its choosing, or
  spends money: *Allow*, *Don't*, or *Allow in This Chat*. Its other tools only make and change things in
  the file. It has none of Claude Code's own tools, so it does not read your files or run commands
  unless you allow code that does.
- **Stop** ends an answer, and what was done stays. A message typed while it works is sent when the
  answer is there.
- **The gear** has the model, whether it asks, and where the two programs are when they are not found.
  The same settings are in the add-on's preferences.

The conversation is kept for *Go On with the Last Chat* after Blender was closed, in
`portable/datafiles/agent_chat` and among Claude Code's own conversations, never in the .blend file.
Claude Code runs in that folder, so settings that came with a downloaded project do not reach it. It is
put away after a quarter of an hour without a word, and takes the conversation up again with the next
message.

**Speaking to it.** Hold F8 anywhere in Blender, say what you want, and let go: it is written down and sent.
A tap on F8, or the button beside *Send*, listens until the next one, or Enter; Esc forgets what was said. What
was understood so far is shown over the 3D view, in the tab and in the status bar while you speak. In the
gear, *Hold to Speak* is another key, and with *Send What Was Spoken* off the words go to the text box, to be
read first. One go is three minutes at most.

![Speaking to the chat](img/speak.png)

It has to be set up once: the first press shows what is downloaded (about 710 MB, 800 MB on the disk, in
`~/BlenderAgent/listener`) and the licences to agree to. Or in a terminal, from the source tree:

```bash
python3 scripts/modules/agent_listener setup
```

The words are recognised on your own computer, without a graphics card or an account, by the model
[Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra) (Moondream and NVIDIA) run by
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), in a program of its own beside Blender. Your voice is never
sent anywhere or written to a file; the words go to the chat as if you had typed them. It knows 25 European
languages and finds out by itself which one is spoken. It takes about 1 GB of memory while it runs, and is put
away after five minutes without a word; the first words after that wait two or three seconds longer. On Linux
it records with `parec`, `pw-record` or `arecord`, one of which desktops come with. On macOS and Windows the system
has to allow Blender the microphone, and says so.

### Showing the AI what you mean

"Make this part rounder" works when the agent can see which part. Select faces in Edit Mode, or press
*Draw on the Model* in the Agent tab's *Show the AI* panel and circle a part, cross it out, draw an
arrow to it or write by it (it is Blender's Annotate tool, set to draw on surfaces). Then ask.

The agent calls `agent_pointed_at`, which gives it your 3D view as a picture, with the selection in
orange and each drawing numbered, and what they mean in data: the objects and the faces inside a
circle, what an arrow goes from and to, the part names, the place and the size. In Python:

```python
seen = agent.pointing.look(picture="/tmp/view.png")
seen["summary"]                            # "Note 1: a red circle on Chair (31 faces)."
for obj, faces in agent.pointing.target():  # the faces meant: indices into obj.data.polygons
    ...
agent.pointing.clear_notes()                # once it is done
```

- The faces are those of the object itself, before its modifiers, and a copy gives the faces of what
  it is a copy of.
- A drawing is read through the view it was drawn in, even after you turn the view (the add-on
  remembers it for the session). In a file opened later, one that no longer shows is read square on.
- A circle round a whole object means that object, not the ground or wall behind it.
- Nothing is sent anywhere by drawing: the agent asks for it, and looking changes nothing.
- Without a window it works from the view saved in the file, or from the camera.

### The spend gate

Paid image-to-3D calls (Meshy, Tripo) go through a gate that Claude Code runs before every Meshy
or Tripo tool call: a PreToolUse hook on `mcp__meshy__*` and `mcp__tripo__*`, installed in
`~/BlenderAgent/install/spend` and registered in `~/.claude/settings.json`.

- **Reserve first.** A generation goes through only when it matches a live reservation from
  `agent_spend_reserve`. The reservation checks each input picture's framing, refuses an input
  already paid for (and gives where its result was saved), and checks the caps. It allows one
  call and expires after an hour. After downloading the result, `agent_spend_result` records
  where it is.
- **The caps.** Tier 3 (filler props): 1 generation, with no paid retries. Tier 2 (modular and
  midground): at most 2 per asset. Tier 1 (hero parts): at most 3 part calls per hero. One paid
  regeneration per polish loop. $5 a day and $50 a month.
- **A refused reservation names its fallback:** `LOCAL_OR_TRIAGE` (Tier 3: use the local
  generator, `agent_generate_3d`; the asset is queued for triage), `FREEZE_BEST_SEED` (Tier 2: keep the best
  generation and polish it locally) or `MANUAL_REVIEW` (Tier 1: queued for review in the triage
  app).
- **The breaker.** A call that would pass the day's or the month's cap trips it, and every paid
  call is then refused (`BLOCKED_UNTIL_UNLOCK`) until it is unlocked from a terminal:
  `python3 ~/BlenderAgent/install/spend/spend.py unlock --reason "checked the day's calls"`.
  `spend.py status` and `spend.py history` show the spend. `unlock` refuses to run without a
  terminal, so an agent's shell cannot unlock it.
- **It fails closed.** Free calls (balances, task status, downloads) pass. Every other tool of the
  two services is denied, and so is every fault, such as a missing or corrupt ledger. UV, remeshing,
  retexturing, rigging and text-to-3D never go through a paid service.
- **Updating it.** `install.sh` installs the gate once. After that, replacing it needs a
  terminal: `python3 tools/agent/spend/spend.py install`, from the source tree.

### Working by hand

Generators give what they were written for. For the rest, a model that can see can work as an artist
does, with `agent.hand`: look, put a stroke where it belongs, look again. Over MCP these are
`agent_hand_look`, `agent_hand_do`, `agent_hand_undo`, `agent_hand_film` and `agent_hand_guide`.

```python
front = agent.hand.look(view="front", at=(0, 0, 1.5), across=0.4)     # a picture with pixel numbers
side = agent.hand.look(view="right", at=(0, 0, 1.5), across=0.4)
agent.hand.do([                                                       # pixels of the front picture
    {"do": "block", "outline": [[384, 150], [560, 330], [384, 620]], "side": [[300, 180], [540, 300], [330, 610]],
     "side_view": side["view"], "mirror": "X", "name": "Head"},
    {"do": "sculpt", "brush": "SMOOTH", "path": [[320, 400], [450, 400]], "width": 60, "on": "Head"},
    {"do": "paint", "path": [[430, 372], [470, 360], [505, 376]], "width": [3, 12, 2], "colour": "#2a1c2e",
     "mirror": "X", "on": "Head"},
], view=front["view"])
agent.hand.undo()                                                     # the whole call, exactly
```

- A view is kept under its name, so a pixel read off its picture means the same place in the next
  call, whatever has been made since. `box` looks closer at a part, as a view of its own, and
  `also=["right", "back"]` draws other sides small beside the picture.
- `places_at` says which places in the world lie under pixels of a view, and `pixels_at` where places show
  in it: for what you build with other code and put into the picture.
- `do` takes 57 kinds of step and answers with the new picture from the same view: draw, block in,
  sculpt, `bend` a joint, cut and join faces, fit a `band` round a waist or a cuff, run a `trim` or a
  row of buttons along an edge, hang `cloth` in folds, paint, place, scatter, and `coat` a form with
  leaves, feathers, scales or grass that take its shading and colours.
- For a character, start from the step `figure`: a finished young woman in a costume of many layers, with face, hair, materials and a
  skeleton, in about three seconds. Eight palettes, or a colour for each part and for each garment, three lengths of hair and of skirt, six moods, ten stances and
  what is left off make her someone else; what only she has is then drawn on her. Her hair hangs and her skirt goes round her legs in
  every pose by themselves. `agent.hand.guide("portrait")` is a whole picture of her, with a staff in her hand,
  as five lists of steps that run as they stand.
  She was drawn with these same tools; `hand/data/LICENSES.md` says what she is made from.
- For landscapes, start from `agent.hand.guide("valley")`: a finished river valley as five lists of
  steps that run as they stand on an empty file, in a minute or two, and are then changed. The tests
  run it from the guide.
- One step each makes a `cliff` from its foot and its skyline, a `river` with its bed, its flow and its
  banks, `fir`s, broad `tree`s and bushes, and a `meadow`. Below those, `land` raises, lowers and
  levels a ground, `rock` hews a drawn form into sharp blocks, `water` fills a hollow and mirrors what
  stands round it, `bank` gives it a shore, `fall` lets water down a cliff, `sky`, `cloud` and `light`
  make the air and the sun.
- `hair` makes a fringe, a side or the back of a head of hair in one step from its parting and the tips of its
  locks. Neighbours share their border down to where they part, so no scalp shows.
- `finish` gives a thing the look of what it is made of, as studios for anime-style games do it by
  hand: skin, cloth, silk, leather, metal, gems, hair with its ring of light, rock, things that
  glow. Each gets its own tint in the shade, darker corners, light edges, shine and line.
- `pose` stands a figure that has a skeleton (from `figure`, `agent_create` or `agent.hero`) in one of ten
  stances, and pulls a hand, a foot or the head to a pixel. What it wears comes along, and can still be
  touched up where the picture shows it; `clear` then takes hair out of a sleeve, or a skirt off a thigh.
- The mode `LIT` draws the scene as a game would show it, with sun, cast shadows, haze, mirroring
  water and glow. It needs no graphics card, and `light` puts the same light into the file. The step
  `camera` leaves a picture's view there as the scene's camera, for a render with EEVEE.
  `agent.hand.verbs()` lists them, and `agent.hand.guide()` says how to go about it, with topics
  such as `character`, `hair`, `face`, `creature`, `landscape`, `painting`, `finishing` and `judging`.
- `film` draws the scene in that light along a camera's way, a picture for each moment: water flows,
  falls fall, clouds and mist go with the wind. The step `wind` sets the wind, `sway` says what it does to
  grass, trees, vines, birds, petals, hair and cloth, and `idle` lets a figure breathe, shift its weight,
  look about and blink, while its hair and clothes hang on it with weight. Nothing in the scene is
  changed or needs a keyframe. A film takes seconds for each picture, so it can be drawn a piece at a time
  (`seconds`), or by several Blenders into one folder (`share`: one that is done with its part helps the
  others), and `focus` blurs what lies behind.
  A picture drawn 2560 pixels wide takes up to 2 GB beside the scene, so see that there is that much for
  each Blender: one that runs out of memory is stopped by the system, and says nothing.
  A single picture in LIT looks how much there is first, draws rougher edges where it is too little, and says so.
- `"Hair*"` names a group: paint, move, or remove it as one, or look `without` it.
- The mode `TOON` only shows how a thing would look; the steps `toon` and `finish` give it that look
  in the file.
- Sculpted and fused forms have far more faces than a game wants: the step `surface` takes them down
  with `REDUCE` (triangles) or `QUADS` (even rows, for what bends), and the paint stays.
- If a step fails, none of the call's steps stay.
- `reference` lays a drawing or photo over the view and measures where the two outlines part.
- Work that would be lost is refused, and the message says what to do instead: new faces on a mesh with shape
  keys, or any change to what `agent.landscape` made and makes anew.

The tools do not make the taste: how good the result is depends on the model, its patience and the
reference it works from.

### The refinement loop

The loop polishes one part (an `agent.parts` part) of an asset at a time:

1. `agent_loop_begin` checkpoints the file, runs Gate 1, and returns the part's close-ups and a
   critique packet framed on it.
2. Answer the packet, naming at most one flaw, and pass the answer to `agent_loop_step`. For lumps,
   melted edges and wrong proportions, several repairs are each tried alone and measured, and the
   best that breaks no Gate 1 check is applied. For the other flaws, or when no repair measures
   better, the defect router picks one or two polish operators. Gate 1 runs again, and the step
   returns the before and after as a pair, shown in both orders.
3. Judge both images and call `agent_loop_decide`. The step is kept only when no Gate 1 check
   regressed and both orders pick the after; otherwise the part goes back to how it was. Repeat
   until the critique names no flaw or the tries run out (3 to 5); the asset then goes to triage.
4. When the critique names no flaw but the part measures badly, the step answers `look again` with
   a second packet: the same part, larger, with close-ups of where it measures worst. Answer it to
   the next `agent_loop_step`. If that names no flaw either, the loop ends `inconclusive`, not
   `clean`, and the asset goes to triage. The step's `verdict` says of the surface, the silhouette
   and the material apart whether each is `verified` (critic and measure agree), rests on the
   critic alone, or is open.
5. When a step answers `regenerate`, local polish cannot fix the part. `agent.regen.request`
   crops the concept to the part. Reserve the call with `agent_spend_reserve` (tier 1, the hero,
   the part and `loop`), make it, download the result and record it with `agent_spend_result`.
   Then take it in with `agent.regen.integrate`, and judge it with
   `agent_loop_take_regeneration` and `agent_loop_decide`.

`agent_loop_rebase` takes a person's own edit as the new base, and `agent_loop_abandon` ends a
loop and puts the file back.

`tools/agent/validate_gap6.py` (the gates on real assets), `validate_gap6_loop.py` (the loop on
seeded defects), `validate_gap6_hero.py` (the hero core on Lyra) and `validate_gap6_ue.py`
(Unreal, run alone) reproduce [validation.md](validation.md)'s numbers.

## Building, testing, installing

```sh
tools/agent/build.sh        # configure on the first run, then Ninja
tools/agent/install.sh      # install, portable config, MCP server copy, API reference
tools/agent/run_tests.sh    # every tests/python/agent/test_*.py, several at once; or give one name
tools/agent/typecheck.sh    # basedpyright over the package, tools and MCP server
tools/agent/lint.sh         # ruff over the same
~/BlenderAgent/install/mcp_server/.venv/bin/python tools/agent/mcp_smoke.py   # end to end over MCP
```

The tests use the checkout's `scripts/modules`, so a Python change needs no reinstall. A C++
change needs `build.sh`, then `install.sh`. `mcp_smoke.py` and the tests bind private ports,
never 9876 or 9877.

`test_sync_project.py` and `test_sync_drawn.py` also open what they send in Godot itself, and `test_play.py` walks about in
it, if `AGENT_GODOT` names one; GitHub's machines get theirs with `ci.py godot`. `test_sync_unity.py` compiles the link to
Unity with .NET's SDK, and is skipped without one.

`run_tests.sh` runs one test file per four threads and per 6 GB of free memory at once;
`BLENDER_AGENT_TEST_JOBS` sets another number. It is `run_tests.py`, which works on any system:
`--only tools` runs the tools' own tests, `--shard 2/4` the second of four equal parts.

`typecheck.sh` passes over the findings listed in `typing-baseline.json`, most of them gaps in the
stubs that stand in for Blender, and fails on a new one. `typecheck.sh --writebaseline` lists
today's.

`build.sh` needs Blender's precompiled libraries for 5.4 (`make update` fetches them). It takes those
at the commit this source names from where the last build had them, `~/BlenderAgent/lib-5.4/linux_x64`,
`~/BlenderAgent/lib/linux_x64` or `lib/linux_x64`; `BLENDER_AGENT_LIB_DIR` names another place. 5.3's do
not fit, and it stops when it finds only them: `BLENDER_AGENT_ANY_LIBS=1` tries another version anyway.

Rendering in Cycles on the GPU needs kernels made from the same source as the build. When the
stock build beside it has the same Cycles, `install.sh` copies its kernels. Otherwise `build.sh`
compiles them for the NVIDIA GPU it finds, given the CUDA toolkit (`nvcc`);
`BLENDER_AGENT_CUDA_ARCH` names another architecture (`sm_89`), and `none` leaves them out.
Without kernels, `agent.render` and the bakes use the CPU. EEVEE needs none.

`tools/agent/validate_hero.py` runs every stage over a real character. See
[validation.md](validation.md) for what it found on one.

## Automatic builds and tests

GitHub checks every pull request, and every change of `main`, on machines of its own
(`.github/workflows/agent.yml`). A run has these parts:

| Part | What it does |
|---|---|
| Quick checks | Style, types, and the tests of the tools. A few minutes. |
| Build, on Linux, Windows and macOS | Compiles Blender with Blender's own libraries for that system. |
| Tests, on each system | Runs `tests/python/agent` in parts, on several machines at once. |
| Download, on each system | Packs that build, and uses the packed one's MCP server from end to end. |

A change of Python files alone compiles nothing: the last build of the same source is taken and
gets the new scripts. When something compiled did change, the compiler's own cache leaves only what
differs to do. A build from nothing takes about two hours. GitHub drops what has not been used
for a week.

**Results** are on the pull request, one line for each part. A test that fails is named there with its last lines,
and its whole log is under *Artifacts* on the run's page. The downloads are there too, for five
days, so a change can be tried before it is merged.

**Downloads for everyone** are on the releases page, under `agent-latest`. Each change of `main`
that passes renews them. `tools/agent/download.md` is their description.

The same steps work on your own computer, on any of the three systems:

```sh
python3 tools/agent/ci.py fetch build scripts   # libraries, compile, install
python3 tools/agent/run_tests.py                # the tests, on that install
python3 tools/agent/ci.py package smoke         # the download, and a try of it
```

`python3 tools/agent/guide_pictures.py` takes the pictures of the [first steps](guide.md) again, by going through them
in a window; run it when a panel in them changed. `test_guide.py` tells when the guide names a button that is not there.

They need [uv](https://docs.astral.sh/uv/), Git LFS, CMake, Ninja and a compiler: GCC 14 on Linux,
Xcode on macOS, Visual Studio 2022 with its Clang on Windows. The build has no kernels for graphics
cards but Apple's, because those need each maker's own toolkit; `build.sh` makes them for the card
it finds.

### The newest Blender

This source is a changed copy of Blender, which goes on changing. Every Monday GitHub merges Blender's newest commit into
`main`, away from every branch, then builds that on Linux, runs all the tests and tries its download
(`.github/workflows/agent_upstream.yml`). **One issue says how it stands.** It is opened when something does not work,
renewed every week and closed when all works again:

- **It cannot be merged by itself**: the first of Blender's commits that cannot, the files changed there and here, and
  which changes of ours those are. The commit before it is built and tested all the same.
- **It does not build, or tests fail**: which ones, without those that fail on `main` too, and what Blender changed since
  the last time it worked.

One of the tests, `test_blender_api.py`, looks through all of the toolkit's code for the operators, their settings,
types, nodes, sockets, modifiers and constraints it names, and tells each that a Blender does not have with its places,
also where no other test comes.

GitHub does not start a schedule in a fork by itself: open *Actions*, *Agent with the newest Blender* and press *Enable
workflow* once. *Run workflow* there runs it at any time, also with an older commit of Blender, to find the one that broke
something. The first part works on your own computer too, in seconds and without touching your files:

```sh
python3 tools/agent/upstream.py look        # what is new in Blender, and whether it can be merged
```

## Switching to BlenderAgent

Until you switch, nothing changes for the stock setup. Switching takes two steps. Each one can be
undone on its own.

1. **The `blender` command.** Point it at this build:
   `ln -sfn ~/BlenderAgent/install/blender-5.4-agent/blender ~/.local/bin/blender`.
   To undo, point the link back at the stock build's `blender`. You can also skip this step and
   use `blender-agent`.
2. **MCP.** The `blender-agent` entry is registered beside `blender`, at user scope. Open
   BlenderAgent, so its bridge listens on 9877, and use the `blender-agent` tools. To make it
   the only Blender MCP, remove the stock entry (`claude mcp remove blender -s user`). To undo,
   add it back with its old command,
   `~/.config/Claude/Claude Extensions/ant.dir.gh.blender.blender-mcp/.venv/bin/blender-mcp`.

Preferences, add-ons and recent files are not shared: the portable config starts from the
build's defaults. To bring the stock settings across, copy `userpref.blend` from
`~/.config/blender/5.4/config/` into `portable/config/`, then run `install.sh` again. It
reapplies the agent settings (online access, Python auto-exec, the bridge) over the copied file.
Add-ons and extensions installed into the stock config do not come across with it.

### GPT, in Codex or the ChatGPT app

The tools are plain MCP, so other models can use them too. Codex, its editor extension and the
ChatGPT desktop app share one list of servers, `~/.codex/config.toml`. Add the server there:

```toml
[mcp_servers.blender-agent]
command = "/home/you/BlenderAgent/install/mcp_server/.venv/bin/blender-agent-mcp"
startup_timeout_sec = 30
tool_timeout_sec = 600                    # the default, 60 s, cuts off landscapes, bakes and renders
default_tools_approval_mode = "writes"    # ask before anything that changes the file

[mcp_servers.blender-agent.tools.agent_hand_do]
approval_mode = "approve"                 # but not for each stroke: agent_hand_undo takes them back
```

`codex mcp add blender-agent -- ~/BlenderAgent/install/mcp_server/.venv/bin/blender-agent-mcp` does
the same without the settings. ChatGPT on the web reaches remote servers only, not this one.

What the server does so that nothing is lost there: tools that answer with a picture give no
structured result beside it (Codex would pass on that alone), names and schemas keep to OpenAI's
limits (`mcp_smoke.py` checks both), and the instructions open with which tool is for what, in under
512 characters. This was checked with Codex 0.180.0, which lists every tool; no GPT model has worked
with them here yet.

## Known limits

- **Sending to Unreal and Unity has not run in those engines yet**: what `export.sync` puts there was tried only against
  stand-ins that know the calls it makes (Unity's also compiles against Unity 2021's own assemblies). Sending to Godot
  was tried in Godot 4.3, 4.5 and 4.8.
- **Wet ground and snow stay in Blender**: a scene that is sent to an engine, or played, looks as it does without weather.
- **Guided retopology** does not match ZRemesher. It is QuadriFlow with loop guides and a
  density map: good quads, but edge flow follows the guides you give it.
- **The layer stack is built from node groups.** Blender's Texture Layer System is unreleased.
  Stacks survive copies and renames, but painting happens in images that the stack references.
- **Auto-bind** is a first pass, as measured on a shipped character (see [validation.md](validation.md)):
  - The 99th-percentile stretch is 1.5–1.8 on the big joints. Artist weights reach 1.0–1.24.
  - Skirts between the legs tear on hip flex and squat.
- **Bakes over stacked or mirrored UVs** hold one copy's values: mesh maps give every shared texel
  to one UV island (one that is not mirrored, then the first), so ambient occlusion that differs
  between the copies fits only that one.
- **The spring preview simulation** is a preview: the exported springs are evaluated by the
  engine at run time and do not depend on it.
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
  exporter has no LodGroup. The Unreal import scripts run inside Unreal 5.9 in
  `validate_gap5_ue.py` and `verify(unreal=True)`; Unity's and Godot's are not run in their
  engines.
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
- **Animation layers are NLA tracks**, because an Action has one layer. Engine exports refuse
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
- **VDM brushes** use Blender's own VDM support: an image texture in `AREA_PLANE` mapping on a Draw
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
  - `retopo` gives surfaces that share an edge, or only a vertex, one of their own each: generated
    meshes have many of those. Where QuadriFlow still makes nothing of a mesh, in three tries,
    `retopo.simplify` makes it light in triangles instead, and a warning says so.
  - `rig` finds the joints by `markers_from_mesh`, which refuses a figure whose hair, cape or coat
    hides where its arms and legs join. Then `rig.guess_markers` follows the arms and legs from
    where they are free and takes the rest from a body's proportions; a warning names what it
    guessed, so look at those joints. In tests with a long coat, a scarf and a pauldron on one
    shoulder, most joints came out within 1 to 7 cm of where they were. It refuses arms that hang
    against the body: give `markers_from_mesh` the body mesh alone, or the character with its arms
    held away from it.
- **Automatic seams** judge each candidate cut by unwrapping it, so they take a while on dense
  meshes: 4.5 seconds on 8k quads (111 before the Minimum Stretch solver was rewritten) and 17 on
  26k triangles, on 4 cores. Run larger ones as a job.
  On generated assets the layout uses 0.17–0.31 of the texture, and a dressed character's thin
  cloth and hair can still overlap when the search ends (16–21 % of Kaelen's and Lyra's faces; the
  result warns). `lay_flat=True`, as `ingest` has it, parts those islands into patches that lie flat:
  more islands, but every face has a place of its own for what is baked onto it.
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
- **Roofs** of kind GABLE and HIP go on any footprint that does not cross itself; MANSARD and
  curved eaves need a rectangle or regular polygon, PAGODA a regular polygon. All slopes of one
  roof have the same pitch. SPIRAL stairs are wedges one riser thick, held up only by their
  stringers.
- **Lofts, sweeps and lathes** lay their UVs in straight strips. A texture's grain runs
  straight, but where sections differ in size its density does not hold: on a vase whose neck
  is 0.4 of its belly's width, the checker comes out about 1.5 times finer on the neck. An open
  sheet faces the way its input order turns it (see `loft` and `sweep`).
- **Facades come in six styles**, VICTORIAN, MODERN, EAST_ASIAN, GOTHIC, INDUSTRIAL and COTTAGE, plus styles you
  write yourself.
- **A palette read off concept art takes the backdrop as a colour.** `style.palette_from_images` reads
  every opaque pixel; mask the background first. On Lyra's concept it was 73 % of the picture.
  `style.check` measures `heads_tall` to the chin only when there is a `face` vertex group.
  Otherwise it measures to the head bone's joint, which rigs put anywhere from the neck to the
  eyes: on Meshy's rig, Lyra's sits at her eyes, so she read 8.2 heads tall instead of 5.9.
- **Physics in Unreal.** 5.9's Python cannot shape physics bodies, so the `BlenderAgentRuntime`
  plugin builds them from `<name>.physics.json`. Without the plugin, the import keeps the physics
  asset the editor makes from the bones (4 bodies for Lyra, against the ragdoll's 12).
- **Combat events in Unreal** are Montage Notifies (`AnimNotify_PlayMontageNotify`, named by
  `notify_name`) on `BlenderAgent` tracks. 5.9's Python cannot make named skeleton notifies.
  - An Anim Blueprint playing the sequence outside a montage does not hear them by name. The
    events JSON has them all.
  - Events that start together go on tracks of their own (`BlenderAgent 2`, ...): Unreal moves
    one of two notifies that share a time on a track.
  - Loading such a sequence logs "contains invalid notify". This is expected.
- **Unreal's FBX import (Interchange) drops things the import script then puts back.** These are
  the physics asset, the UCX collision hulls (it turns `auto_generate_collision` on for them)
  and the skeletal LOD screen sizes (set through the `BlenderAgentRuntime` plugin). A static
  mesh's in-editor screen sizes read 0 after the import, so the round-trip reads its source
  models' instead.
- **Learned gates only advise, and are weak so far.** With 7 good assets to calibrate on, the
  encoders caught 11 % of seeded defects at no false rejects; the critic's rubric caught 55 %, an
  upper bound. The taste critic scores nothing until it has been trained on labelled assets.
  Nothing sees a `plastic` material change in the panels.
- **What the loop fixes on real assets is not known.** On 18 seeded defects of building pieces made
  here, with clear flat or evenly curved sides, it fixed 16 with no regressions. On 20 of game assets,
  before it measured parts and rebuilt their sides, it had fixed 11 %; those were not run again. A
  part without such sides (a tree, a face) has only the older operators.
- **The hero's fit is a start, not a match.** On Lyra's concept the fitted base reached a front
  silhouette IoU of 0.41, and 0.51 once dressed.
- **The toon master cost 710 pixel instructions when last measured in Unreal,** over every tier's
  budget (T1 400, T2 300, T3 200). Each optional part of its shading now compiles only for the
  assets that use it, which should take off up to about 100 of them; the rest is mostly the Substrate
  Toon BSDF's own cost. `tools/agent/unreal/toon_variants.py` measures every kind of asset, and the
  same shading on an unlit BSDF, on a machine with Unreal; it has not been run yet.
- **Screen-space AO darkens the toon master's creases in a lit view without Lumen.** Unreal's
  indirect-lighting composite multiplies the scene colour, emissive included, by the AO, and the
  toon master's colour is its emissive. The gym's round-trip light (`toon_default`) turns the AO
  off. The lookdev rigs and a game's own post-process volume keep it unless they set
  `ambient_occlusion_intensity` to 0 or use Lumen, whose composite leaves emissive alone.
- **The critic and Unreal never run together.** Each takes the GPU lock, and Unreal asks the critic
  to unload first; a score waits while Unreal runs.
