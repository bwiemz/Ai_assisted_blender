# BlenderAgent MCP server

Fork of Blender Lab's MCP server (`blmcp`) for the BlenderAgent build of Blender 5.4.

* Talks to the **Agent MCP Bridge** add-on (bundled with the build) on port **9877**, so the
  stock Blender MCP setup (port 9876) keeps working beside it.
* Command-line tools run `blender-agent`, never the stock `blender` (override with `BLENDER_PATH`).
* Adds `agent_*` tools (code run with its result shown and checked, renders, mesh health,
  multi-view snapshots, placement checks, node/RNA schema, checkpoints, memory, toolkit reference)
  and an optional `checkpoint` rollback on `execute_blender_code`.
* `data/api` is generated from the installed build by `tools/agent/install.sh`; `data/manual` is
  copied from the stock MCP extension when available.
* Documentation searches check for a word's letters before running a pattern, and parsed pages are
  kept in `data/pages.sqlite`, which the installer fills: a search takes about 0.1 s, also the first.

* Works with other MCP clients too: `doc/agent/README.md` has the settings for Codex and the
  ChatGPT desktop app.

Install and register with `tools/agent/install.sh` (it copies this folder to
`~/BlenderAgent/install/mcp_server` and runs `uv sync` there).

## Examples

You can find more examples in the [documentation](https://www.blender.org/lab/mcp-server/).

### Example 1: Data-block renaming: fix types

**Demo file**: [Pebble Scattering](https://www.blender.org/download/demo/geometry-nodes/fields/pebble_scattering.blend)

**User prompt**: "With the current open Blender file fix the name of all the data-blocks to remove typos. Report back which data-blocks got fixed."

**Expected behaviour:**
- `GRP-rocks` → `GRP-pebble` [optionally, this is more opiniated]
- `LGT-Lights` → `LGT-lights`
- `Compositing Nodetree` → `Compositing Node Tree`

### Example 2: Querying data relations using natural language

**Demo file**: [Pebble Scattering](https://www.blender.org/download/demo/geometry-nodes/fields/pebble_scattering.blend)

**User prompt**: "Which objects are using the following material: pebbles"

**Expected behaviour:**
7 objects:
- `GEO-pebble`
- `GEO-pebble.001`
- `GEO-pebble.002`
- `GEO-pebble.003`
- `GEO-pebble.004`
- `GEO-pebble.005`
- `GEO-pebble.006`

### Example 3: Querying data relations using natural language

**Demo file**: [Classroom](https://download.blender.org/demo/test/classroom.zip)

**User prompt**: "Analyze the scene and list the outliers: objects with highest polygon count but smaller size from the camera point of view."

**Expected behavior:**
An analysis that consider the final amount of polygons after the object modifiers are applied. This usually happens by getting the object from the dependency graph.

The biggest outliers are: `coat 1` and `alphabet`.

Depending on whether or not the RENDER context was used (as oppose to the VIEWPORT context), the biggest outlier (`coat 1`) may show 37k or 74k polygons. This is the only object that has a modifier which is only used for rendering. Every other object should report the same poly-count regardless of the context.

## Privacy Policy
See our privacy policy: https://www.blender.org/privacy-policy/

## Support
For issues: https://projects.blender.org/lab/blender_mcp/issues
