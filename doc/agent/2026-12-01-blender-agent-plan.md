# BlenderAgent (custom Blender 5.3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A source build of Blender 5.3.0, installed apart from the stock 5.3, that lets an agent working over MCP make Wuthering Waves / Genshin-grade character assets headlessly, and check them by measurement.

**Architecture:** Three layers. (1) A native C++ Python module `_agent`, compiled into the Blender binary, covers the heavy work: mesh health, software raster views, memfile checkpoints, headless sculpt kernel, guided QuadriFlow, UV-space rasterizer and distance transform, voxel skinning, and mesh-map ray baking. (2) A pure-Python package `agent` shipped in `scripts/modules` holds the workflows built on `_agent` and bpy. (3) A forked MCP server and Blender bridge add-on on port 9877 expose introspection tools, with automatic rollback around code execution.

**Tech Stack:** Blender 5.3.0 C++ (blenkernel, BLI BVH/KD-tree, TBB via `threading::parallel_for`), CPython C-API, QuadriFlow (extern), Python 3.13 + Blender's bundled numpy, FastMCP (Blender Lab `blmcp` fork, uv), unittest.

**Spec:** the "What Blender 5.3 + MCP Needs for Wuthering Waves / Genshin Impact-Grade AI Assets" list (sections 1–4) that Brandon pasted on 2026-12-01, plus the decisions agreed in that conversation:
- separate install, its own config and MCP port, switch later;
- order: MCP checks, then characters (retopo, normals + face SDF, rig + skinning, spring bones), then textures/UVs, then environment art;
- guided retopo will not match ZRemesher; the layer stack is node-group based (Blender's own Texture Layer System is unreleased);
- the ZBrush / Maya / 3ds Max half of the paste is background, not scope.

## Global Constraints

- Base: tag `v5.3.0` (commit 02f0899d); libraries `lib-linux_x64` commit e92f1a5 at `~/BlenderAgent/lib/linux_x64`.
- Work happens in worktree `~/BlenderAgent/blender/.claude/worktrees/agent`, branch `feat/agent-toolkit` (called W below). Build dir `~/BlenderAgent/build`. Install `~/BlenderAgent/install/blender-5.3-agent` (I).
- Never write to: `~/Downloads/blender-5.3.0-linux-x64/**`, `~/.config/blender/5.3/**`, `~/.local/bin/blender`, the existing `blender` MCP server entry. Never bind port 9876.
- The custom build's config lives in `I/portable/`. Its MCP bridge listens on port 9877. Its launcher is `~/.local/bin/blender-agent`. `bpy.app.version_string` ends in `Agent`.
- Cycles source stays unmodified: install copies the stock release's GPU kernels (`kernel_sm_*.cubin.zst`, `kernel_compute_75.ptx.zst`, `kernel_optix*.ptx.zst`).
- Units: public `agent` functions take world-space metres and world-space points unless the docstring says "object space". Images are row-major, bottom row first (Blender pixel order). UVs are Blender UVs (v = 0 at the bottom). Exports for Unreal flip V and convert axes explicitly and say so.
- C++: namespace `blender::agent`, Blender clang-format, no C++ exception crosses into Python, and every `_agent` entry point validates its arguments and raises `TypeError` or `ValueError`. Long loops use `threading::parallel_for`.
- Python: package `agent` in `scripts/modules/agent`. Type hints on every signature, ruff clean, file header `# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false` (lesson from Wanderlight). No dependency beyond bpy, mathutils, bmesh and numpy.
- Every public function has a docstring. These docstrings are the agent's reference (`agent.docs()`, MCP `agent_api_reference`).
- Determinism: same input and the same `seed` give the same output.
- Tests: `tests/python/agent/test_<feature>.py` (unittest), run by `tools/agent/run_tests.sh [pattern]` with `I/blender --background --factory-startup --enable-autoexec`. Use the bootstrap `tools/agent/test_bootstrap.py`, which puts `W/scripts/modules` first on `sys.path` so Python changes need no reinstall.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Meshes without the data a function needs** (no faces, no UV map, a named UV map missing, loose edges only) must raise `ValueError` naming what is missing. They must never crash or return garbage. Tests: Task 4 (empty mesh, missing UV map), Task 14 (missing UV map).
2. **Object transforms** (rotation, non-uniform scale, parenting) must convert world-space inputs to the right vertices. Tests: Task 9 (rotated, scaled sculpt target), Task 16 (scaled, parented armature + mesh).
3. **Meshes that already carry shape keys.** In object mode Blender evaluates positions from the key blocks, so writing `mesh.positions` alone is silently lost. Sculpt writes into the active key when keys exist. Test: Task 9.
4. **Large meshes** (2 M triangles): health, sculpt and raster must stay near O(n log n). Tests: Task 4 (2 M tris < 5 s), Task 9 (500 k verts, 50 dabs < 2 s).
5. **Python references after a checkpoint restore** are stale. The MCP rollback must not touch them, and the next call must work normally. Test: Task 8 (rollback, then a follow-up call succeeds).

---

## Phase A — Foundation

### Task 1: Baseline build, branding, separate portable install

**Files:**
- Create: `tools/agent/build.sh` (configure on first run; Ninja; release config plus the overrides shown in the file)
- Create: `tools/agent/install.sh`, `tools/agent/agent_userprefs.py`, `tools/agent/run_tests.sh`, `tools/agent/test_bootstrap.py`
- Modify: `source/blender/blenkernel/BKE_blender_version.h` (`BLENDER_VERSION_SUFFIX Agent`)
- Test: `tests/python/agent/test_install.py`

**Interfaces:**
- Produces: `I/blender`; `I/portable/config/userpref.blend` (bridge add-on enabled, port 9877, online access on, Python auto-exec on); `~/.local/bin/blender-agent` → `I/blender`; `run_tests.sh [glob]` with exit code 0 only when all tests pass.

- [ ] **Step 1:** `tools/agent/build.sh` produces `~/BlenderAgent/build/bin/blender` from the unmodified tree. Record any GCC 16 fix in [[bugs]] and commit it as its own change.
- [ ] **Step 2: Write the failing test**

```python
class InstallTest(unittest.TestCase):
    def test_version_suffix(self):
        self.assertTrue(bpy.app.version_string.endswith("Agent"))
    def test_portable_config(self):
        cfg = bpy.utils.resource_path('USER')
        self.assertTrue(cfg.startswith(str(Path(bpy.app.binary_path).parent / "portable")))
    def test_cycles_gpu_kernels_present(self):
        lib = Path(bpy.utils.system_resource('SCRIPTS')) / "addons_core/cycles/lib"
        self.assertTrue((lib / "kernel_sm_120.cubin.zst").exists())
```

- [ ] **Step 3:** Run `tools/agent/run_tests.sh test_install`. Expected: FAIL (no suffix, no install).
- [ ] **Step 4:** Set the version suffix. `install.sh` does the following:
  - `cmake --install`;
  - copies the kernels from the stock release into `I/5.3/scripts/addons_core/cycles/lib/` if they are missing;
  - creates `I/portable`;
  - runs `I/blender -b --factory-startup --python agent_userprefs.py` (enable `agent_bridge` add-on when it exists, `use_online_access`, `use_scripts_auto_execute`, save prefs);
  - symlinks `~/.local/bin/blender-agent`.
- [ ] **Step 5:** Run the tests. Expected: PASS. Then two more checks:
  - Prove the stock config is untouched: `find ~/.config/blender/5.3 -newer W/tools/agent/install.sh` prints nothing.
  - Render a 64×64 cube with Cycles on device `CUDA` (and `OPTIX` if it was configured). It must finish without error.
- [ ] **Step 6:** Commit `build: agent build scripts, version suffix, portable install`.

### Task 2: `_agent` native module skeleton

**Files:**
- Create: `source/blender/python/agent/CMakeLists.txt` (lib `bf_python_agent`)
- Create: `source/blender/python/agent/agent_py_module.cc`, `agent_py_module.hh` (module table, `BPyInit__agent`)
- Create: `source/blender/python/agent/agent_py_util.cc`, `agent_py_util.hh`
- Modify: `source/blender/python/CMakeLists.txt` (`add_subdirectory(agent)`), `source/blender/python/intern/CMakeLists.txt` (link `bf_python_agent`), `source/blender/python/intern/bpy_interface.cc` (inittab `{"_agent", BPyInit__agent}`)
- Create: `scripts/modules/agent/__init__.py`, `scripts/startup/bl_agent_startup.py` (registers persistent handlers and `bpy.app.driver_namespace["agent_rbf"]` once Task 17 exists)
- Test: `tests/python/agent/test_module.py`

**Interfaces:**
- Produces (C++): `Mesh *agent::mesh_from_py(PyObject *value)` (via `PyC_RNA_AsPointer(value, "Mesh")`, sets `TypeError`); RAII `agent::PyBuf` with `PyBuf::acquire(PyObject*, char format /* 'f','i','B' */, int64_t min_len) -> bool` and `.span<T>()`; `PyObject *agent::bytes_from(Span<T>)`; `float4x4 agent::matrix_from_py(PyObject*)` (16 floats, row-major as `[v for row in M for v in row]`).
- Produces (Python): `agent.core_version: str`, `agent.docs(topic: str | None = None) -> str` (lists public functions with their docstrings).

- [ ] **Step 1: Write the failing test**

```python
def test_import(self):
    import _agent, agent
    self.assertEqual(_agent.__version__, "1.0")
    self.assertEqual(agent.core_version, "1.0")
    self.assertIn("agent", agent.docs())
```

- [ ] **Step 2:** Run it. Expected: FAIL `ModuleNotFoundError: _agent`.
- [ ] **Step 3:** Implement the module, helpers and registration. `agent/__init__.py` imports submodules lazily (`__getattr__`) so `import agent` stays cheap.
- [ ] **Step 4:** Build and install, then run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `agent: native _agent module skeleton and agent package`.

### Task 3: Bridge add-on and MCP server fork on port 9877

**Files:**
- Create: `scripts/addons_core/agent_bridge/` — copy of Blender Lab `mcp` add-on 1.0.0 (GPL-3.0) from `~/.config/blender/5.3/extensions/lab_blender_org/mcp/`. Add `bl_info` (name "Agent MCP Bridge") and set `DEFAULT_PORT = 9877`. Autostart stays on.
- Create: `tools/agent/mcp_server/` — copy of `blmcp` + `pyproject.toml` from `~/.config/Claude/Claude Extensions/ant.dir.gh.blender.blender-mcp/`. Rename the project to `blender-agent-mcp` with script `blender-agent-mcp`. The FastMCP name is `blender-agent`, and `connection.py` defaults to port 9877 (`BLENDER_MCP_PORT` still overrides).
- Modify: `tools/agent/install.sh` (copy the server to `~/BlenderAgent/install/mcp_server`, run `uv sync` there; enable `agent_bridge` in prefs)
- Test: `tools/agent/mcp_server/tests/test_bridge.py` (pytest, server venv)

**Interfaces:**
- Produces: a fixture `blender_bridge(port) -> subprocess` that starts `I/blender -b --factory-startup --enable-autoexec` with the bridge listening on `port` (via the add-on's CLI command), plus `send_code(code) -> dict` from `blmcp.tools_helpers.connection`.

- [ ] **Step 1: Write the failing test.** With `BLENDER_MCP_PORT` set to a free port, `send_code("result = 1 + 1")` returns 2, and nothing listens on 9876 because of this test (the 9876 state is compared before and after).
- [ ] **Step 2:** Run it. Expected: FAIL (no bridge).
- [ ] **Step 3:** Fork both pieces as described, then reinstall.
- [ ] **Step 4:** Run `uv run pytest tests/test_bridge.py`. Expected: PASS.
- [ ] **Step 5:** Commit `agent: MCP bridge add-on and server fork on port 9877`.

---

## Phase B — MCP checks (introspection underneath everything)

### Task 4: Mesh health report (C++)

**Files:**
- Create: `source/blender/python/agent/agent_mesh_health.cc`
- Create: `scripts/modules/agent/health.py`
- Test: `tests/python/agent/test_mesh_health.py`

**Interfaces:**
- Produces: `_agent.mesh_health(mesh, uv_map: str | None = None, texture_size: int = 0, self_intersections: bool = True, max_pairs: int = 1000) -> dict` with exactly these keys:
  - `verts`, `edges`, `faces`, `tris`, `quads`, `ngons`
  - `poles` — `{"3", "5", "6+"}`, counting interior vertices whose valence is not 4
  - `boundary_edges`, `non_manifold_edges` (more than 2 faces), `wire_edges`, `loose_verts`, `degenerate_faces` (area < 1e-12 or a repeated vertex)
  - `inconsistent_winding_edges` (manifold edges whose two faces traverse them in the same direction)
  - `islands`
  - `self_intersections` — `{"pairs": int, "sample": [[face_a, face_b], ...]}`, or `None` when the check is off
  - `uv` — `None`, or `{"map", "islands", "flipped_faces", "overlapping_faces", "out_of_bounds_faces", "zero_area_faces", "texel_density": {"min", "max", "mean", "stdev"} | None, "area_distortion": {"mean", "max"}}`. Texel density is in px/m and needs `texture_size > 0`. Area distortion is |log2(face uv/3D area ratio ÷ mesh ratio)|.
- Produces: `agent.health.report(obj, *, evaluated: bool = True, uv_map: str | None = None, texture_size: int = 0, self_intersections: bool = True) -> dict` (same dict plus `"object"`).

- [ ] **Step 1: Write failing tests.** Build each mesh with bmesh:
  - default cube → `quads == 6`, `poles["3"] == 8`, `boundary_edges == 0`, `islands == 1`, `self_intersections["pairs"] == 0`;
  - two cubes overlapping by 0.5 → `pairs > 0`, `islands == 2`;
  - 4×4 grid → `boundary_edges == 16`, `poles == {"3": 0, "5": 0, "6+": 0}`;
  - three faces on one edge → `non_manifold_edges >= 1`;
  - cube with one face flipped → `inconsistent_winding_edges == 4`;
  - circle filled as an n-gon → `ngons == 1`;
  - primitive cube UVs at `texture_size=1024` → `uv.overlapping_faces == 0` and `texel_density` not None; all UVs set to one square → `overlapping_faces == 6`;
  - empty mesh → all counts 0, no exception;
  - `uv_map="Nope"` → `ValueError` mentioning `"Nope"`;
  - a 2 M-triangle grid finishes in < 5 s.
- [ ] **Step 2:** Build and run. Expected: FAIL (`AttributeError: mesh_health`).
- [ ] **Step 3:** Implement. Edge→face counts come from `bke::mesh::build_edge_to_face_map`. Self-intersections use the corner-tri BVH (`mesh.bvh_corner_tris()`) with `BLI_bvhtree_overlap_self` and `isect_tri_tri_v3`, skipping pairs that share a vertex. UV overlap uses a 2D BVH over UV triangles shrunk by 1e-6, skipping pairs from the same face or sharing a UV vertex.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: mesh health report`.

### Task 5: Software raster views and multi-view snapshots

**Files:**
- Create: `source/blender/python/agent/agent_raster_view.cc`
- Create: `scripts/modules/agent/snapshot.py`
- Test: `tests/python/agent/test_snapshot.py`

**Interfaces:**
- Produces: `_agent.raster_view(mesh, matrix: Sequence[float] /*16, object→clip, row-major*/, width: int, height: int, mode: str, *, attribute: str | None = None, uv_map: str | None = None, wire: bool = False, wire_color=(0.0, 0.0, 0.0, 1.0), background=(0.18, 0.18, 0.18, 1.0)) -> bytes` (RGBA8, bottom row first). Modes:
  - `"CLAY"` — Lambert, light from the viewer's upper left, ambient 0.25;
  - `"NORMAL"` — object normal × 0.5 + 0.5;
  - `"ATTRIBUTE"` — float attributes on a blue→red ramp between min and max; colour attributes as stored;
  - `"UV_CHECKER"` — 8×8 checker;
  - `"ISLANDS"` — a hashed colour per mesh island;
  - `"DEPTH"`.
  
  Corner normals from `mesh.corner_normals()`. Wire is depth-tested with a bias of 1e-4 × clip depth.
- Produces: `agent.snapshot.multiview(objects, *, views=("front", "right", "back", "left", "top", "three_quarter"), modes=("CLAY",), size: int = 384, wire: bool = True, attribute: str | None = None, filepath: str | None = None) -> dict` → `{"filepath", "width", "height", "cells": [[view, mode], ...]}`.
  - Each cell is `size` square, laid out with one row per mode and one column per view.
  - Uses an orthographic fit to the combined world bounds of the evaluated meshes.
  - Blender axes: "front" looks along +Y from −Y, "right" looks along −X from +X, "three_quarter" sits at azimuth 45° and elevation 20°.
  - Writes PNG through a temporary `bpy.data.images` block that is removed afterwards. Default path: `bpy.app.tempdir/agent_snapshot_<n>.png`.

- [ ] **Step 1: Write failing tests** (64×64 front view of the default cube):
  - CLAY → centre pixel ≠ background, corner pixel == background;
  - NORMAL → centre pixel ≈ (128, 0, 128) ±3;
  - `wire=True` → at least one pixel equals the wire colour;
  - ATTRIBUTE on a float point attribute that is 0 on one side and 1 on the other → reds on one half, blues on the other;
  - `multiview` with 3 views × 2 modes at size 64 → PNG 192×128 exists, works in `--background`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement: a scanline triangle rasterizer with a float z-buffer, perspective-correct barycentrics, and Wu lines for wire, parallel over tiles of rows.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: software raster views and multi-view snapshots`.

### Task 6: Schema reflection and validated node-tree builder

**Files:**
- Create: `scripts/modules/agent/schema.py`
- Test: `tests/python/agent/test_schema.py`

**Interfaces:**
- Produces:
  - `agent.schema.node_types(tree_type: str = "ShaderNodeTree") -> dict[str, dict]`. Each entry is `{"name", "bl_idname", "inputs": [{"identifier", "name", "type", "default", "enabled"}], "outputs": [...], "properties": [{"identifier", "type", "default", "enum_items"?}]}`. Found by instantiating every `bpy.types.Node` subclass that polls for the tree in a temporary tree, which is deleted afterwards. Cached per `(tree_type, bpy.app.version, bpy.app.build_hash)`.
  - `agent.schema.rna_struct(name: str) -> dict`.
  - `agent.schema.enum_items(data_path: str) -> list[str]` (resolved against `bpy.context`).
  - `class SchemaError(ValueError)`.
  - `agent.schema.build_node_tree(tree, spec: dict, *, clear: bool = True) -> dict[str, bpy.types.Node]`. The spec is `{"nodes": {key: {"type", "location"?, "props"?, "inputs"?: {socket identifier or name: value}}}, "links": [["key.output", "key.input"], ...]}`. Every unknown node type, property or socket raises `SchemaError` listing the three closest valid names (difflib).
  - `agent.schema.socket(node, name_or_identifier: str, *, output: bool = False)`.

- [ ] **Step 1: Write failing tests:**
  - `"Base Color"` and `"Roughness"` are in the `ShaderNodeBsdfPrincipled` input identifiers;
  - `"GeometryNodeMeshCube"` is in `node_types("GeometryNodeTree")`;
  - `build_node_tree` with input `"Basecolor"` raises `SchemaError` whose message contains `"Base Color"`;
  - a valid principled → output spec builds and links;
  - `enum_items("scene.render.engine")` contains `"CYCLES"` and the current engine value.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: live schema reflection and validated node builder`.

### Task 7: Checkpoints (memfile snapshots) and transactions

**Files:**
- Create: `source/blender/python/agent/agent_checkpoint.cc`
- Create: `scripts/modules/agent/checkpoint.py`
- Test: `tests/python/agent/test_checkpoint.py`

**Interfaces:**
- Produces (C++):
  - `_agent.checkpoint_push(name: str) -> int` (size in bytes; `BKE_memfile_undo_encode(bmain, nullptr)`);
  - `_agent.checkpoint_restore(name: str) -> None` (`BKE_memfile_undo_decode(mfu, STEP_UNDO, false, BPY_context_get())`; `KeyError` if unknown);
  - `_agent.checkpoint_drop(name: str) -> None`;
  - `_agent.checkpoint_list() -> list[tuple[str, int]]` (oldest first).
  
  At most 16 entries and 4 GiB in total; the oldest are dropped first. Everything is freed at exit.
- Produces (Python):
  - `agent.checkpoint.push(name: str | None = None) -> str`, plus `restore`, `drop`, `list`;
  - context manager `agent.checkpoint.transaction(name: str | None = None, *, keep: bool = False)`. It pushes on entry. On an exception it restores, then raises `RolledBack(original)`. On success it drops the checkpoint unless `keep`.
  - Docstring rule: after a restore every earlier bpy reference is stale; look things up again by name.

- [ ] **Step 1: Write failing tests:**
  - add object "A", push "c1", delete "A", add "B", restore "c1" → "A" exists and "B" doesn't;
  - an exception inside `transaction()` is re-raised as `RolledBack` and the scene equals its pre-state (object names compared);
  - restoring an unknown name → `KeyError`;
  - 20 pushes → `len(list()) <= 16`.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run (in `--background`). Expected: PASS.
- [ ] **Step 5:** Commit `agent: in-memory checkpoints and transactions`.

### Task 8: MCP agent tools and rollback on execute

**Files:**
- Create in `tools/agent/mcp_server/blmcp/tools/`: `agent_mesh_health.py`, `agent_snapshot.py`, `agent_node_schema.py`, `agent_rna_schema.py`, `agent_checkpoint.py`, `agent_api_reference.py` (each a thin `send_code` wrapper, following the `get_objects_summary.py` pattern)
- Modify: `tools/agent/mcp_server/blmcp/tools/execute_blender_code.py` (new parameter `checkpoint: bool = True`), `tools/agent/mcp_server/blmcp/data/prompts.yml` (an agent-workflow section: inspect → act → verify with health + snapshot)
- Create: `tools/agent/mcp_server/blmcp/data/api/agent.*.rst` (generated by `tools/agent/gen_api_rst.py` from the docstrings, so `search_api_docs` finds them)
- Test: `tools/agent/mcp_server/tests/test_agent_tools.py`

**Interfaces:**
- Produces MCP tools:
  - `agent_mesh_health(object_name: str, uv_map: str | None = None, texture_size: int = 0, self_intersections: bool = True) -> dict`
  - `agent_snapshot(objects: list[str], views: list[str] | None = None, modes: list[str] | None = None, size: int = 384, wire: bool = True, attribute: str | None = None) -> Image` (an MCP image plus the file path in its text)
  - `agent_node_schema(tree_type: str = "ShaderNodeTree", search: str = "") -> dict`
  - `agent_rna_schema(struct_name: str) -> dict`
  - `agent_checkpoint(action: Literal["push", "restore", "list", "drop"], name: str | None = None) -> dict`
  - `agent_api_reference(topic: str | None = None) -> str`
- With `checkpoint=True`, `execute_blender_code` runs the code inside `agent.checkpoint.transaction()`. On failure the result has `"rolled_back": true` and the error text. The user namespace is cleared before the restore.

- [ ] **Step 1: Write failing tests** against a bridge fixture on a free port:
  - health of `Cube` → `verts == 8`;
  - snapshot returns an image and an existing path;
  - executing code that removes `Cube` and then raises → `rolled_back` is true and `Cube` exists afterwards; the next `execute_blender_code("result = len(bpy.data.objects)")` succeeds;
  - node schema search `"Principled"` contains `ShaderNodeBsdfPrincipled`.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: MCP introspection tools and transactional execute`.

---

## Phase C — Characters

### Task 9: Headless sculpt kernel and sculpt layers

**Files:**
- Create: `source/blender/python/agent/agent_sculpt.cc`
- Create: `scripts/modules/agent/sculpt.py`
- Test: `tests/python/agent/test_sculpt.py`

**Interfaces:**
- Produces: `_agent.sculpt_stroke(mesh, brush: str, points: buffer /*float32 N*3, object space*/, radius: float, strength: float, *, pressure: buffer | None = None, falloff: str = "SMOOTH", spacing: float = 0.2, symmetry: str = "", normal_radius: float = 0.5, front_faces_only: bool = False, use_mask: bool = True, layer_key: str | None = None, invert: bool = False, seed: int = 0) -> dict` → `{"dabs", "verts_moved", "max_displacement"}`.
  - Brushes: `DRAW, CLAY, CLAY_STRIPS, INFLATE, CREASE, PINCH, SMOOTH, FLATTEN, FILL, SCRAPE, GRAB, SNAKE_HOOK, LAYER, MASK`.
  - Falloffs: `SMOOTH` (1−(3t²−2t³)), `SPHERE` (√(1−t²)), `ROOT` (1−√t), `SHARP` ((1−t)²), `LINEAR`, `CONSTANT`.
  - The mask is the point attribute `.sculpt_mask`.
  - Writes go to `layer_key`'s key block when given. Otherwise they go to the active key block if the mesh has keys (Review Focus 3), else to positions.
- Produces:
  - `agent.sculpt.stroke(obj, brush: str, points: Sequence[Vector] /*world*/, radius: float /*world*/, strength: float = 0.5, **options) -> dict`
  - `agent.sculpt.layer(obj, name: str) -> bpy.types.ShapeKey` (creates Basis if needed; the new key is relative to Basis with value 1.0)
  - `agent.sculpt.curve_points(curve_obj, resolution: int = 64) -> list[Vector]`
  - `agent.sculpt.remesh(obj, voxel_size: float, *, adaptivity: float = 0.0) -> None`
- Algorithm (not determined by the tests):
  - The stroke is resampled every `spacing × radius`.
  - Each dab centre snaps to the closest surface point (except `GRAB` and `SNAKE_HOOK`).
  - Area normal is the falloff-weighted average of vertex normals within `radius × normal_radius`.
  - Candidate vertices come from a KD-tree built once per stroke on the starting positions and queried at 1.25 × radius. Distances are re-measured on current positions.
  - `GRAB` captures vertices at the first point and moves them by (last − first) × weight.
  - `LAYER` caps the per-stroke displacement at `strength × radius × 0.2` along the original normal.
  - Per-dab displacement for the additive brushes is `strength × pressure × falloff × radius × spacing`.

- [ ] **Step 1: Write failing tests** on a UV sphere (64×32):
  - `DRAW` at the +Z pole moves pole vertices outward, and vertices with z < 0 move by exactly 0;
  - `invert=True` moves inward;
  - `SMOOTH` reduces the mean |z − mean| of a noisy plane;
  - `GRAB` from (0, 0, 1) to (0, 0, 1.5) raises the pole vertex by 0.5 ± 0.05;
  - `symmetry="X"` → mirrored displacements are equal within 1e-5;
  - `MASK` followed by `DRAW` leaves masked vertices unmoved;
  - with `layer_key` the Basis is unchanged, and key value 0 → evaluated positions equal the Basis;
  - a mesh that already has keys but no `layer_key` → the change is visible in the evaluated mesh;
  - object rotated 90° about Z and scaled (2, 1, 1) → a world-space stroke moves the vertex nearest the world point;
  - 500 k-vertex grid, 50-dab `DRAW` < 2 s.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: headless sculpt strokes and sculpt layers`.

### Task 10: Guided quad remesh (QuadriFlow with loop guides and density)

**Files:**
- Modify: `intern/quadriflow/quadriflow_capi.hpp/.cpp`
  - New fields `const int *guide_edges; int totguide_edges; const float *vert_density;`.
  - Density sets `field.rho` and `flag_adaptive_scale`.
  - Guides, after `Initialize`, mark `sharp_edges` for directed edges whose endpoints and midpoint lie within 1e-6 (normalized units) of a guide segment. They also set orientation and position constraints at those vertices, as the boundary block does, then call `propagateConstraints()`.
- Modify: `extern/quadriflow/src/parametrizer-mesh.cpp` (`Initialize` keeps a pre-sized `rho`); add `extern/quadriflow/patches/agent_guides.patch`; append a note to `README.blender`
- Modify: `source/blender/blenkernel/intern/mesh_remesh_voxel.cc` (zero-initialise `QuadriflowRemeshData`)
- Create: `source/blender/python/agent/agent_remesh.cc`; `scripts/modules/agent/retopo/__init__.py`, `scripts/modules/agent/retopo/guided.py`
- Test: `tests/python/agent/test_quad_remesh.py`

**Interfaces:**
- Produces: `_agent.quad_remesh(mesh, target_faces: int, *, guide_edges: buffer | None = None /*int32 pairs of mesh vertex indices*/, density: buffer | None = None /*float32 per vertex, 1.0 = uniform*/, preserve_sharp: bool = False, preserve_boundary: bool = True, seed: int = 0) -> bpy.types.Mesh` (a new datablock).
- Produces: `agent.retopo.quad_remesh(obj, target_faces: int, *, guides: Sequence[Object | Sequence[Vector]] = (), density_group: str | None = None, symmetry_x: bool = False, preserve_boundary: bool = True, decimate_to: int = 200_000, seed: int = 0) -> Object` (new object `<name>_retopo`, projected back onto the source surface).
  - Guides are projected to the surface and joined by shortest edge paths (Dijkstra) between the nearest vertices of consecutive points.
  - Density: weight w gives multiplier 2^(2w − 1) (w = 0.5 → 1×).
  - `symmetry_x`: bisect at x = 0, remesh, mirror, merge at 1e-4.
- Produces: `agent.retopo.project_to_surface(obj, target, *, offset: float = 0.0) -> None`.

- [ ] **Step 1: Write failing tests** on an icosphere (subdivisions 5):
  - target 1500 → quads ≥ 95 % of faces, face count in [1000, 2200];
  - equator guide (64 points) → ≥ 80 % of the expected loop length runs along the equator (edges within 0.02 of z = 0 and |direction.z| < 0.1);
  - density group (top 1, bottom 0) → top faces > 1.5 × bottom faces;
  - `symmetry_x` → every vertex has a mirror partner within 1e-4;
  - an existing `bpy.ops.object.quadriflow_remesh` call still works (regression of the struct change).
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: guided QuadriFlow remesh with loop guides and density`.

### Task 11: Anime head template and template fitting

**Files:**
- Create: `scripts/modules/agent/retopo/templates.py`, `scripts/modules/agent/retopo/fit.py`
- Test: `tests/python/agent/test_template_fit.py`

**Interfaces:**
- Produces: `agent.retopo.anime_head(*, name: str = "AnimeHead", subdivisions: int = 1) -> Object`.
  - A hand-authored quad cage (data tables in `templates.py`), Catmull-Clark subdivided `subdivisions` times.
  - Custom property `agent_template = "anime_head_v1"`.
  - Vertex groups `eye_ring_L/R`, `lid_upper_L/R`, `lid_lower_L/R`, `mouth_ring`, `lip_upper`, `lip_lower`, `nasolabial_L/R`, `brow_L/R`, `cheek_L/R`, `jaw`, `nose`, `ear_L/R`, `neck_seam`, `face`.
  - Landmarks in `obj["agent_landmarks"]` (name → vertex index): `eye_inner_L/R, eye_outer_L/R, eye_top_L/R, eye_bottom_L/R, mouth_corner_L/R, lip_top, lip_bottom, nose_tip, chin, brow_mid_L/R, forehead, crown, ear_top_L/R, jaw_angle_L/R, neck_front, neck_back`.
  - UV map `UVMap`: front projection for `face`, cylindrical for the rest, seam at the back.
  - Forward −Y, up +Z, height 0.25 m, symmetric about x = 0.
- Produces: `agent.retopo.fit_template(template_obj, target_obj, target_landmarks: dict[str, Vector], *, iterations: int = 30, keep_symmetry: bool = True) -> Object` (a new object with the template's topology, UVs, groups and landmarks). Steps:
  1. Umeyama similarity on the landmarks.
  2. Thin-plate-spline warp on the landmarks.
  3. Non-rigid ICP: displacement to the nearest target point (BVH), smoothed over the template graph (k = 8 → 1 neighbour-average passes), step 0.5, landmarks pinned, symmetrised each iteration if asked.
  4. Final nearest-surface projection except on eye/mouth boundary rings.
- Produces: `agent.retopo.guess_landmarks(target_obj, *, forward=(0, -1, 0), up=(0, 0, 1)) -> dict[str, Vector]` (heuristics; each entry has a confidence in `obj["agent_landmark_confidence"]`).

- [ ] **Step 1: Write failing tests:**
  - template is all quads, and `mesh_health` shows `non_manifold_edges == 0`;
  - boundary loops: two eye holes, one mouth slit and one neck opening;
  - walking outward from each eye boundary gives ≥ 3 closed concentric loops, and the same for the mouth;
  - no poles inside the eye and mouth ring regions;
  - mirror symmetric within 1e-6;
  - all landmark names present;
  - fit onto a target made from the template under a random smooth warp (TPS of 6 jittered control points, scale 1.3) with a 3×-subdivided surface → mean fitted-vertex distance to the target < 0.5 % of head height, landmark error < 1 %, vertex and face counts unchanged.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS. Save `multiview` CLAY + wire shots of the template to `doc/agent/img/`.
- [ ] **Step 5:** Commit `agent: anime head template and template fitting`.

### Task 12: ARKit-52 facial blendshapes on template heads

**Files:**
- Create: `scripts/modules/agent/rig/__init__.py`, `scripts/modules/agent/rig/face_shapes.py`
- Test: `tests/python/agent/test_face_shapes.py`

**Interfaces:**
- Consumes: template groups and landmarks (Task 11).
- Produces: `agent.rig.face_shapes.ARKIT_52: tuple[str, ...]` (Apple's exact names, Apple's order) and `agent.rig.face_shapes.add_arkit_shapes(head_obj, *, intensity: float = 1.0, only: Sequence[str] | None = None) -> list[str]`.
  - Raises `ValueError` unless `head_obj["agent_template"] == "anime_head_v1"`.
  - Each shape is a recipe of region weights (group weights smoothed over 2 rings) and a displacement in the head frame scaled by landmark distances. Examples: blink moves upper-lid ring vertices onto their paired lower-lid positions; jawOpen rotates `jaw` 18° about the axis through `jaw_angle_L/R`.

- [ ] **Step 1: Write failing tests:**
  - all 52 keys exist with the exact names;
  - every key has max displacement > 1e-4 × head height;
  - L/R pairs mirror within 1e-5 of head height;
  - `eyeBlinkLeft` at 1.0 → the upper/lower lid midpoint gap < 15 % of rest;
  - `jawOpen` at 1.0 → no new self-intersection pairs compared with rest (`mesh_health`).
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: ARKit-52 blendshapes for template heads`.

### Task 13: Stylized custom normals and vertex-colour data

**Files:**
- Create: `scripts/modules/agent/normals.py`
- Test: `tests/python/agent/test_normals.py`

**Interfaces:**
- Produces:
  - `agent.normals.from_proxy(obj, proxy: str = "ELLIPSOID", *, proxy_object=None, center=None, radii=None, mask_group: str | None = None, strength: float = 1.0) -> int` (corners changed). The ellipsoid is fitted to the masked vertices (centroid + bbox) unless given. `proxy_object` uses the nearest-surface normal. The result is slerped by weight × strength and written with `normals_split_custom_set`.
  - `agent.normals.transfer(source_obj, target_obj, *, mask_group: str | None = None, mix: float = 1.0) -> None` (DataTransfer, custom normals, applied headlessly).
  - `agent.normals.smooth_normals_to_attribute(obj, *, name: str = "OutlineNormal", encoding: str = "TANGENT", target: str = "COLOR", uv_map: str | None = None, for_unreal: bool = True) -> str`. Normals are angle-weighted averages per merged position.
    - `TANGENT` uses `calc_tangents`.
    - `target="COLOR"` writes a FLOAT_COLOR corner attribute holding n × 0.5 + 0.5.
    - `target="UV"` writes xy into a UV map `<name>_XY` and z into `<name>_Z`.x. `for_unreal` stores v' = 1 − v.
  - `agent.normals.paint_attribute(obj, name: str, values: dict[str, float], *, channel: str = "A", default: float = 1.0) -> None` (group name → value, max weight wins).

- [ ] **Step 1: Write failing tests:**
  - noisy ellipsoid (1, 1.2, 1.1) after `from_proxy` → every corner normal is within 1° of the analytic ellipsoid normal;
  - weight-0 region unchanged;
  - cube corner positions share one encoded OBJECT normal ≈ normalize(1, 1, 1) × 0.5 + 0.5;
  - TANGENT decode with the mesh tangents reproduces the object normal within 1e-3;
  - `for_unreal` flips v.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: stylized normals and outline data`.

### Task 14: UV-space rasterizer, distance transform and face SDF bake

**Files:**
- Create: `source/blender/python/agent/agent_uv_raster.cc`, `source/blender/python/agent/agent_distance.cc`
- Create: `scripts/modules/agent/face_sdf.py`
- Test: `tests/python/agent/test_face_sdf.py`

**Interfaces:**
- Produces: `_agent.uv_rasterize(mesh, uv_map: str, values: buffer /*float32 corners*channels*/, channels: int, width: int, height: int, *, padding: int = 2) -> tuple[bytes, bytes]` (float32 image W×H×channels and uint8 coverage W×H; padding dilates by nearest covered texel).
- Produces: `_agent.distance_transform(mask: buffer /*uint8 W*H*/, width: int, height: int) -> bytes`. Float32 signed Euclidean distance in pixels: negative inside (mask > 0), positive outside, exact (Felzenszwalb–Huttenlocher).
- Produces: `agent.face_sdf.bake(obj, *, uv_map: str | None = None, size: int = 1024, steps: int = 32, sweep_degrees: float = 180.0, forward=(0, -1, 0), up=(0, 0, 1), face_group: str | None = None, filepath: str | None = None, image_name: str = "FaceSDF") -> bpy.types.Image`.
  - The light starts in front (θ = 0) and turns towards +X.
  - `lit_i` = N·L(θ_i) > 0, using custom normals if present, and is forced monotonic (`lit_{i+1} &= lit_i`).
  - T(p) = (k + d_k / (d_k + d_{k+1})) / (steps − 1), where k is the last lit index, d_k the inside distance and d_{k+1} the outside distance. T = 1 if lit at every step, 0 if never lit.
  - 16-bit PNG. The other side flips U in the shader (documented).
- Produces: `agent.face_sdf.combine_masks(masks: Sequence[np.ndarray]) -> np.ndarray` (the same T for artist-drawn masks).

- [ ] **Step 1: Write failing tests:**
  - 64² disk of radius 10 → centre ≈ −10 ± 1, a point 20 px from the centre ≈ +10 ± 1;
  - plane with values = u → each row ramps 0..1 ± 1/size;
  - hemisphere facing −Y with front-projected UVs: T is non-decreasing along +X on the middle row (1 % tolerance), T(centre) = 0.5 ± 0.03, T(φ = 45°) = 0.75 ± 0.03;
  - missing UV map → `ValueError`.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: UV rasterizer, distance transform, face SDF bake`.

### Task 15: Humanoid rig builder (UE skeleton) and markers

**Files:**
- Create: `scripts/modules/agent/rig/builder.py`, `scripts/modules/agent/rig/markers.py`
- Test: `tests/python/agent/test_rig_builder.py`

**Interfaces:**
- Produces: `agent.rig.HUMANOID_UE: RigSpec` (`@dataclass RigSpec(bones: list[BoneSpec])`, `BoneSpec(name, parent, head: str, tail: str, roll: str, deform: bool, collection: str)`, where head and tail are marker expressions such as `"lerp(shoulder_l, elbow_l, 0.333)"`).
  - Bone names are UE5 mannequin: `root, pelvis, spine_01..spine_05, neck_01, neck_02, head, clavicle_l/r, upperarm_l/r, lowerarm_l/r, hand_l/r`, `upperarm_twist_01/02_l/r, lowerarm_twist_01/02_l/r, thigh_l/r, calf_l/r, foot_l/r, ball_l/r, thigh_twist_01/02_l/r, calf_twist_01/02_l/r`, fingers `thumb_01..03`, `index|middle|ring|pinky_metacarpal`, `index|middle|ring|pinky_01..03` with `_l/_r`.
  - Twist bones sit at 1/3 and 2/3 of their limb segment.
- Produces: `agent.rig.markers_from_mesh(obj, *, forward=(0, -1, 0)) -> dict[str, Vector]`.
  - Keys: `head_top, chin, neck, chest, pelvis, shoulder_l/r, elbow_l/r, wrist_l/r, hand_tip_l/r, hip_l/r, knee_l/r, ankle_l/r, ball_l/r, toe_l/r`.
  - Method: cross-section analysis on height bins. Feet are the lowest; the crotch is where the leg sections merge; armpits are where the arm sections split from the torso; the neck is the narrowest section above the shoulders. Limb joints use proportion priors along the measured limb axis, refined to the section centroid.
- Produces: `agent.rig.build_rig(markers: dict[str, Vector], spec: RigSpec = HUMANOID_UE, *, name: str = "Armature", orient_like=None, controls: bool = True) -> Object`.
  - Bone collections: `Deform`, `Twist`, `Controls`, `Secondary`.
  - Controls: arm and leg IK with poles; twist bones copy local Y rotation with influence 1/3 and 2/3.
  - `orient_like` copies each same-named bone's roll convention from a reference armature.
- Produces: `agent.rig.add_chain(armature, prefix: str, points: Sequence[Vector], parent: str, *, segments: int | None = None, collection: str = "Secondary") -> list[str]`.

- [ ] **Step 1: Write failing tests:**
  - synthetic A-pose humanoid of 1.7 m built from primitives → markers within 4 cm of the known shoulder, elbow, wrist, hip, knee, ankle, neck and head_top;
  - `build_rig` contains every `HUMANOID_UE` deform name, and every deform bone's parent chain reaches `root`;
  - twist bone heads sit at 1/3 and 2/3 of their segment ± 1 mm;
  - moving the hand IK target 10 cm → the evaluated `hand_l` head lands within 1 cm of it;
  - scaled (1.5) and parented armature still passes.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: humanoid rig builder with UE skeleton`.

### Task 16: Voxel skinning, weight checks, deformation diagnostics

**Files:**
- Create: `source/blender/python/agent/agent_voxel_bind.cc`
- Create: `scripts/modules/agent/skin.py`
- Test: `tests/python/agent/test_skin.py`

**Interfaces:**
- Produces: `_agent.voxel_bind(mesh, bones: buffer /*float32 B*6 head,tail in mesh object space*/, *, resolution: int = 128, falloff: float = 4.0, max_influences: int = 4, smooth_iterations: int = 3) -> bytes` (float32 V×B weights, rows sum to 1). Steps:
  1. Surface voxelization (triangle–box overlap). Exterior = flood fill from the grid border; solid = not exterior.
  2. Seeds are solid voxels the bone segment passes through, or the 8 nearest solid voxels if none.
  3. Dijkstra per bone (parallel over bones) on 26-neighbourhoods with Euclidean step costs.
  4. Weights are 1/(d + ε)^falloff, where d = voxel geodesic + |vertex − voxel centre|. Keep the top `max_influences`, normalise, then smooth over mesh edges (0.5 blend) and normalise again.
  5. Unreached vertices fall back to Euclidean distance to the segment.
- Produces:
  - `agent.skin.bind(mesh_obj, armature_obj, *, bones: Sequence[str] | None = None /*default: deform bones*/, resolution: int = 128, falloff: float = 4.0, max_influences: int = 4, twist_share: bool = True) -> dict`. Writes vertex groups and an Armature modifier, and parents with transforms kept. `twist_share` redistributes each limb bone's weight across its twist bones by the vertex's fraction along the segment.
  - `agent.skin.check_weights(mesh_obj, armature_obj, *, max_influences: int = 4) -> dict` → `{"unnormalized_verts", "over_influence_verts", "zero_weight_verts", "non_deform_groups", "missing_groups", "max_neighbor_jump", "edges_jump_over_0_5"}`.
  - `agent.skin.ROM_HUMANOID: dict[str, dict[str, tuple[float, float, float]]]` (local Euler degrees). 14 poses: `arms_up, arms_forward, arms_down, elbow_bend_140, wrist_bend_70, knee_bend_140, hip_flex_90, hip_abduct_45, spine_twist_45, spine_bend_30, neck_turn_70, neck_tilt_30, finger_curl_90, squat`.
  - `agent.skin.check_deformation(mesh_obj, armature_obj, poses=ROM_HUMANOID, *, stretch_limit: float = 1.6, compress_limit: float = 0.5) -> dict`. Per pose: `{"max_stretch", "p99_stretch", "collapsed_faces", "self_intersection_pairs", "new_intersections", "worst_verts"}`. Also writes the float point attribute `agent_deform_error` (worst over poses) for `snapshot` ATTRIBUTE mode, and restores the pose afterwards.

- [ ] **Step 1: Write failing tests:**
  - cylinder (h = 2, 64 rings) with 2 bones: weights normalised; bottom ≈ (1, 0), top ≈ (0, 1), middle 0.5 ± 0.15;
  - an unconnected sleeve shell around it gets no zero-weight vertices (the case where bone heat fails);
  - `check_weights` flags a deliberately unnormalised vertex;
  - `elbow_bend` p99 stretch from `bind` < the same with all weight on one bone;
  - scaled and parented rig works.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: geodesic voxel skinning and deformation diagnostics`.

### Task 17: RBF pose-space correctives

**Files:**
- Create: `scripts/modules/agent/rig/rbf.py`
- (Changed while implementing: no `bpy.app.driver_namespace` function. Python-function drivers only run with
  Python auto-run on, so a reopened file would lose its correctives. The drivers are plain expressions chained
  through `agent_rbf:*` custom properties on the shape-key datablock: per-bone angle, then kernel, then
  weighted sum. Each stays under the 256-character expression limit.)
- Test: `tests/python/agent/test_rbf.py`

**Interfaces:**
- Produces:
  - `agent.rig.rbf.add_pose_driver(armature, mesh_obj, name: str, driver_bones: Sequence[str], poses: Sequence[dict], *, kernel: str = "GAUSSIAN", radius: float | None = None) -> None`.
    - Each pose is `{"name", "rotations": {bone: (w, x, y, z)}, "shape_key": str | None}`.
    - The pose distance is Σ over bones of 2·acos|q1·q2|. Solve Φ W = I with numpy and store everything in `armature["agent_rbf"][name]`.
    - Each shape key gets a driver `agent_rbf("<armature>", "<name>", "<pose>")` whose variables are the bones' rotation components (explicit dependencies).
  - `agent.rig.rbf.make_corrective(mesh_obj, armature, pose: dict[str, tuple[float, float, float, float]], shape_name: str, posed_target) -> bpy.types.ShapeKey`. `posed_target` is an (N, 3) world array or a callable on posed positions. The rest delta is inverse(Σ w_b M_b) · posed delta.
  - `agent.rig.rbf.volume_fix(mesh_obj, armature, pose, region_group: str, *, amount: float = 1.0, shape_name: str | None = None) -> bpy.types.ShapeKey`.
  - `agent.rig.rbf.export_pose_drivers(armature, filepath: str) -> dict`. JSON for UE PoseDriver: Blender (x, y, z) → UE (x, −y, z); quaternions written as UE (x, −y, z, −w) order X, Y, Z, W, documented in the file header.

- [ ] **Step 1: Write failing tests** (2-bone arm cylinder):
  - pose table `rest` (no shape) and `bent90` → `elbow_fix`; driver value ≈ 0 at rest and ≈ 1 at bent90 (± 0.02), in (0.2, 0.8) at bent45;
  - `make_corrective` with target = posed + n × 0.01 → posed mesh at value 1 matches within 1e-4;
  - export writes the expected keys.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: RBF pose drivers and correctives`.

### Task 18: Secondary chains, collision capsules, spring-bone export and preview sim

**Files:**
- Create: `scripts/modules/agent/rig/secondary.py`, `scripts/modules/agent/rig/springbone.py`
- Test: `tests/python/agent/test_springbone.py`

**Interfaces:**
- Consumes: `agent.rig.add_chain` (Task 15).
- Produces:
  - `agent.rig.chains_from_curves(armature, curves, parent: str, *, bones_per_chain: int = 5, prefix: str = "hair") -> list[list[str]]`
  - `agent.rig.chains_from_strips(armature, mesh_obj, parent: str, *, root_hint: Vector, bones_per_chain: int = 5, prefix: str = "hair", island_min_verts: int = 8) -> list[list[str]]` (one chain per island, root nearest `root_hint`; island vertices weighted by their parameter along the chain, linear between neighbouring bones)
  - `@dataclass Capsule(bone: str, radius: float, head: Vector, tail: Vector)` in bone space
  - `agent.rig.fit_capsules(mesh_obj, armature, bones: Sequence[str] | None = None, *, weight_threshold: float = 0.5, radius_percentile: float = 60.0) -> list[Capsule]` (stored in `armature["agent_colliders"]`)
  - `@dataclass SpringSettings(stiffness=1.0, drag=0.4, gravity_power=0.0, gravity_dir=(0.0, 0.0, -1.0), hit_radius=0.02)`; `agent.rig.set_spring(armature, bones: Sequence[str], settings: SpringSettings) -> None`
  - `agent.rig.export_springbones(armature, filepath: str, *, format: str = "VRMC_springBone") -> dict`
    - `VRMC_springBone`: VRMC_springBone 1.0 fields `specVersion, colliders[{node, shape:{sphere|capsule}}], colliderGroups[{name, colliders}], springs[{name, joints[{node, hitRadius, stiffness, gravityPower, gravityDir, dragForce}], colliderGroups}]`, plus `agent_nodes` (bone names in node order).
    - `"AGENT_UE"`: the same content in UE units (cm, (x, −y, z)).
  - `agent.rig.simulate_springs(armature, *, frames: int = 120, fps: int = 60, wind=(0.0, 0.0, 0.0), bake: bool = False) -> dict` → `{"max_penetration", "max_angle_from_rest"}`. Verlet per the VRM algorithm: inertia × (1 − drag), stiffness toward the rest direction, gravity, sphere/capsule push-out, length constraint. `bake` keys the action `SpringBake`.

- [ ] **Step 1: Write failing tests:**
  - a 1-island hair strip → a 5-bone chain whose root is nearest `root_hint`;
  - capsule on a cylinder limb of radius r → radius within ±10 % of r;
  - VRMC export: every joint and collider node index is valid, and all required keys and types are present;
  - simulate with gravity 1 and a capsule below the chain → `max_penetration < 0.1 × hit_radius`, tip below root after 120 frames.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: secondary chains, capsules, spring-bone export and sim`.

---

## Phase D — Textures and UVs (characters)

### Task 19: Mesh-map ray baking (C++)

**Files:**
- Create: `source/blender/python/agent/agent_mesh_maps.cc`
- Create: `scripts/modules/agent/texture/__init__.py`, `scripts/modules/agent/texture/mesh_maps.py`
- Test: `tests/python/agent/test_mesh_maps.py`

**Interfaces:**
- Produces: `_agent.bake_mesh_maps(low, uv_map: str, width: int, height: int, maps: Sequence[str], *, low_matrix, high=None, high_matrix=None, cage_extrusion: float = 0.0, max_distance: float = 0.0, ao_distance: float = 0.0, samples: int = 64, tangents: buffer | None = None /*float32 corners*4*/, seed: int = 0, padding: int = 4) -> dict[str, bytes]`.
  - Maps: `AO, THICKNESS, CURVATURE, POSITION, WORLD_NORMAL, TANGENT_NORMAL, HEIGHT`.
  - Every map is RGBA float32 W×H: single-value maps are replicated into RGB, and A is coverage.
  - Rays come from the cage (the low surface pushed out along the interpolated normal by `cage_extrusion`) towards the high mesh, or from the low surface itself when `high` is None.
  - AO uses cosine-weighted Hammersley samples with a per-texel rotation.
  - CURVATURE is per-vertex dihedral mean curvature, remapped to 0..1 with 0.5 meaning flat.
  - TANGENT_NORMAL is OpenGL (+Y).
- Produces: `agent.texture.bake_mesh_maps(low_obj, *, high_obj=None, size: int = 2048, maps=("AO", "CURVATURE", "THICKNESS", "POSITION", "WORLD_NORMAL"), uv_map: str | None = None, samples: int = 64, cage_extrusion: float | str = "AUTO", out_dir: str | None = None) -> dict[str, bpy.types.Image]`. `AUTO` extrusion is 1.25 × the maximum distance from the low vertices to the high surface. Writes 16-bit PNGs when `out_dir` is set.

- [ ] **Step 1: Write failing tests:**
  - flat low plane over a high plane with a hemisphere bump → TANGENT_NORMAL at the bump centre ≈ (0.5, 0.5, 1.0) ± 0.03 and tilted on the bump's flank;
  - AO in the inner corner of an open box < AO at a face centre;
  - CURVATURE of high-cube edges > 0.55;
  - POSITION at the plane centre ≈ (0.5, 0.5, 0.5);
  - 1024², 32 samples on 100 k triangles < 20 s.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: mesh-map ray baking`.

### Task 20: Texture layer stack and one-call multi-channel bake

**Files:**
- Create: `scripts/modules/agent/texture/layers.py`, `scripts/modules/agent/texture/bake.py`
- Test: `tests/python/agent/test_layers.py`

**Interfaces:**
- Consumes: `agent.schema.build_node_tree` (Task 6), `agent.texture.bake_mesh_maps` (Task 19), `agent.checkpoint.transaction` (Task 7).
- Produces: `agent.texture.CHANNELS: dict[str, tuple[str, object]]` — `base_color ("COLOR", (0.8, 0.8, 0.8, 1))`, `roughness ("FLOAT", 0.5)`, `metallic ("FLOAT", 0.0)`, `height ("FLOAT", 0.5)`, `normal ("NORMAL", None)`, `emission ("COLOR", (0, 0, 0, 1))`, `ao ("FLOAT", 1.0)`, `specular_mask ("FLOAT", 0.0)`, `shadow_threshold ("FLOAT", 0.5)`, `ramp_id ("FLOAT", 0.0)`, `outline_width ("FLOAT", 1.0)`.
- Produces: `@dataclass Mask(kind: str /*IMAGE|VERTEX_COLOR|MESH_MAP|PROCEDURAL*/, source: str, channel: str = "R", invert: bool = False, levels: tuple[float, float] = (0.0, 1.0))`.
- Produces: `class agent.texture.LayerStack`:
  - constructors: `create(material, channels: Sequence[str] = ("base_color", "roughness", "metallic", "normal")) -> LayerStack`, `load(material) -> LayerStack`;
  - adding layers: `add_fill(name, values: dict[str, object], *, blend="MIX", opacity=1.0, mask: Mask | None = None, index: int | None = None) -> str`, `add_image(name, path, channels: dict[str, str], *, projection="UV", ...)`, `add_procedural(name, kind: str, params: dict, channels: dict[str, object], ...)`, `add_gradient(name, axis: str, stops: Sequence[tuple[float, tuple]], *, channels=("base_color",), space="OBJECT", ...)`, `add_paint(name, *, size=2048, channels=...)` (blank images for numpy writes);
  - editing: `remove(name)`, `move(name, index)`, `set(name, **props)`;
  - reading and output: `layers() -> list[dict]`, `compile() -> None`.
  - State is JSON in `material["agent_layers"]`. Node groups are named `AGT_<material>_<channel>`.
  - Blends map to `ShaderNodeMix` blend types: MIX, MULTIPLY, SCREEN, OVERLAY, ADD, SUBTRACT, DARKEN, LIGHTEN, SOFT_LIGHT, LINEAR_LIGHT, DIFFERENCE.
  - Height layers feed Bump. Normal-map layers combine as normalize(n1.xy + n2.xy, n1.z · n2.z).
  - Non-PBR channels are exposed as AOV outputs.
- Produces: `agent.texture.bake_channels(obj, *, channels: Sequence[str] | None = None, size: int = 2048, uv_map: str | None = None, out_dir: str, margin: int = 8, device: str = "GPU", udim: bool = False) -> dict[str, str]`.
  - One call bakes every channel: Cycles EMIT bake per channel through a temporary emission route, inside `checkpoint.transaction()`. Non-colour channels are linear 16-bit, base_color is sRGB, and normal uses a tangent NORMAL bake.
  - Falls back to CPU if no GPU device is available.

- [ ] **Step 1: Write failing tests:**
  - red fill + blue MULTIPLY layer at opacity 0.5, masked by a gradient → one Principled BSDF in the tree; `load` round-trips `layers()`;
  - `bake_channels` on a 64² plane returns a file per channel; base_color pixel equals the analytic value ± 2/255; roughness fill 0.3 → 0.3 ± 0.01;
  - `move` changes the result;
  - an unknown channel → `ValueError`.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: node-group texture layer stack and multi-channel bake`.

### Task 21: Channel packing and engine export presets

**Files:**
- Create: `scripts/modules/agent/texture/pack.py`
- Test: `tests/python/agent/test_pack.py`

**Interfaces:**
- Produces: `agent.texture.PRESETS: dict[str, dict[str, str]]` — `ORM {"R": "ao", "G": "roughness", "B": "metallic"}`, `RMA {"R": "roughness", "G": "metallic", "B": "ao"}`, `ANIME_LIGHTMAP {"R": "specular_mask", "G": "shadow_threshold", "B": "metallic", "A": "ramp_id"}`.
- Produces: `agent.texture.pack(sources: dict[str, str | np.ndarray | float], layout: str | dict[str, str], filepath: str, *, size: int | None = None, bit_depth: int = 8, invert: frozenset[str] = frozenset()) -> str`. Mismatched sizes raise `ValueError` unless `size` is given. `<UDIM>` in a path expands per tile.
- Produces: `agent.texture.convert_normal(src: str, dst: str, *, to: str = "DIRECTX") -> str` (flips G).
- Produces: `agent.texture.export_texture_set(baked: dict[str, str], out_dir: str, name: str, *, preset: str = "UE_STANDARD") -> dict[str, str]`. `UE_STANDARD` gives `T_<name>_BC` (sRGB), `T_<name>_N` (DirectX), `T_<name>_ORM`. `UE_ANIME` adds `T_<name>_ILM` (ANIME_LIGHTMAP) and `T_<name>_SDF` when a face SDF is present.

- [ ] **Step 1: Write failing tests:**
  - ORM from constants (0.1, 0.5, 0.9) → pixel = (0.1, 0.5, 0.9) ± 1/255;
  - DirectX conversion gives g → 1 − g;
  - 16-bit precision holds within 1/65535 × 2;
  - mismatched sizes → `ValueError`;
  - `UE_ANIME` writes four files.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: channel packing and UE export presets`.

### Task 22: UV tools — islands, texel density, straighten, pack, distortion

**Files:**
- Create: `scripts/modules/agent/uv.py`
- Test: `tests/python/agent/test_uv.py`

**Interfaces:**
- Produces:
  - `@dataclass Island(index: int, faces: np.ndarray, uv_area: float, area_3d: float, bbox: tuple[float, float, float, float])`; `agent.uv.islands(obj, uv_map: str | None = None) -> list[Island]`
  - `agent.uv.texel_density(obj, texture_size: int, uv_map=None) -> dict` → `{"islands": [(index, px_per_m)], "min", "max", "mean", "stdev"}`
  - `agent.uv.set_texel_density(obj, px_per_m: float, texture_size: int, uv_map=None, islands: Sequence[int] | None = None) -> None`
  - `agent.uv.straighten(obj, uv_map=None, islands=None) -> dict` → `{"straightened": [...], "skipped": [(index, reason)]}`. Quad-grid islands are re-laid as rectangles with row and column lengths averaged from 3D, keeping density.
  - `agent.uv.pack(objects, uv_map=None, *, texture_size: int = 2048, margin_px: int = 8, rotate: bool = True, keep_density: bool = True) -> dict` → `{"utilization", "scale"}` (deterministic skyline packing of island AABBs, one uniform scale)
  - `agent.uv.distortion(obj, uv_map=None) -> dict` → `{"area": {"mean", "max"}, "angle": {"mean", "max"}, "worst_faces"}`
  - `agent.uv.overlaps(obj, uv_map=None) -> dict` (from `mesh_health`)

- [ ] **Step 1: Write failing tests:**
  - smart-projected cube with `set_texel_density(512, 2048)` → every island within ±1 %;
  - a bent strip with jittered UVs after `straighten` → u is equal per column within 1e-5;
  - packing 20 random islands → no overlaps, utilisation > 0.6, minimum gap ≥ margin;
  - distortion of a perfect grid = 0 ± 1e-6.
- [ ] **Step 2:** Run. Expected: FAIL. **Step 3:** Implement. **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `agent: UV islands, texel density, straighten, pack, distortion`.

---

## Phase E — Environment art (after A–D are done)

### Task 23: Trim sheets and kit export

**Files:**
- Modify: `scripts/modules/agent/uv.py`, `scripts/modules/agent/texture/pack.py`
- Test: `tests/python/agent/test_trim.py`

**Interfaces:**
- Produces:
  - `@dataclass TrimRow(name: str, v0: float, v1: float, tileable_u: bool = True)` and `@dataclass TrimSheet(name: str, size_px: int, rows: list[TrimRow])`
  - `agent.uv.trim_align(obj, trim: TrimSheet, *, assignments: dict[int, str] | str = "AUTO", px_per_m: float, uv_map=None) -> dict`. Straightened strips span exactly v0..v1; u follows `px_per_m` and may leave 0..1 on tileable rows. `AUTO` assigns by the strip's 3D width to the row with the closest height.
  - `agent.texture.export_kit(objects, out_dir: str, *, preset: str = "UE_STANDARD", size: int = 2048) -> dict[str, dict[str, str]]`

- [ ] **Step 1: Write failing tests:** a 0.25 m strip assigned to row (0.5, 0.625) → island v ∈ [0.5, 0.625], spanning the row, with u-density within 1 % of target; `export_kit` on two objects → two texture sets.
- [ ] **Step 2–4:** Run (FAIL), implement, then run (PASS).
- [ ] **Step 5:** Commit `agent: trim-sheet alignment and kit export`.

---

## Phase F — Validation and handover

### Task 24: Real-asset validation on a Wanderlight hero (read-only copy)

**Files:**
- Create: `tools/agent/validate_hero.py`, `doc/agent/validation.md`, `doc/agent/img/*`

- [ ] **Step 1:** Copy one hero's source asset from `~/Documents/Unreal Projects/Wanderlight/SourceArt/Heroes/` into the scratchpad. Nothing is written back to Wanderlight.
- [ ] **Step 2:** Run the following, and record numbers and snapshot sheets in `doc/agent/validation.md`:
  - health;
  - multiview (CLAY, wire, NORMAL);
  - `check_weights` and `check_deformation` on its existing weights versus `skin.bind`;
  - `normals.from_proxy` + `face_sdf.bake` on the face;
  - `chains_from_strips` on the hair + `fit_capsules` + `export_springbones` + `simulate_springs`;
  - `bake_mesh_maps` + a three-layer stack + `bake_channels` + `export_texture_set(UE_ANIME)`.
- [ ] **Step 3:** Commit `doc: real-asset validation`.

### Task 25: Docs, API reference, review, handover

**Files:**
- Create: `doc/agent/README.md` — what is in the build, launch, the two-step switch (repoint `~/.local/bin/blender`; point the `blender` MCP entry at `~/BlenderAgent/install/mcp_server` or set `BLENDER_MCP_PORT=9877`), known limits
- Modify: regenerate the MCP `data/api/agent.*.rst`

- [ ] **Step 1:** Run `tools/agent/run_tests.sh` and the MCP pytest suite. Expected: all PASS.
- [ ] **Step 2:** Whole-branch review (`feature-dev:code-reviewer`), then fix high-priority findings.
- [ ] **Step 3:** Reinstall. Register the MCP server entry `blender-agent` (user scope, `BLENDER_MCP_PORT=9877`). The existing `blender` entry stays.
- [ ] **Step 4:** Commit `doc: BlenderAgent README and API reference`. Update project memory and cross-project learning.

## Execution notes

- Builds are serialised: only the main thread runs `build.sh` and `install.sh`. Python-only tasks (6, 11, 12, 13, 15, 17, 18, 20–23) can run in parallel forked lanes. Those lanes test through `test_bootstrap.py` against the installed binary and own disjoint files.
- C++ tasks (4, 5, 7, 9, 10, 14, 16, 19) run in the main thread. Each lands with its test and one rebuild of `bf_python_agent` + relink.
