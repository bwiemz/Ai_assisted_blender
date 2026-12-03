# BlenderAgent, gap list 4: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make BlenderAgent easier for an AI to use, and add the asset tools that agents now write by hand. The list comes from how the build is used in ResonantHorizon: Gemini's notes, and 66,000 lines of hand-written Blender scripts there.

**Architecture:** The same three layers as the earlier plans ([gap list 1](2026-12-01-blender-agent-plan.md), [2](2026-12-02-gap-list-2-plan.md), [3](2026-12-02-gap-list-3-plan.md)).
- **G16–G18 (using the build):** changes to the MCP server (`tools/agent/mcp_server/blmcp`), the bridge add-on (`scripts/addons_core/agent_bridge`), and the `agent` helpers every module shares.
- **G19–G24 (new tools):** new Python modules in `agent`, listed in `agent.SUBMODULES`: `script`, `image`, `job`, `reference`, `ingest`, `hair`, `motion`, `lipsync`, `shapes`. The automatic seams join `agent.uv`.
- **No C++ is planned.** Every kernel here is numpy-sized, or uses what 5.3 or `_agent` already has: `raster_view`, QuadriFlow, Cycles bakes, `bpy.ops.uv.unwrap`. If a kernel takes more than 60 s on a 300k-triangle source, it moves into `_agent` the way the earlier kernels did.

**Tech Stack:**
- Blender 5.3.0 Python API: bmesh, `blf.bind_imbuf`, `imbuf`, pose-library assets (`Action.asset_mark`), Cycles bakes, `bpy.ops.uv.unwrap`, glTF/FBX import, and `bpy.data.libraries.write`.
- Python 3.13 with the bundled numpy and the standard library (`wave` for audio). unittest.
- The MCP server: FastMCP in its own venv, plus `subprocess` for the headless bridge and jobs.

**Spec:** the list Brandon approved on 2026-12-03 ("yes go ahead"). It was drawn from Gemini's ResonantHorizon notes (`learning_proposal.md`) and from that project's `Tools/blender/` scripts.

AI usability:
1. Live tools fail unless a BlenderAgent window is open. The bridge can already run headless (`--command agent_bridge`), but nothing starts it, and the error does not mention it.
2. Result dictionaries are undocumented, so Gemini guessed four keys wrong: `median` in `texel_density`, a top-level `mean` in `distortion`, `over_limit` in `check_weights`, and `prim_count` in `usd.inspect`.
3. `snapshot` skips wireframe only above about 102,000 edges, so heads of 45k–75k triangles came out solid black.
4. Operator results. A correction found while planning: errors already raise, and warnings already reach the captured stdout (`bpy_operator_function.cc` writes reports with `PySys_WriteStdout`). What is missing is an operator that returns CANCELLED without a reason, and any per-operator result in structured form.
5. Labelled QA sheets: the scripts hold 5 copies of a text-drawing helper, plus 3 each of sheet-stitching and QA-render helpers.
6. No way to see what an edit changed: checkpoints save, restore and list, but cannot be compared.
7. Long operations block a single MCP call; the socket timeout is 300 s and ResonantHorizon's client allows 600 s.
8. Boilerplate: `clear_scene` ×15, `select_only` ×9, `parse_args` ×6, plus helpers that flip images top-down.

Features:
1. Cleanup for image-to-3D meshes (`meshy_character_ingester.py`, 3,950 lines). New here:
   - removing baked-in lighting;
   - splitting fused parts;
   - symmetry;
   - texture transfer;
   - one pipeline call.
2. Anime hair (`anime_hair_v6.py`, 1,585 lines): ribbons and clumps from guides, atlas UVs, tangents, springs.
3. Keyframe animation from intent (`anim_generator.py`, 3,786 lines): locked-foot cycles, a pose library, templates with anticipation and overshoot, follow-through.
4. Lip sync (`upgrade_true_3d_lipsync_rig.py`, 3,720 lines): visemes from timed text or audio, keyed onto ARKit shapes, plus the mouth interior.
5. Shape builders with clean topology and UVs (`env_builder.py` 4,824 lines, `anime_sculpt_v5.py`): loft, sweep, lathe, tube, arch, roof, stairs, railing.
6. Automatic UV seams: `uv` packs, straightens and measures, but cannot cut seams.
7. Checking against the concept art: compare the model with the 3-view turnaround the pipeline starts from.

Out of scope:
- The measured shortfalls in the README's known limits: auto-bind stretch, ZRemesher-class retopology, the speed of the Python spring preview.
- Environment art. Brandon put it after the gap lists.
- Moving ResonantHorizon's older scripts onto `agent` calls. That is Gemini's work in that project.

## Global Constraints

- Everything in the earlier plans' Global Constraints still holds, except the branch:
  - Work in worktree W (`~/BlenderAgent/blender/.claude/worktrees/agent`, which `~/BlenderAgent/build` compiles) on branch `feat/gap-list-4`, made from local `main` at 4cabfcba.
  - Never write to the stock install, its config, `~/.local/bin/blender` or the `blender` MCP entry.
  - Never bind 9876 or 9877 in tests. A BlenderAgent window Brandon has open on 9877 is never touched.
  - Python is typed, clean under ruff and basedpyright, and depends on nothing Blender does not bundle.
  - Every public function has a docstring.
  - Results are deterministic, with `seed` where randomness is involved.
  - Wrong input raises `TypeError` or `ValueError` naming the input. MCP callers send any JSON type.
  - Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. This is the fork; upstream submissions carry no AI trailer.
- **Additive changes only.** No existing function, parameter or result key is removed or renamed: Gemini's ResonantHorizon skill documents the current keys.
- **No network calls.** Lip sync takes alignment data from the caller (ElevenLabs returns it) and never calls a service.
- **Wanderlight and ResonantHorizon assets are read-only:** copy them to scratch first. ResonantHorizon is Gemini's working tree, so none of its files are edited.
- **Transforms:** lengths are world units, converted by the object's scale, and rotated, scaled or parented objects are honoured.
- **Image arrays** keep the toolkit's convention, bottom row first. `agent.image` and `agent.reference` take an explicit, required `origin`.

## Review Focus

1. **A bridge started for the user must never collide with one already running.** If a bridge answers on the port, the MCP server uses it and starts nothing. The server stops only a child it started itself, and that child dies with the server, even after `kill -9`. Tests (Task 65): `autostart_reuses_running_bridge`, `child_exits_with_server`.
2. **Results must still behave as plain dicts.** For every valid key, `json.dumps`, `pickle`, `copy`, `in` and `.get` behave as before; only unknown keys change behaviour. Test (Task 68): `test_result_is_plain_dict_for_json`.
3. **Generated meshes are messy:** several shells, flipped and duplicated faces, z-fighting, loose vertices, holes, any orientation and scale, and 300k+ triangles. Ingest steps report these and never crash. Tests: Task 73 `test_clean_messy_inputs`; Task 75 `test_failed_step_rolls_back`.
4. **Transformed objects:**
   - `auto_seams` on a scaled object (Task 72, `test_scaled_object`);
   - reference matching on a rotated object, where views are world-space (Task 71, `test_rotated_object`);
   - hair guides from a scaled curves object (Task 76, `test_ribbons_from_curves`).
5. **Rigs other than the UE5 mannequin.** Locomotion and templates go through `mocap.character.characterize`. A rig from `mocap_rigs.py` works; a rig missing a slot raises `ValueError` naming it. Test (Task 78): `test_locomotion_on_other_rig`.
6. **Jobs and memory.** At most `BLENDER_AGENT_MAX_JOBS` (default 2) run at once, and the rest queue. Test (Task 67): `jobs_queue_beyond_limit`.

---

## G16: The MCP server and bridge

### Task 65: A headless bridge on demand

**Files:**
- Create `tools/agent/mcp_server/blmcp/tools_helpers/bridge_process.py`.
- Modify:
  - `tools_helpers/connection.py` (`send_code`, `_read_token` and the error texts);
  - `tools/agent_tools.py` (a new `agent_bridge` tool);
  - the screenshot toolcode files (`get_screenshot_of_*_toolcode.py`);
  - the server instructions;
  - `doc/agent/README.md`.
- Test: new checks in `tools/agent/mcp_smoke.py`.

**Interfaces:**
- Environment:
  - `BLENDER_AGENT_AUTOSTART`: `"1"` by default; `"0"` turns autostart off.
  - `BLENDER_PATH` (existing) and `BLENDER_MCP_PORT` (existing).
- `bridge_process.running(host: str, port: int) -> bool`: the token file exists and a TCP connect succeeds.
- `bridge_process.ensure_bridge(host: str, port: int, *, blend_file: str | None = None, timeout: float = 60.0) -> dict`, returning `{"started": bool, "pid": int | None, "headless": bool | None, "blend_file": str | None}`.
- `bridge_process.stop_own_bridge() -> bool`.
- `bridge_process.status() -> dict`, returning `{"connected", "started_by_server", "pid", "headless", "blend_file", "port"}`.
- The MCP tool `agent_bridge(action: Literal["status", "start", "stop"], blend_file: str | None = None) -> dict`:
  - `start` refuses when a bridge already answers, naming who owns it.
  - `stop` stops only the server's own child.

Design decisions:
- **When to start.** Before reading the token, `send_code` and `call_agent` call `ensure_bridge`, unless `BLENDER_AGENT_AUTOSTART=0`.
  - Command: `[BLENDER_PATH, "--background", *([blend_file] if blend_file else []), "--command", "agent_bridge", "--port", str(port)]`.
  - No `--factory-startup`, because the bridge is enabled in the portable config.
- **Readiness.** Poll every 0.2 s until the token file appears and the port accepts. On timeout, kill the child and raise `ConnectionError` with its last 20 stderr lines.
- **A stale token** (Blender crashed): the token exists but the port refuses. Treat it as not running; the new bridge overwrites the token.
- **Lifetime.**
  - Start the child with `preexec_fn` calling `prctl(PR_SET_PDEATHSIG, SIGTERM)` through ctypes (Linux), so it dies with the server.
  - On `atexit` and SIGTERM, send terminate, wait 10 s, then kill.
- **The first response after a start** carries `"notice"`: "Started a headless BlenderAgent bridge (pid N, empty file). It has no window: screenshot tools are unavailable; use agent_snapshot."
- **Screenshot toolcode** raises, when `bpy.app.background` is true, "This bridge runs headless and has no window to capture; use agent_snapshot or render_viewport_to_path."
- **The error when autostart is off or fails** names all three ways to fix it:
  - open `blender-agent`;
  - run `blender-agent --background [file.blend] --command agent_bridge --port {port}`;
  - call `agent_bridge(action="start")`.

  It also says the `*_for_cli` tools need no bridge.

- [ ] Tests in `mcp_smoke.py`, on a free private port, against the installed build:
  - `autostart`: with no bridge on the port, `execute_blender_code("result = bpy.app.background")` returns True, carries the notice, and `agent_bridge("status")` shows `started_by_server` and a pid.
  - `autostart_reuses_running_bridge` (Review Focus 1): with a bridge started by the smoke test itself, a call starts nothing. `status().started_by_server` is False, and exactly one `agent_bridge --port P` process is running.
  - `autostart_off`: with `BLENDER_AGENT_AUTOSTART=0`, the error contains `--command agent_bridge` and `_for_cli`.
  - `child_exits_with_server` (Review Focus 1): after the MCP session closes, and separately after `kill -9` of the server, the child's pid is gone within 15 s.
  - `headless_screenshot_error`: `get_screenshot_of_window_as_image` fails with "agent_snapshot" in the message.
- [ ] Implement. Run `tools/agent/install.sh`, then `tools/agent/mcp_smoke.py`. Commit.

### Task 66: Operator results and change reports

**Files:**
- Create `scripts/addons_core/agent_bridge/op_recorder.py`.
- Modify:
  - `mcp_to_blender_server.py` (`_execute_code`);
  - `scripts/modules/agent/checkpoint.py` and `scripts/modules/agent/_mcp.py`;
  - MCP `tools/agent_tools.py` (`agent_checkpoint` gains `diff`) and the `execute_blender_code.py` docstring.
- Tests: `test_bridge.py` and `test_checkpoint.py`.

**Interfaces:**
- `op_recorder.recording() -> ContextManager[list[OpCall]]`. While it is active, `bpy.ops._op_create_function` is wrapped, and every call made through `bpy.ops` is recorded, including calls inside `agent` functions. The original function is restored in `finally`.
  - Each `OpCall` is `{"op": "mesh.primitive_cube_add", "result": ["FINISHED"] | "ERROR", "reports": [{"type": "WARNING", "message": str}], "seconds": float}`.
- New response fields of `execute_blender_code`:
  - `operators`: the calls whose result is not exactly FINISHED or that made reports, at most 50 in order.
  - `operators_total`: the count of all calls.
  - For each CANCELLED with no report, a `warnings` line: "bpy.ops.X returned CANCELLED without a reason: check the mode, the active object and the selection".
- `checkpoint.diff(name: str, *, limit: int = 200) -> dict`, returning `{"added": {idtype: [names]}, "removed": {...}, "changed": {"OBJECT:Cube": [aspects]}, "truncated": bool}`.
  - Aspects come from a fixed set: `transform`, `parent`, `data`, `modifiers`, `materials`, `visibility`, `mesh.topology`, `mesh.positions`, `mesh.attributes`, `shape_keys`, `action`, `pose`, `node_tree`, `image.pixels`, `image.size`, `custom_properties`.
- `execute_blender_code(checkpoint=True)`: on success the response carries `changes`, the diff against the request checkpoint with `limit=50`, taken before the checkpoint is dropped.
- MCP `agent_checkpoint(action="diff", name=...)`.

Design decisions:
- **Reports.** They are read per call by swapping `sys.stdout` for a tee during the call, then parsing lines `^(Debug|Info|Operator|Property|Warning|Error|Invalid Input Error|Invalid Context Error|Out Of Memory Error): (.*)$`. The tee still writes everything to the outer capture, so `stdout` is unchanged.
- **The summary behind `diff`.** `push` stores a summary of the file next to the checkpoint.
  - Data-block names and counts for every ID type.
  - Fingerprints for objects, meshes, materials, node groups, images, actions, armatures, collections, curves, cameras, lights, worlds and scenes.
  - Mesh positions are hashed with `hashlib.blake2b` over the whole array below `sculpt.DENSE_FACES` vertices. Above it, the same 4096-sample hash the sculpt index uses.
  - Images hash their pixels only while `is_dirty`, and otherwise their filepath and size.
  - `restore`, `drop` and `clear` keep these summaries in step with the checkpoints.

- [ ] Tests:
  - `test_bridge.py` registers three test operators: one returns CANCELLED silently, one reports WARNING and finishes, one reports ERROR.
    - `test_cancelled_operator_is_reported`: the call appears in `operators` with `["CANCELLED"]`, and its warning line is present.
    - `test_operator_warning_is_structured`: `reports == [{"type": "WARNING", "message": ...}]`, and `stdout` still holds the line.
    - `test_error_operator_recorded_and_raises`: the response is an error, and `operators` lists the call with `"ERROR"`.
    - `test_recording_restores_ops`: after a run that raised, `bpy.ops._op_create_function` is the original.
    - `test_execute_reports_changes`: with `checkpoint=True`, adding a cube gives `changes.added.OBJECT == ["Cube"]`.
  - `test_checkpoint.py`:
    - `test_diff_reports_changes`: push, then add an object, move another, edit mesh positions, add a modifier and delete a material. The diff lists exactly those changes, each under its aspect.
    - `test_diff_empty_when_unchanged`.
    - `test_diff_dense_mesh_sampled`: on a 2M-face `make_dense` mesh, push plus diff takes under 2 s, and a `sculpt.stroke` shows as `mesh.positions`.
- [ ] Implement. Run `tools/agent/run_tests.sh "test_bridge"` and `"test_checkpoint"`, then `mcp_smoke.py`. Commit.

### Task 67: Long jobs

**Files:**
- Create `tools/agent/mcp_server/blmcp/tools_helpers/jobs.py`, `tools/agent/mcp_server/blmcp/tools/agent_jobs.py` and `scripts/modules/agent/job.py`.
- Tests: `mcp_smoke.py` and `tests/python/agent/test_job.py`.

**Interfaces:**
- MCP tools:
  - `agent_job_start(code: str, blend_file: str | None = None, from_live: bool = True, timeout: float = 3600.0, label: str | None = None) -> dict`, returning `{"job_id", "state", "blend_file"}`.
  - `agent_job_status(job_id: str | None = None) -> dict`. Without an id it lists every job. Each entry: `{"job_id", "label", "state", "progress" (0..1 or None), "message", "elapsed", "log_tail" (last 20 lines)}`.
  - `agent_job_result(job_id: str) -> dict`, returning `{"state", "result", "outputs": [paths], "stdout_tail", "error"}`.
  - `agent_job_cancel(job_id: str) -> dict`.
- States: `QUEUED`, `RUNNING`, `DONE`, `FAILED`, `CANCELLED`, `TIMED_OUT`.
- `agent.job.progress(fraction: float, message: str = "") -> None` prints `__AGENT_JOB_PROGRESS__ {json}`. Outside a job (no `AGENT_JOB_ID` in the environment) it does nothing.
- `agent.job.save(objects: Iterable[bpy.types.Object | str], filepath: str | None = None) -> str` writes the objects and their dependencies with `bpy.data.libraries.write`. It defaults to `<job dir>/out_<n>.blend` and prints `__AGENT_JOB_OUTPUT__ <path>`.
- `agent.job.load(filepath: str, *, replace: bool = False) -> list[str]`, for the live session: it appends the objects of a job output into the active collection. With `replace`, same-named objects are removed first.

Design decisions:
- **The code contract** is the same as `execute_blender_code`: the code sets `result`. It runs as `BLENDER_PATH --background <input> --python-expr <runner>`, with the runner shared with `blender_cli.py` and the same result prefix.
- **Job folders** are `$XDG_RUNTIME_DIR/blender-agent-jobs/<job_id>/`, mode 700, holding `code.py`, `log.txt`, `result.json`, the input and the outputs. The last 20 finished jobs are kept; older folders are deleted.
- **Where the job starts from.** With `from_live`, no `blend_file`, and a bridge connected, the server first has the bridge run `bpy.ops.wm.save_as_mainfile(filepath=<job dir>/input.blend, copy=True, relative_remap=True)`, so the job sees the live state. With no bridge, the job starts from an empty file.
- **Limits.** `BLENDER_AGENT_MAX_JOBS` (default 2) run at once, and the rest wait in order. A timeout kills the job (`TIMED_OUT`). Jobs die with the server through the same PDEATHSIG as Task 65.

- [ ] Tests:
  - `mcp_smoke.py`:
    - `job_runs_and_reports_progress`: five steps of `progress` with 0.3 s sleeps, then `result = 42`. While it runs, status is RUNNING with progress between 0 and 1. The result is DONE with 42.
    - `job_from_live_sees_live_state`: an object made through `execute_blender_code` is present in the job.
    - `job_output_round_trip`: a job makes `JobMade` and saves it, and `agent.job.load` in the live session brings it in.
    - `job_cancel`.
    - `job_timeout`: `timeout=2` with a 10 s sleep ends TIMED_OUT.
    - `jobs_queue_beyond_limit` (Review Focus 6): with `MAX_JOBS=1`, the second of two jobs stays QUEUED until the first finishes.
  - `test_job.py`:
    - `progress` does nothing outside a job;
    - `save`, delete, `load` round-trips the objects with their materials.
- [ ] Implement, install, run both, commit. Then review G16 (`feature-dev:code-reviewer` on the G16 files) and fix what it finds.

## G17: Results an agent cannot misread

### Task 68: Results that name their keys

**Files:**
- Create `scripts/modules/agent/_result.py` and `scripts/modules/agent/_stats.py`.
- Modify:
  - every module with a public function that returns a dict (78 today);
  - `agent/__init__.py` (`docs`) and `tools/agent/agent_api_rst.py`;
  - `tools/agent/run_tests.sh`, which sets `AGENT_CHECK_RESULTS=1`;
  - `usd.inspect`.
- Test: `tests/python/agent/test_api_results.py`.

**Interfaces:**
- The decorator `_result.returns(*keys: str, optional: tuple[str, ...] = (), nested: Mapping[str, Sequence[str]] | None = None, dynamic: bool = False)`.
  - It records the declaration on the function as `__agent_returns__`.
  - It wraps the result in `Result(source="module.function")`.
- `class Result(dict)`:
  - `__missing__` raises `KeyError`: "'medain' is not in uv.texel_density's result. Keys: islands, min, max, mean, median, ... Did you mean 'median'?", using difflib.
  - `get(key, default=None)` returns the default. For an undeclared key it also prints, once per source and key, "agent: 'prim_count_x' is not a key of usd.inspect's result (keys: ...)".
  - Nested dicts with declared keys become `Result`s too.
  - `__reduce__` gives back a plain dict, so pickle and deepcopy work.
- `_stats.summary(values: npt.ArrayLike) -> dict` returns `{"count", "min", "max", "mean", "median", "p5", "p95", "p99", "stdev"}`. It uses numpy's linear percentiles and `ddof=0`. Empty input gives count 0 and None for the rest.
- `agent.docs("module.function")` and `agent_api_reference` print a "Returns" block listing the declared keys, nested ones included.
- With `AGENT_CHECK_RESULTS=1`, the decorator checks every call: all declared keys except `optional` are present, and no undeclared key is returned. Otherwise it raises `AssertionError` naming the function and the keys. `dynamic=True` (keys like channel names or group names) skips the check but keeps `__missing__`.

Design decisions:
- **Additive only.**
  - Statistics gain the missing `summary` keys:
    - `uv.texel_density` gains `median`, `p5` and `p95`;
    - `uv.distortion`'s `area` and `angle` gain `median` and `p95`;
    - each pose in `skin.check_deformation` gains `p95_stretch` and keeps `p99_stretch`;
    - every other result with a `mean` key: find them with `grep -n '"mean"'`.
  - `usd.inspect` gains `"prim_count": len(prims)`. It was never a key, and agents expect it.
- **Declaring keys.** The keys each function declares are the ones its docstring's `:return:` already describes. Where the docstring and the code disagree, the code wins, and the docstring is corrected in the same commit.

- [ ] Tests:
  - `test_every_dict_function_declares_returns`: every public callable in `SUBMODULES` annotated as returning a dict has `__agent_returns__`.
  - `test_missing_key_message`: `["median"]` works, and `["medain"]` raises with "Did you mean 'median'".
  - `test_get_unknown_key_hints`: the hint is printed once.
  - `test_result_is_plain_dict_for_json` (Review Focus 2): `json.dumps` is equal for the Result and its plain dict; a pickle round trip gives a `dict`; `isinstance(r, dict)`.
  - `test_stats_summary`: for 1..100, median is 50.5 and p95 is 95.05; empty input gives count 0.
  - `test_docs_list_returns`: `agent.docs("skin.check_weights")` contains `over_influence_verts`.
- [ ] Implement. The full suite with `AGENT_CHECK_RESULTS=1` (`tools/agent/run_tests.sh`) must pass. Commit.

### Task 69: Script harness and image I/O

**Files:** Create `scripts/modules/agent/script.py` and `scripts/modules/agent/image.py`. Test: `tests/python/agent/test_script_image.py`.

**Interfaces:**
- `script.args(**defaults: object) -> dict[str, object]` parses the argv after `--`:
  - `--name value`, `--flag` and `--no-flag`;
  - types come from the defaults: int, float, bool, str, and lists split on commas;
  - an unknown option raises `SystemExit(2)` with a usage line listing the options;
  - with no `--`, it returns the defaults.
- `script.reset(*, units: str = "METRIC", scale_length: float = 1.0) -> None` calls `read_factory_settings(use_empty=True)` and then sets the units.
- `script.select_only(objects: Iterable[bpy.types.Object | str], *, active: bpy.types.Object | str | None = None) -> None`.
- `script.emit(value: object) -> None` prints `__BLMCP_RESULT__` followed by the JSON, the prefix `blender_cli.py` reads.
- `script.main(*, reset: bool = True, **defaults)` is a decorator for `def run(args) -> object`. It acts only when the function's module is `__main__`:
  - it parses the args, resets, runs, and emits the result;
  - an exception prints `__BLMCP_ERROR__` with a JSON body of message and traceback, then exits 1.
- `image.read(source: str | Path | bpy.types.Image, *, origin: str) -> np.ndarray` returns H×W×4 float32. `origin` is required, `"TOP"` or `"BOTTOM"`. The values are as `Image.pixels` holds them, with no colour conversion.
- `image.write(path: str | Path, pixels: npt.ArrayLike, *, origin: str, bit_depth: int = 8) -> Path` goes through `texture._png.write_png`.
- `image.to_blender(pixels: npt.ArrayLike, name: str, *, origin: str, colorspace: str = "sRGB") -> bpy.types.Image`.
- `image.text(pixels: np.ndarray, text: str, xy: tuple[int, int], *, origin: str, size_px: int = 16, color: Sequence[float] = (1, 1, 1, 1)) -> np.ndarray` draws with `blf.bind_imbuf` into an `imbuf`. This works headless.
- `image.grid(cells: Sequence[np.ndarray], *, columns: int, origin: str, labels: Sequence[str] | None = None, pad: int = 4, background: Sequence[float] = (0.1, 0.1, 0.1, 1.0), label_px: int = 16) -> np.ndarray`.

- [ ] Tests:
  - `test_args_types`: `-- --size 512 --name a --fast --views front,back` is typed by its defaults, and an unknown option exits 2 with a usage line naming the options.
  - `test_read_write_origin`:
    - a TOP write read back as TOP is equal;
    - read as BOTTOM, it is the vertical flip;
    - `to_blender(origin="TOP")` puts `array[-1, 0]` at Blender's first pixel.
  - `test_origin_required`: `read` without `origin` raises `TypeError`.
  - `test_text_draws`: "AB" on a black 64×32 image changes pixels inside the box at `xy` only.
  - `test_main_emits_result`: a temporary script run in a subprocess (`--background --python s.py -- --n 3`) prints the result prefix with `{"n": 3}` and exits 0. A failing one prints the error prefix and exits 1.
- [ ] Implement, run, commit. Then review G17 and fix.

## G18: Seeing the work

### Task 70: Snapshot wire by density, labelled sheets

**Files:**
- Modify `scripts/modules/agent/snapshot.py`.
- MCP `tools/agent_tools.py`: a new `agent_qa_sheet` tool.
- Test: `test_snapshot.py`.

**Interfaces:**
- `WIRE_MIN_EDGE_PX = 4.0`. In each view, an object's wire is drawn only when the median projected length of its edges is at least that. `multiview` and `view_pixels` both follow this rule.
- `multiview` keeps `wire_skipped` (names) and adds `wire_notes: {name: {"median_edge_px": float, "views_skipped": [view]}}`.
- `sheet(panels: Sequence[Mapping[str, Any]], *, columns: int | None = None, size: int = 384, title: str | None = None, filepath: str | None = None) -> dict` returns `{"filepath", "width", "height", "panels": [labels]}`. Panel keys:
  - `objects`, required;
  - `view` (default "front"), `mode` (default "CLAY"), `label`;
  - `armature` with `pose` (rotations as `skin.resolve_pose` takes them, or a key of `skin.ROM_HUMANOID`);
  - `shape_keys` (`{name: value}`);
  - `frame`, `wire`, `attribute` and `uv_map`.

  Pose, shape keys and frame are applied for that panel and restored in `finally`.
- `poses(mesh_obj, armature_obj, poses: Mapping | None = None, *, views: Sequence[str] = ("front",), mode: str = "CLAY", size: int = 320, filepath: str | None = None) -> dict`. `poses=None` means `ROM_HUMANOID`.
- `expressions(obj, shapes: Sequence[str] | Mapping[str, float] | None = None, *, view: str = "front", size: int = 256, filepath: str | None = None) -> dict`. `None` means every non-basis key, at most 24.
- `compare(before, after, *, views: Sequence[str] = ("front", "right"), mode: str = "CLAY", labels: tuple[str, str] = ("before", "after"), size: int = 384, filepath: str | None = None) -> dict`.
- MCP `agent_qa_sheet(kind: Literal["poses", "expressions"], objects: list[str], armature: str | None = None, size: int = 320)` returns the PNG and the numbers, like `agent_snapshot`.

Design decisions:
- Labels use `agent.image.text` (Task 69) on a darkened strip at the top of each cell. The title is a row of its own.
- The projected edge length comes from `view_matrices` and the evaluated mesh's edges in numpy; it is cheap next to the raster.

- [ ] Tests:
  - `test_dense_head_wire_not_black` (spec 3): an icosphere of subdivision 6 (81,920 faces) scaled to 0.12 m, at size 320. It shows in `wire_notes`, and under 30 % of its cell is wire-coloured. A 1,280-face icosphere still has its wire drawn.
  - `test_sheet_labels_and_restores_pose`: two pose panels on the `test_skin` fixture.
    - The PNG is two cells wide, plus the title row.
    - The pose bones' rotations afterwards equal those before, exactly.
    - Shape key values are restored.
  - `test_expressions_lists_keys`: `anime_head` plus `add_arkit_shapes(only=4 names)` gives 4 panels.
  - `test_compare_layout`.
- [ ] Implement, run, commit.

### Task 71: Matching the concept turnaround

**Files:**
- Create `scripts/modules/agent/reference.py`.
- MCP `tools/agent_tools.py`: `agent_reference_match`.
- Test: `tests/python/agent/test_reference.py`.

**Interfaces:**
- `split_sheet(image: str | Path | np.ndarray, *, views: Sequence[str] = ("front", "right", "back"), origin: str = "TOP", background: str | Sequence[float] = "AUTO", tolerance: float = 0.08) -> dict[str, np.ndarray]` returns a boolean H×W mask per view.
  - The background colour is the median of the border pixels, unless given. Alpha below 0.5 counts as background when the image has alpha.
  - Panels are runs of foreground columns separated by background gaps of at least 2 % of the width.
  - If the count differs from `len(views)`, it raises `ValueError` naming both counts.
  - `"side"` is an alias for `"right"`.
- `silhouette(objects, view: str, *, size: int = 512) -> np.ndarray`: the pixels with finite depth in `snapshot`'s DEPTH mode.
- `match(objects, reference, *, views: Sequence[str] = ("front", "right", "back"), size: int = 512, bands: int = 16, filepath: str | None = None) -> dict`.
  - `reference` is a sheet (path or array) or a mapping from view to mask or image.
  - Per view, both masks are cropped to their bounding boxes, scaled to the same height (aspect kept), and centred on their centroids. Then:
    - `iou`;
    - `height_to_width` (model, reference);
    - `band_width_error`: the mean over `bands` height bands of |w_model − w_ref| / w_ref;
    - `worst_bands`: indices, with 0 at the top.
  - Overlay: reference only in red, model only in cyan, both in white, as one sheet.
  - Returns `{"views": {view: {...}}, "mean_iou", "height_m", "filepath"}`.
- MCP `agent_reference_match(objects: list[str], reference_path: str, views: list[str] | None = None)` returns the overlay PNG and the numbers.

Design decisions:
- **Shape only.** Height normalization means the model's absolute size is not judged; `height_m` reports it for context.
- **Views are world-space**, as in `snapshot`.

- [ ] Tests:
  - `test_split_sheet_three_panels`: a synthetic white sheet with a circle, a rectangle and a triangle gives 3 masks, each with its area within 2 %.
  - `test_match_identical`: the model against a sheet made from its own silhouettes scores IoU of at least 0.97 per view.
  - `test_match_detects_wrong_proportion`: the model scaled 1.3 in X scores front IoU under 0.85 and `band_width_error` within 0.3 ± 0.05.
  - `test_rotated_object` (Review Focus 4): rotated 90° about Z, the model matches a sheet made after the rotation (IoU ≥ 0.97) and fails its unrotated sheet's front view.
  - `test_panel_count_mismatch_raises`.
- [ ] Implement, run, commit. Then review G18 and fix.

## G19: Automatic UV seams

### Task 72: Cutting seams to a distortion target

**Files:**
- Create `scripts/modules/agent/_seams.py`.
- Modify `scripts/modules/agent/uv.py` to export `visibility`, `auto_seams` and `unwrap`.
- Test: `tests/python/agent/test_uv_seams.py`.

**Interfaces:**
- `uv.visibility(obj, *, directions: int = 26, size: int = 256, weights: str = "GROUND") -> np.ndarray` gives each edge's visibility, 0..1: the weighted share of view directions from which the edge's midpoint is the front-most surface (DEPTH rasters through `_agent.raster_view`). `GROUND` gives directions more than 30° below the horizon a quarter of the weight; `UNIFORM` weights them all equally.
- `uv.auto_seams(obj, *, max_stretch: float = 0.08, hard_angle: float = 60.0, max_islands: int = 64, hide: bool = True, keep_existing: bool = False, uv_map: str | None = None, method: str = "MINIMUM_STRETCH", iterations: int = 40) -> dict`.
  - It marks `uv_seam` and leaves the mesh unwrapped into `uv_map`, which is created if missing.
  - Returns `{"islands", "seam_edges", "stretch": summary, "angle": summary, "seam_visibility_mean", "edge_visibility_mean", "iterations", "met"}`, where the summaries come from `_stats.summary`.
  - The stretch is `uv.distortion`'s per-face area distortion, and the target is its p95 ≤ `max_stretch`.
- `uv.unwrap(obj, *, seams: str = "AUTO", texture_size: int = 2048, px_per_m: float | None = None, margin_px: int = 8, uv_map: str | None = None, **seam_options) -> dict`. `seams` is `"AUTO"` or `"KEEP"`. It cuts seams, packs (`uv.pack`) and sets the density when asked.

The algorithm, which the signatures leave open:
1. **Start** from edges sharper than `hard_angle`, material boundaries, and existing seams if `keep_existing`.
2. **Edge weights** are length × (1 + 4·visibility) when `hide` is set, and length otherwise.
3. **Make every component a disc.**
   - A closed component of genus 0 is cut along the cheapest path between its two most geodesically distant vertices, found by a double Dijkstra sweep.
   - A component of genus > 0 also gets its 2g cut loops from a tree-cotree decomposition (Eppstein): a shortest-path tree on the edge weights, then a maximum spanning cotree on the dual. The leftover edges close the loops.
4. **Unwrap** with `bpy.ops.uv.unwrap(method=method, margin=0)` in Edit mode, all faces selected.
5. **Cut until the target is met.** Repeat:
   - take the island with the worst p95 above `max_stretch`, and the face in it with the largest distortion;
   - cut the cheapest path from that face's vertex to the island's boundary;
   - unwrap again.

   Stop when every island meets the target (`met` is true), when the islands reach `max_islands`, or after `iterations`. In the last two cases `met` is false and a warning says which.

- [ ] Tests:
  - `test_sphere`: a 32×16 UV sphere with no seams meets the target in at most 12 islands.
  - `test_cylinder`: a capped cylinder gives 3 islands, and the side seam is one straight line of edges.
  - `test_torus_cut_to_disc`: the target is met, and every island is a disc (Euler characteristic 1, one boundary loop).
  - `test_seams_hide_at_back`: on Suzanne facing −Y with `hide=True`, the mean visibility of seam edges is under 0.8 × that of all edges.
  - `test_scaled_object` (Review Focus 4): scaled (3, 1, 1), the object gets the same seam edges as with the scale applied first.
  - `test_beats_smart_project`: on Suzanne, `auto_seams` uses no more islands than Smart UV Project (angle 66°), at a p95 stretch no higher.
  - `test_unwrap_packs_and_density`: `unwrap(px_per_m=512)` gives no overlaps and a mean density within 2 % of 512.
- [ ] Implement, run, commit. Then review G19 and fix.

## G20: Image-to-3D meshes (Meshy, Tripo)

### Task 73: Import, clean, normalize, symmetry

**Files:**
- Create `scripts/modules/agent/ingest/__init__.py` and `ingest/prep.py`.
- Create the fixtures `tests/python/agent/ingest_fixtures.py`: a "generated" humanoid, a remeshed union of capsules with feet pointing −Y, carrying a base-colour image texture, plus messy variants.
- Test: `tests/python/agent/test_ingest_prep.py`.

**Interfaces:**
- `ingest.import_mesh(filepath: str | Path, *, name: str | None = None) -> bpy.types.Object` imports glTF/GLB, FBX or OBJ.
  - It joins the mesh objects into one, applies their transforms, and keeps materials and images (packed images too).
  - It deletes what is not a mesh, and lists what it dropped in a printed note.
- `ingest.clean(obj, *, merge_distance: float = 1e-5, fill_holes: int = 8, z_fighting: bool = True) -> dict` returns `{"merged_vertices", "removed_loose", "removed_degenerate", "removed_duplicate_faces", "z_fighting_faces", "holes_filled", "flipped_fixed", "components"}`.
  - Distances are world units.
  - Z-fighting faces are coplanar faces that overlap within `merge_distance`; the smaller of each pair is removed.
- `ingest.symmetry(obj, *, tolerance: float = 0.005) -> dict` returns `{"plane_normal", "plane_point", "score", "axis"}`.
  - `tolerance` is a fraction of the bounding-box diagonal.
  - `score` is the share of 20,000 seeded surface samples whose mirror image lies within tolerance of the surface.
  - `axis` is "X", "Y" or "Z" when the plane is within 2° of a world axis, else None.
  - The search starts from the PCA axes and the world axes through the centroid, then refines by mirrored nearest-point iteration.
- `ingest.normalize(obj, *, kind: str = "CHARACTER", up: str = "AUTO", forward: str = "AUTO", height: float | None = None, ground: bool = True, center: bool = True) -> dict` returns `{"rotation", "scale", "up_from", "forward_from", "confidence", "height_m"}`.
  - `kind` is `"CHARACTER"` or `"PROP"`. `up` and `forward` are `"AUTO"` or one of "+X" … "-Z".
  - The rotation and scale are applied to the mesh data. The object ends at identity, with its origin at the feet's centre on z = 0.
  - Heuristics, CHARACTER:
    - up is the axis-aligned direction with the largest extent;
    - its sign puts the end whose lowest 3 % slice splits into two separate clusters (the feet) at the bottom;
    - forward is perpendicular to up and to the symmetry normal;
    - its sign is the direction the feet's slice sits from the ankle axis (toes point forward).
  - Heuristics, PROP: up is +Z unless given; forward is kept.
  - A confidence under 0.6 adds a warning naming the axis to pass explicitly.
- `ingest.symmetrize(obj, *, side: str = "AUTO", tolerance: float = 0.005) -> dict` mirrors across the X = 0 plane, which `normalize` aligns when the symmetry score is at least 0.8. With `"AUTO"`, the side with more vertices is kept.

- [ ] Tests:
  - `test_normalize_recovers_orientation`: the fixture humanoid, under 5 seeded rotations (including upside down and 90° about X) and scales from 0.01 to 100.
    - up ends within 5° of +Z;
    - forward ends within 10° of −Y;
    - the height is 1.7 ± 1e-6;
    - min z is 0 within 1e-6.
  - `test_symmetry_detects_plane`: rotated 30° about Z, the plane is found within 2° with a score of at least 0.95. An asymmetric blob scores under 0.6.
  - `test_clean_messy_inputs` (Review Focus 3): a soup with duplicate vertices, 10 flipped faces, 5 duplicated coplanar faces, loose vertices, zero-area faces and 3 holes of up to 8 edges.
    - Every count is reported exactly.
    - Afterwards, the signed volume is positive and `health.report` shows no non-manifold edges.
  - `test_import_glb`: the fixture exported to GLB in a temp folder and imported back gives one object, with transforms applied and its image kept.
- [ ] Implement, run, commit.

### Task 74: Segment, separate, transfer, de-light

**Files:**
- Create `scripts/modules/agent/ingest/parts.py` and `ingest/texture.py`.
- Tests: `test_ingest_parts.py` and `test_ingest_texture.py`.

**Interfaces:**
- `ingest.segment(obj, *, parts: int | str = "AUTO", by: Sequence[str] = ("COLOR", "NORMAL"), smooth: float = 2.0, min_faces: int = 50, seed: int = 0, attribute: str = "segment") -> dict`.
  - It writes an int face attribute and sculpt face sets.
  - Returns `{"segments": [{"id", "faces", "area", "mean_color", "bbox"}], "attribute"}`.
- `ingest.separate(obj, *, attribute: str = "segment", fill_holes: bool = True, names: Mapping[int, str] | None = None) -> list[bpy.types.Object]`.
  - It splits along label boundaries into `<obj>_<name or id>` objects.
  - `fill_holes` caps each opening the split leaves, up to 256 edges: `holes_fill`, then one relax pass.
- `ingest.transfer(source, target, *, size: int = 2048, uv_map: str | None = None, out_dir: str, cage: float | str = "AUTO") -> dict` returns `{"base_color", "image", "missed_texels"}`. It bakes the source's base colour onto the target's UVs and gives the target a material that uses the result.
- `ingest.delight(obj, *, image: str | None = None, uv_map: str | None = None, strength: float = 1.0, out: str | None = None) -> dict` returns `{"image", "filepath", "lighting_fit": {"r2", "sh"}, "ao_exponent"}`.
  - It writes `<image>_delit`. The default image is the base colour of the first material.

Design decisions:
- **Segment colour features.**
  - Base colour is sampled from the material's base-colour image at each face's UV centroid, else from vertex colours, else from the material colour.
  - Colour is k-means in CIELab, with normals weighted 0.3.
  - With `"AUTO"`, k is chosen by silhouette score over 2..8.
  - Labels are smoothed by Potts ICM over face adjacency (10 iterations, weight `smooth`).
  - Segments under `min_faces` join the neighbour they share the longest boundary with.
- **Transfer.** It reuses `texture.bake_groups` with the `COLOR` map if that samples the high mesh's base-colour texture; read `_evaluate_highs` first. Otherwise it is a Cycles DIFFUSE bake (COLOR pass, selected to active) with `bake_groups`' AUTO cage and max distance.
- **De-lighting.**
  - Per texel, take the world normal and AO from `texture.bake_mesh_maps(maps=("AO", "WORLD_NORMAL"))` at the image size.
  - Fit `log Y = c_segment + SH9(n)·a + k·log(AO + 0.05)` by least squares with Huber weights (3 IRLS rounds): one set of lighting coefficients, and one constant per segment for the albedo differences.
  - Shading `S = exp(SH9(n)·a + k·log(AO + 0.05))`. The albedo is RGB / S^strength, rescaled to keep the mean luminance, then clamped to 0..1.

- [ ] Tests:
  - `test_segment_two_colours`: a sphere textured red on its top cap ("hair") and skin-coloured elsewhere gives 2 segments, with at least 97 % of faces labelled right.
  - `test_segment_smooths_noise`: with 5 % random face-colour noise, at least 95 % are still right.
  - `test_separate_and_fill`: the two parts become two objects; the head part has no boundary edges after filling.
  - `test_delight_removes_known_lighting`: a checker albedo times synthetic SH lighting, baked into a sphere's texture.
    - After `delight`, the correlation of luminance with n·light falls from over 0.8 to under 0.1.
    - The albedo's relative RMSE is at most 0.06.
  - `test_delight_keeps_flat_albedo`: an unlit texture comes back within 0.02.
  - `test_transfer_colour_to_retopo`: from a striped icosphere (subdivision 5) to its `quad_remesh` result unwrapped with `uv.unwrap`, the mean ΔE at face centroids is under 5, and missed texels are under 1 %.
- [ ] Implement, run, commit.

### Task 75: The ingest pipeline

**Files:**
- Create `scripts/modules/agent/ingest/pipeline.py`.
- Start `tools/agent/validate_gap4.py`; Task 83 finishes it.
- Test: `test_ingest_pipeline.py`.

**Interfaces:**
- `ingest.STEPS = ("import", "clean", "normalize", "symmetry", "segment", "retopo", "uv", "transfer", "delight", "rig", "skin", "check")`.
- `ingest.ingest(source: str | Path | bpy.types.Object, *, out_dir: str, kind: str = "CHARACTER", height: float | None = None, target_faces: int = 12000, texture_size: int = 2048, steps: Sequence[str] | None = None, symmetrize: bool = False, separate: bool = False, name: str | None = None) -> dict` returns `{"object", "parts", "steps": {step: {"seconds", "result"} | {"skipped": reason}}, "failed_step", "health", "snapshot", "warnings"}`.
  - **retopo:** `retopo.quad_remesh` with `symmetry_x` when the symmetry score is at least 0.9 on X. With `separate`, each part is remeshed on its own, with faces shared out by area.
  - **uv:** `uv.unwrap`. **transfer** and **delight:** Task 74.
  - **rig** and **skin** (CHARACTER only): `rig.markers_from_mesh`, `rig.build_rig`, `skin.bind`, then `skin.check_deformation`.
  - **check:** `health.report` and a `snapshot.multiview` sheet.
- Each step runs in `checkpoint.transaction()`. A failing step stops the pipeline, records `failed_step` and its error, and leaves the file as it was before that step.
- The docstring says a 300k-triangle source takes minutes, and to run it with `agent_job_start`.

- [ ] Tests:
  - `test_pipeline_on_synthetic_generated_mesh`: the rotated fixture humanoid (about 60k triangles, textured), CHARACTER, height 1.7, `target_faces=4000`.
    - At least 95 % quads, and a face count within ±25 % of the target.
    - No UV overlaps, and under 2 % missed texels.
    - The UE mannequin bones are present, and `skin.check_weights` reports 0 unnormalized vertices.
    - No non-manifold edges, and under 120 s in all.
  - `test_failed_step_rolls_back` (Review Focus 3): `target_faces=1` makes retopo fail. `failed_step` is "retopo", and the object equals its state after "segment".
  - `test_steps_subset`: `steps=("clean", "normalize")` marks the rest skipped.
- [ ] Run `validate_gap4.py` on scratch copies of ResonantHorizon's `SourceArt/Meshy/Lyra/Lyra_raw.glb` (CHARACTER) and `Assets/Meshes/Environment/P13R4_Tripo/KarstCliff_Left_raw.glb` (PROP, no rig). Record timings and results per step in `validation.md`.
- [ ] Commit. Then review G20 and fix.

## G21: Anime hair

### Task 76: Ribbons and clumps from guides

**Files:**
- Create `scripts/modules/agent/hair.py`.
- Modify `scripts/modules/agent/rig/secondary.py`: `chains_from_strips` gains `root_attribute`.
- Test: `tests/python/agent/test_hair.py`.

**Interfaces:**
- `hair.guides(source: bpy.types.Object | Sequence[Sequence[Sequence[float]]]) -> list[np.ndarray]`.
  - Sources: a hair `Curves` object, a legacy curve object (each spline, evaluated), or point lists. Objects are read in world space.
  - Each guide is (N, 3), root first, with N ≥ 2.
- `hair.strands(guides, *, kind: str = "RIBBON", width: float = 0.02, width_profile: Sequence[float] = (1.0, 0.8, 0.0), thickness: float = 0.35, sides: int = 6, segment_length: float | None = None, twist: float = 0.0, scalp: bpy.types.Object | None = None, offset: float = 0.002, tiles: tuple[int, int] = (1, 1), seed: int = 0, name: str = "Hair") -> bpy.types.Object`. `kind` is `"RIBBON"` or `"CLUMP"`.
  - **RIBBON:** a quad strip per guide.
    - Its plane faces away from the scalp: the nearest scalp normal, or, without a scalp, away from the guides' centroid.
    - The width follows `width_profile` from root to tip. A zero tip width ends the strip in one triangle.
  - **CLUMP:** a tube with `sides` and a lens cross-section (width × width·`thickness`), oriented like a ribbon. It ends in a tip fan, and its root ring stays open.
  - `segment_length` defaults to `width`. `twist` is in degrees, root to tip.
  - **Attributes:**
    - `hair_root_distance`: point float, 0 at the root and 1 at the tip;
    - `hair_tangent`: point vector, unit, root to tip;
    - `hair_strand`: face int.
  - **UVs** (`UVMap`): v runs from 0 at the root to 1 at the tip, and u runs 0..1 across. With `tiles=(cols, rows)`, each strand is placed in a tile chosen by `seed`.
  - **With a scalp:** roots snap to its surface plus `offset` along its normal, and every sample closer than `offset` is pushed out.
- `hair.check(hair_obj, head_obj, *, min_offset: float = 0.0) -> dict` returns `{"penetrating_vertices", "worst_depth", "strands_affected"}`.
- `hair.chains(hair_obj, armature_obj, parent: str, *, bones_per_chain: int = 4, prefix: str = "hair") -> list[list[str]]` calls `rig.chains_from_strips(..., root_attribute="hair_root_distance")`.
- `rig.chains_from_strips` gains `root_attribute: str | None = None`. When it is given, roots come from the attribute's minimum on each island, and `root_hint` may be None.
- The docstring points to `normals.from_proxy(hair, "ELLIPSOID")` for clean shading.

- [ ] Tests:
  - `test_ribbons_from_curves` (Review Focus 4): a hair `Curves` object with 30 curves on a sphere scalp, the object scaled 2×.
    - It gives 30 strands, and the face count is the sum of the segments.
    - `hair_tangent`·(next − current) > 0.99, and v rises from root to tip.
    - `check` reports 0 penetrating vertices at offset 0.002.
  - `test_clump_closed_and_tiles`: CLUMP with 6 sides has 6 boundary edges per strand (the root ring). With tiles (4, 2) and seed 3, each strand's UVs stay inside one tile, assigned the same way every run.
  - `test_width_profile_and_twist`.
  - `test_chains_from_hair`: an armature with a head bone gets 30 chains, with roots at the strand roots within 1e-4.
- [ ] Implement, run, commit. Then review G21 and fix.

## G22: Keyframe animation from intent

### Task 77: Poses and blocking

**Files:**
- Create `scripts/modules/agent/motion/__init__.py`, `motion/poses.py` and `motion/block.py`.
- Test: `tests/python/agent/test_motion_block.py`.

**Interfaces:**
- Poses use `anim_layers`' pose format: `{bone: {"location", "rotation" (quaternion wxyz, or euler xyz in the bone's mode), "scale"}}`.
- `motion.save_pose(armature, name: str, *, bones: Sequence[str] | None = None, asset: bool = True) -> bpy.types.Action` makes a one-frame action in Blender's pose-library format. It is marked as an asset, so the asset browser's pose library uses it.
- `motion.pose(armature, source: str | bpy.types.Action) -> dict`.
- `motion.apply_pose(armature, pose: str | bpy.types.Action | Mapping, *, weight: float = 1.0, bones: Sequence[str] | None = None, mirror: bool = False) -> None`.
  - It moves from the current pose towards `pose` by `weight`, with quaternion slerp.
  - `mirror` swaps sides using `mocap.character.characterize`'s left and right slots and the `.L/.R`, `_l/_r` and `Left/Right` name patterns.
- `motion.block(armature, keys: Sequence[Mapping], *, name: str, fps: float | None = None, anticipation: float = 0.0, overshoot: float = 0.0, settle_frames: int = 3, interpolation: str = "BEZIER") -> bpy.types.Action`.
  - Each key is `{"frame": int, "pose": str | Action | dict, "ease": "IN" | "OUT" | "IN_OUT" | "LINEAR", "hold": int, "anticipation": float, "overshoot": float}`. Per-key values override the global ones, and `ease` defaults to `IN_OUT`.
  - **Anticipation** `a` adds a key at `frame − max(2, round(0.25·Δ))`, where Δ is the gap to the previous key. Its pose is slerp(previous, this, −a).
  - **Overshoot** `o` adds a key at `frame + max(1, settle_frames // 2)` with pose slerp(previous, this, 1 + o), and keys the pose again at `frame + settle_frames`.
  - Quaternions keep sign continuity. Keys are written with `mocap._pose.write_keys` into a new action (`_pose.new_action`, `assign`).

- [ ] Tests:
  - `test_save_apply_pose_round_trip`: the action is one frame long, has `asset_data`, and the applied pose equals the saved one.
  - `test_mirror_pose`: on a `mocap_rigs.py` rig, a raised left arm mirrors to the right, with world positions mirrored about X within 1e-4.
  - `test_block_hits_keys`: poses keyed at frames 1, 12 and 24 evaluate to those poses there (quaternion angle < 1e-4).
  - `test_overshoot_and_anticipation`:
    - With `overshoot=0.2`, the hand passes its key position by about 20 % of the last segment at the mid-settle frame, then settles.
    - With `anticipation=0.15`, it first moves against the direction of travel.
  - `test_holds`.
- [ ] Implement, run, commit.

### Task 78: Locomotion, templates, follow-through

**Files:**
- Create `scripts/modules/agent/motion/locomotion.py` and `motion/templates.py`.
- Test: `tests/python/agent/test_motion_cycles.py`.

**Interfaces:**
- `motion.locomotion(armature, *, gait: str = "WALK", speed: float | None = None, stride: float | None = None, cadence: float | None = None, frames: int | None = None, in_place: bool = True, lift: float | None = None, arm_swing: float = 1.0, name: str | None = None) -> bpy.types.Action`. `gait` is `"WALK"` or `"RUN"`.
- `motion.TEMPLATES = ("IDLE", "ATTACK", "HIT", "JUMP", "TURN_L", "TURN_R")`.
- `motion.template(armature, kind: str, *, intensity: float = 1.0, frames: int | None = None, name: str | None = None) -> bpy.types.Action`.
- `motion.follow_through(armature, action: bpy.types.Action, *, name: str | None = None) -> bpy.types.Action`. It copies `action`, plays it with the armature's springs through `rig.simulate_springs(bake=True)`, and returns the baked copy. With no springs it raises "add springs with rig.set_spring first".

The gait model, with the leg length L (hip to ankle) taken from the characterization:

| | WALK | RUN |
|---|---|---|
| default speed | 1.4 m/s | 3.5 m/s |
| default cadence | 110 steps/min | 170 steps/min |
| stance share (duty factor) | 0.6 | 0.35 (flight between steps) |
| swing lift | 0.12·L | 0.25·L |
| pelvis bob | 0.02·L, lowest at double support | 0.05·L, lowest at mid-stance |
| lateral sway | 0.025·L | 0.01·L |
| arm swing | ±20°·`arm_swing`, elbows 15° | ±35°·`arm_swing`, elbows 70° |

- The stride (two steps) is speed × 120 / cadence. One cycle is `round(fps · 120 / cadence)` frames and loops: its last frame equals its first.
- In stance, the foot is fixed in the world, and with `in_place` it slides back at `speed` in the root's space instead. In swing it follows a raised-cosine arc. The toe pitches ±15° at push-off and heel strike.
- Pelvis yaw is ±5° (walk), with the spine counter-rotating.
- Legs are solved per frame by `mocap._pose.two_bone_ik`. With `in_place` False, the hips (or the root bone, if the rig has one) carry the forward travel.
- **Templates** are built with `block` (Task 77) from poses defined in character space, so any characterized rig works:
  - IDLE: a 4 s breathing loop, spine and chest ±2°, with a slight weight shift;
  - ATTACK: 30 frames at 30 fps: wind-up (anticipation), strike (overshoot 0.15), recovery;
  - HIT: 20 frames: head and chest snap back, then recover;
  - JUMP: crouch, take-off, flight and landing, with the flight from `mocap.physics.jump_arc` (apex 0.3·L·`intensity`);
  - TURN_L and TURN_R: a 90° turn on the spot in 24 frames, with planted feet stepping round.

- [ ] Tests:
  - `test_walk_cycle_loops_and_plants` (in_place False):
    - `mocap.cleanup.detect_contacts` finds one contact per foot per cycle, alternating;
    - a stance foot slides under 5 mm in world space;
    - the first and last frames' poses are equal within 1e-4;
    - the hips bob 0.02·L ± 30 %.
  - `test_run_has_flight`: `mocap.physics.airborne_ranges` finds two flights per cycle.
  - `test_locomotion_on_other_rig` (Review Focus 5): each non-UE rig in `mocap_rigs.py` loops and plants. A rig without legs raises `ValueError` naming the missing slot.
  - `test_templates_build`: each template has its frame count. For JUMP, `ballistic_fix`'s largest correction is under 1 cm.
  - `test_follow_through_moves_chain`: a 4-bone tail spring under ATTACK lags: the tail tip's largest displacement comes after the strike key.
- [ ] Implement, run, commit. Then review G22 and fix.

## G23: Lip sync

### Task 79: Viseme tracks and keys

**Files:**
- Create `scripts/modules/agent/lipsync/__init__.py`, `lipsync/g2p.py`, `lipsync/audio.py` and `lipsync/keys.py`.
- Test: `tests/python/agent/test_lipsync.py`.

**Interfaces:**
- `lipsync.VISEMES = ("REST", "AA", "E", "I", "O", "U", "MBP", "FV", "L", "WQ", "TH", "CH", "KS")`. KS covers C, D, G, K, N, S, T, X, Y and Z.
- `lipsync.ARKIT_VISEMES: dict[str, dict[str, float]]` maps each viseme to ARKit shape weights. For example AA is `{"jawOpen": 0.7, "mouthFunnel": 0.1}` and MBP is `{"mouthClose": 0.35, "mouthPressLeft": 0.4, "mouthPressRight": 0.4}`. The table is listed in the docstring.
- `lipsync.phonemes(text: str) -> list[list[str]]` gives ARPAbet phonemes per word. It uses English letter-to-sound rules (about 200, NRL-style) plus an exception list of the 300 most common words. Numbers are spelled out.
- `lipsync.track_from_alignment(alignment: Mapping | Sequence[Mapping]) -> list[dict]` returns `[{"start", "end", "viseme", "phoneme"}]`, sorted.
  - `alignment` is ElevenLabs' character alignment (`characters`, `character_start_times_seconds`, `character_end_times_seconds`) or a word list `[{"word", "start", "end"}]`.
  - Each word's time is shared among its phonemes in proportion to typical phoneme lengths.
  - Gaps of 0.12 s or more become REST.
- `lipsync.track_from_audio(filepath: str | Path) -> list[dict]` reads a WAV (PCM 16, 24 or 32-bit, or float; mono or stereo) with `wave` and numpy. Frames are 25 ms with a 10 ms hop.
  - Below −40 dB of the peak is REST.
  - **Voiced frames:** LPC of order 12 (autocorrelation, then Levinson) gives F1 and F2. The nearest vowel centroid (AA, E, I, O, U) wins, after normalizing by the speaker's median F1 and F2.
  - **Unvoiced frames** with a high zero-crossing rate are KS.
  - An energy dip of 20–80 ms between voiced runs is MBP.
  - Runs are merged, with a 40 ms minimum.
- `lipsync.key(obj, track, *, start_frame: int = 1, fps: float | None = None, intensity: float = 1.0, smoothing: float = 0.05, min_hold: float = 0.05, mapping: Mapping[str, Mapping[str, float]] | None = None, sound: str | None = None) -> dict` returns `{"frames", "shapes", "visemes", "keys"}`.
  - The shape keys named in the mapping must exist; `rig.add_arkit_shapes` makes them. Otherwise it raises `ValueError` listing the missing names.
  - `sound` adds a sound strip at `start_frame`.

Design decisions for `key` (coarticulation):
- Each viseme interval ramps its targets in over `smoothing` seconds before its start and out after its end. Overlapping neighbours blend.
- In an MBP interval, `mouthClose` and the press shapes reach their full mapped value at the centre.
- Every weight is clamped to 0..1, and each shape changes by at most 1/`smoothing` per second.
- It keys every frame, then removes keys within 0.01 of the line through their neighbours. That reduction is written here: `mocap.cleanup.reduce_keys` works on transform curves only.

- [ ] Tests:
  - `test_phonemes_known_words`: "hello" gives `[["HH", "AH", "L", "OW"]]`. At least 90 % of a 50-word list stored in the test matches its CMU reference.
  - `test_track_from_alignment`: an alignment for "mama papa" puts MBP on the m and p character spans (within 10 ms), AA between them, and REST in a 0.3 s pause.
  - `test_track_from_audio_vowels`: synthetic /a/, /i/ and /u/ (a 120 Hz pulse train through three formant resonators), 300 ms each with 150 ms of silence between, give AA, I and U in order with REST between. A 50 ms gap between two /a/ gives MBP.
  - `test_key_on_arkit_head`: on `anime_head` with `add_arkit_shapes`, keying the "mama" track gives:
    - `jawOpen` peaks inside the AA intervals;
    - `mouthClose` at no less than 0.9 × its mapped value at each MBP centre;
    - every weight within 0..1.
  - `test_missing_shapes_raise`: the error lists the missing names.
- [ ] Implement, run, commit.

### Task 80: Mouth interior

**Files:** Create `scripts/modules/agent/lipsync/mouth.py`. Test: `tests/python/agent/test_mouth.py`.

**Interfaces:**
- `lipsync.mouth_interior(head, *, lip_loop: Sequence[int] | str = "AUTO", depth: float | None = None, teeth: bool = True, tongue: bool = True, armature: bpy.types.Object | None = None, jaw_bone: str | None = None, head_bone: str | None = None) -> dict` returns `{"bag", "teeth_upper", "teeth_lower", "tongue", "lip_loop", "weights"}`.
  - **The AUTO lip loop.** On a head made by `retopo.anime_head` or `fit_template`, it is the innermost mouth ring of the template, matched through `retopo.reference_head()`'s landmark indices. Otherwise it is the boundary loop nearest the front of the lower third of the head (forward −Y).
  - With neither, it raises `ValueError`: "no mouth opening: cut one, or pass lip_loop".
  - `depth` defaults to 0.6 × the mouth's width, in world units.
- **The bag** is the lip loop extruded backwards in 3 rings, narrowing into an ellipsoid sack closed at the back, with its faces turned inward. It is joined into the head mesh.
- **Bag shape keys.** In every shape key, a bag vertex moves with its nearest lip-loop vertex, fading with depth, so `jawOpen` opens it.
- **Teeth and tongue.** The two teeth arcs are sized from the mouth's width and are separate objects; so is the tongue.
- **Weights,** with an armature:
  - bag vertices copy the nearest lip vertex's weights, blended to head and jaw by height;
  - the upper teeth go to the head bone, and the lower teeth and the tongue to the jaw.

- [ ] Tests:
  - `test_bag_on_anime_head`: if the template's lips are closed, the test first deletes the inner mouth ring to make the opening. Afterwards:
    - the head has no boundary edges at the mouth;
    - every bag vertex lies behind the lip loop, by at most `depth`;
    - at least 95 % of bag faces point towards the bag's centre.
  - `test_shape_keys_follow`: after `add_arkit_shapes`, `jawOpen` at 1 moves the bag's lower half down, while its upper half stays within 1 mm.
  - `test_teeth_and_tongue_weights`: with head and jaw bones, the lower teeth and the tongue are 100 % jaw.
  - `test_no_opening_raises`: a closed sphere raises "no mouth opening".
- [ ] Implement, run, commit. Then review G23 and fix.

## G24: Shape builders

### Task 81: Loft, sweep, lathe, tube, rebuild

**Files:**
- Create `scripts/modules/agent/shapes/__init__.py` and `shapes/core.py`.
- Test: `tests/python/agent/test_shapes_core.py`.

**Interfaces:**
- **What every builder makes:**
  - a new mesh object in the active collection, all quads except caps marked `"NGON"` or `"FAN"`;
  - a `UVMap` laid by construction: u along the profile and v along the path, both in metres × `uv_scale`, so the texel density is even;
  - seams at the profile's start and around the caps;
  - `sharp_edge` on profile corners sharper than `smooth_angle`;
  - its arguments stored as JSON in the object property `agent_shape = {"builder", "args"}`.
- `shapes.loft(sections: Sequence[Sequence[Sequence[float]]], *, closed: bool = True, cap: str | None = "NGON", name: str = "Loft", uv_scale: float = 1.0, smooth_angle: float = 30.0) -> bpy.types.Object`.
  - `closed` means each section is a closed ring.
  - `cap` is `"NGON"`, `"FAN"`, `"QUAD"` or None.
  - Sections with different point counts raise `ValueError` naming the counts.
- `shapes.sweep(profile: Sequence[Sequence[float]], path: Sequence[Sequence[float]] | bpy.types.Object, *, closed_profile: bool = True, closed_path: bool = False, twist: float = 0.0, scale: float | Sequence[float] = 1.0, up: Sequence[float] | None = None, cap: str | None = "NGON", name: str = "Sweep", uv_scale: float = 1.0, smooth_angle: float = 30.0) -> bpy.types.Object`.
  - The profile is 2D, in its XY plane.
  - Frames are rotation-minimizing (the double reflection method).
  - With `up`, each frame turns so the profile's Y stays near `up`.
- `shapes.lathe(profile: Sequence[Sequence[float]], *, segments: int = 32, angle: float = 360.0, axis: str = "Z", cap: str | None = "FAN", name: str = "Lathe", uv_scale: float = 1.0, smooth_angle: float = 30.0) -> bpy.types.Object`. Profile points are (radius, height).
- `shapes.tube(path, radius: float | Sequence[float], *, sides: int = 12, closed_path: bool = False, cap: str | None = "FAN", name: str = "Tube", uv_scale: float = 1.0) -> bpy.types.Object`.
- `shapes.rebuild(obj, **changes) -> bpy.types.Object` runs the stored builder again with the changed arguments and replaces the mesh in place.
  - It keeps material slots by index, modifiers and the transform.
  - Vertex groups are dropped with a warning naming them.
- `shapes.BUILDERS: tuple[str, ...]`.

- [ ] Tests:
  - `test_loft_quads_and_uv_density`: three 8-point rings give all-quad sides, and `uv.texel_density` over the side faces has stdev/mean under 0.02.
  - `test_sweep_rmf_no_flip`:
    - along a 200-point helix, consecutive frames' normals dot over 0.95;
    - with `up=(0, 0, 1)` on a flat S-curve, the profile's Y stays within 1° of +Z.
  - `test_lathe_watertight`: a capped 360° vase has no non-manifold or boundary edges; at 180° it is open.
  - `test_tube_radius_profile`.
  - `test_rebuild_keeps_materials_and_modifiers`: a tube with a material and a Bevel modifier, rebuilt with `radius=0.2`, is the same object, with its material slot and modifier, and the new radius.
  - `test_inputs_rejected`: unequal sections, or a path of fewer than 2 points, raise `ValueError`.
- [ ] Implement, run, commit.

### Task 82: Arches, roofs, stairs, railings

**Files:** Create `scripts/modules/agent/shapes/architecture.py`. Test: `tests/python/agent/test_shapes_architecture.py`.

**Interfaces:** All of these are in `BUILDERS` and can be rebuilt.
- `shapes.arch(width: float, height: float, depth: float, *, kind: str = "ROUND", rise: float | None = None, thickness: float | None = None, wall: tuple[float, float] | None = None, segments: int = 12, name: str = "Arch", uv_scale: float = 1.0) -> bpy.types.Object`.
  - `kind` is `"ROUND"`, `"POINTED"`, `"SEGMENTAL"`, `"OGEE"` or `"FLAT"`.
  - Without `wall`, it is an arch band with jambs down to z = 0, `thickness` (default 0.15·width) deep in its own plane.
  - With `wall=(wall_width, wall_height)`, it is a wall `depth` thick with the arched opening.
  - `rise` applies to SEGMENTAL only.
- `shapes.roof(footprint: Sequence[Sequence[float]], *, kind: str = "GABLE", pitch: float = 35.0, overhang: float = 0.3, thickness: float = 0.12, eave_curve: float = 0.0, tiers: int = 1, tier_height: float | None = None, name: str = "Roof", uv_scale: float = 1.0) -> bpy.types.Object`.
  - `kind` is `"GABLE"`, `"HIP"` or `"PAGODA"`.
  - The footprint must be a rectangle (GABLE, HIP) or a regular polygon (HIP, PAGODA). Others raise "roof footprints are rectangles or regular polygons".
  - `eave_curve` (0..1) lifts the corners by `eave_curve × overhang × 1.5`, rising quadratically along each eave.
  - PAGODA stacks `tiers` hip roofs, each 0.7× the one below.
- `shapes.stairs(width: float, height: float, run: float, *, steps: int | None = None, kind: str = "STRAIGHT", inner_radius: float = 0.3, turn: float = 360.0, stringers: bool = True, name: str = "Stairs", uv_scale: float = 1.0) -> bpy.types.Object`.
  - `kind` is `"STRAIGHT"` or `"SPIRAL"`.
  - `steps=None` picks the fewest steps with risers of at most 0.18 m.
- `shapes.railing(path, *, height: float = 1.0, post_spacing: float = 1.2, post_size: float = 0.06, rail_profile: Sequence[Sequence[float]] | None = None, balusters: int = 0, name: str = "Railing", uv_scale: float = 1.0) -> bpy.types.Object`.
  - Posts stand at both ends and at most `post_spacing` apart.
  - The rail is a `sweep`; the default profile is a 0.06 × 0.04 rounded rectangle.

- [ ] Tests:
  - `test_arch_kinds_symmetric`: every kind mirrors about X = 0 within 1e-6, and its apex height equals `height`. POINTED's apex is a sharp edge.
  - `test_arch_wall_opening`: a ROUND opening's area is w·(h − w/2) + πw²/8, within 1 %.
  - `test_roof_hip_ridge`:
    - an 8 × 5 rectangle at 35° gives a ridge 3 long and 2.5·tan 35° above the eaves line;
    - `eave_curve=0.5` lifts the corners;
    - an L-shaped footprint raises.
  - `test_pagoda_tiers`.
  - `test_stairs_riser_limit_and_spiral`.
  - `test_railing_posts_on_path`.
  - `test_builders_are_clean`: every closed builder has no non-manifold edges in `health.report`, and at least 90 % quads.
- [ ] Implement, run, commit. Then review G24 and fix.

## Close

### Task 83: Docs, real-asset validation, review, handover

- [ ] Add `script`, `image`, `job`, `reference`, `ingest`, `hair`, `motion`, `lipsync` and `shapes` to `agent.SUBMODULES`. Check that `agent.docs()`, `agent_api_rst.py` and `test_api_rst` cover them, the new `uv` functions, and the declared result keys.
- [ ] Update `doc/agent/README.md`:
  - module rows;
  - the new MCP tools (`agent_bridge`, `agent_job_*`, `agent_qa_sheet`, `agent_reference_match`) and the autostart variables;
  - "The fourth gap list" status;
  - known limits: `normalize` heuristics, the SH lighting model, audio lip sync being rough next to timed text, roofs only on rectangles and regular polygons, and the seam search's time on dense meshes.

  Update the MCP server's instructions text to match.
- [ ] Finish `tools/agent/validate_gap4.py` and record its results in `validation.md`, on scratch copies:
  - **Meshy characters.** `Lyra_raw.glb` and `Kaelen_raw.glb` go through the full `ingest` pipeline, run as an `agent_job`, then get a WALK cycle and a `snapshot.poses` sheet. If concept turnarounds sit next to the GLBs, run `reference.match` against them.
  - **A Tripo prop.** `KarstCliff_Left_raw.glb` as a PROP: clean, normalize, retopo, unwrap, transfer and de-light.
  - **Hair and lip sync.** Hair on `anime_head`, and a lip-sync track from a timed-text alignment keyed onto its ARKit shapes, plus `mouth_interior`.
  - **Shape builders.** A pagoda roof and a pointed arch, compared with the hand-built ones in ResonantHorizon's `env_builder.py`: faces, quad share and texel-density spread.
  - **Gemini's failures, rerun:**
    - a live tool with no window open;
    - a wrong result key;
    - a 75k-triangle head snapshot.
  - Timings for each step.
- [ ] Run a whole-branch review (`feature-dev:code-reviewer`) of the G16–G24 commits. Fix what is high priority, and repeat until clean.
- [ ] Run the full suite with `AGENT_CHECK_RESULTS=1`, `mcp_smoke.py` and `typecheck.sh`, then build and install. Update memory (project, bugs, API notes). Hand over, and ask Brandon whether to merge `feat/gap-list-4` into local `main`, as was done for gap list 3.

## Execution notes

- Native execution in this session, in task order. Each gap ends with a `feature-dev:code-reviewer` pass on that gap's files.
- Python and MCP server only, so no rebuild is needed for the tests. MCP-server changes need `tools/agent/install.sh` (it reinstalls the server's venv) before `mcp_smoke.py`. Task 83 builds and installs at the end either way.
- Tests that start bridges or jobs use private ports and private job folders. They never touch 9876, 9877, or a BlenderAgent window Brandon has open.
- Gemini is working in ResonantHorizon: read its assets only from scratch copies, and edit nothing there.
- The ingest validation on 300k-triangle sources uses a lot of memory: run it on its own, never next to the test suite.
