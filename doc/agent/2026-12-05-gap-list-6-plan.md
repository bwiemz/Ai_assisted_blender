# BlenderAgent, gap list 6: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the agent judge an asset's quality before polishing it, polish it with small bounded operators inside a loop that keeps only measured improvements, build hero characters from a base we own, and assemble the results inside Unreal 5.9. Then widen the generators and clear gap list 5's debts.

**Architecture:** The same layers as gap lists 1–5, plus three processes outside Blender.
- **Blender side, in `agent`** (each new module is added to `agent.SUBMODULES`):
  - `parts` (part IDs), `gate` (Gate 1), `defects` (the benchmark's injectors) and `critique` (Gate 3 packets);
  - `polish` (operators, router), `loop` (the refinement loop), `hero` (base, sliders, fit, measurements) and `regen` (part regeneration);
  - new snapshot passes and views.
- **Shared and stdlib only: `scripts/modules/agent_labels`.** It holds the SQLite label store and the GPU lock under `~/BlenderAgent/labels/`. Blender, the MCP server and the tools all import it. It never imports `bpy` or any ML package.
- **Separate processes,** none of them inside Blender:
  - `tools/agent/critic/`: the model worker, with its own uv venv, and localhost HTTP on a private port;
  - `tools/agent/triage/`: FastAPI, SQLite, one HTML page;
  - `tools/agent/spend/`: the paid-generation ledger and the Claude Code PreToolUse hooks.
- **Unreal side:** `tools/agent/unreal/` gains:
  - the lookdev gym, a performance report, and world and animation assembly;
  - C++ in the `BlenderAgentRuntime` plugin, for what 5.9's Python cannot reach.

**Tech Stack:**
- Blender 5.3 Python (3.13; numpy, bmesh, `mathutils.bvhtree`, bundled `sqlite3`); `_agent` (no new C++).
- **The critic venv:** Python 3.13 via `uv`, with `torch` (CUDA build for Blackwell), `transformers`, `safetensors` and `huggingface_hub`.
- **The triage venv:** `fastapi`, `uvicorn` and `httpx` (for its tests).
- Unreal Engine 5.9 from source (`~/UE5.9-src`), editor Python, and the `BlenderAgentRuntime` C++ plugin built in the scratch project.

**Spec:** [2026-12-05-gap-list-6-spec.md](2026-12-05-gap-list-6-spec.md), Brandon's gap list 6 (G47–G71) of 2026-12-05, verbatim. Gap list 5's rulings and its deferred minors (G71's input) are in [2026-12-04-gap-list-5-decisions.md](2026-12-04-gap-list-5-decisions.md).

## Verified facts (checked 2026-12-05, before planning)

The spec asks that licence and price claims be checked first. These facts come from the primary sources; the URLs go into `tools/agent/critic/licences.json` (Tasks 133–134) and `tools/agent/spend/prices.json` (Task 124).

| Claim | Finding | Verdict |
|---|---|---|
| MPFB2: code and assets licensed apart; exports from system assets are CC0 | Code GPL-3.0-or-later; "All core assets (the base mesh, targets, skins…) are shared under CC0"; "no limitation on what you can do with this combined output". About 30 community packs are CC-BY: never use them. MPFB2 2.0.18 (2026-10-10) declares Blender ≥ 4.2 and no maximum; 5.3 is not tested upstream. System assets: `makehuman_system_assets_cc0.zip`, 267 MB. | holds |
| Human Base Meshes v1.4.1, CC0 | "v1.4.1 … 49 MB – CC0 … Updated: Jan 20, 2025". Quad topology, closed volumes, face sets, UVs. It holds a stylized (cartoon, not anime) head, and stylized male and female **full bodies with heads**. | holds |
| DINOv2, Apache 2.0 | Code and weights Apache-2.0 since 2023-08-31 (CC-BY-NC before). Base is 86.6M parameters, 346 MB; large is 304M, 1.22 GB. The Cell-DINO models in the same repo are non-commercial: never use them. | holds |
| SigLIP 2, Apache 2.0 | The Hugging Face cards are apache-2.0 and not gated. base-patch16-224 is 375M parameters, 1.5 GB; so400m-patch14-384 is 1.14B, 4.5 GB. Google's JAX checkpoints are CC-BY: use the Hugging Face weights only. | holds (HF weights) |
| PickScore_v1, MIT | **MIT covers the GitHub code only. The weights' card declares no licence.** It is fine-tuned from CLIP-H (`laion/CLIP-ViT-H-14-laion2B-s32B-b79K`, MIT); the Pick-a-Pic data's terms could not be read. 986M parameters, 3.9 GB. | **wrong**: Brandon rules at Task 134 |
| Reward3D: check the weight-card terms | `yejunliang23/Reward3D`: MIT, not gated, no research-only terms found. ImageReward/BLIP backbone (Apache-2.0 / BSD-3). Input is 4 views at 224 px plus a prompt. The first run needs the `bert-base-uncased` tokenizer (Apache-2.0) cached. `Reward3D_Scorer.pt` is 1.79 GB. | holds |
| Meshy price, "$5 ≈ 250 credits" | API needs Pro or higher. Pro is $20 for 1,000 credits ($0.020); larger plans run $0.0125–0.013. Image-to-3D on meshy-7.5/7.1/6 costs 20 mesh / 30 textured / 35 at 8K, plus 5 for 2k/4k geometry. 6-lite/T2 cost 5 / 15. Model Edit 20, Auto Split 10, remesh/UV/rig 5. Results expire 3 days after the task. | holds at Pro |
| Tripo price | 1 credit = $0.01, pay as you go. Image-to-model H3.1 costs 20 bare / 30 textured; H3.5 preview 30 / 40. `generate_parts` +20, segment 40, part completion 50 / 30, rig 25. Results are kept 7 days. | (new) |
| A masked part-edit call? | **Meshy has one:** Model Edit (`selection_face_indices`, untextured input only; it regenerates the whole mesh, so outside the mask is not guaranteed). **The installed Meshy MCP server does not expose it.** Tripo segments and completes parts; it cannot regenerate one part from a prompt. | part regeneration = image-to-3D from a cropped reference (G61) |
| Commercial use | Meshy: paid-plan customers "own their Customer Output". Tripo: paid users "generally have all rights". | holds |

**This machine:**
- RTX PRO 4500 Blackwell, 32,623 MiB (34.2 GB), which is the spec's "32 GB or more" mode;
- 60 GB RAM;
- `systemd-run --user --scope -p MemoryMax=` works;
- Blender's Python bundles `_sqlite3`;
- the system Python is 3.14 with no torch;
- `uv` 0.12 is present.

## Decisions made while planning (each a ruling, with its cost if wrong)

1. **Gate 3's judge is the MCP client's own vision model** (the agent driving BlenderAgent, or a fresh subagent it hands packets to). The toolkit builds the packets and validates the fixed JSON. No vision-language weights are added: none is in the spec's model list, and toolkit code makes no network calls. *Cost if wrong:* the judge shares the builder's blind spots. The mitigations are both-order pairwise judging, a fixed rubric, and Gate 4 trained on Brandon's own labels.
2. **PickScore's weights carry no licence.** Task 134 stops and asks Brandon to choose:
   - (a) PickScore_v1 anyway, for internal QA only;
   - (b) **ImageReward v1.0** (Apache-2.0 weights; it is also Reward3D's backbone) in its place — the plan's recommendation;
   - (c) no aesthetics model.

   The worker's `aesthetic` slot takes whichever he picks. *Cost if wrong:* a different aesthetics signal, which only advises anyway.
3. **The base character** follows Brandon's decision: the MPFB2 body (CC0 system assets only) joined to the Human Base Meshes stylized head. MPFB2's CC0 targets give the build-ratio keys G59 needs, which a Human Base Meshes body lacks.
   - If the neck join (Task 149) fails its checks on the real meshes, the ruling falls back to a single Human Base Meshes stylized full body, with no join. The executor ledgers it and tells Brandon.
   - *Cost if wrong:* one task of join work, or (on the fallback) build keys authored by hand.
4. **Paid calls** go only through image routes: Meshy `meshy_image_to_3d` / `meshy_multi_image_to_3d`, and Tripo `tripo_make` with an image input and `then` empty or `texture`.
   - **Denied by policy:** text-to-3D and refine, remesh, retexture, rig, animate, UV, convert, resize, Tripo model inputs and its other chains, and any tool the price table does not know.
   - Text routes are denied because a reservation must hash a concrete input image, and the framing check needs one.
   - *Cost if wrong:* Brandon widens `policy.json`; the hook stays the same.
5. **The VRAM threshold is decimal:** 32 GB = 32×10⁹ bytes as `nvidia-smi` reports. This machine's 34.2 GB is RESIDENT. 16–32 GB, or no CUDA, is PER_ASSET. *Cost if wrong:* none here.
6. **Ports** (localhost only):
   - critic worker 9891 (`BLENDER_AGENT_CRITIC_PORT`);
   - triage 9892 (`BLENDER_AGENT_TRIAGE_PORT`);
   - tests bind port 0.

   Never 9876 or 9877, and not Zen's 8558 or 8559.
7. **Part IDs:**
   - an int FACE attribute `agent_part`;
   - a name table in `obj["agent_parts"]`, JSON `[{"id","name","kind"}]` (id 0 is `unassigned`);
   - vertex groups `part:<name>`.

   The prefix keeps part groups apart from bone groups (a part `head` beside a bone `head`).
8. **Phase D's dependencies:** it needs only Phase A's gym (G50) and gap list 5. The order stays A, B, C, D, E; Brandon may move D earlier, as the spec allows.
9. **Unreal reach.** Every Phase D gap starts with a discovery step that records what 5.9's Python can reach (in `2026-12-05-gap-list-6-decisions.md`). Where Python cannot reach, the fallback is already ruled: a C++ function in `BlenderAgentRuntimeEditor`, built only in the scratch project.
10. **"Smear exports" (G66)** reach Unreal without Niagara. Gap list 5's `combat.smear` is a shape key, so it travels as a morph target, with its curve in the attack's sequence. Task 161 builds Niagara systems for VAT, flipbook and the weapon trail, and checks the smear morph target and its curve after reading them back. *Cost if wrong:* a Niagara smear effect later, from the same trail data.
11. **FiftyOne is left out.** The spec makes it optional, and the label store and calibration table already hold what a drift check would read. *Cost if wrong:* one small task, added when Brandon asks.

## Global Constraints

Everything in gap list 5's Global Constraints still holds; only the branch differs. Work in worktree W (`~/BlenderAgent/blender/.claude/worktrees/agent`, which `~/BlenderAgent/build` compiles) on branch `feat/gap-list-6`, made from local `main` at 0a8ba0e2.

**From the spec, verbatim:**
- Models stay out of Blender. ML models (DINOv2, SigLIP 2, PickScore, Reward3D, the taste critic) run in a separate tools-side worker process with local weights. They never run inside Blender's Python or the agent package.
- Licences first. No weights are downloaded before a licence-check step has passed and I've confirmed.
- Paid generation stays outside the toolkit. Meshy and Tripo are called only at the MCP or agent level, never from toolkit code, and only within the ledger caps below.
- Hard gates versus advice. Deterministic checks (mesh health, budgets, silhouette IoU) are hard gates. Learned scores only advise until the defect benchmark has calibrated them on my labels.
- Polish operators are bounded. Every operator targets a part ID, has bounded parameters, and leaves the scene unchanged when it fails.
- One job on the GPU at a time. The order is Blender edit or bake, then the Unreal render, then critic scoring, then the polish decision. Unreal and the critic never run together; this extends the "Unreal runs alone" rule.
- Unreal sandbox rules still apply: own Zen on 8559, the AgentCheck project, ue.sandboxed(), and nothing written to ~/UE5.9-src. Headless lookdev runs add r.Streaming.PoolSize=2048.
- Local services. They bind localhost on private ports, never 9876 or 9877. Labels and the spend ledger live in ~/BlenderAgent/labels/, never under ~/.config/blender/5.3.
- The critic worker gets at most 6–8 GB of RAM, and 16–24 GB of the 60 GB stays free.
- **Caps:**
  - Tier 3: 1 generation, no paid retries.
  - Tier 2: at most 2 generations.
  - Tier 1: at most 3 part-level calls per hero.
  - At most 1 paid regeneration per polish loop.
  - Global: $5 a day and $50 a month.

  The global breaker blocks all calls until Brandon unlocks it from the command line.

**From gap list 5, restated because every task meets them:**
- **Never write to:**
  - `~/UE5.9-src`;
  - the stock Blender, its config, `~/.local/bin/blender` or the `blender` MCP entry;
  - Wanderlight or ResonantHorizon: read their assets from scratch copies only.
- **Never bind 9876 or 9877 in tests.**
- **Toolkit Python:**
  - typed, and clean under ruff and basedpyright;
  - every public function has a docstring, and dict results use `@returns`;
  - wrong input raises `TypeError` or `ValueError` naming the input, and numbers go through `agent._numbers`;
  - a failed call leaves the scene as it was;
  - additive API changes only;
  - no network calls in toolkit code.
- **Tests never touch the real label store or ledger:** `BLENDER_AGENT_LABELS` points them at a temporary folder.
- **Every JSON written for an engine goes through `export.to_engine`.**
- **Commits** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **The paid-call gate fails closed.** Each of these is denied with a reason naming what is missing; none is allowed:
   - a missing or corrupt ledger;
   - an unknown Meshy or Tripo tool;
   - a paid call with no reservation, or one whose input hash differs from the reservation's;
   - two calls racing past the daily cap;
   - a hook that crashes.

   Tests (Task 124): `test_hook_denies_without_reservation`, `test_hook_fails_closed`, `test_daily_cap_race`.
2. **Assets with no part IDs, or broken ones.** Imports, joins, decimated LODs, and meshes whose `agent_part` table and attribute disagree. Gates, operators and the loop then either use `parts.auto` or refuse, naming `agent_part`; they never raise from inside numpy. Tests: Task 125 `test_parts_survive_join_and_lods`; Task 142 `test_op_refuses_unknown_part`.
3. **The worker or service is missing or dies.** The critic is not running, its port is taken, it is killed at its memory cap, there is no CUDA, or the weights were never fetched or confirmed. Encoder scores then come back `{"available": false, "reason"}`, hard gates still decide, and nothing hangs past its timeout. Tests (Task 133): `test_client_without_worker`, `test_fetch_refuses_unconfirmed`, `test_worker_killed_midway`.
4. **Loop rollback.** These leave the scene byte-identical to its checkpoint, log the step as not kept, and leak no checkpoint:
   - an operator that raises partway;
   - a re-render that fails;
   - a malformed critique;
   - pairwise answers that disagree across orders.

   Tests (Task 146): `test_loop_rolls_back_failed_op`, `test_inconsistent_pairwise_is_no_win`, `test_bad_critique_names_field`.
5. **GPU and engine concurrency.** A critic score during an Unreal run waits for the lock. A crashed holder frees it (flock dies with the process). Two Unreal runs serialise. Tests: Task 123 `test_gpu_lock_released_on_death`; Task 131 `test_gym_takes_gpu_lock`.

---

# Phase A: Art-QA gates (measure before polishing)

## Foundations

### Task 123: The label store and the GPU lock

**Files:**
- Create `scripts/modules/agent_labels/__init__.py`, `store.py`, `gpu.py`.
- Test: `tests/python/agent/test_labels_store.py` (Blender suite), and `tools/agent/test_agent_labels.py` (plain `python3`).

**Interfaces:**
- `labels_dir() -> Path`: `$BLENDER_AGENT_LABELS`, else `~/BlenderAgent/labels`. It is created with mode 0700. A path under `~/.config/blender` raises ValueError.
- `connect(path: Path | None = None) -> sqlite3.Connection` opens `labels.sqlite` in WAL mode with `busy_timeout=5000`, and migrates to `SCHEMA_VERSION = 1`. It has these tables:
  - `assets(asset_id PK, name, source, tier, kind, created_at)`;
  - `sheets(id, asset_id, path, kind, created_at)`;
  - `labels(id, asset_id, verdict ∈ {ACCEPT, POLISH, REJECT}, tags ⊆ "SPTMF", note, source ∈ {triage, panel, implicit}, weight, created_at)`;
  - `pairs(id, a, b, winner ∈ {A, B, NULL}, consistent, source, weight, created_at)`;
  - `gate_results(id, asset_id, gate, check, view, region, value, threshold, passed, advisory, created_at)`;
  - `thresholds(gate, check, tier, kind, view, region, value, source, calibrated_at)`, keyed on the first six;
  - `calibration(id, gate, model, threshold, catch_rate, false_reject, n_good, n_bad, created_at)`;
  - `loops(loop_id PK, asset_id, part, max_tries, tries, paid, status, created_at, updated_at)`;
  - `loop_steps(id, loop_id, try, critique, ops, kept, reason, created_at)`;
  - `queue(id, asset_id, reason ∈ {bootstrap, manual_review, cap_hit, borderline, audit}, sheet_id, created_at, done_at)`. `manual_review` is the spec's Tier 1 queue for heroes whose paid cap tripped.
- Functions: `asset_id(key: str) -> str` (16 hex characters of sha1), `add_asset`, `add_label`, `add_pair`, `add_gate_results`, `set_threshold`, `threshold`, `enqueue` and `next_items`. Each validates its enums and raises ValueError naming the field.
- **Weights:** an explicit label weighs 1.0; implicit labels weigh `IMPLICIT_WEIGHT = {"promoted": 0.5, "regenerated": 0.5, "polish_win": 0.3}`.
- `gpu.lock(owner: str, *, timeout: float = 3600.0) -> ContextManager[None]` takes `fcntl.flock` on `labels_dir()/gpu.lock` and writes the owner and pid. `gpu.holder() -> dict | None`.

- [ ] Tests:
  - `test_schema_and_round_trip`: an asset, labels, a pair and a threshold are written and read back. A bad verdict raises naming `verdict`, and a tag `X` raises naming `tags`.
  - `test_refuses_blender_config`: `BLENDER_AGENT_LABELS=~/.config/blender/5.3/x` raises ValueError.
  - `test_gpu_lock_serialises`: two threads; the second waits.
  - `test_gpu_lock_released_on_death`: a child process holds the lock and is SIGKILLed; the parent then gets the lock within 1 s.
- [ ] Implement, run both test files, commit.

### Task 124: The spend ledger and the paid-call hook

**Files:**
- Create in `tools/agent/spend/`:
  - `ledger.py`, `hook.py`, `guard.py`, `spend.py` (the CLI);
  - `prices.json`, `policy.json`;
  - `test_spend.py`.
- Create `tools/agent/mcp_server/blmcp/tools/agent_spend.py` (the MCP tools).
- Modify `scripts/modules/agent/image.py`: add `framing`. Modify `scripts/modules/agent/_mcp.py`, `tools/agent/install.sh` and `tools/agent/mcp_smoke.py`.

**Interfaces:**
- **The ledger:** `Ledger(path: Path)` on `labels_dir()/spend.sqlite`, with these tables:
  - `reservations(id, service, tool, input_hash, tier, asset, part, loop, est_usd, framing_ok, created_at, expires_at, consumed_at)`;
  - `calls(id, reservation, tool, usd, at)`;
  - `results(input_hash, path, at)`;
  - `breaker(tripped, reason, at)`.
- **`Ledger.reserve(...) -> dict`**, with arguments `service`, `tool`, `input_hash`, `*`, `tier: int`, `asset: str`, `part: str | None`, `loop: str | None`, `est_usd: float`, `framing_ok: bool`. It refuses in each of these cases, giving `{"refused": reason}`:
  - the input hash is already in `results` (the answer then also holds `cached: path`);
  - `framing_ok` is false;
  - a cap would be exceeded, with the caps as in the Global Constraints;
  - the breaker is tripped.

  A refusal for a cap also carries `fallback`, the spec's route when that cap trips:
  - Tier 3: `"LOCAL_OR_TRIAGE"`;
  - Tier 2: `"FREEZE_BEST_SEED"` (keep the best generation so far and finish with local polish);
  - Tier 1: `"MANUAL_REVIEW"`;
  - the breaker: `"BLOCKED_UNTIL_UNLOCK"`.

  A reservation expires after 1 hour.
- **`Ledger.consume(tool_name: str, tool_input: Mapping) -> Decision(allow: bool, reason: str)`.** It:
  - maps the call through `policy.json` (`free` / `generation` / `deny`; unknown tools are `deny`);
  - hashes the call's input: a `file_path`'s bytes by sha256, the sorted hashes of `file_paths`, or `tripo_make`'s `input` when it is a file;
  - takes the matching live reservation inside one `BEGIN IMMEDIATE` transaction;
  - re-checks the caps;
  - records the call;
  - trips the breaker when the day or month total would pass $5 or $50.
- **Days and months** are local calendar days and months. The breaker does not reset itself.
- **The price table, `prices.json`,** holds the Verified facts table's rules, keyed by tool, parameter and value, plus `usd_per_credit` (Meshy 0.02, Tripo 0.01), `verified: "2026-12-05"` and the source URLs. A tool or parameter value with no price is denied.
- **`hook.py`** reads Claude Code's PreToolUse JSON from stdin and prints `{"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow"|"deny", "permissionDecisionReason": ...}}`. Any exception is a deny.
- **`guard.py`** (PreToolUse on `Bash|Write|Edit|MultiEdit`) denies:
  - commands that contain `spend.py unlock`;
  - writes to `spend.sqlite*` or to `~/BlenderAgent/install/spend/`.

  Everything else is allowed.
- **The CLI:** `spend.py status | history | unlock`. Brandon runs `unlock` in his own terminal.
- **`agent.image.framing(...) -> dict`,** with arguments `path`, `*`, `origin="TOP"`, `min_size=512`, `margin=0.03`, `min_share=0.2` and `max_share=0.9`. It returns `@returns("ok", "problems", "alpha", "bbox", "subject_share", "size")`. The subject is the alpha above 0.5, or what differs from the corner colour. `problems` names:
  - `too_small`;
  - `touches_edge` (the subject is within `margin` of an edge);
  - `too_small_subject` or `too_large_subject`;
  - `no_alpha_and_busy_background`.
- **MCP tools:**
  - `agent_spend_reserve(service, tool, inputs, tier, asset, part=None, loop=None)` hashes the input, runs `framing` through Blender, estimates the price and reserves. On a Tier 3 refusal it enqueues the asset as `cap_hit`, and on a Tier 1 refusal as `manual_review` (Task 123's queue);
  - `agent_spend_result(input_hash, path)`;
  - `agent_spend_status()`.
- **`install.sh`** copies `tools/agent/spend/` to `~/BlenderAgent/install/spend/`.

- [ ] Tests (in `test_spend.py`, plain `python3`; plus `test_image.py::test_framing` in the Blender suite):
  - `test_hook_denies_without_reservation`: `mcp__meshy__meshy_image_to_3d` with no reservation is denied.
  - `test_reserve_then_call`: a reservation, then the matching call, is allowed. A second identical call is denied, because the reservation is used up.
  - `test_input_hash_must_match`: a reservation for image A, then a call with image B, is denied.
  - `test_tier_caps`:
    - Tier 3: a second generation for the same asset is refused;
    - Tier 2: the third is refused;
    - Tier 1: the 4th part call for a hero is refused;
    - a second paid regeneration in one loop is refused.
  - `test_cap_fallbacks`: each refusal above carries its tier's `fallback`. Through `agent_spend_reserve`, the Tier 3 asset is queued `cap_hit` and the Tier 1 hero `manual_review`.
  - `test_daily_cap_race`: two threads each reserve $3 calls with $5 left. One is allowed, the other is denied, and the breaker trips.
  - `test_breaker_needs_unlock`: after a trip, everything is denied, the next day too, until `unlock()`.
  - `test_policy_denies_processing`: `meshy_remesh`, `meshy_rig`, `meshy_text_to_3d`, `tripo_make` with `then="rig"`, and a `.glb` input are each denied. `meshy_check_balance` and `tripo_task_get` are allowed with no reservation.
  - `test_hook_fails_closed`: a corrupt `spend.sqlite`, or an exception inside `consume`, gives a deny.
  - `test_guard`: `python3 spend.py unlock` and a write to `spend.sqlite` are denied; `ls` is allowed.
  - `test_cached_input_refused`: a recorded result for the hash gives `refused` with `cached`.
  - `test_framing`:
    - a centred RGBA subject is ok;
    - a subject cut at the edge gives `touches_edge`;
    - a 256 px image gives `too_small`.
- [ ] Implement, run, commit.
- [ ] **Register the hooks** in `~/.claude/settings.json`, using the `update-config` skill. Add two `PreToolUse` entries:
  - matcher `mcp__meshy__.*|mcp__tripo__.*` → `python3 ~/BlenderAgent/install/spend/hook.py`;
  - matcher `Bash|Write|Edit|MultiEdit` → `python3 ~/BlenderAgent/install/spend/guard.py`.

  Keep every existing entry. Then check them live, without spending:
  - a `meshy_check_balance` call is allowed;
  - a `meshy_image_to_3d` call with no reservation is denied by the hook, before any request leaves.

  Tell Brandon the hooks are installed and how to `unlock`. The spec authorises installing them; paid calls stay at none until this step passes.

## G47: Part IDs and segmentation

### Task 125: Part IDs, and the environment and hard-surface generators

**Files:**
- Create `scripts/modules/agent/parts.py`.
- Modify `shapes/core.py`, `kit.py`, `building/`, `city/`, `rocks.py`, `water.py`, `terrain.py`, `foliage/mesh.py`, `vehicle.py` and `decals.py`: each stamps its parts.
- Test: `tests/python/agent/test_parts.py`.

**Interfaces:**
- **Constants:** `PART_ATTRIBUTE = "agent_part"`; `TABLE_PROPERTY = "agent_parts"`; `GROUP_PREFIX = "part:"`; and `NAME_PATTERN = r"^[a-z][a-z0-9_]*(_[LR])?$"` (`hair_bangs`, `pauldron_L`, `trim_gold`).
- **Writing:**
  - `stamp(obj, name, faces=None, *, kind=None) -> int` returns the part's id. With `faces=None`, every face.
  - It creates the int FACE attribute and the table entry, and syncs the `part:<name>` vertex group (weight 1 on the faces' vertices).
  - Re-stamping faces moves them to the new part.
- **Reading:**
  - `summary(obj) -> @returns("parts", "unassigned")`, where each part is `{"id", "name", "kind", "faces", "area", "bbox"}` in world space.
  - `faces_of(obj, name) -> np.ndarray`.
  - `mask(obj, name, *, domain="FACE"|"POINT", grow=0) -> np.ndarray[bool]`.
  - An unknown name raises ValueError naming `part`. A table that disagrees with the attribute raises ValueError naming `agent_part`.
- **Editing:**
  - `rename(obj, old, new)` and `merge(obj, names, into) -> int`.
  - `join(objects, *, name=None) -> Object` remaps ids, so parts survive a join.
  - `transfer(source, target, *, max_distance=None) -> dict` copies parts by the nearest source face. It is for meshes derived from another: LODs, retopology, remeshes.
- **Generators:** each stamps its parts, and each takes an additive `part: str | None = None` that overrides the default name.

  | Generator | Default parts |
  |---|---|
  | `shapes` | the builder's name (`loft`, `arch`, `roof`, `stairs`, `railing`, …) |
  | `kit.piece` | `wall`, `frame`, `panel`, `pillar`, `floor`, `trim`, by face role |
  | `building.facade` | `wall`, `window`, `door`, `cornice`, `balcony`, `trim`; `mass` adds `roof` |
  | `city.road_mesh` | `road`, `sidewalk`, `curb` |
  | `rocks` / `water` / `terrain` | `rock` / `water` / `terrain` |
  | `foliage` | `trunk`, `branch` and `leaves`, from `level` and `leaf` |
  | `vehicle.rig` | `body`, `wheel_FL`… and `door_<i>`, from its bone groups |
  | `decals` | `decal` |

  `hardsurface` creates no objects, so it is unchanged.
- **Through export:** `export.make_lods` and `export.hlod.merge_proxy` call `parts.transfer`, so LODs and HLOD proxies keep their parts.

- [ ] Tests:
  - `test_stamp_and_query`: two parts on a cube. Checks the summary areas, the vertex groups `part:top` and `part:sides`, the `mask` with `grow=1`, and that `"Bad Name"` raises naming `part`.
  - `test_parts_survive_join_and_lods`: `join` of two stamped objects keeps 4 distinct names, and `make_lods` level 2 has the same part names covering more than 95 % of each part's area.
  - `test_generators_stamp_parts`:
    - `building.facade` has `wall` and `window`;
    - `kit.piece("WALL_DOOR")` has `frame`;
    - `foliage.build_tree` has `trunk` and `leaves`;
    - `vehicle.rig` has 4 `wheel_*` parts.
  - `test_table_mismatch_named`: deleting a table entry, then `summary`, raises ValueError naming `agent_part`.
- [ ] Implement, run, commit.

### Task 126: Parts on the character generators

**Files:**
- Modify `hair.py`, `garment/pattern.py` and `garment/details.py`, `eyes.py`, `retopo` (the head templates), `variants.py` and `rig` (`build`), so they stamp parts.
- Test: `tests/python/agent/test_parts_characters.py`.

**Interfaces:**
- **`hair.strands`** gives:
  - `hair_bangs` for roots within ±40° of the face's forward direction and above the eyes;
  - `hair_side_L` and `hair_side_R` (40–140° either side);
  - `hair_back`;
  - `hair_ahoge` (roots within 20° of the crown, pointing up).

  These are the root's azimuth around the head's up axis, from `agent_landmarks`, or from the head bone without them.
- **Garments:**
  - `garment.pattern` uses the template name, with `_L` / `_R` on sleeves;
  - `details` uses its kind (`pleats`, `frill`, `ruffle`, `bow`, `belt`, `buckle`, `button`, `lace`).
- **Eyes:** `eyes.build` gives `eye_L` and `eye_R`.
- **The head template** gives `face`, `head`, `ear_L`, `ear_R` and `neck`, from its landmark groups.
- **Variants** keep the parts of the outfits they copy.

- [ ] Tests:
  - `test_hair_parts`: guides on the template head make `hair_bangs`, `hair_back`, `hair_side_L` and `hair_side_R`, each non-empty.
  - `test_garment_parts`: a skirt with a belt has parts `skirt` and `belt`.
  - `test_eye_parts`: `eye_L` sits at x > 0, the character's left in Blender's front view.
- [ ] Implement, run, commit.

### Task 127: Automatic parts for imported meshes

**Files:**
- Modify `scripts/modules/agent/parts.py`: add `auto`.
- Test: `tests/python/agent/test_parts_auto.py`.

**Interfaces:**
- **`auto(...) -> @returns("parts", "method")`,** with arguments `obj`, `*`, `by=("CONNECTIVITY", "MATERIAL", "BONE", "COLOR", "NORMAL", "CURVATURE")`, `min_faces=50`, `crease_angle=50.0`, `symmetry=True`, `seed=0` and `names=None`. It applies the sources in order:
  - each source splits the parts it is given;
  - **CONNECTIVITY** uses loose pieces;
  - **MATERIAL** uses slots;
  - **BONE** uses the dominant deform bone, with a body map from `mocap.characterize` (`head`, `torso`, `arm_L`, `arm_R`, `hand_L`, …);
  - **COLOR** and **NORMAL** use `ingest.segment`;
  - **CURVATURE** grows regions split at concave edges sharper than `crease_angle`.

  Then the parts are cleaned up and named:
  - pieces under `min_faces` merge into their largest neighbour;
  - with `symmetry`, mirrored parts (from `ingest.symmetry`) get `_L` / `_R`;
  - unnamed parts are `part_00`, `part_01`, …, ordered by area;
  - `names` renames them after.

- [ ] Tests:
  - `test_auto_by_connectivity_and_material`: three loose cubes, one with a second material, give 4 parts.
  - `test_auto_by_bone`: a skinned mannequin gives `head`, `arm_L` and `arm_R`.
  - `test_auto_symmetry`: two mirrored spheres give `part_00_L` and `part_00_R`.
  - `test_auto_curvature`: a cube with an inset recess splits at the concave rim.
- [ ] Implement, run, commit. Then review G47 (Tasks 125–127) and fix.

## G48: Gate 1, deterministic checks

### Task 128: Health, size and budget gates per tier

**Files:**
- Create `scripts/modules/agent/gate.py`.
- Test: `tests/python/agent/test_gate.py`.

**Interfaces:**
- **Metadata:**
  - `TIERS = ("T1", "T2", "T3")`;
  - `KINDS = ("character", "weapon", "prop", "modular", "building", "vegetation", "terrain")`;
  - `tag_asset(objects, *, tier, kind, asset_id=None) -> str` writes `agent_tier`, `agent_kind` and `agent_asset_id` to the root objects, and adds the asset to the label store.
- **`DEFAULT_BUDGETS`, triangles per `(tier, kind)`:**

  | Tier | Kind | Triangles |
  |---|---|---|
  | T1 | character | 20,000–150,000 |
  | T1 | weapon | 2,000–40,000 |
  | T2 | modular | 50–20,000 |
  | T2 | building | 500–60,000 |
  | T2 | prop | 300–15,000 |
  | T3 | prop | 20–3,000 |
  | T3 | vegetation | 20–8,000 |

  Anything not listed is unbudgeted (`passed: None`).
- **`check(...) -> @returns("passed", "tier", "kind", "checks", "advisory")`,** with arguments `objects`, `tier`, `kind`, `*`, `texture_size=2048`, `character_height=1.8`, `concept=None`, `thresholds=None`. Each entry in `checks` is `{"gate": "G1", "name", "passed", "value", "threshold", "view", "region", "detail"}`. The hard checks:

  | Check | What it measures | Passes when |
  |---|---|---|
  | `manifold` | non-manifold plus boundary edges | 0 (vegetation and cards exempt) |
  | `normals` | inconsistent-winding edges; the back-face share in CLAY views | 0; under 0.5 % |
  | `scale` | export.checks' `SCALE_*` codes | none |
  | `uv_overlap` | the share of overlapping UV faces | under 0.5 % (mirrored UVs are allowed only with `obj["agent_uv_mirrored"]`) |
  | `texel_spread` | the area-weighted p95/p5 texel density | at most 2.0 |
  | `size` | height | per kind: a character 1.2–2.4 m; a door opening at least 1.15 × `character_height` tall and 0.8 m wide (found from `door` or `frame` parts in buildings and modular pieces) |
  | `triangles` | the triangle count | within the budget |

  `silhouette` comes in Task 129. Results are written to `gate_results`.

- [ ] Tests:
  - `test_clean_cube_passes`: a T3 prop.
  - `test_each_failure`:
    - a cube with one face deleted fails `manifold`;
    - one face flipped fails `normals`;
    - a non-uniform scale fails `scale`;
    - two stacked UV islands fail `uv_overlap`;
    - one island scaled 4× fails `texel_spread`;
    - a 3 m "character" fails `size`;
    - a 200,000-triangle T3 prop fails `triangles`.
  - `test_door_clearance`: `kit.piece("WALL_DOOR")` at the default size passes for 1.8 m and fails for `character_height=2.0` (it needs 2.3 m).
  - `test_rotated_parented_asset`: a parented, rotated, scaled asset measures the same as the unparented one.
- [ ] Implement, run, commit.

### Task 129: Silhouette against the concept, per view and per region, and calibration

**Files:**
- Modify `scripts/modules/agent/gate.py` and `scripts/modules/agent/reference.py` (add `align`).
- Test: `tests/python/agent/test_gate_silhouette.py`.

**Interfaces:**
- **`reference.align(...) -> @returns("yaw", "scale", "offset", "iou")`,** with arguments `objects`, `mask`, `view`, `*`, `yaw_range=15.0`, `steps=31` and `size=512`. It turns the model about its up axis over ±`yaw_range`, then aligns as `reference._align` does, and keeps the best IoU. This is "line the cameras up with the concept first".
- **The `concept` argument of `gate.check`** is `{view: path_or_mask}`, or `{view: {"all": mask, "hair": mask, ...}}`.
- **`silhouette` checks:**
  - one check per view for `all`;
  - one per view for each region that has a concept mask.

  Regions are part groups: `hair` is every `hair_*` part, and `body` is the rest. A region with no concept mask is reported `passed: None` and does not fail the gate.
- **Thresholds** come from `thresholds(gate="G1", check="silhouette", tier, kind, view, region)`. The defaults:

  | View | `all` | `hair` |
  |---|---|---|
  | front, back | 0.85 | 0.70 |
  | side | 0.80 | 0.65 |
- **`calibrate(...) -> @returns("thresholds", "n")`,** with arguments `reports: Sequence[Mapping]`, `*`, `quantile=0.05` and `margin=0.02`. Per `(check, view, region)` it takes the quantile of the accepted assets' values, minus the margin. It refuses fewer than 5 reports, naming `reports`, and writes the `thresholds` table.

- [ ] Tests:
  - `test_align_recovers_yaw`: a mask rendered at yaw 8° is found within 1°, with IoU at least 0.97.
  - `test_silhouette_per_view_region`: the model against its own masks passes every view. With its hair parts scaled 1.3× it fails `hair`, while `all` stays within 0.05 of passing.
  - `test_missing_region_mask_is_unmeasured`.
  - `test_calibrate_from_accepted`: 10 synthetic reports give a quantile threshold; 4 reports raise naming `reports`.
- [ ] Implement, run, commit. Then review G48 and fix.

## G49: Gate 2a, the diagnostic contact sheet

### Task 130: Silhouette, wireframe, MatCap and part passes, turntables, and the sheet

**Files:**
- Modify `scripts/modules/agent/snapshot.py`, `scripts/modules/agent/_mcp.py`, `tools/agent/mcp_server/blmcp/tools/agent_tools.py` and `tools/agent/mcp_smoke.py`.
- Test: `tests/python/agent/test_snapshot_diagnostic.py`.

**Interfaces:**
- **New `MODES`** (additive):
  - `SILHOUETTE`: flat white on black, with alpha;
  - `WIREFRAME`: depth-tested edges only, on a flat background;
  - `MATCAP`: normals in view space mapped onto a procedural sphere. `MATCAPS = ("CLAY", "SOFT_GREY", "METAL")`, chosen with `matcap=`;
  - `PARTS`: a flat colour per part id from a fixed palette, with numbered tags at the visible centroid of each part's largest visible region (`image.text`).

  An object with no `agent_part` gets a single `unassigned` colour and a note.
- **Views:** besides the names, a view can be `"az<deg>el<deg>"` (for example `"az45el10"`). There are two presets: `TURNTABLE_6` (azimuth every 60°, elevation 10°) and `TURNTABLE_8` (every 45°). Every function that takes views accepts them.
- **`diagnostic_sheet(...) -> @returns("filepath", "width", "height", "views", "passes", "legend")`,** with arguments `objects`, `*`, `views="TURNTABLE_8"`, `passes=("CLAY", "SILHOUETTE", "WIREFRAME", "MATCAP", "UV_CHECKER", "PARTS")`, `size=256`, `part=None`, `filepath=None`.
  - `part=` frames every panel on that part's bounds (a close-up).
  - `legend` is `{number: part name}`.
  - Rows are passes and columns are views, with labels.
- **MCP:** `agent_snapshot` accepts the new modes and views (additive). There is a new tool, `agent_diagnostic_sheet(objects, views, passes, size, part)`. mcp_smoke calls it on a stamped cube.

- [ ] Tests:
  - `test_silhouette_matches_reference`: SILHOUETTE agrees with `reference.silhouette`'s mask, IoU 1.0.
  - `test_wireframe_has_edges_only`: a cube's front view has a background-coloured centre and lit edges.
  - `test_matcap_variants`: CLAY and METAL differ, and both shade by normal.
  - `test_parts_pass_tags`: two parts give two colours, the legend `{1: "top", 2: "sides"}`, and tag pixels inside each region.
  - `test_turntable_views`: `TURNTABLE_8` gives 8 distinct views, and `"az90el0"` equals `"right"`.
  - `test_part_close_up`: with `part="top"`, the top fills more than 60 % of the frame width.
- [ ] Implement, run, commit. Then review G49 and fix.

## G50: Gate 2b, the Unreal lookdev gym

### Task 131: Turntables under the toon materials, compared with Blender

**Files:**
- Create `tools/agent/unreal/gym.py`, `tools/agent/unreal/gym_ue.py` and `tools/agent/validate_gap6_ue.py` (`--only gym` first; later tasks add their `--only` steps).
- Modify:
  - `tools/agent/unreal/ue.py`: `command(..., cvars: Mapping[str, str] = {})` becomes `-dpcvars=`, additive;
  - `build_toon_master.py`: add `M_AgentMask`, an unlit emissive white.
- Test: `tools/agent/unreal/test_gym.py` (unit, no Unreal).

**Interfaces:**
- **`gym.run(...) -> dict`,** with arguments `manifest_path`, `*`, `views="TURNTABLE_8"`, `lighting="toon_default"`, `project=None` and `out=None`. It:
  - takes `agent_labels.gpu.lock("unreal")` for the whole run (Task 133 adds asking a running critic to unload first, once the client exists);
  - imports through the export's script, as `roundtrip` does;
  - shoots each view twice with orthographic `CameraActor`s, framed on the bounding sphere exactly as `snapshot._look` frames it: once lit under the toon materials, and once with every slot overridden by `M_AgentMask` on black;
  - always passes `r.Streaming.PoolSize=2048`.

  It writes `gym.json` and a sheet: Blender TOON | Unreal lit | the mask difference, per view.
- **Its result** is `{"shots": [{"view", "lit", "mask"}], "compare": [{"view", "iou", "shares_ue", "shares_blender", "share_delta"}], "sheet", "log", "passed"}`.
  - `shares` are the light/mid/dark luminance shares inside the mask, banded as `style` does.
  - It passes when every view has IoU at least 0.95 and `share_delta` at most 0.15.
- **`gym.compare(blender_masks, ue_masks, blender_lum, ue_lum) -> list[dict]`** is a pure function, testable without Unreal.
- **Lighting presets** come from `tools/agent/unreal/lighting/*.json`. `toon_default` is gap list 5's sun, `LIGHT=(1.0, 0.3, 0.4)`, with manual exposure. Task 164 adds more.

- [ ] Tests:
  - `test_gym_compare`: identical masks and luminances pass. Masks shifted by 10 % fail on IoU.
  - `test_gym_takes_gpu_lock`: with `ue.run_script` stubbed, the lock is held during the call, and a second `gym.run` in another thread waits for it.
  - `test_cvars_in_command`: `command(..., cvars={"r.Streaming.PoolSize": "2048"})` contains `-dpcvars=r.Streaming.PoolSize=2048`.
  - **UE, run alone:** `validate_gap6_ue.py --only gym`, with gap list 5's toon character at 8 views. It passes, with the per-view numbers recorded.
- [ ] Implement, run, commit.

### Task 132: The animated contact strip

**Files:**
- Modify `gym.py` and `gym_ue.py`.
- Test: `test_gym.py`.

**Interfaces:**
- **`gym.strip(...) -> dict`,** with arguments `manifest_path`, `animation`, `*`, `frames=8`, `view="three_quarter"`. It plays the exported sequence on a `SkeletalMeshActor` in single-node mode, sets its position at `frames` evenly spaced times, and shoots each.
  - Blender's matching panels are `snapshot.sheet` panels with `frame`.
  - Each time is compared with `gym.compare`.
  - The result is `{"frames": [{"time", "iou", "share_delta"}], "sheet", "passed"}`.

- [ ] Tests:
  - `test_strip_times`: 8 frames over a 26-frame action at 24 fps give the times 0 … 25/24.
  - **UE:** `--only gym` also runs the strip on gap list 5's `Lyra_Slash` export, with every frame's IoU at least 0.9.
- [ ] Implement, run, commit. Then review G50 and fix.

## G51: Gate 2c, encoder scoring

### Task 133: The critic worker: process, memory and VRAM policy, protocol

**Files:**
- Create in `tools/agent/critic/`:
  - `pyproject.toml` (torch, transformers, safetensors, huggingface_hub; Python 3.13);
  - `worker.py`, `policy.py`, `client.py` (stdlib only), `launch.py`, `fetch.py`, `licences.json`, `models/__init__.py`;
  - `test_critic.py`.
- Modify `tools/agent/install.sh`: copy to `~/BlenderAgent/install/critic/` and run `uv sync` there. The weights live in `~/BlenderAgent/models/` (`HF_HOME`), outside the install, so a reinstall keeps them.
- Modify `tools/agent/unreal/gym.py`: before taking the GPU lock, `gym.run` calls `client.unload()` (best effort), so resident models free their VRAM before Unreal renders.

**Interfaces:**
- **`policy.mode(vram_bytes: int | None) -> "RESIDENT" | "PER_ASSET"`:** at least 32×10⁹ bytes is RESIDENT; anything else, or no CUDA, is PER_ASSET.
- **`policy.memory_ok(meminfo) -> (bool, reason)`** requires `MemAvailable` minus the cap to be at least 16 GiB. The cap is `BLENDER_AGENT_CRITIC_MEMORY`, default `8G`, allowed 6G–8G.
- **`launch.start(*, port=None) -> dict`** runs `systemd-run --user --scope -p MemoryMax=<cap> -p MemorySwapMax=0 <venv>/bin/python worker.py --port P`. It waits for `/health`, and refuses with the reason when `memory_ok` fails. `launch.stop()` stops it.
- **Worker HTTP**, bound to 127.0.0.1 only:
  - `GET /health` returns `{"mode", "loaded", "vram"}`;
  - `POST /score {"images": [{"path", "view", "pass"}], "models": [...], "text"?}` returns `{"scores": {model: {view: value}}, "worst": {model: view}, "advisory": {model: bool}}`;
  - `POST /unload`, `POST /shutdown`.
- **Mode behaviour:**
  - RESIDENT keeps models loaded and unloads them after 30 s idle.
  - PER_ASSET loads, scores and exits, under 4 GB of VRAM: it loads one model at a time and calls `torch.cuda.empty_cache` between them.
  - Every `/score` takes `gpu.lock("critic")`.
- **`client`:**
  - `score(...)`, `health()`, `unload()`;
  - every call has a timeout (score 600 s);
  - when the worker is absent, it returns `{"available": False, "reason"}` and never raises.
- **`fetch.py <model-id>`** downloads a pinned revision into `HF_HOME` and checks its sha256 values. It refuses any entry whose `licences.json` `"confirmed"` is null.
- **`models.fake`** is a model backend with no weights (a deterministic hash of the pixels), for the tests.

- [ ] Tests (critic venv: `~/BlenderAgent/install/critic/.venv/bin/python tools/agent/critic/test_critic.py`):
  - `test_policy_modes`: 34.2 GB gives RESIDENT, 16 GB gives PER_ASSET, None gives PER_ASSET.
  - `test_memory_guard`: 20 GiB available with an 8G cap is refused.
  - `test_worker_protocol`: worker on port 0 with `models.fake`; `/score` is shaped as above.
  - `test_idle_unload`: with an idle timeout of 0.5 s for the test, `loaded` becomes `[]`.
  - `test_client_without_worker`: `available: False`, returned in under 2 s.
  - `test_worker_killed_midway`: the worker is SIGKILLed during a slow fake score. The client returns `available: False` with the reason.
  - `test_fetch_refuses_unconfirmed`.
  - `test_binds_localhost_only`: a connection to the machine's LAN address is refused.
  - `test_gym_unloads_critic`: with a fake worker up and `ue.run_script` stubbed, `gym.run` leaves the worker's `loaded` empty before the stub runs. With no worker, it goes ahead.
- [ ] Implement, run, commit.

### Task 134: The licence stop, fetching, and the encoders

**Files:**
- Modify `tools/agent/critic/licences.json`, `models/dino.py`, `models/siglip.py`, `models/aesthetic.py` and `bible.py`.
- Create `tools/agent/mcp_server/blmcp/tools/agent_critic.py`, with the tool `agent_encoder_scores`.

**Interfaces:**
- **`licences.json`** has one entry per model, with `id`, `repo`, `revision`, `files`, `sha256`, `licence`, `source_url`, `verified: "2026-12-05"`, `confirmed: null` and `notes`. The entries:
  - `facebook/dinov2-base`;
  - `google/siglip2-base-patch16-224`;
  - `THUDM/ImageReward` (v1.0) and `yuvalkirstain/PickScore_v1`, with the Verified facts' note;
  - `yejunliang23/Reward3D` (`Reward3D_Scorer.pt`);
  - `bert-base-uncased` (the tokenizer only).
- **Models:**
  - `dino`: CLS embeddings on the CLAY and SILHOUETTE passes;
  - `siglip`: image–text similarity on lookdev renders against the asset's `text` (its description);
  - `aesthetic`: ImageReward or PickScore, per Brandon's choice, on lookdev renders.
- **The style bible:**
  - `bible.py add <asset sheets…>` embeds 15–30 gold-standard renders into `labels_dir()/bible/<name>.npz`.
  - `style_distance` is 1 minus the mean cosine similarity to the 5 nearest gold embeddings of the same pass and view.
  - A score is per view, and the asset's score is its worst view.
- **`advisory`** is true for every learned model until `calibration` has a row for it (Task 140).
- **`agent_encoder_scores(objects, views="TURNTABLE_8", passes=("CLAY", "SILHOUETTE"), models=("dino",), text=None, lookdev=None)`** renders the panels through Blender into `labels_dir()/sheets/`, then calls `client.score`. Its result is `{"available", "scores", "worst", "advisory", "sheet"}`.

- [ ] **Stop: the licence check.**
  - Show Brandon `licences.json` with the Verified facts, and ask (AskUserQuestion) to confirm each model, with PickScore's three options from Decision 2.
  - Write `confirmed: "<date>"` only for what he confirms.
  - Do not run `fetch.py` before he answers.
- [ ] Fetch the confirmed weights. Then the tests:
  - `test_dino_same_image_identical`: the same render twice gives distance 0, and a different asset gives more than 0.05.
  - `test_bible_worst_view`: an asset whose back view is replaced by noise has its worst view = `back`.
  - `test_siglip_text_match`: a red cube's lookdev scores higher for "a red cube" than for "a green tree".
  - `test_aesthetic_runs`: a finite score per view.
  - `test_advisory_until_calibrated`.
  - mcp_smoke calls `agent_encoder_scores` with `models=("fake",)`, so the smoke test needs no weights.
- [ ] Implement, run, commit.

### Task 135: Reward3D on the turntable

**Files:**
- Create `tools/agent/critic/models/reward3d.py`, a port of the scorer's inference path (MIT, attributed in the file header).
- Test: `test_critic.py`.

**Interfaces:**
- The model is `reward3d`. Its input is 4 TOON views at azimuths 0/90/180/270 and elevation 10, at 224 px, plus `text` with a view suffix per image (", front view", ", side view", ", back view").
- It returns one score per asset, not per view, and is always advisory. It is an internal offline gate, as the spec says.

- [ ] Tests:
  - `test_reward3d_shape`: the 4 views score one finite number.
  - `test_reward3d_inconsistent_back`: a back view swapped for another asset's lowers the score, against the same asset (seeded fixture assets).
- [ ] Implement, run, commit. Then review G51 (Tasks 133–135) and fix.

## G52: Gate 3, the vision-model critic harness

### Task 136: Rubric packets, fixed-JSON critiques, both-order pairwise

**Files:**
- Create `scripts/modules/agent/critique.py`.
- Create `tools/agent/mcp_server/blmcp/tools/agent_critique.py`.
- Test: `tests/python/agent/test_critique.py`.

**Interfaces:**
- **`DEFECTS`**, each fine defect mapped to its tag:

  | Defect | Tag |
  |---|---|
  | `silhouette_drift` | S |
  | `inconsistent_back` | S |
  | `proportion_drift` | P |
  | `melted_edges` | T |
  | `bad_topology` | T |
  | `melted_subpart` | T |
  | `plastic` | M |
  | `flat_material` | M |
  | `lumpy` | F |
  | `face_artifact` | F |
- **`RUBRIC`** is a tuple of `Question(id, text, views, passes, defect)`:

  | id | views | passes | Question |
  |---|---|---|---|
  | `melted_edges` | three_quarter | CLAY | Are hard edges melted or rounded where the design needs them crisp? |
  | `lumpy` | TURNTABLE_6 | MATCAP | Is any surface lumpy or wavy where it should be smooth? |
  | `back_matches_front` | front, back | TOON, plus lookdev if given | Does the back's detail match the front's design? |
  | `proportions` | front, right | SILHOUETTE, plus the concept | Are any parts' proportions off against the concept? |
  | `plastic` | lookdev | | Does any material look plastic or flat? |
  | `silhouette_reads` | front, right, back | SILHOUETTE | Does the silhouette read clearly? |
  | `topology` | front, three_quarter | WIREFRAME | Are there pinches, spirals or uneven density where it will deform? |
  | `face_shading` | front, three_quarter, close-up on `face` | MATCAP | Are there dents, seams or faceting on the face? |
- **`packet(...) -> @returns("sheet", "questions", "schema", "parts")`,** with arguments `objects`, `*`, `questions=None`, `part=None`, `concept=None`, `lookdev=None`, `out_dir=None`. Every question names the panels it is tied to. `schema` is the JSON Schema of the answer, and `parts` the part names the critique may use.
- **`submit(packet, answer: Mapping) -> @returns("answers", "critique")`.**
  - `answer` must be `{"answers": {qid: "yes"|"no"}, "critique": [{"part", "defect", "severity"}]}`, with severity 1–3, and at most one critique item (the loop's "one flaw").
  - Unknown keys, parts or defects raise ValueError naming them.
  - It writes to `gate_results` with `gate="G3"`.
- **`pair(a: str, b: str, question: str) -> @returns("packets")`** gives two packets: A|B and B|A. Each answer is `{"winner": "left"|"right"|"tie"}`.
- **`resolve(pair, answer_ab, answer_ba) -> @returns("winner", "consistent")`.** The winner is "A" or "B" only when both orders pick the same image; otherwise None, with `consistent: False`.
- **`tournament_packets(candidates) -> list`** and **`rank(packets, answers) -> @returns("ranking", "wins")`:** a round robin in both orders, ranked by Bradley–Terry on the consistent wins.
- **MCP tools:**
  - `agent_critique_packet` returns the sheet image, the questions and the schema;
  - `agent_critique_submit`;
  - `agent_pairwise_packet`;
  - `agent_pairwise_resolve`.

- [ ] Tests:
  - `test_packet_questions_tied_to_panels`.
  - `test_submit_validates`:
    - an unknown defect raises naming `defect`;
    - a part not in the asset raises naming `part`;
    - severity 4 raises naming `severity`;
    - two critique items raise naming `critique`.
  - `test_resolve_orders`: (left, right) across the two orders, which picks the same image, gives a winner. (left, left) gives None with `consistent: False`.
  - `test_rank`: 3 candidates with consistent answers A > B > C rank A, B, C.
- [ ] Implement, run, commit. Then review G52 and fix.

## G53: Gate 4, the taste critic and labelling

### Task 137: The triage web app

**Files:**
- Create in `tools/agent/triage/`:
  - `pyproject.toml` (fastapi, uvicorn; httpx for tests);
  - `app.py`, `static/index.html` (one page, no build step);
  - `test_app.py`.
- Modify `install.sh`: copy to `~/BlenderAgent/install/triage/`, then `uv sync`.

**Interfaces:**
- **Start:** `python app.py --port 9892` binds to 127.0.0.1 only.
- **Routes:**
  - `GET /` serves the page.
  - `GET /api/queue?limit=30` returns the next items by priority: `bootstrap` (until 80 assets are labelled), `manual_review` (Tier 1 heroes whose paid cap tripped), `cap_hit`, `borderline` (a gate value within 10 % of its threshold), then `audit`. Audit is 5 % of auto-accepted assets, chosen by a seeded draw per day.
  - `POST /api/label {"asset_id", "verdict": 1|2|3, "tags": "SPTMF"-subset, "note"?}` writes an explicit label and marks the queue item done.
  - `GET /sheet/{id}` serves only files under `labels_dir()/sheets/`; anything else is a 404.
- **The page:**
  - shows the sheets in a grid;
  - **1** Accept, **2** Needs Polish, **3** Reject;
  - **S**, **P**, **T**, **M**, **F** toggle tags;
  - the arrow keys move between items;
  - the header shows a counter for today's 5-minute session.

- [ ] Tests (TestClient):
  - `test_label_round_trip`.
  - `test_queue_priority`: with one of each reason, the order is bootstrap, manual_review, cap_hit, borderline, audit.
  - `test_sheet_path_traversal`: `/sheet/../../etc/passwd` gives 404.
  - `test_binds_localhost`.
  - `test_page_has_hotkeys`: the HTML maps the keys 1, 2, 3, S, P, T, M and F.
- [ ] Implement, run, commit.

### Task 138: N-panel buttons and implicit labels

**Files:**
- Create `scripts/addons_core/agent_bridge/labels_panel.py`, registered by the add-on.
- Modify `scripts/modules/agent/gate.py`: add `record_implicit`.
- Test: `tests/python/agent/test_labels_panel.py`.

**Interfaces:**
- **The panel** sits in the 3D view sidebar, category "Agent", titled "Asset review", for the active object's asset (its `agent_asset_id`, or one made by `gate.tag_asset`).
- **The operators:**
  - `agent_bridge.approve_export` (label "Approve & Export to UE5") writes an `ACCEPT` label (source `panel`), then runs `export.export_asset` to the folder in the add-on preference `export_dir`, with UE5 target, LODs and toon when set up.
  - `agent_bridge.reject_defect` (label "Reject + Log Defect") is a popup with the five tags and a note, and writes a `REJECT` label.
- **`gate.record_implicit(asset_id, event: "promoted"|"regenerated"|"polish_win", *, pair=None)`** writes at the weight `IMPLICIT_WEIGHT` gives:
  - `promoted` gives ACCEPT;
  - `regenerated` gives REJECT;
  - `polish_win` gives a pair.

- [ ] Tests:
  - `test_approve_writes_label_and_exports`: in a temporary labels dir and export dir, the label is there and `manifest.json` exists.
  - `test_reject_writes_tags`.
  - `test_implicit_weights`: below explicit ones.
  - `test_panel_registered`: the panel class is registered with category "Agent".
- [ ] Implement, run, commit.

### Task 139: The probe and ranker trainer

**Files:**
- Create `tools/agent/critic/taste.py` and `models/taste.py`.

**Interfaces:**
- **`taste.train(*, min_labels=80, folds=5, seed=0) -> dict`:**
  - Features are mean-over-views DINOv2 CLS on CLAY plus SigLIP 2 image embeddings on lookdev, from the label store's sheets and cached per sheet.
  - The **probe** is logistic regression on Accept (1) and Reject (0); Needs Polish is 0.5 with half weight.
  - The **ranker** is a pairwise Bradley–Terry MLP with one hidden layer of 256 units, on the `pairs` table.
  - Sample weights are the labels' weights.
  - It refuses with fewer than `min_labels` explicit labels, naming `min_labels`, and returns the count.
  - It saves `labels_dir()/taste/<date>.pt` with the cross-validated AUC (probe) and pair accuracy (ranker).
- **The worker's model `taste`** returns the probe's P(Accept) per asset, advisory until calibrated.

- [ ] Tests:
  - `test_train_refuses_below_minimum`.
  - `test_train_separates_synthetic`: 100 synthetic feature vectors with a planted direction give AUC at least 0.9.
  - `test_implicit_weighting`: implicit labels alone move the probe less than the same labels marked explicit.
- [ ] Implement, run, commit.

### Task 140: The defect benchmark and calibration

**Files:**
- Create `scripts/modules/agent/defects.py` and `tools/agent/bench_defects.py` (run in Blender).
- Test: `tests/python/agent/test_defects.py`.

**Interfaces:**
- **`defects.inject(...) -> @returns("defect", "part", "faces", "params")`,** with arguments `obj`, `defect`, `*`, `part=None`, `strength=1.0`, `seed=0`. It works in place, inside a transaction. The kinds:

  | Defect | What it does |
  |---|---|
  | `lumpy` | displacement along the normal: value noise with amplitude 0.6 % of the part's size × strength, wavelength 4 % |
  | `melted_edges` | 8 × strength smooth iterations within 2 edge rings of edges sharper than 40°; it clears their sharp and crease marks |
  | `proportion_drift` | scales the part 1 + 0.2 × strength about its centroid |
  | `inconsistent_back` | flattens the back-facing half of the part by 50 % × strength towards its median plane, and recolours its base colour by 120° of hue |
  | `plastic` | roughness 0.05, specular 1.0, removes the base colour texture and the ILM breakup |
- **`bench_defects.py <assets.json> <out> [--answers G3.json]`:**
  - **The fixed set:** each good asset is copied 5 defects × strengths (0.5, 1.0) × 2 seeds. `assets.json` lists the good assets (scratch copies) with tier and kind.
  - **Per gate, it records:**
    - the **catch rate**: injected copies flagged;
    - the **false-reject rate**: good assets flagged.

    It reports these per defect and overall.
  - **Gates run:**
    - G1 (`gate.check`);
    - G2c (the encoder scores, when the worker is up; threshold sweep);
    - G3 (needs `--answers`: the packets are written for the agent to answer, then re-run with the answers file);
    - G4 (taste, once trained).
  - **`calibrate`** picks each learned gate's threshold at the highest catch rate with false-reject at most 5 %. It writes `calibration` rows; from then on that model's scores are no longer advisory.
  - It writes `bench_defects.json` and `.md`.

- [ ] Tests:
  - `test_inject_each`: each defect changes only its part's faces (others byte-identical) and is reproducible by seed.
  - `test_inject_refuses_unknown`: names `defect`.
  - `test_benchmark_small`: 2 assets × 5 defects × 1 strength. G1 catches `proportion_drift` against the concept masks, and the report has catch and false-reject per gate.
- [ ] Implement, run, commit. Then review G53 (Tasks 137–140) and fix.

### Task 141: Phase A validation and close

- [ ] Create `tools/agent/validate_gap6.py` (Blender) and finish `validate_gap6_ue.py`. On scratch copies of ResonantHorizon assets (Lyra and what environment and prop meshes RH ships), and on gap list 5's Phase C district (one block):
  - `parts.auto`, then `gate.check` per tier;
  - diagnostic sheets;
  - the gym (UE, run alone);
  - encoder scores, if weights are confirmed;
  - the defect benchmark.
- [ ] Record in `validation.md`: the catch rate and false-reject rate per gate, timings, and credits spent (0 expected) against the caps.
- [ ] Run the full suite, typecheck, build and install. Review the whole phase. Ask Brandon whether to merge Phase A.

---

# Phase B: Polish operators and the refinement loop

## G54: Geometry polish operators

### Task 142: The operator framework and shape operators

**Files:**
- Create `scripts/modules/agent/polish/__init__.py`, `polish/_masks.py` and `polish/shape.py`.
- Test: `tests/python/agent/test_polish_shape.py`.

**Interfaces:**
- **Types:** `Param(name, low, high, default, unit)` and `Operator(name, defects: tuple[str, ...], params: tuple[Param, ...], domain: "GEOMETRY"|"MATERIAL", run)`. `OPERATORS: Mapping[str, Operator]`.
- **`apply(obj, op: str, part: str, **params) -> @returns("op", "part", "params", "changed_faces", "health_before", "health_after")`:**
  - It runs inside `checkpoint.transaction()`.
  - An unknown op raises naming `op`; an unknown part raises naming `part`; a parameter outside `[low, high]` raises naming it.
  - It raises `PolishFailed` (a `RuntimeError`) after restoring, when `health_after` gains non-manifold or inconsistent-winding edges, or when faces outside the part moved by more than 1e-6.
  - It never changes topology outside the part.
- **`_masks`:** `curvature(obj)` (cotangent-Laplacian mean curvature per vertex), `cavity(obj)` (signed concavity), `ao(obj, samples=32, seed=0)` (BVH hemisphere rays) and `dihedral(obj)`, each a point array.
- **Shape operators** (bounds are relative to the part's bounding size `s` unless stated):

  | Operator | Parameters |
  |---|---|
  | `adjust_proportion_lattice` | a 3×3×3 lattice on the part's bounds, applied: `scale_x`, `scale_y`, `scale_z` 0.8–1.25; `taper` 0–0.3; `bulge` −0.2 to 0.2 |
  | `part_translate` | `dx`, `dy`, `dz` ±0.15 s |
  | `part_rotate` | `rx`, `ry`, `rz` ±15° about the part's centroid |
  | `part_scale` | `factor` 0.8–1.25 (`axis` X / Y / Z / ALL) |
  | `smooth_lumps` | `iterations` 1–20, `strength` 0.1–1, `curvature_max` 0–1 (only vertices whose normalised curvature is below it move); tangential-preserving Laplacian |
  | `sharpen_creases` | `angle` 20–80°, `crease` 0–1; marks sharp and crease, and pulls the adjacent ring towards the edge by `pull` 0–0.5 of the ring spacing |
  | `inflate` | `amount` ±0.02 s along the normals |
  | `relax_topology` | `iterations` 1–10; tangential relax, keeping the surface by projection onto a BVH of the original |
  | `symmetrize_part` | `axis` X, `side` POSITIVE / NEGATIVE, `tolerance` 1e-4 to 1e-2 m |

  Every operator takes and moves only the part's vertices; boundary vertices shared with other parts stay fixed, so seams cannot open.

- [ ] Tests:
  - `test_op_refuses_unknown_part`; `test_op_param_bounds` (`part_scale(factor=2)` names `factor`).
  - `test_lattice_scales_part_only`: the other parts are byte-identical.
  - `test_smooth_lumps_reduces_noise`: an `inject("lumpy")` part's curvature variance falls by at least 50 %.
  - `test_sharpen_creases_restores_edges`: an `inject("melted_edges")` cube's dihedral angles return to within 10° of 90°.
  - `test_failed_op_restores`: an operator forced to raise leaves the mesh byte-identical.
  - `test_part_boundary_fixed`: no seam opens.
- [ ] Implement, run, commit.

### Task 143: Surface and topology operators

**Files:**
- Create `scripts/modules/agent/polish/surface.py`.
- Test: `tests/python/agent/test_polish_surface.py`.

**Interfaces** (each one registered in `OPERATORS`):

| Operator | What it does | Parameters |
|---|---|---|
| `bevel_hard_edges` | `hardsurface.chamfer` limited to the part's edges | `angle` 20–80°, `width` 0.002–0.03 s, `segments` 1–3 |
| `transfer_normal_cage` | `normals.from_proxy` on the part's vertices | `proxy` ELLIPSOID / SPHERE / CYLINDER, `strength` 0–1 |
| `recalc_weighted_normals` | `hardsurface.weighted_normals` limited to the part | `weight` 1–100, `threshold` 0.001–0.1 |
| `fix_normals` | recalculates the winding outward on the part | |
| `weld_seams` | merges by distance on the part | `distance` 1e-5 to 1e-3 m |
| `fill_holes` | fills the part's boundary loops | `max_sides` 3–64 |
| `place_seams` | `uv.auto_seams` limited to the part, then re-packs at the asset's texel density | `hard_angle` 30–90°, `max_stretch` 0.02–0.2, `hide` |
| `bake_masks` | writes point attributes `mask_curvature`, `mask_cavity` and `mask_ao` (0..1) from `_masks` | `ao_samples` 8–128 |
| `clean_part_topology` | weld_seams, fill_holes, fix_normals, place_seams, then bake_masks, in order, as one transaction | the union of theirs |

The registry then holds 18 geometry operators (Task 142's 9 and these 9). Task 144's 4 material operators bring it to 22, inside the spec's 15–25.

- [ ] Tests:
  - `test_bevel_part_only`.
  - `test_weighted_normals_part_only`: other parts' custom normals are unchanged.
  - `test_fill_and_weld`: a part with a hole and a split seam is closed and manifold.
  - `test_place_seams_hidden`: seams on the part's back-facing edges score higher visibility-hidden than the default `auto_seams` seams.
  - `test_bake_masks_ranges`: each mask is in 0..1, and the cavity is high inside a recess.
  - `test_registry_count`: 18 geometry operators, each with bounded params and at least one defect.
- [ ] Implement, run, commit. Then review G54 (Tasks 142–143) and fix.

## G55: Material polish operators

### Task 144: Wear, AO tint, breakup and gradients, in Blender and Unreal

**Files:**
- Create `scripts/modules/agent/polish/material.py`.
- Modify:
  - `toon.py`: optional group inputs `Polish Mask`, `Edge Wear`, `AO Tint`, `Breakup` and `Gradient` (additive; the default is no effect), and new contract scalars;
  - `export/engines.py`: bake the masks to `T_<name>_PM` (R curvature, G AO, B breakup noise, A height gradient);
  - `tools/agent/unreal/build_toon_master.py`: the texture parameter `PolishMask` and the scalars `EdgeWear`, `AOTint`, `RoughBreakup`, `GradientTop` and `GradientBottom`, all defaulting to no effect;
  - `export/_unreal.py`: set them on the MI.
- Test: `tests/python/agent/test_polish_material.py`.

**Interfaces** (part-targeted: they write per-face strengths into the masks' part region):

| Operator | Parameters |
|---|---|
| `edge_wear` | `amount` 0–1, `width` 0.05–0.5 (curvature quantile) |
| `shadow_tint_from_ao` | `strength` 0–1, `tint` an RGB, each channel 0–1 |
| `roughness_breakup` | `amount` 0–0.5, `scale` 0.01–0.5 s |
| `top_down_gradient` | `top` and `bottom` 0.7–1.3 value multipliers, `falloff` 0.1–1 |

- On a toon material they drive the new group inputs. On a Principled material they mix into base colour and roughness through nodes.
- They need `bake_masks`, which runs automatically when the masks are missing.
- Each records its parameter deltas in `obj["agent_polish"]`, which `toon.contract` exports.

- [ ] Tests:
  - `test_edge_wear_toon_and_principled`: the TOON view's edge pixels brighten by at least 0.05 in value, and the Principled base colour changes only where `mask_curvature` > 0.5.
  - `test_contract_has_polish`: `toon.contract` gains `EdgeWear` and so on, and `export_asset(toon=True)` writes `T_<name>_PM`.
  - `test_material_op_part_only`.
  - **UE (run alone):** `validate_gap6_ue.py --only polish`. The MI reads back with `EdgeWear` and so on equal to the contract, and the gym renders with no shader errors.
- [ ] Implement, run, commit. Then review G55 and fix.

## G56: The defect router

### Task 145: A fixed table from defect to operators

**Files:**
- Create `scripts/modules/agent/polish/router.py`.
- Test: `tests/python/agent/test_polish_router.py`.

**Interfaces:**
- **`TABLE`:**

  | Defect | Operators, in order |
  |---|---|
  | `proportion_drift` | `adjust_proportion_lattice`, `part_scale`, `part_translate` |
  | `silhouette_drift` | `adjust_proportion_lattice`, `part_rotate`, `part_scale` |
  | `lumpy` | `smooth_lumps`, `recalc_weighted_normals`, `transfer_normal_cage` |
  | `melted_edges` | `sharpen_creases`, `bevel_hard_edges`, `recalc_weighted_normals` |
  | `face_artifact` | `transfer_normal_cage`, `recalc_weighted_normals`, `fix_normals` |
  | `bad_topology` | `relax_topology`, `clean_part_topology` |
  | `plastic` | `roughness_breakup`, `edge_wear`, `shadow_tint_from_ao` |
  | `flat_material` | `top_down_gradient`, `shadow_tint_from_ao`, `edge_wear` |
  | `inconsistent_back` | `REGENERATE` |
  | `melted_subpart` | `REGENERATE` |
- **`route(critique: Mapping, *, tried: Sequence[str] = (), direction: str | None = None) -> list[dict]`** returns the next 1–2 untried steps, each `{"op", "params"}`. `REGENERATE` is returned alone.
  - Parameter strength scales with severity: severity 1 is 33 % of the way from the default to the bound, 2 is 66 %, and 3 is the bound.
  - The critique keeps the spec's fixed JSON, so it carries no direction. `direction` (`"larger"` / `"smaller"`) comes from the caller. `loop.step` derives it from the concept when it has one: if the part's silhouette region is larger than the concept's, the direction is `"smaller"`.
  - With no direction, a signed parameter is tried positive first, then negative, as separate attempts. `tried` holds `"<op>:+"` and `"<op>:-"`.
- **`next_attempt(critique, tried) -> list[dict] | None`** returns None when the defect's operators are exhausted.

- [ ] Tests:
  - `test_table_ops_exist`: every name in `TABLE` is in `OPERATORS`, or is `REGENERATE`.
  - `test_route_severity_scales`.
  - `test_route_direction`: `proportion_drift` with `direction="smaller"` gives `scale_*` below 1. With no direction it gives above 1, then, once `"adjust_proportion_lattice:+"` is tried, below 1.
  - `test_route_exhausts`.
  - `test_unknown_defect_named`.
- [ ] Implement, run, commit. Then review G56 and fix.

## G57: The refinement loop

### Task 146: Checkpoint, critique, apply, judge, keep or roll back

**Files:**
- Create `scripts/modules/agent/loop.py`.
- Create `tools/agent/mcp_server/blmcp/tools/agent_loop.py`.
- Test: `tests/python/agent/test_loop.py`.

**Interfaces:**
- **`begin(...) -> @returns("loop", "packet", "checkpoint")`,** with arguments `objects`, `part`, `*`, `asset_id=None`, `max_tries=4` (bounded 3–5), `concept=None` (as for `gate.check`; it gives the router its direction), `lookdev=None` and `out_dir=None`. It:
  - pushes the checkpoint `loop:<id>:base`;
  - renders the part's close-ups (CLAY, WIREFRAME, PARTS, MATCAP, plus the Unreal lookdev shot if `lookdev` is given);
  - builds the critique packet (`critique.packet(part=)`);
  - writes `loops`.
- **`step(loop, critique: Mapping) -> @returns("applied", "pair", "gates", "regenerate")`.** It:
  - validates the critique through `critique.submit`;
  - routes it;
  - applies 1–2 operators through `polish.apply`;
  - re-renders;
  - runs `gate.check` before and after;
  - returns the both-order pair packet (before vs after).

  `regenerate` is None on an operator step. When the route is `REGENERATE`, the step applies nothing (`applied`, `pair` and `gates` are None) and `regenerate` is `{"part", "defect"}`, provided the loop's `paid` count is 0. That uses up the loop's one paid regeneration, so `paid` becomes 1. Otherwise the step is skipped and logged, with reason `paid_cap`. The agent then makes the crop with `regen.request` (Task 154) and reserves with `loop=<id>`, so the ledger enforces the same cap independently.
- **`decide(loop, answer_ab, answer_ba) -> @returns("kept", "reason", "tries", "done")`:**
  - It keeps the step only when no hard gate's `passed` went from true to false, and `critique.resolve` picks "after".
  - Otherwise it restores the checkpoint.
  - It logs `loop_steps`.
  - A kept step re-bases the checkpoint and records `gate.record_implicit("polish_win")`.
  - At `max_tries` it is `done`, and a loop whose part still fails enqueues `cap_hit`.
- **`abandon(loop)`** restores the base and drops the loop's checkpoints.
- **MCP tools:** `agent_loop_begin`, `agent_loop_step`, `agent_loop_decide`, `agent_loop_abandon`. Each returns images where it renders.

- [ ] Tests:
  - `test_loop_keeps_win`: `inject("lumpy")`, then a scripted critique (lumpy, severity 2) and scripted answers preferring "after", keeps the step. The curvature variance falls.
  - `test_loop_rolls_back_failed_op`: an operator that raises leaves the mesh byte-identical to the checkpoint, and the step is logged `kept: 0`.
  - `test_inconsistent_pairwise_is_no_win`: rolled back.
  - `test_gate_regression_rolls_back`: an operator that opens a hole is rolled back, even with a pairwise win.
  - `test_bad_critique_names_field`.
  - `test_max_tries_enqueues_cap_hit`.
  - `test_no_checkpoint_leak`: after `done` or `abandon`, `checkpoint.list()` holds none of the loop's checkpoints.
  - `test_one_paid_per_loop`: a second `REGENERATE` in one loop is skipped.
- [ ] Implement, run, commit. Then review G57 and fix.

### Task 147: Phase B validation and close

- [ ] On scratch copies of ResonantHorizon environment and prop assets, and a gap list 5 district block and kit, run the defect benchmark's injected copies through the loop. The agent answers the packets, or a fresh subagent does when the executor is the builder.
- [ ] Record the share of seeded defects fixed without a hard-gate regression, per defect and overall; the tries per part; and the credits spent against the caps.
- [ ] Run the full suite, typecheck, build and install. Review the phase. Ask Brandon whether to merge Phase B.

---

# Phase C: The parametric hero core

## G58: The base character

### Task 148: The licence stop, and the base assets as data we own

**Files:**
- Create `tools/agent/hero/build_base.py`, run once in a scratch Blender.
- Create `scripts/modules/agent/hero/__init__.py`, `hero/base.py` and `hero/data/hero_base.blend` (LFS, like every `.blend`), plus `hero/data/LICENSES.md`.
- Test: `tests/python/agent/test_hero_base.py`.

- [ ] **Stop: the licence check.** Show Brandon the Verified facts rows for MPFB2 and Human Base Meshes, the download sizes (267 MB and 49 MB), and the plan: system assets only, never CC-BY packs. Ask him to confirm before downloading. Record the answer in the decisions doc.
- [ ] **Build the base data:** `build_base.py <mpfb2.zip> <system_assets.zip> <hbm.zip> <out.blend>`. It:
  - runs in `~/BlenderAgent/install/blender-5.3-agent/blender` with `BLENDER_USER_RESOURCES` pointing at a scratch folder, so MPFB2 is installed there and never into `~/.config/blender/5.3`;
  - makes MPFB2's default body (system assets only) and exports its build targets as shape-key deltas: `build_muscle`, `build_weight`, `build_height`, `build_proportions`, `build_chest`, `build_hips`, `build_shoulders`, `build_legs`, …, 10–20 in all;
  - appends Human Base Meshes' stylized head.

  It writes both meshes, with provenance (`obj["agent_provenance"] = {"source", "version", "licence", "url"}`), into `hero_base.blend`. `LICENSES.md` quotes the CC0 sentences and URLs.
- **Interfaces:** `hero.base.load(which: "BODY"|"HEAD") -> Object` appends from the bundled file, named the Blender way.
- [ ] Tests:
  - `test_load_body_and_head`: each loads with its provenance, and the body has 10–20 `build_*` keys.
  - `test_body_has_no_ccby`: the provenance licence is CC0 for every object.
- [ ] Implement, run, commit.

### Task 149: Joining the head to the body at the neck

**Files:**
- Modify `scripts/modules/agent/hero/base.py`: add `join_neck`.
- Test: `tests/python/agent/test_hero_neck.py`.

**Interfaces:**
- **`join_neck(...) -> @returns("object", "loop_count", "max_normal_angle", "gap")`,** with arguments `body`, `head`, `*`, `rings=2` and `name="Hero"`. It:
  1. finds each mesh's open neck boundary loop (the boundary nearest the neck landmark, or the topmost/bottommost);
  2. resamples the loop with more vertices so its count matches the other: it inserts edge-ring cuts in the head's neck rows (never collapsing the body's), or picks the nearest even count;
  3. aligns the head to the body's loop (a rigid transform plus uniform scale, by least squares on loop correspondences, starting from matched azimuths);
  4. bridges with `rings` intermediate loops;
  5. blends the weights across the bridge, if either side has any;
  6. sets custom normals across the seam as the average of both sides' smooth normals;
  7. stamps the parts `body`, `neck` and `head`.
- **The checks it reports:** `max_normal_angle` between adjacent seam vertices, and `gap` (the largest distance from a seam vertex to the bridge surface).

- [ ] Tests:
  - `test_join_mismatched_loops`: a cylinder body with a 16-vertex neck and a sphere head with a 24-vertex neck give a manifold result with no boundary near the neck, `max_normal_angle` under 10° and `gap` under 0.1 mm.
  - `test_join_keeps_head_shape`: the head's vertices more than 3 rings from the neck move by at most the alignment transform.
- [ ] Run on the real meshes from Task 148. If the checks fail, rule the single-base fallback (Decision 3), ledger it, and tell Brandon.
- [ ] Implement, run, commit.

### Task 150: The hero base: face loops, normal cage, rig, and topology lock

**Files:**
- Modify `scripts/modules/agent/hero/base.py`.
- Create `hero/landmarks.json`: vertex indices of the face and body landmarks on the joined base.
- Test: `tests/python/agent/test_hero_character.py`.

**Interfaces:**
- **`hero.base_character(*, name="Hero", height=1.65) -> @returns("mesh", "armature", "landmarks", "topology")`:** the joined base, scaled to `height`, with:
  - `agent_landmarks`;
  - parts (`head`, `face`, `neck`, `torso`, `arm_L`, …);
  - the face's shading-normal cage solved up front: `normals.from_proxy("ELLIPSOID")` fitted to the face landmarks, then `toon.setup` with the face SDF;
  - the UE5 mannequin rig from `rig`, skinned with the existing auto-skinning, plus RBF correctives on shoulders, elbows, hips and knees.
- **`hero.topology_hash(obj) -> str`:** sha256 of the face–vertex array. `base_character` writes `obj["agent_hero"] = {"topology": <hash>}`. `gate.check` gains `hero_topology` (hard, for T1 characters with `agent_hero`), which fails when the mesh's hash differs from the recorded one. Shape keys and sliders never change topology.
- **`hero.face_loops(obj) -> @returns("eye_loops", "mouth_loops", "poles_in_face")`:** concentric edge loops around each eye and the mouth.

- [ ] Tests:
  - `test_base_character`: loads, rigs and skins. The skin diagnostics have no vertex over 8 influences, and no candy-wrapper at the elbow at 120° (the existing deformation check).
  - `test_face_loops`: at least 3 concentric loops around each eye and the mouth, and no 5+ poles inside the eye loops.
  - `test_topology_lock`: sliding a key keeps the hash; deleting a face changes it, and `gate.check` fails `hero_topology`.
- [ ] Implement, run, commit. Then review G58 (Tasks 148–150) and fix.

## G59: The shape-key library

### Task 151: 50–100 keys with ranges and symmetry, and a slider API

**Files:**
- Create `scripts/modules/agent/hero/keys.json` and `hero/sliders.py`.
- Test: `tests/python/agent/test_hero_sliders.py`.

**Interfaces:**
- **`keys.json`:** a list of `{"name", "group", "region", "op", "pivot", "falloff", "range": [min, max], "symmetry"}`.
  - `group` is one of face, eye, brow, nose, mouth, jaw, cheek, ear, head, neck, torso, arm, leg, build.
  - `region` is landmark ids, or a part, plus a radius.
  - `op` is translate, scale, rotate or normal_offset, with a vector.
  - `symmetry` is MIRROR (one key moves both sides), PAIR (`_L` / `_R` keys) or none.
- **The library has 50–100 keys,** including at least: `eye_tilt`, `eye_size`, `eye_spacing`, `eye_height`, `brow_ridge`, `brow_height`, `cheek_fullness`, `cheekbone_height`, `jaw_taper`, `jaw_width`, `chin_length`, `nose_profile`, `nose_length`, `nose_bridge`, `mouth_width`, `lip_fullness`, `head_size`, `head_width`, `ear_size`, `neck_length`, `neck_width`, `shoulder_width`, `chest`, `waist`, `hips`, `arm_length`, `leg_length`, `torso_length`, and Task 148's `build_*`.
- **`sliders.build(obj) -> @returns("keys", "groups")`** creates the shape keys, with soft falloff, keeping the topology hash.
- **`sliders.set(obj, values: Mapping[str, float]) -> @returns("applied", "clamped")`** clamps to each range and reports what it clamped. Unknown names raise ValueError naming them.
- **`sliders.get(obj) -> dict`** and **`sliders.ranges() -> dict`**.

- [ ] Tests:
  - `test_key_count`: 50–100.
  - `test_key_locality`: each key moves no vertex outside its region by more than 1e-6.
  - `test_symmetry`: MIRROR keys move mirrored vertices mirrored, within 1e-5.
  - `test_extremes_no_self_intersection`: each key at min and max gives `health.report(...)["self_intersections"]["pairs"] == 0`.
  - `test_set_clamps_and_names`.
- [ ] Implement, run, commit. Then review G59 and fix.

## G60: Fitting the concept

### Task 152: Sliders fitted to a concept sheet

**Files:**
- Create `scripts/modules/agent/hero/fit.py`.
- Test: `tests/python/agent/test_hero_fit.py`.

**Interfaces:**
- **`fit.to_concept(...) -> @returns("values", "iou", "region_iou", "candidates", "history")`,** with arguments `obj`, `concept`, `*`, `views=("front", "right")`, `regions=None`, `keys=None`, `budget=300`, `seed=0` and `top_k=4`.
  - `concept` is as for `gate.check`.
  - `regions` is `{view: {region: box | mask}}`: feature regions (eyes, mouth, hair line, hands) that the agent marks on the concept. Anime landmark detection is unreliable, so the boxes come from the agent's own view of the sheet.
  - The objective is the mean over views of the silhouette IoU after `reference.align`, plus 0.5 × the mean region IoU of the projected landmark-region boxes.
  - It searches by coordinate descent over the keys, ordered by sensitivity, with step halving, within `budget` renders.
  - `candidates` are the `top_k` slider sets, for a both-order pairwise tournament (`critique.tournament_packets` / `rank`) whose winner the agent applies.
- **`hero.measure(obj) -> @returns("height", "head_height", "heads_tall", "chest", "waist", "hip", "shoulder_width", "arm_length", "leg_length")`** measures girths as cross-section perimeters at landmark heights.

- [ ] Tests:
  - `test_fit_recovers_known_sliders`: a copy with 6 known slider values serves as the concept (its silhouettes). Fitting from neutral reaches IoU at least 0.97 per view, with the 6 values within 25 % of their ranges.
  - `test_regions_improve_face_keys`: with an eye-region box, `eye_size` is recovered within 15 %; without it, not required.
  - `test_measure`: the base at height 1.65 measures 1.65 ± 0.005 and heads_tall 6–8.
- [ ] Implement, run, commit.

### Task 153: Dressing the fitted base with the existing generators

**Files:**
- Create `scripts/modules/agent/hero/outfit.py`.
- Test: `tests/python/agent/test_hero_outfit.py`.

**Interfaces:**
- **`outfit.fit(body, spec: Mapping) -> @returns("objects", "parts", "measurements")`.** `spec` lists generator calls by name:
  - `{"hair": {...hair.guides args}, "garments": [{"template": "skirt", ...}], "details": [...], "accessories": [...]}`.
  - Garment sizes default from `hero.measure`: waist and hip girths, and lengths from the landmarks.
  - Each object is stamped with parts, and bound to the armature as gap list 5 does.
- The agent then runs the Phase B loop per part to polish.

- [ ] Tests:
  - `test_outfit_sizes_from_measurements`: a skirt's waist circumference is within 3 % of `measure()["waist"]` × the template's ease.
  - `test_outfit_parts`: skirt, belt and hair parts exist and are bound.
- [ ] Implement, run, commit. Then review G60 (Tasks 152–153) and fix.

## G61: Part regeneration

### Task 154: Cropped references, the paid call at the MCP level, and integration

**Files:**
- Create `scripts/modules/agent/regen.py`.
- Test: `tests/python/agent/test_regen.py`.

**Interfaces:**
- **`regen.request(objects, part, concept, *, view="front", margin=0.12) -> @returns("crop", "bbox", "framing", "tier", "part")`:**
  - It projects the part's aligned bounding box into the concept view (`reference.align`) and crops it with a margin.
  - It keys the background to alpha and pads it to a square of at least 1024 px.
  - It runs `image.framing`.
  - It does not call any service.

  The agent then:
  1. reserves through `agent_spend_reserve` (tier 1, asset = hero, part, loop);
  2. calls `mcp__meshy__meshy_image_to_3d` (or Tripo), which the hook gates;
  3. downloads the result;
  4. records it with `agent_spend_result`.
- **`regen.integrate(...) -> @returns("faces_before", "faces_after", "texel_density", "seam_gap", "max_normal_angle")`,** with arguments `obj`, `part`, `mesh_path`, `*`, `target_faces=None` and `blend_rings=2`. It:
  1. imports the mesh (`ingest.import_mesh`);
  2. aligns it to the part (centroid, scale by bounding box, then rigid ICP on the part's vertices, 30 iterations);
  3. retopologises it to the old part's face count (default) with the existing `retopo`;
  4. re-projects the texture: bakes the imported base colour onto the new part's UVs (`texture.mesh_maps` transfer);
  5. sets the texel density to the asset's mean (`uv.set_texel_density`);
  6. replaces the part's faces;
  7. bridges the new boundary to the opening, as `join_neck` does, and blends normals and colour over `blend_rings`;
  8. stamps the part again.

  It runs as one transaction.

- [ ] Tests (no paid calls; a local mesh stands in for the generation):
  - `test_request_crop`: the crop holds the projected part with the margin, and `framing.ok`.
  - `test_integrate_replaces_part`: a noisy sphere stands in for an `eye_L` regeneration. It is manifold, `seam_gap` is under 0.5 mm, the texel density is within 10 % of the asset's mean, and the other parts are byte-identical.
  - `test_integrate_failure_restores`: a mesh path that does not exist leaves the file unchanged and names `mesh_path`.
- [ ] Implement, run, commit. Then review G61 and fix.

### Task 155: Phase C validation and close

- [ ] Build a hero:
  - the base, fitted to Lyra's concept (a scratch copy), with the agent marking the feature regions;
  - dressed;
  - polished per part through the loop;
  - with one part regenerated through G61, within the T1 cap of 3 calls (standing authorisation).
- [ ] Record in `validation.md`:
  - IoU per view;
  - heads_tall;
  - the defect benchmark on the hero's parts;
  - loop outcomes;
  - credits spent against each cap, read from `spend.sqlite`.
- [ ] Run the full suite, typecheck, build and install. Review the phase. Ask Brandon whether to merge Phase C.

---

# Phase D: Engine-side assembly (Unreal 5.9)

Each task here runs its Unreal checks alone, through `ue.sandboxed()`, with the engine's own Zen on 8559, in AgentCheck. It checks `find ~/UE5.9-src -newer <marker>` is empty afterwards. Each gap begins with a discovery step: record what 5.9's Python reaches, in the decisions doc. Use the C++ fallback named in the task only if Python cannot.

### Task 156 (G62): Performance budgets per tier

**Files:**
- Create `tools/agent/unreal/perf.py`, `perf_ue.py` and `budgets.json`.
- Modify `AgentReadbackLibrary`: add `GetMaterialStats(UMaterialInterface*)` (instruction counts and samplers, from the material resource) and `GetTextureMemory(UTexture*)` (`CalcTextureMemorySizeEnum(TMC_AllMips)`), each used only where Python cannot read the value.

**Interfaces:**
- **`perf.report(manifest_path, *, tier, budgets=None, project=None) -> dict`** returns `{"passed", "levels": [{"lod", "triangles", "sections", "draw_calls"}], "materials": [{"name", "pixel_instructions", "vertex_instructions", "samplers"}], "texture_memory_mb", "nanite", "hlod", "checks": [{"name", "passed", "value", "limit"}]}`.
- It reads like `style.check`. The budgets per tier:

  | Tier | Draw calls (LOD0) | Pixel instructions | Texture memory | Nanite |
  |---|---|---|---|---|
  | T1 | at most 8 | at most 400 | at most 64 MB | off for skinned meshes |
  | T2 | at most 4 | at most 300 | at most 32 MB | — |
  | T3 | at most 2 | at most 200 | at most 8 MB | — |

- [ ] Tests:
  - `test_perf_checks` (unit, with a fixture readback).
  - **UE:** `--only perf` on Lyra (T1) and a kit piece (T2), with numbers recorded.
- [ ] Implement, run, commit. Then review G62 and fix.

### Task 157 (G63): Physics bodies built from the ragdoll JSON

**Files:**
- Create `Plugins/BlenderAgentRuntime/Source/BlenderAgentRuntimeEditor/Public/AgentPhysicsLibrary.h` and its `.cpp`, plus the automation test `AgentPhysicsTest`.
- Modify `export/_unreal.py`: `make_physics_asset` uses it when the plugin is there. Modify `roundtrip.py`: compare bodies exactly.

**Interfaces:**
- **`UAgentPhysicsLibrary::BuildPhysicsAsset(USkeletalMesh* Mesh, const FString& JsonPath) -> UPhysicsAsset*`** reads `<name>.physics.json` and makes:
  - one `FKSphylElem` per body (radius, length, transform in bone space, in centimetres);
  - masses;
  - one constraint per joint, with swing 1, swing 2 and twist limits from `joint_limits`.

  It replaces the editor-made bodies.
- **The round-trip** compares the body count, bone names, radius and length (within 0.1 cm) and limits (within 0.5°) exactly. This drops gap list 5's `physics.bodies` note.

- [ ] Tests:
  - automation `BlenderAgent.Physics.Build`: a 3-bone fixture gives 3 bodies and 2 constraints with the limits.
  - **UE:** `--only roundtrip` on Lyra, with 12 bodies and 11 joints, and zero mismatches.
- [ ] Implement, run, commit. Then review G63 and fix.

### Task 158 (G64): Chaos Cloth from the cloth masks, and spring setups that run themselves

**Files:**
- Modify the export: write `<name>.cloth.json` (per-vertex max distance and backstop from `rig.cloth_mask`, plus a preset; additive).
- Create `AgentClothLibrary` (editor C++) only if discovery shows Python cannot make cloth data.
- Create `AgentAnimGraphLibrary::MakePostProcessBlueprint` (editor C++).

**Interfaces:**
- **Discovery:** 5.9's route to cloth on a skeletal mesh section. It is either the Chaos Cloth Asset with Dataflow, or `UClothingAssetCommon` through `ClothingAssetFactory`. Record which, and its Python reach.
- **`CreateClothFromMask(USkeletalMesh*, int32 Lod, int32 Section, const TArray<float>& MaxDistance, const TArray<float>& Backstop, const FString& Preset) -> bool`** creates the cloth asset, paints its max distance, binds it to the section, and applies a preset (`skirt`, `coat`, `scarf`: stiffness, damping, gravity).
- **`MakePostProcessBlueprint(USkeletalMesh*, UAgentSpringData*) -> UAnimBlueprint*`** makes `ABP_<name>_Post`, holding the Spring Bones (BlenderAgent) node, and sets it as the mesh's post-process Anim Blueprint. Springs then run on every instance without wiring.
- The import script calls both when the files exist.

- [ ] Tests:
  - automation tests for both functions on fixtures.
  - **UE:** `--only cloth` on Lyra's coat tails. The cloth readback has the section bound and max distances matching the JSON within 1e-3. The post-process ABP is set, and a 2 s simulated play moves the hair tips more than 1 cm.
- [ ] Implement, run, commit. Then review G64 and fix.

### Task 159 (G65a): IK Rig, Retargeter and Control Rig

**Files:**
- Create `tools/agent/unreal/anim_ue.py` and `anim.py`.

**Interfaces:**
- **`anim.setup(manifest_path, *, retarget_from=None) -> dict`** makes, from the rig's chain metadata (spine, neck, arms, legs and spring chains, exported as `<name>.chains.json`; additive):
  - `IK_<name>` (`IKRigController`), with chains and the pelvis as the retarget root;
  - `RTG_<from>_to_<name>` (`IKRetargeterController`) when `retarget_from` names another export;
  - `CR_<name>` (Control Rig), with an FK control per deform bone and IK controls for the limbs.
- If discovery shows Control Rig's hierarchy is not reachable from Python, it falls back to an `AgentAnimGraphLibrary::MakeControlRig` C++ function.

- [ ] Tests:
  - **UE:** `--only anim` retargets a WALK cycle (`motion.locomotion(gait="WALK")` on a `rig`-built UE5 mannequin, exported) to Lyra. The retargeted clip's pelvis path is within 5 % of the source's, scaled by leg length, and its foot bones have no NaN or zero-length frames.
- [ ] Implement, run, commit.

### Task 160 (G65b): A locomotion Anim Blueprint and a motion-matching database

**Files:**
- Modify `AgentAnimGraphLibrary` (C++): add `MakeLocomotionBlueprint`. Modify `anim.py` and `anim_ue.py`.

**Interfaces:**
- **`MakeLocomotionBlueprint(USkeleton*, const TMap<FName, UAnimSequence*>& Clips) -> UAnimBlueprint*`** makes `ABP_<name>_Locomotion`: a state machine Idle → Walk → Run on a `Speed` variable (thresholds 10 and 300 cm/s, 0.2 s blends), compiled.
- **Motion matching:** with the PoseSearch plugin enabled in AgentCheck, it makes `PSS_<name>` (schema: feet and pelvis trajectory) and `PSD_<name>` (database) from the exported clips through Python, and builds the index.

- [ ] Tests:
  - **UE:** the ABP compiles with no errors, and its state machine has the 3 states.
  - The database builds. A query with the walk's first pose returns a pose from the walk clip.
- [ ] Implement, run, commit. Then review G65 (Tasks 159–160) and fix.

### Task 161 (G66): Niagara systems from VAT, flipbook and trail exports

**Files:**
- Create `tools/agent/unreal/fx_ue.py` and `fx.py`.
- Modify `build_toon_master.py`: add the masters `M_AgentVAT` (a vertex offset sampling the position and normal EXRs by frame) and `M_AgentFlipbook` (SubUV).
- Modify `motion/combat.py`: add `export_trail(armature, action, *, bone, base, tip, filepath) -> dict`, writing `AGENT_TRAIL` JSON of per-frame base and tip positions through `export.to_engine`.

**Interfaces:**
- **`fx.build(kind: "VAT"|"FLIPBOOK"|"TRAIL", manifest: str) -> dict`** makes `NS_<name>`:
  - **VAT:** a mesh renderer with an MI of `M_AgentVAT` whose parameters come from `<stem>_vat.json`;
  - **FLIPBOOK:** a sprite renderer with SubUV rows and columns from `vfx.render_flipbook`'s result;
  - **TRAIL:** a ribbon emitter whose spawn positions are read from the trail JSON through a Niagara data interface (a curve or array), or, if discovery says that is unreachable, through a Blueprint that feeds user parameters per frame.

  It starts from the engine's Niagara emitter templates.
- **The smear** (Decision 10): `combat.smear`'s shape key exports as a morph target. Its curve rides in the attack's sequence.
- [ ] Tests:
  - **UE:** `--only fx`. The three systems compile with no errors. The gym renders each at 3 times, and the VAT system's silhouette IoU against Blender's `decode_vat` at the same frame is at least 0.9.
  - **UE:** `Lyra_Slash` with a smear reads back with the `smear` morph target. Its curve is non-zero on exactly the smear frames.
- [ ] Implement, run, commit. Then review G66 and fix.

### Task 162 (G67a): Landscape, World Partition and HLOD layers

**Files:**
- Create `tools/agent/unreal/world.py` and `world_ue.py`.
- Create `AgentWorldLibrary::ImportLandscape` (editor C++) only if discovery shows no Python route.

**Interfaces:**
- **`world.build(...) -> dict`,** with arguments `heightmap_json`, `*`, `layout=None`, `masks=None`, `hlod_layers=("Instanced", "Merged")`. It:
  - makes a World Partition level from the Open World template;
  - imports the landscape from `export_heightmap`'s PNG and sidecar (scale, location and z formula as written);
  - paints layers from `export_masks`;
  - places `export_layout`'s HISMs;
  - makes HLOD layers `HL_Instanced` (instancing) and `HL_Merged` (merged mesh) and assigns the placements;
  - builds HLODs with `-run=WorldPartitionBuilderCommandlet -Builder=WorldPartitionHLODsBuilder`, sandboxed.
- [ ] Tests:
  - **UE:** `--only world` on gap list 5's district terrain and one block's layout. The landscape's extent and height range match the sidecar within 1 %, the placement count equals the layout's, and the HLOD actors exist per layer.
- [ ] Implement, run, commit.

### Task 163 (G67b): PCG graphs that read our exports

**Files:**
- Create the runtime C++ `UPCGAgentJsonSettings`, a PCG node that reads `AGENT_LAYOUT`, `AGENT_GAMEPLAY` or `AGENT_POINTS` JSON into points with attributes, and `pcg_ue.py`.
- Modify `terrain.py`: add `export_points(points, filepath, *, target="UE5", attributes=None)`, writing `AGENT_POINTS` through `export.to_engine` (additive).

**Interfaces:**
- **`pcg_ue.py`** builds `PCG_<name>`: the Agent JSON node, then filters by attribute, then a Static Mesh Spawner, in a PCG volume.
- Graphs exist for:
  - layout placement;
  - scatter points (foliage and props);
  - gameplay markers (debug meshes at ledges and grapple points).
- [ ] Tests:
  - automation `BlenderAgent.PCG.Json`: a fixture JSON of 10 points gives 10 points with the attributes.
  - **UE:** `--only pcg`. Generating gives instance counts equal to each JSON's count.
- [ ] Implement, run, commit. Then review G67 (Tasks 162–163) and fix.

### Task 164 (G68): Toon lighting rigs, post outlines, exposure presets

**Files:**
- Create `tools/agent/unreal/lighting/{toon_day, toon_dusk, toon_interior}.json`.
- Modify `build_toon_master.py`: add `M_AgentPostOutline`, a post-process outline from depth and normal edges (Sobel) with `Width`, `Color` and `DepthThreshold`. Modify `gym_ue.py`: apply presets.

**Interfaces:**
- **A preset** holds:
  - a key directional (rotation, intensity, colour);
  - a fill skylight (intensity, colour);
  - a rim (a directional, specular only);
  - post-process: manual exposure EV100, the outline material on or off with its parameters, and colour-grading saturation and contrast.
- **`gym.run(lighting=<preset>)`** applies it. A Blender match comes from `toon.light` with the same key direction.

- [ ] Tests:
  - `test_presets_load` (unit).
  - **UE:** `--only lighting` runs the gym under each preset with no shader errors. Under `toon_day`, `share_delta` is at most 0.15 against Blender's TOON with the same key. The outline post material compiles.
- [ ] Implement, run, commit. Then review G68 and fix.

### Task 165 (G69): Gameplay data assets, traversal queries, ability and vehicle stubs

**Files:**
- Create in the plugin:
  - runtime: `UAgentGameplayData` (ledges, vaults, grapple points, climbable, tags) with a factory for `AGENT_GAMEPLAY` JSON;
  - `UAgentTraversalLibrary` (BlueprintCallable `FindNearestLedge`, `FindVault`, `FindGrapplePoint`);
  - `UAgentVehicleData` with a factory for `AGENT_VEHICLE` JSON;
  - a GAS stub module `BlenderAgentAbilities`, depending on GameplayAbilities, with `UAgentAbility_LedgeGrab`, `UAgentAbility_Vault` and `UAgentAbility_Grapple`.
- Modify `vehicle.py`: add `export_vehicle(armature, filepath, *, target="UE5")`, writing `AGENT_VEHICLE` (wheel positions and radii, mass, centre of mass, through `export.to_engine`; additive).

**Interfaces:**
- **The queries:** `FindNearestLedge(const UAgentGameplayData*, FVector Location, float MaxDistance, FAgentLedge& Out) -> bool`, and likewise for vaults and grapple points (with a visibility position).
- **The ability stubs:** `ActivateAbility` looks up the owner's data asset and the target, logs it, and ends the ability. The movement itself is game code.
- **`UAgentVehicleData::ApplyTo(UChaosWheeledVehicleMovementComponent*)`** sets the wheel setups, mass and centre of mass.

- [ ] Tests (automation):
  - `BlenderAgent.Gameplay.Import`: the fixture JSON's counts.
  - `BlenderAgent.Gameplay.Query`: the nearest ledge to a point is the expected one.
  - `BlenderAgent.Vehicle.Apply`: the wheel radii set.
  - **UE:** `--only gameplay` on gap list 5's district gameplay export.
- [ ] Implement, run, commit. Then review G69 and fix.

### Task 166: Phase D validation and close

- [ ] Run `validate_gap6_ue.py` with every Phase D check, alone, on Lyra and the district block:
  - perf;
  - physics exact;
  - cloth;
  - post-process springs;
  - IK, retarget and Control Rig;
  - ABP and motion matching;
  - Niagara;
  - landscape, World Partition and HLOD;
  - PCG;
  - lighting presets in the gym;
  - gameplay.
- [ ] Record the results and timings in `validation.md`, then check the engine-tree marker.
- [ ] Run the full suite, typecheck, build and install. Review the phase. Ask Brandon whether to merge Phase D.

---

# Phase E: Range and debt

## G70: Generator range

### Task 167: Three more facade styles

**Files:**
- Modify `scripts/modules/agent/building/`: the facade grammar's style table.
- Test: `test_building.py`.

**Interfaces:**
- **New styles**, each a grammar entry like VICTORIAN and MODERN:
  - `EAST_ASIAN`: tiled eaves per floor, lattice windows, timber posts;
  - `GOTHIC`: pointed arches, buttress pilasters, tracery windows;
  - `INDUSTRIAL`: brick piers, steel-frame multi-pane windows, roller doors on the ground floor.
- Each stamps its parts.

- [ ] Tests:
  - `test_new_styles`: each builds at 12 × 15 m with windows on every floor, and passes `gate.check` T2 building with no hard failure.
  - `test_style_parts`: `EAST_ASIAN` has an `eave` part.
- [ ] Implement, run, commit.

### Task 168: Organic road networks

**Files:**
- Modify `scripts/modules/agent/city/`: `road_network(kind="ORGANIC")`, additive.
- Test: `test_city.py`.

**Interfaces:**
- **ORGANIC grows streets.** Seed roads extend in steps of 20–40 m with turning noise. They follow the terrain when a heightfield is given (preferring slopes under 8 %). They branch at 60–120° with probability 0.15 per step. A road ending within 15 m of another snaps to it, making a T or X junction. Growth stops at the extent or at a minimum block area of 1,500 m².
- `blocks` and `lots` work on the result unchanged.

- [ ] Tests:
  - `test_organic_connected`: one connected graph.
  - `test_organic_angles`: no junction angle under 30°.
  - `test_organic_no_overlap`: no segments cross without a junction.
  - `test_organic_scale`: 2 km × 2 km in under 10 s.
- [ ] Implement, run, commit.

### Task 169: Anti-aliasing in the TOON view

**Files:**
- Modify `scripts/modules/agent/toon.py` and `snapshot.py`.
- Test: `test_toon.py`.

**Interfaces:**
- **`aa: int = 1`** (1–4, additive) on `toon.shade`, `snapshot.view_pixels`, `multiview`, `sheet` and `diagnostic_sheet`, and on the MCP `agent_toon_snapshot`, whose default becomes `aa=2`. It renders at `aa×` the size and box-filters down.
- The default stays 1 in the Python API, so `style.check`'s numbers do not move.

- [ ] Tests:
  - `test_toon_aa_edges`: with `aa=2`, a diagonal edge has intermediate values on at least 80 % of its edge pixels; with `aa=1` it has none.
  - `test_toon_aa_default_unchanged`: `aa=1` output is byte-identical to the current output.
  - `test_toon_aa_time`: `aa=2` at 256 px costs at most 4.5× `aa=1`.
- [ ] Implement, run, commit. Then review G70 (Tasks 167–169) and fix.

## G71: Gap list 5's deferred minors, in bulk

The 149 minors are listed in [2026-12-04-gap-list-5-decisions.md](2026-12-04-gap-list-5-decisions.md#deferred-minors). Each task takes its group. For each minor, either:
- write a test that fails, then fix it; or
- rule it superseded (fixed by an earlier task here, such as TOON anti-aliasing), or not worth fixing, giving the reason and the cost.

Every minor gets one ledger line, either `fixed (<test>)` or `Ruling:`. A minor needing more than one day goes to Brandon instead of being fixed.

- [ ] **Task 170:** the look, QA and LODs. G25–G28 and the Phase A review: 29 minors.
- [ ] **Task 171:** characters. G29–G32 and the Phase B review: 34 minors.
- [ ] **Task 172:** environments. G33–G36 and the Phase C review: 28 minors.
- [ ] **Task 173:** physics, combat, cutscenes, crowds and large worlds. G38–G41: 20 minors.
- [ ] **Task 174:** nature, gameplay, vehicles, the library and the round-trip. G42–G46, the Phase D review and the final review: 38 minors. This includes "export_asset still leaves custom properties, B-Bone values and the armature object's transform at the last frame".

Each task ends with the full suite. G71 ends with a review of Tasks 170–174 and its fixes.

---

# Close

### Task 175: Docs, real-asset validation, review, handover

- [ ] Add the new modules to `agent.SUBMODULES`: `parts`, `gate`, `defects`, `critique`, `polish`, `loop`, `hero` and `regen`. Check that `agent.docs()`, `agent_api_rst.py` and `test_api_rst` cover them.
- [ ] Update `doc/agent/README.md`:
  - module rows;
  - the new MCP tools;
  - the three services: how to start the critic and triage, how the spend hook works, and how to `unlock`;
  - the label store;
  - "The sixth gap list" status;
  - known limits.

  Update the MCP server's instructions text, including the loop protocol and the spend reservation step.
- [ ] Finish `validate_gap6.py` and `validate_gap6_ue.py`. Record in `validation.md`:
  - per gate, its catch rate and false-reject rate;
  - the loop's fixed share without regressions;
  - the hero's fit;
  - the Unreal assembly;
  - credits spent against every cap.
- [ ] Copy the ledger's rulings and deferred minors into `2026-12-05-gap-list-6-decisions.md`.
- [ ] Run the final review (`feature-dev:code-reviewer`) of the phases not yet merged. Run the full suite with `AGENT_CHECK_RESULTS=1`, mcp_smoke, the critic, triage and spend tests, and typecheck. Build and install. Update memory. Ask Brandon whether to merge.

## Execution notes

- **Order:** Phase A, B, C, D, E, then the close, in task order. Each gap ends with a `feature-dev:code-reviewer` pass on that gap's files. Each phase ends with:
  - the full suite, typecheck, build and install;
  - that phase's validation, with Unreal alone;
  - a whole-phase review;
  - asking Brandon whether to merge the phase into local `main`.
- **Stops that need Brandon:**
  - Task 134: the model licences, including PickScore's choice;
  - Task 148: the asset licences and downloads;
  - the four phase merges and the final one.

  Installing the spend hooks (Task 124) is authorised by the spec. Report it when done.
- **Paid calls:**
  - none before Task 124's live check passes;
  - after it, only within the caps, without asking per call;
  - anything over a cap, or a breaker unlock, is Brandon's.
- **GPU and memory:**
  - Unreal runs and critic scoring never overlap (the GPU lock).
  - Heavy validations go one at a time.
  - The critic is capped at 8G, and refuses to start unless 16 GiB stays free besides.
- **The Unreal C++** builds only inside the scratch project (`ue.build_plugins`), never in `~/UE5.9-src`.
- **Other projects:** read ResonantHorizon's and Wanderlight's assets from scratch copies only, and edit nothing in either.
