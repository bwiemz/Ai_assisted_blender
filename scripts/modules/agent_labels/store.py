# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The label store: one SQLite file of assets, labels, pairwise judgements, gate results,
thresholds, calibrations, refinement loops and the triage queue.

Stdlib only: Blender, the MCP server, the critic worker and the triage app all import it.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = (
    "IMPLICIT_WEIGHT",
    "LOOP_STATUSES",
    "QUEUE_REASONS",
    "SCHEMA_VERSION",
    "SOURCES",
    "TAGS",
    "VERDICTS",
    "add_asset",
    "add_calibration",
    "add_gate_results",
    "add_label",
    "add_loop",
    "add_loop_step",
    "add_pair",
    "add_sheet",
    "asset_id",
    "connect",
    "enqueue",
    "labels_dir",
    "next_items",
    "set_threshold",
    "threshold",
    "update_loop",
)

#: The schema :func:`connect` migrates a store to (``PRAGMA user_version``).
SCHEMA_VERSION = 1
#: Triage verdicts: hotkeys 1, 2 and 3.
VERDICTS = ("ACCEPT", "POLISH", "REJECT")
#: Defect tags, in canonical order: silhouette, proportions, topology, material, face or normals.
TAGS = "SPTMF"
#: Where a label or a pair came from.
SOURCES = ("triage", "panel", "implicit")
#: Weights of implicit labels, by event; explicit labels weigh 1.0.
IMPLICIT_WEIGHT: Mapping[str, float] = {"promoted": 0.5, "regenerated": 0.5, "polish_win": 0.3}
#: Triage queue reasons, most urgent first: the order :func:`next_items` serves them in.
QUEUE_REASONS = ("bootstrap", "manual_review", "cap_hit", "borderline", "audit")
#: A refinement loop's status: ``open``, then how it ended (``agent.loop``).
LOOP_STATUSES = ("open", "clean", "inconclusive", "done", "exhausted", "abandoned")

_DEFAULT_DIR = Path("~/BlenderAgent/labels")
_FORBIDDEN = Path("~/.config/blender")

_SCHEMA = """
CREATE TABLE assets (
    asset_id TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL, tier TEXT, kind TEXT,
    created_at TEXT NOT NULL);
CREATE TABLE sheets (
    id INTEGER PRIMARY KEY, asset_id TEXT NOT NULL, path TEXT NOT NULL, kind TEXT NOT NULL,
    created_at TEXT NOT NULL);
CREATE TABLE labels (
    id INTEGER PRIMARY KEY, asset_id TEXT NOT NULL, verdict TEXT NOT NULL, tags TEXT NOT NULL,
    note TEXT NOT NULL, source TEXT NOT NULL, weight REAL NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE pairs (
    id INTEGER PRIMARY KEY, a TEXT NOT NULL, b TEXT NOT NULL, winner TEXT, consistent INTEGER NOT NULL,
    source TEXT NOT NULL, weight REAL NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE gate_results (
    id INTEGER PRIMARY KEY, asset_id TEXT NOT NULL, gate TEXT NOT NULL, "check" TEXT NOT NULL,
    view TEXT, region TEXT, value REAL, threshold REAL, passed INTEGER, advisory INTEGER NOT NULL,
    created_at TEXT NOT NULL);
CREATE TABLE thresholds (
    gate TEXT NOT NULL, "check" TEXT NOT NULL, tier TEXT NOT NULL, kind TEXT NOT NULL,
    view TEXT NOT NULL, region TEXT NOT NULL, value REAL NOT NULL, source TEXT NOT NULL,
    calibrated_at TEXT NOT NULL, PRIMARY KEY (gate, "check", tier, kind, view, region));
CREATE TABLE calibration (
    id INTEGER PRIMARY KEY, gate TEXT NOT NULL, model TEXT NOT NULL, threshold REAL NOT NULL,
    catch_rate REAL NOT NULL, false_reject REAL NOT NULL, n_good INTEGER NOT NULL,
    n_bad INTEGER NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE loops (
    loop_id TEXT PRIMARY KEY, asset_id TEXT NOT NULL, part TEXT NOT NULL, max_tries INTEGER NOT NULL,
    tries INTEGER NOT NULL, paid INTEGER NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL);
CREATE TABLE loop_steps (
    id INTEGER PRIMARY KEY, loop_id TEXT NOT NULL, try INTEGER NOT NULL, critique TEXT NOT NULL,
    ops TEXT NOT NULL, kept INTEGER NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE queue (
    id INTEGER PRIMARY KEY, asset_id TEXT NOT NULL, reason TEXT NOT NULL, sheet_id INTEGER,
    created_at TEXT NOT NULL, done_at TEXT);
CREATE INDEX labels_asset ON labels (asset_id);
CREATE INDEX gate_results_asset ON gate_results (asset_id);
CREATE INDEX queue_open ON queue (done_at, reason);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _text(value: object, name: str, *, empty: bool = False) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, not {type(value).__name__}")
    if not empty and not value:
        raise ValueError(f"{name} must not be empty")
    return value


def _optional_text(value: object, name: str) -> str | None:
    return None if value is None else _text(value, name)


def _choice(value: object, name: str, choices: Iterable[str]) -> str:
    options = tuple(choices)
    if _text(value, name, empty=True) not in options:
        raise ValueError(f"{name} must be one of {', '.join(options)}, not {value!r}")
    return str(value)


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number, not {type(value).__name__}")
    if isinstance(value, int) and abs(value) > sys.float_info.max:  # float() would overflow
        raise ValueError(f"{name} must be finite, at most {sys.float_info.max:.3g} in size")
    result = float(value)
    if not float("-inf") < result < float("inf"):  # rejects NaN as well as the infinities
        raise ValueError(f"{name} must be finite, not {value!r}")
    return result


def _whole(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, not {type(value).__name__}")
    return value


def _path(value: object, name: str) -> Path:
    if not isinstance(value, str | Path):
        raise TypeError(f"{name} must be a path, not {type(value).__name__}")
    return Path(value)


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, not {type(value).__name__}")
    return value  # pyright: ignore[reportUnknownVariableType] (a JSON object: its keys are checked by the caller)


def _flag(value: object, name: str) -> int:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be true or false, not {type(value).__name__}")
    return int(value)


def labels_dir() -> Path:
    """
    The folder holding the label store, the spend ledger and the GPU lock, created (mode 0700)
    when missing.

    :returns: ``$BLENDER_AGENT_LABELS`` when set, else ``~/BlenderAgent/labels``.
    :raises ValueError: When the folder would be under ``~/.config/blender``: labels never go
        into a Blender configuration.
    """
    raw = os.environ.get("BLENDER_AGENT_LABELS") or str(_DEFAULT_DIR)
    folder = Path(raw).expanduser().resolve()
    forbidden = _FORBIDDEN.expanduser().resolve()
    if folder == forbidden or folder.is_relative_to(forbidden):
        raise ValueError(f"BLENDER_AGENT_LABELS must not be under {forbidden}: {folder}")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return folder


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    """
    Open the label store, migrating it to :data:`SCHEMA_VERSION`.

    The connection uses WAL journaling and waits up to 5 s for a lock, so Blender, the MCP
    server and the triage app can share the file. Rows come back as :class:`sqlite3.Row`.

    :param path: The database file; default ``labels.sqlite`` in :func:`labels_dir`.
    :raises RuntimeError: When the file has a newer schema than this code knows.
    """
    target = labels_dir() / "labels.sqlite" if path is None else _path(path, "path")
    conn =sqlite3.connect(target, timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA journal_mode=WAL")
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"{target} has schema {version}; this code knows up to {SCHEMA_VERSION}")
        if version < 1:
            conn.execute("BEGIN IMMEDIATE")
            # Another connection may have migrated while this one waited for the write lock.
            if conn.execute("PRAGMA user_version").fetchone()[0] < 1:
                for statement in _SCHEMA.split(";"):
                    if statement.strip():
                        conn.execute(statement)
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            conn.execute("COMMIT")
    except BaseException:
        conn.close()
        raise
    return conn


def asset_id(key: str) -> str:
    """
    A stable asset id: the first 16 hex characters of the SHA-1 of ``key``.

    :param key: Anything that names the asset uniquely, such as its source path and object name.
    """
    return hashlib.sha1(_text(key, "key").encode("utf-8"), usedforsecurity=False).hexdigest()[:16]


def add_asset(conn: sqlite3.Connection, asset: str, *, name: str, source: str, tier: str | None = None,
              kind: str | None = None) -> str:
    """
    Record an asset, or update the name, source, tier and kind of one already recorded.

    :param asset: Its id (:func:`asset_id`).
    :param name: A readable name.
    :param source: Where it came from: a generator, an import, a paid service.
    :param tier: ``T1``, ``T2`` or ``T3``, when known.
    :param kind: The asset kind (``character``, ``prop``, …), when known.
    :returns: ``asset``.
    """
    values = (_text(asset, "asset"), _text(name, "name"), _text(source, "source"),
              None if tier is None else _choice(tier, "tier", ("T1", "T2", "T3")), _optional_text(kind, "kind"))
    conn.execute("INSERT INTO assets (asset_id, name, source, tier, kind, created_at) VALUES (?, ?, ?, ?, ?, ?) "
                 "ON CONFLICT (asset_id) DO UPDATE SET name=excluded.name, source=excluded.source, "
                 "tier=coalesce(excluded.tier, tier), kind=coalesce(excluded.kind, kind)", (*values, _now()))
    return asset


def _weight(source: str, event: object) -> float:
    if source != "implicit":
        if event is not None:
            raise ValueError(f"event is only for implicit labels, not source {source!r}")
        return 1.0
    if event is None:
        raise ValueError(f"event is required for implicit labels: one of {', '.join(IMPLICIT_WEIGHT)}")
    return IMPLICIT_WEIGHT[_choice(event, "event", IMPLICIT_WEIGHT)]


def add_label(conn: sqlite3.Connection, asset: str, verdict: str, *, tags: str = "", note: str = "",
              source: str = "triage", event: str | None = None) -> int:
    """
    Record a verdict on an asset.

    :param asset: The asset's id.
    :param verdict: ``ACCEPT``, ``POLISH`` (needs polish) or ``REJECT``.
    :param tags: Defect tags, any of ``S``, ``P``, ``T``, ``M`` and ``F``; stored in that order.
    :param note: Free text.
    :param source: ``triage``, ``panel`` or ``implicit``.
    :param event: For implicit labels: ``promoted`` or ``regenerated``, whose weight
        (:data:`IMPLICIT_WEIGHT`) is below an explicit label's 1.0.
    :returns: The label's row id.
    """
    verdict = _choice(verdict, "verdict", VERDICTS)
    letters = _text(tags, "tags", empty=True).upper()
    if any(letter not in TAGS for letter in letters):
        raise ValueError(f"tags must be letters from {TAGS}, not {tags!r}")
    canonical = "".join(letter for letter in TAGS if letter in letters)
    source = _choice(source, "source", SOURCES)
    weight = _weight(source, event)
    cursor = conn.execute("INSERT INTO labels (asset_id, verdict, tags, note, source, weight, created_at) "
                          "VALUES (?, ?, ?, ?, ?, ?, ?)",
                          (_text(asset, "asset"), verdict, canonical, _text(note, "note", empty=True), source,
                           weight, _now()))
    return int(cursor.lastrowid or 0)


def add_pair(conn: sqlite3.Connection, a: str, b: str, winner: str | None, *, consistent: bool = True,
             source: str = "triage", event: str | None = None) -> int:
    """
    Record a pairwise judgement between two assets (or two versions of one).

    :param a: The first asset's id.
    :param b: The second asset's id.
    :param winner: ``A``, ``B``, or None for no winner.
    :param consistent: Whether both presentation orders agreed.
    :param source: ``triage``, ``panel`` or ``implicit``.
    :param event: For implicit pairs: ``polish_win``.
    :returns: The pair's row id.
    """
    side = None if winner is None else _choice(winner, "winner", ("A", "B"))
    source = _choice(source, "source", SOURCES)
    weight = _weight(source, event)
    cursor = conn.execute("INSERT INTO pairs (a, b, winner, consistent, source, weight, created_at) "
                          "VALUES (?, ?, ?, ?, ?, ?, ?)",
                          (_text(a, "a"), _text(b, "b"), side, _flag(consistent, "consistent"), source, weight,
                           _now()))
    return int(cursor.lastrowid or 0)


def add_sheet(conn: sqlite3.Connection, asset: str, path: str | Path, *, kind: str) -> int:
    """
    Record a sheet of an asset (a picture to judge it by), for the triage app to show. The app
    serves only files under :func:`labels_dir`'s ``sheets`` folder.

    :param asset: The asset's id.
    :param path: The picture's absolute path.
    :param kind: What it shows, such as ``diagnostic`` or ``lookdev``.
    :returns: The sheet's row id.
    """
    where = _path(path, "path")
    if not where.is_absolute():
        raise ValueError(f"path must be absolute, not {str(where)!r}")
    cursor = conn.execute("INSERT INTO sheets (asset_id, path, kind, created_at) VALUES (?, ?, ?, ?)",
                          (_text(asset, "asset"), str(where), _text(kind, "kind"), _now()))
    return int(cursor.lastrowid or 0)


def add_gate_results(conn: sqlite3.Connection, asset: str, results: Iterable[Mapping[str, Any]]) -> int:
    """
    Record gate checks for an asset.

    :param asset: The asset's id.
    :param results: Checks with keys ``gate``, ``check``, ``view``, ``region``, ``value``,
        ``threshold``, ``passed`` (true, false or None for unmeasured) and ``advisory``.
    :returns: How many rows were written.
    """
    rows: list[tuple[object, ...]] = []
    now = _now()
    for index, item in enumerate(results):
        result = _mapping(item, f"results[{index}]")
        missing = {"gate", "check", "passed", "advisory"} - set(result)
        if missing:
            raise ValueError(f"results[{index}] lacks {', '.join(sorted(missing))}")
        value, limit, passed = result.get("value"), result.get("threshold"), result["passed"]
        rows.append((_text(asset, "asset"), _text(result["gate"], "gate"), _text(result["check"], "check"),
                     _optional_text(result.get("view"), "view"), _optional_text(result.get("region"), "region"),
                     None if value is None else _number(value, "value"),
                     None if limit is None else _number(limit, "threshold"),
                     None if passed is None else _flag(passed, "passed"), _flag(result["advisory"], "advisory"),
                     now))
    conn.executemany("INSERT INTO gate_results (asset_id, gate, \"check\", view, region, value, threshold, passed, "
                     "advisory, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return len(rows)


def add_calibration(conn: sqlite3.Connection, gate: str, model: str, threshold: float, *, catch_rate: float,
                    false_reject: float, n_good: int, n_bad: int) -> int:
    """
    Record a learned model's calibration against the defect benchmark. Once a model has a row,
    the critic worker stops marking its scores advisory.

    :param gate: The gate it serves (``G2c``, ``G4``…).
    :param model: The critic worker's model name.
    :param threshold: The score past which an asset is flagged.
    :param catch_rate: The share of broken copies flagged at ``threshold``, 0 to 1.
    :param false_reject: The share of good assets flagged at ``threshold``, 0 to 1.
    :param n_good: Good assets measured.
    :param n_bad: Broken copies measured.
    :returns: The row's id.
    """
    rates = [_number(catch_rate, "catch_rate"), _number(false_reject, "false_reject")]
    for name, rate in zip(("catch_rate", "false_reject"), rates, strict=True):
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"{name} must be from 0 to 1, not {rate!r}")
    counts = [_whole(n_good, "n_good"), _whole(n_bad, "n_bad")]
    for name, count in zip(("n_good", "n_bad"), counts, strict=True):
        if count < 0:
            raise ValueError(f"{name} must be at least 0, not {count}")
    cursor = conn.execute("INSERT INTO calibration (gate, model, threshold, catch_rate, false_reject, n_good, n_bad, "
                          "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                          (_text(gate, "gate"), _text(model, "model"), _number(threshold, "threshold"), *rates,
                           *counts, _now()))
    return int(cursor.lastrowid or 0)


def set_threshold(conn: sqlite3.Connection, gate: str, check: str, value: float, *, tier: str = "",
                  kind: str = "", view: str = "", region: str = "", source: str = "default") -> None:
    """
    Set a gate threshold. Empty ``tier``, ``kind``, ``view`` or ``region`` means any.

    :param gate: The gate (``G1``…).
    :param check: The check's name.
    :param value: The threshold.
    :param source: ``default`` or ``calibrated``.
    """
    key = (_text(gate, "gate"), _text(check, "check"), _text(tier, "tier", empty=True),
           _text(kind, "kind", empty=True), _text(view, "view", empty=True), _text(region, "region", empty=True))
    conn.execute("INSERT INTO thresholds (gate, \"check\", tier, kind, view, region, value, source, calibrated_at) "
                 "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (gate, \"check\", tier, kind, view, region) "
                 "DO UPDATE SET value=excluded.value, source=excluded.source, calibrated_at=excluded.calibrated_at",
                 (*key, _number(value, "value"), _choice(source, "source", ("default", "calibrated")), _now()))


def threshold(conn: sqlite3.Connection, gate: str, check: str, *, tier: str = "", kind: str = "",
              view: str = "", region: str = "") -> float | None:
    """
    The threshold for a check: the most specific row that matches, where a row's empty
    ``tier``, ``kind``, ``view`` or ``region`` matches any. Specificity ranks the tier first,
    then the kind, the view and the region: a row for this tier beats a generic-tier row for
    this view.

    :returns: The value, or None when no row matches.
    """
    key = (_text(gate, "gate"), _text(check, "check"), _text(tier, "tier", empty=True),
           _text(kind, "kind", empty=True), _text(view, "view", empty=True), _text(region, "region", empty=True))
    row = conn.execute("SELECT value FROM thresholds WHERE gate=? AND \"check\"=? AND tier IN (?, '') "
                       "AND kind IN (?, '') AND view IN (?, '') AND region IN (?, '') "
                       "ORDER BY tier = '', kind = '', view = '', region = '' LIMIT 1", key).fetchone()
    return None if row is None else float(row[0])


def enqueue(conn: sqlite3.Connection, asset: str, reason: str, *, sheet_id: int | None = None) -> int:
    """
    Put an asset in the triage queue, unless it is already waiting there for the same reason.
    An asset not recorded yet (one the spend gate stopped before it was made) is recorded with
    its id as its name and source ``unknown``, so triage can show and label it.

    :param asset: The asset's id.
    :param reason: One of :data:`QUEUE_REASONS`.
    :param sheet_id: The diagnostic sheet to show, when there is one.
    :returns: The queue item's id (the waiting item's, when there is one).
    """
    reason = _choice(reason, "reason", QUEUE_REASONS)
    sheet = None if sheet_id is None else _whole(sheet_id, "sheet_id")
    row = conn.execute("SELECT id FROM queue WHERE asset_id=? AND reason=? AND done_at IS NULL",
                       (_text(asset, "asset"), reason)).fetchone()
    if row is not None:
        return int(row[0])
    conn.execute("INSERT OR IGNORE INTO assets (asset_id, name, source, created_at) VALUES (?, ?, 'unknown', ?)",
                 (asset, asset, _now()))
    cursor = conn.execute("INSERT INTO queue (asset_id, reason, sheet_id, created_at) VALUES (?, ?, ?, ?)",
                          (asset, reason, sheet, _now()))
    return int(cursor.lastrowid or 0)


def add_loop(conn: sqlite3.Connection, loop_id: str, asset: str, part: str, *, max_tries: int) -> None:
    """
    Record a refinement loop as it begins: no tries yet, none of them paid, ``open``.

    :param loop_id: The loop's id.
    :param asset: The id of the asset it polishes.
    :param part: The part it polishes.
    :param max_tries: The most tries it takes.
    """
    now = _now()
    _ = conn.execute("INSERT INTO loops (loop_id, asset_id, part, max_tries, tries, paid, status, created_at, "
                     "updated_at) VALUES (?, ?, ?, ?, 0, 0, 'open', ?, ?)",
                     (_text(loop_id, "loop_id"), _text(asset, "asset"), _text(part, "part"),
                      _whole(max_tries, "max_tries"), now, now))


def update_loop(conn: sqlite3.Connection, loop_id: str, *, tries: int, paid: int, status: str) -> None:
    """
    Bring a loop's row up to date: its tries, its paid regenerations and its status.

    :param status: One of :data:`LOOP_STATUSES`.
    :raises ValueError: For an unknown status, or a loop not recorded.
    """
    state = _choice(status, "status", LOOP_STATUSES)
    cursor = conn.execute("UPDATE loops SET tries=?, paid=?, status=?, updated_at=? WHERE loop_id=?",
                          (_whole(tries, "tries"), _whole(paid, "paid"), state, _now(), _text(loop_id, "loop_id")))
    if cursor.rowcount == 0:
        raise ValueError(f"loop_id: no loop {loop_id!r} is recorded")


def add_loop_step(conn: sqlite3.Connection, loop_id: str, try_number: int, critique: object, ops: object, *,
                  kept: bool, reason: str) -> int:
    """
    Log one step of a refinement loop.

    :param try_number: The try it was (1 for the first).
    :param critique: The flaw it answered (``{"part", "defect", "severity"}``, or None for none),
        stored as JSON.
    :param ops: What it tried (each ``{"op", "params", "attempt"}``), stored as JSON.
    :param kept: Whether its change was kept.
    :param reason: Why it was kept or not (``kept``, ``paid_cap``, a failure...).
    :returns: The step's row id.
    """
    cursor = conn.execute("INSERT INTO loop_steps (loop_id, try, critique, ops, kept, reason, created_at) "
                          "VALUES (?, ?, ?, ?, ?, ?, ?)",
                          (_text(loop_id, "loop_id"), _whole(try_number, "try_number"), json.dumps(critique),
                           json.dumps(ops), _flag(kept, "kept"), _text(reason, "reason"), _now()))
    return int(cursor.lastrowid or 0)


def next_items(conn: sqlite3.Connection, limit: int = 30) -> list[dict[str, Any]]:
    """
    The waiting queue items, most urgent reason first (:data:`QUEUE_REASONS`), oldest first
    within a reason.

    :param limit: At most this many.
    :returns: Items with ``id``, ``asset_id``, ``reason``, ``sheet_id`` and ``created_at``.
    """
    if _whole(limit, "limit") < 1:
        raise ValueError(f"limit must be at least 1, not {limit}")
    order = " ".join(f"WHEN '{reason}' THEN {rank}" for rank, reason in enumerate(QUEUE_REASONS))
    rows = conn.execute(f"SELECT id, asset_id, reason, sheet_id, created_at FROM queue WHERE done_at IS NULL "
                        f"ORDER BY CASE reason {order} END, created_at, id LIMIT ?", (limit,)).fetchall()
    return [dict(row) for row in rows]
