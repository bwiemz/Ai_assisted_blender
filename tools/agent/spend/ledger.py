# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The spend ledger: every paid Meshy or Tripo call is reserved first and consumed by the
PreToolUse hook (``hook.py``) as the call is made, inside the caps of ``policy.json`` and at
the prices of ``prices.json``.

A reservation names one input (by the SHA-256 of its image files), one asset and its tier, and
optionally a part and a polish loop. The hook allows a call only when it matches a live
reservation; anything else, any fault included, is denied. The global breaker trips when a day
or month cap would be passed and stays tripped until Brandon runs ``spend.py unlock`` in his
own terminal.

Stdlib only. The ledger is ``spend.sqlite`` in :func:`agent_labels.labels_dir`, created once by
``spend.py install``; a missing or unreadable ledger denies every paid call and is never
recreated quietly, since a new one would forget the breaker and the spend so far.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast

try:
    import agent_labels
except ModuleNotFoundError:  # the source tree: agent_labels lives in scripts/modules
    sys.path.append(str(Path(__file__).resolve().parents[3] / "scripts" / "modules"))
    import agent_labels

__all__ = (
    "BREAKER",
    "FALLBACK",
    "Decision",
    "Ledger",
    "PolicyError",
    "classify",
    "fallback_queue",
    "from_terminal",
    "input_files",
    "input_hash",
    "load_policy",
    "load_prices",
    "price_usd",
    "tool_name",
)

HERE = Path(__file__).resolve().parent
#: How long a reservation waits for its call, in seconds.
RESERVATION_SECONDS = 3600.0
#: What the agent does when a tier cap trips (the spec's routes).
FALLBACK: Mapping[int, str] = {1: "MANUAL_REVIEW", 2: "FREEZE_BEST_SEED", 3: "LOCAL_OR_TRIAGE"}
#: The route when the global breaker is tripped.
BREAKER = "BLOCKED_UNTIL_UNLOCK"
#: Triage queue reasons for the fallbacks that queue the asset.
_QUEUE = {"LOCAL_OR_TRIAGE": "cap_hit", "MANUAL_REVIEW": "manual_review"}
_EPSILON = 1e-9

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reservations (
    id INTEGER PRIMARY KEY, service TEXT NOT NULL, tool TEXT NOT NULL, input_hash TEXT NOT NULL,
    tier INTEGER NOT NULL, asset TEXT NOT NULL, part TEXT, loop TEXT, est_usd REAL NOT NULL,
    framing_ok INTEGER NOT NULL, created_at REAL NOT NULL, expires_at REAL NOT NULL, consumed_at REAL);
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY, reservation INTEGER NOT NULL, tool TEXT NOT NULL, usd REAL NOT NULL, at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS results (input_hash TEXT PRIMARY KEY, path TEXT NOT NULL, at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS breaker (
    id INTEGER PRIMARY KEY CHECK (id = 1), tripped INTEGER NOT NULL, reason TEXT NOT NULL, at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, detail TEXT NOT NULL, at REAL NOT NULL);
"""
_TABLES = frozenset({"reservations", "calls", "results", "breaker", "events"})


class PolicyError(ValueError):
    """A call or reservation the policy or the price table does not allow."""


@dataclass(frozen=True)
class Decision:
    """Whether the hook lets a tool call through, and why."""

    allow: bool
    reason: str


def from_terminal() -> bool:
    """Whether this process reads from a terminal: Brandon's own shell, never the agent's."""
    try:
        return os.isatty(sys.stdin.fileno())
    except (AttributeError, OSError, ValueError):  # no stdin, or one without a file descriptor
        return False


def load_policy(folder: Path = HERE) -> dict[str, Any]:
    """``policy.json`` beside this file (or in ``folder``): caps, free tools, generation tools."""
    return cast("dict[str, Any]", json.loads((folder / "policy.json").read_text(encoding="utf-8")))


def load_prices(folder: Path = HERE) -> dict[str, Any]:
    """``prices.json`` beside this file (or in ``folder``): credits by tool, parameter and value."""
    return cast("dict[str, Any]", json.loads((folder / "prices.json").read_text(encoding="utf-8")))


def tool_name(service: object, tool: object) -> str:
    """The full MCP tool name: ``tool`` as given when it starts ``mcp__``, else ``mcp__<service>__<tool>``."""
    if not isinstance(service, str) or not isinstance(tool, str) or not service or not tool:
        raise TypeError(f"service and tool must be non-empty strings, not {service!r} and {tool!r}")
    return tool if tool.startswith("mcp__") else f"mcp__{service}__{tool}"


def classify(tool: str, policy: Mapping[str, Any] | None = None) -> str:
    """``"free"``, ``"generation"`` or ``"deny"`` (every tool the policy does not list)."""
    rules = load_policy() if policy is None else policy
    if tool in rules["free"]:
        return "free"
    if tool in rules["generation"]:
        return "generation"
    return "deny"


def _spec(tool: str, prices: Mapping[str, Any]) -> Mapping[str, Any]:
    spec = prices["tools"].get(tool)
    if spec is None:
        raise PolicyError(f"no price for {tool}: only image-to-3D generation is priced")
    return cast("Mapping[str, Any]", spec)


def input_files(tool: str, tool_input: Mapping[str, Any], prices: Mapping[str, Any] | None = None) -> list[Path]:
    """
    The local image files a generation call sends: the input the ledger hashes.

    :raises PolicyError: When the call has no local image input of an allowed type (a remote
        URL, a task id or a text prompt cannot be hashed, so it cannot be reserved).
    """
    spec = _spec(tool, load_prices() if prices is None else prices)
    key: str = spec["input"]
    raw: object = tool_input.get(key)
    values: list[object] = list(cast("list[object]", raw)) if spec["multiple"] and isinstance(raw, list) else [raw]
    if not values or (spec["multiple"] and not isinstance(raw, list)) or len(values) > 4:
        raise PolicyError(f"{tool} needs {key}: 1 to 4 local image files" if spec["multiple"]
                          else f"{tool} needs {key}: a local image file")
    files: list[Path] = []
    for value in values:
        # Not expanded: a tool that does not expand ``~`` itself would send a different file.
        path = Path(value) if isinstance(value, str) and value else None
        if path is None or not path.is_absolute() or not path.is_file():
            raise PolicyError(f"{tool} needs {key} to name local image files by absolute path (remote URLs, task "
                              f"ids and prompts cannot be hashed or reserved), not {value!r}")
        if path.suffix.lower() not in spec["suffixes"]:
            raise PolicyError(f"{tool} input {str(path)!r} is not an image ({', '.join(spec['suffixes'])})")
        files.append(path)
    return files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def input_hash(tool: str, tool_input: Mapping[str, Any], prices: Mapping[str, Any] | None = None) -> str:
    """The SHA-256 of a call's image file, or of the sorted hashes of its several files."""
    digests = sorted(_sha256(path) for path in input_files(tool, tool_input, prices))
    if len(digests) == 1:
        return digests[0]
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest()


def price_usd(tool: str, tool_input: Mapping[str, Any], prices: Mapping[str, Any] | None = None) -> float:
    """
    What a generation call costs, in US dollars.

    :raises PolicyError: When the tool, its model or any parameter value has no price.
    """
    table = load_prices() if prices is None else prices
    spec = _spec(tool, table)
    params = dict(tool_input)
    params.pop(spec["input"], None)
    model = params.pop(spec["model_param"], spec["default_model"])
    row = spec["models"].get(model) if isinstance(model, str) else None
    if row is None:
        raise PolicyError(f"no price for {spec['model_param']}={model!r} on {tool}")
    credits = float(row["mesh"])
    if "texture" in row:
        textured = params.pop("should_texture", True)
        hd = params.pop("hd_texture", False)
        resolution = params.pop("texture_resolution", "4k" if hd is True else "2k")
        if not isinstance(textured, bool) or not isinstance(hd, bool):
            raise PolicyError(f"no price for should_texture={textured!r}, hd_texture={hd!r} on {tool}")
        if textured:
            if not isinstance(resolution, str) or resolution not in row["texture"]:
                raise PolicyError(f"no price for texture_resolution={resolution!r} with {model} on {tool}")
            credits += float(row["texture"][resolution])
    if "geometry" in row:
        geometry = params.pop("geometry_resolution", "standard")
        if not isinstance(geometry, str) or geometry not in row["geometry"]:
            raise PolicyError(f"no price for geometry_resolution={geometry!r} with {model} on {tool}")
        credits += float(row["geometry"][geometry])
    for name, value in params.items():
        if name in spec["neutral"] or (name in spec["fixed"] and value in spec["fixed"][name]):
            continue
        raise PolicyError(f"no price for {name}={value!r} on {tool}: the spend policy does not allow it")
    return round(credits * float(table["usd_per_credit"][spec["service"]]), 6)


def fallback_queue(result: Mapping[str, Any], asset: str) -> str | None:
    """
    Queue an asset for triage when its reservation was refused at a tier cap whose fallback is
    the triage queue: Tier 3 as ``cap_hit``, Tier 1 as ``manual_review``.

    :param result: What :meth:`Ledger.reserve` returned.
    :param asset: The asset's id in the label store.
    :returns: The queue reason, or None when nothing was queued.
    """
    reason = _QUEUE.get(str(result.get("fallback")))
    if reason is None:
        return None
    conn = agent_labels.connect()
    try:
        agent_labels.enqueue(conn, asset, reason)
    finally:
        conn.close()
    return reason


def _local_iso(at: float) -> str:
    return datetime.fromtimestamp(at).astimezone().isoformat(timespec="seconds")


def _day_start(now: float) -> float:
    return datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def _month_start(now: float) -> float:
    return datetime.fromtimestamp(now).replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()


def _check_text(value: object, name: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string, not {value!r}")
    return value


def _check_digest(value: object) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"input_hash must be a SHA-256 hex digest, not {value!r}")


def _check_tier(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):  # 2.0 would hash as 2 and pass the lookup
        raise TypeError(f"tier must be an integer (1, 2 or 3), not {value!r}")
    if value not in FALLBACK:
        raise ValueError(f"tier must be 1, 2 or 3, not {value!r}")
    return value


def _check_usd(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"est_usd must be a finite number of dollars, not {type(value).__name__}")
    if isinstance(value, int) and value > sys.float_info.max:  # float() would overflow
        raise ValueError(f"est_usd must be a finite number of dollars, at most {sys.float_info.max:.3g}")
    if not 0.0 <= value < float("inf"):  # rejects NaN as well as negatives and infinity
        raise ValueError(f"est_usd must be a finite number of dollars, not {value!r}")
    return float(value)


def _check_flag(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be true or false, not {value!r}")


class Ledger:
    """
    The spend ledger in ``spend.sqlite``. Each call opens its own connection, so instances are
    cheap and threads or processes may share the file.

    :param path: The database; default ``spend.sqlite`` in :func:`agent_labels.labels_dir`.
    :param policy: Caps and tool lists; default ``policy.json`` beside this file.
    :param prices: The price table; default ``prices.json`` beside this file.
    :param clock: Seconds since the epoch (for tests).
    :param create: Create the database when it is missing (:func:`spend.install` does, once).
    """

    def __init__(self, path: Path | None = None, *, policy: Mapping[str, Any] | None = None,
                 prices: Mapping[str, Any] | None = None, clock: Callable[[], float] = time.time,
                 create: bool = False) -> None:
        self.path: Path = agent_labels.labels_dir() / "spend.sqlite" if path is None else path
        self.policy: Mapping[str, Any] = load_policy() if policy is None else policy
        self.prices: Mapping[str, Any] = load_prices() if prices is None else prices
        self.clock: Callable[[], float] = clock
        if create:
            conn = sqlite3.connect(self.path, timeout=10.0, isolation_level=None)
            try:
                conn.execute("PRAGMA busy_timeout=10000")
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(_SCHEMA)
            finally:
                conn.close()

    @contextmanager
    def _transaction(self) -> Generator[sqlite3.Connection]:
        """
        One write transaction on the existing ledger. A missing ledger is never recreated here:
        a new one would forget the breaker and the spend so far.

        :raises FileNotFoundError: The ledger is missing.
        :raises sqlite3.DatabaseError: The file is not a spend ledger.
        """
        if not self.path.is_file():
            raise FileNotFoundError(f"the spend ledger {self.path} is missing, and a new one would forget the breaker "
                                    f"and the spend so far: Brandon restores it, or recreates it from his terminal "
                                    f"with the source tree's spend.py install")
        conn = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=rw", uri=True, timeout=10.0,
                               isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout=10000")
            tables = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            if not _TABLES <= tables:
                raise sqlite3.DatabaseError(f"{self.path} is not a spend ledger: it lacks the "
                                            f"{', '.join(sorted(_TABLES - tables))} tables")
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        finally:
            conn.close()

    def _caps(self) -> Mapping[str, Any]:
        return cast("Mapping[str, Any]", self.policy["caps"])

    def _breaker(self, conn: sqlite3.Connection) -> tuple[bool, str]:
        row = conn.execute("SELECT tripped, reason FROM breaker WHERE id = 1").fetchone()
        return (bool(row[0]), str(row[1])) if row is not None else (False, "")

    def _trip(self, conn: sqlite3.Connection, reason: str, now: float) -> None:
        conn.execute("INSERT INTO breaker (id, tripped, reason, at) VALUES (1, 1, ?, ?) "
                     "ON CONFLICT (id) DO UPDATE SET tripped = 1, reason = excluded.reason, at = excluded.at",
                     (reason, now))
        conn.execute("INSERT INTO events (kind, detail, at) VALUES ('trip', ?, ?)", (reason, now))

    def _spent(self, conn: sqlite3.Connection, now: float) -> tuple[float, float]:
        day = conn.execute("SELECT coalesce(sum(usd), 0) FROM calls WHERE at >= ?", (_day_start(now),)).fetchone()
        month = conn.execute("SELECT coalesce(sum(usd), 0) FROM calls WHERE at >= ?",
                             (_month_start(now),)).fetchone()
        return float(day[0]), float(month[0])

    def _global(self, conn: sqlite3.Connection, usd: float, now: float) -> str | None:
        """Trip the breaker and say why when ``usd`` more would pass the day or month cap."""
        day, month = self._spent(conn, now)
        caps = self._caps()
        for spent, cap, period in ((day, float(caps["day_usd"]), "day"), (month, float(caps["month_usd"]), "month")):
            if spent + usd > cap + _EPSILON:
                reason = (f"the {period}'s cap of ${cap:.2f} would be passed: ${spent:.2f} spent, "
                          f"${usd:.2f} more asked")
                self._trip(conn, reason, now)
                return reason
        return None

    def _count(self, conn: sqlite3.Connection, column: str, value: object, now: float, *,
               live: bool, extra: str = "", args: tuple[object, ...] = ()) -> int:
        # `column` is one of the code's own column names, never input.
        held = "consumed_at IS NOT NULL OR expires_at > ?" if live else "consumed_at IS NOT NULL"
        sql = f"SELECT count(*) FROM reservations WHERE {column} = ?{extra} AND ({held})"
        row = conn.execute(sql, (value, *args, *((now,) if live else ()))).fetchone()
        return int(row[0])

    def _cap_refusal(self, conn: sqlite3.Connection, *, tier: int, asset: str, loop: str | None, now: float,
                     live: bool) -> str | None:
        caps = self._caps()
        cap = int(caps["tier"][str(tier)])
        used = self._count(conn, "asset", asset, now, live=live, extra=" AND tier = ?", args=(tier,))
        if used >= cap:
            what = "part calls" if tier == 1 else "generations"
            return f"tier {tier} cap: {asset} has used {used} of its {cap} paid {what}"
        if loop is not None:
            used = self._count(conn, "loop", loop, now, live=live)
            if used >= int(caps["loop"]):
                return f"loop cap: polish loop {loop} has used its {caps['loop']} paid regeneration"
        return None

    def reserve(self, service: str, tool: str, input_hash: str, *, tier: int, asset: str, part: str | None = None,
                loop: str | None = None, est_usd: float, framing_ok: bool) -> dict[str, Any]:
        """
        Reserve one paid generation call, which the hook then lets through once, within an hour.

        :param service: ``meshy`` or ``tripo``.
        :param tool: The MCP tool, full (``mcp__meshy__meshy_image_to_3d``) or short.
        :param input_hash: :func:`input_hash` of the call's input.
        :param tier: 1 (hero parts), 2 (modular and midground) or 3 (filler props), fixed at the
            asset's first reservation: a later one under another tier is refused with the first
            tier's fallback.
        :param asset: The asset's id; for Tier 1, the hero.
        :param part: The part regenerated; required for Tier 1.
        :param loop: The polish loop asking, if any (one paid regeneration per loop).
        :param est_usd: :func:`price_usd` of the call.
        :param framing_ok: Whether the input passed ``agent.image.framing``.
        :returns: ``{"reservation", "expires_at", "est_usd"}``, or ``{"refused": reason}`` with
            ``cached`` (a path) when the input was generated before, or ``fallback`` when a cap
            refused it (:data:`FALLBACK`, or :data:`BREAKER`).
        """
        full = tool_name(service, tool)
        if classify(full, self.policy) != "generation":
            raise PolicyError(f"{full} is not a generation tool the spend policy allows")
        if _spec(full, self.prices)["service"] != service:
            raise ValueError(f"service must be {_spec(full, self.prices)['service']!r} for {full}, not {service!r}")
        _check_digest(input_hash)
        tier = _check_tier(tier)
        asset = cast("str", _check_text(asset, "asset"))
        part = _check_text(part, "part", optional=True)
        loop = _check_text(loop, "loop", optional=True)
        if tier == 1 and part is None:
            raise ValueError("part is required for tier 1: hero calls are part-level")
        est_usd = _check_usd(est_usd)
        _check_flag(framing_ok, "framing_ok")
        now = self.clock()
        with self._transaction() as conn:
            tripped, why = self._breaker(conn)
            if tripped:
                return {"refused": f"the spend breaker is tripped ({why}); Brandon unlocks it with "
                                   f"spend.py unlock", "fallback": BREAKER}
            cached = conn.execute("SELECT path FROM results WHERE input_hash = ?", (input_hash,)).fetchone()
            if cached is not None:
                return {"refused": "this input was generated before: use the cached result", "cached": cached[0]}
            if not framing_ok:
                return {"refused": "the input image failed the framing check: fix the image and reserve again"}
            first = conn.execute("SELECT tier FROM reservations WHERE asset = ? ORDER BY id LIMIT 1",
                                 (asset,)).fetchone()
            if first is not None and int(first[0]) != tier:  # another tier would buy the asset other caps
                fixed = int(first[0])
                return {"refused": f"{asset} was reserved as tier {fixed}; an asset's tier is fixed at its first "
                                   f"reservation (changing it is Brandon's call)", "fallback": FALLBACK[fixed]}
            capped = self._cap_refusal(conn, tier=tier, asset=asset, loop=loop, now=now, live=True)
            if capped is not None:
                return {"refused": capped, "fallback": FALLBACK[tier]}
            over = self._global(conn, float(est_usd), now)
            if over is not None:
                return {"refused": f"breaker tripped: {over}", "fallback": BREAKER}
            cursor = conn.execute(
                "INSERT INTO reservations (service, tool, input_hash, tier, asset, part, loop, est_usd, framing_ok, "
                "created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)",
                (service, full, input_hash, tier, asset, part, loop, float(est_usd), now, now + RESERVATION_SECONDS))
            return {"reservation": int(cursor.lastrowid or 0), "expires_at": _local_iso(now + RESERVATION_SECONDS),
                    "est_usd": float(est_usd)}

    def consume(self, tool: str, tool_input: Mapping[str, Any]) -> Decision:
        """
        The hook's question: may this tool call go through? A generation call consumes the live
        reservation matching its tool and input, within the caps; a free tool passes; anything
        else is denied.
        """
        kind = classify(tool, self.policy)
        if kind == "free":
            return Decision(True, "a free tool")
        if kind != "generation":
            return Decision(False, f"{tool} is not allowed: the spend policy allows paid calls only for "
                                   f"image-to-3D generation, never UV, remeshing, retexturing, rigging or text")
        try:
            digest = input_hash(tool, tool_input, self.prices)
            usd = price_usd(tool, tool_input, self.prices)
        except (PolicyError, OSError) as error:
            return Decision(False, str(error))
        now = self.clock()
        with self._transaction() as conn:
            tripped, why = self._breaker(conn)
            if tripped:
                return Decision(False, f"the spend breaker is tripped ({why}); Brandon unlocks it with spend.py unlock")
            row = conn.execute("SELECT id, tier, asset, loop, est_usd FROM reservations WHERE tool = ? AND "
                               "input_hash = ? AND consumed_at IS NULL AND expires_at > ? ORDER BY id LIMIT 1",
                               (tool, digest, now)).fetchone()
            if row is None:
                return Decision(False, "no live reservation for this input: reserve it with agent_spend_reserve "
                                       "first (reservations last an hour and allow one call)")
            reservation, tier, asset, loop, est = int(row[0]), int(row[1]), str(row[2]), row[3], float(row[4])
            if usd > est + _EPSILON:
                return Decision(False, f"this call costs ${usd:.2f} but reservation {reservation} reserved ${est:.2f}")
            capped = self._cap_refusal(conn, tier=tier, asset=asset, loop=loop, now=now, live=False)
            if capped is not None:
                return Decision(False, capped)
            over = self._global(conn, usd, now)
            if over is not None:
                return Decision(False, f"breaker tripped: {over}")
            conn.execute("UPDATE reservations SET consumed_at = ? WHERE id = ?", (now, reservation))
            conn.execute("INSERT INTO calls (reservation, tool, usd, at) VALUES (?, ?, ?, ?)",
                         (reservation, tool, usd, now))
            return Decision(True, f"reservation {reservation}: ${usd:.2f}")

    def record_result(self, input_hash: str, path: str) -> None:
        """Remember where a paid result was saved, so the same input is never paid for twice."""
        _check_digest(input_hash)
        path = cast("str", _check_text(path, "path"))
        with self._transaction() as conn:
            conn.execute("INSERT INTO results (input_hash, path, at) VALUES (?, ?, ?) ON CONFLICT (input_hash) "
                         "DO UPDATE SET path = excluded.path, at = excluded.at", (input_hash, path, self.clock()))

    def status(self) -> dict[str, Any]:
        """
        Spend so far and the breaker.

        :returns: ``{"day_usd", "month_usd", "caps", "breaker": {"tripped", "reason", "at"},
            "live": [reservations waiting for their call]}``.
        """
        now = self.clock()
        with self._transaction() as conn:
            day, month = self._spent(conn, now)
            row = conn.execute("SELECT tripped, reason, at FROM breaker WHERE id = 1").fetchone()
            live = conn.execute("SELECT id, tool, tier, asset, part, loop, est_usd, expires_at FROM reservations "
                                "WHERE consumed_at IS NULL AND expires_at > ? ORDER BY id", (now,)).fetchall()
        breaker = ({"tripped": bool(row[0]), "reason": row[1], "at": _local_iso(row[2])} if row is not None
                   else {"tripped": False, "reason": "", "at": None})
        return {"day_usd": round(day, 6), "month_usd": round(month, 6), "caps": dict(self._caps()), "breaker": breaker,
                "live": [{"reservation": r[0], "tool": r[1], "tier": r[2], "asset": r[3], "part": r[4], "loop": r[5],
                          "est_usd": r[6], "expires_at": _local_iso(r[7])} for r in live]}

    def history(self, limit: int = 50) -> list[dict[str, Any]]:
        """The latest calls and breaker events, newest first."""
        with self._transaction() as conn:
            calls = conn.execute("SELECT c.at, c.tool, c.usd, r.tier, r.asset, r.part, r.loop FROM calls c "
                                 "JOIN reservations r ON r.id = c.reservation ORDER BY c.at DESC LIMIT ?",
                                 (limit,)).fetchall()
            events = conn.execute("SELECT at, kind, detail FROM events ORDER BY at DESC LIMIT ?", (limit,)).fetchall()
        rows = [{"at": r[0], "kind": "call", "tool": r[1], "usd": r[2], "tier": r[3], "asset": r[4], "part": r[5],
                 "loop": r[6]} for r in calls]
        rows += [{"at": r[0], "kind": r[1], "detail": r[2]} for r in events]
        rows.sort(key=lambda row: float(row["at"]), reverse=True)
        return [{**row, "at": _local_iso(float(row["at"]))} for row in rows[:limit]]

    def unlock(self, reason: str) -> None:
        """
        Reset a tripped breaker. Only Brandon calls this, from ``spend.py unlock`` in his terminal.

        :raises PermissionError: Not run from a terminal (the agent's shell has none).
        """
        reason = cast("str", _check_text(reason, "reason"))
        if not from_terminal():
            raise PermissionError("unlocking the spend breaker needs a terminal: Brandon runs it in his own shell")
        now = self.clock()
        with self._transaction() as conn:
            conn.execute("INSERT INTO breaker (id, tripped, reason, at) VALUES (1, 0, ?, ?) ON CONFLICT (id) "
                         "DO UPDATE SET tripped = 0, reason = excluded.reason, at = excluded.at", (reason, now))
            conn.execute("INSERT INTO events (kind, detail, at) VALUES ('unlock', ?, ?)", (reason, now))
