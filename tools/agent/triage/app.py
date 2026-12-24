# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
BlenderAgent's triage app: one localhost page for labelling assets by their sheets, writing
explicit labels to the label store (``agent_labels``) that Blender, the MCP server and the critic
share.

Start it with ``python app.py [--port 9892]``: it listens on 127.0.0.1 only, prints
``AGENT_TRIAGE_READY {"host", "port", "url"}`` once listening, and answers only requests that
name 127.0.0.1 or localhost (so another site cannot reach it by DNS rebinding); a POST must be
``application/json`` (so a cross-site form cannot label).

- ``GET /``: the page (``static/index.html``).
- ``GET /api/queue?limit=30``: the next items, most urgent reason first (``QUEUE_REASONS``).
  Each request first queues what the store's rows call for (:func:`refresh`): ``bootstrap``
  assets until :data:`BOOTSTRAP` are labelled, ``borderline`` gate values, and the ``audit``
  draw. ``manual_review`` and ``cap_hit`` come from the spend gate.
- ``POST /api/label {"asset_id", "verdict": 1|2|3, "tags"?, "note"?}``: an explicit label
  (1 Accept, 2 Needs Polish, 3 Reject; tags from ``SPTMF``); the asset's open items are done.
- ``GET /sheet/{id}``: a recorded sheet (``agent_labels.add_sheet``), served only when its file
  is under the store's ``sheets`` folder; anything else is a 404.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import socket
import sqlite3
import sys
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, ClassVar

HERE = Path(__file__).resolve().parent
MODULES = HERE.parents[2] / "scripts" / "modules"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if (MODULES / "agent_labels").is_dir() and str(MODULES) not in sys.path:  # in the source tree
    sys.path.append(str(MODULES))

import agent_labels  # beside this file once installed, else scripts/modules
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr
from starlette.middleware.trustedhost import TrustedHostMiddleware

__all__ = ("AUDIT", "BOOTSTRAP", "BORDERLINE", "HOST", "PORT", "READY", "RESERVED_PORTS", "audit_draw", "check_port",
           "create_app", "main", "refresh")

HOST = "127.0.0.1"
#: The triage app's port: a private one, not the bridges' 9876 and 9877 or Zen's 8558 and 8559.
PORT = 9892
#: Ports it never binds.
RESERVED_PORTS = frozenset({8558, 8559, 9876, 9877})
READY = "AGENT_TRIAGE_READY"
#: Explicitly labelled assets after which no more ``bootstrap`` items are queued.
BOOTSTRAP = 80
#: A gate value this close to its threshold (a fraction of the threshold) is ``borderline``.
BORDERLINE = 0.10
#: The share of auto-accepted assets the ``audit`` draw picks.
AUDIT = 0.05
#: Hotkeys 1, 2 and 3.
VERDICTS = {1: "ACCEPT", 2: "POLISH", 3: "REJECT"}
_EXPLICIT = ("triage", "panel")
_SHEET_ID = re.compile(r"[0-9]{1,18}")
_SHEET_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
#: SQL true for a sheets row that is a picture (a ``panels`` row is a listing for the taste critic).
_PICTURE = "(" + " OR ".join(f"lower(path) LIKE '%{suffix}'" for suffix in sorted(_SHEET_SUFFIXES)) + ")"
_HEADERS = {
    "Content-Security-Policy": ("default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; "
                                "script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; "
                                "form-action 'none'; frame-ancestors 'none'"),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class Label(BaseModel):
    """``POST /api/label``'s body."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    asset_id: StrictStr = Field(min_length=1, max_length=64)
    verdict: StrictInt = Field(ge=1, le=3)
    tags: StrictStr = Field(default="", max_length=5)
    note: StrictStr = Field(default="", max_length=2000)


def check_port(port: object) -> int:
    """``port`` if the app may listen on it (0 picks a free one), else a ValueError naming it."""
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError(f"port must be a whole number from 0 to 65535, not {port!r}")
    if port in RESERVED_PORTS:
        raise ValueError(f"port {port} is reserved (the Blender bridges' 9876 and 9877, Zen's 8558 and 8559); "
                         f"the triage app's own is {PORT}")
    return port


def audit_draw(asset: str, day: str) -> bool:
    """
    Whether the seeded draw of ``day`` picks ``asset`` for audit: each auto-accepted asset is
    drawn once, with the day it was accepted (``YYYY-MM-DD``) as the seed, at :data:`AUDIT`.
    """
    digest = hashlib.sha256(f"{day}:{asset}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < AUDIT


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _unqueued(conn: sqlite3.Connection, asset: str) -> bool:
    """An asset with no open queue item: each asset waits once, for its most urgent reason."""
    return conn.execute("SELECT 1 FROM queue WHERE asset_id = ? AND done_at IS NULL", (asset,)).fetchone() is None


def refresh(conn: sqlite3.Connection) -> None:
    """
    Queue what the store's rows call for, once each, and only for assets not already waiting:

    - ``bootstrap``: assets with a picture sheet and no explicit label, oldest first, until
      :data:`BOOTSTRAP` assets are labelled (labelled and waiting together);
    - ``borderline``: assets with a gate value within :data:`BORDERLINE` of its non-zero threshold
      (a check passed at zero, such as no open edges, is clean) that no explicit label or
      borderline item has followed;
    - ``audit``: auto-accepted assets (an implicit Accept and no explicit label) that the
      :func:`audit_draw` of their acceptance day picks, never queued for audit before.
    """
    explicit = ", ".join(f"'{source}'" for source in _EXPLICIT)
    _ = conn.execute("BEGIN IMMEDIATE")
    try:
        labelled = int(conn.execute(f"SELECT count(DISTINCT asset_id) FROM labels WHERE source IN ({explicit})"
                                    ).fetchone()[0])
        waiting = int(conn.execute("SELECT count(*) FROM queue WHERE reason = 'bootstrap' AND done_at IS NULL"
                                   ).fetchone()[0])
        room = BOOTSTRAP - labelled - waiting
        if room > 0:
            fresh = conn.execute(
                "SELECT a.asset_id FROM assets a WHERE EXISTS (SELECT 1 FROM sheets s WHERE s.asset_id = a.asset_id "
                f"AND {_PICTURE}) "
                f"AND NOT EXISTS (SELECT 1 FROM labels l WHERE l.asset_id = a.asset_id AND l.source IN ({explicit})) "
                "AND NOT EXISTS (SELECT 1 FROM queue q WHERE q.asset_id = a.asset_id AND q.done_at IS NULL) "
                "ORDER BY a.created_at, a.asset_id LIMIT ?", (room,)).fetchall()
            for row in fresh:
                _ = agent_labels.enqueue(conn, str(row[0]), "bootstrap")
        near = conn.execute(
            "SELECT DISTINCT g.asset_id FROM gate_results g WHERE g.value IS NOT NULL AND g.threshold IS NOT NULL "
            "AND g.threshold != 0 AND abs(g.value - g.threshold) <= ? * abs(g.threshold) "
            "AND NOT EXISTS (SELECT 1 FROM queue q WHERE q.asset_id = g.asset_id AND q.reason = 'borderline' "
            "AND q.created_at >= g.created_at) "
            f"AND NOT EXISTS (SELECT 1 FROM labels l WHERE l.asset_id = g.asset_id AND l.source IN ({explicit}) "
            "AND l.created_at >= g.created_at) ORDER BY g.asset_id", (BORDERLINE,)).fetchall()
        for row in near:
            if _unqueued(conn, str(row[0])):
                _ = agent_labels.enqueue(conn, str(row[0]), "borderline")
        accepted = conn.execute(
            "SELECT l.asset_id, min(l.created_at) FROM labels l WHERE l.source = 'implicit' AND l.verdict = 'ACCEPT' "
            f"AND NOT EXISTS (SELECT 1 FROM labels e WHERE e.asset_id = l.asset_id AND e.source IN ({explicit})) "
            "AND NOT EXISTS (SELECT 1 FROM queue q WHERE q.asset_id = l.asset_id AND q.reason = 'audit') "
            "GROUP BY l.asset_id ORDER BY l.asset_id").fetchall()
        for row in accepted:
            asset, first = str(row[0]), str(row[1])
            if audit_draw(asset, first[:10]) and _unqueued(conn, asset):
                _ = agent_labels.enqueue(conn, asset, "audit")
        _ = conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            _ = conn.execute("ROLLBACK")
        raise


def _item(conn: sqlite3.Connection, item: dict[str, Any]) -> dict[str, Any]:
    """A queue item with its asset's name, tier and kind, and the sheet to show (its newest picture)."""
    asset = conn.execute("SELECT name, tier, kind FROM assets WHERE asset_id = ?", (item["asset_id"],)).fetchone()
    sheet = item["sheet_id"]
    if sheet is None:
        latest = conn.execute(f"SELECT max(id) FROM sheets WHERE asset_id = ? AND {_PICTURE}",
                              (item["asset_id"],)).fetchone()
        sheet = latest[0] if latest is not None else None
    return {"id": item["id"], "asset_id": item["asset_id"], "reason": item["reason"], "created_at": item["created_at"],
            "name": None if asset is None else asset["name"], "tier": None if asset is None else asset["tier"],
            "kind": None if asset is None else asset["kind"], "sheet_id": sheet,
            "sheet_url": None if sheet is None else f"/sheet/{sheet}"}


def _local_midnight() -> str:
    """The start of the local day, as the store's UTC timestamps write it."""
    start = datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
    return start.astimezone(UTC).isoformat(timespec="seconds")


def create_app() -> FastAPI:
    """The app; every request opens the label store :func:`agent_labels.labels_dir` names then."""
    app = FastAPI(title="BlenderAgent triage", docs_url=None, redoc_url=None, openapi_url=None)
    page = HERE / "static" / "index.html"

    @app.middleware("http")
    async def guard(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        kind = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
        if request.method == "POST" and kind != "application/json":
            response: Response = JSONResponse({"detail": "requests must be application/json"}, status_code=415)
        else:
            response = await call_next(request)
        response.headers.update(_HEADERS)
        return response

    # Outermost: a request naming any other host never reaches the routes.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(page.read_text(encoding="utf-8"))

    @app.get("/api/queue")
    def queue(limit: Annotated[int, Query(ge=1, le=200)] = 30) -> dict[str, Any]:
        conn = agent_labels.connect()
        try:
            refresh(conn)
            items = [_item(conn, item) for item in agent_labels.next_items(conn, limit)]
            explicit = ", ".join(f"'{source}'" for source in _EXPLICIT)
            labelled = int(conn.execute(f"SELECT count(DISTINCT asset_id) FROM labels WHERE source IN ({explicit})"
                                        ).fetchone()[0])
            today = int(conn.execute(f"SELECT count(*) FROM labels WHERE source IN ({explicit}) AND created_at >= ?",
                                     (_local_midnight(),)).fetchone()[0])
        finally:
            conn.close()
        return {"items": items, "labelled": labelled, "bootstrap": BOOTSTRAP, "today": {"labelled": today}}

    @app.post("/api/label")
    def label(body: Label) -> dict[str, Any]:
        conn = agent_labels.connect()
        try:
            _ = conn.execute("BEGIN IMMEDIATE")
            try:
                if conn.execute("SELECT 1 FROM assets WHERE asset_id = ?", (body.asset_id,)).fetchone() is None:
                    raise HTTPException(404, f"no asset {body.asset_id!r} in the label store")
                try:
                    made = agent_labels.add_label(conn, body.asset_id, VERDICTS[body.verdict], tags=body.tags,
                                                  note=body.note, source="triage")
                except ValueError as error:
                    raise HTTPException(400, str(error)) from None
                done = conn.execute("UPDATE queue SET done_at = ? WHERE asset_id = ? AND done_at IS NULL",
                                    (_now(), body.asset_id)).rowcount
                tags = str(conn.execute("SELECT tags FROM labels WHERE id = ?", (made,)).fetchone()[0])
                _ = conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    _ = conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()
        return {"label_id": made, "asset_id": body.asset_id, "verdict": VERDICTS[body.verdict], "tags": tags,
                "done": done}

    @app.get("/sheet/{sheet_id}")
    def sheet(sheet_id: str) -> FileResponse:
        missing = HTTPException(404, "no such sheet")
        if _SHEET_ID.fullmatch(sheet_id) is None:
            raise missing
        conn = agent_labels.connect()
        try:
            row = conn.execute("SELECT path FROM sheets WHERE id = ?", (int(sheet_id),)).fetchone()
            root = (agent_labels.labels_dir() / "sheets").resolve()
        finally:
            conn.close()
        if row is None:
            raise missing
        try:
            target = Path(str(row[0])).resolve(strict=True)
        except OSError:
            raise missing from None
        # Only a file under the sheets folder once every link is followed, and only a picture.
        if not target.is_relative_to(root) or not target.is_file() or target.suffix.lower() not in _SHEET_SUFFIXES:
            raise missing
        return FileResponse(target)

    return app


def main(argv: list[str] | None = None) -> int:
    """Listen on 127.0.0.1 (``--port``, default :data:`PORT`; 0 picks a free one) until stopped."""
    parser = argparse.ArgumentParser(description="BlenderAgent's triage app (127.0.0.1 only).")
    _ = parser.add_argument("--port", type=int, default=PORT, help=f"default {PORT}; 0 picks a free port")
    args = parser.parse_args(argv)
    try:
        port = check_port(args.port)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((HOST, port))
        listener.listen(64)
    except OSError as error:
        listener.close()
        print(f"cannot listen on {HOST}:{port}: {error}", file=sys.stderr)
        return 1
    bound = int(listener.getsockname()[1])
    print(f"{READY} {json.dumps({'host': HOST, 'port': bound, 'url': f'http://{HOST}:{bound}/'})}", flush=True)
    uvicorn.Server(uvicorn.Config(create_app(), log_level="warning")).run(sockets=[listener])
    return 0


if __name__ == "__main__":
    sys.exit(main())
