# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The style bible: DINOv2 embeddings (``models.dino``) of gold-standard renders, 15 to 30 of them,
that the ``dino`` model measures an asset's panels against. A bible is
``labels_dir()/bible/<name>.npz``: the embeddings with each one's pass, view and source file, and
the DINOv2 revision that made them (a bible from another revision is refused: add its renders
again). Only CLAY and SILHOUETTE panels are embedded.

    bible.py add <name> <sheet>...   a sheet: a folder holding panels.json, or a panels.json
    bible.py show <name>

``panels.json`` is what ``agent_encoder_scores`` writes: ``{"panels": [{"path", "view", "pass"}]}``
(a relative path is read against the sheet's folder). Run with the critic venv.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

HERE = Path(__file__).resolve().parent
MODULES = HERE.parents[2] / "scripts" / "modules"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if (MODULES / "agent_labels").is_dir() and str(MODULES) not in sys.path:  # in the source tree
    sys.path.append(str(MODULES))

from agent_labels import gpu  # beside this file once installed, else scripts/modules
from models import dino, gold  # beside this file
from models.gold import DEFAULT, Bible, path

__all__ = ("DEFAULT", "GOLD_RANGE", "Bible", "add", "load", "main", "panels_of", "path")

#: How many gold renders a bible should hold (the spec's 15-30); fewer still works.
GOLD_RANGE = (15, 30)
_GPU_WAIT = 540.0


def load(name: str) -> Bible:
    """
    The bible ``name`` (``models.gold``), made by the pinned DINOv2.

    :raises ValueError: For a bad name, a missing bible, or one made by another DINOv2 revision.
    """
    return gold.load(name, gold.pinned(dino.MODEL))


def panels_of(sheet: Path) -> list[dict[str, str]]:
    """
    The panels a sheet lists (module notes).

    :raises ValueError: When it has no readable ``panels.json``.
    """
    listing = sheet / "panels.json" if sheet.is_dir() else sheet
    try:
        held = cast(object, json.loads(listing.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read the sheet {listing}: {error}") from None
    panels = cast(dict[str, object], held).get("panels") if isinstance(held, dict) else None
    if not isinstance(panels, list):
        # The file's content is wrong, not an argument's type.
        raise ValueError(f"{listing} lists no panels")  # noqa: TRY004
    found: list[dict[str, str]] = []
    for panel in cast(list[object], panels):
        if not isinstance(panel, dict) or not all(isinstance(cast(dict[str, object], panel).get(key), str)
                                                  for key in ("path", "view", "pass")):
            raise ValueError(f"{listing}: every panel needs a path, a view and a pass")
        entry = cast(dict[str, str], panel)
        found.append({"path": str(listing.parent / entry["path"]), "view": entry["view"], "pass": entry["pass"]})
    return found


def add(name: str, panels: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """
    Embed the CLAY and SILHOUETTE ``panels`` into the bible ``name`` (made if new), holding the
    GPU while DINOv2 runs.

    :returns: ``{"name", "path", "added", "renders", "note"}``: ``note`` says when the bible holds
        fewer or more than ``GOLD_RANGE`` renders.
    :raises ValueError: For a bad name, no CLAY or SILHOUETTE panel, an image it cannot read, or an
        existing bible made by another DINOv2 revision.
    """
    where = path(name)
    chosen = [dict(panel) for panel in panels if panel.get("pass") in dino.PASSES]
    if not chosen:
        raise ValueError(f"no {' or '.join(dino.PASSES)} panel to add")
    before = load(name) if where.is_file() else None
    with gpu.lock("critic", timeout=_GPU_WAIT):
        dino.load()
        try:
            vectors = dino.embed([panel["path"] for panel in chosen])
        finally:
            dino.unload()
    added = Bible(name, vectors, np.array([panel["pass"] for panel in chosen]),
                  np.array([panel["view"] for panel in chosen]),
                  np.array([str(Path(panel["path"]).resolve()) for panel in chosen]))
    if before is not None:
        added = Bible(name, np.concatenate([before.embeddings, added.embeddings]),
                      np.concatenate([before.passes, added.passes]), np.concatenate([before.views, added.views]),
                      np.concatenate([before.sources, added.sources]))
    where = gold.save(added, gold.pinned(dino.MODEL))
    total = len(added.embeddings)
    low, high = GOLD_RANGE
    note = "" if low <= total <= high else f"a bible should hold {low} to {high} gold renders; this one holds {total}"
    return {"name": name, "path": str(where), "added": len(chosen), "renders": total, "note": note}


def main(argv: Sequence[str] | None = None) -> int:
    """``add`` or ``show`` (module notes); prints JSON, returns the exit code."""
    parser = argparse.ArgumentParser(description="BlenderAgent's style bible (DINOv2 gold renders).")
    commands = parser.add_subparsers(dest="command", required=True)
    adding = commands.add_parser("add")
    _ = adding.add_argument("name")
    _ = adding.add_argument("sheets", nargs="+", type=Path)
    showing = commands.add_parser("show")
    _ = showing.add_argument("name")
    args = parser.parse_args(argv)
    try:
        if args.command == "add":
            panels = [panel for sheet in cast(list[Path], args.sheets) for panel in panels_of(sheet)]
            print(json.dumps(add(cast(str, args.name), panels)))
        else:
            held = load(cast(str, args.name))
            counts: dict[str, int] = {}
            for pass_, view in zip(held.passes.tolist(), held.views.tolist(), strict=True):
                counts[f"{pass_} {view}"] = counts.get(f"{pass_} {view}", 0) + 1
            print(json.dumps({"name": held.name, "renders": len(held.embeddings), "by_pass_view": counts}))
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
