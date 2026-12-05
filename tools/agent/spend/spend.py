#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The spend ledger's command line, for Brandon's own terminal::

    python3 ~/BlenderAgent/install/spend/spend.py status
    python3 ~/BlenderAgent/install/spend/spend.py history [--limit 50]
    python3 ~/BlenderAgent/install/spend/spend.py unlock --reason "checked the day's calls"

and, from the source tree, to install or update the gate's files::

    python3 tools/agent/spend/spend.py install

``unlock`` needs a terminal, and ``install`` needs one to replace files already installed (the
first install, from ``tools/agent/install.sh``, does not): the agent's shell has none. Both
checks live in the functions themselves (:meth:`ledger.Ledger.unlock`, :func:`install`), not
only in this command line, and there is no flag around them.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

import ledger  # pyright: ignore[reportImplicitRelativeImport] (run beside ledger.py)

__all__ = ("FILES", "install", "main")

HERE = Path(__file__).resolve().parent
#: The gate's files, copied by :func:`install` (with the agent_labels package).
FILES = ("ledger.py", "hook.py", "guard.py", "spend.py", "policy.json", "prices.json")


def _destination() -> Path:
    root = Path(os.environ.get("BLENDER_AGENT_ROOT") or Path.home() / "BlenderAgent").expanduser()
    return root / "install" / "spend"


def install() -> Path:
    """
    Copy the gate's files and the ``agent_labels`` package into ``~/BlenderAgent/install/spend``,
    and create the ledger when it is missing (nothing else creates one).

    The first install needs no terminal; replacing an installation already there does.

    :raises RuntimeError: Run from the installed copy, or replacing files without a terminal.
    """
    dest = _destination()
    if HERE == dest.resolve():
        raise RuntimeError("run install from the source tree (tools/agent/spend/spend.py), not the installed copy")
    if (dest / "hook.py").exists() and not ledger.from_terminal():
        raise RuntimeError(f"the spend gate is already installed in {dest}; Brandon updates it from his own "
                           f"terminal: python3 {HERE / 'spend.py'} install")
    dest.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copy2(HERE / name, dest / name)
    labels = HERE.parents[2] / "scripts" / "modules" / "agent_labels"
    shutil.copytree(labels, dest / "agent_labels", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    _ = ledger.Ledger(create=True)
    return dest


def main(argv: Sequence[str] | None = None) -> int:
    """The command line; returns the exit code."""
    parser = argparse.ArgumentParser(prog="spend.py", description="BlenderAgent's paid-generation ledger")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="spend today and this month, the caps, the breaker, live reservations")
    history = commands.add_parser("history", help="the latest calls and breaker events")
    history.add_argument("--limit", type=int, default=50)
    unlock = commands.add_parser("unlock", help="reset a tripped breaker (needs a terminal)")
    unlock.add_argument("--reason", default="unlocked from the command line")
    commands.add_parser("install", help="install or update the gate's files (updating needs a terminal)")
    args = parser.parse_args(argv)

    if args.command == "install":
        try:
            print(f"installed the spend gate in {install()}")
        except RuntimeError as error:
            print(error, file=sys.stderr)
            return 2
        return 0
    book = ledger.Ledger()
    try:
        if args.command == "status":
            print(json.dumps(book.status(), indent=2))
        elif args.command == "history":
            for row in book.history(args.limit):
                print(json.dumps(row))
        else:
            book.unlock(args.reason)
            print("breaker reset")
    except (PermissionError, FileNotFoundError, sqlite3.DatabaseError) as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
