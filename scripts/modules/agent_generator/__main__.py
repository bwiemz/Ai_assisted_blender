# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The picture-to-3D generator from a terminal: ``python3 <this folder> setup|status|remove``.

``setup`` shows what it will download and the licences, asks, and then shows how far it is; with
``--views`` it also gets the model for several pictures of one object. ``remove`` deletes the
program and its models (never the generated models).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import cast

if __package__ in (None, ""):  # run as a folder: make it the package it is
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from agent_generator import jobs, places, setup


def _setup(kinds: Sequence[str]) -> int:
    ready = setup.check(kinds)
    if ready is None:
        print("The generator is set up.")
        return 0
    size = setup.needed(kinds)
    print(f"The picture-to-3D generator goes to {places.home()}: about {size['download'] / 1e9:.1f} GB to download, "
          f"{size['disk'] / 1e9:.1f} GB on the disk.\n\nIts parts and their licences:")
    print("- ComfyUI, the program that runs the models: GPL-3.0 (https://github.com/Comfy-Org/ComfyUI)")
    for licence in setup.licences(kinds):
        for what in licence["covers"]:
            print(f"- {what}: {licence['title']} ({licence['url']})")
        if licence.get("note"):
            print(f"  {licence['note']}")
    try:
        agreed = input("\nDo you agree to these licences, and shall it be downloaded? [y/N] ").strip().lower()
    except EOFError:
        agreed = ""
    if agreed not in ("y", "yes"):
        print("Nothing was downloaded.")
        return 1
    state = setup.start(kinds, accept_licences=True)
    try:
        while state["state"] not in jobs.ENDED:
            print(f"\r{state['progress']:4.0%}  {state['message']}".ljust(78), end="", flush=True)
            time.sleep(0.5)
            state = cast("dict[str, object]", setup.state())
    except KeyboardInterrupt:
        state = jobs.cancel(places.home() / "setup")
    print(f"\r{state['message']}{': ' + str(state['error']) if state.get('error') else ''}".ljust(78))
    if state["state"] == "CANCELLED":
        print("Run it again to go on where it was.")
    return 0 if state["state"] == "DONE" else 1


def _remove() -> int:
    if not places.home().is_dir():
        print("There is nothing to remove.")
        return 0
    running = setup.state()
    if running is not None and running["state"] not in jobs.ENDED:
        print("A setup is running: stop it first.")
        return 1
    try:
        agreed = input(f"Delete {places.home()}, the program and its models? [y/N] ").strip().lower()
    except EOFError:
        agreed = ""
    if agreed not in ("y", "yes"):
        return 1
    shutil.rmtree(places.home())
    print("Removed.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent_generator", description="BlenderAgent's picture-to-3D generator.")
    _ = parser.add_argument("action", choices=("setup", "status", "remove"))
    _ = parser.add_argument("--views", action="store_true", help="also for several pictures of one object")
    given = parser.parse_args(argv)
    kinds = ("single", "views") if cast(bool, given.views) else ("single",)
    if given.action == "setup":
        return _setup(kinds)
    if given.action == "remove":
        return _remove()
    missing = setup.check(kinds)
    print(missing[0].upper() + missing[1:] if missing else "The generator is set up.")
    for state in jobs.recent(10):
        print(f"{state['id']}  {state['state']:<9} {state['options'].get('name', '')}  {state.get('error', '')}")
    return 0 if missing is None else 1


if __name__ == "__main__":
    sys.exit(main())
