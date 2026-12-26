# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Download Godot as the Play Your Scene panel does, for the tests that play in it. Run by ``ci.py godot``::

    blender --background --python tools/agent/get_godot.py -- <file to write its path to>
"""

import subprocess
import sys
from pathlib import Path

from agent.play import godot


def main(told: str) -> None:
    getting = godot.start_getting(agreed=True)
    getting.wait(900.0)
    if getting.running or getting.error:
        raise SystemExit(f"Godot could not be downloaded: {getting.error or 'it took too long'}")
    about = godot.offered()
    assert about is not None
    program = godot.home() / godot.VERSION / about.program
    done = subprocess.run([str(program), "--version"], capture_output=True, text=True, timeout=120.0, check=False)
    print(f"{program}: {done.returncode} {done.stdout.strip()} {done.stderr.strip()}")
    if done.returncode:
        raise SystemExit("Godot does not start")
    _ = Path(told).write_text(str(program), encoding="utf-8")


main(sys.argv[-1])
