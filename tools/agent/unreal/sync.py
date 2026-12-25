# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Take what Blender sent (``agent.export.sync.send``) into a level without opening the editor: ``take`` runs the sync
folder's own script in Unreal Editor, headless, on the level named, and saves it. For a build machine, or for trying a
sync out; somebody working in the editor runs the script there (``sync.send``'s ``command``), with ``watch`` once.

Blender-free: it runs from any Python 3.11+. The editor runs as ``ue.run_script`` runs it, with a renderer (offscreen),
as materials compile only with one, holding the GPU (``agent_labels.gpu.lock("unreal")``) meanwhile.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, cast

HERE = Path(__file__).resolve().parent
for _folder in (HERE, HERE.parents[2] / "scripts" / "modules"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import gym
import roundtrip
import ue
from agent_labels import gpu

__all__ = ("take",)


def take(folder: str | Path, level: str, *, project: str | Path | None = None, overwrite: bool = False) -> dict[str, Any]:
    """
    Bring ``level`` up to date with the sync ``folder`` and save it.

    :param level: The level's package, ``/Game/Maps/Harbour``; it must exist.
    :param project: The Unreal project's folder; None: ``roundtrip.DEFAULT_PROJECT``.
    :param overwrite: Put back as in Blender what was changed, added to or deleted in Unreal.
    :return: What the script reports (``agent.export.sync.status``'s ``unreal``), with ``passed`` (no problems, and the
        editor ended well), ``log`` and the log's first ``errors``.
    :raises ValueError: For a folder without a sync in it, or a level that is not a package path.
    :raises RuntimeError: If the engine's own Zen server is not running.
    """
    where = Path(folder).expanduser().resolve()
    state = where / "sync.json"
    if not state.is_file():
        raise ValueError(f"{where} holds no sync: send a scene there from Blender first")
    if not level.startswith("/Game/") or level.endswith("/") or "." in level:
        raise ValueError(f"level must be a level's package, like /Game/Maps/Harbour, not {level!r}")
    script = where / f"sync_{json.loads(state.read_text(encoding='utf-8'))['name']}.py"
    answer = where / "unreal.json"
    answer.unlink(missing_ok=True)  # so that what is there afterwards is this run's
    words = " ".join(["save", *(["overwrite"] if overwrite else [])])
    with gpu.lock("unreal"):
        gym._unload_critic()  # pyright: ignore[reportPrivateUsage]  (the same courtesy to the critic's worker)
        project_file = ue.make_project(Path(project or roundtrip.DEFAULT_PROJECT).expanduser())
        run = ue.run_script(project_file, script, args={"level": level, "words": words}, render=True, cvars=gym.CVARS)
    said = cast("dict[str, Any]", json.loads(answer.read_text(encoding="utf-8"))) if answer.is_file() else {}
    return {**said, "passed": run.returncode == 0 and bool(said) and not said["problems"], "log": str(run.log),
            "errors": run.errors[:20]}
