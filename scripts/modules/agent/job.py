# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Long jobs (the ``agent_job_*`` MCP tools): report progress from a job, save what it made, and
load that into the live file.

A job is code run in a background Blender started by the MCP server, with ``AGENT_JOB_ID`` and
``AGENT_JOB_DIR`` (its folder) in the environment. ``progress`` and ``save`` tell the server
through lines printed to stdout; outside a job ``progress`` does nothing and ``save`` needs a
path. ``load`` is for the live session: it appends the objects of a saved file.
"""

from __future__ import annotations

__all__ = (
    "OUTPUT_PREFIX",
    "PROGRESS_PREFIX",
    "load",
    "progress",
    "save",
)

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import bpy

from .schema import suggest

#: Lines the MCP server reads from a job's output; keep in step with its ``tools_helpers/jobs.py``.
PROGRESS_PREFIX = "__AGENT_JOB_PROGRESS__ "
OUTPUT_PREFIX = "__AGENT_JOB_OUTPUT__ "


def _job_folder() -> Path | None:
    """The folder of the job this Blender runs; None outside a job."""
    folder = os.environ.get("AGENT_JOB_DIR")
    return Path(folder) if os.environ.get("AGENT_JOB_ID") and folder else None


def progress(fraction: float, message: str = "") -> None:
    """
    Report how far the job is, shown by ``agent_job_status``.

    :param fraction: From 0 (started) to 1 (done).
    :param message: What it is doing now, such as ``"baking 3 of 8"``.
    :raises ValueError: ``fraction`` is outside 0 to 1 (or NaN), in a job or not.
    """
    fraction = float(fraction)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be from 0 to 1, not {fraction}")
    if _job_folder() is not None:
        print(PROGRESS_PREFIX + json.dumps({"fraction": fraction, "message": str(message)}), flush=True)


def _resolve(item: object) -> bpy.types.Object:
    if isinstance(item, bpy.types.Object):
        return item
    if isinstance(item, str):
        obj = bpy.data.objects.get(item)
        if obj is None:
            raise ValueError(f"no object {item!r}{suggest(item, bpy.data.objects.keys())}")
        return obj
    raise TypeError(f"expected an object or an object name, not {type(item).__name__}")


def save(objects: Iterable[bpy.types.Object | str], filepath: str | None = None) -> str:
    """
    Write objects, with everything they use (meshes, materials, images, armatures), to a .blend
    file; paths to external files are written absolute.

    In a job, the file is one of the job's outputs (``agent_job_result`` lists it); without
    ``filepath`` it is ``out_<n>.blend`` in the job's folder.

    :param objects: Objects or object names.
    :param filepath: Where to write; required outside a job.
    :return: The path written.
    :raises ValueError: No objects, an unknown name, or no ``filepath`` outside a job.
    """
    resolved: set[bpy.types.ID] = {_resolve(item) for item in objects}
    if not resolved:
        raise ValueError("no objects to save")
    folder = _job_folder()
    if filepath is not None:
        path = Path(filepath).expanduser().absolute()
    elif folder is not None:
        n = 1
        while (folder / f"out_{n}.blend").exists():
            n += 1
        path = folder / f"out_{n}.blend"
    else:
        raise ValueError("outside a job, save needs a filepath")
    bpy.data.libraries.write(str(path), resolved, path_remap="ABSOLUTE")
    if folder is not None:
        print(OUTPUT_PREFIX + str(path), flush=True)
    return str(path)


def load(filepath: str, *, replace: bool = False) -> list[str]:
    """
    Append the objects of a file (a job's output) into the active collection.

    :param filepath: A .blend file, such as one ``save`` wrote.
    :param replace: Remove objects of the same names first (and their data, when nothing else
        uses it), so the loaded ones keep their names. Materials and other data they use are
        appended alongside what exists, with a numbered name where one is taken.
    :return: The names of the objects added, as they are named in this file.
    """
    path = str(Path(filepath).expanduser().absolute())
    if not Path(path).is_file():
        raise ValueError(f"{filepath!r} is not a file")
    libraries: Any = bpy.data.libraries  # The type stubs give `load` no context-manager type.
    with libraries.load(path) as (data_from, _data_to):
        names: list[str] = list(data_from.objects)
    if replace:
        for name in names:
            old = bpy.data.objects.get(name)
            if old is None or old.library is not None:
                continue
            data = old.data
            bpy.data.objects.remove(old)
            if data is not None and data.users == 0 and data.library is None:
                bpy.data.batch_remove([data])
    with libraries.load(path) as (_data_from, data_to):
        data_to.objects = names
    collection = bpy.context.collection
    added: list[str] = []
    loaded = cast("list[bpy.types.Object | None]", data_to.objects)  # Names in, objects out.
    for obj in loaded:
        if obj is None:
            continue
        if obj.name not in collection.objects:
            collection.objects.link(obj)
        added.append(obj.name)
    return added
