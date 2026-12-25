# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Run tool-code via ``blender --background``.
"""

__all__ = (
    "ERROR_PREFIX",
    "RESULT_PREFIX",
    "error_text",
    "run_blender_cli",
    "runner_script",
    "synced_blend_for_cli",
)

import contextlib
import json
import logging
import os
import subprocess
from collections.abc import Generator
from typing import cast

from blmcp.tools_helpers.connection import send_code
from blmcp.tools_helpers.environment import blender_path

_log = logging.getLogger(__name__)

RESULT_PREFIX = "__BLMCP_RESULT__"
ERROR_PREFIX = "__BLMCP_ERROR__"
_CLI_TIMEOUT = 120.0
_MAX_NUMBERED_PATHS = 10000


def error_text(payload: object) -> str:
    """
    The text of an ``ERROR_PREFIX`` line's JSON: a string (this module's runner), or an object
    with ``message`` and ``traceback`` (``agent.script.main`` in a script Blender ran).
    """
    if isinstance(payload, dict):
        fields = cast("dict[str, object]", payload)
        message = str(fields.get("message", ""))
        trace = str(fields.get("traceback", "")).strip()
        return f"{message}\n{trace}" if trace else message
    return str(payload)


def _get_blender_path() -> str:
    return blender_path()


def runner_script(source: str, *, filename: str = "<agent>", empty_file: bool = False) -> str:
    """
    The ``--python-expr`` script that runs code and prints its ``result`` after
    ``RESULT_PREFIX`` (or the error after ``ERROR_PREFIX``), as one JSON line.

    :param source: A Python expression giving the code to run (``repr(code)``, or an expression
        that reads a file).
    :param filename: The name tracebacks show for the code.
    :param empty_file: Start from an empty file instead of the one Blender opened.
    """
    return (
        "import json, sys, traceback\n"
        + ("import bpy\nbpy.ops.wm.read_homefile(use_empty=True)\n" if empty_file else "")
        + "try:\n"
        "    _ns = {{'result': {{}}}}\n"
        "    exec(compile({:s}, {!r}, 'exec'), _ns)\n"
        "    _result = _ns['result']\n"
        "    if not isinstance(_result, dict):\n"
        "        raise TypeError(\n"
        "            'The `result` variable must be a dict, not ' +\n"
        "            type(_result).__name__ +\n"
        "            '. Wrap your return value: `result = {{\"key\": value}}`')\n"
        # This only executes arbitrary (LLM-generated) code, not regular tools,
        # so use `default=repr` (equivalent to `strict_json=False`).
        '    print("{:s}" + json.dumps(_result, default=repr), flush=True)\n'
        "except Exception as ex:\n"
        "    traceback.print_exc()\n"
        '    print("{:s}" + json.dumps(str(ex)), flush=True)\n'
    ).format(source, filename, RESULT_PREFIX, ERROR_PREFIX)


def run_blender_cli(
    blend_file: str,
    code: str,
    timeout: float = _CLI_TIMEOUT,
) -> dict[str, object]:
    """
    Run Python code inside ``blender --background``.

    *blend_file* is the path to the ``.blend`` file to open.
    *code* is executed via ``exec()`` and should assign to ``result``.

    Returns the JSON-de-serialized ``result`` value.
    """
    blender = _get_blender_path()
    wrapper = runner_script(repr(code))

    try:
        proc = subprocess.run(
            [blender, "--background", blend_file, "--python-expr", wrapper],
            # Not this server's own: its client writes there, and on Windows Blender would wait for it.
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as ex:
        raise RuntimeError("Blender CLI timed out after {:.0f}s".format(timeout)) from ex
    except FileNotFoundError as ex:
        raise RuntimeError(
            "Blender executable not found at '{:s}'. "
            "Set the BLENDER_PATH environment variable to the correct path.".format(blender)
        ) from ex

    for line in proc.stdout.splitlines():
        if line.startswith(RESULT_PREFIX):
            result = json.loads(line[len(RESULT_PREFIX):])
            if not isinstance(result, dict):
                raise TypeError("Expected dict from Blender CLI, got {!r}".format(type(result)))
            return result
        if line.startswith(ERROR_PREFIX):
            raise RuntimeError("Blender error: {:s}".format(error_text(json.loads(line[len(ERROR_PREFIX):]))))

    raise RuntimeError(
        "No result marker in Blender output.\nstdout: {:s}\nstderr: {:s}".format(proc.stdout, proc.stderr)
    )


def _numbered_blend_path(filepath: str) -> str:
    """
    Return an unused path like ``/path/to/file_mcp_0001.blend``.
    """
    base, ext = os.path.splitext(filepath)
    for i in range(1, _MAX_NUMBERED_PATHS):
        candidate = "{:s}_mcp_{:04d}{:s}".format(base, i, ext)
        if not os.path.exists(candidate):
            return candidate
    raise RuntimeError("Could not find an unused numbered path for '{:s}'".format(filepath))


@contextlib.contextmanager
def synced_blend_for_cli(blend_file: str) -> Generator[str, None, None]:
    """
    Context manager that ensures *blend_file* reflects unsaved changes.

    When a running Blender instance has the same file open with unsaved
    modifications, a numbered copy is saved and yielded. The copy is
    deleted on exit. When no instance is reachable or the file is clean,
    *blend_file* is yielded unchanged.
    """
    temp_path: str | None = None
    try:
        try:
            # Only an open BlenderAgent can hold unsaved changes: never start one to ask.
            response = send_code(
                "import bpy, os\n"
                "result = {\"is_dirty\": bpy.data.is_dirty, \"filepath\": bpy.data.filepath}\n",
                strict_json=True,
                autostart=False,
            )
        except ConnectionError:
            # No running Blender instance, use the on-disk file as-is.
            yield blend_file
            return

        if response.get("status") != "ok":
            raise RuntimeError(str(response.get("message", "Unknown error")))
        result = response["result"]
        assert isinstance(result, dict)
        is_dirty = result.get("is_dirty", False)
        blender_filepath = str(result.get("filepath", ""))

        # Compare normalized paths to see if this is the same file.
        if (
            not blender_filepath
            or os.path.realpath(blend_file) != os.path.realpath(blender_filepath)
        ):
            yield blend_file
            return

        if not is_dirty:
            yield blend_file
            return

        # Dirty file, save a numbered copy.
        temp_path = _numbered_blend_path(blend_file)
        save_response = send_code(
            "import bpy\n"
            "bpy.ops.wm.save_as_mainfile(filepath={!r}, copy=True)\n".format(temp_path),
            strict_json=True,
            autostart=False,
        )
        if save_response.get("status") != "ok":
            raise RuntimeError(str(save_response.get("message", "Unknown error")))
        yield temp_path
    finally:
        if temp_path is not None:
            try:
                os.remove(temp_path)
            except OSError as ex:
                _log.warning("Failed to remove temporary file '{:s}': {:s}".format(temp_path, str(ex)))
