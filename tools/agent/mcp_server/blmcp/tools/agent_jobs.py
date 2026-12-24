# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Long jobs: code that runs for minutes in a background Blender, while the live session stays
free. See ``tools_helpers/jobs.py``.
"""

__all__ = (
    "register",
)

from typing import Any

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers import jobs


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Start a Job", destructiveHint=False))
    def agent_job_start(
        code: str,
        blend_file: str | None = None,
        from_live: bool = True,
        timeout: float = 3600.0,
        label: str | None = None,
    ) -> dict[str, Any]:
        """
        Run Python code in a separate background Blender, for work that takes minutes (bakes,
        renders, simulation caches, batch exports); the live session stays free meanwhile.

        The code is what ``execute_blender_code`` takes: it sets ``result`` to a dict. It starts
        from ``blend_file`` if given (opened in place: save with ``agent.job.save``, not
        ``wm.save_mainfile``, to leave it unchanged); otherwise, with ``from_live``, from a copy
        of the live file (unsaved edits included; images painted and not saved are not);
        otherwise from an empty file.

        Inside a job, ``agent.job.progress(fraction, message)`` reports progress and
        ``agent.job.save(objects)`` writes objects to a file in the job's folder; bring them into
        the live file with ``execute_blender_code("agent.job.load(path)")``.

        Returns ``{"job_id", "state", "blend_file"}``. At most BLENDER_AGENT_MAX_JOBS (2) run
        at once; the rest are QUEUED in order. After ``timeout`` seconds a job is stopped
        (TIMED_OUT). Jobs end when this server ends.
        """
        return jobs.start(code, blend_file=blend_file, from_live=from_live, timeout=timeout, label=label)

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Job Status", readOnlyHint=True))
    def agent_job_status(job_id: str | None = None) -> dict[str, Any]:
        """
        A job's state: ``{"job_id", "label", "state", "progress", "message", "elapsed",
        "log_tail"}``. Without ``job_id``: ``{"jobs": [...]}``, every job of this server, oldest
        first.

        state: QUEUED, RUNNING, DONE, FAILED, CANCELLED or TIMED_OUT. ``progress`` (0 to 1) and
        ``message`` are the last ``agent.job.progress`` call (``progress`` None before one);
        ``elapsed`` counts seconds since the job started running; ``log_tail`` is the last 20
        lines it printed (the whole log is ``log.txt`` in its folder).
        """
        return jobs.status(job_id)

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Job Result", readOnlyHint=True))
    def agent_job_result(job_id: str) -> dict[str, Any]:
        """
        A job's outcome: ``{"job_id", "state", "result", "outputs", "stdout_tail", "error"}``.

        ``result`` is the dict the code set, once DONE (None before). ``outputs`` lists the files
        ``agent.job.save`` wrote, in order. ``error`` says why a job FAILED (the exception; the
        traceback is in ``stdout_tail``).
        """
        return jobs.result(job_id)

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Cancel a Job", destructiveHint=True))
    def agent_job_cancel(job_id: str) -> dict[str, Any]:
        """
        Cancel a QUEUED or RUNNING job; it ends CANCELLED. A finished job is left as it is.
        Returns its status entry, as ``agent_job_status`` gives it.
        """
        return jobs.cancel(job_id)
