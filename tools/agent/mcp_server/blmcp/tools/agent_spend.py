# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Paid generation's reservation step: before calling ``meshy_image_to_3d``,
``meshy_multi_image_to_3d`` or ``tripo_make``, reserve the call here. Claude Code's spend hook
lets a paid call through only when it matches a live reservation, within the caps.

The ledger code is the installed copy in ``~/BlenderAgent/install/spend`` (the one the hook
runs), not this server's: the gate and its reservations always agree. Where it is not installed, as
beside a download, there is nothing to reserve with, and the tools are not offered.
"""

__all__ = (
    "register",
)

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent

_MODULE = "blender_agent_spend_ledger"


def _spend_dir() -> Path:
    root = Path(os.environ.get("BLENDER_AGENT_ROOT") or Path.home() / "BlenderAgent").expanduser()
    return root / "install" / "spend"


def _ledger() -> ModuleType:
    """The installed ledger module, loaded once."""
    loaded = sys.modules.get(_MODULE)
    if loaded is not None:
        return loaded
    folder = _spend_dir()
    source = folder / "ledger.py"
    if not source.is_file():
        raise RuntimeError(f"the spend gate is not installed ({source} is missing): run tools/agent/install.sh")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))  # for the agent_labels package installed beside it
    spec = importlib.util.spec_from_file_location(_MODULE, source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[_MODULE]
        raise
    return module


def _framing(path: Path) -> dict[str, Any]:
    """``agent.image.framing`` of ``path``, run in the connected Blender."""
    found = call_agent("image_framing", {"path": str(path)})
    if not isinstance(found, dict):
        raise TypeError(f"expected a dict from Blender, got {type(found).__name__}")
    return {"path": str(path), **cast("dict[str, Any]", found)}


def _check_inputs(inputs: object) -> None:
    if not isinstance(inputs, dict):
        raise TypeError(f"inputs must be the generation tool's arguments as an object, not {type(inputs).__name__}")


def register(mcp: FastMCP) -> None:
    if not (_spend_dir() / "ledger.py").is_file():
        return

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Reserve a Paid Generation", destructiveHint=False))
    def agent_spend_reserve(service: str, tool: str, inputs: dict[str, Any], tier: int, asset: str,
                            part: str | None = None, loop: str | None = None) -> dict[str, Any]:
        """
        Reserve one paid image-to-3D call before making it. Required: the spend hook denies any
        Meshy or Tripo generation without a matching live reservation.

        ``service`` is ``meshy`` or ``tripo``; ``tool`` the generation tool
        (``meshy_image_to_3d``, ``meshy_multi_image_to_3d`` or ``tripo_make``); ``inputs`` the
        exact arguments you will pass it (local image files by absolute path: ``file_path``,
        ``file_paths`` or Tripo's ``input``). ``tier``: 1 hero parts (``part`` required, at most
        3 part calls per hero), 2 modular and midground (at most 2 generations per asset), 3
        filler props (1 generation, no paid retries). ``asset`` is the asset's id; ``loop`` the
        polish loop asking (1 paid regeneration per loop).

        Each input image must pass ``agent.image.framing`` (checked here, in Blender), and an
        input generated before is refused with its ``cached`` result. Returns ``reservation``,
        ``expires_at`` (one hour; one call), ``est_usd``, ``input_hash`` and ``framing``; or
        ``refused`` with ``fallback``: ``LOCAL_OR_TRIAGE`` (Tier 3: use the local generator,
        ``agent_generate_3d``; the asset is queued for triage), ``FREEZE_BEST_SEED`` (Tier 2: keep the best generation and
        polish locally), ``MANUAL_REVIEW`` (Tier 1: queued for Brandon's review) or
        ``BLOCKED_UNTIL_UNLOCK`` (the $5 a day / $50 a month breaker: nothing until Brandon
        unlocks it). Never UV, remesh, retexture, rig or text-to-3D through a paid service.
        """
        spend = _ledger()
        name = spend.tool_name(service, tool)
        _check_inputs(inputs)
        files = spend.input_files(name, inputs)
        framing = [_framing(path) for path in files]
        digest = spend.input_hash(name, inputs)
        usd = spend.price_usd(name, inputs)
        result: dict[str, Any] = spend.Ledger().reserve(
            service, name, digest, tier=tier, asset=asset, part=part, loop=loop, est_usd=usd,
            framing_ok=all(bool(check.get("ok")) for check in framing))
        result.update(input_hash=digest, est_usd=usd, framing=framing)
        queued = spend.fallback_queue(result, asset)
        if queued is not None:
            result["queued"] = queued
        return result

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Record a Paid Result", destructiveHint=False))
    def agent_spend_result(input_hash: str, path: str) -> dict[str, Any]:
        """
        Record where a paid generation's result was saved (after downloading it), so the same
        input is never paid for again: a later reservation of it is refused with this ``path``.
        """
        _ledger().Ledger().record_result(input_hash, path)
        return {"input_hash": input_hash, "path": path}

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Spend Status", readOnlyHint=True))
    def agent_spend_status() -> dict[str, Any]:
        """
        Paid generation so far: ``day_usd`` and ``month_usd`` against ``caps``, the ``breaker``
        (``tripped``, ``reason``, ``at``) and ``live`` reservations waiting for their call.
        """
        status: dict[str, Any] = _ledger().Ledger().status()
        return status
