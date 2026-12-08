# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The critic's learned scores of an asset: its panels drawn in the connected Blender, then scored
by the critic worker (``tools/agent/critic``), a process of its own that holds the models.

The worker code is the installed copy in ``~/BlenderAgent/install/critic``; this server never
imports a model library. The panels go to the label store's ``sheets`` folder, where
``bible.py add`` can take them as gold renders.
"""

__all__ = (
    "register",
)

import importlib.util
import json
import os
import sys
import time
import uuid
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent

_MODULE = "blender_agent_critic_launch"
#: Models that read lookdev renders, else TOON panels.
_LOOKDEV_MODELS = frozenset(("siglip", "aesthetic", "taste"))
#: The views ``reward3d`` reads (the critic's ``models/reward3d.py``, ``VIEWS``), in TOON.
_REWARD3D_VIEWS = ("az0el10", "az90el10", "az180el10", "az270el10")
Pass = Literal["CLAY", "NORMAL", "UV_CHECKER", "ISLANDS", "DEPTH", "TOON", "SILHOUETTE", "WIREFRAME", "MATCAP",
               "PARTS"]


def _critic_dir() -> Path:
    root = Path(os.environ.get("BLENDER_AGENT_ROOT") or Path.home() / "BlenderAgent").expanduser()
    return root / "install" / "critic"


def _launch() -> ModuleType:
    """
    The installed ``launch.py``, loaded once; its ``client`` and ``labels_dir`` are the
    installed client and label store.
    """
    loaded = sys.modules.get(_MODULE)
    if loaded is not None:
        return loaded
    source = _critic_dir() / "launch.py"
    if not source.is_file():
        raise RuntimeError(f"the critic is not installed ({source} is missing): run tools/agent/install.sh")
    spec = importlib.util.spec_from_file_location(_MODULE, source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE] = module
    try:
        spec.loader.exec_module(module)  # puts its folder on sys.path, for client, policy and agent_labels
    except BaseException:
        del sys.modules[_MODULE]
        raise
    return module


def _lookdev(lookdev: object) -> list[dict[str, str]]:
    """
    LOOKDEV panels from ``lookdev``: a gym's ``gym.json`` (or its folder), whose shots' ``lit``
    renders are used, or a list of ``{"path", "view"}``.

    :raises TypeError: For anything else.
    :raises ValueError: For a gym file that cannot be read or holds no shots.
    """
    if lookdev is None:
        return []
    if isinstance(lookdev, str):
        path = Path(lookdev).expanduser()
        path = path / "gym.json" if path.is_dir() else path
        try:
            held = cast(object, json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as error:
            raise ValueError(f"lookdev: cannot read the gym file {path}: {error}") from None
        shots = cast("dict[str, object]", held).get("shots") if isinstance(held, dict) else None
        if not isinstance(shots, list) or not shots:
            raise ValueError(f"lookdev: {path} lists no shots")
        found: list[dict[str, str]] = []
        for shot in cast("list[object]", shots):
            entry = cast("dict[str, object]", shot) if isinstance(shot, dict) else {}
            if not isinstance(entry.get("lit"), str) or not isinstance(entry.get("view"), str):
                # The gym file's content is wrong, not the argument's type.
                raise ValueError(f"lookdev: every shot in {path} needs a lit render and a view")  # noqa: TRY004
            found.append({"path": str(entry["lit"]), "view": str(entry["view"]), "pass": "LOOKDEV"})
        return found
    if not isinstance(lookdev, list):
        raise TypeError(f"lookdev must be a gym.json path or a list of {{'path', 'view'}}, not {type(lookdev).__name__}")
    panels: list[dict[str, str]] = []
    for item in cast("list[object]", lookdev):
        entry = cast("dict[str, object]", item) if isinstance(item, dict) else {}
        if not isinstance(entry.get("path"), str) or not isinstance(entry.get("view"), str):
            raise TypeError("lookdev must be a list of {'path', 'view'}: a render and the view it shows")
        panels.append({"path": str(entry["path"]), "view": str(entry["view"]), "pass": "LOOKDEV"})
    return panels


def _plan(models: list[str], passes: list[str] | None, views: list[str] | str,
          lookdev: bool) -> tuple[list[str], list[str]]:
    """
    The passes and views to draw for ``models``: ``passes`` (default CLAY and SILHOUETTE), with
    TOON added for ``reward3d`` and ``taste`` (trained on TOON panels, lookdev or not), and for
    ``siglip`` and ``aesthetic`` without ``lookdev`` renders, and CLAY for ``taste``; ``views``,
    with ``reward3d``'s four added where missing (Blender draws a view named twice once).
    """
    drawn = list(passes) if passes else ["CLAY", "SILHOUETTE"]
    toon = "reward3d" in models or "taste" in models or (_LOOKDEV_MODELS.intersection(models) and not lookdev)
    if toon and "TOON" not in drawn:
        drawn.append("TOON")
    if "taste" in models and "CLAY" not in drawn:
        drawn.append("CLAY")
    asked = [views] if isinstance(views, str) else list(views)
    if "reward3d" in models:
        asked += [view for view in _REWARD3D_VIEWS if view not in asked]
    return drawn, asked


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Encoder Scores", destructiveHint=False))
    def agent_encoder_scores(
        objects: list[str],
        views: list[str] | str = "TURNTABLE_8",
        passes: list[Pass] | None = None,
        models: list[str] | None = None,
        text: str | None = None,
        lookdev: str | list[dict[str, str]] | None = None,
        bible: str | None = None,
    ) -> dict[str, Any]:
        """
        Learned scores of an asset, per view: its panels drawn in Blender (unlabelled, one PNG per
        pass and view, in the label store's ``sheets``), then scored by the critic worker, which
        is started (under its RAM cap) when none runs.

        ``models`` (default ``dino``): ``dino``, the DINOv2 style distance to a style bible (higher
        is worse; ``bible`` names it, default ``default``; build one with the critic's
        ``bible.py add``), on the CLAY and SILHOUETTE panels; ``siglip``, SigLIP 2's match of the
        renders to ``text``, the asset's description, and ``aesthetic``, ImageReward of ``text``
        for the renders (both lower is worse). These two read ``lookdev`` (a lookdev gym's
        ``gym.json``, or a list of ``{"path", "view"}`` renders) when given, else Blender's TOON
        panels (added to ``passes``). ``reward3d``: Reward3D's one score for the asset (higher is
        better; always advisory) from TOON panels of four views, front, right, back and left at
        10 degrees up (added to ``views`` and ``passes``), against ``text``. ``taste``: the taste
        critic's P(Accept) for the asset (lower is worse), from the CLAY and TOON panels (both
        added to ``passes``; the TOON panels it is trained on, not lookdev renders), once the
        critic's ``taste.py train`` has trained it on labelled assets. ``passes`` default CLAY and SILHOUETTE; views as
        for agent_snapshot.

        Returns ``available``, ``scores`` ({model: {view: value}}; reward3d's only key is
        ``turntable``, taste's ``asset``), ``worst`` ({model: view}),
        ``advisory`` ({model: true}: a learned score only advises until calibrated; never a gate
        by itself), ``errors`` ({model: reason}) when some models refused or failed while others
        scored, and ``sheet`` (the panels' folder); ``error`` for a request the worker refused
        (every model refused), or ``available: false`` with ``reason`` when no worker can run.
        """
        launch = _launch()
        chosen = list(models) if models else ["dino"]
        looks = _lookdev(lookdev)
        drawn, asked = _plan(chosen, [str(name) for name in passes] if passes else None, views, bool(looks))
        folder = Path(launch.labels_dir()) / "sheets" / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        found = call_agent("encoder_panels", {"objects": objects, "views": asked, "passes": drawn,
                                              "folder": str(folder)})
        if not isinstance(found, dict):
            raise TypeError(f"expected a dict from Blender, got {type(found).__name__}")
        drew = cast("list[dict[str, str]]", cast("dict[str, Any]", found)["panels"])
        images = [{"path": panel["path"], "view": panel["view"], "pass": panel["pass"]} for panel in drew] + looks
        started: dict[str, Any] = launch.start()
        if not started.get("started") and not started.get("running"):
            return {"available": False, "reason": started.get("reason"), "sheet": str(folder)}
        result: dict[str, Any] = launch.client.score(images, chosen, text, bible=bible)
        return {**result, "sheet": str(folder)}
