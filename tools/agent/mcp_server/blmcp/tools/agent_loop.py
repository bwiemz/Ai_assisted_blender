# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The refinement loop (``agent.loop``) in the connected Blender: checkpoint a part, critique it,
apply the defect router's operators, and keep a step only when Gate 1 holds and a pairwise
judgement in both orders prefers it; otherwise roll it back.
"""

__all__ = (
    "register",
)

import base64
import json
from typing import Any, cast

from mcp.server.fastmcp import FastMCP, Image  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent


def _as_dict(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"expected a dict from Blender, got {type(value).__name__}")
    return cast("dict[str, Any]", value)


def _image(result: dict[str, Any], key: str) -> list[Image]:
    """The PNG under ``key`` (removed from ``result``), if there is one."""
    data = result.pop(key, None)
    return [Image(data=base64.b64decode(str(data)), format="png")] if data else []


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Loop Begin", destructiveHint=False),
              structured_output=False)
    def agent_loop_begin(
        objects: list[str],
        part: str,
        max_tries: int = 4,
        concept: dict[str, Any] | None = None,
        lookdev: str | list[dict[str, str]] | None = None,
        tier: str | None = None,
        kind: str | None = None,
        size: int = 192,
    ) -> list[Image | str]:
        """
        Begin a refinement loop on ``part`` (an agent.parts part) of the asset ``objects`` make,
        changing nothing yet: the file is checkpointed, Gate 1 runs, and the part's close-ups
        (CLAY, WIREFRAME, PARTS, MATCAP and TOON, front and three-quarter) and a Gate 3 critique
        packet framed on it are drawn. Returns the close-ups, the packet's sheet, then JSON:
        ``loop`` (its id), ``packet`` (questions, schema, parts, packet path) and ``checkpoint``.

        Answer the packet as for agent_critique_submit, naming at most one flaw on ``part``, and
        pass the answer to agent_loop_step. ``max_tries`` 3 to 5. ``concept``: the concept's
        views as Gate 1 takes them ({view: absolute picture path}, or {view: {"all", "hair",
        "body": path}}): Gate 1 checks the silhouette against it, and it tells the router which
        way to scale. ``lookdev``: lookdev renders of the asset (a gym.json, or a list of
        {"path", "view"}). ``tier`` and ``kind``: for Gate 1, when the asset is not tagged.
        ``size``: pixels per panel, 32 to 256.
        """
        args: dict[str, object] = {"objects": objects, "part": part, "max_tries": max_tries, "concept": concept,
                                   "lookdev": lookdev, "tier": tier, "kind": kind, "size": size}
        result = _as_dict(call_agent("loop_begin", args))
        images = _image(result, "closeups_png_base64") + _image(result, "png_base64")
        return [*images, json.dumps(result)]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Loop Step", destructiveHint=True),
              structured_output=False)
    def agent_loop_step(loop: str, critique: dict[str, Any]) -> list[Image | str]:
        """
        One try of the loop: ``critique`` is the answer to its current packet ({"answers": {...},
        "critique": [{"part", "defect", "severity"}]}). The flaw's operators (one or two) are
        applied to the part, or where several compete to fix it and the result can be measured, the
        best of them (``rivals`` lists each one's score, and why it was dropped); Gate 1 runs again, and the before and after close-ups come back as
        a pair in both orders: the AB image (before on the left), the BA image, then JSON. Judge
        each image ({"winner": "left" | "right" | "tie"}: which shows the part better), then
        call agent_loop_decide.

        No pair comes back when nothing waits for a decision (``reason`` says why): ``clean``
        (no flaw named and nothing measured says otherwise: the loop ends), ``look again: ...`` (no
        flaw named, but a measurement or the answers themselves say there may be one: a second
        packet's sheet comes back, larger and closer up; answer ``packet`` afresh with
        agent_loop_step, looking hard at the closer panels, and still name no flaw if there is
        none), ``inconclusive: ...`` (none named again: the loop ends and a person decides), an
        operator's failure or the after's failing to be
        judged (rolled back, counted as a try),
        every attempt at the flaw tried (the loop ends, the asset goes to triage), ``regenerate``
        (``regenerate`` gives {"part", "defect"}: the loop's one paid part regeneration; reserve
        it with agent_spend_reserve and loop=<id>, take the result in with agent.regen.integrate,
        then agent_loop_take_regeneration), ``paid_cap`` (a second regeneration, skipped) or
        ``not_regenerable: ...`` (a part integrate refuses: none offered). ``gates``: Gate 1
        passed before and after, and the checks that regressed (a regression is rolled back
        whatever the judgement). ``verdict``, once no flaw is named: for the surface, the
        silhouette and the material, ``verified`` (critic and measurement agree it is sound),
        ``measured``, ``critic_only``, ``inconclusive`` or ``unchecked``, and why; report anything
        but ``verified`` as not verified. Refused, recording nothing, while one of the asset's meshes is
        in Edit mode. A picture that cannot be sent is named in its packet's ``png_error``.
        """
        result = _as_dict(call_agent("loop_step", {"loop": loop, "critique": critique}))
        pair = result.get("pair")
        images = _image(result, "png_base64")
        if isinstance(pair, dict):
            for each in cast("list[dict[str, Any]]", cast("dict[str, Any]", pair)["packets"]):
                images += _image(each, "png_base64")
        return [*images, json.dumps(result)]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Loop Decide", destructiveHint=True),
              structured_output=False)
    def agent_loop_decide(loop: str, answer_ab: dict[str, Any], answer_ba: dict[str, Any]) -> list[Image | str]:
        """
        Keep or roll back the loop's waiting step from the answers to its AB and BA images: kept
        only when no Gate 1 check regressed and both orders pick the after; otherwise the file
        goes back to the loop's checkpoint. A kept step is the new base and is recorded as an
        implicit label. Returns the next packet's sheet (unless the loop is done), then JSON:
        ``kept``, ``reason``, ``tries``, ``done`` (at max_tries; the asset then goes to triage)
        and ``packet`` (answer it to agent_loop_step).
        """
        result = _as_dict(call_agent("loop_decide", {"loop": loop, "answer_ab": answer_ab, "answer_ba": answer_ba}))
        return [*_image(result, "png_base64"), json.dumps(result)]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Loop Take Regeneration", destructiveHint=False),
              structured_output=False)
    def agent_loop_take_regeneration(loop: str) -> list[Image | str]:
        """
        Judge the part regeneration the loop's step asked for (after agent.regen.integrate took it
        in), as a step is judged: Gate 1 runs again, and the part as it was and as it is come back
        as a pair in both orders: the AB image (before on the left), the BA image, then JSON.
        Judge each image, then call agent_loop_decide: the regeneration is kept only when no Gate
        1 check regressed and both orders pick it; otherwise the part as it was comes back.
        Without a regeneration taken in, the pair shows the part twice: answer a tie to go on.
        """
        result = _as_dict(call_agent("loop_take_regeneration", {"loop": loop}))
        pair = result.get("pair")
        images: list[Image] = []
        if isinstance(pair, dict):
            for each in cast("list[dict[str, Any]]", cast("dict[str, Any]", pair)["packets"]):
                images += _image(each, "png_base64")
        return [*images, json.dumps(result)]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Loop Rebase", destructiveHint=True),
              structured_output=False)
    def agent_loop_rebase(loop: str) -> list[Image | str]:
        """
        Take the scene as it is as the loop's new base, unjudged: a person's own edit. The old base
        is let go. Refused when a Gate 1 check the base passed now fails, and while a regeneration
        waits (agent_loop_take_regeneration judges that). Returns as agent_loop_begin does.
        """
        result = _as_dict(call_agent("loop_rebase", {"loop": loop}))
        images = _image(result, "closeups_png_base64") + _image(result, "png_base64")
        return [*images, json.dumps(result)]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Loop Abandon", destructiveHint=True))
    def agent_loop_abandon(loop: str) -> dict[str, Any]:
        """
        End the loop: the file goes back to its base (a step waiting for agent_loop_decide is
        undone, and logged as not kept) and its checkpoint is freed. A paid regeneration waiting to
        be judged stays in the scene. Returns ``loop``, ``status``, ``tries`` and ``restored``
        (whether the base came back).
        """
        return _as_dict(call_agent("loop_abandon", {"loop": loop}))
