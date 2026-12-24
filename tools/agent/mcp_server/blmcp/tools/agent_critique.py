# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Gate 3, the vision-model critic's harness: the client's model is the critic. A rubric packet
(``agent.critique.packet``) is drawn in the connected Blender and shown with its questions and
answer schema; the answer goes back to Blender, which checks it and records it in the label
store. A/B pairs are shown in both orders and resolved only when the two orders agree.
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


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Critique Packet", destructiveHint=False),
              structured_output=False)
    def agent_critique_packet(
        objects: list[str],
        questions: list[str] | None = None,
        part: str | None = None,
        concept: str | None = None,
        lookdev: str | list[dict[str, str]] | None = None,
        size: int = 256,
        asset_id: str | None = None,
    ) -> list[Image | str]:
        """
        A Gate 3 rubric packet (CPU render, no window needed): one labelled sheet of the asset
        (``objects`` and their children) and yes/no questions about it, each naming the panels
        to look at, then the packet as JSON. Answer it with agent_critique_submit.

        ``questions`` (default every one it can ask): melted_edges (three_quarter CLAY), lumpy
        (TURNTABLE_6 MATCAP), back_matches_front (front and back TOON, with lookdev renders of
        those views), proportions (front and right SILHOUETTE with the concept; needs
        ``concept``), plastic (the lookdev renders; needs ``lookdev``), silhouette_reads (front,
        right and back SILHOUETTE), topology (front and three_quarter WIREFRAME) and
        face_shading (front and three_quarter MATCAP, with close-ups of the ``face`` part; needs
        that part). ``part``: frame every panel of the asset on that agent.parts part.
        ``concept``: the concept picture. ``lookdev``: lookdev renders, a lookdev gym's
        gym.json or a list of {"path", "view"}. Paths are absolute. ``size``: pixels per panel
        (32 to 512; the sheet is at most 4 Mpixel). ``asset_id``: the id the critique is recorded
        under; default the asset's own (an untagged asset in an unsaved file gets a new one each
        time, so give one to gather several critiques of one asset).

        The JSON: ``questions`` (id, text, defect, and panels: the labels of the panels it is
        about), ``schema`` (the answer's JSON Schema), ``parts`` (what a critique may name),
        ``packet`` (for agent_critique_submit), ``asset_id``, ``sheet`` (path, width, height,
        panels) and ``skipped`` (the questions it could not ask, and why). The packet is kept
        in the label store's ``critiques`` folder.
        """
        args: dict[str, object] = {"objects": objects, "questions": questions, "part": part, "concept": concept,
                                   "lookdev": lookdev, "size": size, "asset_id": asset_id}
        result = _as_dict(call_agent("critique_packet", args))
        png = base64.b64decode(str(result.pop("png_base64")))
        return [Image(data=png, format="png"), json.dumps(result)]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Critique Submit", destructiveHint=False))
    def agent_critique_submit(packet: str, answer: dict[str, Any]) -> dict[str, Any]:
        """
        Record the answer to an agent_critique_packet (``packet`` is its ``packet`` path):
        {"answers": {question id: "yes" | "no"}, "critique": [{"part", "defect", "severity"}]}.
        Answer every question. Name at most one flaw, the worst ([] when there is none): its
        ``part`` from the packet's ``parts``, its ``defect`` one of silhouette_drift,
        inconsistent_back, proportion_drift, melted_edges, bad_topology, melted_subpart, plastic,
        flat_material, lumpy or face_artifact, and ``severity`` 1 (minor) to 3 (severe).

        The rows go to the label store as advisory Gate 3 results: a judgement advises and never
        gates by itself. A wrong answer is refused, naming the key at fault, and nothing is
        recorded. Returns ``answers`` and ``critique`` as recorded.
        """
        return _as_dict(call_agent("critique_submit", {"packet": packet, "answer": answer}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Pairwise Packet", destructiveHint=False),
              structured_output=False)
    def agent_pairwise_packet(a: str, b: str, question: str) -> list[Image | str]:
        """
        An A/B judgement of two pictures (absolute paths: sheets, renders), shown twice so a
        lean to one side cancels out: first AB (``a`` on the left), then BA (``b`` on the left),
        then the pair as JSON. Answer ``question`` for each image with {"winner": "left" |
        "right" | "tie"}, judging each on its own, then call agent_pairwise_resolve with the
        pair's ``path``. The pair is kept in the label store's ``pairs`` folder.
        """
        result = _as_dict(call_agent("pairwise_packet", {"a": a, "b": b, "question": question}))
        packets = cast("list[dict[str, Any]]", result["packets"])
        images = [Image(data=base64.b64decode(str(each.pop("png_base64"))), format="png") for each in packets]
        return [*images, json.dumps(result)]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Pairwise Resolve", readOnlyHint=True))
    def agent_pairwise_resolve(pair: str, answer_ab: dict[str, Any], answer_ba: dict[str, Any]) -> dict[str, Any]:
        """
        The winner of an agent_pairwise_packet pair (``pair`` is its ``path``) from the answers
        to its AB and BA images: ``winner`` "A" or "B" only when both orders picked the same
        picture (``consistent`` true); otherwise null, with ``consistent`` false. Two ties are
        consistent, with no winner.
        """
        return _as_dict(call_agent("pairwise_resolve", {"pair": pair, "answer_ab": answer_ab,
                                                        "answer_ba": answer_ba}))
