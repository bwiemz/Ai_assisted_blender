# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
BlenderAgent tools: mesh health, snapshots, live schema, validated node trees, checkpoints, the
agent toolkit reference, and the bridge connection. Each one but ``agent_bridge`` calls
``agent._mcp`` in the connected build.
"""

__all__ = (
    "register",
)

import base64
import json
from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP, Image  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers import bridge_process
from blmcp.tools_helpers.agent_call import AgentToolError, call_agent
from blmcp.tools_helpers.connection import send_code
from blmcp.tools_helpers.environment import get_connection_params

#: A view: "front", "back", "right", "left", "top", "bottom", "three_quarter", or "az<deg>el<deg>"
#: (azimuth round from the front toward the right: az90el0 is "right"; elevation up, -90 to 90);
#: in a list, also a turntable preset, "TURNTABLE_6" or "TURNTABLE_8" (every 60 or 45 degrees, 10 up).
View = str
Mode = Literal["CLAY", "NORMAL", "ATTRIBUTE", "UV_CHECKER", "ISLANDS", "DEPTH", "SILHOUETTE", "WIREFRAME", "MATCAP",
               "PARTS"]
Matcap = Literal["CLAY", "SOFT_GREY", "METAL"]
Quality = Literal["PREVIEW", "DRAFT", "FINAL"]
Engine = Literal["AUTO", "CYCLES", "BLENDER_EEVEE"]
Device = Literal["AUTO", "GPU", "CPU"]
Lighting = Literal["STUDIO", "SCENE"]
TreeType = Literal["ShaderNodeTree", "GeometryNodeTree", "CompositorNodeTree", "TextureNodeTree"]


def _as_dict(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"expected a dict from Blender, got {type(value).__name__}")
    return cast("dict[str, Any]", value)


def _image_and_notes(result: dict[str, Any]) -> list[Image | str]:
    """The sheet of a result with ``png_base64``, then the rest of it as JSON."""
    image = Image(data=base64.b64decode(str(result.pop("png_base64"))), format="png")
    return [image, json.dumps(result)]


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Mesh Health", readOnlyHint=True))
    def agent_mesh_health(
        object_name: str,
        evaluated: bool = True,
        uv_map: str | None = None,
        check_uv: bool = True,
        texture_size: int = 0,
        self_intersections: bool = True,
        max_pairs: int = 100,
    ) -> dict[str, Any]:
        """
        Report everything that makes a mesh unfit for production, in one call.

        Counts: verts, edges, faces, tris, quads, ngons; poles {"3", "5", "6+"} (interior
        vertices whose valence is not 4); boundary, non-manifold and wire edges; loose verts;
        degenerate faces; inconsistently wound edges; islands; self-intersecting face pairs
        (``self_intersections.pairs`` and a sample). ``uv`` (unless ``check_uv`` is false):
        islands, flipped, overlapping, out-of-bounds and zero-area faces, texel density
        (pixels per metre at ``texture_size``, world scale applied) and area distortion.

        ``evaluated`` inspects the result of modifiers; ``uv_map`` defaults to the active map.
        """
        return _as_dict(call_agent("mesh_health", {
            "object_name": object_name, "evaluated": evaluated, "uv_map": uv_map,
            "check_uv": check_uv, "texture_size": texture_size,
            "self_intersections": self_intersections, "max_pairs": max_pairs,
        }))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Multi-View Snapshot", readOnlyHint=True),
              structured_output=False)
    def agent_snapshot(
        objects: list[str],
        views: list[View] | None = None,
        modes: list[Mode] | None = None,
        size: int = 320,
        wire: bool = True,
        attribute: str | None = None,
        uv_map: str | None = None,
        matcap: Matcap = "CLAY",
    ) -> list[Image | str]:
        """
        Render a contact sheet of the objects' evaluated geometry (CPU, no window needed).

        Layout: one row per mode (top to bottom, in the order given), one column per view
        (left to right). Default views: front, right, back, left, top, three_quarter; default
        mode: CLAY. Views use Blender axes (front looks along +Y); any other view is
        "az<deg>el<deg>" (az90el0 is right), and "TURNTABLE_6" / "TURNTABLE_8" stand for 6 or 8
        views round the objects, 10 degrees up.

        Modes: CLAY (back faces tinted red: flipped normals show up), NORMAL (object normal
        as colour), ATTRIBUTE (``attribute``: float on a blue-to-red ramp, or a colour
        attribute), UV_CHECKER (``uv_map``), ISLANDS (one colour per mesh island), DEPTH,
        SILHOUETTE (white on black), WIREFRAME (visible face edges only), MATCAP (normals on a
        sphere picture: ``matcap`` CLAY, SOFT_GREY or METAL), PARTS (a colour per agent.parts
        part; agent_diagnostic_sheet also gives their legend).
        ``wire`` draws edges at partial opacity, except on a mesh whose median edge is under
        4 px on screen in a view (or that has more edges than a cell has pixels): the wire would
        cover it, so it is drawn shaded only, and a JSON note follows the image (``wire_skipped``,
        and per object ``median_edge_px`` and ``views_skipped``). At most 4 Mpixel in total.
        """
        args: dict[str, object] = {"objects": objects, "size": size, "wire": wire,
                                   "attribute": attribute, "uv_map": uv_map, "matcap": matcap}
        if views:
            args["views"] = list(views)
        if modes:
            args["modes"] = list(modes)
        result = _as_dict(call_agent("snapshot", args))
        image = Image(data=base64.b64decode(str(result["png_base64"])), format="png")
        if not result.get("wire_skipped"):
            return [image]
        return [image, json.dumps({"wire_skipped": result["wire_skipped"], "wire_notes": result.get("wire_notes")})]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Run Code And Look", destructiveHint=True),
              structured_output=False)
    def agent_run(
        code: str,
        objects: list[str] | None = None,
        views: list[View] | None = None,
        modes: list[Mode] | None = None,
        size: int = 320,
        health: bool = True,
    ) -> list[Image | str]:
        """
        Run Python in Blender and see the outcome: one call in place of execute_blender_code,
        agent_mesh_health and agent_snapshot.

        The code runs as in ``execute_blender_code`` with ``checkpoint`` true: if it raises, the
        file goes back to what it was (``rolled_back``). When it succeeds, the answer is JSON
        (``result``, ``changes``, ``operators``, ``warnings``, and per mesh in ``health`` its face
        count and only the counts that are not zero: ngons, boundary and non-manifold edges,
        self-intersecting pairs, bad UVs ...; in ``placement`` what floats, sinks into, almost
        touches or z-fights with other objects, as in agent_contact) and then a contact sheet, one
        row per mode and one column per view.

        ``objects``: what to show; by default the visible objects the code added or changed (up to
        12, the rest in ``left_out``). ``views`` (default three_quarter, front, right) and
        ``modes`` (default CLAY) as for agent_snapshot. For real materials use agent_render.
        """
        response = send_code(code, strict_json=False, checkpoint=True)
        answer = {key: value for key, value in response.items() if value not in ("", [], {})}
        if response.get("status") != "ok":
            return [json.dumps(answer)]
        args: dict[str, object] = {"objects": objects, "changes": response.get("changes"), "size": size, "health": health}
        if views:
            args["views"] = list(views)
        if modes:
            args["modes"] = list(modes)
        try:
            seen = _as_dict(call_agent("look", args))
        except AgentToolError as error:
            # The code ran and its changes stand: say so, whatever kept the picture from being drawn.
            return [json.dumps({**answer, "look_error": str(error)})]
        image = seen.pop("png_base64", None)
        notes = {key: value for key, value in seen.items()
                 if key in ("objects", "left_out", "health", "placement", "wire_skipped") and value}
        text = json.dumps({**answer, **notes})
        return [text] if image is None else [text, Image(data=base64.b64decode(str(image)), format="png")]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Render", readOnlyHint=True), structured_output=False)
    def agent_render(
        objects: list[str] | None = None,
        views: list[View] | None = None,
        size: int = 512,
        quality: Quality = "DRAFT",
        engine: Engine = "AUTO",
        device: Device = "AUTO",
        samples: int | None = None,
        lighting: Lighting = "STUDIO",
        floor: bool = False,
    ) -> list[Image | str]:
        """
        Render objects with their real materials and textures on a sheet, one cell per view
        (agent_snapshot draws geometry only), then the engine, device, samples and seconds as JSON.

        ``objects``: rendered alone, under studio lights that turn with the camera
        (``lighting`` SCENE: the scene's own lights and world), on a grey ``floor`` if asked.
        Without objects: the whole scene from its camera, ``size`` pixels on the longer side.
        ``views`` as for agent_snapshot (default three_quarter; TURNTABLE_8 for all round).
        ``quality``: PREVIEW to check a setup, DRAFT to judge an asset, FINAL to show it: Cycles
        stops where the noise is low enough and denoises. AUTO takes the scene's engine and the
        GPU when there is one. The scene's settings are left as they were.
        At most 4 Mpixel in total. For renders that take minutes, and for animations, run
        ``agent.render`` in an ``agent_job_start`` job.
        """
        args: dict[str, object] = {"objects": objects, "size": size, "quality": quality, "engine": engine,
                                   "device": device, "samples": samples, "lighting": lighting, "floor": floor}
        if views:
            args["views"] = list(views)
        return _image_and_notes(_as_dict(call_agent("render", args)))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Contact", destructiveHint=True))
    def agent_contact(
        action: Literal["report", "drop"] = "report",
        objects: list[str] | None = None,
        onto: list[str] | None = None,
        direction: tuple[float, float, float] = (0.0, 0.0, -1.0),
        gap: float = 0.0,
        ground: float | None = None,
        reach: float | None = None,
        limit: int = 40,
    ) -> dict[str, Any]:
        """
        How objects sit against each other, measured on their surfaces (metres, world space).

        report: ``contacts`` between ``objects`` (default all) and the rest of the scene, the worst
        first: INTERSECTING (``depth`` into each other), INSIDE, NEAR (a ``gap`` within ``reach``,
        by default 2 % of the smaller one's size: often a part meant to touch) or TOUCHING;
        ``floating``: groups that nothing holds up; ``z_fighting``: faces in one plane that will
        flicker. Changes nothing.
        drop: move ``objects`` together along ``direction`` (default down) until they meet what is
        in the way, or only ``onto``, stopping ``gap`` short: a cup onto a table, a shelf against
        a wall. ``ground``: the height of a floor that is not modelled.
        """
        args: dict[str, object] = {"action": action, "objects": objects, "onto": onto, "direction": list(direction),
                                   "gap": gap, "ground": ground, "reach": reach, "limit": limit}
        return _as_dict(call_agent("contact", args))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Memory", destructiveHint=True))
    def agent_memory(action: Literal["report", "slim"] = "report", top: int = 10) -> dict[str, Any]:
        """
        Where Blender's memory goes, and getting it back.

        report: megabytes of the process, loaded images, meshes and checkpoints; the ``top``
        heaviest data-blocks; copies and unused data by type; ``advice``. Changes nothing.
        slim: merge images read from one file, untouched material copies (Wood, Wood.001) and
        identical meshes; remove data-blocks nothing uses (saving would leave them out too); let
        go of loaded pixels that are still in their file. Nothing looks or renders differently.
        ``agent.memory.shrink_textures`` (in execute_blender_code) also gives up resolution.
        """
        return _as_dict(call_agent("memory", {"action": action, "top": top}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Diagnostic Sheet", readOnlyHint=True),
              structured_output=False)
    def agent_diagnostic_sheet(
        objects: list[str],
        views: list[View] | None = None,
        passes: list[Mode] | None = None,
        size: int = 256,
        part: str | None = None,
        matcap: Matcap = "CLAY",
    ) -> list[Image | str]:
        """
        The sheet to judge an asset by (CPU render, no window needed), then its numbers as JSON.

        Rows are passes (default CLAY, SILHOUETTE, WIREFRAME, MATCAP, UV_CHECKER, PARTS), columns
        views (default TURNTABLE_8: 8 views round the objects, 10 degrees up), each cell labelled
        "<view> <pass>". PARTS colours each agent.parts part and writes its number where most of it
        shows; the JSON's ``legend`` maps those numbers to part names, so a critique can name the
        exact part, and ``notes`` lists objects drawn without parts. ``part``: frame every cell on
        that part (a close-up). ``matcap``: the MATCAP row's picture (CLAY, SOFT_GREY or METAL).
        Views as for agent_snapshot. At most 4 Mpixel in total.
        """
        args: dict[str, object] = {"objects": objects, "size": size, "part": part, "matcap": matcap}
        if views:
            args["views"] = list(views)
        if passes:
            args["passes"] = list(passes)
        result = _as_dict(call_agent("diagnostic_sheet", args))
        png = base64.b64decode(str(result.pop("png_base64")))
        return [Image(data=png, format="png"), json.dumps(result)]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: QA Sheet", readOnlyHint=True), structured_output=False)
    def agent_qa_sheet(
        kind: Literal["poses", "expressions"],
        objects: list[str],
        armature: str | None = None,
        size: int = 320,
    ) -> list[Image | str]:
        """
        A labelled sheet for checking a character (CPU render, no window needed), then its
        numbers as JSON (width, height, panels: the cell labels in reading order).

        kind "poses": the skinned ``objects`` (body, clothes) in each range-of-motion pose of
        ``agent.skin.ROM_HUMANOID`` (arms up and forward, elbows, wrists, knees, hips, spine,
        neck, fingers, squat) on ``armature``, which needs the UE5 humanoid bone names.
        kind "expressions": each shape key of ``objects[0]`` alone (at most 24; ``omitted``
        lists the rest). The pose and shape keys are put back afterwards. For other poses,
        views or layouts use ``agent.snapshot.sheet`` in ``execute_blender_code``.
        """
        result = _as_dict(call_agent("qa_sheet", {"kind": kind, "objects": objects, "armature": armature,
                                                  "size": size}))
        png = base64.b64decode(str(result.pop("png_base64")))
        return [Image(data=png, format="png"), json.dumps(result)]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Reference Match", readOnlyHint=True),
              structured_output=False)
    def agent_reference_match(
        objects: list[str],
        reference_path: str,
        views: list[str] | None = None,
    ) -> list[Image | str]:
        """
        How well the model's silhouettes match a concept turnaround sheet (CPU render, no window
        needed): an overlay PNG (reference only red, model only cyan, both white), then the
        numbers as JSON.

        ``reference_path``: an image file holding the views side by side, left to right, as
        figures on a plain or transparent background with gaps between them (a closed line-art
        outline counts as its filled figure); ``views`` names them in that
        order (default front, right, back; "side" means "right"). ``objects`` are drawn
        together. Shape only: each pair is scaled to the same height, so ``height_m`` (the
        model's world height) is the only size reported. Per view: ``iou`` (1 is a perfect
        match), ``height_to_width`` [model, reference], ``band_width_error`` (mean relative
        width error over 16 horizontal bands; 0.3 means 30 % off), ``worst_bands`` (up to three
        that differ, worst first; 0 is the top band) and ``mirrored`` (a side or three-quarter
        view matched better flipped: drawn facing the other way; front and back views are
        compared as drawn, so it is false there). Fix the worst bands first, then check again. For arrays, masks or other
        options use ``agent.reference`` in ``execute_blender_code``.
        """
        result = _as_dict(call_agent("reference_match", {"objects": objects, "reference_path": reference_path,
                                                         "views": views}))
        png = base64.b64decode(str(result.pop("png_base64")))
        return [Image(data=png, format="png"), json.dumps(result)]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Toon Snapshot", readOnlyHint=True),
              structured_output=False)
    def agent_toon_snapshot(
        objects: list[str],
        views: list[View] | None = None,
        size: int = 320,
        light: list[float] | None = None,
        aa: int = 2,
    ) -> list[Image | str]:
        """
        The objects as the toon material shades them (``agent.toon.shade`` on the CPU: cel
        shading, face SDF, ramp tints, rim, ILM specular and outlines; no window needed), one
        column per view. Default views: front, right, back, left, top, three_quarter.

        ``light``: toward the light in world space (x, y, z); default the toon sun
        (``agent.toon.light``) or (0.4, -0.6, 0.7). Objects without toon settings are shaded with
        the defaults and their first material's base colour. Look at it after ``agent.toon.setup``
        or a change of toon settings; ``agent_style_check`` measures it against a style guide.

        ``aa``: anti-aliasing, 1 to 4: shaded at ``aa`` times the size and averaged down, so edges
        do not step (``size`` times ``aa`` at most 4096). 1 shades pixel for pixel, as
        ``agent_style_check`` measures.
        """
        args: dict[str, object] = {"objects": objects, "size": size, "light": light, "aa": aa}
        if views:
            args["views"] = list(views)
        result = _as_dict(call_agent("toon_snapshot", args))
        return [Image(data=base64.b64decode(str(result["png_base64"])), format="png")]

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Style Check", readOnlyHint=True))
    def agent_style_check(objects: list[str], guide_path: str, asset_class: str) -> dict[str, Any]:
        """
        Measure an asset against a style guide (``agent.style``): the guide at ``guide_path``
        (JSON written by ``agent.style.save``: a palette, and budgets and proportions per asset
        class) and its rules for ``asset_class``.

        Returns ``passed`` (true only when every check whose rule is set was measured and
        passed), ``unmeasured`` (checks whose rule is set but which had nothing to measure: these
        fail the asset) and ``checks``, each with ``name``, ``passed`` (null when its rule is not
        set or there is nothing to measure), ``value``,
        ``expected`` and ``detail``: ``triangles`` (outline shells left out), ``texel_density``
        (median px/m per mesh), ``palette`` (share of the TOON front and right views within the
        guide's ΔE of a palette colour), ``value_shares`` (light, mid, dark), ``outline_width``,
        ``heads_tall`` (head from the ``face`` vertex group's chin, else the head bone's root) and
        ``eye_height_ratio`` (from template landmarks). For other views, sizes or a concept-art
        comparison use ``agent.style.check`` / ``agent.style.compare`` in ``execute_blender_code``.
        """
        return _as_dict(call_agent("style_check", {"objects": objects, "guide_path": guide_path,
                                                   "asset_class": asset_class}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Library Search", readOnlyHint=True))
    def agent_library_search(root: str, query: str = "", kind: str | None = None, tags: list[str] | None = None,
                             limit: int = 20) -> dict[str, Any]:
        """
        Search a local asset library (``agent.library``: the folder ``root`` holding
        ``index.json``, ``assets/<name>.blend``, ``thumbs/<name>.png`` and Blender's
        ``blender_assets.cats.txt``) before modelling something it may already hold.

        Assets are ranked by how well ``query`` matches their name (CamelCase split), tags and
        description (TF-IDF, cosine); with no query every asset passing the filters comes, by
        name. ``kind`` keeps one kind (``prop``, ``building``, ``foliage``...; any case),
        ``tags`` keeps assets holding all of them, ``limit`` is 1 to 1000. Returns ``results``:
        each with ``name``, ``kind``, ``tags``, ``description``, ``catalog``, ``catalog_id``,
        ``collection``, ``file`` and ``thumbnail`` (paths from ``root``), ``triangles``,
        ``bounds`` (``min``, ``max``, ``size`` in metres), ``materials``, ``images``, ``hash``
        and ``score`` (0 to 1). Use ``agent.library.Library(root)`` in ``execute_blender_code`` to
        add, load (link or append), find similar shapes, filter by size or triangles, or remove.
        """
        return _as_dict(call_agent("library_search", {"root": root, "query": query, "kind": kind,
                                                      "tags": tags, "limit": limit}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Node Schema", readOnlyHint=True))
    def agent_node_schema(
        tree_type: TreeType = "ShaderNodeTree",
        node_type: str | None = None,
        search: str | None = None,
    ) -> dict[str, Any]:
        """
        Node types and their exact sockets, read from the running build (never guess names).

        Without ``node_type``: the node types of ``tree_type`` (idname and label), filtered by
        ``search``. With ``node_type``: its inputs and outputs (identifier, name, type,
        default, enabled) and properties (type, default, enum items). Some sockets only
        enable after a property changes (e.g. a Math node's operation).
        """
        return _as_dict(call_agent("node_schema", {
            "tree_type": tree_type, "node_type": node_type, "search": search}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: RNA Schema", readOnlyHint=True))
    def agent_rna_schema(struct: str | None = None, enum_path: str | None = None) -> dict[str, Any]:
        """
        Give ``struct`` (e.g. "Object", "SubsurfModifier") for its properties and functions,
        or ``enum_path`` relative to ``bpy.context`` (e.g. "scene.render.engine") for the
        enum values valid right now, including dynamic enums.
        """
        return _as_dict(call_agent("rna_schema", {"struct": struct, "enum_path": enum_path}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Build Node Tree", destructiveHint=True))
    def agent_build_node_tree(
        spec: dict[str, Any],
        material: str | None = None,
        node_group: str | None = None,
        tree_type: TreeType = "ShaderNodeTree",
        clear: bool = True,
    ) -> dict[str, Any]:
        """
        Build a material's or node group's nodes from a spec, validating every name.

        Give exactly one of ``material`` or ``node_group`` (created when missing;
        ``tree_type`` is used for a new node group). Spec::

            {"nodes": {"bsdf": {"type": "ShaderNodeBsdfPrincipled", "location": [0, 0],
                                "props": {...}, "inputs": {"Base Color": [1, 0, 0, 1]}},
                       "out": {"type": "ShaderNodeOutputMaterial", "location": [300, 0]}},
             "links": [["bsdf.BSDF", "out.Surface"]]}

        Properties are set before inputs; sockets match by identifier or name. Any unknown
        type, property, socket or enum value fails with the closest valid names, and the
        file is left exactly as it was. ``clear`` removes existing nodes first.
        """
        return _as_dict(call_agent("build_node_tree", {
            "spec": spec, "material": material, "node_group": node_group,
            "tree_type": tree_type, "clear": clear}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Checkpoint", destructiveHint=True))
    def agent_checkpoint(
        action: Literal["push", "restore", "drop", "list", "clear", "diff"],
        name: str | None = None,
    ) -> dict[str, Any]:
        """
        In-memory snapshots of the whole file (like undo steps, but named and kept).

        push (name optional; replaces a same-named one), restore (name; the checkpoint stays),
        drop (name), list, clear, diff (name). Returns the remaining checkpoints with their
        sizes. At most 16 are kept (oldest dropped first). Restoring works like an undo step:
        data-blocks unchanged since the checkpoint keep their state (unsaved image pixels
        included); references to changed ones are stale, so look them up by name again.
        Loading a file drops all checkpoints.

        diff adds ``changes``: ``{"added": {"OBJECT": [names], ...}, "removed": {...},
        "changed": {"OBJECT:Cube": ["transform", "modifiers"], "MESH:Cube": ["mesh.positions"]},
        "truncated": bool}`` (at most 200 entries). Aspects: transform, parent, data,
        modifiers, materials, visibility, mesh.topology, mesh.positions, mesh.attributes,
        shape_keys, action, pose, node_tree, image.pixels, image.size, custom_properties.
        """
        return _as_dict(call_agent("checkpoint", {"action": action, "name": name}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Toolkit Reference", readOnlyHint=True))
    def agent_api_reference(topic: str | None = None) -> str:
        """
        Reference for the ``agent`` Python package available in ``execute_blender_code``.

        No topic: overview of the submodules. A submodule ("health", "snapshot", "schema",
        "checkpoint", ...): its functions with one-line summaries. "module.function": the full
        docstring. Prefer these functions to hand-written ``bpy`` code where one fits.
        """
        return str(_as_dict(call_agent("api_reference", {"topic": topic}))["text"])

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Bridge", destructiveHint=False))
    def agent_bridge(
        action: Literal["status", "start", "stop"],
        blend_file: str | None = None,
    ) -> dict[str, Any]:
        """
        The connection to BlenderAgent.

        status: whether a bridge answers, and whether this server started it (a headless one).
        start: start a headless bridge, on ``blend_file`` if given; refused while one answers.
        stop: stop the headless bridge this server started (never one opened by someone else).
        Live tools start a headless bridge by themselves when none answers, unless
        BLENDER_AGENT_AUTOSTART=0. A headless bridge has no window: use agent_snapshot, not the
        screenshot tools.
        """
        host, port = get_connection_params()
        if action == "status":
            return bridge_process.status()
        if action == "start":
            if bridge_process.running(host, port):
                current = bridge_process.status()
                owner = ("this server's headless bridge (pid {:d})".format(current["pid"])
                         if current["started_by_server"] else
                         "a bridge this server did not start (a BlenderAgent window, or one started by hand)")
                raise ValueError("A bridge already answers on port {:d}: {:s}. Stop it first.".format(port, owner))
            started = bridge_process.ensure_bridge(host, port, blend_file=blend_file)
            _ = bridge_process.take_notice()  # This answer says it all already.
            return {**bridge_process.status(), "started": started["started"]}
        stopped = bridge_process.stop_own_bridge()  # action == "stop"
        return {**bridge_process.status(), "stopped": stopped}
