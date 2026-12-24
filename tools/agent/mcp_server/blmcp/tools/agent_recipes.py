# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Sequences of steps that worked, kept to be made again with other settings (``agent.recipes``).
"""

__all__ = (
    "register",
)

from typing import Any, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Recipes", readOnlyHint=True))
    def agent_recipes(name: str | None = None, query: str = "", steps: bool = False, step: int | None = None) -> dict[str, Any]:
        """
        The recipes there are: things made before that can be made again in one call with other
        settings. Look here before building something from nothing.

        Without arguments, or with words in ``query``: ``recipes``, each with ``name``, ``about``, its
        ``settings`` and their defaults, and what it ``makes`` (``objects``, ``size`` in metres, ``seconds``).
        With ``name``: that one, with its settings' ranges and its ``code``.

        With ``steps``: the numbered requests that worked in this Blender so far (the code you ran, and calls
        such as agent_create), to keep some of them with ``agent_recipe_save`` without sending the code again.
        With ``step``: one of them, with its ``code``.
        """
        return cast("dict[str, Any]", call_agent("recipes", {"name": name, "query": query, "steps": steps, "step": step}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Save Recipe", destructiveHint=False))
    def agent_recipe_save(
        name: str,
        about: str,
        steps: list[int] | None = None,
        code: str | None = None,
        settings: dict[str, Any] | None = None,
        edits: list[list[str]] | None = None,
        tags: list[str] | None = None,
        replace: bool = False,
        check: bool = True,
    ) -> dict[str, Any]:
        """
        Keep what worked as a recipe: made again in one call with other settings, by you, by a later
        session, or by the person from the Recipes panel. Offer this when something came out well.

        ``steps``: numbers from ``agent_recipes`` (``steps`` true), in order; or ``code``.

        ``settings``: what can be set, name -> default or {"default", "low", "high", "choices", "note", "type"}. The
        code reads each as a plain name. Where it has a line ``width = 2.0``, that is the default and the line is
        taken out: {"width": {"low": 1, "high": 6}} is enough. ``edits`` put a setting in place of a fixed number:
        [["size=2.0", "size=width"]] (add "ALL" as a third to replace every one). {"type": "OBJECT", "example":
        "Wall"} is an object to work on: the code uses the name as the object itself.

        It is tried first in a separate Blender: in an empty file, twice over, beside something it must
        not touch, and with each setting at the ends of its range. An error tells the line; nothing is kept
        then. So the code must make all it needs, name what it made instead of looping over
        ``bpy.data.objects``, and not clear the scene. ``warnings``: settings that change nothing, or fail at an
        end of their range: mend them and save again with ``replace``.
        """
        options = {"about": about, "steps": steps, "code": code, "settings": settings, "edits": edits, "tags": tags,
                   "replace": replace, "check": check}
        return cast("dict[str, Any]", call_agent("recipe_save", {
            "name": name, "options": {key: value for key, value in options.items() if value is not None}}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Make Recipe", destructiveHint=False))
    def agent_recipe_make(
        name: str | None = None,
        object: str | None = None,  # pylint: disable=redefined-builtin
        settings: dict[str, Any] | None = None,
        at: tuple[float, float, float] | None = None,
        turned: float = 0.0,
        force: bool = False,
    ) -> dict[str, Any]:
        """
        Make a recipe's thing, or change one that is there.

        ``name``: the recipe, made ``at`` a point (its own origin goes there; ``agent_find_space`` finds one),
        ``turned`` degrees about Z. ``object``: a thing a recipe made, or any part of it: it is made again where it
        stands with ``settings`` changed and the others as they were. Parts reworked by hand stop that, unless
        ``force`` gives them up.

        Returns ``object`` (the one object it is, or the Empty its parts hang on: move that), ``settings``, how
        many ``objects``, the ``size`` in metres and ``seconds``. When it fails, the file is as it was.
        """
        return cast("dict[str, Any]", call_agent("recipe_make", {
            "name": name, "object_name": object, "settings": settings, "at": None if at is None else list(at),
            "turned": turned, "force": force}))
