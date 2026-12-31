# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""What a panel shows, without a window to show it in."""

from __future__ import annotations

__all__ = ("drawn",)

from types import SimpleNamespace
from typing import Any, final, override
from unittest import mock

import bpy


@final
class _Context:
    """Blender's context with a sidebar as wide as it mostly is."""

    region = SimpleNamespace(width=280)
    preferences = SimpleNamespace(system=SimpleNamespace(ui_scale=1.0))

    def __getattr__(self, name: str) -> Any:
        return getattr(bpy.context, name)


def drawn(panel: Any) -> list[tuple[str, Any]]:
    """What a panel shows: each call on its layout with its text, or the last thing it was given."""
    said: list[tuple[str, Any]] = []

    class Layout:
        def __getattr__(self, name: str) -> Any:
            def call(*args: Any, **given: Any) -> Layout | tuple[Layout, Layout]:
                said.append((name, given.get("text", args[-1] if args else "")))
                return (self, self) if name == "panel" else self

            return call

        @override
        def __setattr__(self, name: str, value: object) -> None:
            pass

    shown = mock.Mock(layout=Layout(), spec=["layout"])
    for name in dir(panel):
        if name.startswith("_draw"):  # what the panel's own drawing calls
            setattr(shown, name, getattr(panel, name).__get__(shown))
    panel.draw(shown, _Context())
    return said
