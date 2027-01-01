# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false

"""What the tests of ``agent.hand`` that look at pictures share: an empty scene, a few things in it, and how they step and see."""

import unittest
import unittest.mock
from typing import Any, override

import bpy
import numpy as np
from agent import hand, image
from agent._memory_left import memory_left
from agent.hand import _eyes
from agent.hand._work import history

SIZE = 400


def empty() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for group in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.armatures, bpy.data.worlds):
        for entry in list(group):
            group.remove(entry)
    for key in [key for key in dict(bpy.context.scene.items()) if key.startswith("agent_hand")]:
        del bpy.context.scene[key]
    bpy.context.scene.compositing_node_group = None
    history.clear()
    _eyes.forget()


def ball(name: str = "Ball", at: tuple[float, float, float] = (0.0, 0.0, 0.0), radius: float = 1.0) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=radius, location=at)
    obj = bpy.context.object
    assert obj is not None
    obj.name = name
    return obj


def plane(name: str = "Ground", size: float = 20.0, cuts: int = 80) -> bpy.types.Object:
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=cuts, y_subdivisions=cuts, size=size)
    obj = bpy.context.object
    assert obj is not None
    obj.name = name
    return obj


def places(obj: bpy.types.Object) -> Any:
    """The vertices in the world."""
    mesh = obj.data
    flat = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", flat)
    matrix = np.array(obj.matrix_world)
    return flat.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def shown(told: dict[str, Any]) -> Any:
    """The picture of an answer, rows from the top."""
    return image.read(told["picture"], origin="TOP")


class Case(unittest.TestCase):
    left: int | None = None

    @override
    def setUp(self) -> None:
        empty()
        self.left = memory_left()

    def do(self, *steps: dict[str, Any], **options: Any) -> dict[str, Any]:
        options.setdefault("draw", False)
        return hand.do(list(steps), **options)

    def canvas(self, across: float = 4.0, view: str = "front", at: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> str:
        return str(hand.look(view=view, at=at, across=across, size=SIZE)["view"])

    def seen(self, view: str | None = None, mode: str = "LIT", **options: Any) -> Any:
        if view is not None:
            options["view"] = view
        # How finely it is drawn goes by the memory left: that of one moment for all of a test, or two pictures of the same differ along every edge.
        with unittest.mock.patch.object(hand, "memory_left", return_value=self.left):
            return shown(hand.look(mode=mode, grid=False, **options))[..., :3]

    def hewn(self, **options: Any) -> bpy.types.Object:
        view = self.canvas(across=40.0)
        _ = self.do({"do": "form", "profile": "FLAT", "outline": [[100, 300], [110, 120], [180, 90], [300, 110], [310, 300]], "thick": 120, "smooth": False, "name": "Cliff"},
                    {"do": "rock", "on": "Cliff", "size": 60, **options}, view=view)
        return bpy.data.objects["Cliff"]
