# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave operators and collections untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportUnusedCallResult=false
# pyright: reportImplicitRelativeImport=false

"""
Take the pictures of the guide (``doc/agent/guide.md``) again, after the panels or what they make changed. It goes
through the guide's steps in Blender's own window, by the same buttons::

    python3 tools/agent/guide_pictures.py                 all of them
    python3 tools/agent/guide_pictures.py building shots  some of them

This needs Linux with ``xvfb-run`` and ImageMagick's ``import``. It runs the installed build with this source's scripts.
"""

import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

SOURCE = Path(__file__).resolve().parents[2]
IMAGES = SOURCE / "doc" / "agent" / "img"
SIZE = (1440, 900)
#: What a step waits for: how long, in seconds, or until the shaders and the light have settled.
Steps = Iterator[float]


# -- In Blender -----------------------------------------------------------------------------------


def view() -> tuple[Any, Any, Any]:
    """The window, its 3D view, and the view's sidebar."""
    import bpy

    window = bpy.context.window_manager.windows[0]
    area = max((each for each in window.screen.areas if each.type == 'VIEW_3D'), key=lambda each: each.width)
    return window, area, next(region for region in area.regions if region.type == 'UI')


def press(name: str, *how: str, **settings: Any) -> None:
    """Press a button in the sidebar."""
    import bpy

    window, area, sidebar = view()
    with bpy.context.temp_override(window=window, screen=window.screen, area=area, region=sidebar):
        done = getattr(bpy.ops.agent_bridge, name)(*how, **settings)
    if done == {'CANCELLED'}:
        raise RuntimeError(f"{name} did nothing")


def panels(*wanted: str) -> None:
    """Open the sidebar at the toolkit's tab, with only some of its panels unfolded."""
    import bpy

    view()[1].spaces.active.show_region_ui = True
    for name in dir(bpy.types):
        panel: Any = getattr(bpy.types, name)
        if name.startswith("AGENT_BRIDGE_PT_") and getattr(panel, "bl_category", "") == "Agent":
            options = set(getattr(panel, "bl_options", ())) - {'DEFAULT_CLOSED'}
            bpy.utils.unregister_class(panel)
            panel.bl_options = options | (set() if name.removeprefix("AGENT_BRIDGE_PT_") in wanted else {'DEFAULT_CLOSED'})
            bpy.utils.register_class(panel)


def empty() -> None:
    """Delete what a new file has."""
    import bpy

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)


def alone() -> None:
    """Let the 3D view fill the window."""
    import bpy

    window, area, _ = view()
    with bpy.context.temp_override(window=window, screen=window.screen, area=area):
        bpy.ops.screen.screen_full_area()


def look_from(yaw: float, pitch: float, near: float = 1.0) -> None:
    """Turn the view: degrees round from the front, and down from level."""
    from math import radians

    from mathutils import Euler

    region: Any = view()[1].spaces.active.region_3d
    region.view_rotation = Euler((radians(90.0 - pitch), 0.0, radians(yaw))).to_quaternion()
    region.view_distance *= near


def start() -> Steps:
    panels("create")
    yield 2.0


def building() -> Steps:
    import bpy

    alone()
    empty()
    panels("made")
    yield 1.0
    press("create", kind="BUILDING")
    made = bpy.context.active_object.agent_made.building
    made.floors, made.roof = 4, "MANSARD"
    yield 2.0


def landscape() -> Steps:
    import bpy

    alone()
    empty()
    panels("landscape")
    given: Any = bpy.context.scene.agent_landscape
    given.kind, given.size, given.villages, given.roads, given.seed = "HILLS", 400.0, 1, 2, 4
    yield 1.0
    press("landscape")
    view()[1].spaces.active.shading.type = 'RENDERED'
    look_from(35.0, 32.0, 0.62)
    yield 45.0


def shots() -> Steps:
    alone()
    empty()
    panels("light_camera")
    yield 1.0
    press("create", kind="ROOM")
    press("light", mood="COZY")
    yield 1.0
    press("shots", 'INVOKE_DEFAULT')
    yield 45.0
    for _ in range(4):  # their small pictures are loaded as the panel is drawn
        yield 2.0
    press("shot_take", number=1)
    yield 3.0
    view()[1].spaces.active.shading.type = 'RENDERED'
    yield 90.0


def character() -> Steps:
    import bpy

    alone()
    empty()
    panels("made")
    scene: Any = bpy.context.scene
    yield 1.0
    press("create", kind="CHARACTER")
    clothes = scene.agent_create.garment
    for kind, colour in (("TOP", (0.75, 0.74, 0.7)), ("SKIRT", (0.05, 0.1, 0.24))):
        clothes.kind, clothes.colour = kind, colour
        press("create", kind="GARMENT")
    press("create", kind="HAIR")
    view()[1].spaces.active.shading.type = 'MATERIAL'
    look_from(25.0, 8.0)
    yield 30.0


#: The pictures, by name, with the steps to each.
PICTURES: dict[str, Callable[[], Steps]] = {
    "start": start, "building": building, "landscape": landscape, "shots": shots, "character": character}


def drive(name: str) -> None:
    """In Blender: take one picture, then quit."""
    import addon_utils
    import bpy

    # This source's toolkit and panels, not those of the install.
    addon_utils.disable("agent_bridge")
    for module in [each for each in sys.modules if each.split(".")[0] in {"agent", "agent_bridge"}]:
        del sys.modules[module]
    sys.path[:0] = [str(SOURCE / "scripts" / "modules"), str(SOURCE / "scripts" / "addons_core")]
    addon_utils.enable("agent_bridge", default_set=True)
    preferences: Any = bpy.context.preferences.view
    preferences.show_splash = preferences.show_tooltips = False
    steps = PICTURES[name]()

    def tab() -> None:
        """Open the toolkit's tab; the sidebar has its tabs once it was drawn."""
        view()[2].active_panel_category = "Agent"

    def step() -> float | None:
        try:
            wait = next(steps, None)
            if wait is not None:
                bpy.app.timers.register(tab, first_interval=wait / 2.0)
            for area in view()[0].screen.areas:
                area.tag_redraw()
            if wait is not None:
                return wait
            subprocess.run(["import", "-window", "root", str(IMAGES / f"guide_{name}.png")], check=True)
            print("took", name, flush=True)
        except Exception as error:  # noqa: BLE001 (else its window stays for ever)
            print(f"{name}: {type(error).__name__}: {error}", flush=True)
        os._exit(0)

    bpy.app.timers.register(step, first_interval=2.0)


# -- Outside --------------------------------------------------------------------------------------


def main(names: list[str]) -> int:
    unknown = set(names) - PICTURES.keys()
    if unknown:
        raise SystemExit(f"no picture {', '.join(sorted(unknown))}: there are {', '.join(PICTURES)}")
    from agent_paths import BLENDER

    failed = 0
    for name in names or PICTURES:
        with tempfile.TemporaryDirectory() as folder:
            done = subprocess.run(
                ["xvfb-run", "-a", "-s", f"-screen 0 {SIZE[0]}x{SIZE[1]}x24", BLENDER, "--factory-startup",
                 "--gpu-backend", "opengl", "--window-geometry", "0", "0", *map(str, SIZE), "--python", __file__, "--", name],
                check=False, capture_output=True, text=True, env={**os.environ, "BLENDER_USER_RESOURCES": folder})
        said = [line for line in done.stdout.splitlines() if line.startswith((f"took {name}", f"{name}: "))]
        print(*(said or [f"{name}: {done.stdout[-1500:]}{done.stderr[-500:]}"]), sep="\n")
        failed += said != [f"took {name}"]
    return failed


if __name__ == "__main__":
    if "bpy" in sys.modules:
        drive(sys.argv[-1])
    else:
        sys.exit(main(sys.argv[1:]))
