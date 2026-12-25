# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The last step of a generation, run by ``agent_generator.run`` in a background Blender: from the
job's ``model.glb`` to ``model.blend``, which ``agent.generate.load`` appends in a moment.
"""

from __future__ import annotations

__all__ = ("main",)

import json
import sys
from pathlib import Path
from typing import Any, cast

import bpy

from . import ingest, job
from .ingest.pipeline import STEPS

#: Done here, with the directions the generator is known to use, not guessed.
_DONE = ("import", "clean", "normalize")


def _raw(obj: bpy.types.Object, height: float | None, kind: str) -> list[str]:
    """Stand it on the ground, its front to -Y: the generator's pictures are taken as its front. What to tell of it."""
    # A model of a picture taken from above leans by as much as the camera looked down. (A figure has no walls to tell.)
    turned = 0.0 if kind == "CHARACTER" else float(ingest.upright(obj)["turned"])
    _ = ingest.normalize(obj, kind="PROP", up="+Z", forward="-Y", height=height)
    return [f"set upright: it leaned {turned:.0f} degrees to its front, as the picture was taken from above"] if turned else []


def _facts(objects: list[bpy.types.Object], main: bpy.types.Object) -> dict[str, Any]:
    bpy.context.view_layer.update()  # its dimensions are those of the last update
    mesh = cast(bpy.types.Mesh, main.data)
    return {"objects": [obj.name for obj in objects], "object": main.name, "faces": len(mesh.polygons),
            "size": [round(side, 4) for side in main.dimensions]}


def _finish(folder: Path, options: dict[str, Any]) -> dict[str, Any]:
    name, height = str(options["name"]), cast("float | None", options["height"])
    job.progress(0.05, "Opening it in Blender")
    source = ingest.import_mesh(folder / "model.glb", name=name)
    if options["finish"] == "RAW":
        job.progress(0.4, "Placing it")
        warnings = _raw(source, height, options["kind"])
        found, failed = [source], None
        main = source
    else:
        job.progress(0.1, "Cleaning the mesh")
        _ = ingest.clean(source)
        warnings = _raw(source, height, options["kind"])
        steps = [step for step in STEPS if step not in _DONE]
        job.progress(0.2, "Rebuilding it for games: this takes minutes")
        done = ingest.ingest(source, out_dir=str(folder / "textures"), kind=options["kind"],
                             target_faces=options["target_faces"], steps=steps, name=name)
        failed = done["failed_step"]
        warnings += [str(warning) for warning in done["warnings"]]
        main = done["object"]
        if failed is not None:
            warnings.append(f"stopped at {failed}: {done['steps'][failed]['error']}; it is as it was before that step")
        found = [part for part in done["parts"]] or [main]
        rig = bpy.data.objects.get(f"{name}_rig")
        if rig is not None:
            found.append(rig)
        if main is not source:  # the dense mesh stays in model.glb: the result takes its name
            bpy.data.objects.remove(source)
            main.name = name
    job.progress(0.9, "Saving it")
    for image in bpy.data.images:  # one file to append, whole
        if image.source == 'FILE' and image.packed_file is None and image.has_data:
            image.pack()
    _ = job.save(found, str(folder / "model.blend"))
    return {**_facts(found, main), "blend": str(folder / "model.blend"), "warnings": warnings, "failed_step": failed}


def main(argument: str) -> None:
    """Finish the job in the folder ``argument``; exits with 1 when it cannot."""
    folder = Path(argument)
    options = json.loads((folder / "job.json").read_text(encoding="utf-8"))["options"]
    bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
    try:
        found = _finish(folder, options)
    except Exception as error:  # noqa: BLE001 (its last line is what the job shows)
        print(f"{type(error).__name__}: {error}", flush=True)
        sys.exit(1)
    _ = (folder / "finished.json").write_text(json.dumps(found, indent=1), encoding="utf-8")
