# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

r"""
Render the pictures the Materials panel offers its ready materials by (``agent.materials.READY``)::

    blender --background --factory-startup --python tools/agent/material_pictures.py -- \
        OUT_DIR [PART OF_PARTS] [NAME ...]

OUT_DIR is ``scripts/addons_core/agent_bridge/looks``. With PART and OF_PARTS (``0 4``), only each fourth, so
that four can run at once.
"""

import math
import sys
from pathlib import Path

import bmesh
import bpy
from agent import materials
from mathutils import Matrix, Vector

SIZE, SAMPLES = 128, 64


def stage() -> bpy.types.Object:
    """A block with a ball on it before a grey ground, lit from the side."""
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene

    def add(name: str, data: bpy.types.ID, at: tuple[float, float, float], to: tuple[float, float, float]
            | None = None):
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        obj.location = at
        if to is not None:
            obj.rotation_euler = (Vector(to) - Vector(at)).to_track_quat('-Z', 'Y').to_euler()
        return obj

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=0.035, segments=3, affect='EDGES', profile=0.5)
    bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=0.42,
                              matrix=Matrix.Translation((0.0, 0.0, 0.86)))
    mesh = bpy.data.meshes.new("Block")
    bm.to_mesh(mesh)
    bm.free()
    mesh.shade_smooth()
    mesh.set_sharp_from_angle(angle=math.radians(50.0))
    block = add("Block", mesh, (0.0, 0.0, 0.5))
    block.rotation_euler.z = 0.6
    ground = bpy.data.meshes.new("Ground")
    ground.from_pydata([(-9, -9, 0), (9, -9, 0), (9, 9, 0), (-9, 9, 0)], [], [(0, 1, 2, 3)])
    grey = bpy.data.materials.new("Ground")
    grey.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.1, 0.105, 0.115, 1.0)
    ground.materials.append(grey)
    add("Ground", ground, (0.0, 0.0, 0.0))
    camera = bpy.data.cameras.new("Camera")
    camera.lens = 88.0
    scene.camera = add("Camera", camera, (0.0, -5.2, 2.5), (0.0, 0.0, 0.84))
    for at, energy, size, colour in (((-3.0, -3.0, 4.0), 260.0, 2.0, (1.0, 0.95, 0.88)),
                                     ((3.5, -1.5, 2.2), 70.0, 2.5, (0.8, 0.9, 1.0)), ((1.0, 4.0, 3.5), 220.0, 1.5,
                                                                                      (1.0, 1.0, 1.0))):
        light = bpy.data.lights.new("Light", 'AREA')
        light.energy, light.size, light.color = energy, size, colour
        add("Light", light, at, (0.0, 0.0, 0.7))
    world = bpy.data.worlds.new("World")
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.62, 0.7, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.35
    scene.world = world
    render = scene.render
    render.engine = 'CYCLES'
    render.resolution_x = render.resolution_y = SIZE
    render.image_settings.color_mode = 'RGB'
    render.image_settings.compression = 100
    scene.cycles.samples, scene.cycles.use_denoising = SAMPLES, True
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    return block


def main() -> None:
    folder, *rest = sys.argv[sys.argv.index("--") + 1:]
    part, parts = 0, 1
    if len(rest) >= 2 and rest[0].isdigit():
        part, parts = int(rest[0]), int(rest[1])
        rest = rest[2:]
    block = stage()
    scene = bpy.context.scene
    scene.render.threads_mode, scene.render.threads = ('FIXED', 1) if parts > 2 else ('AUTO', 0)
    for name in (rest or list(materials.READY))[part::parts]:
        made = materials.make(name, on=block)
        scene.render.filepath = str(Path(folder).absolute() / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        bpy.data.materials.remove(bpy.data.materials[made["material"]])


main()
