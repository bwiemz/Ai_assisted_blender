# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Landscape panel (3D view sidebar, "Agent" tab): pick a land, a climate and what is in it, and
press Build (``agent.landscape``). Another panel button digs a cave on its own.
"""

# No ``from __future__ import annotations``: Blender reads the operators' property annotations
# as the property objects themselves.

__all__ = (
    "classes",
    "register",
    "unregister",
)

from typing import Any

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

_KINDS = (
    ("ALPINE", "Alpine", "High ranges between broad valleys"),
    ("MOUNTAINS", "Mountains", "Sharp crests all over"),
    ("HILLS", "Hills", "Soft, rolling land"),
    ("CANYON", "Canyon", "A tableland cut by a branching canyon"),
    ("PLATEAU", "Plateau", "Flat-topped mesas in steps"),
    ("BADLANDS", "Badlands", "Bare hills cut by gullies"),
    ("DUNES", "Dunes", "Wind-blown sand"),
    ("VOLCANO", "Volcano", "A cone with a crater"),
    ("ISLANDS", "Islands", "An archipelago, sea all round"),
    ("COAST", "Coast", "Bays, headlands and cliffs, the sea to the south"),
)
_CLIMATES = (
    ("TEMPERATE", "Temperate", "Broad-leaved forest, pines higher up"),
    ("TROPICAL", "Tropical", "Jungle and palms"),
    ("SAVANNA", "Savanna", "Tall dry grass and acacias"),
    ("ARID", "Arid", "Desert, with green along the water"),
    ("MEDITERRANEAN", "Mediterranean", "Dry shrubs and grassland"),
    ("BOREAL", "Boreal", "Pine forest below snowy heights"),
    ("ARCTIC", "Arctic", "Tundra, snow and ice"),
)
_BIOMES = (
    ("FOREST", "Forest", "Oaks, birches and ferns"),
    ("TAIGA", "Taiga", "Pines"),
    ("MEADOW", "Meadow", "Grass and flowers"),
    ("GRASSLAND", "Grassland", "Open grass with a few trees"),
    ("SHRUBLAND", "Shrubland", "Dry bushes"),
    ("SAVANNA", "Savanna", "Tall dry grass and acacias"),
    ("DESERT", "Desert", "Sand, cacti and dry bushes"),
    ("JUNGLE", "Jungle", "Tall trees, palms and ferns"),
    ("SWAMP", "Swamp", "Reeds and dead trees"),
    ("TUNDRA", "Tundra", "Boulders and low growth"),
    ("SNOW", "Snow", "Snow and boulders"),
    ("AUTUMN", "Autumn", "Woods in red and gold"),
    ("BLOSSOM", "Blossom", "Cherry trees in flower"),
    ("MUSHROOM", "Mushroom", "Giant mushrooms"),
    ("CRYSTAL", "Crystal", "Glowing crystals"),
    ("VOLCANIC", "Volcanic", "Black rock and ash"),
    ("BADLANDS", "Badlands", "Red rock and dust"),
)
_DETAIL = (
    ("LOW", "Low", "66 thousand vertices, for trying things out"),
    ("MEDIUM", "Medium", "263 thousand vertices"),
    ("HIGH", "High", "1 million vertices: about half a minute"),
    ("ULTRA", "Ultra", "4 million vertices: a minute or more, and some gigabytes of memory"),
)


class AGENT_BRIDGE_PG_landscape(bpy.types.PropertyGroup):  # type: ignore[misc]
    """What the panel asks for, kept in the scene"""

    kind: EnumProperty(name="Land", items=_KINDS, default="ALPINE",  # type: ignore[valid-type]
                       description="The shape of the land")
    size: FloatProperty(name="Size", default=512.0, min=20.0, max=20000.0, soft_max=4000.0,  # type: ignore[valid-type]
                        unit='LENGTH', description="How wide the land is")
    relief: FloatProperty(name="Relief", default=0.0, min=0.0, max=10000.0, unit='LENGTH',  # type: ignore[valid-type]
                          description="From the lowest point, or the sea, to the highest; 0: what suits the land")
    detail: EnumProperty(name="Detail", items=_DETAIL, default="MEDIUM",  # type: ignore[valid-type]
                         description="How fine the ground's mesh is")
    choose: BoolProperty(name="Choose Biomes", default=False,  # type: ignore[valid-type]
                         description="Pick the biomes yourself, sharing the land evenly, in place of a climate's own")
    climate: EnumProperty(name="Climate", items=_CLIMATES, default="TEMPERATE",  # type: ignore[valid-type]
                          description="Its biomes change with height, water and the lee of the hills")
    biomes: EnumProperty(name="Biomes", items=_BIOMES, options={'ENUM_FLAG'},  # type: ignore[valid-type]
                         default={"FOREST", "MEADOW"}, description="Shift-click for several")
    rivers: IntProperty(name="Rivers", default=3, min=0, max=60,  # type: ignore[valid-type]
                        description="At most: they run where the land drains")
    lakes: IntProperty(name="Lakes", default=2, min=0, max=60,  # type: ignore[valid-type]
                       description="At most: they fill the land's hollows")
    waterfalls: IntProperty(name="Waterfalls", default=2, min=0, max=60,  # type: ignore[valid-type]
                            description="At most: they fall where a river runs steepest")
    caves: IntProperty(name="Caves", default=1, min=0, max=8,  # type: ignore[valid-type]
                       description="At most: they open in the hillsides")
    density: FloatProperty(name="Plants", default=1.0, min=0.0, max=10.0, soft_max=3.0,  # type: ignore[valid-type]
                           description="How thickly plants and rocks stand; 0: none")
    seed: IntProperty(name="Seed", default=0, min=0,  # type: ignore[valid-type]
                      description="Another number, another land")
    sky: BoolProperty(name="Sun and Sky", default=True,  # type: ignore[valid-type]
                      description="Also add a sun, and give the scene a new world with a sky")
    replace: BoolProperty(name="Replace the Last", default=True,  # type: ignore[valid-type]
                          description="Take away the landscape of this name built before. What you added to its "
                                      "collection stays")
    name: StringProperty(name="Name", default="Landscape",  # type: ignore[valid-type]
                         description="The name of its collection")


class _Slow:
    """An operator that builds in Object Mode, with a waiting cursor."""

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != 'OBJECT':
            cls.poll_message_set("Only in Object Mode")  # type: ignore[attr-defined]
            return False
        return True

    def _show(self, context: bpy.types.Context, names: "list[str]", reach: float) -> None:
        """Select the objects, look at them, and see as far as they go."""
        layer = context.view_layer
        layer.update()  # until then it lists what was removed, and not what was added
        for obj in layer.objects.selected:
            obj.select_set(False)
        for name in names:
            obj = layer.objects.get(name)
            if obj is not None:
                obj.select_set(True)
                layer.objects.active = obj
        space = context.space_data
        if isinstance(space, bpy.types.SpaceView3D):
            space.clip_end = max(space.clip_end, 6.0 * reach)
            window = next((r for r in context.area.regions if r.type == 'WINDOW'), None)
            if window is not None:
                with context.temp_override(region=window):
                    bpy.ops.view3d.view_selected()


class AGENT_BRIDGE_OT_landscape(_Slow, bpy.types.Operator):  # type: ignore[misc]
    """Build the landscape. It takes some seconds, longer with more detail"""

    bl_idname = "agent_bridge.landscape"
    bl_label = "Build Landscape"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        given: Any = context.scene.agent_landscape
        if given.choose and not given.biomes:
            self.report({'ERROR'}, "Pick a biome, or let the climate choose")
            return {'CANCELLED'}
        context.window.cursor_set('WAIT')
        try:
            made = landscape.build(
                given.kind, size=given.size, detail=given.detail, relief=given.relief or None, climate=given.climate,
                biomes=[name for name, _, _ in _BIOMES if name in given.biomes] if given.choose else None,
                rivers=given.rivers, lakes=given.lakes, waterfalls=given.waterfalls, caves=given.caves,
                density=given.density, seed=given.seed, sky=given.sky, name=given.name.strip() or "Landscape",
                replace=given.replace)
        except (MemoryError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory: less detail needs less")
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT')
        self._show(context, [made["terrain"]], given.size)
        for note in made["notes"]:
            self.report({'INFO'}, note)
        self.report({'INFO'}, f"Built {made['collection']} in {made['seconds']:.0f} s: "
                              f"{sum(made['plants'].values()):,} plants and rocks")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_cave(_Slow, bpy.types.Operator):  # type: ignore[misc]
    """Dig a cave: chambers, tunnels, dripstones and a pool, on its own at the origin"""

    bl_idname = "agent_bridge.cave"
    bl_label = "Dig Cave"
    bl_options = {'REGISTER', 'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    size: FloatProperty(name="Size", default=60.0, min=5.0, max=2000.0, soft_max=300.0,  # type: ignore[valid-type]
                        unit='LENGTH', description="From the first chamber to the farthest")
    chambers: IntProperty(name="Chambers", default=5, min=1, max=60)  # type: ignore[valid-type]
    tunnel: FloatProperty(name="Tunnel Half Width", default=2.5, min=0.5, max=50.0,  # type: ignore[valid-type]
                          unit='LENGTH')
    entrances: IntProperty(name="Entrances", default=1, min=0, max=8)  # type: ignore[valid-type]
    formations: FloatProperty(name="Dripstones", default=0.5, min=0.0, max=2.0)  # type: ignore[valid-type]
    water: BoolProperty(name="Pool", default=True)  # type: ignore[valid-type]
    lights: BoolProperty(name="Lights", default=True)  # type: ignore[valid-type]
    seed: IntProperty(name="Seed", default=0, min=0)  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        try:
            made = landscape.dig(size=self.size, chambers=self.chambers, tunnel=self.tunnel, entrances=self.entrances,
                                 formations=self.formations, water=self.water, lights=self.lights, seed=self.seed)
        except (MemoryError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory: a smaller size needs less")
            return {'CANCELLED'}
        self._show(context, [made["cave"]], self.size)
        return {'FINISHED'}


class AGENT_BRIDGE_PT_landscape(bpy.types.Panel):  # type: ignore[misc]
    """Mountains to islands, with rivers, waterfalls, caves, biomes and plants"""

    bl_idname = "AGENT_BRIDGE_PT_landscape"
    bl_label = "Landscape"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_order = 4
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def draw(self, context: bpy.types.Context) -> None:
        given = context.scene.agent_landscape
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        column = layout.column()
        for name in ("kind", "size", "relief", "detail"):
            column.prop(given, name)
        column = layout.column()
        if not given.choose:
            column.prop(given, "climate")
        column.prop(given, "choose")
        if given.choose:
            grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            grid.use_property_split = False
            grid.prop(given, "biomes")
        column = layout.column(align=True)
        for name in ("rivers", "lakes", "waterfalls", "caves"):
            column.prop(given, name)
        column = layout.column()
        for name in ("density", "seed", "name", "sky", "replace"):
            column.prop(given, name)
        layout.operator(AGENT_BRIDGE_OT_landscape.bl_idname, icon='WORLD_DATA')
        layout.operator(AGENT_BRIDGE_OT_cave.bl_idname, text="Dig a Separate Cave", icon='MESH_CIRCLE')


classes = (
    AGENT_BRIDGE_PG_landscape,
    AGENT_BRIDGE_OT_landscape,
    AGENT_BRIDGE_OT_cave,
    AGENT_BRIDGE_PT_landscape,
)


def register() -> None:
    bpy.types.Scene.agent_landscape = PointerProperty(type=AGENT_BRIDGE_PG_landscape)


def unregister() -> None:
    del bpy.types.Scene.agent_landscape
