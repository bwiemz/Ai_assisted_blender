# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
The Landscape panel (3D view sidebar, "Agent" tab): pick a kind of land, or paint a map of one, a climate
and what is in it, and press Build (``agent.landscape``). The season and the hour change at once. In the
panels under it one part of the land is made anew or locked, the ground is shaped in layers, and footpaths
are laid and shown to be walkable or not. Another button digs a cave on its own.
"""

# No ``from __future__ import annotations``: Blender reads the operators' property annotations
# as the property objects themselves.

__all__ = (
    "classes",
    "register",
    "unregister",
)

import json
import math
from typing import Any

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from .framing import bring_into_view
from .styles_panel import Styles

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
_KINDS_BESIDE = (("SAME", "The Same", "The kind of land it is itself"), None, *_KINDS)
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


_HOUSES = (
    ("COTTAGE", "Cottages", "Low, plain houses"),
    ("VICTORIAN", "Victorian", "Tall windows and cornices"),
    ("GOTHIC", "Gothic", "Pointed arches"),
    ("EAST_ASIAN", "East Asian", "Timber posts and tiled eaves"),
    ("MODERN", "Modern", "Glass and flat roofs"),
    ("INDUSTRIAL", "Industrial", "Brick piers and roller doors"),
    ("MEDITERRANEAN", "Mediterranean", "Pale plaster, arches and clay tiles"),
    ("TIMBER_FRAMED", "Timber Framed", "Dark beams, plaster and steep roofs"),
    ("DESERT_TOWN", "Desert Town", "Mud brick and flat roofs"),
    ("NEON_CITY", "Neon City", "Dark towers and glowing signs"),
    ("NORDIC", "Nordic", "Painted boards and white trim"),
    ("BRICK_TERRACE", "Brick Terrace", "Tall brick houses, wall to wall"),
    ("OLD_JAPAN", "Old Japan", "White plaster under grey tiled eaves"),
    ("ART_DECO", "Art Deco", "Pale ribbed fronts, stepped at the top"),
    ("DARK_GOTHIC", "Dark Gothic", "Black stone and pointed arches"),
)
_PARTS = (
    ("LAND", "The Ground, Again", "The same lie of the land, with other ridges and hollows, and new plants on it"),
    ("PLANTS", "The Plants, Again", "Others on the same ground"),
    ("VILLAGES", "The Villages, Again", "Their houses and lanes laid out another way"),
    None,
    ("MOUNTAINS", "Mountains", "Mountains there, on the lie of the land round them"),
    ("HILLS", "Hills", "Rolling hills there"),
    ("PLAINS", "Plains", "Nearly flat land there"),
    ("PLATEAU", "Plateau", "A high, flat top there"),
    ("VILLAGE", "A Village", "Houses and lanes there, if it is level enough"),
    None,
    *_BIOMES,
)
_LAYERS_OF = (
    ("SCULPTED", "To Sculpt In", "An empty layer: what you sculpt from now on goes into it"),
    None,
    ("MOUNTAINS", "Mountains", "Mountains there, on the lie of the land round them"),
    ("HILLS", "Hills", "Rolling hills there"),
    ("PLAINS", "Plains", "Nearly flat land there"),
    ("PLATEAU", "Plateau", "A high, flat top there"),
    None,
    ("RAISE", "Raise", "The ground there higher"),
    ("LOWER", "Lower", "The ground there lower"),
    ("SMOOTH", "Smooth", "The ground there smoother"),
    ("TERRACES", "Terraces", "The ground there cut into terraces"),
    ("LEVEL", "Level", "The ground there flat, to build on: at this height, or its mean height"),
)
_PATHS_TO = (
    ("BEST", "The Best Places", "The caves, waterfalls, summits, lakes and villages that nothing leads to yet, and what you "
                                "put on the land"),
    ("SELECTED", "Selected Objects", "What is selected, from the nearest road or path"),
    ("CURSOR", "The 3D Cursor", "Where the 3D cursor is, from the nearest road or path"),
    ("CURVE", "Along a Curve", "One path along the active curve"),
)
#: Why plants stand wrong, as ``landscape.survey`` has it.
_MISPLACED = {"OFF_GROUND": "in the air or the ground", "WATER": "in the water", "STEEP": "on ground too steep",
              "ROAD": "on roads or at doors", "CLIMATE": "where they do not live"}
_SIDES = (
    ("NORTH", "North", "Along Y"),
    ("WEST", "West", "Against X"),
    ("EAST", "East", "Along X"),
    ("SOUTH", "South", "Against Y"),
)
_RECORD = "agent_landscape"  # agent.landscape._make.LANDSCAPE, without importing the package
_SUN = "agent_daylight"  # agent.landscape.sky.RECORD
_LOCKS, _LAYERS, _PATH = "agent_locks", "agent_layers", "agent_path"  # agent.landscape._own's


def _landscape(context: bpy.types.Context) -> "bpy.types.Collection | None":
    """The landscape meant: the active object's, or the only one."""
    there = [c for c in bpy.data.collections if _RECORD in c and c.library is None]
    active = context.object
    return next((c for c in there if active is not None and c.all_objects.get(active.name) == active),
                there[0] if len(there) == 1 else None)


def _month_changed(self: "AGENT_BRIDGE_PG_landscape", _context: bpy.types.Context) -> None:
    if any(_RECORD in c for c in bpy.data.collections):
        from agent import landscape

        try:
            landscape.season(self.month)
        except ValueError:
            pass  # one from before landscapes had seasons


def _sun(scene: bpy.types.Scene) -> bool:
    return any(_SUN in obj for obj in scene.objects if obj.type == 'LIGHT')


def _hour_changed(self: "AGENT_BRIDGE_PG_landscape", context: bpy.types.Context) -> None:
    if _sun(context.scene):
        from agent import landscape

        landscape.daylight(self.hour)


def _kept(home: bpy.types.Collection | None, key: str) -> list[dict[str, Any]]:
    """The locked areas or the layers a landscape's collection holds."""
    return [] if home is None else json.loads(str(home.get(key, "[]")))


def _goes_round(_self: object, obj: bpy.types.Object) -> bool:
    return obj.type in ('CURVE', 'MESH', 'EMPTY') and "agent_field" not in obj


class AGENT_BRIDGE_PG_landscape(bpy.types.PropertyGroup):  # type: ignore[misc]
    """What the panel asks for, kept in the scene"""

    source: EnumProperty(name="From", default="KIND", items=(  # type: ignore[valid-type]
        ("KIND", "A Kind of Land", "The land's shape is made up"),
        ("MAP", "A Painted Map", "You paint where the mountains, rivers, forests and roads go")))
    map_land: PointerProperty(type=bpy.types.Image)  # type: ignore[valid-type]
    map_cover: PointerProperty(type=bpy.types.Image)  # type: ignore[valid-type]
    map_sheet: PointerProperty(type=bpy.types.Object)  # type: ignore[valid-type]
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
    villages: IntProperty(name="Villages", default=0, min=0, max=40,  # type: ignore[valid-type]
                          description="At most: they stand where the land is level and near water")
    houses: IntProperty(name="Houses Each", default=14, min=0, max=200)  # type: ignore[valid-type]
    roads: IntProperty(name="Roads Out", default=0, min=0, max=12,  # type: ignore[valid-type]
                       description="How many roads lead out to the edge of the land")
    house_style: EnumProperty(name="Houses", items=Styles(_HOUSES).items(), default=0,  # type: ignore[valid-type]
                              description="The style of the villages' houses, or one of your own")
    paths: IntProperty(name="Footpaths", default=0, min=0, max=24,  # type: ignore[valid-type]
                       description="At most: they lead to its caves, waterfalls, summits and lakes")
    month: FloatProperty(name="Month", default=7.0, min=1.0, max=12.9, step=10, precision=1,  # type: ignore[valid-type]
                         update=_month_changed, description="1: January, 7: July. It snows, leaves turn and fall, as "
                                                            "far as the climate has seasons")
    hour: FloatProperty(name="Hour", default=16.0, min=0.0, max=24.0, step=10, precision=1,  # type: ignore[valid-type]
                        update=_hour_changed, description="Where the sun stands, and the moon at night")
    density: FloatProperty(name="Plants", default=1.0, min=0.0, max=10.0, soft_max=3.0,  # type: ignore[valid-type]
                           description="How thickly plants and rocks stand; 0: none")
    ecology: FloatProperty(name="Ecology", default=1.0, min=0.0, max=1.0, subtype='FACTOR',  # type: ignore[valid-type]
                           description="How much what grows minds its place and its neighbours: old trees within a wood and "
                                       "young ones along its border, ferns in the shade, reeds in the shallows, and between "
                                       "a desert and a forest what grows between them in nature")
    transition: FloatProperty(name="Transitions", default=0.0, min=0.0, soft_max=200.0, subtype='DISTANCE',  # type: ignore[valid-type]
                              description="How wide one biome goes over into the next; 0: as the climate has it")
    surveyed: StringProperty(options={'HIDDEN'})  # type: ignore[valid-type]
    seed: IntProperty(name="Seed", default=0, min=0,  # type: ignore[valid-type]
                      description="Another number, another land")
    sky: BoolProperty(name="Sun and Sky", default=True,  # type: ignore[valid-type]
                      description="Also add a sun, and give the scene a new world with a sky")
    replace: BoolProperty(name="Replace the Last", default=True,  # type: ignore[valid-type]
                          description="Take away the landscape of this name built before. What you added to its "
                                      "collection stays")
    name: StringProperty(name="Name", default="Landscape",  # type: ignore[valid-type]
                         description="The name of its collection")
    part: EnumProperty(name="Make", items=_PARTS, default="PLANTS",  # type: ignore[valid-type]
                       description="What to make anew in the area, or what to turn it into")
    part_round: PointerProperty(name="Area", type=bpy.types.Object, poll=_goes_round,  # type: ignore[valid-type]
                                description="A closed curve, a mesh or an empty whose outline from above is the area; "
                                            "without one it is a circle round the 3D cursor")
    beside: EnumProperty(name="Land", items=_KINDS_BESIDE, default="SAME",  # type: ignore[valid-type]
                         description="The shape of the new land")
    layer: EnumProperty(name="Layer", items=_LAYERS_OF, default="RAISE",  # type: ignore[valid-type]
                        description="What to lay over the ground of the area")
    layer_height: FloatProperty(name="Height", default=0.0, min=0.0, max=1000.0, unit='LENGTH',  # type: ignore[valid-type]
                                description="How far it rises or sinks, or how high each terrace is; 0 for what suits "
                                            "the size of the area")
    path_to: EnumProperty(name="To", items=_PATHS_TO, default="BEST",  # type: ignore[valid-type]
                          description="Where the paths lead")
    path_count: IntProperty(name="Paths", default=3, min=1, max=24,  # type: ignore[valid-type]
                            description="How many at most")
    path_width: FloatProperty(name="Width", default=1.2, min=0.4, max=4.0, unit='LENGTH')  # type: ignore[valid-type]
    path_steepest: FloatProperty(name="Steepness", default=0.35, min=0.1, max=1.0,  # type: ignore[valid-type]
                                 description="How steep they climb where the land lets them: 0.35 is 35 m up in 100 m. "
                                             "The less, the more they wind")
    path_marks: BoolProperty(name="Signposts and Cairns", default=True,  # type: ignore[valid-type]
                             description="A signpost where one leaves a road, a cairn on a summit")
    walk_slope: FloatProperty(name="Steepest", default=math.radians(44.0), min=math.radians(5.0),
                              # type: ignore[valid-type]
                              max=math.radians(80.0), subtype='ANGLE',
                              description="The steepest ground the character walks on (Unreal's characters: 44.8 degrees)")
    walk_wade: FloatProperty(name="Deepest", default=0.6, min=0.0, max=3.0, unit='LENGTH',  # type: ignore[valid-type]
                             description="The deepest water the character walks through")
    part_radius: FloatProperty(name="Radius", default=60.0, min=5.0, max=10000.0, unit='LENGTH',
                               # type: ignore[valid-type]
                               description="How far the area reaches round the 3D cursor")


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
            _ = bring_into_view(context, context.selected_objects, always=True)


class AGENT_BRIDGE_OT_landscape(_Slow, bpy.types.Operator):  # type: ignore[misc]
    """Build the landscape. It takes some seconds, longer with more detail"""

    bl_idname = "agent_bridge.landscape"
    bl_label = "Build Landscape"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)
    discard_edits: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _painting(context) or super().poll(context)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        given: Any = context.scene.agent_landscape
        if given.replace and any(_RECORD in c for c in bpy.data.collections):
            from agent import landscape

            try:
                old = landscape.replaced(given.name.strip() or "Landscape")
            except ValueError:  # building it says so
                old = None
            undone = [] if old is None else landscape.at_stake(old)
            if old is not None and undone:
                self.discard_edits = True
                return context.window_manager.invoke_confirm(
                    self, event, title="Build It Again?", icon='WARNING', confirm_text="Build",
                    message=f"{old.name} was {' and '.join(undone)}. Building it again undoes that")
        return self.execute(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        given: Any = context.scene.agent_landscape
        if given.choose and not given.biomes:
            self.report({'ERROR'}, "Pick a biome, or let the climate choose")
            return {'CANCELLED'}
        drawn = _maps(given) if given.source == 'MAP' else None
        if given.source == 'MAP' and drawn is None:
            self.report({'ERROR'}, "There is no map yet: paint one, or read a picture")
            return {'CANCELLED'}
        _put_away(context)
        context.window.cursor_set('WAIT')
        try:
            made = landscape.build(
                given.kind, size=given.size, detail=given.detail, relief=given.relief or None, climate=given.climate,
                biomes=[name for name, _, _ in _BIOMES if name in given.biomes] if given.choose else None,
                rivers=given.rivers, lakes=given.lakes, waterfalls=given.waterfalls, caves=given.caves,
                villages=given.villages, houses=given.houses, roads=given.roads, house_style=given.house_style,
                paths=given.paths,
                painted=drawn, season=given.month, hour=given.hour if given.sky else None,
                transition=given.transition or None, ecology=given.ecology, density=given.density,
                seed=given.seed, sky=given.sky, name=given.name.strip() or "Landscape",
                replace=given.replace, discard_edits=self.discard_edits)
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


class AGENT_BRIDGE_OT_landscape_style(bpy.types.Operator):  # type: ignore[misc]
    """Take the land that goes with the houses' style: its shape, climate, rivers and villages"""

    bl_idname = "agent_bridge.landscape_style"
    bl_label = "Take the Land of This Style"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import themes

        given: Any = context.scene.agent_landscape
        said = themes.settings(given.house_style, "LANDSCAPE")
        known = {key: value for key, value in said.items() if key in type(given).__annotations__ and key != "house_style"}
        if not known:
            self.report({'WARNING'}, "This style says nothing of the land")
            return {'CANCELLED'}
        given.choose = known.get("biomes") is not None
        for key, value in known.items():
            if value is not None:
                setattr(given, key, set(value) if key == "biomes" else value)
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_settings(bpy.types.Operator):  # type: ignore[misc]
    """Take over what this landscape was built from, to change it and build it again"""

    bl_idname = "agent_bridge.landscape_settings"
    bl_label = "Take Its Settings"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _landscape(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        home = _landscape(context)
        assert home is not None
        try:
            was = landscape.settings_of(home)
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        given: Any = context.scene.agent_landscape
        given.name, given.replace = home.name, True
        for key in ("kind", "size", "detail", "rivers", "lakes", "waterfalls", "caves", "density", "ecology", "villages", "houses",
                    "roads", "house_style", "seed", "hour"):
            if key in was:
                setattr(given, key, was[key])
        given.paths = was.get("paths", 0)
        given.month = max(1.0, was["season"])
        given.relief = was["relief"] or 0.0
        given.transition = was.get("transition") or 0.0
        given.sky = "hour" in was
        given.choose = was["biomes"] is not None
        if given.choose:
            given.biomes = set(was["biomes"]) & {name for name, _, _ in _BIOMES}
        if isinstance(was["climate"], str):
            given.climate = was["climate"].upper()
        else:
            self.report({'WARNING'}, "Its climate is one of its own, which the panel cannot show")
        given.map_land, given.map_cover = home.get("agent_map_land"), home.get("agent_map_cover")
        given.source = 'MAP' if given.map_land is not None else 'KIND'
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_key(bpy.types.Operator):  # type: ignore[misc]
    """Keyframe the month and the hour at the current frame, for days and years to go by"""

    bl_idname = "agent_bridge.landscape_key"
    bl_label = "Keyframe Month and Hour"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _landscape(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        given: Any = context.scene.agent_landscape
        frame = context.scene.frame_current
        landscape.season(given.month, frame=frame)
        if _sun(context.scene):
            landscape.daylight(given.hour, frame=frame)
        return {'FINISHED'}


# -- Painting a map -------------------------------------------------------------------------------------------


#: What a brush was set to before it painted a map.
_brush_before: "dict[str, Any]" = {}
#: Coloured squares for the buttons, made when first drawn.
_chips: "dict[str, Any]" = {}


def _maps(given: Any) -> "tuple[bpy.types.Image, bpy.types.Image] | None":
    return (given.map_land, given.map_cover) if given.map_land is not None and given.map_cover is not None else None


def _painting(context: bpy.types.Context) -> bool:
    """Whether a map is being painted now."""
    sheet = context.scene.agent_landscape.map_sheet
    return sheet is not None and context.mode == 'PAINT_TEXTURE' and context.object == sheet


def _put_away(context: bpy.types.Context) -> None:
    """End painting: the sheet away, the brush and the view as they were."""
    given: Any = context.scene.agent_landscape
    sheet = given.map_sheet
    if sheet is None:
        return
    if _painting(context):
        bpy.ops.object.mode_set(mode='OBJECT')
    brush = context.tool_settings.image_paint.brush
    if brush is not None:
        for key, value in _brush_before.items():
            setattr(brush, key, value)
    _brush_before.clear()
    space = context.space_data
    if isinstance(space, bpy.types.SpaceView3D):
        if space.local_view is not None:
            _in_window(context, bpy.ops.view3d.localview, frame_selected=False)
        space.shading.type = str(sheet.get("agent_shading", 'SOLID'))
    for image in _maps(given) or ():
        if image.is_dirty:
            image.pack()
    mesh = sheet.data
    looks = list(mesh.materials)
    given.map_sheet = None
    bpy.data.batch_remove([sheet, mesh, *looks])


def _in_window(context: bpy.types.Context, operator: Any, **options: Any) -> None:
    window = next((r for r in context.area.regions if r.type == 'WINDOW'), None)
    if window is not None:
        with context.temp_override(region=window):
            operator(**options)


def _take(context: bpy.types.Context, what: str) -> None:
    """Set the brush to paint something of the legend, or to ERASE."""
    from agent.landscape import LEGEND
    from mathutils import Color

    given: Any = context.scene.agent_landscape
    paint: Any = context.tool_settings.image_paint
    paint.mode = 'IMAGE'
    if paint.brush is None:
        bpy.ops.brush.asset_activate(
            asset_library_type='ESSENTIALS',
            relative_asset_identifier="brushes/essentials_brushes-mesh_texture.blend/Brush/Paint Hard")
    brush = paint.brush
    if brush is None:
        raise RuntimeError("there is no brush to paint with")
    if not _brush_before:
        _brush_before.update({key: getattr(brush, key) for key in ("blend", "strength", "curve_distance_falloff_preset")})
    brush.curve_distance_falloff_preset = 'CONSTANT'  # an edge between two colours is no third one
    brush.strength = 1.0
    unified = paint.unified_paint_settings
    unified.strength = 1.0
    if what == "ERASE":
        brush.blend = 'ERASE_ALPHA'
    else:
        brush.blend = 'MIX'
        paint.canvas = given.map_land if LEGEND[what].layer == "LAND" else given.map_cover
        for owner in (brush, unified):
            owner.color = Color(LEGEND[what].colour).from_srgb_to_scene_linear()
    context.scene.agent_landscape["taken"] = what


class AGENT_BRIDGE_OT_landscape_map(_Slow, bpy.types.Operator):  # type: ignore[misc]
    """Paint, from above, where the mountains, rivers, forests, roads and villages go. What you leave
    unpainted is gentle country"""

    bl_idname = "agent_bridge.landscape_map"
    bl_label = "Paint the Map"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    clean: BoolProperty(name="Start Clean", default=False, options={'SKIP_SAVE'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent.landscape import painted

        given: Any = context.scene.agent_landscape
        _put_away(context)
        pair = None if self.clean else _maps(given)
        if pair is None:
            pair = painted.images(name=given.name.strip() or "Landscape")
            given.map_land, given.map_cover = pair
        sheet = painted.sheet(pair, given.size, context.scene.collection)
        given.map_sheet, given.source = sheet, 'MAP'
        self._show(context, [sheet.name], given.size)
        space = context.space_data
        if isinstance(space, bpy.types.SpaceView3D):
            sheet["agent_shading"] = space.shading.type
            if space.local_view is None:
                _in_window(context, bpy.ops.view3d.localview)  # the map alone
            _in_window(context, bpy.ops.view3d.view_axis, type='TOP')
            _in_window(context, bpy.ops.view3d.view_selected)
            space.shading.type = 'MATERIAL'
        bpy.ops.object.mode_set(mode='TEXTURE_PAINT')
        try:
            _take(context, "MOUNTAINS")
        except RuntimeError as error:
            self.report({'WARNING'}, str(error))
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_take(bpy.types.Operator):  # type: ignore[misc]
    """Paint this"""

    bl_idname = "agent_bridge.landscape_take"
    bl_label = "Paint This"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    what: StringProperty(options={'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def description(cls, _context: bpy.types.Context, properties: Any) -> str:
        from agent.landscape import LEGEND

        mark = LEGEND.get(properties.what)
        return "Rub out" if mark is None else mark.note

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _painting(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            _take(context, self.what)
        except (KeyError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_layer(bpy.types.Operator):  # type: ignore[misc]
    """Choose which layer the eraser rubs out: the land, or what covers it"""

    bl_idname = "agent_bridge.landscape_layer"
    bl_label = "Layer"
    bl_options = {'INTERNAL'}  # noqa: RUF012 (Blender reads a plain set of option names)

    cover: BoolProperty(options={'SKIP_SAVE'})  # type: ignore[valid-type]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _painting(context)

    def execute(self, context: bpy.types.Context) -> set[str]:
        given: Any = context.scene.agent_landscape
        _take(context, "ERASE")
        context.tool_settings.image_paint.canvas = given.map_cover if self.cover else given.map_land
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_done(bpy.types.Operator):  # type: ignore[misc]
    """Put the map away; it is kept, to go on with or to build from"""

    bl_idname = "agent_bridge.landscape_done"
    bl_label = "Stop Painting"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.scene.agent_landscape.map_sheet is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        _put_away(context)
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_picture(_Slow, bpy.types.Operator):  # type: ignore[misc]
    """Read a map from a picture in the legend's colours, made in any paint program. North is up"""

    bl_idname = "agent_bridge.landscape_picture"
    bl_label = "Read a Picture"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    filepath: StringProperty(subtype='FILE_PATH', options={'SKIP_SAVE'})  # type: ignore[valid-type]
    filter_image: BoolProperty(default=True, options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]
    filter_folder: BoolProperty(default=True, options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent.landscape import painted

        given: Any = context.scene.agent_landscape
        try:
            drawn = painted.read(self.filepath, given.size)
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        names = drawn.names()
        if not names:
            self.report({'ERROR'}, "The picture has none of the legend's colours")
            return {'CANCELLED'}
        given.map_land, given.map_cover = painted.images(drawn, name=given.name.strip() or "Landscape")
        given.source = 'MAP'
        self.report({'INFO'}, f"Found {', '.join(name.lower() for name in names)}")
        return {'FINISHED'}


def _chip(name: str, colour: "tuple[float, float, float]") -> int:
    """An icon of one colour."""
    if "icons" not in _chips:
        from bpy.utils import previews

        _chips["icons"] = previews.new()
    icons = _chips["icons"]
    if name not in icons:
        icon = icons.new(name)
        icon.icon_size = (16, 16)
        icon.icon_pixels_float = [*colour, 1.0] * 256
    return icons[name].icon_id


class _Part(_Slow):
    """An operator on an area of the landscape."""

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if not super().poll(context):
            return False
        if _landscape(context) is None:
            cls.poll_message_set("Select something of the landscape that is meant")  # type: ignore[attr-defined]
            return False
        return True

    @staticmethod
    def _area(context: bpy.types.Context, home: bpy.types.Collection) -> Any:
        """The object drawn round it, or a circle round the 3D cursor."""
        given = context.scene.agent_landscape
        if given.part_round is not None:
            return given.part_round
        terrain = next((obj for obj in home.all_objects if "agent_field" in obj), None)
        cursor = context.scene.cursor.location
        at = cursor if terrain is None else terrain.matrix_world.inverted() @ cursor
        return {"at": (at.x, at.y), "radius": given.part_radius}


class AGENT_BRIDGE_OT_landscape_part(_Part, bpy.types.Operator):  # type: ignore[misc]
    """Make this area of the landscape anew, another way each time. The rest of it, what is locked, and the
    waters and roads that run through stay exactly as they are"""

    bl_idname = "agent_bridge.landscape_part"
    bl_label = "Make the Area Anew"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        home = _landscape(context)
        context.window.cursor_set('WAIT')
        try:
            made = landscape.regenerate(context.scene.agent_landscape.part, self._area(context, home), landscape=home)
        except (MemoryError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory")
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT')
        for note in made["notes"]:
            self.report({'INFO'}, note)
        self.report({'INFO'}, f"Made {made['area']:.0%} of {made['collection']} anew in {made['seconds']:.0f} s")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_grow(_Part, bpy.types.Operator):  # type: ignore[misc]
    """Plant the landscape anew by the Ecology and Transitions above, and colour its ground to match. The ground's shape, its
    waters, roads and houses stay, and so does what is locked"""

    bl_idname = "agent_bridge.landscape_grow"
    bl_label = "Plant It Anew by These"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        given = context.scene.agent_landscape
        home = _landscape(context)
        context.window.cursor_set('WAIT')
        try:
            made = landscape.regenerate("PLANTS", landscape=home, ecology=given.ecology,
                                         transition=given.transition or "CLIMATE")
        except (MemoryError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory")
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT')
        given.surveyed = ""
        for note in made["notes"]:
            self.report({'INFO'}, note)
        self.report({'INFO'}, f"Planted {sum(made['plants']['planted'].values()):,} in {made['collection']} in {made['seconds']:.0f} s")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_survey(_Part, bpy.types.Operator):  # type: ignore[misc]
    """Look over what grows on the landscape: how much of it is wood, which biomes meet as they never do in nature, and
    what stands in the water, in the air, on a cliff or on a road since the ground was changed"""

    bl_idname = "agent_bridge.landscape_survey"
    bl_label = "Look the Plants Over"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    fix: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'},  # type: ignore[valid-type]
                      description="Put what stands in the air back on the ground, and take away what cannot stand where it does")

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        try:
            found = landscape.survey(_landscape(context), fix=self.fix)
        except (RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        woods = found["woods"]
        lines = [f"INFO|{sum(found['plants'].values()):,} plants and rocks",
                 f"INFO|{woods['share']:.0%} under {woods['trees']:,} trees, {woods['height']:g} m high"]
        lines += [f"ERROR|{each['count']:,} {_MISPLACED[each['why']]}" for each in found["misplaced"] if not self.fix]
        lines += [f"INFO|{found['fixed']:,} put right"] if self.fix else []
        lines += [f"QUESTION|{' meets '.join(each['between']).replace('_', ' ').lower().capitalize()}, {each['length']:.0f} m"
                  for each in found["borders"] if not each["natural"]]
        context.scene.agent_landscape.surveyed = "\n".join(lines)
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_lock(_Part, bpy.types.Operator):  # type: ignore[misc]
    """Lock this area of the landscape: making an area anew leaves it exactly as it is. You can still change it by
    hand"""

    bl_idname = "agent_bridge.landscape_lock"
    bl_label = "Lock the Area"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        home, drawn = _landscape(context), context.scene.agent_landscape.part_round
        try:
            _ = landscape.lock(self._area(context, home), name=None if drawn is None else drawn.name, landscape=home)
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_unlock(bpy.types.Operator):  # type: ignore[misc]
    """Unlock this area of the landscape"""

    bl_idname = "agent_bridge.landscape_unlock"
    bl_label = "Unlock"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    area: StringProperty(options={'HIDDEN'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        try:
            _ = landscape.unlock(self.area, landscape=_landscape(context))
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_lay(_Part, bpy.types.Operator):  # type: ignore[misc]
    """Lay this over the ground of the area, as a layer to turn off, weaken or take away later. What is locked, and the
    waters, roads and houses there, keep their ground"""

    bl_idname = "agent_bridge.landscape_lay"
    bl_label = "Add a Layer"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        home, given = _landscape(context), context.scene.agent_landscape
        context.window.cursor_set('WAIT')
        try:
            made = landscape.layer(landscape=home) if given.layer == "SCULPTED" else landscape.layer(
                None, given.layer, self._area(context, home), landscape=home,
                height=given.layer_height if given.layer_height > 0.0 and given.layer != "SMOOTH" else None)
        except (MemoryError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory")
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT')
        for note in made["notes"]:
            self.report({'INFO'}, note)
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_path(_Part, bpy.types.Operator):  # type: ignore[misc]
    """Lay footpaths where feet would have worn them: round what is steep and round the trees, over streams on stones and
    deep water by a footbridge, up the steepest on steps. The rest of the land, and what is locked, stays as it is"""

    bl_idname = "agent_bridge.landscape_path"
    bl_label = "Lay Paths"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        home, given = _landscape(context), context.scene.agent_landscape
        assert home is not None
        where: dict[str, Any] = {"count": given.path_count}
        if given.path_to == 'SELECTED':
            own = [obj for obj in context.selected_objects if "agent_field" not in obj and _PATH not in obj]
            if not own:
                self.report({'ERROR'}, "Select what the paths are to lead to")
                return {'CANCELLED'}
            where = {"to": own}
        elif given.path_to == 'CURSOR':
            terrain = next((obj for obj in home.all_objects if "agent_field" in obj), None)
            cursor = context.scene.cursor.location
            at = cursor if terrain is None else terrain.matrix_world.inverted() @ cursor
            where = {"to": (at.x, at.y)}
        elif given.path_to == 'CURVE':
            if context.object is None or context.object.type != 'CURVE':
                self.report({'ERROR'}, "Select the curve the path is to follow")
                return {'CANCELLED'}
            where = {"along": context.object}
        context.window.cursor_set('WAIT')
        try:
            made = landscape.path(**where, width=given.path_width, steepest=given.path_steepest, marks=given.path_marks,
                                  landscape=home)
        except (MemoryError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory")
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT')
        for each in made["missed"]:
            self.report({'WARNING'}, f"No path to {each['name']}: {each['why']}")
        for note in made["notes"]:
            self.report({'INFO'}, note)
        if made["paths"]:
            self.report({'INFO'}, "Laid paths to " + ", ".join(each["to"] for each in made["paths"]))
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_path_remove(bpy.types.Operator):  # type: ignore[misc]
    """Take this path away. The ground is as it was before, and plants grow there again"""

    bl_idname = "agent_bridge.landscape_path_remove"
    bl_label = "Remove the Path"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    path: StringProperty(options={'HIDDEN'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        try:
            _ = landscape.remove_path(self.path, landscape=_landscape(context))
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_walk(_Part, bpy.types.Operator):  # type: ignore[misc]
    """Find out where a game's character can walk, and colour the ground by it. Green: it can come there. Orange: cut off.
    Pink: it falls in and does not get out. Brown: too steep. Blue: too deep"""

    bl_idname = "agent_bridge.landscape_walk"
    bl_label = "Show Where One Can Walk"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    hide: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        given = context.scene.agent_landscape
        shading = getattr(context.space_data, "shading", None)
        context.window.cursor_set('WAIT')
        try:
            found = landscape.walk(slope=math.degrees(given.walk_slope), wade=given.walk_wade, show=not self.hide,
                                   landscape=_landscape(context))
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT')
        if self.hide:
            if shading is not None and "walk_view" in given:
                shading.type, shading.color_type = str(given["walk_view"]).split()
                del given["walk_view"]
            return {'FINISHED'}
        if shading is not None:
            if "walk_view" not in given:
                given["walk_view"] = f"{shading.type} {shading.color_type}"
            shading.type, shading.color_type = 'SOLID', 'VERTEX'
        far = [each["name"] for each in found["places"] if not each["reached"]]
        if far:
            self.report({'WARNING'}, "Nobody can walk to " + ", ".join(far))
        self.report({'INFO'}, f"{found['reachable']:.0%} of the ground one can stand on hangs together")
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_layer_change(bpy.types.Operator):  # type: ignore[misc]
    """Change this layer of the ground"""

    bl_idname = "agent_bridge.landscape_layer_change"
    bl_label = "Change the Layer"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)

    layer: StringProperty(options={'HIDDEN'})  # type: ignore[valid-type]
    do: EnumProperty(options={'HIDDEN'}, items=(  # type: ignore[valid-type]
        ("SHOW", "Show", "Turn it on or off"), ("SCULPT", "Sculpt In", "What you sculpt from now on goes into it, or no longer"),
        ("STRENGTH", "Strength", "Lay more or less of it"), ("KEEP", "Merge", "Make it part of the ground under the layers"),
        ("REMOVE", "Remove", "Take it away; the ground is as it was before it")))
    strength: FloatProperty(name="Strength", default=1.0, min=0.0, max=3.0, subtype='FACTOR',  # type: ignore[valid-type]
                            description="How much of it to lay: 1 as it was made")

    @classmethod
    def description(cls, _context: bpy.types.Context, properties: Any) -> str:
        return next(text for key, _, text in (
            ("SHOW", "", "Turn it on or off"), ("SCULPT", "", "What you sculpt from now on goes into it, or no longer"),
            ("STRENGTH", "", "Lay more or less of it"), ("KEEP", "", "Make it part of the ground under the layers"),
            ("REMOVE", "", "Take it away; the ground is as it was before it")) if key == properties.do)

    def _there(self, context: bpy.types.Context) -> dict[str, Any] | None:
        home = _landscape(context)
        return next((each for each in _kept(home, _LAYERS) if each["name"] == self.layer), None)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        there = self._there(context)
        if self.do != "STRENGTH" or there is None:
            return self.execute(context)
        self.strength = there["strength"]
        return context.window_manager.invoke_props_dialog(self, title=self.layer)

    def draw(self, _context: bpy.types.Context) -> None:
        self.layout.prop(self, "strength")

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        home, there = _landscape(context), self._there(context)
        try:
            if there is None:
                raise ValueError(f"There is no layer {self.layer!r}")
            if self.do in ("KEEP", "REMOVE"):
                made = landscape.remove_layer(self.layer, keep=self.do == "KEEP", landscape=home)
            else:
                changes = {"SHOW": {"on": not there["on"]}, "SCULPT": {"active": not there["active"]},
                           "STRENGTH": {"strength": self.strength}}[self.do]
                made = landscape.change_layer(self.layer, landscape=home, **changes)
        except (MemoryError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory")
            return {'CANCELLED'}
        for note in made["notes"]:
            self.report({'INFO'}, note)
        return {'FINISHED'}


class AGENT_BRIDGE_OT_landscape_extend(_Part, bpy.types.Operator):  # type: ignore[misc]
    """Build another landscape at this side, that runs on from it: the ground, its colours, the rivers and roads that leave
    there, one sea. The rest of its settings are the same. What is there stays exactly as it is"""

    bl_idname = "agent_bridge.landscape_extend"
    bl_label = "Extend the Landscape"
    bl_options = {'UNDO'}  # noqa: RUF012 (Blender reads a plain set of option names)
    side: EnumProperty(name="Side", items=_SIDES)  # type: ignore[valid-type]

    def execute(self, context: bpy.types.Context) -> set[str]:
        from agent import landscape

        kind = context.scene.agent_landscape.beside
        context.window.cursor_set('WAIT')
        try:
            made = landscape.extend(self.side, None if kind == "SAME" else kind, landscape=_landscape(context))
        except (MemoryError, RuntimeError, ValueError) as error:
            self.report({'ERROR'}, str(error) or "Not enough memory")
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT')
        self._show(context, [made["terrain"]], bpy.data.objects[made["terrain"]].dimensions.x)
        for note in made["notes"]:
            self.report({'INFO'}, note)
        self.report({'INFO'}, f"Built {made['collection']} in {made['seconds']:.0f} s")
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
        home = _landscape(context)
        if home is not None and not _painting(context):
            layout.operator(AGENT_BRIDGE_OT_landscape_settings.bl_idname, text=f"Take Settings of {home.name}",
                            icon='EYEDROPPER')
        row = layout.row(align=True)
        row.use_property_split = False
        row.prop(given, "source", expand=True)
        if given.source == 'MAP':
            self._map(context, layout.column())
        column = layout.column()
        for name in ("size", "relief", "detail") if given.source == 'MAP' else ("kind", "size", "relief", "detail"):
            column.prop(given, name)
        column = layout.column()
        if not given.choose:
            column.prop(given, "climate")
        column.prop(given, "choose")
        if given.choose:
            grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            grid.use_property_split = False
            grid.prop(given, "biomes")
        column = layout.column()
        column.prop(given, "ecology", slider=True)
        column.prop(given, "transition")
        column = layout.column(align=True)
        for name in ("rivers", "lakes", "waterfalls", "caves"):
            column.prop(given, name)
        column = layout.column(align=True)
        for name in ("villages", "roads", "houses"):
            column.prop(given, name)
        row = column.row(align=True)
        row.prop(given, "house_style")
        row.operator(AGENT_BRIDGE_OT_landscape_style.bl_idname, text="", icon='WORLD')
        column.prop(given, "paths")
        column = layout.column()
        for name in ("density", "seed", "name", "sky", "replace"):
            column.prop(given, name)
        layout.operator(AGENT_BRIDGE_OT_landscape.bl_idname, icon='WORLD_DATA')
        column = layout.column(align=True)
        column.prop(given, "month", slider=True)
        row = column.row(align=True)
        row.active = given.sky if home is None else _sun(context.scene)
        row.prop(given, "hour", slider=True)
        if home is not None:
            column.operator(AGENT_BRIDGE_OT_landscape_key.bl_idname, icon='KEYFRAME')
        layout.operator(AGENT_BRIDGE_OT_cave.bl_idname, text="Dig a Separate Cave", icon='MESH_CIRCLE')

    @staticmethod
    def _map(context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        given = context.scene.agent_landscape
        layout.use_property_split = False
        if not _painting(context):
            row = layout.row(align=True)
            text = "Go On Painting" if given.map_land is not None else "Paint a Map"
            row.operator(AGENT_BRIDGE_OT_landscape_map.bl_idname, text=text, icon='BRUSH_DATA')
            if given.map_land is not None:
                row.operator(AGENT_BRIDGE_OT_landscape_map.bl_idname, text="", icon='FILE_NEW').clean = True
            row.operator(AGENT_BRIDGE_OT_landscape_picture.bl_idname, text="", icon='FILE_IMAGE')
            if given.map_sheet is not None:
                layout.operator(AGENT_BRIDGE_OT_landscape_done.bl_idname, icon='X')
            return
        from agent.landscape import LEGEND

        taken = given.get("taken", "")
        for layer, title in (("LAND", "Land and Water"), ("COVER", "On the Land")):
            layout.label(text=title)
            grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            for name, mark in LEGEND.items():
                if mark.layer == layer:
                    grid.operator(AGENT_BRIDGE_OT_landscape_take.bl_idname, text=name.replace("_", " ").title(),
                                  icon_value=_chip(name, mark.colour), depress=name == taken).what = name
        row = layout.row(align=True)
        canvas = context.tool_settings.image_paint.canvas
        for cover, text in ((False, "Erase Land"), (True, "Erase Cover")):
            row.operator(AGENT_BRIDGE_OT_landscape_layer.bl_idname, text=text,
                         depress=taken == "ERASE" and canvas == (given.map_cover if cover else given.map_land)).cover = cover
        paint = context.tool_settings.image_paint
        unified = paint.unified_paint_settings
        if unified.use_unified_size or paint.brush is not None:
            layout.prop(unified if unified.use_unified_size else paint.brush, "size", slider=True)
        layout.operator(AGENT_BRIDGE_OT_landscape_done.bl_idname, icon='CHECKMARK')


def _draw_area(layout: bpy.types.UILayout, given: Any) -> None:
    layout.use_property_split = True
    layout.use_property_decorate = False
    column = layout.column()
    column.prop(given, "part_round")
    if given.part_round is None:
        column.prop(given, "part_radius")
        column.label(text="Round the 3D cursor", icon='PIVOT_CURSOR')


class AGENT_BRIDGE_PT_landscape_layers(bpy.types.Panel):  # type: ignore[misc]
    """The ground's layers"""

    bl_idname = "AGENT_BRIDGE_PT_landscape_layers"
    bl_parent_id = "AGENT_BRIDGE_PT_landscape"
    bl_label = "Ground Layers"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _landscape(context) is not None and not _painting(context)

    def draw(self, context: bpy.types.Context) -> None:
        given = context.scene.agent_landscape
        layout = self.layout

        def button(row: bpy.types.UILayout, name: str, do: str, **looks: Any) -> None:
            made = row.operator(AGENT_BRIDGE_OT_landscape_layer_change.bl_idname, **looks)
            made.layer, made.do = name, do

        column = layout.column(align=True)
        for each in reversed(_kept(_landscape(context), _LAYERS)):  # the newest on top
            row, name = column.row(align=True), each["name"]
            button(row, name, "SHOW", text="", icon='HIDE_OFF' if each["on"] else 'HIDE_ON', emboss=False)
            button(row, name, "SCULPT", text="", icon='SCULPTMODE_HLT', emboss=False, depress=each["active"])
            row.label(text=name, icon='GREASEPENCIL' if each["active"] else 'NONE')
            button(row, name, "STRENGTH", text=f"{each['strength']:.0%}")
            button(row, name, "KEEP", text="", icon='TRIA_DOWN_BAR', emboss=False)
            button(row, name, "REMOVE", text="", icon='X', emboss=False)
        layout.prop(given, "layer", text="")
        if given.layer != "SCULPTED":
            _draw_area(layout, given)
            if given.layer != "SMOOTH":
                layout.prop(given, "layer_height")
        layout.operator(AGENT_BRIDGE_OT_landscape_lay.bl_idname, icon='ADD')


class AGENT_BRIDGE_PT_landscape_part(bpy.types.Panel):  # type: ignore[misc]
    """One part of the landscape made anew, or locked"""

    bl_idname = "AGENT_BRIDGE_PT_landscape_part"
    bl_parent_id = "AGENT_BRIDGE_PT_landscape"
    bl_label = "One Part of It"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _landscape(context) is not None and not _painting(context)

    def draw(self, context: bpy.types.Context) -> None:
        given = context.scene.agent_landscape
        layout = self.layout
        _draw_area(layout, given)
        layout.prop(given, "part")
        column = layout.column(align=True)
        column.operator(AGENT_BRIDGE_OT_landscape_part.bl_idname, icon='FILE_REFRESH')
        column.operator(AGENT_BRIDGE_OT_landscape_lock.bl_idname, icon='LOCKED')
        for each in _kept(_landscape(context), _LOCKS):
            row = layout.row()
            row.label(text=each["name"], icon='LOCKED')
            row.operator(AGENT_BRIDGE_OT_landscape_unlock.bl_idname, text="", icon='X', emboss=False).area = each["name"]


class AGENT_BRIDGE_PT_landscape_plants(bpy.types.Panel):  # type: ignore[misc]
    """What grows on it, looked over and put right"""

    bl_idname = "AGENT_BRIDGE_PT_landscape_plants"
    bl_parent_id = "AGENT_BRIDGE_PT_landscape"
    bl_label = "What Grows on It"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _landscape(context) is not None and not _painting(context)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.operator(AGENT_BRIDGE_OT_landscape_grow.bl_idname, icon='OUTLINER_OB_CURVES')
        row = layout.row(align=True)
        row.operator(AGENT_BRIDGE_OT_landscape_survey.bl_idname, icon='VIEWZOOM')
        lines = [line.split("|", 1) for line in context.scene.agent_landscape.surveyed.splitlines()]
        if any(icon == 'ERROR' for icon, _ in lines):
            row.operator(AGENT_BRIDGE_OT_landscape_survey.bl_idname, text="Put Right").fix = True
        column = layout.column(align=True)
        for icon, text in lines:
            column.label(text=text, icon=icon)


class AGENT_BRIDGE_PT_landscape_paths(bpy.types.Panel):  # type: ignore[misc]
    """Footpaths, and where one can walk"""

    bl_idname = "AGENT_BRIDGE_PT_landscape_paths"
    bl_parent_id = "AGENT_BRIDGE_PT_landscape"
    bl_label = "Footpaths"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _landscape(context) is not None and not _painting(context)

    def draw(self, context: bpy.types.Context) -> None:
        given = context.scene.agent_landscape
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        home = _landscape(context)
        assert home is not None
        column = layout.column()
        for name in ("path_to", "path_count", "path_width", "path_steepest", "path_marks"):
            if name == "path_count" and given.path_to != 'BEST' or name == "path_steepest" and given.path_to == 'CURVE':
                continue
            column.prop(given, name)
        layout.operator(AGENT_BRIDGE_OT_landscape_path.bl_idname, icon='ADD')
        column = layout.column(align=True)
        for obj in home.all_objects:
            if _PATH in obj:
                row, record = column.row(align=True), obj[_PATH]
                row.label(text=f"{record['to']}, {record['length']:.0f} m", icon='CURVE_PATH')
                row.operator(AGENT_BRIDGE_OT_landscape_path_remove.bl_idname, text="", icon='X',
                             emboss=False).path = obj.name
        column = layout.column(heading="Character")
        column.prop(given, "walk_slope")
        column.prop(given, "walk_wade")
        row = layout.row(align=True)
        row.operator(AGENT_BRIDGE_OT_landscape_walk.bl_idname, icon='HIDE_OFF')
        if any("agent_field" in obj and "Walkable" in obj.data.attributes for obj in home.all_objects):
            row.operator(AGENT_BRIDGE_OT_landscape_walk.bl_idname, text="", icon='X').hide = True


class AGENT_BRIDGE_PT_landscape_extend(bpy.types.Panel):  # type: ignore[misc]
    """More land at its sides"""

    bl_idname = "AGENT_BRIDGE_PT_landscape_extend"
    bl_parent_id = "AGENT_BRIDGE_PT_landscape"
    bl_label = "More Land Beside It"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Agent"
    bl_options = {'DEFAULT_CLOSED'}  # noqa: RUF012 (Blender reads a plain set of option names)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _landscape(context) is not None and not _painting(context)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(context.scene.agent_landscape, "beside")
        column = layout.column(align=True)
        for sides in (_SIDES[:1], _SIDES[1:3], _SIDES[3:]):  # as they lie, seen from above
            row = column.row(align=True)
            for side, text, _ in sides:
                row.operator(AGENT_BRIDGE_OT_landscape_extend.bl_idname, text=text).side = side


classes = (
    AGENT_BRIDGE_PG_landscape,
    AGENT_BRIDGE_OT_landscape,
    AGENT_BRIDGE_OT_landscape_style,
    AGENT_BRIDGE_OT_landscape_settings,
    AGENT_BRIDGE_OT_landscape_key,
    AGENT_BRIDGE_OT_landscape_map,
    AGENT_BRIDGE_OT_landscape_take,
    AGENT_BRIDGE_OT_landscape_layer,
    AGENT_BRIDGE_OT_landscape_done,
    AGENT_BRIDGE_OT_landscape_picture,
    AGENT_BRIDGE_OT_landscape_part,
    AGENT_BRIDGE_OT_landscape_grow,
    AGENT_BRIDGE_OT_landscape_survey,
    AGENT_BRIDGE_OT_landscape_lock,
    AGENT_BRIDGE_OT_landscape_unlock,
    AGENT_BRIDGE_OT_landscape_lay,
    AGENT_BRIDGE_OT_landscape_layer_change,
    AGENT_BRIDGE_OT_landscape_path,
    AGENT_BRIDGE_OT_landscape_path_remove,
    AGENT_BRIDGE_OT_landscape_walk,
    AGENT_BRIDGE_OT_landscape_extend,
    AGENT_BRIDGE_OT_cave,
    AGENT_BRIDGE_PT_landscape,
    AGENT_BRIDGE_PT_landscape_part,
    AGENT_BRIDGE_PT_landscape_plants,
    AGENT_BRIDGE_PT_landscape_layers,
    AGENT_BRIDGE_PT_landscape_paths,
    AGENT_BRIDGE_PT_landscape_extend,
)


def register() -> None:
    bpy.types.Scene.agent_landscape = PointerProperty(type=AGENT_BRIDGE_PG_landscape)


def unregister() -> None:
    del bpy.types.Scene.agent_landscape
    if "icons" in _chips:
        from bpy.utils import previews

        previews.remove(_chips.pop("icons"))
