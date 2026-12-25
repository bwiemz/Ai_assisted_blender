# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Bring the open Unreal level up to date with a scene Blender sent here (``agent.export.sync.send``). Run it in the
Unreal Editor (Python Editor Script Plugin enabled), in the Output Log::

    py "<this file>"             take what changed since the last time
    py "<this file>" watch       and from then on each time Blender sends, until the editor closes ("stop" ends it)
    py "<this file>" overwrite   and put back as in Blender what was changed, added to or deleted here

It changes only what Blender changed. The actor ``<name>_Sync`` keeps, in its tags, what was placed and from what, so
that each level knows for itself; an imported asset has it in its metadata. In a World Partition level only the actors
of the cells that changed are loaded.

What somebody changed here since it was placed (instances moved, added or taken out, an actor deleted, a landscape
sculpted on a layer of its own) is left as it is and listed under ``kept``, also where Blender changed the same thing
since. No asset is ever deleted. The level is not saved, and undo takes back all of it but the assets.

What it did goes to the log and to ``unreal.json`` beside this script, where Blender reads it.
"""

# pyright: basic

import hashlib
import json
import os
import re
import struct
import sys
import time
import traceback
import zlib

import unreal

#: The folder Blender sent to: this script's own, else where Blender wrote it.
WRITTEN_IN = ""
FOLDER = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else WRITTEN_IN
STATE = "sync.json"
ANSWER = "unreal.json"
#: The tag, on assets, actors and components, of what this script made.
MARK = "AgentSync"
#: The metadata of a mesh with which materials its slots were given.
WORN = "AgentSyncSlots"
#: The folder of the materials all levels share, and what they are made of here: raised when that changes.
SHARED = "/Game/BlenderAgent"
SURFACE, GROUND = "M_AgentSurface", "M_AgentGround"
MASTERS = "1"
#: What is cut out: where less than this of a surface shows.
CUT = 0.5
#: The landscape's edit layer the heights go into. What is sculpted on another layer stays.
EDIT_LAYER = "Layer"
#: Landscape components a side per streaming proxy.
PROXY_GRID = 2

ASSETS = unreal.EditorAssetLibrary
MATERIALS = unreal.MaterialEditingLibrary


def package(path):
    """An object path's package: ``/Game/A/SM_A.SM_A`` is ``/Game/A/SM_A``."""
    return str(path).split(".")[0]


def slot_key(name):
    """A material or slot name as compared: Unreal may rewrite characters an FBX name carries."""
    return "".join(c if c.isalnum() else "_" for c in str(name)).lower()


def digest(*parts):
    """12 letters and digits standing for ``parts``."""
    return hashlib.blake2b(repr(parts).encode("utf-8"), digest_size=6).hexdigest()


def tagged(asset):
    """The hash of what ``asset`` was made from; empty for one this script did not make."""
    return str(ASSETS.get_metadata_tag(asset, MARK) or "")


def finish(asset, made_from):
    """``asset`` marked with the hash of what it was made from, and saved."""
    ASSETS.set_metadata_tag(asset, MARK, made_from)
    ASSETS.save_loaded_asset(asset)


def load(path):
    """The asset at ``path``, or None."""
    return ASSETS.load_asset(path) if ASSETS.does_asset_exist(path) else None


def import_texture(source, folder, name, kind):
    """The image file ``source`` as texture ``folder``/``name``: ``COLOUR``, ``DATA`` or ``NORMAL``."""
    task = unreal.AssetImportTask()
    for key, value in (("filename", source), ("destination_path", folder), ("destination_name", name),
                       ("automated", True), ("replace_existing", True), ("save", False)):
        task.set_editor_property(key, value)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    texture = load(folder + "/" + name)
    if texture is None:
        raise RuntimeError(f"Unreal imported nothing from {source}")
    sort = {"COLOUR": "TC_DEFAULT", "DATA": "TC_MASKS", "NORMAL": "TC_NORMALMAP"}[kind]
    texture.set_editor_property("compression_settings", getattr(unreal.TextureCompressionSettings, sort))
    texture.set_editor_property("srgb", kind == "COLOUR")
    if kind == "NORMAL":
        texture.set_editor_property("flip_green_channel", True)  # Blender's normal maps have Y up, Unreal's down
    return texture


def keep_holes(texture, channel):
    """A texture whose ``channel`` cuts something out keeps as many holes in its small copies: far off, where a pixel
    is many leaves and gaps, a tree would be cut away whole. None: it cuts out nothing."""
    texture.set_editor_property("do_scale_mips_for_alpha_coverage", channel is not None)
    if channel is not None:
        limits = texture.get_editor_property("alpha_coverage_thresholds")
        for index, axis in enumerate("xyzw"):
            setattr(limits, axis, CUT if index == channel else 0.0)
        texture.set_editor_property("alpha_coverage_thresholds", limits)


def transform(row):
    """A row of a cell file (location, rotation x, y, z, w and scale) as a ``Transform``."""
    return unreal.Transform(location=unreal.Vector(*row[0:3]), rotation=unreal.Quat(*row[3:7]).rotator(),
                            scale=unreal.Vector(*row[7:10]))


def numbers(place):
    """A ``Transform``'s numbers (location, rotation x, y, z, w, scale), rounded to what no edit is smaller than."""
    at, turn, scale = place.translation, place.rotation, place.scale3d
    sign = -1.0 if turn.w < 0.0 else 1.0  # both signs are the same turn
    return tuple(round(value, 3) + 0.0 for value in (at.x, at.y, at.z)) + tuple(
        round(sign * value, 4) + 0.0 for value in (turn.x, turn.y, turn.z, turn.w)) + tuple(
        round(value, 4) + 0.0 for value in (scale.x, scale.y, scale.z))


def written(values):
    """Numbers as the ledger keeps them."""
    return ",".join(f"{value:.4f}" for value in values)


def apart(values, kept):
    """Whether ``values`` are not the numbers in the ledger's ``kept``, but for what saving and loading them does."""
    return any(abs(a - float(b)) > (0.01 if index < 3 else 0.0003)  # centimetres, then turns and scales
               for index, (a, b) in enumerate(zip(values, kept.split(","))))


def class_of(desc):
    """The name of the native class of the actor a descriptor is of."""
    return str(desc.get_editor_property("native_class").get_name())


# --------------------------------------------------------------------------------------------
# The materials everything here is an instance of


class Graph:
    """Nodes of one material, laid out in columns, and connections that fail loudly."""

    def __init__(self, material):
        self.material = material
        self.rows = {}

    def node(self, kind, column, **properties):
        row = self.rows.get(column, 0)
        self.rows[column] = row + 1
        made = MATERIALS.create_material_expression(self.material, getattr(unreal, "MaterialExpression" + kind),
                                                    -400 * column, 220 * row)
        for key, value in properties.items():
            made.set_editor_property(key, value)
        return made

    def connect(self, source, out, target, pin):
        if not MATERIALS.connect_material_expressions(source, out, target, pin):
            raise RuntimeError(f"cannot connect {source.get_name()}.{out!r} to {target.get_name()}.{pin!r} (its inputs: {MATERIALS.get_material_expression_input_names(target)})")

    def code(self, column, text, inputs, output="CMOT_FLOAT3"):
        """A Custom node running ``text`` on ``inputs``: name to (node, output)."""
        pins = []
        for name in inputs:
            pin = unreal.CustomInput()
            pin.set_editor_property("input_name", name)
            pins.append(pin)
        made = self.node("Custom", column, code=text, output_type=getattr(unreal.CustomMaterialOutputType, output),
                         inputs=pins)
        for name, (source, out) in inputs.items():
            self.connect(source, out, made, name)
        return made

    def surface(self, inputs):
        """``inputs`` (material property to node) as what the material shows: its own pins, or where Substrate is on,
        through the node that takes the same ones."""
        shown = dict(inputs)
        if unreal.SystemLibrary.get_console_variable_int_value("r.Substrate") > 0:
            slab = self.node("SubstrateShadingModels", 0)
            pins = {slot_key(name).replace("_", ""): str(name)
                    for name in MATERIALS.get_material_expression_input_names(slab)}
            for prop, wanted in (("MP_BASE_COLOR", "basecolor"), ("MP_METALLIC", "metallic"),
                                 ("MP_ROUGHNESS", "roughness"), ("MP_NORMAL", "normal"),
                                 ("MP_EMISSIVE_COLOR", "emissivecolor"), ("MP_OPACITY", "opacity")):
                if prop in shown and (wanted in pins or prop != "MP_OPACITY"):  # else the material's own pin has it
                    if wanted not in pins:
                        raise RuntimeError(f"SubstrateShadingModels has no {wanted} (its inputs: {sorted(pins)})")
                    self.connect(shown.pop(prop), "", slab, pins[wanted])
            shown["MP_FRONT_MATERIAL"] = slab
        for prop, source in shown.items():
            if not MATERIALS.connect_material_property(source, "", getattr(unreal.MaterialProperty, prop)):
                raise RuntimeError(f"cannot connect {source.get_name()} to the material's {prop}")


def plain_picture(name, rgb, kind):
    """A small texture of one colour, for the parameters nothing feeds."""
    path = SHARED + "/" + name
    found = load(path)
    if found is not None:
        return found
    folder = os.path.join(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_saved_dir()), "AgentSync")
    os.makedirs(folder, exist_ok=True)
    source = os.path.join(folder, name + ".png")

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(source, "wb") as file:
        file.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
                   + chunk(b"IDAT", zlib.compress((b"\x00" + bytes(rgb) * 4) * 4)) + chunk(b"IEND", b""))
    texture = import_texture(source, SHARED, name, kind)
    finish(texture, MASTERS)
    return texture


def plain_pictures():
    """The textures the parameters of ``M_AgentSurface`` have when nothing feeds them, by their kind."""
    return {"COLOUR": plain_picture("T_AgentWhite", (255, 255, 255), "COLOUR"),
            "DATA": plain_picture("T_AgentWhiteData", (255, 255, 255), "DATA"),
            "NORMAL": plain_picture("T_AgentFlatNormal", (128, 128, 255), "NORMAL")}


#: The texture parameters of ``M_AgentSurface``: what each is fed from, and of what kind it is.
PICTURES = {"ColorMap": ("color", "COLOUR"), "EmissionMap": ("emission", "COLOUR"), "NormalMap": ("normal", "NORMAL"),
            "RoughnessMap": ("roughness", "DATA"), "MetallicMap": ("metallic", "DATA"), "OpacityMap": ("opacity", "DATA")}
SAMPLERS = {"COLOUR": "SAMPLERTYPE_COLOR", "DATA": "SAMPLERTYPE_MASKS", "NORMAL": "SAMPLERTYPE_NORMAL"}


def master(name, build, usages=()):
    """The shared material ``name``, made by ``build(graph)`` when there is none of this version, and fit for
    ``usages``: only those a level needs, as each is another set of shaders to compile."""
    path = SHARED + "/" + name
    found = load(path)
    if found is not None and tagged(found) == MASTERS:
        lacking = [each for each in usages if not MATERIALS.has_material_usage(found, getattr(unreal.MaterialUsage, each))]
        if lacking:
            for each in lacking:
                MATERIALS.set_material_usage(found, getattr(unreal.MaterialUsage, each))
            MATERIALS.recompile_material(found)
            finish(found, MASTERS)
        return found
    if found is None:
        found = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, SHARED, unreal.Material,
                                                                        unreal.MaterialFactoryNew())
    else:
        MATERIALS.delete_all_material_expressions(found)
    build(Graph(found))
    for each in usages:
        MATERIALS.set_material_usage(found, getattr(unreal.MaterialUsage, each))
    MATERIALS.recompile_material(found)
    finish(found, MASTERS)
    return found


def build_surface(graph):
    """``M_AgentSurface``: a colour, roughness, metal, emission and opacity, each times a texture's."""
    plain = plain_pictures()
    uv = graph.code(4, "return UV * Repeats.xy;", {
        "UV": (graph.node("TextureCoordinate", 5), ""),
        "Repeats": (graph.node("VectorParameter", 5, parameter_name="Repeats",
                               default_value=unreal.LinearColor(1.0, 1.0, 0.0, 0.0)), "")}, "CMOT_FLOAT2")
    maps = {}
    for parameter, (what, kind) in PICTURES.items():
        maps[what] = graph.node("TextureSampleParameter2D", 3, parameter_name=parameter, texture=plain[kind],
                                sampler_type=getattr(unreal.MaterialSamplerType, SAMPLERS[kind]))
        graph.connect(uv, "", maps[what], "UVs")

    def tinted(what, parameter, default):
        colour = graph.node("VectorParameter", 2, parameter_name=parameter, default_value=unreal.LinearColor(*default))
        return graph.code(1, "return Map * Tint;", {"Map": (maps[what], "RGB"), "Tint": (colour, "")})

    def scaled(what, parameter, default):
        """The texture's channel the vector ``<parameter>Channel`` picks (its colour's or its alpha), times a number."""
        value = graph.node("ScalarParameter", 2, parameter_name=parameter, default_value=default)
        channel = graph.node("VectorParameter", 2, parameter_name=parameter + "Channel",
                             default_value=unreal.LinearColor(1.0, 0.0, 0.0, 0.0))
        return graph.code(1, "return (dot(Map, Channel) + MapA * ChannelA) * Value;", {
            "Map": (maps[what], "RGB"), "MapA": (maps[what], "A"), "Channel": (channel, ""), "ChannelA": (channel, "A"),
            "Value": (value, "")}, "CMOT_FLOAT1")

    opacity = scaled("opacity", "Opacity", 1.0)
    graph.surface({"MP_BASE_COLOR": tinted("color", "Color", (0.8, 0.8, 0.8, 1.0)),
                   "MP_EMISSIVE_COLOR": tinted("emission", "Emission", (0.0, 0.0, 0.0, 1.0)),
                   "MP_ROUGHNESS": scaled("roughness", "Roughness", 0.5),
                   "MP_METALLIC": scaled("metallic", "Metallic", 0.0),
                   "MP_NORMAL": maps["normal"], "MP_OPACITY": opacity, "MP_OPACITY_MASK": opacity})


def build_ground(graph):
    """``M_AgentGround``: a picture laid once over a landscape, by where in the world it is."""
    place = graph.code(3, "return (Position - Corner).xy / Size.xy;", {
        "Position": (graph.node("WorldPosition", 4), ""),
        "Corner": (graph.node("VectorParameter", 4, parameter_name="Corner"), ""),
        "Size": (graph.node("VectorParameter", 4, parameter_name="Size",
                            default_value=unreal.LinearColor(100.0, 100.0, 1.0, 1.0)), "")}, "CMOT_FLOAT2")
    picture = graph.node("TextureSampleParameter2D", 2, parameter_name="ColorMap", texture=plain_pictures()["COLOUR"],
                         sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)
    graph.connect(place, "", picture, "UVs")
    graph.surface({"MP_BASE_COLOR": graph.code(1, "return Map;", {"Map": (picture, "RGB")}),
                   "MP_ROUGHNESS": graph.node("ScalarParameter", 1, parameter_name="Roughness", default_value=0.9)})


def instance_of(path, parent):
    """The material instance at ``path``, made if there is none, of ``parent``."""
    folder, name = path.rsplit("/", 1)
    found = load(path)
    if found is None:
        found = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            name, folder, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
        MATERIALS.set_material_instance_parent(found, parent)
    return found


# --------------------------------------------------------------------------------------------
# The level


class Level:
    """The open level's actors, loaded or not, and the actor that keeps what was placed (the ledger)."""

    def __init__(self, name):
        self.name = name
        self.actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        self.anchor = None
        #: Kind and key to [actor's name, hash of what it was made from, ...].
        self.held = {}
        self.refresh()
        if not self.read():  # it stays loaded by itself, unless somebody set it not to
            self.fetch({str(desc.get_editor_property("name")) for desc in self.descs()
                        if str(desc.get_editor_property("label")).startswith(name + "_Sync")})
            self.read()

    def read(self):
        """Whether the anchor is loaded; then what it says is in ``held``."""
        for actor in self.loaded.values():
            tags = [str(tag) for tag in actor.get_editor_property("tags")]
            if tags and tags[0] == MARK + "|" + self.name:
                self.anchor = actor
                for tag in tags[1:]:
                    kind, key, rest = tag.split("|", 2)
                    self.held[kind, key] = rest.split("|")
                return True
        return False

    def refresh(self):
        self.loaded = {str(actor.get_name()): actor for actor in self.actors.get_all_level_actors()}

    def descs(self):
        """The World Partition's descriptors of all actors, loaded or not; none in a level without one."""
        got = unreal.WorldPartitionBlueprintLibrary.get_actor_descs()
        if isinstance(got, tuple):  # success and the list
            got = got[1]
        return list(got or ())

    def fetch(self, names, classes=()):
        """The actors with ``names``, and all of ``classes``, loaded."""
        wanted = [desc.get_editor_property("guid") for desc in self.descs()
                  if (str(desc.get_editor_property("name")) in names
                      or class_of(desc) in classes)
                  and str(desc.get_editor_property("name")) not in self.loaded]
        if wanted:
            unreal.WorldPartitionBlueprintLibrary.load_actors(wanted)
            self.refresh()

    def actor(self, kind, key):
        """The actor the ledger has for ``key``; None if it was deleted."""
        entry = self.held.get((kind, key))
        return None if entry is None else self.loaded.get(entry[0])

    def spawn(self, label, at, kind=None):
        """A new actor at ``at``: of the asset ``kind``, or an empty one whose root is Static."""
        if kind is not None:
            actor = self.actors.spawn_actor_from_object(kind, at)
        else:
            actor = self.actors.spawn_actor_from_class(unreal.Actor, at)
            # Static, as its components will be: a Static component does not stay under a Movable one, and the
            # HLOD builder takes Static ones only.
            actor.root_component.set_mobility(unreal.ComponentMobility.STATIC)
            actor.set_actor_location(at, False, False)
        actor.set_actor_label(label)
        actor.set_folder_path(self.name)
        self.loaded[str(actor.get_name())] = actor
        return actor

    def destroy(self, actor):
        self.loaded.pop(str(actor.get_name()), None)
        self.actors.destroy_actor(actor)

    def keep(self):
        """The ledger written into the anchor's tags."""
        if self.anchor is None:
            self.anchor = self.spawn(self.name + "_Sync", unreal.Vector(0.0, 0.0, 0.0))
            self.anchor.set_editor_property("is_spatially_loaded", False)  # it has to be there to be read
        self.anchor.set_editor_property("tags", [MARK + "|" + self.name] + [
            "|".join([kind, key, *(str(part) for part in rest)]) for (kind, key), rest in sorted(self.held.items())])


class Sync:
    """One run: ``plan`` (Blender's ``sync.json``) taken into the project and the open level."""

    def __init__(self, plan, overwrite=False):
        self.plan = plan
        self.overwrite = overwrite
        self.content = plan["content"]
        self.level = Level(plan["name"])
        self.meshes = {}
        self.did = {"imported": [], "materials": [], "placed": [], "updated": [], "removed": []}
        self.problems = []

    def path(self, relative):
        return os.path.join(FOLDER, *relative.split("/"))

    def trying(self, what, work, *args):
        """``work`` done; if it fails, that is a problem to tell of, and the rest goes on."""
        try:
            return work(*args)
        except Exception as ex:  # noqa: BLE001 (whatever Unreal raises)
            self.problems.append(f"{what}: {ex}")
            unreal.log_warning(f"{what}: {traceback.format_exc()}")
            return None

    def keep(self, kind, key, why):
        """Note that ``key`` stays as it is in Unreal."""
        self.level.held["kept", f"{kind} {key}"] = [why.replace("|", "/")]

    def matches(self, kind, key):
        """``key`` is as in Blender again."""
        self.level.held.pop(("kept", f"{kind} {key}"), None)

    # ---- assets

    def textures(self):
        for name, entry in self.plan["pictures"].items():
            found = load(self.content + "/Textures/" + name)
            if found is None or tagged(found) != entry["hash"]:
                kind = "NORMAL" if entry["normal"] else "COLOUR" if entry["srgb"] else "DATA"
                made = import_texture(self.path(entry["file"]), self.content + "/Textures", name, kind)
                self.trying(name, keep_holes, made, entry.get("cut"))
                finish(made, entry["hash"])
                self.did["imported"].append(name)

    def materials(self):
        if not self.plan["materials"]:
            return
        usages = ["MATUSAGE_INSTANCED_STATIC_MESHES"]
        if self.plan["figures"]:
            usages += ["MATUSAGE_SKELETAL_MESH", "MATUSAGE_MORPH_TARGETS"]
        parent, plain = master(SURFACE, build_surface, usages), plain_pictures()
        for name, entry in self.plan["materials"].items():
            path = self.content + "/Materials/" + name
            found = load(path)
            if found is not None and tagged(found) == entry["hash"]:
                continue
            made = instance_of(path, parent)
            self.paint(made, entry, plain)
            finish(made, entry["hash"])
            self.did["materials"].append(name)

    def paint(self, made, entry, plain):
        """The material instance ``made`` given what ``entry`` says."""
        for parameter, value in (("Color", entry["color"]), ("Emission", entry["emission"])):
            MATERIALS.set_material_instance_vector_parameter_value(made, parameter, unreal.LinearColor(*value, 1.0))
        for parameter in ("Roughness", "Metallic", "Opacity"):
            MATERIALS.set_material_instance_scalar_parameter_value(made, parameter, float(entry[parameter.lower()]))
        repeats = [1.0, 1.0]
        for parameter, (what, kind) in PICTURES.items():
            held = entry["pictures"].get(what)
            texture = None if held is None else load(self.content + "/Textures/" + held["picture"])
            MATERIALS.set_material_instance_texture_parameter_value(made, parameter, texture or plain[kind])
            if held is not None:
                repeats = held["repeats"]
            if kind == "DATA":
                channel = [0.0] * 4
                channel[0 if held is None or held["channel"] is None else held["channel"]] = 1.0
                MATERIALS.set_material_instance_vector_parameter_value(made, what.capitalize() + "Channel",
                                                                       unreal.LinearColor(*channel))
        MATERIALS.set_material_instance_vector_parameter_value(made, "Repeats", unreal.LinearColor(*repeats, 0.0, 0.0))
        overrides = made.get_editor_property("base_property_overrides")
        overrides.set_editor_property("override_blend_mode", True)
        overrides.set_editor_property("blend_mode", getattr(unreal.BlendMode, "BLEND_" + entry["blend"]))
        overrides.set_editor_property("override_opacity_mask_clip_value", True)
        overrides.set_editor_property("opacity_mask_clip_value", CUT)
        overrides.set_editor_property("override_two_sided", True)
        overrides.set_editor_property("two_sided", bool(entry["two_sided"]))
        made.set_editor_property("base_property_overrides", overrides)
        MATERIALS.update_material_instance(made)

    def models(self):
        entries = [(kind, name, entry) for kind in ("models", "figures") for name, entry in self.plan[kind].items()]
        with unreal.ScopedSlowTask(max(len(entries), 1), "Taking {} from Blender".format(self.plan["name"])) as task:
            task.make_dialog(False)
            for kind, name, entry in entries:
                task.enter_progress_frame(1, name)
                self.trying(name, self.model, name, entry, kind)

    def model(self, name, entry, kind):
        """The asset ``name`` imported if it changed, and given its materials."""
        mesh = load(entry["asset"])
        if mesh is None or tagged(mesh) != entry["hash"]:
            if mesh is not None and not tagged(mesh) and not self.overwrite:
                raise RuntimeError("{} is there already and not from here: move it, or run this with "
                                   "overwrite".format(entry["asset"]))
            self.run(entry["script"], self.content + "/" + name)
            mesh = load(entry["asset"])
            if mesh is None:
                raise RuntimeError("its import made no {}".format(entry["asset"]))
            self.dress(mesh, entry, kind)
            finish(mesh, entry["hash"])
            self.did["imported"].append(name)
        elif str(ASSETS.get_metadata_tag(mesh, WORN) or "") != digest(sorted(entry["slots"].items())):
            self.dress(mesh, entry, kind)
            ASSETS.save_loaded_asset(mesh)
        self.meshes[name] = mesh

    def run(self, script, destination):
        """An asset's own import script run, its assets going to ``destination``."""
        path = self.path(script)
        with open(path, encoding="utf-8") as file:
            source = file.read()
        source, found = re.subn(r"(?m)^DESTINATION = .*$", lambda _match: f"DESTINATION = {destination!r}", source,
                                count=1)
        if not found:
            raise RuntimeError(f"{script} says nowhere where it imports to")
        exec(compile(source, path, "exec"),  # noqa: S102 (the script beside this one)
             {"__file__": path, "__name__": "__agent_import__"})

    def dress(self, mesh, entry, kind):
        """``mesh``'s material slots given their materials. One somebody chose here stays, but for ``overwrite``."""
        slots_property = "static_materials" if kind == "models" else "materials"
        slots = list(mesh.get_editor_property(slots_property))
        wanted = {slot_key(slot): self.content + "/Materials/" + name for slot, name in entry["slots"].items()}
        changed = False
        for slot in slots:
            path = wanted.get(slot_key(slot.get_editor_property("material_slot_name")))
            if path is None and len(slots) == 1 and len(wanted) == 1:
                path = next(iter(wanted.values()))
            has = slot.get_editor_property("material_interface")
            now = "" if has is None else package(has.get_path_name())
            free = now == "" or now.startswith("/Engine/") or bool(tagged(has))
            material = load(path) if path is not None and now != path and (free or self.overwrite) else None
            if material is not None:
                slot.set_editor_property("material_interface", material)
                changed = True
        if changed:
            mesh.set_editor_property(slots_property, slots)
        ASSETS.set_metadata_tag(mesh, WORN, digest(sorted(entry["slots"].items())))

    # ---- cells

    def cells(self):
        held = self.level.held
        now = self.plan["cells"]
        todo = [key for key, entry in now.items()
                if self.overwrite or held.get(("cell", key), ["", ""])[1] != entry["hash"]]
        gone = [key for (kind, key), entry in held.items() if kind == "cell" and key not in now
                and (self.overwrite or entry[1] != "gone")]
        self.level.fetch({held["cell", key][0] for key in todo + gone if ("cell", key) in held})
        for key in todo:
            with open(self.path(now[key]["file"]), encoding="utf-8") as file:
                self.trying("cell " + key, self.cell, key, now[key], json.load(file))
        for key in gone:
            self.trying("cell " + key, self.cell, key, None, {"corner": None, "models": {}})

    def cell(self, key, entry, data):
        """The actor of one cell brought to ``data``; ``entry`` None: Blender has nothing there any more."""
        held = self.level.held
        known = held.get(("cell", key))
        actor = self.level.actor("cell", key)
        if known is not None and actor is None:
            if entry is None:
                del held["cell", key]
                self.matches("cell", key)
                return
            if not self.overwrite:
                known[1] = entry["hash"]
                self.keep("cell", key, "its actor was deleted here")
                return
        self.matches("cell", key)
        new = actor is None
        if new:
            actor = self.level.spawn("{}_{}".format(self.level.name, key.replace(",", "_")), unreal.Vector(*data["corner"]))
            # Noted before anything else can fail, so that the next run finds it.
            known = held["cell", key] = [str(actor.get_name()), "", written(self.where(actor))]
        there = {}
        for component in actor.get_components_by_class(unreal.HierarchicalInstancedStaticMeshComponent):
            tags = [str(tag) for tag in component.get_editor_property("component_tags")]
            mine = next((tag.split("|") for tag in tags if tag.startswith(MARK + "|")), None)
            if mine is not None:
                there[mine[1]] = (component, mine[2], mine[3])
        had = {str(tag).split("|")[1] for tag in actor.get_editor_property("tags") if str(tag).startswith(MARK + "|")}
        moved = apart(self.where(actor), known[2])
        done, failed = set(), False
        for name, wanted in data["models"].items():
            if self.meshes.get(name) is None:
                failed = True
                self.problems.append(f"cell {key}: {name} is not in the project")
                if name in there or name in had:
                    done.add(name)
                there.pop(name, None)
                continue
            self.instances(key, actor, name, wanted, there.pop(name, None), name in had, moved)
            done.add(name)
        for name, (component, _hash, seal) in there.items():
            if (moved or self.seal(component) != seal) and not self.overwrite:
                self.keep("cell", f"{key} {name}", "changed here; Blender has none there any more")
            else:
                self.matches("cell", f"{key} {name}")
                self.remove(actor, component)
        actor.set_editor_property("tags", [f"{MARK}|{name}" for name in sorted(done)])
        if entry is None and not actor.get_components_by_class(unreal.StaticMeshComponent):
            self.level.destroy(actor)
            del held["cell", key]
            self.did["removed"].append("cell " + key)
            return
        if moved and self.overwrite:
            known[2] = written(self.where(actor))  # its instances are where Blender has them again
        known[1] = "gone" if entry is None else "" if failed else entry["hash"]  # "": to be tried again
        self.did["placed" if new else "updated"].append("cell " + key)

    def where(self, actor):
        at = actor.get_actor_location()
        return at.x, at.y, at.z

    def instances(self, key, actor, name, wanted, there, had, moved):
        """One model's instances in a cell: ``there``, its component with what it was made from, and its seal."""
        what = f"{key} {name}"
        if there is None:
            if had and not self.overwrite:
                self.keep("cell", what, "taken out here")
                return
            component = self.component(actor, self.meshes[name])
        else:
            component, made_from, seal = there
            changed = moved or self.seal(component) != seal
            if made_from == wanted["hash"] and not (changed and self.overwrite):
                return
            if changed and not self.overwrite:
                self.keep("cell", what, "changed here, and in Blender since")
                self.tag(component, name, wanted["hash"], seal)  # the old seal: it is still somebody's own
                return
            component.clear_instances()
            component.set_static_mesh(self.meshes[name])
        self.matches("cell", what)
        component.add_instances([transform(row) for row in wanted["rows"]], False, True)  # in the world's space
        self.tag(component, name, wanted["hash"], self.seal(component))

    def seal(self, component):
        """What tells whether somebody changed ``component``: its mesh and every instance's place."""
        mesh = component.get_editor_property("static_mesh")
        places = sorted(numbers(component.get_instance_transform(index, False))
                        for index in range(component.get_instance_count()))
        return digest("" if mesh is None else package(mesh.get_path_name()), places)

    def tag(self, component, name, made_from, seal):
        others = [str(tag) for tag in component.get_editor_property("component_tags")
                  if not str(tag).startswith(MARK + "|")]
        component.set_editor_property("component_tags", others + [f"{MARK}|{name}|{made_from}|{seal}"])

    def component(self, actor, mesh):
        """A Hierarchical Instanced Static Mesh component of ``actor`` showing ``mesh``, Static as its root."""
        library = unreal.SubobjectDataBlueprintFunctionLibrary
        subsystem = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
        root = subsystem.k2_gather_subobject_data_for_instance(actor)[0]
        params = unreal.AddNewSubobjectParams(parent_handle=root,
                                              new_class=unreal.HierarchicalInstancedStaticMeshComponent)
        handle, reason = subsystem.add_new_subobject(params)
        if not library.is_handle_valid(handle):
            raise RuntimeError(f"no component added for {mesh.get_name()} ({reason})")
        component = library.get_object(library.get_data(handle))
        component.set_mobility(unreal.ComponentMobility.STATIC)
        component.set_static_mesh(mesh)
        return component

    def remove(self, actor, component):
        """``component`` taken off its actor; emptied, whatever comes of that."""
        component.clear_instances()
        library = unreal.SubobjectDataBlueprintFunctionLibrary
        subsystem = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
        handles = list(subsystem.k2_gather_subobject_data_for_instance(actor))
        for handle in handles:
            if library.get_object(library.get_data(handle)) == component:
                subsystem.k2_delete_subobject_from_instance(handles[0], handle)
                return

    # ---- figures

    def figures(self):
        held, now = self.level.held, self.plan["figures"]
        gone = [key for kind, key in held if kind == "figure" and key not in now]
        self.level.fetch({entry[0] for (kind, key), entry in held.items() if kind == "figure"
                          and (key not in now or self.overwrite or entry[1] != digest(now[key]["place"]))})
        for name, entry in now.items():
            self.trying(name, self.figure, name, entry)
        for name in gone:
            actor = self.level.actor("figure", name)
            if actor is not None and apart(numbers(actor.get_actor_transform()), held["figure", name][2]) \
                    and not self.overwrite:
                self.keep("figure", name, "moved here; Blender has it no more")
                continue
            if actor is not None:
                self.level.destroy(actor)
                self.did["removed"].append(name)
            self.matches("figure", name)
            del held["figure", name]

    def figure(self, name, entry):
        """A figure's actor put where Blender has it."""
        held, place = self.level.held, digest(entry["place"])
        known = held.get(("figure", name))
        if known is not None and known[1] == place and not self.overwrite:
            return
        mesh = self.meshes.get(name)
        if mesh is None:
            raise RuntimeError(f"{name} is not in the project")
        actor = self.level.actor("figure", name)
        if known is not None and not self.overwrite and (
                actor is None or apart(numbers(actor.get_actor_transform()), known[2])):
            known[1] = place
            self.keep("figure", name, "deleted here" if actor is None else "moved here, and in Blender since")
            return
        self.matches("figure", name)
        new = actor is None
        if new:
            actor = self.level.spawn(name, unreal.Vector(*entry["place"][0:3]), mesh)
        at = transform(entry["place"])
        actor.set_actor_location_and_rotation(at.translation, at.rotation.rotator(), False, False)
        held["figure", name] = [str(actor.get_name()), place, written(numbers(actor.get_actor_transform()))]
        self.did["placed" if new else "updated"].append(name)

    # ---- lands

    def lands(self):
        held, now = self.level.held, self.plan["lands"]
        todo = [name for name, entry in now.items()
                if self.overwrite or held.get(("land", name), ["", ""])[1] != entry["hash"]]
        gone = [key for kind, key in held if kind == "land" and key not in now]
        if todo or gone:  # a landscape takes new heights only with all of it loaded
            self.level.fetch(set(), ("Landscape", "LandscapeStreamingProxy"))
        for name in todo:
            self.trying(name, self.land, name, now[name])
        for name in gone:
            actor = self.level.actor("land", name)
            if actor is not None and not self.overwrite:
                self.keep("land", name, "Blender has it no more; delete it here, or run this with overwrite")
                continue
            if actor is not None:
                unreal.get_editor_subsystem(unreal.LandscapeEditorSubsystem).delete_landscape(actor)
                self.level.refresh()
                self.did["removed"].append(name)
            self.matches("land", name)
            del held["land", name]

    def land(self, name, entry):
        """A landscape's heights brought up to date, or the landscape made."""
        held, frame = self.level.held, entry["frame"]
        known, made_in = held.get(("land", name)), digest(json.dumps(frame, sort_keys=True))
        actor = self.level.actor("land", name)
        if known is not None and actor is None and not self.overwrite:
            known[1] = entry["hash"]
            self.keep("land", name, "deleted here")
            return
        if actor is not None and known[2] != made_in and not self.overwrite:
            self.keep("land", name, "its size, place or range of heights changed in Blender, which takes a new "
                                    "landscape: what was sculpted or painted on this one would go; run this with "
                                    "overwrite to have it made anew")
            return  # not noted as taken: overwrite, or the old frame, still brings it
        self.matches("land", name)
        editor = unreal.get_editor_subsystem(unreal.LandscapeEditorSubsystem)
        material = self.ground(name, entry)
        new = actor is None or known[2] != made_in
        if new:
            if actor is not None:
                editor.delete_landscape(actor)
            actor = editor.create_landscape(
                unreal.Vector(*frame["centre"]), unreal.Rotator(0.0, 0.0, 0.0), unreal.Vector(*frame["scale"]),
                unreal.IntPoint(*frame["components"]), frame["sections"], frame["quads"], material, PROXY_GRID)
            actor.set_actor_label(f"{self.level.name}_{name}")
            held["land", name] = [str(actor.get_name()), "", made_in]  # should its heights fail to go in
        elif material is not None and actor.get_editor_property("landscape_material") is None:
            actor.set_editor_property("landscape_material", material)
        editor.import_heightmap_from_file(actor, EDIT_LAYER, self.path(entry["file"]), False, False)
        self.level.refresh()
        held["land", name] = [str(actor.get_name()), entry["hash"], made_in]
        self.did["placed" if new else "updated"].append(name)

    def ground(self, name, entry):
        """The material instance showing the land's colours; None without any."""
        if not entry["colours_written"]:
            return None
        folder = self.content + "/Lands"
        texture = import_texture(self.path(entry["colours"]), folder, "T_" + name, "COLOUR")
        finish(texture, entry["hash"])
        made = instance_of(folder + "/MI_" + name, master(GROUND, build_ground))
        (x, y, _z), (wide, deep) = entry["frame"]["centre"], entry["size"]
        MATERIALS.set_material_instance_texture_parameter_value(made, "ColorMap", texture)
        MATERIALS.set_material_instance_vector_parameter_value(
            made, "Corner", unreal.LinearColor(x - wide / 2.0, y - deep / 2.0, 0.0, 0.0))
        MATERIALS.set_material_instance_vector_parameter_value(made, "Size", unreal.LinearColor(wide, deep, 1.0, 1.0))
        MATERIALS.update_material_instance(made)
        finish(made, entry["hash"])
        return made

    # ---- all of it

    def __call__(self):
        self.trying("textures", self.textures)
        self.trying("materials", self.materials)
        self.models()
        with unreal.ScopedEditorTransaction("Take {} from Blender".format(self.plan["name"])):
            self.lands()
            self.cells()
            self.figures()
            if self.level.anchor is not None or self.level.held:
                self.level.keep()
        placed = any(self.did[what] for what in ("placed", "updated", "removed"))
        advice = []
        if placed:
            advice.append("Save the level to keep this.")
            if any(class_of(desc) == "WorldPartitionHLOD" for desc in self.level.descs()):
                advice.append("Its HLODs show how it was before: build them again (Build > Build HLODs).")
        world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
        return dict(self.did, revision=self.plan["revision"], level=package(world.get_path_name()),
                    kept={key: rest[0] for (kind, key), rest in sorted(self.level.held.items()) if kind == "kept"},
                    problems=self.problems, advice=advice)


def read():
    with open(os.path.join(FOLDER, STATE), encoding="utf-8") as file:
        return json.load(file)


def take(overwrite=False):
    """Blender's changes taken into the open level; what was done."""
    report = Sync(read(), overwrite)()
    spare = os.path.join(FOLDER, "." + ANSWER)
    with open(spare, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=1)
    os.replace(spare, os.path.join(FOLDER, ANSWER))
    unreal.log("AGENT_UE " + json.dumps(report, sort_keys=True))
    count = {what: len(report[what]) for what in ("imported", "materials", "placed", "updated", "removed")}
    unreal.log("Taken from Blender: {imported} assets and {materials} materials imported, {placed} things placed, "
               "{updated} updated, {removed} removed".format(**count))
    for what, why in report["kept"].items():
        unreal.log_warning(f"Kept as it is here: {what} ({why})")
    for problem in report["problems"]:
        unreal.log_error(problem)
    for each in report["advice"]:
        unreal.log(each)
    return report


# --------------------------------------------------------------------------------------------
# Watching


def stop():
    """The watch on this folder ended, if there is one; whether there was."""
    watches = getattr(unreal, "_agent_sync_watches", {})
    handle = watches.pop(FOLDER, None)
    if handle is not None:
        unreal.unregister_slate_post_tick_callback(handle)
    return handle is not None


def open_level():
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    return "" if world is None else package(world.get_path_name())


def watch():
    """Take each change as Blender sends it, in the level open now and in no other, and not while playing."""
    stop()
    path = os.path.join(FOLDER, STATE)
    seen = {"at": os.stat(path).st_mtime_ns, "next": time.monotonic() + 1.0, "level": open_level()}

    def tick(_seconds):
        if time.monotonic() < seen["next"]:
            return
        seen["next"] = time.monotonic() + 1.0
        try:
            at = os.stat(path).st_mtime_ns
        except OSError:
            return  # Blender is writing it, or the folder is away
        if at == seen["at"] or open_level() != seen["level"] \
                or unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).is_in_play_in_editor():
            return
        seen["at"] = at
        try:
            take()
        except Exception:  # noqa: BLE001 (a tick that raises is called again for ever)
            unreal.log_error(f"Blender's changes were not taken: {traceback.format_exc()}")

    if not hasattr(unreal, "_agent_sync_watches"):
        unreal._agent_sync_watches = {}
    unreal._agent_sync_watches[FOLDER] = unreal.register_slate_post_tick_callback(tick)
    unreal.log("Watching {}: {} is brought up to date whenever Blender sends.".format(FOLDER, seen["level"]))


def main(words):
    """What the command says; ``AGENT_UE_ARG_*`` for a run without a window (``tools/agent/unreal/sync.py``)."""
    words = [word.lower().lstrip("-") for word in words] + os.environ.get("AGENT_UE_ARG_WORDS", "").split()
    unknown = [word for word in words if word not in ("watch", "stop", "overwrite", "save")]
    if unknown:
        raise ValueError(f"{unknown[0]}? What can be said is watch, stop, overwrite and save")
    if "stop" in words:
        unreal.log("No longer watching." if stop() else "Nothing was being watched.")
        return
    level = os.environ.get("AGENT_UE_ARG_LEVEL", "")
    if level and not unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).load_level(level):
        raise RuntimeError(f"the level {level} did not open")
    take("overwrite" in words)
    if "save" in words and not unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True):
        raise RuntimeError("the level was not saved")
    if "watch" in words:
        watch()


main(sys.argv[1:])
