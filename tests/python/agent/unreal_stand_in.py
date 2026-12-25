# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: basic

"""
A stand-in for the Unreal Editor's Python, for ``test_sync.py``: a project's assets with their metadata, and one level
whose actors are loaded or not. It has only what ``agent.export``'s scripts use, under the names Unreal's documentation
gives, and raises for any other name, property or material pin; it is no proof that Unreal does the same.
"""

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest import mock


class Refused(Exception):
    """What Unreal raises for a name it does not have, or a thing it does not do."""


class Held:
    """Something with editor properties: only those of its class can be read or set."""

    PROPERTIES: ClassVar = {}

    def __init__(self, **values):
        self.values: dict[str, Any] = {name: value() if callable(value) else value
                                       for name, value in self.all_properties().items()}
        for name, value in values.items():
            self.set_editor_property(name, value)

    @classmethod
    def all_properties(cls):
        found = {}
        for each in reversed(cls.__mro__):
            found.update(getattr(each, "PROPERTIES", {}))
        return found

    def get_editor_property(self, name):
        if name not in self.values:
            raise Refused(f"{type(self).__name__}: Failed to find property '{name}'")
        value = self.values[name]
        return list(value) if isinstance(value, list) else value

    def set_editor_property(self, name, value):
        if name not in self.values:
            raise Refused(f"{type(self).__name__}: Failed to find property '{name}'")
        self.values[name] = list(value) if isinstance(value, (list, tuple)) else value


class Options(Held):
    """Import options, whose properties the export's own tests check: any name goes."""

    def get_editor_property(self, name):
        return self.values.setdefault(name, Options())

    def set_editor_property(self, name, value):
        self.values[name] = value


class Vector:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = float(x), float(y), float(z)


class Vector4:
    def __init__(self, x=0.0, y=0.0, z=0.0, w=0.0):
        self.x, self.y, self.z, self.w = float(x), float(y), float(z), float(w)


class Quat:
    def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0):
        size = math.sqrt(x * x + y * y + z * z + w * w)
        self.x, self.y, self.z, self.w = x / size, y / size, z / size, w / size

    def rotator(self):
        return Rotator(quat=self)


class Rotator:
    def __init__(self, roll=0.0, pitch=0.0, yaw=0.0, quat=None):
        assert quat is not None or not (roll or pitch or yaw)
        self.quat = quat or Quat()


class Transform:
    def __init__(self, location=None, rotation=None, scale=None):
        self.translation = location or Vector()
        self.rotation = (rotation or Rotator()).quat
        self.scale3d = scale or Vector(1.0, 1.0, 1.0)


class LinearColor:
    def __init__(self, r=0.0, g=0.0, b=0.0, a=1.0):
        self.rgba = (float(r), float(g), float(b), float(a))


class IntPoint:
    def __init__(self, x, y):
        self.x, self.y = x, y


# ---- assets


class Asset(Held):
    def __init__(self, path, **values):
        super().__init__(**values)
        self.path = path
        self.metadata = {}
        self.saves = 0

    def get_name(self):
        return self.path.rsplit("/", 1)[-1]

    def get_path_name(self):
        return f"{self.path}.{self.get_name()}"


class Texture2D(Asset):
    PROPERTIES: ClassVar = {"compression_settings": None, "srgb": True, "flip_green_channel": False,
                            "do_scale_mips_for_alpha_coverage": False, "alpha_coverage_thresholds": Vector4}


class StaticMaterial(Held):
    PROPERTIES: ClassVar = {"material_slot_name": "", "material_interface": None}


class SkeletalMaterial(StaticMaterial):
    pass


class StaticMesh(Asset):
    PROPERTIES: ClassVar = {"static_materials": list, "light_map_coordinate_index": 0, "light_map_resolution": 4}


class SkeletalMesh(Asset):
    PROPERTIES: ClassVar = {"materials": list, "lod_info": list, "skeleton": None, "physics_asset": None,
                  "post_process_anim_blueprint": None}


class Skeleton(Asset):
    pass


class PhysicsAsset(Asset):
    pass


class Material(Asset):
    PROPERTIES: ClassVar = {"blend_mode": "BLEND_OPAQUE", "two_sided": False}

    def __init__(self, path, **values):
        super().__init__(path, **values)
        self.nodes, self.outputs, self.usages, self.compiled = [], {}, set(), 0


class Overrides(Held):
    PROPERTIES: ClassVar = {"override_blend_mode": False, "blend_mode": "BLEND_OPAQUE", "override_two_sided": False,
                  "two_sided": False, "override_opacity_mask_clip_value": False, "opacity_mask_clip_value": 0.333}


class MaterialInstanceConstant(Asset):
    PROPERTIES: ClassVar = {"base_property_overrides": Overrides}

    def __init__(self, path, **values):
        super().__init__(path, **values)
        self.parent, self.parameters = None, {}


#: Each material node's inputs and outputs, and what can be set on it.
NODES = {
    "Custom": ((), ("",), ("code", "output_type", "inputs", "description")),
    "TextureCoordinate": ((), ("",), ("coordinate_index",)),
    "WorldPosition": ((), ("",), ()),
    "VectorParameter": ((), ("", "R", "G", "B", "A"), ("parameter_name", "default_value")),
    "ScalarParameter": ((), ("",), ("parameter_name", "default_value")),
    "TextureSampleParameter2D": (("UVs",), ("RGB", "R", "G", "B", "A", "RGBA"),
                                 ("parameter_name", "texture", "sampler_type")),
    "SubstrateShadingModels": (("Base Color", "Metallic", "Specular", "Roughness", "Normal", "Emissive Color",
                                "Opacity"), ("",), ()),
}


class Node(Held):
    KIND = ""

    def __init__(self, material):
        super().__init__()
        self.values = dict.fromkeys(NODES[self.KIND][2])
        self.material, self.fed = material, {}

    def get_name(self):
        return "MaterialExpression" + self.KIND

    def pins(self):
        return [str(each.get_editor_property("input_name")) for each in self.values["inputs"] or ()] \
            if self.KIND == "Custom" else list(NODES[self.KIND][0])


# ---- the level


class Component(Held):
    PROPERTIES: ClassVar = {"component_tags": list, "static_mesh": None}

    def __init__(self, actor, parent):
        super().__init__()
        self.actor, self.parent, self.mobility, self.places = actor, parent, "MOVABLE", []

    def set_mobility(self, mobility):
        if mobility == "STATIC" and self.parent is not None and self.parent.mobility != "STATIC":
            raise Refused("a Static component under a Movable parent")
        self.mobility = mobility

    def set_static_mesh(self, mesh):
        assert isinstance(mesh, StaticMesh)
        self.values["static_mesh"] = mesh

    def add_instances(self, transforms, should_return_indices, world_space=False):
        assert self.values["static_mesh"] is not None, "instances of nothing"
        at = self.actor.at.translation if world_space else Vector()
        for each in transforms:
            place = each.translation
            self.places.append(Transform(Vector(place.x - at.x, place.y - at.y, place.z - at.z),
                                         each.rotation.rotator(), each.scale3d))

    def clear_instances(self):
        self.places = []

    def get_instance_count(self):
        return len(self.places)

    def get_instance_transform(self, index, world_space=False):
        place = self.places[index]
        if not world_space:
            return place
        at, mine = self.actor.at.translation, place.translation
        return Transform(Vector(mine.x + at.x, mine.y + at.y, mine.z + at.z), place.rotation.rotator(), place.scale3d)


class StaticMeshComponent(Component):
    pass


class HierarchicalInstancedStaticMeshComponent(StaticMeshComponent):
    pass


class Actor(Held):
    PROPERTIES: ClassVar = {"tags": list, "is_spatially_loaded": True}

    def __init__(self, level, at):
        super().__init__()
        level.made += 1
        self.level, self.name, self.at = level, f"{type(self).__name__}_{level.made}", at
        self.label, self.folder = self.name, ""
        self.root_component = Component(self, None)
        self.components = []

    def get_name(self):
        return self.name

    def get_actor_label(self):
        return self.label

    def set_actor_label(self, label):
        self.label = str(label)

    def set_folder_path(self, folder):
        self.folder = str(folder)

    def get_actor_location(self):
        return self.at.translation

    def get_actor_transform(self):
        return self.at

    def set_actor_location(self, at, sweep, teleport):
        self.at = Transform(at, self.at.rotation.rotator(), self.at.scale3d)

    def set_actor_location_and_rotation(self, at, turned, sweep, teleport):
        self.at = Transform(at, turned, self.at.scale3d)

    def get_components_by_class(self, kind):
        return [each for each in self.components if isinstance(each, kind)]


class SkeletalMeshActor(Actor):
    pass


class Landscape(Actor):
    PROPERTIES: ClassVar = {"landscape_material": None}

    def __init__(self, level, at):
        super().__init__(level, at)
        self.size, self.layers = (0, 0), {}


class WorldPartitionHLOD(Actor):
    pass


class ActorDesc(Held):
    PROPERTIES: ClassVar = {"guid": None, "name": "", "label": "", "native_class": None}


class Level:
    """The open level."""

    def __init__(self, path="/Game/Maps/Open", *, partitioned=True):
        self.path, self.partitioned = path, partitioned
        self.made = 0
        self.actors, self.loaded = [], set()
        #: The names of the actors loaded since ``reopen``.
        self.fetched = []

    def reopen(self):
        """As after opening the level again: only what is always loaded is."""
        self.fetched = []
        self.loaded = {actor for actor in self.actors
                       if not (self.partitioned and actor.values["is_spatially_loaded"])}

    def add(self, actor):
        self.actors.append(actor)
        self.loaded.add(actor)
        return actor


class Editor:
    """A project and its open level, seen by a script as the module ``unreal`` (``as_module``)."""

    def __init__(self, folder, *, partitioned=True, substrate=True):
        self.folder = Path(folder)
        self.level = Level(partitioned=partitioned)
        self.assets = {}
        self.substrate = substrate
        self.logged = {"log": [], "warning": [], "error": []}
        self.imports = []
        self.refused = set()
        self.ticks = {}
        self.playing = False
        self.transactions = []
        self.module = self._module()

    def run(self, script, *words):
        """``py "<script>" <words>``."""
        source = Path(script).read_text(encoding="utf-8")
        with mock.patch.dict("sys.modules", {"unreal": self.module}), mock.patch("sys.argv", [str(script), *words]):
            exec(compile(source, str(script), "exec"),  # noqa: S102 (the script under test)
                 {"__name__": "__main__", "__file__": str(script)})
        return json.loads((Path(script).parent / "unreal.json").read_text())

    def placed(self):
        """Each instanced component's mesh name to the world places it shows, over the whole level."""
        found = {}
        for actor in self.level.actors:
            for component in actor.components:
                name = component.values["static_mesh"].get_name()
                for index in range(component.get_instance_count()):
                    at = component.get_instance_transform(index, True).translation
                    found.setdefault(name, []).append((round(at.x, 1) + 0.0, round(at.y, 1) + 0.0, round(at.z, 1) + 0.0))
        return {name: sorted(places) for name, places in found.items()}

    def cell(self, label):
        """The actor labelled ``label``."""
        return next(actor for actor in self.level.actors if actor.label == label)

    def import_file(self, task):
        """What Unreal makes of one ``AssetImportTask``."""
        source = Path(task.get_editor_property("filename"))
        assert source.is_file(), source
        self.imports.append(source.name)
        if source.name in self.refused:
            return
        name = task.get_editor_property("destination_name") or source.stem
        path = f"{task.get_editor_property('destination_path')}/{name}"
        slots = None
        if source.suffix.lower() in (".png", ".jpg", ".jpeg", ".tga", ".exr"):
            kind = Texture2D
        else:
            manifest = json.loads((source.parent / "manifest.json").read_text())
            kind = SkeletalMesh if manifest.get("skeletal") or name.startswith("SK_") else StaticMesh
            slots = [str(each) for each in slot_names(source)]
        asset = self.assets.get(path)
        if asset is None:
            asset = self.assets[path] = kind(path)
        assert isinstance(asset, kind), (path, kind)
        if slots is not None:
            prop, entry = (("materials", SkeletalMaterial) if kind is SkeletalMesh
                           else ("static_materials", StaticMaterial))
            had = {each.values["material_slot_name"]: each.values["material_interface"] for each in asset.values[prop]}
            asset.values[prop] = [entry(material_slot_name=slot, material_interface=had.get(slot))
                                  for slot in slots]  # what a slot had stays on it
            if kind is SkeletalMesh and asset.values["skeleton"] is None:
                asset.values["skeleton"] = self.assets[path + "_Skeleton"] = Skeleton(path + "_Skeleton")
        task.values["imported_object_paths"] = [asset.get_path_name()]

    def _module(self):
        editor = self

        class Tools:
            @staticmethod
            def import_asset_tasks(tasks):
                for task in tasks:
                    editor.import_file(task)

            @staticmethod
            def create_asset(name, folder, kind, _factory):
                path = f"{folder}/{name}"
                assert path not in editor.assets, path
                editor.assets[path] = kind(path)
                return editor.assets[path]

        class AssetImportTask(Held):
            PROPERTIES: ClassVar = {"filename": "", "destination_path": "", "destination_name": "", "automated": False,
                          "replace_existing": False, "save": False, "options": None, "factory": None,
                          "imported_object_paths": list}

        class EditorAssetLibrary:
            @staticmethod
            def does_asset_exist(path):
                return path.split(".")[0] in editor.assets

            @staticmethod
            def load_asset(path):
                return editor.assets.get(path.split(".")[0])

            @staticmethod
            def get_metadata_tag(asset, tag):
                return asset.metadata.get(tag, "")

            @staticmethod
            def set_metadata_tag(asset, tag, value):
                assert isinstance(value, str), value
                asset.metadata[tag] = value

            @staticmethod
            def save_loaded_asset(asset):
                asset.saves += 1
                return True

        class MaterialEditingLibrary:
            @staticmethod
            def create_material_expression(material, kind, _x, _y):
                material.nodes.append(kind(material))
                return material.nodes[-1]

            @staticmethod
            def delete_all_material_expressions(material):
                material.nodes, material.outputs = [], {}

            @staticmethod
            def get_material_expression_input_names(node):
                return node.pins()

            @staticmethod
            def connect_material_expressions(source, out, target, pin):
                if out not in NODES[source.KIND][1] and not (out == "" and source.KIND != "Custom"):
                    return False
                if pin not in target.pins():
                    return False
                target.fed[pin] = (source, out)
                return True

            @staticmethod
            def connect_material_property(source, out, prop):
                front = source.KIND == "SubstrateShadingModels"
                assert front == (prop == "MP_FRONT_MATERIAL"), prop
                source.material.outputs[prop] = source
                return True

            @staticmethod
            def recompile_material(material):
                material.compiled += 1
                return []

            @staticmethod
            def has_material_usage(material, usage):
                return usage in material.usages

            @staticmethod
            def set_material_usage(material, usage):
                material.usages.add(usage)
                return True

            @staticmethod
            def set_material_instance_parent(instance, parent):
                assert isinstance(parent, Material)
                instance.parent = parent

            @staticmethod
            def _set(instance, name, value, kind):
                known = {str(node.values["parameter_name"]) for node in instance.parent.nodes if node.KIND == kind}
                assert name in known, f"{instance.parent.get_name()} has no {name}: {sorted(known)}"
                instance.parameters[name] = value

            @classmethod
            def set_material_instance_vector_parameter_value(cls, instance, name, value):
                assert isinstance(value, LinearColor)
                cls._set(instance, name, value.rgba, "VectorParameter")

            @classmethod
            def set_material_instance_scalar_parameter_value(cls, instance, name, value):
                assert isinstance(value, float)
                cls._set(instance, name, value, "ScalarParameter")

            @classmethod
            def set_material_instance_texture_parameter_value(cls, instance, name, value):
                assert isinstance(value, Texture2D)
                cls._set(instance, name, value, "TextureSampleParameter2D")

            @staticmethod
            def update_material_instance(_instance):
                """Stands in for showing it."""

        class Actors:
            @staticmethod
            def get_all_level_actors():
                return [actor for actor in editor.level.actors if actor in editor.level.loaded]

            @staticmethod
            def spawn_actor_from_class(kind, at):
                assert editor.transactions, "a change to the level that undo does not take back"
                return editor.level.add(kind(editor.level, Transform(at)))

            @staticmethod
            def spawn_actor_from_object(asset, at):
                assert editor.transactions
                assert isinstance(asset, SkeletalMesh)
                return editor.level.add(SkeletalMeshActor(editor.level, Transform(at)))

            @staticmethod
            def destroy_actor(actor):
                assert editor.transactions
                editor.level.actors.remove(actor)
                editor.level.loaded.discard(actor)
                return True

        class WorldPartitionBlueprintLibrary:
            @staticmethod
            def get_actor_descs():
                if not editor.level.partitioned:
                    return None
                return [ActorDesc(guid=actor, name=actor.name, label=actor.label,
                                  native_class=SimpleNamespace(get_name=lambda actor=actor: type(actor).__name__))
                        for actor in editor.level.actors]

            @staticmethod
            def load_actors(guids):
                for actor in guids:
                    editor.level.loaded.add(actor)
                    editor.level.fetched.append(actor.label)

        class Subobjects:
            @staticmethod
            def k2_gather_subobject_data_for_instance(actor):
                return [actor.root_component, *actor.components]

            @staticmethod
            def add_new_subobject(params):
                assert editor.transactions
                actor = params.parent_handle.actor
                actor.components.append(params.new_class(actor, params.parent_handle))
                return actor.components[-1], ""

            @staticmethod
            def k2_delete_subobject_from_instance(context, handle):
                assert context is handle.actor.root_component
                handle.actor.components.remove(handle)
                return 1

        class Landscapes:
            @staticmethod
            def create_landscape(centre, _turn, scale, components, sections, quads, material, grid):
                assert editor.transactions
                assert max(components.x, components.y) <= 16
                assert quads in (7, 15, 31, 63, 127, 255)
                assert sections in (1, 2)
                assert grid >= 1
                made = editor.level.add(Landscape(editor.level, Transform(centre, None, scale)))
                made.size = (components.x * sections * quads + 1, components.y * sections * quads + 1)
                made.layers = {"Layer": None}
                made.values["landscape_material"] = material
                return made

            @staticmethod
            def import_heightmap_from_file(landscape, layer, file, _flip_x, _flip_y):
                assert layer in landscape.layers
                header = Path(file).read_bytes()[16:24]
                assert landscape.size == (int.from_bytes(header[:4], "big"), int.from_bytes(header[4:], "big"))
                landscape.layers[layer] = Path(file).read_bytes()

            @staticmethod
            def delete_landscape(landscape):
                Actors.destroy_actor(landscape)

        class Meshes:
            """The static and skeletal mesh subsystems, as far as an import script asks."""

            get_lod_count = staticmethod(lambda _mesh: 1)
            get_num_uv_channels = staticmethod(lambda _mesh, _level: 1)
            get_lod_build_settings = staticmethod(lambda _mesh, _level: Options())
            set_lod_build_settings = staticmethod(lambda _mesh, _level, _settings: None)
            set_lods_with_notification = staticmethod(lambda _mesh, _options, _apply: 1)
            import_lod = staticmethod(lambda _mesh, level, file: level if Path(file).is_file() else -1)

        class SkinnedMeshes(Meshes):
            @staticmethod
            def create_physics_asset(mesh, set_to_mesh):
                path = mesh.path + "_PhysicsAsset"
                made = editor.assets[path] = PhysicsAsset(path)
                if set_to_mesh:
                    mesh.values["physics_asset"] = made
                return made

        subsystems = {
            "EditorActorSubsystem": Actors, "SubobjectDataSubsystem": Subobjects, "LandscapeEditorSubsystem": Landscapes,
            "StaticMeshEditorSubsystem": Meshes, "SkeletalMeshEditorSubsystem": SkinnedMeshes,
            "UnrealEditorSubsystem": SimpleNamespace(get_editor_world=lambda: SimpleNamespace(
                get_path_name=lambda: f"{editor.level.path}.{editor.level.path.rsplit('/', 1)[-1]}")),
            "LevelEditorSubsystem": SimpleNamespace(is_in_play_in_editor=lambda: editor.playing,
                                                    load_level=lambda path: path == editor.level.path),
        }

        class Names:
            """An Unreal enum, or a class that is only named: each name is its own value."""

            def __init__(self, *names):
                self.__dict__.update({name: name for name in names})

        class Transaction:
            def __init__(self, name):
                self.name = name

            def __enter__(self):
                editor.transactions.append(self.name)

            def __exit__(self, *_error):
                editor.transactions.pop()

        class SlowTask:
            def __init__(self, work, _name):
                self.work = work

            def __enter__(self):
                return self

            def __exit__(self, *_error):
                """Nothing to end."""

            def make_dialog(self, can_cancel=False):
                """No window here."""

            def enter_progress_frame(self, work=1.0, desc=""):
                self.work -= work
                assert self.work >= 0

        def register(callback):
            handle = object()
            editor.ticks[handle] = callback
            return handle

        return SimpleNamespace(
            **{name: name for name in subsystems if name != "SkeletalMeshEditorSubsystem"},
            SkeletalMeshEditorSubsystem=SkinnedMeshes,  # some of its functions are called on the class
            **{"MaterialExpression" + kind: type("MaterialExpression" + kind, (Node,), {"KIND": kind}) for kind in NODES},
            get_editor_subsystem=lambda kind: subsystems[getattr(kind, "__name__", kind)] if isinstance(kind, str)
            else kind, get_engine_subsystem=subsystems.__getitem__,
            AssetToolsHelpers=SimpleNamespace(get_asset_tools=lambda: Tools), AssetImportTask=AssetImportTask,
            EditorAssetLibrary=EditorAssetLibrary, MaterialEditingLibrary=MaterialEditingLibrary,
            WorldPartitionBlueprintLibrary=WorldPartitionBlueprintLibrary,
            SubobjectDataBlueprintFunctionLibrary=SimpleNamespace(
                is_handle_valid=lambda handle: handle is not None, get_data=lambda handle: handle,
                get_object=lambda data: data),
            AddNewSubobjectParams=lambda parent_handle, new_class: SimpleNamespace(
                parent_handle=parent_handle, new_class=new_class),
            EditorLoadingAndSavingUtils=SimpleNamespace(save_dirty_packages=lambda _maps, _content: True),
            SystemLibrary=SimpleNamespace(get_console_variable_int_value=lambda name: int(
                name == "r.Substrate" and editor.substrate)),
            Paths=SimpleNamespace(project_saved_dir=lambda: str(editor.folder),
                                  convert_relative_path_to_full=os.path.abspath),
            ComponentMobility=Names("STATIC", "STATIONARY", "MOVABLE"),
            TextureCompressionSettings=Names("TC_DEFAULT", "TC_MASKS", "TC_NORMALMAP", "TC_HALF_FLOAT"),
            MaterialSamplerType=Names("SAMPLERTYPE_COLOR", "SAMPLERTYPE_MASKS", "SAMPLERTYPE_NORMAL"),
            CustomMaterialOutputType=Names("CMOT_FLOAT1", "CMOT_FLOAT2", "CMOT_FLOAT3", "CMOT_FLOAT4"),
            MaterialProperty=Names("MP_BASE_COLOR", "MP_EMISSIVE_COLOR", "MP_ROUGHNESS", "MP_METALLIC", "MP_NORMAL",
                                   "MP_OPACITY", "MP_OPACITY_MASK", "MP_FRONT_MATERIAL"),
            MaterialUsage=Names("MATUSAGE_INSTANCED_STATIC_MESHES", "MATUSAGE_SKELETAL_MESH", "MATUSAGE_MORPH_TARGETS"),
            BlendMode=Names("BLEND_OPAQUE", "BLEND_MASKED", "BLEND_TRANSLUCENT"),
            FBXImportType=Names("FBXIT_STATIC_MESH", "FBXIT_SKELETAL_MESH", "FBXIT_ANIMATION"),
            FBXNormalImportMethod=Names("FBXNIM_IMPORT_NORMALS_AND_TANGENTS"),
            FBXAnimationLengthImportType=Names("FBXALIT_EXPORTED_TIME"),
            CustomInput=type("CustomInput", (Held,), {"PROPERTIES": {"input_name": ""}}),
            FbxImportUI=Options, EditorScriptingMeshReductionOptions=Options,
            EditorScriptingMeshReductionSettings=lambda **values: values,
            MaterialFactoryNew=object, MaterialInstanceConstantFactoryNew=object,
            ScopedEditorTransaction=Transaction, ScopedSlowTask=SlowTask,
            register_slate_post_tick_callback=register, unregister_slate_post_tick_callback=editor.ticks.pop,
            load_asset=EditorAssetLibrary.load_asset,
            log=editor.logged["log"].append, log_warning=editor.logged["warning"].append,
            log_error=editor.logged["error"].append,
            **{each.__name__: each for each in (
                Actor, HierarchicalInstancedStaticMeshComponent, IntPoint, LinearColor, Material,
                MaterialInstanceConstant, PhysicsAsset, Quat, Rotator, SkeletalMesh, Skeleton, StaticMesh,
                StaticMeshComponent, Texture2D, Transform, Vector)})

    def tick(self):
        """One Slate tick."""
        for callback in list(self.ticks.values()):
            callback(0.016)


def slot_names(fbx):
    """The names of the materials that some face in an FBX file has: Unreal makes slots of those only."""
    from io_scene_fbx import parse_fbx  # Blender's own add-on

    root: Any = parse_fbx.parse(str(fbx))[0]
    objects = next(each for each in root.elems if each.id == b"Objects").elems
    links = [each.props for each in next(each for each in root.elems if each.id == b"Connections").elems]
    names = {each.props[0]: each.props[1].split(b"\x00")[0].decode() for each in objects if each.id == b"Material"}
    used = set()
    for mesh in (each for each in objects if each.id == b"Geometry"):
        holders = {link[2] for link in links if link[1] == mesh.props[0]}
        held = [link[1] for link in links if link[2] in holders and link[1] in names]
        for layer in (each for each in mesh.elems if each.id == b"LayerElementMaterial"):
            faces = next(each for each in layer.elems if each.id == b"Materials").props[0]
            used.update(held[index] for index in set(faces) if index < len(held))
    return [name for key, name in names.items() if key in used]
