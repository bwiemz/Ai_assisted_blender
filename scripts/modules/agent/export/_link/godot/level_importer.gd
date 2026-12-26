# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: MIT

## Reads a level Blender sent (.blenderlevel, which says what stands where) as a scene, or what is scattered over one
## (.blenderscatter), which is written alike.
@tool
extends EditorImportPlugin

const FORMAT := "AGENT_LEVEL"

## Whether this reads what is scattered.
var scattered := false


func _get_importer_name() -> String:
	return "blender_link.scatter" if scattered else "blender_link.level"


func _get_visible_name() -> String:
	return "Blender Scatter" if scattered else "Blender Level"


func _get_recognized_extensions() -> PackedStringArray:
	return ["blenderscatter" if scattered else "blenderlevel"]


func _get_save_extension() -> String:
	return "scn"


func _get_resource_type() -> String:
	return "PackedScene"


func _get_format_version() -> int:
	return 2


func _get_priority() -> float:
	return 1.0


func _get_import_order() -> int:
	return ResourceImporter.IMPORT_ORDER_SCENE + (50 if scattered else 100)  # after what it is made of


func _can_import_threaded() -> bool:
	return false


func _get_preset_count() -> int:
	return 1


func _get_preset_name(_preset: int) -> String:
	return "Default"


func _get_import_options(_path: String, _preset: int) -> Array[Dictionary]:
	return []


func _get_option_visibility(_path: String, _option: StringName, _options: Dictionary) -> bool:
	return true


func _import(source: String, save_path: String, _options: Dictionary, _variants: Array[String],
		_made: Array[String]) -> Error:
	var level: Variant = JSON.parse_string(FileAccess.get_file_as_string(source))
	if not level is Dictionary or level.get("format") != FORMAT:
		push_error("%s is not what Blender wrote" % source)
		return ERR_FILE_CORRUPT
	var files: Dictionary = {}
	var folder := source.get_base_dir().get_base_dir() if scattered else source.get_base_dir()
	for kind: String in ["models", "figures", "scattered"]:
		files[kind] = {}
		for each: Dictionary in level[kind]:
			files[kind][each["name"]] = folder.path_join(each["file"])
	var root := Node3D.new()
	root.name = level["name"]
	var parents: Dictionary = {"": root}
	var meshes: Dictionary = {}
	var missing: Dictionary = {}
	for thing: Dictionary in level["things"]:
		var node: Node3D
		match thing["kind"]:
			"model", "figure":
				node = _instance(files[thing["kind"] + "s"].get(thing["of"], ""))
			"scattered":
				node = _instance(files["scattered"].get(thing["of"], ""))
			"many":
				if not meshes.has(thing["of"]):
					meshes[thing["of"]] = _mesh(files["models"].get(thing["of"], ""))
				node = _many(meshes[thing["of"]], thing["rows"])
			"light":
				node = _light(thing["light"])
			"empty":
				node = Marker3D.new()
			_:
				node = Node3D.new()
		if node == null:
			missing[thing["of"]] = true
			continue
		node.name = thing["name"]
		node.transform = _place(thing["place"])
		if thing["of"] != "":
			node.set_meta(&"of", thing["of"])  # which model it shows
		parents[thing["parent"]].add_child(node)
		node.owner = root
		if thing["kind"] == "group":
			parents[thing["name"]] = node
	for name in missing:
		push_error("%s: %s is not in the project" % [source.get_file(), name])
	var packed := PackedScene.new()
	var error := packed.pack(root)
	root.free()
	if error == OK:
		error = ResourceSaver.save(packed, save_path + "." + _get_save_extension(), ResourceSaver.FLAG_COMPRESS)
	return error


## A model or figure as an instance of its file: null without one.
func _instance(path: String) -> Node3D:
	var scene := load(path) as PackedScene if ResourceLoader.exists(path) else null
	return null if scene == null else scene.instantiate(PackedScene.GEN_EDIT_STATE_INSTANCE) as Node3D


## The mesh in a model's file, as that is now: what the editor holds may be from before.
func _mesh(path: String) -> Mesh:
	if not ResourceLoader.exists(path):
		return null
	var scene := ResourceLoader.load(path, "PackedScene", ResourceLoader.CACHE_MODE_IGNORE) as PackedScene
	var root := scene.instantiate() if scene != null else null
	if root == null:
		return null
	var found: Mesh = null
	for node: MeshInstance3D in root.find_children("*", "MeshInstance3D", true, false):
		found = node.mesh
		break
	root.free()
	return found


## Many of one mesh, drawn as one: twelve numbers for each, the way Godot itself keeps them.
func _many(mesh: Mesh, rows: Array) -> MultiMeshInstance3D:
	if mesh == null:
		return null
	var many := MultiMesh.new()
	many.transform_format = MultiMesh.TRANSFORM_3D
	many.mesh = mesh
	many.instance_count = rows.size() / 12
	many.buffer = PackedFloat32Array(rows)  # one by one, they would be lost where Godot runs without a screen
	# Under another name each time: Godot would fill the one in an open scene anew, and complain that it is not empty.
	many.resource_scene_unique_id = "Many_%d_%d" % [Time.get_ticks_usec(), randi()]
	var node := MultiMeshInstance3D.new()
	node.multimesh = many
	return node


func _light(about: Dictionary) -> Light3D:
	var light: Light3D
	match about["type"]:
		"SUN":
			light = DirectionalLight3D.new()
		"SPOT":
			var spot := SpotLight3D.new()
			spot.spot_range = about["range"]
			spot.spot_attenuation = 2.0
			spot.spot_angle = clampf(about["angle"] / 2.0, 0.5, 89.9)
			# Half as bright as far from the edge as in Blender.
			spot.spot_angle_attenuation = minf(log(0.5) / log(1.0 - clampf(about["blend"], 0.02, 1.0) / 2.0), 60.0)
			light = spot
		"AREA":
			light = _area(about)
		_:
			var omni := OmniLight3D.new()
			omni.omni_range = about["range"]
			omni.omni_attenuation = 2.0
			light = omni
	var color: Array = about["color"]
	light.light_color = Color(color[0], color[1], color[2]).linear_to_srgb()
	light.light_energy = about["energy"]
	light.shadow_enabled = about["shadow"]
	return light


## A shining rectangle, where this Godot has them, else a wide spot.
func _area(about: Dictionary) -> Light3D:
	if ClassDB.class_exists(&"AreaLight3D"):
		var area: Light3D = ClassDB.instantiate(&"AreaLight3D")
		area.set(&"area_size", Vector2(about["size"][0], about["size"][1]))
		area.set(&"area_range", about["range"])
		area.set(&"area_attenuation", 2.0)
		return area
	var spot := SpotLight3D.new()
	spot.spot_range = about["range"]
	spot.spot_attenuation = 2.0
	spot.spot_angle = 80.0
	return spot


## The transform in twelve numbers: its three axes and where it is.
func _place(numbers: Array) -> Transform3D:
	return Transform3D(
			Vector3(numbers[0], numbers[1], numbers[2]),
			Vector3(numbers[3], numbers[4], numbers[5]),
			Vector3(numbers[6], numbers[7], numbers[8]),
			Vector3(numbers[9], numbers[10], numbers[11]))
