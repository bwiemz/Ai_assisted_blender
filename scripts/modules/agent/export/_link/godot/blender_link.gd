# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: MIT

## Takes in what Blender sends to this project. Blender puts a scene into a folder of its own under res://blender; this
## has the editor look there whenever something new was sent, and reads the level's file as a scene to put into others.
## What is changed or added where the level is used stays, as with any imported model.
@tool
extends EditorPlugin

const HOME := "res://blender"
const COUNT := ".link/revision"
const HELD := ".link/state.json"
const ANSWER := ".link/engine.json"
## How often to look, in seconds.
const EVERY := 0.5
## Up to this many changed models are taken in one by one (see _hold).
const FEW := 8

var _levels: EditorImportPlugin = preload("level_importer.gd").new()
var _scatters: EditorImportPlugin = preload("level_importer.gd").new()
var _looks: EditorScenePostImportPlugin = preload("model_looks.gd").new()
## When each level's count was last written, by the level's folder.
var _seen := {}
## The levels being taken in, with the revision of each.
var _taking := {}
## What somebody added below the levels in the open scenes, while those are taken in.
var _added: Array[Dictionary] = []


func _enter_tree() -> void:
	_scatters.set(&"scattered", true)
	add_import_plugin(_scatters)
	add_import_plugin(_levels)
	add_scene_post_import_plugin(_looks)
	var files := EditorInterface.get_resource_filesystem()
	files.connect(&"resources_reimporting", _hold)
	files.connect(&"resources_reimported", _put_back)
	var timer := Timer.new()
	timer.wait_time = EVERY
	timer.autostart = true
	timer.timeout.connect(_look)
	add_child(timer)


func _exit_tree() -> void:
	var files := EditorInterface.get_resource_filesystem()
	files.disconnect(&"resources_reimporting", _hold)
	files.disconnect(&"resources_reimported", _put_back)
	remove_import_plugin(_levels)
	remove_import_plugin(_scatters)
	remove_scene_post_import_plugin(_looks)


func _look() -> void:
	var files := EditorInterface.get_resource_filesystem()
	if files.is_scanning() or (files.has_method(&"is_importing") and files.call(&"is_importing")):
		return
	for folder: String in _taking:
		_answer(folder, _taking[folder])
	_taking.clear()
	for name in DirAccess.get_directories_at(HOME) if DirAccess.dir_exists_absolute(HOME) else PackedStringArray():
		var folder := HOME.path_join(name)
		var count := folder.path_join(COUNT)
		if not FileAccess.file_exists(count):
			continue
		var said := FileAccess.get_file_as_string(count).split("\n", false)
		var revision := said[0].to_int() if not said.is_empty() else 0
		var before: int = _seen.get(folder, 0)
		if revision == before:
			continue
		_seen[folder] = revision
		if revision != int(_read(folder.path_join(ANSWER)).get("revision", 0)):
			_taking[folder] = revision
			if revision == before + 1:
				_take_few(folder, said.slice(1))
	if not _taking.is_empty():
		files.scan_sources()  # as the editor does when one comes back to it


## Takes in the models and levels among ``changed`` one by one, if they are few and none is new.
func _take_few(folder: String, changed: PackedStringArray) -> void:
	var files := EditorInterface.get_resource_filesystem()
	var scenes := PackedStringArray()
	for file in changed:
		if file.get_extension() in ["glb", "blenderscatter", "blenderlevel"]:
			scenes.append(folder.path_join(file))  # the level comes last there
	if scenes.size() > FEW or Array(scenes).any(func(path: String) -> bool: return files.get_file_type(path).is_empty()):
		return
	for path in scenes:
		files.reimport_files([path])


## Tells Blender what became of a revision.
func _answer(folder: String, revision: int) -> void:
	var held := _read(folder.path_join(HELD))
	var first := not FileAccess.file_exists(folder.path_join(ANSWER))
	var files := PackedStringArray(held.get("levels", {}).keys())
	for kind: String in ["models", "figures", "pictures"]:
		for entry: Dictionary in held.get(kind, {}).values():
			files.append(entry["file"])
	var problems := PackedStringArray()
	for file in files:
		var settings := ConfigFile.new()
		if settings.load(folder.path_join(file) + ".import") != OK:
			problems.append("%s was not taken in" % file)
		elif not settings.get_value("remap", "valid", true):
			problems.append("%s could not be read: Godot's Output panel says why" % file)
	var said := {
		"revision": revision,
		"problems": problems,
		"editor": Engine.get_version_info()["string"],
	}
	var answer := FileAccess.open(folder.path_join(ANSWER), FileAccess.WRITE)
	if answer != null:
		answer.store_string(JSON.stringify(said, "\t"))
	if first and problems.is_empty():
		print("Blender Link: %s is here. Drag %s.blenderlevel into a scene." % [folder.get_file(), folder.get_file()])
	for problem in problems:
		push_warning("Blender Link: " + problem)


func _read(path: String) -> Dictionary:
	var found: Variant = JSON.parse_string(FileAccess.get_file_as_string(path)) if FileAccess.file_exists(path) else null
	return found if found is Dictionary else {}


# When a level and a model in it, or two models, are taken in at once, Godot (up to 4.8 at least) makes the level anew
# for each of them, complains, and leaves what was added below it on the one it throws away. So few are taken in one by
# one; and where many are, or the editor was quicker, this remembers those nodes, and puts back the ones that are gone.


func _hold(_files: PackedStringArray) -> void:
	_added.clear()
	var roots: Array = [EditorInterface.get_edited_scene_root()]
	if EditorInterface.has_method(&"get_open_scene_roots"):
		roots = EditorInterface.call(&"get_open_scene_roots")
	for root: Node in roots:
		if root == null:
			continue
		for level in root.find_children("*", "Node3D", true, false):
			if level.scene_file_path.get_extension() == "blenderlevel":
				_note(root, level)


## Remembers the nodes below ``node`` that belong to the scene of ``root``, each with what belongs to that scene in it.
func _note(root: Node, node: Node) -> void:
	for child in node.get_children():
		if child.owner != root:
			_note(root, child)
			continue
		var owned: Array[Node] = [child]
		for each in child.find_children("*", "", true, false):
			if each.owner == root:
				owned.append(each)
		_added.append({"root": root, "node": child, "parent": root.get_path_to(node), "at": child.get_index(),
				"owned": owned})


func _put_back(_files: PackedStringArray) -> void:
	for each in _added:
		if not is_instance_valid(each["root"]) or not is_instance_valid(each["node"]):
			continue
		var root: Node = each["root"]
		var node: Node = each["node"]
		if root.is_ancestor_of(node):
			continue
		if node.get_parent() != null:
			node.get_parent().remove_child(node)
		var parent := root.get_node_or_null(each["parent"])
		if parent == null:  # what it was added to is not in Blender any more
			parent = root
		parent.add_child(node, true)
		parent.move_child(node, mini(each["at"], parent.get_child_count() - 1))
		for owned in each["owned"]:
			if is_instance_valid(owned):
				owned.owner = root
	_added.clear()
