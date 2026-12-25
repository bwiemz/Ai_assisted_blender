# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: MIT

## Gives the models Blender sent their materials: in their files, each is called by where it is in the project.
@tool
extends EditorScenePostImportPlugin


func _pre_process(scene: Node) -> void:
	for node in scene.find_children("*", "ImporterMeshInstance3D", true, false):
		var mesh: ImporterMesh = node.mesh
		for surface in mesh.get_surface_count() if mesh != null else 0:
			var held := mesh.get_surface_material(surface)
			var path := held.resource_name if held != null else ""
			if path.begins_with("res://blender/") and ResourceLoader.exists(path):
				mesh.set_surface_material(surface, load(path))
