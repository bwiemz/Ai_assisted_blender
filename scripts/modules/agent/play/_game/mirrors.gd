# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: MIT

## Flat mirrors show what is before them. For each one near by, a second camera stands where the player would be behind the
## glass, and looks out through its frame.
extends Node3D

## How far off (m) a mirror still shows something, and how many do at once: each draws the room again.
const FAR := 14.0
const MOST := 3
## How finely it is drawn: pixels for a metre, and the most.
const FINE := 900.0
const FINEST := 1024.0
## The layer that mirrors are on, which their own cameras do not see: none can show itself.
const LAYER := 1 << 19
const GLASS := "
shader_type spatial;
render_mode unshaded;
uniform sampler2D seen : filter_linear, repeat_disable;
uniform vec3 tint;
uniform vec3 middle;
uniform vec3 across;
uniform vec3 up;
varying vec2 at;
void vertex() {
	at = vec2(dot(VERTEX - middle, across), dot(VERTEX - middle, up));
}
void fragment() {
	ALBEDO = texture(seen, vec2(0.5 + at.x, 0.5 - at.y)).rgb * tint;
}
"

## Each: ``of`` (a mesh instance), ``box`` (its glass, in its own space), ``axis`` (the thin one), ``view``, ``eyes``, ``look``.
var _all: Array[Dictionary] = []
var _light := Environment.new()


## Find the mirrors in a level.
func take(level: Node3D) -> void:
	var glass := Shader.new()
	glass.code = GLASS
	_light.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	for node: MeshInstance3D in level.get_parent().find_children("*", "MeshInstance3D", true, false):
		for surface in node.get_surface_override_material_count():
			var was := node.get_active_material(surface) as BaseMaterial3D
			if was == null or was.metallic < 0.9 or was.roughness > 0.1 or was.roughness_texture != null:
				continue
			var box := AABB()
			var points: PackedVector3Array = node.mesh.surface_get_arrays(surface)[Mesh.ARRAY_VERTEX]
			for index in points.size():
				box = AABB(points[index], Vector3.ZERO) if index == 0 else box.expand(points[index])
			var size := box.size * node.global_basis.get_scale()
			var axis := size.min_axis_index()
			var sides := [size.x, size.y, size.z]
			sides.sort()
			if sides[1] < 0.1 or sides[0] > 0.1 * sides[1]:
				continue  # tiny, or not flat
			var look := ShaderMaterial.new()
			look.shader = glass
			look.set_shader_parameter("tint", Vector3(was.albedo_color.srgb_to_linear().r, was.albedo_color.srgb_to_linear().g,
					was.albedo_color.srgb_to_linear().b))
			look.set_shader_parameter("middle", box.get_center())
			node.set_surface_override_material(surface, look)
			node.layers = LAYER
			_all.append({"of": node, "box": box, "axis": axis, "look": look, "view": null, "eyes": null})


## Have those that ``camera`` sees show what they show it, by the light of ``around``.
func show_to(camera: Camera3D, around: Environment) -> void:
	var near: Array[Dictionary] = []
	for each in _all:
		if not is_instance_valid(each["of"]):
			continue
		var node: MeshInstance3D = each["of"]
		var middle: Vector3 = node.global_transform * (each["box"] as AABB).get_center()
		var reach := (each["box"] as AABB).size.length() * node.global_basis.get_scale().length()
		each["far"] = middle.distance_to(camera.global_position)
		each["seen"] = (node.is_visible_in_tree() and each["far"] < FAR
				and (each["far"] < reach or (middle - camera.global_position).dot(-camera.global_basis.z) > 0.0))
		if each["seen"]:
			near.append(each)
	near.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return a["far"] < b["far"])
	if not near.is_empty():
		_copy(around)
	for each in _all:
		if near.find(each) >= 0 and near.find(each) < MOST:
			_show(each, camera.global_position)
		elif each["view"] != null:
			(each["view"] as SubViewport).render_target_update_mode = SubViewport.UPDATE_DISABLED


## The light and the sky as they are; what a camera does to colours is done once, by the one that sees the mirror.
func _copy(around: Environment) -> void:
	for what: String in ["background_mode", "background_color", "sky", "ambient_light_source", "ambient_light_color",
			"ambient_light_energy", "ambient_light_sky_contribution", "reflected_light_source"]:
		if _light.get(what) != around.get(what):
			_light.set(what, around.get(what))


func _show(each: Dictionary, from: Vector3) -> void:
	var node: MeshInstance3D = each["of"]
	var box: AABB = each["box"]
	var axis: int = each["axis"]
	var turned := node.global_basis.orthonormalized()
	var size := box.size * node.global_basis.get_scale()
	var way := turned[axis]
	# The side of the glass that one looks at.
	var middle := box.get_center()
	var side := 1.0 if (from - node.global_transform * middle).dot(way) > 0.0 else -1.0
	way *= side
	middle[axis] += side * box.size[axis] / 2.0
	var there := node.global_transform * middle
	var off := maxf((from - there).dot(way), 0.02)
	# Upright as seen: up is the axis of the glass that points up most.
	var other := (axis + 1) % 3
	var up := (axis + 2) % 3
	if absf(turned[other].y) > absf(turned[up].y):
		var swap := other
		other = up
		up = swap
	var back := -way
	var above := turned[up]
	var right := above.cross(back)
	var tall := size[up]
	var fine := minf(FINE, FINEST / maxf(size[other], tall))
	var pixels := Vector2i(maxi(int(size[other] * fine), 16), maxi(int(tall * fine), 16))
	if each["view"] == null:
		var view := SubViewport.new()
		view.use_hdr_2d = true
		view.msaa_3d = Viewport.MSAA_4X
		view.positional_shadow_atlas_size = 4096
		var eyes := Camera3D.new()
		eyes.cull_mask &= ~LAYER
		eyes.environment = _light
		view.add_child(eyes)
		add_child(view)
		eyes.current = true
		each["view"] = view
		each["eyes"] = eyes
		(each["look"] as ShaderMaterial).set_shader_parameter("seen", view.get_texture())
	var view: SubViewport = each["view"]
	if view.size != pixels:
		view.size = pixels
	view.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	var eyes: Camera3D = each["eyes"]
	eyes.global_transform = Transform3D(Basis(right, above, back), from - way * ((from - there).dot(way) + off))
	var to := there - eyes.global_position
	eyes.set_frustum(tall, Vector2(to.dot(right), to.dot(above)), off, 120.0)
	var wide := tall * pixels.x / pixels.y
	var look: ShaderMaterial = each["look"]
	var scaled := node.global_basis.get_scale()
	var across := Vector3.ZERO
	across[other] = signf(turned[other].dot(right)) * scaled[other] / wide
	var upward := Vector3.ZERO
	upward[up] = scaled[up] / tall
	look.set_shader_parameter("across", across)
	look.set_shader_parameter("up", upward)
