# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: MIT

## Play what Blender sent: walk through it, open its doors, push and break what is in it. ``play.json`` says what each
## thing does; the level itself is the one the Blender Link takes in. When Blender sends more while this runs, it is
## taken in, and you stay where you are.
extends Node3D

const Player := preload("player.gd")
const Door := preload("door.gd")
const Loose := preload("loose.gd")
const Breakable := preload("breakable.gd")
const Mirrors := preload("mirrors.gd")
const Talk := preload("talk.gd")

const HOME := "res://blender_play"
const FORMAT := "AGENT_PLAY"
## How strong a blow (N s) of a hand with a hammer is.
const BLOW := 60.0
const HELP := "W A S D  walk        Shift  run        Space  jump        C  crouch\n" \
		+ "E  open, pick up, put down        Click  hit, throw        F  fly\n" \
		+ "R  back to the start        H  this help        Esc  let go of the mouse"

var player := Player.new()
var about: Dictionary = {}
var folder := ""
var level: Node3D = null
var doors: Dictionary = {}
var loose: Dictionary = {}
var breakables: Dictionary = {}
## What was opened, moved out of the way or broken, for Blender to be told of.
var happened: Array[String] = []
var fell := 0

var _things: Node3D = null
var _environment := Environment.new()
var _shade := 1.0
var _mirrors: Mirrors = null
var _revision := ""
var _looked := 0.0
var _hud := CanvasLayer.new()
var _hint := Label.new()
var _help := Label.new()
var _help_until := 9.0
var _mark := Label.new()
var _mouse := false


func _ready() -> void:
	var given := _arguments()
	folder = "%s/%s" % [HOME, given["level"]] if given.has("level") else _latest()
	var world := WorldEnvironment.new()
	world.environment = _environment
	add_child(world)
	_draw_hud()
	if not _take():
		_help.text = "There is nothing to play here yet: press Play in Blender"
		_help_until = INF
	add_child(player)
	player.struck.connect(_struck)
	restart()
	if given.has("talk"):
		var talk := Talk.new()
		talk.name = "Talk"
		talk.start(self, given["talk"])
		add_child(talk)
	if not _headless() and (given.has("holds") or not given.has("talk")):
		_catch(true)


func _headless() -> bool:
	return DisplayServer.get_name() == "headless"


func _arguments() -> Dictionary:
	var out := {}
	for each in OS.get_cmdline_user_args():
		if each.begins_with("--") and "=" in each:
			out[each.get_slice("=", 0).trim_prefix("--")] = each.substr(each.find("=") + 1)
	return out


## The folder of the level that was sent last.
func _latest() -> String:
	var found := ""
	var when := 0
	for each in DirAccess.get_directories_at(HOME):
		var time := FileAccess.get_modified_time("%s/%s/play.json" % [HOME, each])
		if time > when:
			found = "%s/%s" % [HOME, each]
			when = time
	return found


## The player where the scene begins.
func restart() -> void:
	if about.is_empty():
		return
	var start: Dictionary = about["start"]
	player.flying = false
	player.stand(_vector(start["at"]) + Vector3.UP * 0.02, _vector(start["look"]))


# -- Taking in what Blender sent --------------------------------------------------------------------


func _vector(numbers: Array) -> Vector3:
	return Vector3(numbers[0], numbers[1], numbers[2])


func _color(numbers: Array) -> Color:
	return Color(numbers[0], numbers[1], numbers[2])


## Take in the level as it is now; false when there is none.
func _take() -> bool:
	var said: Variant = JSON.parse_string(FileAccess.get_file_as_string("%s/play.json" % folder)) if folder != "" else null
	if not said is Dictionary or said.get("format") != FORMAT:
		return false
	var again := level != null
	# What was loaded before is what the files were then.
	var mode := ResourceLoader.CACHE_MODE_REPLACE_DEEP if again else ResourceLoader.CACHE_MODE_REUSE
	var scene := ResourceLoader.load(said["level"], "PackedScene", mode) as PackedScene
	if scene == null:
		push_error("%s is not taken in yet" % said["level"])
		return false
	about = said
	_revision = _written()
	if again:
		player.let_go()
		level.free()
		_things.free()
	doors.clear()
	loose.clear()
	breakables.clear()
	level = scene.instantiate() as Node3D
	level.name = "Level"
	add_child(level)
	_things = Node3D.new()
	_things.name = "Things"
	add_child(_things)
	get_window().title = "%s - Blender" % about["title"]
	_give_light(mode)
	_open_ways()
	_close_walls()
	_plant()
	_hang_doors()
	_loosen()
	_prepare_breaking(mode)
	_move_figures()
	_lay_floor()
	if not _headless():
		_mirrors = Mirrors.new()
		_things.add_child(_mirrors)
		_mirrors.take(level)
	return true


func _written() -> String:
	return FileAccess.get_file_as_string("%s/revision" % folder)


func _node(called: String) -> Node3D:
	return level.get_node_or_null(NodePath(called)) as Node3D


func _bodies_in(node: Node) -> Array[Node]:
	return node.find_children("*", "CollisionObject3D", true, false)


func _shapes_of(model: String) -> Array[PackedVector3Array]:
	var out: Array[PackedVector3Array] = []
	for points: Array in about["shapes"].get(model, []):
		var corners := PackedVector3Array()
		for k in range(0, points.size(), 3):
			corners.append(Vector3(points[k], points[k + 1], points[k + 2]))
		out.append(corners)
	return out


## The nodes that show a model.
func _showing(models: Array) -> Array[Node3D]:
	var out: Array[Node3D] = []
	for node: Node3D in level.find_children("*", "Node3D", true, false):
		if String(node.get_meta(&"of", "")) in models:
			out.append(node)
	return out


## What one walks through, and water, which one swims in.
func _open_ways() -> void:
	var airy := _showing(about["airy"] + about["hidden"])
	for called: String in about["passes"]:
		if _node(called) != null:
			airy.append(_node(called))
	for node in airy:
		for body in _bodies_in(node):
			body.free()
	for node in _showing(about["hidden"]):
		node.visible = false
	for node in _showing(about["water"]):
		for body: CollisionObject3D in _bodies_in(node):
			body.collision_layer = Player.WATER
			body.collision_mask = 0


## A wall that is a single sheet is solid from its back too.
func _close_walls() -> void:
	for node: CollisionShape3D in level.find_children("*", "CollisionShape3D", true, false):
		var sheet := node.shape as ConcavePolygonShape3D
		if sheet != null and not sheet.backface_collision:
			sheet.backface_collision = true


## Trunks and rocks one bumps into, of what grows and lies about; and small plants left out from afar.
func _plant() -> void:
	for node: MultiMeshInstance3D in level.find_children("*", "MultiMeshInstance3D", true, false):
		var many := node.multimesh
		var size := many.mesh.get_aabb().get_longest_axis_size()
		if size < 2.0:
			node.visibility_range_end = 45.0 + 50.0 * size + many.get_aabb().get_longest_axis_size() * 0.5
			node.visibility_range_end_margin = 8.0
			node.visibility_range_fade_mode = GeometryInstance3D.VISIBILITY_RANGE_FADE_SELF
		if size < 0.6:
			node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		var places: Array[Transform3D] = []
		for k in many.instance_count:
			places.append(many.get_instance_transform(k))
		_make_solid(node, String(node.get_meta(&"of", "")), places)
	for node in _showing(about["trunks"].keys()):
		if not node is MultiMeshInstance3D:
			_make_solid(node, String(node.get_meta(&"of")), [Transform3D.IDENTITY])


func _make_solid(node: Node3D, model: String, places: Array[Transform3D]) -> void:
	var stem: Variant = about["trunks"].get(model)
	var hulls: Array[PackedVector3Array] = []
	if stem == null:
		hulls = _shapes_of(model)
		if hulls.is_empty():
			return
	var body := StaticBody3D.new()
	body.name = "Solid"
	node.add_child(body)
	for place in places:
		var shape := CollisionShape3D.new()
		if stem != null:
			var size := (node.global_transform * place).basis.get_scale()
			var trunk := CylinderShape3D.new()
			trunk.radius = maxf(stem[0] * (size.x + size.z) / 2.0, 0.03)
			trunk.height = maxf(stem[1] * size.y, 0.1)
			shape.shape = trunk
			body.add_child(shape)
			var stands := node.global_transform * place
			shape.global_transform = Transform3D(stands.basis.orthonormalized(),
					stands * Vector3(stem[2], stem[1] / 2.0, stem[3]))
		else:
			shape.shape = Loose.hull(hulls[0], place)
			body.add_child(shape)


func _hang_doors() -> void:
	for each: Dictionary in about["doors"]:
		var node := _node(each["node"])
		if node == null:
			continue
		for body in _bodies_in(node):
			body.free()
		var door := Door.new()
		_things.add_child(door)
		door.hang(node, _vector(each["hinge"]), _vector(each["middle"]), _shapes_of(each["model"]))
		door.shut = each["shut"]
		door.wide = each["wide"]
		door.both = each["both"]
		doors[String(each["node"])] = door


func _loosen() -> void:
	for each: Dictionary in about["loose"]:
		var node := _node(each["node"])
		if node == null:
			continue
		for body in _bodies_in(node):
			body.free()
		var body := Loose.new()
		_things.add_child(body)
		body.loosen(node, _shapes_of(each["model"]), each)
		for with: String in each["along"]:
			if _node(with) != null:
				_node(with).reparent(body, true)
		loose[String(each["node"])] = body


func _prepare_breaking(mode: ResourceLoader.CacheMode) -> void:
	for each: Dictionary in about["breaks"]:
		var called := String(each["node"])
		var whole: Node3D = loose.get(called, _node(called))
		var pieces := ResourceLoader.load("%s/%s" % [folder, each["pieces"]], "PackedScene", mode) as PackedScene
		if whole == null or pieces == null:
			continue
		var breaks := Breakable.new()
		_things.add_child(breaks)
		breaks.ready_to_break(whole, each, about["broken"][each["pieces"]], pieces)
		breakables[called] = breaks
		if whole is Loose:
			whole.set_meta(&"breaks", breaks)
			(whole as Loose).breaks_at = each["breaks_at"]
			(whole as Loose).knocked.connect(func(at: Vector3, along: Vector3, speed: float) -> void:
				_break(called, at, along, speed * (whole as Loose).mass))
		else:
			for body in _bodies_in(whole):
				body.set_meta(&"breaks", breaks)


func _move_figures() -> void:
	for called: String in about["moves"]:
		var node := _node(called)
		if node == null:
			continue
		for moves: AnimationPlayer in node.find_children("*", "AnimationPlayer", true, false):
			for each in moves.get_animation_list():
				if String(each).trim_suffix("-loop") == String(about["moves"][called]).trim_suffix("-loop"):
					moves.get_animation(each).loop_mode = Animation.LOOP_LINEAR
					moves.play(each)


## Something to stand on where the scene has no ground.
func _lay_floor() -> void:
	if about["floor"] == null:
		return
	var height: float = about["floor"]
	var body := StaticBody3D.new()
	body.name = "Ground"
	var shape := CollisionShape3D.new()
	shape.shape = WorldBoundaryShape3D.new()
	body.add_child(shape)
	var seen := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(400.0, 400.0)
	var look := StandardMaterial3D.new()
	look.albedo_color = Color(0.32, 0.33, 0.34)
	look.roughness = 0.95
	plane.material = look
	seen.mesh = plane
	seen.position.y = -0.01
	body.add_child(seen)
	body.position.y = height
	_things.add_child(body)


func _give_light(mode: ResourceLoader.CacheMode) -> void:
	var sky: Dictionary = about["sky"]
	var picture: Texture2D = null
	if sky["picture"] != "":
		picture = ResourceLoader.load("%s/%s" % [folder, sky["picture"]], "Texture2D", mode) as Texture2D
	if picture != null or sky["day"]:
		var dome := Sky.new()
		if picture != null:
			dome.sky_material = PanoramaSkyMaterial.new()
			dome.sky_material.panorama = picture
		else:
			var look := ProceduralSkyMaterial.new()
			look.ground_horizon_color = look.sky_horizon_color
			look.ground_bottom_color = Color(0.4, 0.42, 0.42)
			look.energy_multiplier = 1.4
			dome.sky_material = look
			sky["sun"] = {"toward": [0.45, 0.75, 0.5], "color": [1.0, 0.93, 0.82], "energy": 1.6}
			sky["open"] = [0.42, 0.48, 0.58]
			sky["inside"] = [0.3, 0.31, 0.33]
		_environment.background_mode = Environment.BG_SKY
		_environment.sky = dome
		_environment.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	else:
		_environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
		_environment.background_mode = Environment.BG_COLOR
		_environment.background_color = _color(sky["color"]).linear_to_srgb()
	_environment.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	_environment.tonemap_exposure = about["view"]["exposure"]
	if about["view"]["tone"] == "SOFT":
		# AgX, which Blender shows colours by, where this Godot has it (4.4).
		var agx: int = ClassDB.class_get_integer_constant(&"Environment", &"TONE_MAPPER_AGX")
		_environment.tonemap_mode = (agx if agx > 0 else Environment.TONE_MAPPER_FILMIC) as Environment.ToneMapper
	_environment.ssao_enabled = true
	_environment.ssao_radius = 0.8
	_environment.ssao_intensity = 1.6
	_shade = 1.0 if sky["starts_inside"] else 0.0
	_show_light()
	if sky["sun"] != null:
		var sun := DirectionalLight3D.new()
		sun.name = "Sun"
		sun.light_color = _color(sky["sun"]["color"]).linear_to_srgb()
		sun.light_energy = sky["sun"]["energy"]
		sun.shadow_enabled = true
		level.add_child(sun)
		var toward := _vector(sky["sun"]["toward"])
		sun.look_at_from_position(Vector3.ZERO, -toward, Vector3.UP if absf(toward.y) < 0.99 else Vector3.RIGHT)
	for light: Light3D in level.find_children("*", "Light3D", true, false):
		if light is DirectionalLight3D:
			light.directional_shadow_max_distance = clampf(float(about["size"]) * 1.5, 40.0, 220.0)
			light.directional_shadow_blend_splits = true
		else:
			light.distance_fade_enabled = true
			light.distance_fade_begin = 45.0
			light.distance_fade_length = 15.0
			light.distance_fade_shadow = 28.0


## How much of the sky is shut out where the player is: 0 in the open, 1 indoors.
func _shaded() -> float:
	var space := get_world_3d().direct_space_state
	var from := player.camera.global_position
	var shut_out := 0
	for k in 9:
		var way := Vector3.UP
		if k > 0:
			way = Vector3.UP.rotated(Vector3.RIGHT, 0.75).rotated(Vector3.UP, TAU * k / 8.0)
		var ray := PhysicsRayQueryParameters3D.create(from, from + way * 60.0, Player.SOLID)
		ray.hit_back_faces = true
		if not space.intersect_ray(ray).is_empty():
			shut_out += 1
	return smoothstep(0.35, 0.95, shut_out / 9.0)


func _show_light() -> void:
	var sky: Dictionary = about["sky"]
	var open := _color(sky["open"])
	var inside := _color(sky["inside"])
	var now := open.lerp(inside, _shade)
	var bright := maxf(maxf(now.r, now.g), maxf(now.b, 1e-5))
	_environment.ambient_light_color = Color(now.r / bright, now.g / bright, now.b / bright).linear_to_srgb()
	_environment.ambient_light_energy = bright
	_environment.ambient_light_sky_contribution = 0.0
	if _environment.background_mode == Environment.BG_SKY:
		_environment.ambient_light_sky_contribution = 1.0 - _shade
	_environment.reflected_light_source = (Environment.REFLECTION_SOURCE_DISABLED if _shade > 0.6
			else Environment.REFLECTION_SOURCE_BG)


# -- What happens ----------------------------------------------------------------------------------


func _struck(target: Object, at: Vector3, along: Vector3) -> void:
	hit(target, at, along)


## Hit something; what came of it, in words.
func hit(target: Object, at: Vector3, along: Vector3, blow := BLOW) -> String:
	if target.has_meta(&"breaks"):
		var breaks: Breakable = target.get_meta(&"breaks")
		for called: String in breakables:
			if breakables[called] == breaks:
				return _break(called, at, along, blow)
	if target is Door:
		return target.use(player.global_position)
	if target is RigidBody3D:
		var body := target as RigidBody3D
		body.apply_impulse(along * minf(blow * 0.4, body.mass * 4.0), at - body.global_position)
		return "hit %s" % body.name
	return ""


func _break(called: String, at: Vector3, along: Vector3, blow: float) -> String:
	var breaks: Breakable = breakables[called]
	var again := breaks.broken
	if player.held != null and player.held.has_meta(&"breaks") and player.held.get_meta(&"breaks") == breaks:
		player.let_go()
	var off := breaks.strike(at, along, blow)
	loose.erase(called)
	var said := "%s %s" % ["broke more of" if again else "broke", called]
	if off > 0:
		happened.append(said)
	return said if off > 0 else ""


## Open or shut a door, or pick something up.
func use() -> String:
	var said := player.use()
	if said != "":
		happened.append(said)
	return said


func _physics_process(_delta: float) -> void:
	if about.is_empty():
		return
	if player.global_position.y < float(about["low"]) - 25.0:  # out of the world
		fell += 1
		restart()


func _process(delta: float) -> void:
	if _mirrors != null:
		_mirrors.show_to(player.camera, _environment)
	_help_until -= delta
	_help.visible = _help_until > 0.0
	_mark.visible = _mouse or not _help.visible
	_hint.text = "" if about.is_empty() else _hinted()
	_looked += delta
	if _looked < 0.3:
		return
	_looked = 0.0
	if about.is_empty():
		_take()
		if not about.is_empty():
			_help_until = 9.0
			_help.text = HELP
			restart()
		return
	var shade := _shaded()
	if not is_equal_approx(shade, _shade):
		_shade = move_toward(_shade, shade, 0.2)
		_show_light()
	if _written() != _revision:
		var stood := player.global_position
		if _take():
			player.global_position = stood


func _hinted() -> String:
	if not _mouse:
		return "Click to play. Close the window to stop"
	if player.held != null:
		return "E  put down      Click  throw"
	var found := player.before()
	var target: Object = found.get("collider")
	if target is Door:
		return "E  %s" % ("shut" if target.is_wide() else "open")
	if target is Loose:
		var carried: bool = target.mass <= Player.CARRIES
		return "E  pick up" if carried else "Push it, or click to hit it"
	if target != null and target.has_meta(&"breaks"):
		return "Click  break"
	return ""


# -- Keys and the mouse ----------------------------------------------------------------------------


func _catch(on: bool) -> void:
	_mouse = on
	Input.mouse_mode = Input.MOUSE_MODE_CAPTURED if on else Input.MOUSE_MODE_VISIBLE


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion and _mouse:
		var by := (event as InputEventMouseMotion).screen_relative * 0.0022
		player.look_by(by.x, -by.y)
	elif event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		if _mouse:
			player.hit()
		else:
			_catch(true)
	elif event is InputEventKey and event.pressed and not event.echo:
		match event.physical_keycode:
			KEY_ESCAPE:
				_catch(false)
			KEY_E:
				use()
			KEY_F:
				player.flying = not player.flying
			KEY_R:
				restart()
			KEY_H:
				_help_until = 0.0 if _help_until > 0.0 else INF
	elif event is InputEventJoypadButton and event.pressed:
		match event.button_index:
			JOY_BUTTON_X:
				use()
			JOY_BUTTON_RIGHT_SHOULDER:
				player.hit()
			JOY_BUTTON_Y:
				player.flying = not player.flying
			JOY_BUTTON_BACK:
				restart()


func _notification(what: int) -> void:
	if what == NOTIFICATION_APPLICATION_FOCUS_OUT and _mouse:
		_catch(false)


func _draw_hud() -> void:
	add_child(_hud)
	var size := roundi(17.0 * clampf(DisplayServer.screen_get_scale(), 1.0, 3.0))
	for label: Label in [_hint, _help, _mark]:
		label.add_theme_font_size_override("font_size", size)
		label.add_theme_color_override("font_color", Color.WHITE)
		label.add_theme_color_override("font_outline_color", Color(0.0, 0.0, 0.0, 0.8))
		label.add_theme_constant_override("outline_size", size / 3)
		label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		label.mouse_filter = Control.MOUSE_FILTER_IGNORE
		_hud.add_child(label)
	_help.text = HELP
	_help.set_anchors_and_offsets_preset(Control.PRESET_TOP_WIDE, Control.PRESET_MODE_MINSIZE, 24)
	_mark.text = "·"
	_mark.set_anchors_and_offsets_preset(Control.PRESET_CENTER)
	_mark.grow_horizontal = Control.GROW_DIRECTION_BOTH
	_mark.grow_vertical = Control.GROW_DIRECTION_BOTH
	_hint.set_anchors_and_offsets_preset(Control.PRESET_BOTTOM_WIDE, Control.PRESET_MODE_MINSIZE, 60)
	_hint.grow_vertical = Control.GROW_DIRECTION_BEGIN
