# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: MIT

## What Blender asks of the game while it runs, by files in a folder: ``ask.json`` says what, ``answer.json`` what came
## of it, and ``now.json`` how things stand. Nothing of this goes over the network.
extends Node

const Player := preload("player.gd")
const Door := preload("door.gd")
const Loose := preload("loose.gd")

## Without a window, nobody would see it still running: how long (s) it waits for Blender to ask for something.
const WAITS := 600.0

var _play: Node3D
var _folder := ""
var _done := ""
var _busy := false
var _since := 0.0
var _idle := 0.0
## How long (s) a frame takes, and when the last one was.
var _takes := 0.0
var _last := 0
var _map := RID()
var _region := RID()
var _walked := AABB()


func start(play: Node3D, folder: String) -> void:
	_play = play
	_folder = folder


func _ready() -> void:
	_tell()


func _process(delta: float) -> void:
	var now := Time.get_ticks_usec()
	_takes = lerpf(_takes, (now - _last) / 1e6, 0.3) if _last > 0 else 0.0
	_last = now
	_since += delta
	_idle += delta
	if _since < 0.1:
		return
	_since = 0.0
	_tell()
	if DisplayServer.get_name() == "headless" and _idle > WAITS:
		get_tree().quit()
	if _busy or not FileAccess.file_exists("%s/ask.json" % _folder):
		return
	var asked: Variant = JSON.parse_string(FileAccess.get_file_as_string("%s/ask.json" % _folder))
	if not asked is Dictionary or asked.get("id") == _done:
		return
	_done = asked["id"]
	_busy = true
	_idle = 0.0
	# A computer that takes long for each picture would take ages to get anywhere: it draws again once that is done.
	RenderingServer.render_loop_enabled = _takes < 0.08 or asked["do"] == "PICTURE"
	var answer: Dictionary = await _do(asked)
	RenderingServer.render_loop_enabled = true
	_last = 0
	answer["id"] = _done
	_put("answer.json", answer)
	_busy = false
	if asked["do"] == "STOP":
		get_tree().quit()


## Written beside it and then put in its place, so that nobody reads half of it.
func _put(file: String, what: Dictionary) -> void:
	var path := "%s/%s" % [_folder, file]
	var out := FileAccess.open(path + ".new", FileAccess.WRITE)
	if out == null:
		return
	out.store_string(JSON.stringify(what))
	out.close()
	if DirAccess.rename_absolute(path + ".new", path) != OK:  # it is being read
		await get_tree().create_timer(0.05).timeout
		DirAccess.rename_absolute(path + ".new", path)


func _numbers(at: Vector3) -> Array[float]:
	return [snappedf(at.x, 0.001), snappedf(at.y, 0.001), snappedf(at.z, 0.001)]


func _now() -> Dictionary:
	var player: Player = _play.player
	var front := {}
	if player.is_inside_tree():
		front = player.before(60.0)
	return {
		"process": OS.get_process_id(), "playing": not _play.about.is_empty(),
		"revision": _play._revision, "frames": Engine.get_frames_per_second(),
		"window": DisplayServer.get_name() != "headless",
		"at": _numbers(player.global_position) if player.is_inside_tree() else [0.0, 0.0, 0.0],
		"look": _numbers(player.looks()) if player.is_inside_tree() else [0.0, 0.0, -1.0],
		"before": _name_of(front.get("collider")),
		"before_far": snappedf(player.camera.global_position.distance_to(front["position"]), 0.01) if front else 0.0,
		"holds": String(player.held.name) if is_instance_valid(player.held) else "",
		"open": _play.doors.keys().filter(func(each: String) -> bool: return _play.doors[each].is_open()),
		"broken": _play.breakables.keys().filter(func(each: String) -> bool: return _play.breakables[each].broken),
		"fell": _play.fell, "happened": _play.happened.slice(-20)}


func _tell() -> void:
	_put("now.json", _now())


## What the level calls something that a ray or the player met.
func _name_of(thing: Object) -> String:
	if thing == null:
		return ""
	if thing.has_meta(&"breaks"):
		for called: String in _play.breakables:
			if _play.breakables[called] == thing.get_meta(&"breaks"):
				return called
	var node := thing as Node
	while node != null and not node.has_meta(&"of") and node.get_parent() != _play.get_node("Things"):
		node = node.get_parent()
	return "" if node == null else String(node.name)


func _do(asked: Dictionary) -> Dictionary:
	if _play.about.is_empty():
		return {"ok": false, "why": "the scene is not taken in yet"}
	var player: Player = _play.player
	match asked["do"]:
		"STAND":
			var at := _point(asked["at"])
			player.stand(at, _point(asked["look"]) if asked.get("look") != null else player.looks())
			await get_tree().physics_frame
			await get_tree().physics_frame
		"RESTART":
			_play.restart()
		"LOOK":
			player.face(_point(asked["to"]) - player.camera.global_position)
		"WALK":
			return await _walk(_point(asked["to"]), asked["near"], asked["patience"], asked.get("reach", 0.0))
		"USE", "HIT":
			return await _act(asked)
		"PICTURE":
			return await _picture(asked["file"], asked["size"])
		"WAIT":
			await get_tree().create_timer(clampf(asked["seconds"], 0.0, 30.0)).timeout
		"STOP":
			pass
		_:
			return {"ok": false, "why": "it does not know %s" % asked["do"]}
	return {"ok": true, "now": _now()}


func _point(numbers: Array) -> Vector3:
	return Vector3(numbers[0], numbers[1], numbers[2])


## Open, pick up or hit something: by its name, or what is before the player.
func _act(asked: Dictionary) -> Dictionary:
	var player: Player = _play.player
	var called: String = asked["thing"]
	if called != "":
		var target := _find(called)
		if target == null:
			return {"ok": false, "why": "there is no %s that can be opened, picked up or hit" % called}
		player.face(_middle_of(target) - player.camera.global_position)
		await get_tree().physics_frame
		await get_tree().physics_frame
		var found := player.before()
		if found.is_empty() or _name_of(found["collider"]) != called:
			var other := _name_of(found.get("collider"))
			return {"ok": false, "why": "%s is out of reach: %.1f m off%s" % [called,
					player.camera.global_position.distance_to(_middle_of(target)),
					"" if other == "" else ", behind %s" % other], "now": _now()}
	var said := ""
	if asked["do"] == "USE":
		said = _play.use()
	elif player.held != null:
		said = "threw %s" % player.held.name
		player.hit()
	else:
		var found := player.before()
		if not found.is_empty():
			said = _play.hit(found["collider"], found["position"], player.looks())
	await get_tree().create_timer(1.0).timeout
	return {"ok": said != "", "why": "" if said != "" else "nothing there gives way", "did": said, "now": _now()}


func _find(called: String) -> Node3D:
	if _play.doors.has(called):
		return _play.doors[called]
	if _play.loose.has(called):
		return _play.loose[called]
	if _play.breakables.has(called):
		return _play.breakables[called] if _play.breakables[called].broken else _play.level.get_node_or_null(called)
	return null


func _middle_of(node: Node3D) -> Vector3:
	var box := AABB()
	for seen: MeshInstance3D in node.find_children("*", "MeshInstance3D", true, false):
		var its := seen.global_transform * seen.get_aabb()
		box = its if box.size == Vector3.ZERO else box.merge(its)
	return node.global_position if box.size == Vector3.ZERO else box.get_center()


func _picture(file: String, size: Array) -> Dictionary:
	if DisplayServer.get_name() == "headless":
		return {"ok": false, "why": "it runs without a window: start it with one for pictures"}
	var hud: CanvasLayer = _play._hud
	hud.visible = false
	var view := SubViewport.new()
	view.size = Vector2i(size[0], size[1])
	view.world_3d = _play.get_world_3d()
	view.msaa_3d = Viewport.MSAA_4X
	view.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	var eyes := Camera3D.new()
	add_child(view)
	view.add_child(eyes)
	var of: Camera3D = _play.player.camera
	eyes.global_transform = of.global_transform
	eyes.fov = of.fov
	eyes.near = of.near
	eyes.far = of.far
	eyes.current = true
	for _frame in 4:  # shadows and textures come in with the first
		await RenderingServer.frame_post_draw
	var error := view.get_texture().get_image().save_png(file)
	view.queue_free()
	hud.visible = true
	return {"ok": error == OK, "why": "" if error == OK else "the picture could not be saved", "now": _now()}


# -- Walking somewhere -----------------------------------------------------------------------------


## How far off a place is for somebody who stands there and can ``reach`` that high.
func _far(from: Vector3, to: Vector3, reach: float) -> float:
	var off := to - from
	return Vector3(off.x, maxf(off.y - reach, 0.0) if off.y > 0.0 else off.y, off.z).length()


## Walk to a place as a player would, opening doors on the way: the way is looked for on what can be walked on.
func _walk(to: Vector3, near: float, patience: float, reach: float) -> Dictionary:
	var player: Player = _play.player
	var from := player.global_position
	var far := Vector2(to.x - from.x, to.z - from.z).length()
	player.flying = false
	await _lay_ways(from, to)
	var way := _way(from, to, near, reach)
	var ends := way[way.size() - 1] if way.size() > 0 else from
	var there := _far(ends, to, reach)
	var opened: Array[String] = []
	var on_way: Array[String] = []
	var ran := 0.0
	var walked := 0.0
	var stuck := 0.0
	var next := 1
	var last := from
	var closest := INF
	var hurry := 4.0 if way.size() > 0 else 1.0
	Engine.time_scale = hurry
	Engine.physics_ticks_per_second = int(60 * hurry)
	Engine.max_physics_steps_per_frame = 32
	player.running = far > 25.0
	while next < way.size() and ran < patience:
		var step := way[next] - player.global_position
		var flat := Vector3(step.x, 0.0, step.z)
		if flat.length() < (0.12 if next == way.size() - 1 else 0.25):
			next += 1
			closest = INF
			continue
		player.sent = flat.normalized()
		player.face(Vector3(flat.x, 0.0, flat.z).normalized() + Vector3.DOWN * 0.1)
		await get_tree().physics_frame
		var each := 1.0 / Engine.physics_ticks_per_second * hurry
		ran += each
		walked += player.global_position.distance_to(last)
		last = player.global_position
		if flat.length() < closest - 0.4 * each:
			closest = flat.length()
			stuck = minf(stuck, 0.0)
			continue
		stuck += each
		var met := _met(player)
		if met is Door and not met.is_wide() and stuck > 0.1:
			opened.append(met.name)
			ran += await _open(met, player)
			await _lay_ways(player.global_position, to)
			way = _way(player.global_position, to, near, reach)
			if way.size() > 0:
				there = _far(way[way.size() - 1], to, reach)
			next = 1
			stuck = 0.0
			closest = INF
			last = player.global_position
		elif met != null and stuck > 0.3 and not _name_of(met) in on_way:
			on_way.append(_name_of(met))
		if stuck > 1.5:
			break
	player.sent = null
	player.running = false
	player.velocity = Vector3.ZERO
	Engine.time_scale = 1.0
	Engine.physics_ticks_per_second = 60
	Engine.max_physics_steps_per_frame = 8
	var left := _far(player.global_position, to, reach)
	var arrived := left <= near
	var why := ""
	if not arrived:
		if way.size() == 0:
			why = "there is nowhere to walk from here"
		elif stuck > 1.5:
			why = "stuck at %s" % (", ".join(on_way) if not on_way.is_empty() else "something in the way")
		elif there > near:
			why = "no way leads closer than %.1f m" % there
		elif ran >= patience:
			why = "it took longer than %d s" % int(patience)
		else:
			why = "it ended %.1f m off" % left
	return {"ok": arrived, "why": why, "left": snappedf(left, 0.01), "walked": snappedf(walked, 0.1),
			"seconds": snappedf(ran, 0.1), "opened": opened, "stuck_at": on_way if stuck > 1.5 else [], "now": _now()}


## The way to a place, or to where one comes closest to it: rather in the same room than behind its wall.
func _way(from: Vector3, to: Vector3, near: float, reach: float) -> PackedVector3Array:
	var best := NavigationServer3D.map_get_path(_map, from, to, true)
	if best.size() > 0 and _far(best[best.size() - 1], to, reach) <= near:
		return best
	var least := INF
	var tried := {}
	for ring in 9:
		for turn in (1 if ring == 0 else 12):
			var there := to + Vector3.RIGHT.rotated(Vector3.UP, TAU * turn / 12.0) * 0.4 * ring
			var on := NavigationServer3D.map_get_closest_point(_map, there)
			var key := Vector3i((on * 5.0).round())
			if tried.has(key):
				continue
			tried[key] = true
			var way := NavigationServer3D.map_get_path(_map, from, on, true)
			if way.size() == 0:
				continue
			var ends := way[way.size() - 1]
			var long := 0.0
			for index in range(1, way.size()):
				long += way[index].distance_to(way[index - 1])
			var worth := _far(ends, to, reach) + (0.0 if _sees(ends, to) else 4.0) + 0.02 * long
			if worth < least:
				least = worth
				best = way
	return best


## Whether one sees a place, or what is there, from where one stands.
func _sees(from: Vector3, to: Vector3) -> bool:
	var ray := PhysicsRayQueryParameters3D.create(from + Vector3.UP * Player.EYES, to, Player.SOLID)
	ray.exclude = [_play.player.get_rid()]
	var found := _play.get_world_3d().direct_space_state.intersect_ray(ray)
	return found.is_empty() or to.distance_to(found["position"]) < 0.6


## Open a door on the way, and wait until it is: how long that took, in seconds.
func _open(door: Door, player: Player) -> float:
	var ran := 0.0
	door.use(player.global_position)
	player.sent = Vector3.ZERO
	while door.is_turning() and ran < 4.0:
		await get_tree().physics_frame
		ran += Engine.time_scale / Engine.physics_ticks_per_second
	return ran


## What stopped the player: rather a door that can be opened than what is beside it.
func _met(player: Player) -> Node3D:
	var met: Node3D = null
	for index in player.get_slide_collision_count():
		var touch := player.get_slide_collision(index)
		if touch.get_normal().y < 0.6:
			var what := touch.get_collider() as Node3D
			if what is Door and not what.is_wide():
				return what
			met = what if met == null else met
	return met


## Later versions of Godot take in changes to where one can walk little by little, unless they are told not to.
func _at_once(setting: String, what: RID) -> void:
	if NavigationServer3D.has_method(setting):
		NavigationServer3D.call(setting, what, false)


func _exit_tree() -> void:
	for each in [_region, _map]:
		if each.is_valid():
			NavigationServer3D.free_rid(each)


## Work out where one can walk, around both ends.
func _lay_ways(from: Vector3, to: Vector3) -> void:
	var around := AABB(from, Vector3.ZERO).expand(to).grow(12.0)
	if _region.is_valid():
		NavigationServer3D.free_rid(_region)
	if not _map.is_valid():
		_map = NavigationServer3D.map_create()
		NavigationServer3D.map_set_active(_map, true)
		_at_once("map_set_use_async_iterations", _map)
	var wide := around.get_longest_axis_size()
	var cell := 0.05 if wide < 45.0 else 0.2 if wide < 140.0 else 0.4
	var ground := NavigationMesh.new()
	ground.cell_size = cell
	ground.cell_height = 0.05 if cell < 0.15 else 0.1
	ground.agent_radius = maxf(roundf(Player.RADIUS / cell) * cell, cell)
	ground.agent_height = ceilf(Player.TALL / ground.cell_height) * ground.cell_height
	ground.agent_max_climb = 0.4
	ground.agent_max_slope = 45.0
	ground.geometry_parsed_geometry_type = NavigationMesh.PARSED_GEOMETRY_STATIC_COLLIDERS
	ground.geometry_collision_mask = Player.SOLID
	ground.filter_baking_aabb = around
	var found := NavigationMeshSourceGeometryData3D.new()
	NavigationServer3D.parse_source_geometry_data(ground, found, _play.level)
	if _play.about["floor"] != null:
		var height: float = _play.about["floor"]
		var a := Vector3(around.position.x, height, around.position.z)
		var b := a + Vector3(around.size.x, 0.0, 0.0)
		var c := a + Vector3(around.size.x, 0.0, around.size.z)
		var d := a + Vector3(0.0, 0.0, around.size.z)
		found.add_faces(PackedVector3Array([a, b, c, a, c, d]), Transform3D.IDENTITY)
	for each: Loose in _play.loose.values():  # large things that could be pushed are walked around all the same
		var box := AABB()
		for seen: MeshInstance3D in each.find_children("*", "MeshInstance3D", true, false):
			var its := seen.global_transform * seen.get_aabb()
			box = its if box.size == Vector3.ZERO else box.merge(its)
		if box.size.y > 0.3 and maxf(box.size.x, box.size.z) > 0.25:
			var p := box.position
			var q := box.end
			found.add_projected_obstruction(PackedVector3Array([Vector3(p.x, 0, p.z), Vector3(q.x, 0, p.z),
					Vector3(q.x, 0, q.z), Vector3(p.x, 0, q.z)]), p.y, box.size.y, false)
	for each: Door in _play.doors.values():  # any other is opened on the way
		if each.is_wide():
			var corners := PackedVector2Array()
			for shape in each.get_children():
				if shape is CollisionShape3D:
					for point: Vector3 in shape.shape.points:
						var there := each.global_transform * point
						corners.append(Vector2(there.x, there.z))
			var outline := PackedVector3Array()
			for corner in Geometry2D.convex_hull(corners).slice(1):
				outline.append(Vector3(corner.x, 0.0, corner.y))
			if outline.size() > 2:
				found.add_projected_obstruction(outline, each.global_position.y - 0.3, 2.5, false)
	NavigationServer3D.bake_from_source_geometry_data(ground, found)
	NavigationServer3D.map_set_cell_size(_map, ground.cell_size)
	NavigationServer3D.map_set_cell_height(_map, ground.cell_height)
	_region = NavigationServer3D.region_create()
	_at_once("region_set_use_async_iterations", _region)
	NavigationServer3D.region_set_map(_region, _map)
	NavigationServer3D.region_set_navigation_mesh(_region, ground)
	for _frame in 3:
		await get_tree().physics_frame
