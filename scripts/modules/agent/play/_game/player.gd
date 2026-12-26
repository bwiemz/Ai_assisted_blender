# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: MIT

## Somebody who walks through the scene and sees it through their own eyes.
extends CharacterBody3D

const Door := preload("door.gd")

## How hard (N) they push what stands in their way.
const PUSHES := 150.0
## A little slimmer than somebody 0.4 m wide, for whom rooms are furnished: they get everywhere, and are not held where
## it is just so wide.
const RADIUS := 0.18
const TALL := 1.75
const EYES := 1.62
const LOW := 1.0
## The highest step one goes up without jumping.
const STEP := 0.42
## And the highest edge one pulls oneself up on out of the water, over where the feet are.
const EDGE := 1.8
const WALKS := 2.8
const RUNS := 5.6
const FLIES := 9.0
const JUMPS := 4.4
const WEIGHT := 75.0
const REACH := 2.4
const GRIP := 1.15
## The heaviest thing one can carry.
const CARRIES := 25.0
const SOLID := 1
const WATER := 4

signal struck(target: Object, at: Vector3, along: Vector3)

var gravity: float = ProjectSettings.get_setting("physics/3d/default_gravity")
var flying := false
## Where something else than the keys sends this body: a direction in the world as long as the share of its speed.
var sent: Variant = null
var running := false
var held: RigidBody3D = null
var camera := Camera3D.new()

var _shape := CapsuleShape3D.new()
var _turn := 0.0
var _tilt := 0.0
## How far the eyes are behind the body, which goes up a step at once.
var _lag := Vector3.ZERO
var _height := TALL
var _held_turn := Basis.IDENTITY
var _swims := false


func _init() -> void:
	name = "Player"
	collision_layer = 2
	collision_mask = SOLID | 8
	floor_max_angle = deg_to_rad(48.0)
	floor_snap_length = 0.3
	floor_stop_on_slope = true
	wall_min_slide_angle = 0.0  # one who comes nearly straight at a wall slides along it too
	_shape.radius = RADIUS
	_shape.height = TALL
	var body := CollisionShape3D.new()
	body.name = "Body"
	body.shape = _shape
	body.position.y = TALL / 2.0
	add_child(body)
	camera.name = "Eyes"
	camera.position.y = EYES
	camera.near = 0.04
	camera.far = 4000.0
	camera.fov = 72.0
	add_child(camera)


## Stand with the feet at a place and look along a direction.
func stand(at: Vector3, along: Vector3) -> void:
	let_go()
	global_position = at
	velocity = Vector3.ZERO
	_lag = Vector3.ZERO
	face(along)
	reset_physics_interpolation()


func face(along: Vector3) -> void:
	if along.length_squared() < 1e-8:
		return
	var way := along.normalized()
	if absf(way.y) < 0.999:
		_turn = atan2(-way.x, -way.z)
	_tilt = asin(clampf(way.y, -0.9999, 0.9999))
	_show_view()


func look_by(across: float, up: float) -> void:
	_turn = wrapf(_turn - across, -PI, PI)
	_tilt = clampf(_tilt + up, -1.55, 1.55)
	_show_view()


## Whether they are afloat, also where they bob up at the surface.
func swims() -> bool:
	return not is_on_floor() and _under_water(0.7)


func looks() -> Vector3:
	return -camera.global_basis.z


func _show_eyes() -> void:
	camera.position = Vector3.UP * (_height - (TALL - EYES)) + global_basis.inverse() * _lag


func _show_view() -> void:
	rotation = Vector3(0.0, _turn, 0.0)
	camera.rotation = Vector3(_tilt, 0.0, 0.0)


## What is before the eyes within reach: {} for nothing.
func before(reach := REACH) -> Dictionary:
	var from := camera.global_position
	var ray := PhysicsRayQueryParameters3D.create(from, from + looks() * reach, SOLID | 8)
	ray.exclude = [get_rid()]
	return get_world_3d().direct_space_state.intersect_ray(ray)


## Open what is before one, or take it up, or put down what one holds.
func use() -> String:
	if held != null:
		var was := held
		let_go()
		return "put down %s" % was.name
	var found := before()
	var target: Object = found.get("collider")
	if target is Door:
		return target.use(global_position)
	if target is RigidBody3D and not target.freeze and target.mass <= CARRIES:
		held = target
		held.sleeping = false
		_held_turn = global_basis.inverse() * held.global_basis
		held.add_collision_exception_with(self)
		return "picked up %s" % target.name
	return ""


func let_go(speed := Vector3.ZERO) -> void:
	if is_instance_valid(held):
		if held.has_method(&"let_go"):  # what is broken off something has not
			held.call(&"let_go", speed)
		else:
			held.linear_velocity = speed
		held.remove_collision_exception_with(self)
	held = null


## Hit what is before one, or throw what one holds.
func hit() -> void:
	if held != null:
		let_go(looks() * 9.0 + velocity)
		return
	var found := before()
	if not found.is_empty():
		struck.emit(found["collider"], found["position"], looks())


func _physics_process(delta: float) -> void:
	var wish := _wish()
	var speed := (FLIES if flying else WALKS) * (2.0 if running else 1.0)
	if flying:
		velocity = velocity.lerp(wish * speed, 1.0 - exp(-10.0 * delta))
		global_position += velocity * delta  # through everything
		_lag = Vector3.ZERO
		_show_eyes()
		_carry(delta)
		return
	_swims = _in_water()
	_crouch(delta)
	if _swims:
		if sent != null or wish.length() < 0.05:
			wish.y = 0.3  # one who does nothing about it comes up
		velocity = velocity.lerp(wish * WALKS * (1.4 if running else 0.8), 1.0 - exp(-4.0 * delta))
		_climb(delta, EDGE)
	else:
		var ground := is_on_floor()
		var flat := Vector3(velocity.x, 0.0, velocity.z).lerp(
				wish * speed * (0.5 if _height < TALL - 0.2 else 1.0), 1.0 - exp(-(14.0 if ground else 2.5) * delta))
		velocity = Vector3(flat.x, velocity.y - gravity * delta, flat.z)
		if ground and _pressed("jump"):
			velocity.y = JUMPS
		elif ground:
			_climb(delta, STEP)
	var moved := velocity
	move_and_slide()
	_push(moved)
	_lag *= exp(-14.0 * delta)
	_show_eyes()
	_carry(delta)


## The way to go, in the world, no longer than 1.
func _wish() -> Vector3:
	if sent != null:
		return sent
	var to := Vector2(_axis(KEY_A, KEY_LEFT, KEY_D, KEY_RIGHT, JOY_AXIS_LEFT_X),
			_axis(KEY_W, KEY_UP, KEY_S, KEY_DOWN, JOY_AXIS_LEFT_Y)).limit_length(1.0)
	running = Input.is_physical_key_pressed(KEY_SHIFT) or Input.is_joy_button_pressed(0, JOY_BUTTON_LEFT_STICK)
	if flying or _swims:
		var up := (1.0 if _pressed("jump") else 0.0) - (1.0 if _pressed("crouch") else 0.0)
		return (camera.global_basis * Vector3(to.x, 0.0, to.y) + Vector3.UP * up).limit_length(1.0)
	return Basis(Vector3.UP, _turn) * Vector3(to.x, 0.0, to.y)


func _axis(less: Key, less_too: Key, more: Key, more_too: Key, stick: JoyAxis) -> float:
	var out := 0.0
	if Input.is_physical_key_pressed(less) or Input.is_physical_key_pressed(less_too):
		out -= 1.0
	if Input.is_physical_key_pressed(more) or Input.is_physical_key_pressed(more_too):
		out += 1.0
	var leaned := Input.get_joy_axis(0, stick)
	return out if absf(leaned) < 0.18 else leaned


func _pressed(what: String) -> bool:
	if sent != null:
		return false
	if what == "jump":
		return Input.is_physical_key_pressed(KEY_SPACE) or Input.is_joy_button_pressed(0, JOY_BUTTON_A)
	return (Input.is_physical_key_pressed(KEY_C) or Input.is_physical_key_pressed(KEY_CTRL)
			or Input.is_joy_button_pressed(0, JOY_BUTTON_B))


func _crouch(delta: float) -> void:
	var to := LOW if _pressed("crouch") and not _swims else TALL
	if is_equal_approx(to, _height):
		return
	var now := move_toward(_height, to, 5.0 * delta)
	if now > _height and test_move(global_transform, Vector3.UP * (now - _height + 0.02)):
		return  # there is something above
	_height = now
	_shape.height = now
	($Body as CollisionShape3D).position.y = now / 2.0


## Go up a step that is in the way, up to ``highest``: raised, on a little, and down again, if that ends on something to
## stand on.
func _climb(delta: float, highest: float) -> void:
	var along := Vector3(velocity.x, 0.0, velocity.z) * delta
	var touched := KinematicCollision3D.new()
	if along.length() < 0.001 or not test_move(global_transform, along, touched, 0.001, false, 6):
		return
	# Straight onto the step, however slantwise one comes to it, and so far that the foot, which is round, stands on it
	# and does not slide off its edge.
	var way := along.normalized()
	var ahead := way * RADIUS
	var steep := false
	for index in touched.get_collision_count():  # one of them may be the ground
		var normal := touched.get_normal(index)
		var into := Vector3(-normal.x, 0.0, -normal.z)
		if into.length() > 0.3 and into.dot(along) > 0.0:
			way = into.normalized()
			ahead = way * maxf(along.dot(way), 0.4 * RADIUS)
			steep = normal.y > 0.02 and normal.angle_to(Vector3.UP) > floor_max_angle
			break
	# From a little away: what it leans on would hold it otherwise.
	var there := global_transform
	there.origin -= way * 0.01
	ahead += way * 0.01
	var rise := highest
	if test_move(there, Vector3.UP * highest, touched):
		rise = touched.get_travel().y
	there.origin.y += rise
	if rise < 0.02 or test_move(there, ahead):
		if steep:  # its edge under the round foot would hold one: along it, then
			velocity -= way * velocity.dot(way)
		return
	there.origin += ahead
	if not test_move(there, Vector3.DOWN * rise, touched):
		return
	there.origin += touched.get_travel()
	var up := there.origin.y - global_position.y
	if up < 0.015:
		return
	# The round foot touches the step's edge: how level the step is, a ray tells.
	var foot := there.origin + way * RADIUS * 0.8
	var ray := PhysicsRayQueryParameters3D.create(foot + Vector3.UP * 0.25, foot + Vector3.DOWN * 0.25, collision_mask)
	ray.exclude = [get_rid()]
	var on := get_world_3d().direct_space_state.intersect_ray(ray)
	if on.is_empty() or (on["normal"] as Vector3).angle_to(Vector3.UP) > floor_max_angle:
		return
	if there.origin.y - (on["position"] as Vector3).y > 0.05:
		return  # the foot hangs over it, held by something higher, and would slide off again
	var was := global_position
	global_position = there.origin + Vector3.UP * 0.005
	_lag -= global_position - was


## A door that opens pushes the player along, unless there is no room.
func give_way(by: Vector3) -> void:
	move_and_collide(by)


## Things that can move give way, the lighter the more.
func _push(moved: Vector3) -> void:
	for index in get_slide_collision_count():
		var touch := get_slide_collision(index)
		var body := touch.get_collider() as RigidBody3D
		if body == null or body.freeze or body == held:
			continue
		var way := -touch.get_normal()
		way.y = 0.0
		var faster := (moved - body.linear_velocity).dot(way)
		if faster > 0.0:
			var at := touch.get_position()
			var middle := body.global_transform * body.center_of_mass
			if at.y < global_position.y + 0.9:  # what is low slides, and does not tip over
				at.y = minf(at.y, middle.y)
			var push := minf(faster * minf(body.mass, 12.0) * 0.5, PUSHES * get_physics_process_delta_time())
			body.apply_impulse(way * push, at - body.global_position)


func _carry(delta: float) -> void:
	if held == null:
		return
	if not is_instance_valid(held) or held.freeze:
		held = null
		return
	var to := camera.global_position + looks() * GRIP - Vector3.UP * 0.15
	var off := to - held.global_position
	if off.length() > 2.5:  # it is stuck behind something
		let_go()
		return
	held.linear_velocity = (off / maxf(delta, 0.001) * 0.35).limit_length(12.0)
	var turned := (global_basis * _held_turn) * held.global_basis.inverse()
	var by := turned.get_rotation_quaternion()
	var angle := wrapf(by.get_angle(), -PI, PI)
	held.angular_velocity = by.get_axis() * angle * 8.0 if absf(angle) > 0.01 else Vector3.ZERO


## Whether water stands over the chest.
func _in_water() -> bool:
	return _under_water(1.15 if not _swims else 1.35)


func _under_water(height: float) -> bool:
	var there := global_position + Vector3.UP * height
	var ray := PhysicsRayQueryParameters3D.create(there + Vector3.UP * 60.0, there, WATER)
	ray.hit_back_faces = true
	return not get_world_3d().direct_space_state.intersect_ray(ray).is_empty()
