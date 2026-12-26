# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: MIT

## Something that breaks into the pieces Blender cut it into. What stands (a window, a wall) breaks where it is hit, and
## what nothing holds any more comes down; what is loose breaks altogether.
extends Node3D

const Loose := preload("loose.gd")

## Of all that is broken, the most pieces that move: the oldest are taken away first.
const MOST := 400
## How far around (m) a blow takes what it meets with it, however strong that is.
const WIDE := 0.28

static var _moving: Array[RigidBody3D] = []

var broken := false
var stands := false
var _weighs := 1.0
## The pieces' weights and joints, and the pieces themselves.
var _about: Dictionary
var _pieces: PackedScene
## What it is while it is whole.
var _whole: Node3D
var _bodies: Array[PhysicsBody3D] = []
var _loose: Array[bool] = []
## Those that what stands around them holds.
var _held: Array[bool] = []
## For each piece, the others it is joined to, and how strong a blow (N s) parts them.
var _joints: Array[Dictionary] = []


func ready_to_break(whole: Node3D, how: Dictionary, about: Dictionary, pieces: PackedScene) -> void:
	name = "%s breaks" % whole.name
	_whole = whole
	stands = how["stands"]
	_weighs = how["weighs"]
	_about = about
	_pieces = pieces
	for each: Dictionary in about["list"]:
		_joints.append({})
	for joint: Array in about["joints"]:
		_joints[joint[0]][int(joint[1])] = joint[2]
		_joints[joint[1]][int(joint[0])] = joint[2]


## Hit it at a place in the world with a blow (N s) along a direction; how many pieces came off.
func strike(at: Vector3, along: Vector3, blow: float) -> int:
	if not broken:
		_break()
	var near := range(_bodies.size()).filter(func(k: int) -> bool:
		return not _loose[k] and not _about["list"][k]["fixed"])
	near.sort_custom(func(a: int, b: int) -> bool:
		return _bodies[a].global_position.distance_squared_to(at) < _bodies[b].global_position.distance_squared_to(at))
	var off: Array[int] = []
	var left := blow
	for k: int in near:
		var cost := 0.0
		for other: int in _joints[k]:
			if not _loose[other]:
				cost += _joints[k][other]
		if stands and not off.is_empty() and cost > left and _bodies[k].global_position.distance_to(at) > WIDE:
			break
		left -= cost
		_loose[k] = true
		off.append(k)
	if stands:
		off.append_array(_unheld())
	for k in off:
		_let_go(k, at, along, blow)
	while _moving.size() > MOST:
		var oldest: Variant = _moving.pop_front()
		if is_instance_valid(oldest):
			(oldest as Node).queue_free()
	return off.size()


## The pieces take the place of the whole.
func _break() -> void:
	broken = true
	var place := _whole.global_transform
	var speed := Vector3.ZERO
	if _whole is RigidBody3D:
		speed = (_whole as RigidBody3D).linear_velocity
		var shown := _whole.get_child(0) as Node3D
		if shown != null:
			place = shown.global_transform
	global_transform = place
	var parts := _pieces.instantiate()
	add_child(parts)
	var around := _around() if stands else {}
	for each: Dictionary in _about["list"]:
		var body: PhysicsBody3D
		if stands:
			var still := StaticBody3D.new()
			still.collision_layer = 1
			body = still
		else:
			body = RigidBody3D.new()
			(body as RigidBody3D).linear_velocity = speed
		_bodies.append(body)
		_loose.append(false)
		_dress(body, parts.find_child(each["name"], true, false) as MeshInstance3D, each)
		_held.append(each["held"] or (stands and _touches(body, around)))
	parts.queue_free()
	_whole.queue_free()
	_whole = null


func _dress(body: PhysicsBody3D, shown: MeshInstance3D, about: Dictionary) -> void:
	body.name = about["name"]
	add_child(body)
	body.set_meta(&"breaks", self)
	if shown == null:
		return
	body.global_transform = shown.global_transform.orthonormalized()
	shown.reparent(body, true)
	var shape := CollisionShape3D.new()
	if about["fixed"]:
		var faces := ConcavePolygonShape3D.new()
		faces.set_faces(shown.transform * shown.mesh.get_faces())
		shape.shape = faces
	else:
		var corners := (shown.mesh.create_convex_shape(true, false) as ConvexPolygonShape3D).points
		shape.shape = Loose.hull(corners, shown.transform)
	body.add_child(shape)
	var touch := PhysicsMaterial.new()
	touch.friction = about["friction"]
	touch.bounce = about["bounce"]
	if body is RigidBody3D:
		(body as RigidBody3D).physics_material_override = touch
		(body as RigidBody3D).mass = maxf(about["mass"] * _weighs, 0.005)
		body.collision_layer = 8
		body.collision_mask = 1 | 8


func _let_go(k: int, at: Vector3, along: Vector3, blow: float) -> void:
	var was := _bodies[k]
	var about: Dictionary = _about["list"][k]
	var body := was as RigidBody3D
	if body == null:
		body = RigidBody3D.new()
		var place := was.global_transform
		var inside := was.get_children()
		_bodies[k] = body
		body.name = about["name"]
		add_child(body)
		body.set_meta(&"breaks", self)
		body.global_transform = place
		for each in inside:
			each.reparent(body, false)
		body.mass = maxf(about["mass"] * _weighs, 0.005)
		body.collision_layer = 8
		body.collision_mask = 1 | 8
		was.queue_free()
	_moving.append(body)
	var from := body.global_position - at
	var share := exp(-from.length() * 3.0)
	var speed := clampf(blow / maxf(_about["mass"] * _weighs, 1.0), 0.8, 5.0) * share
	var astray := Vector3(randf() - 0.5, randf() - 0.2, randf() - 0.5) * 1.2 * share
	body.linear_velocity += along * speed + from.normalized() * 0.5 * share + astray
	body.angular_velocity += Vector3(randf() - 0.5, randf() - 0.5, randf() - 0.5) * 9.0 * share


## What must not count as holding a piece: the whole it was, and other pieces.
func _around() -> Dictionary:
	var out := {}
	for body: CollisionObject3D in _whole.find_children("*", "CollisionObject3D", true, false):
		out[body.get_rid()] = true
	return out


## Whether something that stays where it is touches a piece.
func _touches(body: PhysicsBody3D, but: Dictionary) -> bool:
	var query := PhysicsShapeQueryParameters3D.new()
	query.collision_mask = 1
	query.margin = 0.015
	var others: Array[RID] = []
	for rid: RID in but:
		others.append(rid)
	for each in _bodies:
		others.append(each.get_rid())
	query.exclude = others
	for node in body.get_children():
		if node is CollisionShape3D and node.shape is ConvexPolygonShape3D:
			query.shape = node.shape
			query.transform = body.global_transform * node.transform
			for found in get_world_3d().direct_space_state.intersect_shape(query, 4):
				if not (found["collider"] as Object).has_meta(&"breaks") or found["collider"] is StaticBody3D:
					return true
	return false


## Those that nothing holds any more, counted as loose from now on.
func _unheld() -> Array[int]:
	var held: Dictionary = {}
	var waiting: Array[int] = []
	for k in _bodies.size():
		if not _loose[k] and _held[k]:
			held[k] = true
			waiting.append(k)
	while not waiting.is_empty():
		var k: int = waiting.pop_back()
		for other: int in _joints[k]:
			if not _loose[other] and not held.has(other):
				held[other] = true
				waiting.append(other)
	var out: Array[int] = []
	for k in _bodies.size():
		if not _loose[k] and not held.has(k):
			_loose[k] = true
			out.append(k)
	return out
