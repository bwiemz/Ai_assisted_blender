# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: MIT

## A door on its hinge.
extends AnimatableBody3D

const Loose := preload("loose.gd")

## How fast it turns: degrees in a second.
const SPEED := 130.0
## How long (s) it pushes at somebody who stands in its way before it swings past them.
const PUSHES := 0.4

## The angles (in degrees, from how the door stood in Blender) at which it is shut and wide open.
var shut := 0.0
var wide := 100.0
## Whether it opens away from whoever opens it, to either side.
var both := false
var angle := 0.0
var to := 0.0
var _pushed := 0.0
## Who it swings past.
var _past: PhysicsBody3D = null
var _rest := Transform3D.IDENTITY
## The middle of the leaf, from the hinge.
var _leaf := Vector3.RIGHT


## Hang ``what`` (a node of the level, which goes into this body) at its hinge; that, the middle of its leaf and its
## ``shapes`` are in its own space.
func hang(what: Node3D, hinge: Vector3, middle: Vector3, shapes: Array[PackedVector3Array]) -> void:
	name = what.name
	collision_layer = 1
	sync_to_physics = false
	var stands := what.global_transform
	global_transform = Transform3D(stands.basis.orthonormalized(), stands * hinge)
	_rest = global_transform
	_leaf = stands * middle - stands * hinge
	what.reparent(self, true)
	var place := global_transform.affine_inverse() * stands
	for shape in shapes:
		var body := CollisionShape3D.new()
		body.shape = Loose.hull(shape, place)
		add_child(body)


func is_open() -> bool:
	return absf(to - shut) > 1.0


## Whether one gets through it well: a door that stands ajar is in the way.
func is_wide() -> bool:
	return absf(to - shut) > 0.75 * absf(wide - shut)


func is_turning() -> bool:
	return not is_equal_approx(angle, to)


## Open it, or shut it when it is wide open; ``from``: where whoever does that stands.
func use(from: Vector3) -> String:
	if is_wide():
		to = shut
		return "shut %s" % name
	if both and is_open():
		to = shut + absf(wide - shut) * signf(to - shut)
		return "opened %s" % name
	to = wide
	if both:
		var leaf := _leaf.rotated(Vector3.UP, deg_to_rad(shut))
		var side := leaf.cross(from - _rest.origin).dot(Vector3.UP)
		to = shut + absf(wide - shut) * (-1.0 if side > 0.0 else 1.0)
	return "opened %s" % name


func _at(degrees: float) -> Transform3D:
	return Transform3D(_rest.basis.rotated(Vector3.UP, deg_to_rad(degrees)), _rest.origin)


func _physics_process(delta: float) -> void:
	if _past != null and (not is_instance_valid(_past) or _meets(global_transform) == null):
		if is_instance_valid(_past):
			remove_collision_exception_with(_past)
		_past = null
	if not is_turning():
		return
	var next := move_toward(angle, to, SPEED * delta)
	var there := _at(next)
	var who := _meets(there)
	if who == null:
		_pushed = 0.0
	elif _past == null:
		if who.has_method("give_way"):
			who.give_way(_off(who.global_position, signf(to - angle)))
		_pushed += delta
		if _pushed < PUSHES:
			return
		_past = who as PhysicsBody3D
		add_collision_exception_with(_past)
	angle = next
	global_transform = there


## Where a leaf that turns on pushes what is at ``place``.
func _off(place: Vector3, turns: float) -> Vector3:
	var from := place - _rest.origin
	return Vector3(from.z, 0.0, -from.x).normalized() * turns * 0.03


## Who stands where it would turn to.
func _meets(there: Transform3D) -> Node3D:
	var space := get_world_3d().direct_space_state
	for node in get_children():
		if not node is CollisionShape3D:
			continue
		var query := PhysicsShapeQueryParameters3D.new()
		query.shape = node.shape
		query.transform = there * node.transform
		query.collision_mask = 2
		var met := space.intersect_shape(query, 1)
		if not met.is_empty():
			return met[0]["collider"] as Node3D
	return null
