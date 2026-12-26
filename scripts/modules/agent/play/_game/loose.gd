# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: MIT

## Something that stands loose: it can be pushed over, picked up and thrown.
extends RigidBody3D

signal knocked(at: Vector3, along: Vector3, speed: float)

## How sudden a change of its speed (m/s) breaks it; 0 for what does not break.
var breaks_at := 0.0
var _was := Vector3.ZERO


## A convex shape of points that are moved and scaled: a scaled shape is not one that things bump into rightly.
static func hull(points: PackedVector3Array, by: Transform3D) -> ConvexPolygonShape3D:
	var shape := ConvexPolygonShape3D.new()
	shape.points = by * points
	return shape


## Loosen ``what``, a node of the level, which goes into this body. ``shapes`` are in its own space.
func loosen(what: Node3D, shapes: Array[PackedVector3Array], about: Dictionary) -> void:
	name = what.name
	mass = maxf(about["mass"], 0.02)
	collision_layer = 8
	collision_mask = 1 | 2 | 8
	continuous_cd = true
	can_sleep = true
	var touch := PhysicsMaterial.new()
	touch.friction = about["friction"]
	touch.bounce = about["bounce"]
	physics_material_override = touch
	var stands := what.global_transform
	global_transform = Transform3D(stands.basis.orthonormalized(), stands.origin)
	what.reparent(self, true)
	var scaled := global_transform.affine_inverse() * stands
	for shape in shapes:
		var body := CollisionShape3D.new()
		body.shape = hull(shape, scaled)
		add_child(body)
	sleeping = true  # it stands as it did in Blender until something touches it


## How much room it takes now, in the world.
func box() -> AABB:
	var out := AABB()
	for seen: MeshInstance3D in find_children("*", "MeshInstance3D", true, false):
		var its := seen.global_transform * seen.get_aabb()
		out = its if out.size == Vector3.ZERO else out.merge(its)
	return out


## Whether it is so large that one walks around it.
func is_large() -> bool:
	var size := box().size
	return size.y > 0.3 and maxf(size.x, size.z) > 0.25


func is_at_rest() -> bool:
	return sleeping or (linear_velocity.length() < 0.05 and angular_velocity.length() < 0.1)


## The hand lets it go, so fast. That itself does not break it; what it flies into may, even at once.
func let_go(speed: Vector3) -> void:
	linear_velocity = speed
	_was = speed


func _physics_process(_delta: float) -> void:
	if breaks_at <= 0.0:
		return
	var now := linear_velocity
	# The hand that holds it, which it does not bump into, does not break it.
	if get_collision_exceptions().is_empty() and (now - _was).length() > breaks_at and _was.length() > now.length():
		knocked.emit(global_position + _was.normalized() * 0.05, _was.normalized(), _was.length())
	_was = now
