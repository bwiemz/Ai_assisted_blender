// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include "AgentPhysicsLibrary.generated.h"

class UPhysicsAsset;
class USkeletalMesh;

/** A skeletal mesh's physics asset built from BlenderAgent's ragdoll JSON (5.9's Python can neither add nor shape a
 * physics asset's bodies and constraints). */
UCLASS()
class BLENDERAGENTRUNTIMEEDITOR_API UAgentPhysicsLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/**
	 * Mesh's physics asset, its bodies and constraints replaced by the ragdoll at JsonPath: the
	 * ``<name>.physics.json`` BlenderAgent's export writes (format agent.physics, version 1, target UE5;
	 * component space at rest, centimetres, kilograms, degrees).
	 *
	 * - Each body is one capsule (FKSphylElem: radius, and length along the JSON's y axis) or one box
	 *   (FKBoxElem: 2 radius across, length + 2 radius along y), placed in its bone's space, with its mass set.
	 * - Each joint is one constraint, the child's bone first, its frames at the joint's position: X on its
	 *   twist axis, Z on its swing 1 axis. A HINGE (0 to swing1) limits swing 1 to half its range, about a
	 *   parent frame turned that half about the swing 1 axis, and locks swing 2 and twist. A CONE limits each
	 *   angle to its value and locks one whose value is 0. A LOCKED joint locks all three.
	 * - No body collides with another: Unreal's default for the bodies it makes (FPhysAssetCreateParams).
	 * - A bone scaled at rest the same on every axis (Unreal's import scales a Blender rig 100 times) keeps the
	 *   file's sizes and places: the asset stores them divided by the scale, which Unreal multiplies back.
	 *
	 * Bodies and constraints Unreal made are removed. Nothing changes, and None is returned with a warning
	 * (LogAgentPhysics), for:
	 * - a mesh that is None or has no physics asset (make one first: SkeletalMeshEditorSubsystem.create_physics_asset);
	 * - a file that cannot be read, or that is not such a ragdoll;
	 * - a bone the mesh lacks, or one scaled unevenly (or mirrored) at rest;
	 * - a shape, joint kind, size, mass, axis or limit out of range;
	 * - two bodies or joints on one bone, or a joint whose bone or parent has no body;
	 * - joints, in an editor whose asset class permission list denies physics constraints
	 *   (FPhysicsAssetUtils::CanCreateConstraints).
	 */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Physics")
	static UPhysicsAsset* BuildPhysicsAsset(USkeletalMesh* Mesh, const FString& JsonPath);
};
