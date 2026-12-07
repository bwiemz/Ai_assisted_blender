// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include "AgentAnimGraphLibrary.generated.h"

class UAgentSpringData;
class UAnimBlueprint;
class USkeletalMesh;

/** Anim Blueprints that run BlenderAgent's nodes (5.9's Python can make an Anim Blueprint but can neither add nodes
 * to its AnimGraph nor wire them). */
UCLASS()
class BLENDERAGENTRUNTIMEEDITOR_API UAgentAnimGraphLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/**
	 * Mesh's post-process Anim Blueprint, running Springs on every instance of Mesh without any wiring of
	 * one's own: ABP_<name>_Post (name being Mesh's name without a leading SK_) in Mesh's folder, for Mesh's
	 * skeleton, its AnimGraph Input Pose -> Spring Bones (BlenderAgent) on Springs -> Output Pose (with the
	 * space conversions Unreal puts between them). It is compiled, then set as Mesh's post-process Anim
	 * Blueprint (USkeletalMesh::SetPostProcessAnimBlueprint). An Anim Blueprint already there is rebuilt so.
	 * The caller saves both.
	 *
	 * Mesh is unchanged, and None is returned with a warning (LogAgentAnimGraph), for: a mesh or spring data
	 * that is None; a mesh with no skeleton; a spring bone Mesh does not have; an asset of another kind at
	 * that path; or a blueprint that does not compile (it is left as it is, for its errors to be read).
	 */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|AnimGraph")
	static UAnimBlueprint* MakePostProcessBlueprint(USkeletalMesh* Mesh, UAgentSpringData* Springs);
};
