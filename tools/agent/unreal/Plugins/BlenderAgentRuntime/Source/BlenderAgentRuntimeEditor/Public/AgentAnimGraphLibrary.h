// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include "AgentAnimGraphLibrary.generated.h"

class UAgentSpringData;
class UAnimBlueprint;
class UAnimSequence;
class USkeletalMesh;
class USkeleton;

/** One transition of a locomotion Anim Blueprint's state machine. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIMEEDITOR_API FAgentLocomotionTransition
{
	GENERATED_BODY()

	/** The state it leaves (FromState and ToState, not From and To: Python's from is a keyword). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|AnimGraph")
	FName FromState;

	/** The state it enters. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|AnimGraph")
	FName ToState;

	/** Its rule as its graph has it: "Speed > 10", "Speed < 300" (the comparison node's and its threshold's); empty
	 * for a rule of any other shape. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|AnimGraph")
	FString Rule;

	/** Its cross-fade, in seconds. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|AnimGraph")
	float Blend = 0.0f;
};

/** A locomotion Anim Blueprint as its AnimGraph has it (MakeLocomotionBlueprint's). */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIMEEDITOR_API FAgentLocomotionReadback
{
	GENERATED_BODY()

	/** Its state machine's name; None when its AnimGraph has no state machine. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|AnimGraph")
	FName Machine;

	/** The machine's states, in the order they were made. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|AnimGraph")
	TArray<FName> States;

	/** Each state's animation (the path of its sequence player's), as States orders them; empty for a state with none. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|AnimGraph")
	TArray<FString> Clips;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|AnimGraph")
	TArray<FAgentLocomotionTransition> Transitions;

	/** It compiled with no errors (up to date, with or without warnings). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|AnimGraph")
	bool bCompiled = false;
};

/** Anim Blueprints that run BlenderAgent's nodes, or play its clips (5.9's Python can make an Anim Blueprint but can
 * neither add nodes to its AnimGraph nor wire them). */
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
	 * that path; or a blueprint that does not compile (it is left as it is, for its errors to be read). The
	 * blueprint (made, or cleared if it was there), with Mesh unchanged, is also left so, and None returned with
	 * a warning, if its AnimGraph has no single Output Pose or Unreal's graph schema refuses a link: Unreal's
	 * own nodes and pins having changed.
	 */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|AnimGraph")
	static UAnimBlueprint* MakePostProcessBlueprint(USkeletalMesh* Mesh, UAgentSpringData* Springs);

	/**
	 * Skeleton's locomotion Anim Blueprint: ABP_<name>_Locomotion (name being Skeleton's name without a leading SK_
	 * and a trailing _Skeleton) in Skeleton's folder, with a Speed variable (cm/s, a float) and its AnimGraph's
	 * Output Pose fed by a state machine Locomotion of three states, Idle, Walk and Run, each playing its clip of
	 * Clips (looping); Idle -> Walk when Speed > 10 and back when Speed < 10, Walk -> Run when Speed > 300 and back
	 * when Speed < 300, each a 0.2 s cross-fade. It is compiled. An Anim Blueprint already there is rebuilt so. The
	 * caller saves it.
	 *
	 * Nothing is made or changed, and None is returned with a warning (LogAgentAnimGraph), for: a skeleton that is
	 * None; clips whose keys are not exactly Idle, Walk and Run; a clip that is None or not of Skeleton; an asset of
	 * another kind at that path; or a blueprint that does not compile (it is left as it is, for its errors to be
	 * read). The blueprint (made, or cleared if it was there) is also left so, and None returned with a warning, if
	 * its AnimGraph has no single Output Pose or Unreal's graph schema refuses a link: Unreal's own nodes and pins
	 * having changed.
	 */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|AnimGraph")
	static UAnimBlueprint* MakeLocomotionBlueprint(USkeleton* Skeleton, const TMap<FName, UAnimSequence*>& Clips);

	/** Blueprint's locomotion state machine (MakeLocomotionBlueprint's) as its AnimGraph has it: its first state
	 * machine's. Machine None, with a warning, for a blueprint that is None. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|AnimGraph")
	static FAgentLocomotionReadback ReadLocomotion(UAnimBlueprint* Blueprint);

	/**
	 * The state Blueprint's Locomotion machine is in after Seconds of play from the start at each speed of Speeds
	 * (cm/s): for each, a new component of Mesh in an editor preview scene, its Speed set, ticked at 60 Hz. Empty,
	 * with a warning, for: a mesh or blueprint that is None; a blueprint of another skeleton than Mesh's, not
	 * compiled, or with no Speed variable or Locomotion machine; seconds not above 0 and at most 60; or a speed
	 * that is not a finite number.
	 */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|AnimGraph")
	static TArray<FName> PlayLocomotion(USkeletalMesh* Mesh, UAnimBlueprint* Blueprint, const TArray<float>& Speeds,
		float Seconds);
};
