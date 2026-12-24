// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Engine/DataAsset.h"

#include "AgentSpringData.generated.h"

BLENDERAGENTRUNTIME_API DECLARE_LOG_CATEGORY_EXTERN(LogAgentSprings, Log, All);

/** A collision capsule from Blender: the segment Head-Tail swept by Radius, moving with Bone. Head and Tail are in
 * component space at rest, in centimetres; Head == Tail is a sphere. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIME_API FAgentSpringCollider
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Spring Bones")
	FName Bone;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Spring Bones", meta = (ClampMin = "0"))
	double Radius = 0.0;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Spring Bones")
	FVector Head = FVector::ZeroVector;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Spring Bones")
	FVector Tail = FVector::ZeroVector;
};

/** One spring from Blender: its joints, root first (the last only marks where the chain ends, as in VRM), and its
 * VRM spring-bone settings. Stiffness and GravityPower are as in Blender, in metres per second: the simulation
 * multiplies them by 100. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIME_API FAgentSpringChain
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Spring Bones")
	FName Name;

	/** The joints, root first, each the child of the one before; the last is the chain's end. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Spring Bones")
	TArray<FName> Bones;

	/** The pull toward the rest direction (in the parent joint's simulated orientation), metres per second. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Spring Bones", meta = (ClampMin = "0"))
	double Stiffness = 1.0;

	/** The share of a joint's velocity lost each step, 0 to 1. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Spring Bones", meta = (ClampMin = "0", ClampMax = "1"))
	double Drag = 0.4;

	/** Gravity's pull along GravityDir, metres per second. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Spring Bones", meta = (ClampMin = "0"))
	double GravityPower = 0.0;

	/** Gravity's direction, a unit vector in world axes. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Spring Bones")
	FVector GravityDir = FVector(0.0, 0.0, -1.0);

	/** The joints' collision radius, centimetres. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Spring Bones", meta = (ClampMin = "0"))
	double HitRadius = 2.0;
};

/** A character's spring bones and colliders, as BlenderAgent exports them (<name>.springs.json, the AGENT_UE format
 * of agent.rig.export_springbones). FAnimNode_AgentSpringBones simulates them. */
UCLASS(BlueprintType)
class BLENDERAGENTRUNTIME_API UAgentSpringData : public UDataAsset
{
	GENERATED_BODY()

public:
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Spring Bones")
	TArray<FAgentSpringChain> Springs;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Spring Bones")
	TArray<FAgentSpringCollider> Colliders;

	/** Read the AGENT_UE spring JSON. On bad input, returns false and says why in OutError (naming the field, such as
	 * "springs[0].drag"); the outputs are then unchanged. */
	static bool ParseJson(const FString& Text, TArray<FAgentSpringChain>& OutSprings,
		TArray<FAgentSpringCollider>& OutColliders, FString& OutError);

	/** Replace the springs and colliders with the JSON's (ParseJson); on bad input the asset is unchanged. */
	bool LoadJson(const FString& Text, FString& OutError);
};
