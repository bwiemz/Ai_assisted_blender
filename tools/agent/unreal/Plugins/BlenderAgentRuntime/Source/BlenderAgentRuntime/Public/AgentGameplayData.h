// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "Engine/DataAsset.h"

#include "AgentGameplayData.generated.h"

BLENDERAGENTRUNTIME_API DECLARE_LOG_CATEGORY_EXTERN(LogAgentGameplay, Log, All);

/** A ledge from Blender (agent.gameplay.ledges): a convex level edge a character can hang from, Start to End in
 * centimetres, Normal pointing out over the drop. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIME_API FAgentLedge
{
	GENERATED_BODY()

	/** The Blender object the edge is on. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FString Object;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FVector Start = FVector::ZeroVector;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FVector End = FVector::ZeroVector;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FVector Normal = FVector::ZeroVector;
};

/** A vault from Blender (agent.gameplay.vaults): the top edge Start to End of an obstacle Height cm high and Depth cm
 * deep, Normal pointing toward the side it is vaulted from. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIME_API FAgentVault
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FString Object;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FVector Start = FVector::ZeroVector;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FVector End = FVector::ZeroVector;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FVector Normal = FVector::ZeroVector;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	double Height = 0.0;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	double Depth = 0.0;
};

/** A grapple point from Blender (agent.gameplay.grapple_points): Position in centimetres, Normal (up on a pole, out
 * over the drop on an edge), and how many of Blender's ground samples saw it (VisibleFrom). */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIME_API FAgentGrapplePoint
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FVector Position = FVector::ZeroVector;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FVector Normal = FVector::ZeroVector;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	int32 VisibleFrom = 0;
};

/** A climbable surface from Blender (agent.gameplay.climbable): on Object, Faces faces marked climbable, their bounds
 * Min to Max in centimetres. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIME_API FAgentClimbable
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FString Object;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	int32 Faces = 0;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FVector Min = FVector::ZeroVector;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FVector Max = FVector::ZeroVector;
};

/** An object Blender tagged (agent.gameplay.tag): its Kind (INTERACTABLE, NAV_BLOCKER, COVER, SPAWN or TRIGGER), its
 * data (each top-level key's value: a string as it is, anything else as its JSON text), its transform and bounds. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIME_API FAgentTaggedObject
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FString Object;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FString Kind;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	TMap<FString, FString> Data;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FVector Location = FVector::ZeroVector;

	/** Normalised as it is read; a zero quaternion in the file is refused. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FQuat Rotation = FQuat::Identity;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FVector Scale = FVector::OneVector;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FVector Min = FVector::ZeroVector;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	FVector Max = FVector::ZeroVector;
};

/** Everything an AGENT_GAMEPLAY file holds, as UAgentGameplayData::ParseJson reads it. */
struct BLENDERAGENTRUNTIME_API FAgentGameplayContents
{
	TArray<FAgentLedge> Ledges;
	TArray<FAgentVault> Vaults;
	TArray<FAgentGrapplePoint> GrapplePoints;
	TArray<FAgentClimbable> Climbable;
	TArray<FAgentTaggedObject> Tagged;
};

/** A level's gameplay markers, as BlenderAgent exports them for UE5 (agent.gameplay.export_gameplay, the
 * AGENT_GAMEPLAY format), in centimetres and Unreal's axes. UAgentTraversalLibrary queries them. */
UCLASS(BlueprintType)
class BLENDERAGENTRUNTIME_API UAgentGameplayData : public UDataAsset
{
	GENERATED_BODY()

public:
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	TArray<FAgentLedge> Ledges;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	TArray<FAgentVault> Vaults;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	TArray<FAgentGrapplePoint> GrapplePoints;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	TArray<FAgentClimbable> Climbable;

	/** The file's "tags": the objects Blender tagged. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Gameplay")
	TArray<FAgentTaggedObject> Tagged;

	/** Read an AGENT_GAMEPLAY file written for UE5. On bad input, returns false and says why in OutError (naming the
	 * field, such as "ledges[0].start"); Out is then unchanged. */
	static bool ParseJson(const FString& Text, FAgentGameplayContents& Out, FString& OutError);

	/** Replace the markers with the JSON's (ParseJson); on bad input the asset is unchanged. */
	bool LoadJson(const FString& Text, FString& OutError);
};

/** The gameplay data an actor uses: a character, its controller or its player state holds it, and BlenderAgent's
 * traversal abilities (BlenderAgentAbilities) read it from the ability's owner, or else its avatar. */
UCLASS(ClassGroup = "BlenderAgent", meta = (BlueprintSpawnableComponent))
class BLENDERAGENTRUNTIME_API UAgentGameplayDataComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Gameplay")
	TObjectPtr<UAgentGameplayData> GameplayData;

	/** The gameplay data of Owner's UAgentGameplayDataComponent if it has one that holds some, else of Avatar's; null
	 * if neither has any. */
	static UAgentGameplayData* Find(const AActor* Owner, const AActor* Avatar);
};
