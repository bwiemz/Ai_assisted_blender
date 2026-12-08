// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Abilities/GameplayAbility.h"
#include "AgentGameplayData.h"

#include "AgentTraversalAbility.generated.h"

BLENDERAGENTABILITIES_API DECLARE_LOG_CATEGORY_EXTERN(LogAgentAbilities, Log, All);

/**
 * A traversal ability stub over BlenderAgent's gameplay data. On activation it looks up the owner's gameplay data
 * (UAgentGameplayDataComponent::Find: the ability's owner actor's, else its avatar's), asks it for a target near the
 * avatar (FindTarget: from the avatar's location, its eyes the visibility position), puts what it found or why it
 * found nothing in LastTarget and the log, and ends the ability (cancelled when it found nothing). It commits
 * nothing (no cost or cooldown is spent). The movement itself is game code: a Blueprint subclass's ActivateAbility
 * event runs once a target is found (LastTarget set, and the target itself in the subclass's own property: Ledge,
 * Vault or GrapplePoint; the ability is then the event's to commit and end), and a C++ subclass overrides
 * ActivateAbility.
 */
UCLASS(Abstract)
class BLENDERAGENTABILITIES_API UAgentTraversalAbility : public UGameplayAbility
{
	GENERATED_BODY()

public:
	UAgentTraversalAbility();

	/** How far from the avatar a target may be, centimetres. */
	UPROPERTY(EditDefaultsOnly, BlueprintReadOnly, Category = "Traversal", meta = (ClampMin = "0"))
	float MaxDistance = 200.0f;

	/** What the last activation found ("ledge on Wall ..."), or why it found nothing ("no gameplay data ..."). */
	UPROPERTY(BlueprintReadOnly, Transient, Category = "Traversal")
	FString LastTarget;

	/** The target in Data for an avatar at Location with its eyes at Eyes, in WorldContext's world, described for the
	 * log in OutTarget; false, OutTarget saying so, when there is none within MaxDistance. */
	virtual bool FindTarget(const UObject* WorldContext, const UAgentGameplayData* Data, const FVector& Location,
		const FVector& Eyes, FString& OutTarget) const PURE_VIRTUAL(UAgentTraversalAbility::FindTarget, return false;);

	virtual void ActivateAbility(const FGameplayAbilitySpecHandle Handle, const FGameplayAbilityActorInfo* ActorInfo,
		const FGameplayAbilityActivationInfo ActivationInfo, const FGameplayEventData* TriggerEventData) override;
};

/** Grabs the nearest ledge (UAgentTraversalLibrary::FindNearestLedge), within 200 cm by default. */
UCLASS()
class BLENDERAGENTABILITIES_API UAgentAbility_LedgeGrab : public UAgentTraversalAbility
{
	GENERATED_BODY()

public:
	UAgentAbility_LedgeGrab();

	/** The ledge the last activation found (cleared when it found none), for a Blueprint subclass's ActivateAbility
	 * event: FindTarget keeps it here (mutable, as FindTarget is const). */
	UPROPERTY(BlueprintReadOnly, Transient, Category = "Traversal")
	mutable FAgentLedge Ledge;

	virtual bool FindTarget(const UObject* WorldContext, const UAgentGameplayData* Data, const FVector& Location,
		const FVector& Eyes, FString& OutTarget) const override;
};

/** Vaults the nearest vault (UAgentTraversalLibrary::FindVault), within 150 cm by default. */
UCLASS()
class BLENDERAGENTABILITIES_API UAgentAbility_Vault : public UAgentTraversalAbility
{
	GENERATED_BODY()

public:
	UAgentAbility_Vault();

	/** The vault the last activation found (cleared when it found none), for a Blueprint subclass's ActivateAbility
	 * event: FindTarget keeps it here (mutable, as FindTarget is const). */
	UPROPERTY(BlueprintReadOnly, Transient, Category = "Traversal")
	mutable FAgentVault Vault;

	virtual bool FindTarget(const UObject* WorldContext, const UAgentGameplayData* Data, const FVector& Location,
		const FVector& Eyes, FString& OutTarget) const override;
};

/** Grapples to the nearest grapple point the avatar's eyes can see (UAgentTraversalLibrary::FindGrapplePoint), within
 * 3000 cm by default. */
UCLASS()
class BLENDERAGENTABILITIES_API UAgentAbility_Grapple : public UAgentTraversalAbility
{
	GENERATED_BODY()

public:
	UAgentAbility_Grapple();

	/** The grapple point the last activation found (cleared when it found none), for a Blueprint subclass's ActivateAbility
	 * event: FindTarget keeps it here (mutable, as FindTarget is const). */
	UPROPERTY(BlueprintReadOnly, Transient, Category = "Traversal")
	mutable FAgentGrapplePoint GrapplePoint;

	virtual bool FindTarget(const UObject* WorldContext, const UAgentGameplayData* Data, const FVector& Location,
		const FVector& Eyes, FString& OutTarget) const override;
};
