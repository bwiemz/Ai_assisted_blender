// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentTraversalAbility.h"

#include "AgentGameplayData.h"
#include "AgentTraversalLibrary.h"
#include "GameFramework/Actor.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(AgentTraversalAbility)

DEFINE_LOG_CATEGORY(LogAgentAbilities);

namespace AgentAbilityText
{
/** Point as "(X, Y, Z)" in whole centimetres (never "-0"). */
static FString Point(const FVector& Point)
{
	return FString::Printf(TEXT("(%.0f, %.0f, %.0f)"), Point.X + 0.0, Point.Y + 0.0, Point.Z + 0.0);
}

/** Location's distance to the segment Start to End. */
static double Away(const FVector& Location, const FVector& Start, const FVector& End)
{
	return FVector::Dist(Location, FMath::ClosestPointOnSegment(Location, Start, End));
}
} // namespace AgentAbilityText

UAgentTraversalAbility::UAgentTraversalAbility()
{
	InstancingPolicy = EGameplayAbilityInstancingPolicy::InstancedPerActor;
}

void UAgentTraversalAbility::ActivateAbility(const FGameplayAbilitySpecHandle Handle,
	const FGameplayAbilityActorInfo* ActorInfo, const FGameplayAbilityActivationInfo ActivationInfo,
	const FGameplayEventData* TriggerEventData)
{
	const AActor* Owner = ActorInfo != nullptr ? ActorInfo->OwnerActor.Get() : nullptr;
	const AActor* Avatar = ActorInfo != nullptr ? ActorInfo->AvatarActor.Get() : nullptr;
	const UAgentGameplayData* Data = UAgentGameplayDataComponent::Find(Owner, Avatar);
	bool bFound = false;
	if (Avatar == nullptr)
	{
		LastTarget = FString::Printf(TEXT("no avatar for %s to find a target from"), *GetNameSafe(Owner));
	}
	else if (Data == nullptr)
	{
		LastTarget = FString::Printf(TEXT("no gameplay data on %s or %s"), *GetNameSafe(Owner), *GetNameSafe(Avatar));
	}
	else
	{
		FVector Eyes;
		FRotator Facing;
		Avatar->GetActorEyesViewPoint(Eyes, Facing);
		bFound = FindTarget(Avatar, Data, Avatar->GetActorLocation(), Eyes, LastTarget);
	}
	UE_LOG(LogAgentAbilities, Log, TEXT("%s: owner %s, gameplay data %s: %s"), *GetClass()->GetName(),
		*GetNameSafe(Owner), *GetNameSafe(Data), *LastTarget);
	if (bFound && (bHasBlueprintActivate || (TriggerEventData != nullptr && bHasBlueprintActivateFromEvent)))
	{
		// A Blueprint subclass's ActivateAbility event moves the avatar, and commits and ends the ability.
		Super::ActivateAbility(Handle, ActorInfo, ActivationInfo, TriggerEventData);
		return;
	}
	EndAbility(Handle, ActorInfo, ActivationInfo, /*bReplicateEndAbility=*/true, /*bWasCancelled=*/!bFound);
}

UAgentAbility_LedgeGrab::UAgentAbility_LedgeGrab()
{
	MaxDistance = 200.0f;
}

bool UAgentAbility_LedgeGrab::FindTarget(const UObject* WorldContext, const UAgentGameplayData* Data,
	const FVector& Location, const FVector& Eyes, FString& OutTarget) const
{
	using namespace AgentAbilityText;
	FAgentLedge Ledge;
	if (!UAgentTraversalLibrary::FindNearestLedge(Data, Location, MaxDistance, Ledge))
	{
		OutTarget = FString::Printf(TEXT("no ledge within %.0f cm"), MaxDistance);
		return false;
	}
	OutTarget = FString::Printf(TEXT("ledge on %s from %s to %s, %.0f cm away"), *Ledge.Object, *Point(Ledge.Start),
		*Point(Ledge.End), Away(Location, Ledge.Start, Ledge.End));
	return true;
}

UAgentAbility_Vault::UAgentAbility_Vault()
{
	MaxDistance = 150.0f;
}

bool UAgentAbility_Vault::FindTarget(const UObject* WorldContext, const UAgentGameplayData* Data,
	const FVector& Location, const FVector& Eyes, FString& OutTarget) const
{
	using namespace AgentAbilityText;
	FAgentVault Vault;
	if (!UAgentTraversalLibrary::FindVault(Data, Location, MaxDistance, Vault))
	{
		OutTarget = FString::Printf(TEXT("no vault within %.0f cm"), MaxDistance);
		return false;
	}
	OutTarget = FString::Printf(TEXT("vault on %s from %s to %s, %.0f cm high, %.0f cm away"), *Vault.Object,
		*Point(Vault.Start), *Point(Vault.End), Vault.Height, Away(Location, Vault.Start, Vault.End));
	return true;
}

UAgentAbility_Grapple::UAgentAbility_Grapple()
{
	MaxDistance = 3000.0f;
}

bool UAgentAbility_Grapple::FindTarget(const UObject* WorldContext, const UAgentGameplayData* Data,
	const FVector& Location, const FVector& Eyes, FString& OutTarget) const
{
	using namespace AgentAbilityText;
	FAgentGrapplePoint Grapple;
	if (!UAgentTraversalLibrary::FindGrapplePoint(WorldContext, Data, Location, MaxDistance, Eyes, Grapple))
	{
		OutTarget = FString::Printf(TEXT("no grapple point in sight within %.0f cm"), MaxDistance);
		return false;
	}
	OutTarget = FString::Printf(TEXT("grapple point at %s, %.0f cm away"), *Point(Grapple.Position),
		FVector::Dist(Location, Grapple.Position));
	return true;
}
