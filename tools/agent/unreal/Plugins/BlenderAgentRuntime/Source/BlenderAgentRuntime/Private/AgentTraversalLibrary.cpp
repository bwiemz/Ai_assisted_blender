// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentTraversalLibrary.h"

#include "CollisionQueryParams.h"
#include "Engine/Engine.h"
#include "Engine/HitResult.h"
#include "Engine/World.h"
#include "GameFramework/Actor.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(AgentTraversalLibrary)

namespace AgentTraversal
{
/** Location's distance to the segment Start to End (to Start when the two meet). */
static double SegmentDistance(const FVector& Location, const FVector& Start, const FVector& End)
{
	return FVector::Dist(Location, FMath::ClosestPointOnSegment(Location, Start, End));
}

/** The index of the item of Items nearest Location by Distance within MaxDistance that Usable takes (the first of
 * a tie), or INDEX_NONE. */
template <typename T, typename D, typename U>
static int32 Nearest(const TArray<T>& Items, const FVector& Location, double MaxDistance, D Distance, U Usable)
{
	int32 Best = INDEX_NONE;
	double BestDistance = 0.0;
	for (int32 Index = 0; Index < Items.Num(); ++Index)
	{
		const double Away = Distance(Items[Index], Location);
		if (Away <= MaxDistance && (Best == INDEX_NONE || Away < BestDistance) && Usable(Items[Index]))
		{
			Best = Index;
			BestDistance = Away;
		}
	}
	return Best;
}
} // namespace AgentTraversal

bool UAgentTraversalLibrary::FindNearestLedge(const UAgentGameplayData* Data, FVector Location, float MaxDistance,
	FAgentLedge& Out)
{
	using namespace AgentTraversal;
	if (Data == nullptr || !(MaxDistance >= 0.0f))
	{
		return false;
	}
	const int32 Found = Nearest(Data->Ledges, Location, MaxDistance,
		[](const FAgentLedge& Ledge, const FVector& At) { return SegmentDistance(At, Ledge.Start, Ledge.End); },
		[](const FAgentLedge&) { return true; });
	if (Found == INDEX_NONE)
	{
		return false;
	}
	Out = Data->Ledges[Found];
	return true;
}

bool UAgentTraversalLibrary::FindVault(const UAgentGameplayData* Data, FVector Location, float MaxDistance,
	FAgentVault& Out)
{
	using namespace AgentTraversal;
	if (Data == nullptr || !(MaxDistance >= 0.0f))
	{
		return false;
	}
	const int32 Found = Nearest(Data->Vaults, Location, MaxDistance,
		[](const FAgentVault& Vault, const FVector& At) { return SegmentDistance(At, Vault.Start, Vault.End); },
		[](const FAgentVault&) { return true; });
	if (Found == INDEX_NONE)
	{
		return false;
	}
	Out = Data->Vaults[Found];
	return true;
}

bool UAgentTraversalLibrary::FindGrapplePoint(const UObject* WorldContextObject, const UAgentGameplayData* Data,
	FVector Location, float MaxDistance, FVector VisibleFrom, FAgentGrapplePoint& Out)
{
	using namespace AgentTraversal;
	if (Data == nullptr || !(MaxDistance >= 0.0f))
	{
		return false;
	}
	const UWorld* World = WorldContextObject != nullptr && GEngine != nullptr
		? GEngine->GetWorldFromContextObject(WorldContextObject, EGetWorldErrorMode::ReturnNull)
		: nullptr;
	// The looker: the world context if an actor, else the actor it belongs to (an ability's or a component's).
	const AActor* Looker = Cast<AActor>(WorldContextObject);
	if (Looker == nullptr && WorldContextObject != nullptr)
	{
		Looker = WorldContextObject->GetTypedOuter<AActor>();
	}
	const auto Seen = [World, Looker, &VisibleFrom](const FAgentGrapplePoint& Point)
	{
		if (World == nullptr)
		{
			return true;
		}
		FHitResult Hit;
		FCollisionQueryParams Params(SCENE_QUERY_STAT(AgentGrappleSight), /*bTraceComplex=*/true);
		Params.AddIgnoredActor(Looker);  // its own body hides nothing from its eyes
		if (!World->LineTraceSingleByChannel(Hit, VisibleFrom, Point.Position, ECC_Visibility, Params))
		{
			return true;
		}
		return Hit.Distance >= FVector::Dist(VisibleFrom, Point.Position) - VISIBILITY_SLACK;
	};
	const int32 Found = Nearest(Data->GrapplePoints, Location, MaxDistance,
		[](const FAgentGrapplePoint& Point, const FVector& At) { return FVector::Dist(At, Point.Position); }, Seen);
	if (Found == INDEX_NONE)
	{
		return false;
	}
	Out = Data->GrapplePoints[Found];
	return true;
}
