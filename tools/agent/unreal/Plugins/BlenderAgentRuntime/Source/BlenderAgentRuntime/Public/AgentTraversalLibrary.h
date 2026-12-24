// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "AgentGameplayData.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include "AgentTraversalLibrary.generated.h"

/** Queries over a level's gameplay markers (UAgentGameplayData) for traversal code: the nearest ledge, vault or
 * grapple point to a character. Distances are in centimetres; a tie goes to the marker first in the file. */
UCLASS()
class BLENDERAGENTRUNTIME_API UAgentTraversalLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** The ledge nearest Location (by the nearest point of its edge) within MaxDistance, into Out. False, Out
	 * unchanged, when there is none, Data is null or MaxDistance is negative. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Traversal")
	static bool FindNearestLedge(const UAgentGameplayData* Data, FVector Location, float MaxDistance, FAgentLedge& Out);

	/** The vault nearest Location (by the nearest point of its top edge) within MaxDistance, into Out; as
	 * FindNearestLedge otherwise. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Traversal")
	static bool FindVault(const UAgentGameplayData* Data, FVector Location, float MaxDistance, FAgentVault& Out);

	/**
	 * The grapple point nearest Location within MaxDistance that can be seen from VisibleFrom (a character's eyes):
	 * in WorldContextObject's world, a line trace on the Visibility channel from VisibleFrom toward it hits nothing
	 * closer than VISIBILITY_SLACK cm short of it (the surface it is on is allowed). The trace ignores the looker:
	 * WorldContextObject if it is an actor, else the actor it belongs to (so a character's own body hides nothing from
	 * its eyes). Without a world every point can be seen. As FindNearestLedge otherwise.
	 */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Traversal", meta = (WorldContext = "WorldContextObject"))
	static bool FindGrapplePoint(const UObject* WorldContextObject, const UAgentGameplayData* Data, FVector Location,
		float MaxDistance, FVector VisibleFrom, FAgentGrapplePoint& Out);

	/** Location's distance to the segment from Start to End, centimetres (to Start when the two meet): how
	 * FindNearestLedge and FindVault measure a ledge or vault. */
	UFUNCTION(BlueprintPure, Category = "BlenderAgent|Traversal")
	static double SegmentDistance(FVector Location, FVector Start, FVector End);

	/** How far short of a grapple point (cm) a hit still lets FindGrapplePoint see it. */
	static constexpr double VISIBILITY_SLACK = 10.0;
};
