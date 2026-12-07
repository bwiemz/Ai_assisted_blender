// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include "AgentClothLibrary.generated.h"

class USkeletalMesh;

/** Chaos cloth on a skeletal mesh's sections from BlenderAgent's cloth masks (5.9's Python can neither make a
 * clothing asset from a section, nor paint its masks, nor bind it: UClothingAssetFactory and
 * FSkeletalMeshClothingSystemUtilities are C++ only). */
UCLASS()
class BLENDERAGENTRUNTIMEEDITOR_API UAgentClothLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/**
	 * One clothing asset (UClothingAssetCommon, simulated by Chaos) on each section of Mesh's LOD Lod whose
	 * material slot is named Material, as the skeletal mesh editor's "Create Clothing Data from Section" and
	 * "Apply Clothing Data" make one, from one entry of the ``<name>.cloth.json`` BlenderAgent's export writes.
	 *
	 * - Points are the slot's vertices in Mesh's component space at rest, in centimetres; MaxDistance and
	 *   Backstop hold each one's values, in centimetres. Each simulated vertex takes the values of the point
	 *   nearest it: its max distance (0 pins it to the skinned mesh), and a backstop sphere of radius Backstop
	 *   at distance 0 (the vertex stays out of a sphere that radius behind it).
	 * - Preset is skirt, coat or scarf: the Chaos cloth config's edge stiffness, bending stiffness, damping and
	 *   gravity scale (1.0, 0.5, 0.01, 1.0; 1.0, 0.8, 0.03, 1.0; 0.9, 0.2, 0.005, 0.7).
	 * - Its collisions come from Mesh's physics asset, when it has one.
	 * - Clothing already on such a section is replaced.
	 *
	 * Nothing changes, and false is returned with a warning (LogAgentCloth), for: a mesh that is None or has no
	 * imported model; a LOD it does not have; no section of that LOD using the slot; Points, MaxDistance and
	 * Backstop empty or of different lengths; a point or value that is not finite, or a value below 0; an
	 * unknown preset; a section vertex with no point within 0.5 cm (the points are not that slot's at rest); or
	 * a section triangle too small for Unreal's cloth (its area under 5e-5 cm squared). Returns true when every
	 * such section has its clothing bound.
	 */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Cloth")
	static bool CreateClothFromMask(USkeletalMesh* Mesh, int32 Lod, FName Material, const TArray<FVector>& Points,
		const TArray<float>& MaxDistance, const TArray<float>& Backstop, const FString& Preset);
};
