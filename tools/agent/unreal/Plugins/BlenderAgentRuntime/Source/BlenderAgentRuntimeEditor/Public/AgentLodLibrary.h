// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include "AgentLodLibrary.generated.h"

class USkeletalMesh;

/** What a BlenderAgent export's import script needs to set on a mesh's LOD levels and the engine's Python
 * cannot: Unreal 5.9 exposes neither a skeletal mesh's LOD info nor its screen sizes. */
UCLASS()
class BLENDERAGENTRUNTIMEEDITOR_API UAgentLodLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Give Mesh's LOD levels ScreenSizes, level 0 first, each as the default for every platform (overrides
	 * per platform are dropped). False, with a warning and Mesh as it was, for None, a count other than the
	 * mesh's LOD count, or a size that is not a finite number above 0. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|LOD")
	static bool SetScreenSizes(USkeletalMesh* Mesh, const TArray<float>& ScreenSizes);
};
