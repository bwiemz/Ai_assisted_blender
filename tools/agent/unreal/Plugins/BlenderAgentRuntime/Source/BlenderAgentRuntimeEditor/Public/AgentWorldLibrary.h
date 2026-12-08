// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include "AgentWorldLibrary.generated.h"

class UHLODLayer;
class UWorld;

/** World Partition levels for BlenderAgent's worlds (tools/agent/unreal/world.py). Unreal 5.9's Python makes the
 * level, its landscape, its HLOD layers and its actors, but cannot reach the runtime hash's HLOD setups (plain
 * structs, not exposed to scripts). In a level using the runtime hash set (as the Open World template does), an
 * HLOD layer in no setup builds its HLOD actors into the main grid, where they stream in with the actors they
 * stand for; this puts layers in a setup. */
UCLASS()
class BLENDERAGENTRUNTIMEEDITOR_API UAgentWorldLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Put Layers in the first spatially loaded HLOD setup of World's first runtime partition (its main grid),
	 * beside the layers it holds already; with none, an HLOD setup "HLOD0" is added first. A layer in another
	 * setup of the partition moves to this one. Returns a JSON object: "ok", "errors" (strings), "partition" and
	 * "setup" (the names used). A null world or layer, a world without World Partition, or one whose runtime hash
	 * is not the hash set (UWorldPartitionRuntimeHashSet) changes nothing. One editor undo takes it back, the setup it
	 * added too; the world is marked dirty, not saved. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|World")
	static FString SetHLODLayers(UWorld* World, const TArray<UHLODLayer*>& Layers);

	/** World's HLOD setups as JSON: "ok", "errors", "hash" (the runtime hash's class) and "partitions" (each
	 * "name" and "setups": each "name" and "layers", the layers' object paths, in hierarchy order; the
	 * non-spatially loaded setup, when there is one, is last and named None). */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|World")
	static FString ReadHLODSetups(UWorld* World);
};
