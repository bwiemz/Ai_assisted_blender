// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include "AgentPCGLibrary.generated.h"

class UPCGComponent;

/** PCG generation for BlenderAgent's graphs (tools/agent/unreal/pcg_ue.py). Unreal 5.9's Python builds a PCG graph,
 * its nodes and edges, and the volume holding it, but cannot start a component's generation: UPCGComponent's
 * Generate and GenerateLocal are Blueprint-callable but ScriptNoExport, and IsGenerating is not exposed. */
UCLASS()
class BLENDERAGENTRUNTIMEEDITOR_API UAgentPCGLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Start generating Component's graph here (UPCGComponent::GenerateLocal). Generation finishes on later ticks:
	 * wait until IsGenerating is false. False, and nothing started, for a null component or one with no graph. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|PCG")
	static bool Generate(UPCGComponent* Component, bool bForce = true);

	/** Whether Component is generating (false for a null component). */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|PCG")
	static bool IsGenerating(const UPCGComponent* Component);
};
