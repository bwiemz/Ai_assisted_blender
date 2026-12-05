// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include "AgentMontageLibrary.generated.h"

class UAnimMontage;
class UAnimSequenceBase;

/** Montages for BlenderAgent's combos (AGENT_COMBO files): the engine's Python can make a montage
 * (AnimMontageFactory) but cannot give it sections, which this lays out. */
UCLASS()
class BLENDERAGENTRUNTIMEEDITOR_API UAgentMontageLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Make Montage's first slot track play Sequences one after another, with a section named Names[i] where
	 * Sequences[i] starts. No section leads on to another (gameplay jumps between them in their cancel windows),
	 * and the montage's length is theirs. Its other slot tracks are left as they are.
	 *
	 * Returns false, with a warning and Montage as it was, for a null montage or sequence, no sequences, a
	 * sequence that cannot be a montage's segment (a montage), one of a skeleton the montage's cannot play, or
	 * names that are not one per sequence, unique and not None. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Montage")
	static bool SetSections(UAnimMontage* Montage, const TArray<UAnimSequenceBase*>& Sequences,
		const TArray<FName>& Names);
};
