// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "AgentTraversalAbility.h"

#include "AgentTestAbility.generated.h"

/** A game's ledge grab as BlenderAgent.Abilities.Target sees one: a Blueprint subclass with an ActivateAbility event
 * (one that does nothing, so the ability stays active until cancelled). */
UCLASS(NotBlueprintable, Transient, HideDropdown)
class UAgentTestScriptedLedgeGrab : public UAgentAbility_LedgeGrab
{
	GENERATED_BODY()

public:
	UAgentTestScriptedLedgeGrab()
	{
		bHasBlueprintActivate = true;
	}
};
