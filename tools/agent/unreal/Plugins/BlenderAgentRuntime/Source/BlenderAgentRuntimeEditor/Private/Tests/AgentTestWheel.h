// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "AgentVehicleData.h"

#include "AgentTestWheel.generated.h"

/** A game's front wheel, as BlenderAgent.Vehicle.Apply sees one: a UAgentVehicleWheel subclass that steers. */
UCLASS(NotBlueprintable, Transient, HideDropdown)
class UAgentTestFrontWheel : public UAgentVehicleWheel
{
	GENERATED_BODY()

public:
	UAgentTestFrontWheel()
	{
		bAffectedBySteering = true;
	}
};
