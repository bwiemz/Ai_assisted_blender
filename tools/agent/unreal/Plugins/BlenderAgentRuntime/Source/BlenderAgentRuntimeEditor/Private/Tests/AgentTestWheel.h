// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "AgentVehicleData.h"
#include "ChaosWheeledVehicleMovementComponent.h"

#include "AgentTestWheel.generated.h"

/** A game's front wheel, as BlenderAgent.Vehicle.Apply sees one: a UAgentVehicleWheel subclass that steers, on the
 * front axle (which an all-wheel drive powers). */
UCLASS(NotBlueprintable, Transient, HideDropdown)
class UAgentTestFrontWheel : public UAgentVehicleWheel
{
	GENERATED_BODY()

public:
	UAgentTestFrontWheel()
	{
		bAffectedBySteering = true;
		AxleType = EAxleType::Front;
	}
};

/** A Chaos vehicle whose simulated wheels BlenderAgent.Vehicle.Apply reads (Chaos keeps its simulation protected). */
UCLASS(NotBlueprintable, Transient, HideDropdown)
class UAgentTestVehicleMovement : public UChaosWheeledVehicleMovementComponent
{
	GENERATED_BODY()

public:
	/** The wheel Chaos simulates at Index; null before Chaos made the vehicle (in a game world's physics), or past
	 * its wheels. */
	const Chaos::FSimpleWheelSim* SimulatedWheel(int32 Index) const
	{
		if (!VehicleSimulationPT.IsValid() || !VehicleSimulationPT->PVehicle.IsValid()
			|| !VehicleSimulationPT->PVehicle->Wheels.IsValidIndex(Index))
		{
			return nullptr;
		}
		return &VehicleSimulationPT->PVehicle->Wheels[Index];
	}
};
