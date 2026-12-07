// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Factories/Factory.h"

#include "AgentDataFactories.generated.h"

/** Imports a .json file whose "format" is AGENT_GAMEPLAY (agent.gameplay.export_gameplay, for UE5) as a
 * UAgentGameplayData. Other JSON files are left to the engine's own factories. */
UCLASS()
class BLENDERAGENTRUNTIMEEDITOR_API UAgentGameplayDataFactory : public UFactory
{
	GENERATED_BODY()

public:
	UAgentGameplayDataFactory();

	// UFactory interface
	virtual bool FactoryCanImport(const FString& Filename) override;
	virtual UObject* FactoryCreateText(UClass* InClass, UObject* InParent, FName InName, EObjectFlags Flags,
		UObject* Context, const TCHAR* Type, const TCHAR*& Buffer, const TCHAR* BufferEnd, FFeedbackContext* Warn) override;
};

/** Imports a .json file whose "format" is AGENT_VEHICLE (agent.vehicle.export_vehicle, for UE5) as a
 * UAgentVehicleData. Other JSON files are left to the engine's own factories. */
UCLASS()
class BLENDERAGENTRUNTIMEEDITOR_API UAgentVehicleDataFactory : public UFactory
{
	GENERATED_BODY()

public:
	UAgentVehicleDataFactory();

	// UFactory interface
	virtual bool FactoryCanImport(const FString& Filename) override;
	virtual UObject* FactoryCreateText(UClass* InClass, UObject* InParent, FName InName, EObjectFlags Flags,
		UObject* Context, const TCHAR* Type, const TCHAR*& Buffer, const TCHAR* BufferEnd, FFeedbackContext* Warn) override;
};
