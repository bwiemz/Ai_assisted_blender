// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Factories/Factory.h"

#include "AgentSpringDataFactory.generated.h"

/** Imports BlenderAgent's <name>.springs.json (the AGENT_UE format) as a UAgentSpringData. Other JSON files are left
 * to the engine's own factories. */
UCLASS()
class BLENDERAGENTRUNTIMEEDITOR_API UAgentSpringDataFactory : public UFactory
{
	GENERATED_BODY()

public:
	UAgentSpringDataFactory();

	// UFactory interface
	virtual bool FactoryCanImport(const FString& Filename) override;
	virtual UObject* FactoryCreateText(UClass* InClass, UObject* InParent, FName InName, EObjectFlags Flags,
		UObject* Context, const TCHAR* Type, const TCHAR*& Buffer, const TCHAR* BufferEnd, FFeedbackContext* Warn) override;
};
