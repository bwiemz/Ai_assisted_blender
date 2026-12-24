// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentSpringDataFactory.h"

#include "AgentSpringData.h"
#include "Editor.h"
#include "Misc/FeedbackContext.h"
#include "Subsystems/ImportSubsystem.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(AgentSpringDataFactory)

namespace AgentSpringImport
{
const TCHAR* Suffix = TEXT(".springs.json");

UImportSubsystem* Imports()
{
	return GEditor != nullptr ? GEditor->GetEditorSubsystem<UImportSubsystem>() : nullptr;
}
} // namespace AgentSpringImport

UAgentSpringDataFactory::UAgentSpringDataFactory()
{
	bCreateNew = false;
	bEditorImport = true;
	bText = true;
	SupportedClass = UAgentSpringData::StaticClass();
	Formats.Add(TEXT("json;BlenderAgent springs (<name>.springs.json)"));
	// Ahead of the engine's JSON factories, which take what this one does not (FactoryCanImport).
	ImportPriority = DefaultImportPriority + 1;
}

bool UAgentSpringDataFactory::FactoryCanImport(const FString& Filename)
{
	return Filename.EndsWith(AgentSpringImport::Suffix, ESearchCase::IgnoreCase);
}

UObject* UAgentSpringDataFactory::FactoryCreateText(UClass* InClass, UObject* InParent, FName InName,
	EObjectFlags Flags, UObject* Context, const TCHAR* Type, const TCHAR*& Buffer, const TCHAR* BufferEnd,
	FFeedbackContext* Warn)
{
	UImportSubsystem* Imports = AgentSpringImport::Imports();
	if (Imports != nullptr)
	{
		Imports->BroadcastAssetPreImport(this, InClass, InParent, InName, Type);
	}
	const FString Text(FStringView(Buffer, UE_PTRDIFF_TO_INT32(BufferEnd - Buffer)));
	TArray<FAgentSpringChain> Springs;
	TArray<FAgentSpringCollider> Colliders;
	FString Error;
	UAgentSpringData* Asset = nullptr;
	if (UAgentSpringData::ParseJson(Text, Springs, Colliders, Error))
	{
		Asset = NewObject<UAgentSpringData>(InParent, InClass, InName, Flags);
		Asset->Springs = MoveTemp(Springs);
		Asset->Colliders = MoveTemp(Colliders);
	}
	else if (Warn != nullptr)
	{
		Warn->Logf(ELogVerbosity::Error, TEXT("%s is not BlenderAgent springs: %s"), *CurrentFilename, *Error);
	}
	if (Imports != nullptr)
	{
		Imports->BroadcastAssetPostImport(this, Asset);
	}
	return Asset;
}
