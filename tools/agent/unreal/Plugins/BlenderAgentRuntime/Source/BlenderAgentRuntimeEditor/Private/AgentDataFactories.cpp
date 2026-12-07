// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentDataFactories.h"

#include "AgentGameplayData.h"
#include "AgentVehicleData.h"
#include "Dom/JsonObject.h"
#include "Editor.h"
#include "Misc/FeedbackContext.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Subsystems/ImportSubsystem.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(AgentDataFactories)

namespace AgentDataImport
{
/** Whether Filename is a .json file holding a JSON object whose "format" is Format. */
static bool HasFormat(const FString& Filename, const TCHAR* Format)
{
	FString Text;
	if (!FPaths::GetExtension(Filename).Equals(TEXT("json"), ESearchCase::IgnoreCase)
		|| !FFileHelper::LoadFileToString(Text, *Filename))
	{
		return false;
	}
	TSharedPtr<FJsonObject> Root;
	FString Found;
	return FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) && Root.IsValid()
		&& Root->TryGetStringField(TEXT("format"), Found) && Found == Format;
}

/** Make an asset of Class (a T) from Buffer's JSON with T::ParseJson then Fill, as UFactory::FactoryCreateText does,
 * telling the import subsystem before and after; on bad JSON, null, the error given to Warn. */
template <typename T, typename C, typename F>
static UObject* Create(UFactory* Factory, UClass* InClass, UObject* InParent, FName InName, EObjectFlags Flags,
	const TCHAR* Type, const TCHAR* Buffer, const TCHAR* BufferEnd, FFeedbackContext* Warn, F Fill)
{
	UImportSubsystem* Imports = GEditor != nullptr ? GEditor->GetEditorSubsystem<UImportSubsystem>() : nullptr;
	if (Imports != nullptr)
	{
		Imports->BroadcastAssetPreImport(Factory, InClass, InParent, InName, Type);
	}
	const FString Text(FStringView(Buffer, UE_PTRDIFF_TO_INT32(BufferEnd - Buffer)));
	C Contents;
	FString Error;
	T* Asset = nullptr;
	if (T::ParseJson(Text, Contents, Error))
	{
		Asset = NewObject<T>(InParent, InClass, InName, Flags);
		Fill(Asset, MoveTemp(Contents));
	}
	else if (Warn != nullptr)
	{
		Warn->Logf(ELogVerbosity::Error, TEXT("%s: %s"), *InName.ToString(), *Error);
	}
	if (Imports != nullptr)
	{
		Imports->BroadcastAssetPostImport(Factory, Asset);
	}
	return Asset;
}
} // namespace AgentDataImport

UAgentGameplayDataFactory::UAgentGameplayDataFactory()
{
	bCreateNew = false;
	bEditorImport = true;
	bText = true;
	SupportedClass = UAgentGameplayData::StaticClass();
	Formats.Add(TEXT("json;BlenderAgent gameplay markers (AGENT_GAMEPLAY)"));
	// Ahead of the engine's JSON factories, which take what this one does not (FactoryCanImport).
	ImportPriority = DefaultImportPriority + 1;
}

bool UAgentGameplayDataFactory::FactoryCanImport(const FString& Filename)
{
	return AgentDataImport::HasFormat(Filename, TEXT("AGENT_GAMEPLAY"));
}

UObject* UAgentGameplayDataFactory::FactoryCreateText(UClass* InClass, UObject* InParent, FName InName,
	EObjectFlags Flags, UObject* Context, const TCHAR* Type, const TCHAR*& Buffer, const TCHAR* BufferEnd,
	FFeedbackContext* Warn)
{
	return AgentDataImport::Create<UAgentGameplayData, FAgentGameplayContents>(this, InClass, InParent, InName, Flags,
		Type, Buffer, BufferEnd, Warn, [](UAgentGameplayData* Asset, FAgentGameplayContents&& Read)
		{
			Asset->Ledges = MoveTemp(Read.Ledges);
			Asset->Vaults = MoveTemp(Read.Vaults);
			Asset->GrapplePoints = MoveTemp(Read.GrapplePoints);
			Asset->Climbable = MoveTemp(Read.Climbable);
			Asset->Tagged = MoveTemp(Read.Tagged);
		});
}

UAgentVehicleDataFactory::UAgentVehicleDataFactory()
{
	bCreateNew = false;
	bEditorImport = true;
	bText = true;
	SupportedClass = UAgentVehicleData::StaticClass();
	Formats.Add(TEXT("json;BlenderAgent vehicle (AGENT_VEHICLE)"));
	ImportPriority = DefaultImportPriority + 1;
}

bool UAgentVehicleDataFactory::FactoryCanImport(const FString& Filename)
{
	return AgentDataImport::HasFormat(Filename, TEXT("AGENT_VEHICLE"));
}

UObject* UAgentVehicleDataFactory::FactoryCreateText(UClass* InClass, UObject* InParent, FName InName,
	EObjectFlags Flags, UObject* Context, const TCHAR* Type, const TCHAR*& Buffer, const TCHAR* BufferEnd,
	FFeedbackContext* Warn)
{
	return AgentDataImport::Create<UAgentVehicleData, FAgentVehicleContents>(this, InClass, InParent, InName, Flags,
		Type, Buffer, BufferEnd, Warn, [](UAgentVehicleData* Asset, FAgentVehicleContents&& Read)
		{
			Asset->Armature = MoveTemp(Read.Armature);
			Asset->Forward = Read.Forward;
			Asset->Wheels = MoveTemp(Read.Wheels);
			Asset->Wheelbase = Read.Wheelbase;
			Asset->TrackFront = Read.TrackFront;
			Asset->TrackRear = Read.TrackRear;
			Asset->Mass = Read.Mass;
			Asset->CenterOfMass = Read.CenterOfMass;
		});
}
