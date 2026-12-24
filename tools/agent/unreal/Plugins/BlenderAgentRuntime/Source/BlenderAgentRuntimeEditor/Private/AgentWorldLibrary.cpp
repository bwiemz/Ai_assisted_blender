// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentWorldLibrary.h"

#include "Dom/JsonObject.h"
#include "Dom/JsonValue.h"
#include "Engine/World.h"
#include "ScopedTransaction.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"
#include "WorldPartition/HLOD/HLODLayer.h"
#include "WorldPartition/RuntimeHashSet/WorldPartitionRuntimeHashSet.h"
#include "WorldPartition/WorldPartition.h"

DEFINE_LOG_CATEGORY_STATIC(LogAgentWorld, Log, All);

namespace AgentWorldJson
{
/** The setup "SetHLODLayers" adds to a partition that has none. */
const TCHAR* const FirstSetup = TEXT("HLOD0");

FString JsonText(const TSharedRef<FJsonObject>& Object)
{
	FString Text;
	const TSharedRef<TJsonWriter<>> Writer = TJsonWriterFactory<>::Create(&Text);
	FJsonSerializer::Serialize(Object, Writer);
	return Text;
}

FString Result(const TSharedRef<FJsonObject>& Object, const TArray<FString>& Errors)
{
	TArray<TSharedPtr<FJsonValue>> Values;
	for (const FString& Error : Errors)
	{
		UE_LOG(LogAgentWorld, Warning, TEXT("%s"), *Error);
		Values.Add(MakeShared<FJsonValueString>(Error));
	}
	Object->SetBoolField(TEXT("ok"), Errors.IsEmpty());
	Object->SetArrayField(TEXT("errors"), Values);
	return JsonText(Object);
}

/** World's runtime hash set, or null with the reason in Errors. */
UWorldPartitionRuntimeHashSet* HashSet(UWorld* World, TArray<FString>& Errors)
{
	if (World == nullptr)
	{
		Errors.Add(TEXT("no world"));
		return nullptr;
	}
	UWorldPartition* Partition = World->GetWorldPartition();
	if (Partition == nullptr)
	{
		Errors.Add(FString::Printf(TEXT("%s has no World Partition"), *World->GetName()));
		return nullptr;
	}
	UWorldPartitionRuntimeHashSet* Hash = Cast<UWorldPartitionRuntimeHashSet>(Partition->RuntimeHash);
	if (Hash == nullptr)
	{
		Errors.Add(FString::Printf(TEXT("%s's World Partition runtime hash is %s, not the runtime hash set"), *World->GetName(),
			Partition->RuntimeHash ? *Partition->RuntimeHash->GetClass()->GetName() : TEXT("none")));
	}
	return Hash;
}
} // namespace AgentWorldJson

FString UAgentWorldLibrary::SetHLODLayers(UWorld* World, const TArray<UHLODLayer*>& Layers)
{
	const TSharedRef<FJsonObject> Out = MakeShared<FJsonObject>();
	TArray<FString> Errors;
	UWorldPartitionRuntimeHashSet* Hash = AgentWorldJson::HashSet(World, Errors);
	for (int32 Index = 0; Index < Layers.Num(); ++Index)
	{
		if (Layers[Index] == nullptr)
		{
			Errors.Add(FString::Printf(TEXT("layer %d is missing"), Index));
		}
	}
	if (Hash == nullptr || !Errors.IsEmpty())
	{
		return AgentWorldJson::Result(Out, Errors);
	}
	const FName PartitionName = Hash->GetDefaultGrid();  // the first runtime partition's name
	if (PartitionName.IsNone())
	{
		Errors.Add(FString::Printf(TEXT("%s's runtime hash set has no runtime partition"), *World->GetName()));
		return AgentWorldJson::Result(Out, Errors);
	}
	// The non-spatially loaded setup is named None and comes last: the first other one is the first spatially loaded.
	FName SetupName = NAME_None;
	for (const FName Name : Hash->GetHLODSetupNames(PartitionName))
	{
		if (!Name.IsNone())
		{
			SetupName = Name;
			break;
		}
	}
	// Refused before the transaction below, whose Modify would dirty the level: a refusal leaves it as it was.
	const bool bAdd = SetupName.IsNone();
	if (bAdd)
	{
		FText Reason;
		if (!Hash->CanAddHLODSetup(PartitionName, AgentWorldJson::FirstSetup, Reason))
		{
			Errors.Add(FString::Printf(TEXT("partition %s has no spatially loaded HLOD setup, and none could be added: %s"),
				*PartitionName.ToString(), *Reason.ToString()));
			return AgentWorldJson::Result(Out, Errors);
		}
		SetupName = AgentWorldJson::FirstSetup;
	}
	// One undo step: the engine makes each of its edits (adding a setup, setting its layers) a transaction of its own,
	// which nests in this one. AddHLODSetup asks CanAddHLODSetup again and SetHLODSetupLayers refuses only a setup
	// that is not there, so neither refuses here; were one to, this undo step would take back what came before it.
	const FScopedTransaction Transaction(NSLOCTEXT("AgentWorldLibrary", "SetHLODLayers", "Set HLOD Layers"));
	Hash->Modify();
	if (bAdd && !Hash->AddHLODSetup(PartitionName, SetupName))
	{
		Errors.Add(FString::Printf(TEXT("partition %s has no spatially loaded HLOD setup, and %s could not be added"),
			*PartitionName.ToString(), *SetupName.ToString()));
		return AgentWorldJson::Result(Out, Errors);
	}
	TArray<const UHLODLayer*> Wanted = Hash->GetHLODSetupLayers(PartitionName, SetupName);
	for (const UHLODLayer* Layer : Layers)
	{
		Wanted.AddUnique(Layer);
	}
	if (!Hash->SetHLODSetupLayers(PartitionName, SetupName, Wanted))
	{
		Errors.Add(FString::Printf(TEXT("the layers could not be set on HLOD setup %s of partition %s"), *SetupName.ToString(),
			*PartitionName.ToString()));
		return AgentWorldJson::Result(Out, Errors);
	}
	Hash->MarkPackageDirty();
	Out->SetStringField(TEXT("partition"), PartitionName.ToString());
	Out->SetStringField(TEXT("setup"), SetupName.ToString());
	return AgentWorldJson::Result(Out, Errors);
}

FString UAgentWorldLibrary::ReadHLODSetups(UWorld* World)
{
	const TSharedRef<FJsonObject> Out = MakeShared<FJsonObject>();
	TArray<FString> Errors;
	UWorldPartitionRuntimeHashSet* Hash = AgentWorldJson::HashSet(World, Errors);
	if (Hash == nullptr)
	{
		return AgentWorldJson::Result(Out, Errors);
	}
	Out->SetStringField(TEXT("hash"), Hash->GetClass()->GetName());
	// The partitions' names come in order from ForEachHLODLayer; a partition with no setup is named by the default grid.
	TArray<FName> PartitionNames;
	if (!Hash->GetDefaultGrid().IsNone())
	{
		PartitionNames.Add(Hash->GetDefaultGrid());
	}
	Hash->ForEachHLODLayer([&PartitionNames](FName Partition, FName Setup, int32 Index)
	{
		PartitionNames.AddUnique(Partition);
		return true;
	});
	TArray<TSharedPtr<FJsonValue>> Partitions;
	for (const FName PartitionName : PartitionNames)
	{
		TArray<TSharedPtr<FJsonValue>> Setups;
		for (const FName SetupName : Hash->GetHLODSetupNames(PartitionName))
		{
			TArray<TSharedPtr<FJsonValue>> Layers;
			for (const UHLODLayer* Layer : Hash->GetHLODSetupLayers(PartitionName, SetupName))
			{
				if (Layer != nullptr)
				{
					Layers.Add(MakeShared<FJsonValueString>(Layer->GetPathName()));
				}
			}
			const TSharedRef<FJsonObject> Setup = MakeShared<FJsonObject>();
			Setup->SetStringField(TEXT("name"), SetupName.ToString());
			Setup->SetArrayField(TEXT("layers"), Layers);
			Setups.Add(MakeShared<FJsonValueObject>(Setup));
		}
		const TSharedRef<FJsonObject> Partition = MakeShared<FJsonObject>();
		Partition->SetStringField(TEXT("name"), PartitionName.ToString());
		Partition->SetArrayField(TEXT("setups"), Setups);
		Partitions.Add(MakeShared<FJsonValueObject>(Partition));
	}
	Out->SetArrayField(TEXT("partitions"), Partitions);
	return AgentWorldJson::Result(Out, Errors);
}
