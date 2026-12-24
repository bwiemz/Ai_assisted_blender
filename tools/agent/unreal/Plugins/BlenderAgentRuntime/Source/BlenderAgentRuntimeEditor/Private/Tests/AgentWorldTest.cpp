// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentWorldLibrary.h"
#include "Dom/JsonObject.h"
#include "Engine/World.h"
#include "Editor.h"
#include "Editor/Transactor.h"
#include "Misc/AutomationTest.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "UObject/Package.h"
#include "UObject/UnrealType.h"
#include "WorldPartition/HLOD/HLODLayer.h"
#include "WorldPartition/RuntimeHashSet/RuntimePartition.h"
#include "WorldPartition/RuntimeHashSet/WorldPartitionRuntimeHashSet.h"
#include "WorldPartition/WorldPartition.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace AgentWorldTestJson
{
TSharedPtr<FJsonObject> Parse(const FString& Text)
{
	TSharedPtr<FJsonObject> Object;
	TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Text);
	FJsonSerializer::Deserialize(Reader, Object);
	return Object;
}

bool Ok(const FString& Result)
{
	const TSharedPtr<FJsonObject> Object = Parse(Result);
	bool bOk = false;
	return Object.IsValid() && Object->TryGetBoolField(TEXT("ok"), bOk) && bOk;
}

/** Each setup's layers (object paths), by "<partition>/<setup>", as ReadHLODSetups reads them back. */
TMap<FString, TArray<FString>> Setups(const FString& Text)
{
	TMap<FString, TArray<FString>> Out;
	const TSharedPtr<FJsonObject> Read = Parse(Text);
	const TArray<TSharedPtr<FJsonValue>>* Partitions = nullptr;
	if (!Read.IsValid() || !Read->TryGetArrayField(TEXT("partitions"), Partitions))
	{
		return Out;
	}
	for (const TSharedPtr<FJsonValue>& Partition : *Partitions)
	{
		const TSharedPtr<FJsonObject> Object = Partition->AsObject();
		for (const TSharedPtr<FJsonValue>& Setup : Object->GetArrayField(TEXT("setups")))
		{
			const TSharedPtr<FJsonObject> Each = Setup->AsObject();
			TArray<FString>& Layers = Out.Add(Object->GetStringField(TEXT("name")) + TEXT("/") + Each->GetStringField(TEXT("name")));
			for (const TSharedPtr<FJsonValue>& Layer : Each->GetArrayField(TEXT("layers")))
			{
				Layers.Add(Layer->AsString());
			}
		}
	}
	return Out;
}

bool Same(const TMap<FString, TArray<FString>>& A, const TMap<FString, TArray<FString>>& B)
{
	if (A.Num() != B.Num())
	{
		return false;
	}
	for (const TPair<FString, TArray<FString>>& Setup : A)
	{
		const TArray<FString>* Other = B.Find(Setup.Key);
		if (Other == nullptr || *Other != Setup.Value)
		{
			return false;
		}
	}
	return true;
}

int32 Count(const TMap<FString, TArray<FString>>& Found, const UHLODLayer* Layer)
{
	int32 Total = 0;
	for (const TPair<FString, TArray<FString>>& Setup : Found)
	{
		Total += Setup.Value.FilterByPredicate([Layer](const FString& Path) { return Path == Layer->GetPathName(); }).Num();
	}
	return Total;
}
} // namespace AgentWorldTestJson

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentWorldHLODSetupTest, "BlenderAgent.World.HLODSetup",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentWorldHLODSetupTest::RunTest(const FString& Parameters)
{
	UHLODLayer* Instanced = NewObject<UHLODLayer>(GetTransientPackage(), TEXT("HL_AgentTestInstanced"), RF_Transient);
	UHLODLayer* Merged = NewObject<UHLODLayer>(GetTransientPackage(), TEXT("HL_AgentTestMerged"), RF_Transient);
	Instanced->SetLayerType(EHLODLayerType::Instancing);
	Merged->SetLayerType(EHLODLayerType::MeshMerge);

	const FString NoWorld = UAgentWorldLibrary::SetHLODLayers(nullptr, {Instanced});
	TestFalse(FString::Printf(TEXT("no world: refused: %s"), *NoWorld), AgentWorldTestJson::Ok(NoWorld));

	UWorld* World = UWorld::CreateWorld(EWorldType::Editor, /*bInformEngineOfWorld=*/false, TEXT("AgentWorldHLODSetup"));
	ON_SCOPE_EXIT
	{
		World->DestroyWorld(/*bInformEngineOfWorld=*/false);
	};
	const FString Unpartitioned = UAgentWorldLibrary::SetHLODLayers(World, {Instanced});
	TestFalse(FString::Printf(TEXT("a world without World Partition: refused: %s"), *Unpartitioned), AgentWorldTestJson::Ok(Unpartitioned));
	TestTrue(TEXT("... saying so"), Unpartitioned.Contains(TEXT("World Partition")));

	UWorldPartition::CreateOrRepairWorldPartition(World->GetWorldSettings(), nullptr, UWorldPartitionRuntimeHashSet::StaticClass());
	const TMap<FString, TArray<FString>> Before = AgentWorldTestJson::Setups(UAgentWorldLibrary::ReadHLODSetups(World));
	TestTrue(TEXT("a new partitioned world reads back a setup"), Before.Num() > 0);

	const FString Set = UAgentWorldLibrary::SetHLODLayers(World, {Instanced, Merged});
	TestTrue(FString::Printf(TEXT("two layers set: %s"), *Set), AgentWorldTestJson::Ok(Set));
	TMap<FString, TArray<FString>> After = AgentWorldTestJson::Setups(UAgentWorldLibrary::ReadHLODSetups(World));
	TestEqual(TEXT("the instancing layer is in one setup"), AgentWorldTestJson::Count(After, Instanced), 1);
	TestEqual(TEXT("the merged layer is in one setup"), AgentWorldTestJson::Count(After, Merged), 1);
	const TSharedPtr<FJsonObject> Result = AgentWorldTestJson::Parse(Set);
	const FString Where = Result.IsValid() ? Result->GetStringField(TEXT("partition")) + TEXT("/") + Result->GetStringField(TEXT("setup")) : FString();
	TestTrue(FString::Printf(TEXT("both in the setup it names (%s)"), *Where), After.Contains(Where)
		&& After[Where].Contains(Instanced->GetPathName()) && After[Where].Contains(Merged->GetPathName()));
	// The setup keeps the layers it had.
	for (const FString& Kept : Before.FindRef(Where))
	{
		TestTrue(FString::Printf(TEXT("the setup keeps %s"), *Kept), After[Where].Contains(Kept));
	}

	// Set again: still once each.
	TestTrue(TEXT("set again"), AgentWorldTestJson::Ok(UAgentWorldLibrary::SetHLODLayers(World, {Instanced, Merged})));
	After = AgentWorldTestJson::Setups(UAgentWorldLibrary::ReadHLODSetups(World));
	TestEqual(TEXT("still one instancing layer"), AgentWorldTestJson::Count(After, Instanced), 1);
	TestEqual(TEXT("still one merged layer"), AgentWorldTestJson::Count(After, Merged), 1);

	// A missing layer: refused, nothing changed.
	const FString Missing = UAgentWorldLibrary::SetHLODLayers(World, {Instanced, nullptr});
	TestFalse(FString::Printf(TEXT("a missing layer: refused: %s"), *Missing), AgentWorldTestJson::Ok(Missing));
	TestTrue(TEXT("... the setups unchanged"), AgentWorldTestJson::Same(AgentWorldTestJson::Setups(UAgentWorldLibrary::ReadHLODSetups(World)), After));

	// One editor undo takes a call back whole, the setup it had to add included (each of the engine's edits is an undo
	// step of its own). The partition's spatially loaded setups removed first, so that the call adds one.
	UWorldPartitionRuntimeHashSet* Hash = Cast<UWorldPartitionRuntimeHashSet>(World->GetWorldPartition()->RuntimeHash);
	if (!TestNotNull(TEXT("the hash set"), Hash) || !TestNotNull(TEXT("an editor that can undo"), GEditor))
	{
		return false;
	}
	const FName Partition = Hash->GetDefaultGrid();
	for (const FName Setup : Hash->GetHLODSetupNames(Partition))
	{
		if (!Setup.IsNone())
		{
			TestTrue(FString::Printf(TEXT("setup %s removed"), *Setup.ToString()), Hash->RemoveHLODSetup(Partition, Setup));
		}
	}
	const TMap<FString, TArray<FString>> Bare = AgentWorldTestJson::Setups(UAgentWorldLibrary::ReadHLODSetups(World));
	const FString Added = UAgentWorldLibrary::SetHLODLayers(World, {Merged});
	TestTrue(FString::Printf(TEXT("set on a partition with no spatially loaded setup: %s"), *Added), AgentWorldTestJson::Ok(Added));
	TestTrue(TEXT("... adding one"), Added.Contains(TEXT("HLOD0")));
	TestTrue(TEXT("undone"), GEditor->UndoTransaction());
	TestTrue(TEXT("one undo takes the call back whole"),
		AgentWorldTestJson::Same(AgentWorldTestJson::Setups(UAgentWorldLibrary::ReadHLODSetups(World)), Bare));

	// A refusal changes nothing: no undo step, the level not dirtied, the setups as they were. Here the first partition
	// cannot hold HLODs (a persistent one: the engine refuses to add one as a main partition, so it is put in place
	// through the partitions' property), so it has no spatially loaded setup and none can be added.
	UClass* PersistentClass = FindObject<UClass>(nullptr, TEXT("/Script/Engine.RuntimePartitionPersistent"));
	const FArrayProperty* PartitionsProperty =
		FindFProperty<FArrayProperty>(UWorldPartitionRuntimeHashSet::StaticClass(), TEXT("RuntimePartitions"));
	if (!TestNotNull(TEXT("the persistent partition class"), PersistentClass)
		|| !TestNotNull(TEXT("the hash set's partitions"), PartitionsProperty))
	{
		return false;
	}
	TArray<FRuntimePartitionDesc>& Partitions = *PartitionsProperty->ContainerPtrToValuePtr<TArray<FRuntimePartitionDesc>>(Hash);
	Partitions[0].MainLayer = NewObject<URuntimePartition>(Hash, PersistentClass);
	World->GetPackage()->SetDirtyFlag(false);
	const int32 Undoable = GEditor->Trans->GetQueueLength() - GEditor->Trans->GetUndoCount();
	const FString Refused = UAgentWorldLibrary::SetHLODLayers(World, {Merged});
	TestFalse(FString::Printf(TEXT("a partition that cannot hold HLODs: refused: %s"), *Refused), AgentWorldTestJson::Ok(Refused));
	TestTrue(TEXT("... saying why"), Refused.Contains(TEXT("support HLODs")));
	TestEqual(TEXT("... leaving no undo step"), GEditor->Trans->GetQueueLength() - GEditor->Trans->GetUndoCount(), Undoable);
	TestFalse(TEXT("... the level not dirtied"), World->GetPackage()->IsDirty());
	TestTrue(TEXT("... the setups unchanged"),
		AgentWorldTestJson::Same(AgentWorldTestJson::Setups(UAgentWorldLibrary::ReadHLODSetups(World)), Bare));
	return true;
}

#endif
