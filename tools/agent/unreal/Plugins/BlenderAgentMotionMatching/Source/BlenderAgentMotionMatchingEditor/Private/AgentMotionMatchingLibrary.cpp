// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentMotionMatchingLibrary.h"

#include "AnimPose.h"
#include "Animation/AnimSequence.h"
#include "Animation/Skeleton.h"
#include "Animation/TrajectoryTypes.h"
#include "AssetRegistry/AssetRegistryModule.h"
#include "IObjectChooser.h"
#include "Misc/MemStack.h"
#include "Misc/PackageName.h"
#include "PoseSearch/PoseSearchContext.h"
#include "PoseSearch/PoseSearchDatabase.h"
#include "PoseSearch/PoseSearchDerivedData.h"
#include "PoseSearch/PoseSearchEvent.h"
#include "PoseSearch/PoseSearchFeatureChannel_Position.h"
#include "PoseSearch/PoseSearchFeatureChannel_Velocity.h"
#include "PoseSearch/PoseSearchHistory.h"
#include "PoseSearch/PoseSearchIndex.h"
#include "PoseSearch/PoseSearchResult.h"
#include "PoseSearch/PoseSearchRole.h"
#include "PoseSearch/PoseSearchSchema.h"
#include "ReferenceSkeleton.h"
#include "UObject/Package.h"
#include "UObject/UnrealType.h"

DEFINE_LOG_CATEGORY_STATIC(LogAgentMotionMatching, Log, All);

namespace
{
/** Poses a second the schema samples (and MatchPose's history holds). */
constexpr int32 SampleRate = 30;
/** Seconds from now of the pelvis's places the schema matches: its path. */
constexpr float PelvisOffsets[] = {-0.4f, -0.2f, 0.0f};
/** Seconds of pose history MatchPose's query is built from (at least the pelvis's earliest offset). */
constexpr float HistorySeconds = 0.5f;

/** Skeleton's name without a leading SK_ and a trailing _Skeleton. */
FString Stem(const USkeleton& Skeleton)
{
	FString Name = Skeleton.GetName();
	Name.RemoveFromStart(TEXT("SK_"), ESearchCase::CaseSensitive);
	Name.RemoveFromEnd(TEXT("_Skeleton"), ESearchCase::CaseSensitive);
	return Name;
}

/** The asset at Folder/Name, as Existing (None when there is none); false, with a warning, for an asset of another
 * kind there. */
template <typename AssetType>
bool FindAsset(const FString& Folder, const FString& Name, AssetType*& Existing)
{
	const FString PackageName = Folder / Name;
	const FString ObjectPath = PackageName + TEXT(".") + Name;
	UObject* Found = FindObject<UObject>(nullptr, *ObjectPath);
	if (!Found && FPackageName::DoesPackageExist(PackageName))
	{
		Found = LoadObject<UObject>(nullptr, *ObjectPath, nullptr, LOAD_NoWarn | LOAD_Quiet);
	}
	Existing = Cast<AssetType>(Found);
	if (Found && !Existing)
	{
		UE_LOG(LogAgentMotionMatching, Warning, TEXT("MakeMotionDatabase: %s is a %s, not a %s"), *ObjectPath,
			*Found->GetClass()->GetName(), *AssetType::StaticClass()->GetName());
		return false;
	}
	return true;
}

/** Existing, ready to be changed, or a new AssetType at Folder/Name. */
template <typename AssetType>
AssetType* Prepare(AssetType* Existing, const FString& Folder, const FString& Name)
{
	if (Existing)
	{
		Existing->Modify();
		return Existing;
	}
	AssetType* Asset = NewObject<AssetType>(CreatePackage(*(Folder / Name)), *Name, RF_Public | RF_Standalone | RF_Transactional);
	FAssetRegistryModule::AssetCreated(Asset);
	return Asset;
}

/** Object's array property Property emptied (a schema's skeletons and channels have no public way to be). */
void EmptyArray(UObject& Object, FName Property)
{
	if (FArrayProperty* Array = FindFProperty<FArrayProperty>(Object.GetClass(), Property))
	{
		FScriptArrayHelper(Array, Array->ContainerPtrToValuePtr<void>(&Object)).EmptyValues();
	}
}

/** A ChannelType (position or velocity) channel of Bone at Offset seconds from now added to Schema, its query from the
 * character's pose. */
template <typename ChannelType>
void AddChannel(UPoseSearchSchema& Schema, FName Bone, float Offset)
{
	ChannelType* Channel = NewObject<ChannelType>(&Schema, NAME_None, RF_Transactional);
	Channel->Bone.BoneName = Bone;
	Channel->SampleTimeOffset = Offset;
	Channel->Weight = 1.0f;
	Channel->InputQueryPose = EInputQueryPose::UseCharacterPose;
	Schema.AddChannel(Channel);
}

/** Database's index built (now, if it was not), waited for: whether it built. */
bool BuildIndex(const UPoseSearchDatabase& Database)
{
	using namespace UE::PoseSearch;
	return FAsyncPoseSearchDatabasesManagement::RequestAsyncBuildIndex(
			   &Database, ERequestAsyncBuildFlag::NewRequest | ERequestAsyncBuildFlag::WaitForCompletion)
		== EAsyncBuildIndexResult::Success;
}

/** Offset, in seconds, signed and to 2 places ("+0.00", "-0.40"). */
FString Signed(float Offset)
{
	return (Offset < 0.0f ? TEXT("-") : TEXT("+")) + FString::Printf(TEXT("%.2f"), FMath::Abs(Offset));
}

/** Channel as "<kind> <bone> <offset>", or its class's name for a channel of another kind. */
FString Describe(const UPoseSearchFeatureChannel& Channel)
{
	if (const UPoseSearchFeatureChannel_Position* Position = Cast<UPoseSearchFeatureChannel_Position>(&Channel))
	{
		return FString::Printf(TEXT("Position %s %s"), *Position->Bone.BoneName.ToString(), *Signed(Position->SampleTimeOffset));
	}
	if (const UPoseSearchFeatureChannel_Velocity* Velocity = Cast<UPoseSearchFeatureChannel_Velocity>(&Channel))
	{
		return FString::Printf(TEXT("Velocity %s %s"), *Velocity->Bone.BoneName.ToString(), *Signed(Velocity->SampleTimeOffset));
	}
	return Channel.GetClass()->GetName();
}

/** Clip's pose at Time (seconds: wrapped into the clip when it loops, else held at its ends) into Entry, each bone of
 * Bones in component space. */
void SamplePose(const UAnimSequence& Clip, double Time, const FReferenceSkeleton& Bones, UE::PoseSearch::FPoseHistoryEntry& Entry)
{
	const double Length = Clip.GetPlayLength();
	const double At = Clip.bLoop && Length > 0.0 ? FMath::Fmod(FMath::Fmod(Time, Length) + Length, Length) : FMath::Clamp(Time, 0.0, Length);
	FAnimPose Pose;
	UAnimPoseExtensions::GetAnimPoseAtTime(&Clip, At, FAnimPoseEvaluationOptions(), Pose);
	Entry.SetNum(Bones.GetNum(), /*bStoreScales=*/true);
	for (int32 Bone = 0; Bone < Bones.GetNum(); ++Bone)
	{
		Entry.SetComponentSpaceTransform(Bone, UAnimPoseExtensions::GetBonePose(Pose, Bones.GetBoneName(Bone), EAnimPoseSpaces::World));
	}
}
} // namespace

UPoseSearchDatabase* UAgentMotionMatchingLibrary::MakeMotionDatabase(USkeleton* Skeleton, const TArray<UAnimSequence*>& Clips,
	FName Pelvis, const TArray<FName>& Feet)
{
	if (!Skeleton)
	{
		UE_LOG(LogAgentMotionMatching, Warning, TEXT("MakeMotionDatabase: the skeleton is None"));
		return nullptr;
	}
	if (Clips.IsEmpty())
	{
		UE_LOG(LogAgentMotionMatching, Warning, TEXT("MakeMotionDatabase: no clips"));
		return nullptr;
	}
	for (int32 Index = 0; Index < Clips.Num(); ++Index)
	{
		if (!Clips[Index])
		{
			UE_LOG(LogAgentMotionMatching, Warning, TEXT("MakeMotionDatabase: clip %d is None"), Index);
			return nullptr;
		}
		if (Clips[Index]->GetSkeleton() != Skeleton)
		{
			UE_LOG(LogAgentMotionMatching, Warning, TEXT("MakeMotionDatabase: clip %s is not of %s"), *Clips[Index]->GetName(),
				*Skeleton->GetName());
			return nullptr;
		}
	}
	if (Feet.IsEmpty())
	{
		UE_LOG(LogAgentMotionMatching, Warning, TEXT("MakeMotionDatabase: no feet"));
		return nullptr;
	}
	const FReferenceSkeleton& Bones = Skeleton->GetReferenceSkeleton();
	TArray<FName> Wanted = {Pelvis};
	Wanted.Append(Feet);
	for (const FName Bone : Wanted)
	{
		if (Bones.FindBoneIndex(Bone) == INDEX_NONE)
		{
			UE_LOG(LogAgentMotionMatching, Warning, TEXT("MakeMotionDatabase: %s has no bone '%s'"), *Skeleton->GetName(),
				*Bone.ToString());
			return nullptr;
		}
	}
	const FString Folder = FPackageName::GetLongPackagePath(Skeleton->GetOutermost()->GetName());
	const FString SchemaName = TEXT("PSS_") + Stem(*Skeleton);
	const FString DatabaseName = TEXT("PSD_") + Stem(*Skeleton);
	UPoseSearchSchema* ExistingSchema = nullptr;
	UPoseSearchDatabase* ExistingDatabase = nullptr;
	if (!FindAsset(Folder, SchemaName, ExistingSchema) || !FindAsset(Folder, DatabaseName, ExistingDatabase))
	{
		return nullptr;
	}

	UPoseSearchSchema* Schema = Prepare(ExistingSchema, Folder, SchemaName);
	EmptyArray(*Schema, TEXT("Skeletons"));
	EmptyArray(*Schema, TEXT("Channels"));
	Schema->SampleRate = SampleRate;
	Schema->AddSkeleton(Skeleton);
	for (const FName Foot : Feet)
	{
		AddChannel<UPoseSearchFeatureChannel_Position>(*Schema, Foot, 0.0f);
		AddChannel<UPoseSearchFeatureChannel_Velocity>(*Schema, Foot, 0.0f);
	}
	for (const float Offset : PelvisOffsets)
	{
		AddChannel<UPoseSearchFeatureChannel_Position>(*Schema, Pelvis, Offset);
	}
	AddChannel<UPoseSearchFeatureChannel_Velocity>(*Schema, Pelvis, 0.0f);
	Schema->PostEditChange();

	UPoseSearchDatabase* Database = Prepare(ExistingDatabase, Folder, DatabaseName);
	while (Database->GetNumAnimationAssets() > 0)
	{
		Database->RemoveAnimationAssetAt(Database->GetNumAnimationAssets() - 1);
	}
	Database->Schema = Schema;
	Database->PoseSearchMode = EPoseSearchMode::BruteForce;
	for (UAnimSequence* Clip : Clips)
	{
		FPoseSearchDatabaseAnimationAsset Entry;
		Entry.AnimAsset = Clip;
		Database->AddAnimationAsset(Entry);
	}
	Database->PostEditChange();
	if (!BuildIndex(*Database))
	{
		UE_LOG(LogAgentMotionMatching, Warning, TEXT("MakeMotionDatabase: %s's index does not build (its errors are in the log above)"),
			*Database->GetPathName());
		return nullptr;
	}
	UE_LOG(LogAgentMotionMatching, Display, TEXT("MakeMotionDatabase: %s holds %d pose(s) of %d clip(s)"), *Database->GetPathName(),
		Database->GetSearchIndex().GetNumPoses(), Clips.Num());
	return Database;
}

FAgentMotionDatabaseReadback UAgentMotionMatchingLibrary::ReadMotionDatabase(UPoseSearchDatabase* Database)
{
	FAgentMotionDatabaseReadback Read;
	if (!Database)
	{
		UE_LOG(LogAgentMotionMatching, Warning, TEXT("ReadMotionDatabase: the database is None"));
		return Read;
	}
	if (const UPoseSearchSchema* Schema = Database->Schema)
	{
		Read.Schema = Schema->GetPathName();
		for (const TObjectPtr<UPoseSearchFeatureChannel>& Channel : Schema->GetChannels())
		{
			if (Channel)
			{
				Read.Channels.Add(Describe(*Channel));
			}
		}
	}
	for (int32 Index = 0; Index < Database->GetNumAnimationAssets(); ++Index)
	{
		const FPoseSearchDatabaseAnimationAsset* Entry = Database->GetDatabaseAnimationAsset(Index);
		Read.Clips.Add(Entry && Entry->AnimAsset ? Entry->AnimAsset->GetPathName() : FString());
	}
	Read.bBuilt = BuildIndex(*Database);
	Read.Poses = Read.bBuilt ? Database->GetSearchIndex().GetNumPoses() : 0;
	return Read;
}

FAgentPoseMatch UAgentMotionMatchingLibrary::MatchPose(UPoseSearchDatabase* Database, UAnimSequence* Clip, float Time)
{
	using namespace UE::PoseSearch;
	FAgentPoseMatch Match;
	if (!Database)
	{
		UE_LOG(LogAgentMotionMatching, Warning, TEXT("MatchPose: the database is None"));
		return Match;
	}
	if (!Clip)
	{
		UE_LOG(LogAgentMotionMatching, Warning, TEXT("MatchPose: the clip is None"));
		return Match;
	}
	const UPoseSearchSchema* Schema = Database->Schema;
	const USkeleton* Skeleton = Schema ? Schema->GetSkeleton(DefaultRole) : nullptr;
	if (!Skeleton)
	{
		UE_LOG(LogAgentMotionMatching, Warning, TEXT("MatchPose: %s has no schema with a skeleton"), *Database->GetName());
		return Match;
	}
	if (Clip->GetSkeleton() != Skeleton)
	{
		UE_LOG(LogAgentMotionMatching, Warning, TEXT("MatchPose: %s is not of %s"), *Clip->GetName(), *Skeleton->GetName());
		return Match;
	}
	const float Length = Clip->GetPlayLength();
	if (!(Time >= 0.0f && Time <= Length))
	{
		UE_LOG(LogAgentMotionMatching, Warning, TEXT("MatchPose: the time must be from 0 to %f s (%s's length), not %f"), Length,
			*Clip->GetName(), Time);
		return Match;
	}
	if (!BuildIndex(*Database))
	{
		UE_LOG(LogAgentMotionMatching, Warning, TEXT("MatchPose: %s's index does not build"), *Database->GetName());
		return Match;
	}

	// The character's history: Clip's poses over the last HistorySeconds, a frame of the schema's apart, standing still.
	FArchivedPoseHistory History;
	const FReferenceSkeleton& Bones = Skeleton->GetReferenceSkeleton();
	const int32 Rate = FMath::Max(1, Schema->SampleRate);
	const int32 Steps = FMath::CeilToInt32(HistorySeconds * Rate);
	for (int32 Step = -Steps; Step <= 0; ++Step)
	{
		FPoseHistoryEntry& Entry = History.Entries.AddDefaulted_GetRef();
		Entry.AccumulatedSeconds = static_cast<float>(Step) / Rate;
		SamplePose(*Clip, Time + Entry.AccumulatedSeconds, Bones, Entry);
	}
	for (const float At : {-1.0f, 0.0f, 1.0f})
	{
		FTransformTrajectorySample& Sample = History.Trajectory.Samples.AddDefaulted_GetRef();
		Sample.TimeInSeconds = At;
	}

	FMemMark Mark(FMemStack::Get());
	FChooserEvaluationContext Context;
	FSearchContext Search(0.0f, FFloatInterval(0.0f, 0.0f), FPoseSearchEvent());
	Search.AddRole(DefaultRole, &Context, &History);
	const FSearchResult Result = Database->Search(Search);
	const FSearchIndexAsset* Asset = Result.IsValid() ? Database->GetSearchIndex().GetAssetForPoseSafe(Result.PoseIdx) : nullptr;
	const FPoseSearchDatabaseAnimationAsset* Entry = Asset ? Database->GetDatabaseAnimationAsset(Asset->GetSourceAssetIdx()) : nullptr;
	if (!Entry || !Entry->AnimAsset)
	{
		UE_LOG(LogAgentMotionMatching, Warning, TEXT("MatchPose: %s found no pose for %s at %f s"), *Database->GetName(),
			*Clip->GetName(), Time);
		return Match;
	}
	Match.Pose = Result.PoseIdx;
	Match.Clip = Entry->AnimAsset->GetPathName();
	Match.Time = Asset->GetTimeFromPoseIndex(Result.PoseIdx, Rate);
	Match.Cost = Result.PoseCost;
	return Match;
}
