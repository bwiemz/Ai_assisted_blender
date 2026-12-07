// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentMotionMatchingLibrary.h"
#include "Animation/AnimData/IAnimationDataController.h"
#include "Animation/AnimSequence.h"
#include "Animation/Skeleton.h"
#include "Engine/SkeletalMesh.h"
#include "Misc/AutomationTest.h"
#include "Misc/FrameRate.h"
#include "Misc/Guid.h"
#include "Misc/PackageName.h"
#include "PoseSearch/PoseSearchDatabase.h"
#include "ReferenceSkeleton.h"
#include "UObject/Package.h"
#include "UObject/StrongObjectPtr.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace
{
/** Frames a second of the fixture's clips, each 1 s long. */
constexpr int32 FrameRate = 30;

/**
 * Objects the test makes, held from garbage collection, in a new folder under /Temp/BlenderAgentTest. Not transient:
 * PoseSearch's derived-data key leaves transient objects out (as Unreal's own indexing tests note).
 */
struct FMotionFixture
{
	FString Folder = FString::Printf(TEXT("/Temp/BlenderAgentTest/%s"), *FGuid::NewGuid().ToString());
	TArray<TStrongObjectPtr<UObject>> Held;

	template <typename ObjectType>
	ObjectType* Hold(ObjectType* Object)
	{
		Held.Emplace(Object);
		return Object;
	}

	/** Name's skeleton: root at the origin, pelvis 90 cm above it, foot_l and foot_r 80 cm below the pelvis and
	 * 10 cm to either side. */
	USkeleton* MakeSkeleton(const FString& Name)
	{
		USkeletalMesh* Mesh = Hold(NewObject<USkeletalMesh>(GetTransientPackage(), NAME_None, RF_Transient));
		{
			FReferenceSkeletonModifier Modifier(Mesh->GetRefSkeleton(), nullptr);
			Modifier.Add(FMeshBoneInfo(TEXT("root"), TEXT("root"), INDEX_NONE), FTransform::Identity);
			Modifier.Add(FMeshBoneInfo(TEXT("pelvis"), TEXT("pelvis"), 0), FTransform(FVector(0.0, 0.0, 90.0)));
			Modifier.Add(FMeshBoneInfo(TEXT("foot_l"), TEXT("foot_l"), 1), FTransform(FVector(10.0, 0.0, -80.0)));
			Modifier.Add(FMeshBoneInfo(TEXT("foot_r"), TEXT("foot_r"), 1), FTransform(FVector(-10.0, 0.0, -80.0)));
		}
		USkeleton* Skeleton = Hold(NewObject<USkeleton>(CreatePackage(*(Folder / Name)), *Name, RF_Public | RF_Standalone));
		Skeleton->MergeAllBonesToBoneTree(Mesh);
		return Skeleton;
	}

	/** A looping 1 s clip of Skeleton: each foot Stride cm forward and back (+Y; the left at Stride cos(2 pi t), the
	 * right opposite), the pelvis bobbing Bob cm (Bob cos(2 pi t)): no two times of it alike. */
	UAnimSequence* MakeClip(USkeleton* Skeleton, const FString& Name, double Stride, double Bob)
	{
		UAnimSequence* Clip = Hold(NewObject<UAnimSequence>(CreatePackage(*(Folder / Name)), *Name, RF_Public | RF_Standalone));
		Clip->SetSkeleton(Skeleton);
		const FReferenceSkeleton& Bones = Skeleton->GetReferenceSkeleton();
		IAnimationDataController& Controller = Clip->GetController();
		Controller.OpenBracket(FText::FromString(TEXT("MakeClip")), false);
		Controller.InitializeModel();
		Controller.SetFrameRate(FFrameRate(FrameRate, 1), false);
		Controller.SetNumberOfFrames(FrameRate, false);
		for (const TCHAR* Bone : {TEXT("pelvis"), TEXT("foot_l"), TEXT("foot_r")})
		{
			const FTransform Rest = Bones.GetRefBonePose()[Bones.FindBoneIndex(Bone)];
			Controller.AddBoneCurve(Bone, false);
			TArray<FVector3f> Positions;
			TArray<FQuat4f> Rotations;
			TArray<FVector3f> Scales;
			for (int32 Key = 0; Key <= FrameRate; ++Key)
			{
				const double Phase = UE_TWO_PI * Key / FrameRate;
				FVector Offset = FVector::ZeroVector;
				if (FCString::Strcmp(Bone, TEXT("pelvis")) == 0)
				{
					Offset.Z = Bob * FMath::Cos(Phase);
				}
				else
				{
					Offset.Y = (FCString::Strcmp(Bone, TEXT("foot_l")) == 0 ? 1.0 : -1.0) * Stride * FMath::Cos(Phase);
				}
				Positions.Add(FVector3f(Rest.GetTranslation() + Offset));
				Rotations.Add(FQuat4f(Rest.GetRotation()));
				Scales.Add(FVector3f(Rest.GetScale3D()));
			}
			Controller.SetBoneTrackKeys(Bone, Positions, Rotations, Scales, false);
		}
		Controller.NotifyPopulated();
		Controller.CloseBracket(false);
		Clip->bLoop = true;
		Clip->CacheDerivedDataForCurrentPlatform();
		Clip->WaitOnExistingCompression();
		return Clip;
	}
};

/** Names, joined by ", " (TestEqual prints strings it finds unequal, not arrays). */
FString Joined(const TArray<FString>& Texts)
{
	return FString::Join(Texts, TEXT(", "));
}
} // namespace

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentMotionDatabaseTest, "BlenderAgent.MotionMatching.Database",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentMotionDatabaseTest::RunTest(const FString& Parameters)
{
	FMotionFixture Fixture;
	USkeleton* Skeleton = Fixture.MakeSkeleton(TEXT("SK_StrideFixture_Skeleton"));
	USkeleton* Other = Fixture.MakeSkeleton(TEXT("SK_OtherFixture_Skeleton"));
	UAnimSequence* Idle = Fixture.MakeClip(Skeleton, TEXT("A_Idle"), 0.0, 0.5);
	UAnimSequence* Walk = Fixture.MakeClip(Skeleton, TEXT("A_Walk"), 25.0, 2.0);
	UAnimSequence* Run = Fixture.MakeClip(Skeleton, TEXT("A_Run"), 50.0, 6.0);
	UAnimSequence* Foreign = Fixture.MakeClip(Other, TEXT("A_OtherWalk"), 25.0, 2.0);
	const TArray<UAnimSequence*> Clips = {Idle, Walk, Run};
	const TArray<FName> Feet = {TEXT("foot_l"), TEXT("foot_r")};

	// Refused, nothing made: each says why.
	AddExpectedMessagePlain(TEXT("MakeMotionDatabase: the skeleton is None"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("MakeMotionDatabase: no clips"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("MakeMotionDatabase: clip 1 is None"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("MakeMotionDatabase: clip A_OtherWalk is not of SK_StrideFixture_Skeleton"),
		ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("MakeMotionDatabase: SK_StrideFixture_Skeleton has no bone 'hips'"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("MakeMotionDatabase: SK_StrideFixture_Skeleton has no bone 'toe_l'"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("MakeMotionDatabase: no feet"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("MatchPose: the database is None"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("MatchPose: A_OtherWalk is not of SK_StrideFixture_Skeleton"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("MatchPose: the time must be from 0 to"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("ReadMotionDatabase: the database is None"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	TestNull(TEXT("no skeleton"), UAgentMotionMatchingLibrary::MakeMotionDatabase(nullptr, Clips, TEXT("pelvis"), Feet));
	TestNull(TEXT("no clips"), UAgentMotionMatchingLibrary::MakeMotionDatabase(Skeleton, {}, TEXT("pelvis"), Feet));
	TestNull(TEXT("a None clip"), UAgentMotionMatchingLibrary::MakeMotionDatabase(Skeleton, {Idle, nullptr}, TEXT("pelvis"), Feet));
	TestNull(TEXT("a clip of another skeleton"),
		UAgentMotionMatchingLibrary::MakeMotionDatabase(Skeleton, {Idle, Foreign}, TEXT("pelvis"), Feet));
	TestNull(TEXT("no such pelvis"), UAgentMotionMatchingLibrary::MakeMotionDatabase(Skeleton, Clips, TEXT("hips"), Feet));
	TestNull(TEXT("no such foot"),
		UAgentMotionMatchingLibrary::MakeMotionDatabase(Skeleton, Clips, TEXT("pelvis"), {TEXT("foot_l"), TEXT("toe_l")}));
	TestNull(TEXT("no feet"), UAgentMotionMatchingLibrary::MakeMotionDatabase(Skeleton, Clips, TEXT("pelvis"), {}));
	const FString Folder = FPackageName::GetLongPackagePath(Skeleton->GetOutermost()->GetName());
	TestFalse(TEXT("no schema after the refusals"), FPackageName::DoesPackageExist(Folder / TEXT("PSS_StrideFixture")) ||
		FindObject<UObject>(nullptr, *(Folder / TEXT("PSS_StrideFixture.PSS_StrideFixture"))) != nullptr);
	TestEqual(TEXT("no match without a database"), UAgentMotionMatchingLibrary::MatchPose(nullptr, Walk, 0.0f).Pose, INDEX_NONE);
	TestEqual(TEXT("nothing read without a database"), UAgentMotionMatchingLibrary::ReadMotionDatabase(nullptr).Poses, 0);

	// Made: PSS_StrideFixture (the feet's places and velocities, the pelvis's path) and PSD_StrideFixture of the
	// clips beside the skeleton, its index built.
	UPoseSearchDatabase* Database = UAgentMotionMatchingLibrary::MakeMotionDatabase(Skeleton, Clips, TEXT("pelvis"), Feet);
	if (!TestNotNull(TEXT("made"), Database))
	{
		return false;
	}
	Fixture.Hold(Database);
	TestEqual(TEXT("its name"), Database->GetName(), FString(TEXT("PSD_StrideFixture")));
	TestEqual(TEXT("in the skeleton's folder"), FPackageName::GetLongPackagePath(Database->GetOutermost()->GetName()), Folder);
	const FAgentMotionDatabaseReadback Read = UAgentMotionMatchingLibrary::ReadMotionDatabase(Database);
	TestEqual(TEXT("its schema"), Read.Schema, Folder / TEXT("PSS_StrideFixture.PSS_StrideFixture"));
	TestEqual(TEXT("its clips"), Joined(Read.Clips), Joined({Idle->GetPathName(), Walk->GetPathName(), Run->GetPathName()}));
	TestEqual(TEXT("its channels"), Joined(Read.Channels),
		FString(TEXT("Position foot_l +0.00, Velocity foot_l +0.00, Position foot_r +0.00, Velocity foot_r +0.00, "
					 "Position pelvis -0.40, Position pelvis -0.20, Position pelvis +0.00, Velocity pelvis +0.00")));
	TestTrue(TEXT("built"), Read.bBuilt);
	TestTrue(FString::Printf(TEXT("about 30 poses a clip (%d)"), Read.Poses), Read.Poses >= 3 * (FrameRate - 1) && Read.Poses <= 3 * (FrameRate + 1));

	// Searched with each clip's own pose: the pose found is of that clip, near that time.
	struct FQuery
	{
		UAnimSequence* Clip;
		float Time;
	};
	for (const FQuery& Query : {FQuery{Walk, 0.0f}, FQuery{Walk, 0.5f}, FQuery{Run, 0.25f}, FQuery{Idle, 0.5f}})
	{
		const FAgentPoseMatch Match = UAgentMotionMatchingLibrary::MatchPose(Database, Query.Clip, Query.Time);
		const FString What = FString::Printf(TEXT("%s at %.2f s"), *Query.Clip->GetName(), Query.Time);
		TestTrue(What + TEXT(": a pose found"), Match.Pose != INDEX_NONE);
		TestEqual(What + TEXT(": its clip"), Match.Clip, Query.Clip->GetPathName());
		const float Apart = FMath::Abs(Match.Time - Query.Time);
		TestTrue(FString::Printf(TEXT("%s: at %.3f s, within 0.1 s (a loop apart)"), *What, Match.Time),
			FMath::Min(Apart, 1.0f - Apart) <= 0.1f);
	}
	TestEqual(TEXT("no match for another skeleton's clip"), UAgentMotionMatchingLibrary::MatchPose(Database, Foreign, 0.0f).Pose,
		INDEX_NONE);
	TestEqual(TEXT("no match past the clip's end"), UAgentMotionMatchingLibrary::MatchPose(Database, Walk, 2.0f).Pose, INDEX_NONE);

	// Made again: the same database and schema rebuilt, nothing added twice.
	TestTrue(TEXT("the same database"),
		UAgentMotionMatchingLibrary::MakeMotionDatabase(Skeleton, Clips, TEXT("pelvis"), Feet) == Database);
	const FAgentMotionDatabaseReadback Again = UAgentMotionMatchingLibrary::ReadMotionDatabase(Database);
	TestEqual(TEXT("clips after making it again"), Again.Clips.Num(), 3);
	TestEqual(TEXT("channels after making it again"), Again.Channels.Num(), 8);
	TestEqual(TEXT("poses after making it again"), Again.Poses, Read.Poses);
	return true;
}

#endif
