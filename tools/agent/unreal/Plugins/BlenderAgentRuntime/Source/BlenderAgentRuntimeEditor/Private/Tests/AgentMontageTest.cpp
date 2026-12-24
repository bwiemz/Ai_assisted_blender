// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentMontageLibrary.h"
#include "Animation/AnimData/IAnimationDataController.h"
#include "Animation/AnimMontage.h"
#include "Animation/AnimSequence.h"
#include "Animation/Skeleton.h"
#include "Factories/AnimMontageFactory.h"
#include "Misc/AutomationTest.h"
#include "Misc/FeedbackContext.h"
#include "ReferenceSkeleton.h"
#include "UObject/Package.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace
{
/** A skeleton of one bone: the engine compresses a sequence in the background, which needs a bone. */
USkeleton* MakeSkeleton()
{
	USkeleton* Skeleton = NewObject<USkeleton>(GetTransientPackage(), NAME_None, RF_Transient);
	FReferenceSkeletonModifier Modifier(Skeleton);
	Modifier.Add(FMeshBoneInfo(TEXT("root"), TEXT("root"), INDEX_NONE), FTransform::Identity);
	return Skeleton;
}

/** A sequence of Frames frames at 30 fps, its root held still. */
UAnimSequence* MakeSequence(USkeleton* Skeleton, int32 Frames)
{
	UAnimSequence* Sequence = NewObject<UAnimSequence>(GetTransientPackage(), NAME_None, RF_Transient);
	Sequence->SetSkeleton(Skeleton);
	IAnimationDataController& Controller = Sequence->GetController();
	Controller.OpenBracket(NSLOCTEXT("AgentMontageTest", "MakeSequence", "Make a sequence"), false);
	Controller.InitializeModel();
	Controller.SetFrameRate(FFrameRate(30, 1), false);
	Controller.SetNumberOfFrames(Frames, false);
	TArray<FVector3f> Positions;
	Positions.Init(FVector3f::ZeroVector, Frames + 1);
	TArray<FQuat4f> Rotations;
	Rotations.Init(FQuat4f::Identity, Frames + 1);
	TArray<FVector3f> Scales;
	Scales.Init(FVector3f::OneVector, Frames + 1);
	Controller.AddBoneCurve(TEXT("root"), false);
	Controller.SetBoneTrackKeys(TEXT("root"), Positions, Rotations, Scales, false);
	Controller.NotifyPopulated();
	Controller.CloseBracket(false);
	return Sequence;
}

/** The montage's section names, segment sequences and section start times, to compare before and after. */
FString Layout(const UAnimMontage* Montage)
{
	FString Text;
	for (const FCompositeSection& Section : Montage->CompositeSections)
	{
		Text += FString::Printf(TEXT("%s@%.4f "), *Section.SectionName.ToString(), Section.GetTime());
	}
	for (const FAnimSegment& Segment : Montage->SlotAnimTracks[0].AnimTrack.AnimSegments)
	{
		Text += GetNameSafe(Segment.GetAnimReference().Get()) + TEXT(" ");
	}
	return Text;
}
} // namespace

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentMontageSectionsTest, "BlenderAgent.Montage.Sections",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::ProductFilter)

bool FAgentMontageSectionsTest::RunTest(const FString& Parameters)
{
	USkeleton* Skeleton = MakeSkeleton();
	UAnimSequence* Slash = MakeSequence(Skeleton, 26);
	UAnimSequence* Thrust = MakeSequence(Skeleton, 30);
	UAnimMontage* Montage = NewObject<UAnimMontage>(GetTransientPackage(), NAME_None, RF_Transient);
	Montage->SetSkeleton(Skeleton);

	const float SlashLength = Slash->GetPlayLength();
	const float ThrustLength = Thrust->GetPlayLength();
	TestTrue(TEXT("the sequences have lengths"), SlashLength > 0.0f && ThrustLength > SlashLength);
	TestTrue(TEXT("laid out"), UAgentMontageLibrary::SetSections(Montage, {Slash, Thrust, Slash},
		{TEXT("Slash_H"), TEXT("Thrust"), TEXT("Slash_H.001")}));
	if (TestEqual(TEXT("sections"), Montage->GetNumSections(), 3))
	{
		TestEqual(TEXT("first section"), Montage->GetSectionName(0), FName(TEXT("Slash_H")));
		TestEqual(TEXT("second section"), Montage->GetSectionName(1), FName(TEXT("Thrust")));
		TestEqual(TEXT("third section"), Montage->GetSectionName(2), FName(TEXT("Slash_H.001")));
		TestEqual(TEXT("first starts at 0"), Montage->CompositeSections[0].GetTime(), 0.0f, 1e-4f);
		TestEqual(TEXT("second starts where the first ends"), Montage->CompositeSections[1].GetTime(), SlashLength, 1e-4f);
		TestEqual(TEXT("third starts after both"), Montage->CompositeSections[2].GetTime(), SlashLength + ThrustLength,
			1e-4f);
		for (const FCompositeSection& Section : Montage->CompositeSections)
		{
			TestEqual(TEXT("no section leads on to another"), Section.NextSectionName, FName(NAME_None));
		}
	}
	const TArray<FAnimSegment>& Segments = Montage->SlotAnimTracks[0].AnimTrack.AnimSegments;
	if (TestEqual(TEXT("segments"), Segments.Num(), 3))
	{
		TestTrue(TEXT("each step's sequence"), Segments[0].GetAnimReference() == Slash
			&& Segments[1].GetAnimReference() == Thrust && Segments[2].GetAnimReference() == Slash);
		TestEqual(TEXT("the second segment's start"), Segments[1].StartPos, SlashLength, 1e-4f);
	}
	TestEqual(TEXT("the montage's length"), Montage->GetPlayLength(), 2.0f * SlashLength + ThrustLength, 1e-3f);

	// Laid out again, it holds only the new steps.
	TestTrue(TEXT("laid out again"), UAgentMontageLibrary::SetSections(Montage, {Thrust}, {TEXT("Thrust")}));
	TestEqual(TEXT("one section"), Montage->GetNumSections(), 1);
	TestEqual(TEXT("one segment"), Montage->SlotAnimTracks[0].AnimTrack.AnimSegments.Num(), 1);
	TestEqual(TEXT("its length"), Montage->GetPlayLength(), ThrustLength, 1e-3f);

	// Made the way the import script makes it (the factory, from the first step): the factory's Default section goes.
	UAnimMontageFactory* Factory = NewObject<UAnimMontageFactory>();
	Factory->SourceAnimation = Slash;
	UAnimMontage* Made = Cast<UAnimMontage>(Factory->FactoryCreateNew(UAnimMontage::StaticClass(),
		GetTransientPackage(), TEXT("AM_AgentMontageTest"), RF_Transient, nullptr, GWarn));
	if (TestNotNull(TEXT("the factory's montage"), Made))
	{
		TestTrue(TEXT("laid out from the factory's"), UAgentMontageLibrary::SetSections(Made, {Slash, Thrust},
			{TEXT("Slash_H"), TEXT("Thrust")}));
		TestEqual(TEXT("its sections"), Made->GetNumSections(), 2);
		TestFalse(TEXT("no Default section"), Made->IsValidSectionName(TEXT("Default")));
		TestEqual(TEXT("its length"), Made->GetPlayLength(), SlashLength + ThrustLength, 1e-3f);
	}

	// Refused: the montage as it was.
	USkeleton* Other = MakeSkeleton();
	UAnimSequence* Stranger = MakeSequence(Other, 10);
	const FString Before = Layout(Montage);
	AddExpectedMessage(TEXT("sections not laid out"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 5);
	TestFalse(TEXT("a name short"), UAgentMontageLibrary::SetSections(Montage, {Slash, Thrust}, {TEXT("Slash_H")}));
	TestFalse(TEXT("a null sequence"), UAgentMontageLibrary::SetSections(Montage, {Slash, nullptr}, {TEXT("A"), TEXT("B")}));
	TestFalse(TEXT("another skeleton's"), UAgentMontageLibrary::SetSections(Montage, {Stranger}, {TEXT("A")}));
	TestFalse(TEXT("two sections of one name"), UAgentMontageLibrary::SetSections(Montage, {Slash, Thrust},
		{TEXT("A"), TEXT("A")}));
	TestFalse(TEXT("a montage as a step"), UAgentMontageLibrary::SetSections(Montage, {Montage}, {TEXT("A")}));
	TestEqual(TEXT("as it was"), Layout(Montage), Before);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentMontageLongerSlotTest, "BlenderAgent.Montage.LongerSlot",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::ProductFilter)

bool FAgentMontageLongerSlotTest::RunTest(const FString& Parameters)
{
	USkeleton* Skeleton = MakeSkeleton();
	UAnimSequence* Slash = MakeSequence(Skeleton, 26);
	UAnimSequence* Long = MakeSequence(Skeleton, 90);
	UAnimMontage* Montage = NewObject<UAnimMontage>(GetTransientPackage(), NAME_None, RF_Transient);
	Montage->SetSkeleton(Skeleton);
	// A slot track made by hand in the montage editor (after the default slot a montage is made
	// with), longer than the steps laid out on the first.
	FAnimSegment Segment;
	Segment.SetAnimReference(Long, true);
	Montage->AddSlot(TEXT("UpperBody")).AnimTrack.AnimSegments.Add(Segment);

	TestTrue(TEXT("laid out"), UAgentMontageLibrary::SetSections(Montage, {Slash}, {TEXT("Slash_H")}));
	TestEqual(TEXT("the hand-made track keeps its segment"), Montage->SlotAnimTracks[1].AnimTrack.AnimSegments.Num(), 1);
	TestEqual(TEXT("the montage's length covers the longer track"), Montage->GetPlayLength(), Long->GetPlayLength(),
		1e-3f);
	TestEqual(TEXT("one section, at 0"), Montage->CompositeSections.Num(), 1);
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
