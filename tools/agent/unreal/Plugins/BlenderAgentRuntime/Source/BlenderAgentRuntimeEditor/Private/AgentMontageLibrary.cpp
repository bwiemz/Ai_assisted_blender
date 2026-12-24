// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentMontageLibrary.h"

#include "Animation/AnimMontage.h"
#include "Animation/AnimSequenceBase.h"
#include "Animation/Skeleton.h"

DEFINE_LOG_CATEGORY_STATIC(LogAgentMontage, Log, All);

namespace
{
bool Refuse(const UAnimMontage* Montage, const FString& Why)
{
	UE_LOG(LogAgentMontage, Warning, TEXT("%s: sections not laid out: %s"),
		Montage ? *Montage->GetPathName() : TEXT("no montage"), *Why);
	return false;
}
} // namespace

bool UAgentMontageLibrary::SetSections(UAnimMontage* Montage, const TArray<UAnimSequenceBase*>& Sequences,
	const TArray<FName>& Names)
{
	if (!Montage)
	{
		return Refuse(Montage, TEXT("the montage is None"));
	}
	if (Sequences.IsEmpty())
	{
		return Refuse(Montage, TEXT("there are no sequences"));
	}
	if (Names.Num() != Sequences.Num())
	{
		return Refuse(Montage, FString::Printf(TEXT("%d names for %d sequences"), Names.Num(), Sequences.Num()));
	}
	const USkeleton* Skeleton = Montage->GetSkeleton();
	TSet<FName> Seen;
	for (int32 Index = 0; Index < Sequences.Num(); ++Index)
	{
		const UAnimSequenceBase* Sequence = Sequences[Index];
		if (!Sequence)
		{
			return Refuse(Montage, FString::Printf(TEXT("sequence %d is None"), Index));
		}
		if (!Sequence->CanBeUsedInComposition())
		{
			return Refuse(Montage, FString::Printf(TEXT("%s cannot be a montage's segment"), *Sequence->GetName()));
		}
		if (Skeleton && !Skeleton->IsCompatibleForEditor(Sequence->GetSkeleton()))
		{
			return Refuse(Montage, FString::Printf(TEXT("%s is not of the montage's skeleton %s"), *Sequence->GetName(),
				*Skeleton->GetName()));
		}
		bool bAlready = false;
		Seen.Add(Names[Index], &bAlready);
		if (Names[Index].IsNone() || bAlready)
		{
			return Refuse(Montage, FString::Printf(TEXT("name %d (%s) is None or another section's"), Index,
				*Names[Index].ToString()));
		}
	}

	Montage->Modify();
	if (!Skeleton)
	{
		Montage->SetSkeleton(Sequences[0]->GetSkeleton());
	}
	if (Montage->SlotAnimTracks.IsEmpty())
	{
		Montage->AddSlot(FAnimSlotGroup::DefaultSlotName);
	}
	FAnimTrack& Track = Montage->SlotAnimTracks[0].AnimTrack;
	Track.AnimSegments.Reset();
	TArray<float> Starts;
	float Position = 0.0f;
	for (UAnimSequenceBase* Sequence : Sequences)
	{
		FAnimSegment Segment;
		Segment.SetAnimReference(Sequence, true);
		Segment.StartPos = Position;
		Starts.Add(Position);
		Position += Segment.GetLength();
		Track.AnimSegments.Add(Segment);
	}
	// The longest slot track's length: a track made by hand in the montage editor may run past the steps.
	Montage->SetCompositeLength(Montage->CalculateSequenceLength());

	Montage->CompositeSections.Reset();
	for (int32 Index = 0; Index < Names.Num(); ++Index)
	{
		Montage->AddAnimCompositeSection(Names[Index], Starts[Index]);
	}
	// AddAnimCompositeSection leads each section on to the next: a combo's steps play only when gameplay asks.
	for (FCompositeSection& Section : Montage->CompositeSections)
	{
		Section.NextSectionName = NAME_None;
	}
	Montage->UpdateLinkableElements();
	// As the montage editor does after an edit: the frame rate its segments share is worked out again.
	Montage->PostEditChange();
	Montage->MarkPackageDirty();
	return true;
}
