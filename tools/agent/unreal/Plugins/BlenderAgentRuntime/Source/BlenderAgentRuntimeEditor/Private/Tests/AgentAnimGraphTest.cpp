// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentAnimGraphLibrary.h"
#include "AgentReadbackLibrary.h"
#include "AgentSpringData.h"
#include "AgentTestMesh.h"
#include "AnimGraphNode_AgentSpringBones.h"
#include "AnimGraphNode_LinkedInputPose.h"
#include "Animation/AnimBlueprint.h"
#include "Animation/AnimInstance.h"
#include "Animation/AnimSequence.h"
#include "AnimGraphNode_StateMachine.h"
#include "EdGraph/EdGraph.h"
#include "EdGraphSchema_K2.h"
#include "Engine/SkeletalMesh.h"
#include "Misc/AutomationTest.h"

#include <limits>
#include "Misc/PackageName.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace
{
/** Blueprint's AnimGraph nodes of NodeType. */
template <typename NodeType>
TArray<NodeType*> AnimGraphNodes(const UAnimBlueprint& Blueprint)
{
	TArray<NodeType*> Nodes;
	for (UEdGraph* Graph : Blueprint.FunctionGraphs)
	{
		if (Graph && Graph->GetFName() == UEdGraphSchema_K2::GN_AnimGraph)
		{
			Graph->GetNodesOfClass(Nodes);
		}
	}
	return Nodes;
}

/** Motion's displacement of Bone (-1 if it has none). */
float Moved(const TArray<FAgentBoneMotionReadback>& Motion, const TCHAR* Bone)
{
	const FAgentBoneMotionReadback* Found =
		Motion.FindByPredicate([Bone](const FAgentBoneMotionReadback& Item) { return Item.Bone == FName(Bone); });
	return Found ? Found->MaxDisplacement : -1.0f;
}

/** Names, joined by ", " (TestEqual prints strings it finds unequal, not arrays). */
FString Joined(const TArray<FName>& Names)
{
	TArray<FString> Texts;
	for (const FName Name : Names)
	{
		Texts.Add(Name.ToString());
	}
	return FString::Join(Texts, TEXT(", "));
}
} // namespace

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentPostProcessTest, "BlenderAgent.AnimGraph.PostProcess",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentPostProcessTest::RunTest(const FString& Parameters)
{
	USkeletalMesh* Mesh = AgentTest::MakeSkinnedMesh(TEXT("SK_SpringFixture"));
	if (!TestNotNull(TEXT("the fixture mesh"), Mesh))
	{
		return false;
	}
	// The level chain under gravity (as simulate_springs takes it: metres per second).
	UAgentSpringData* Springs = NewObject<UAgentSpringData>(GetTransientPackage(), NAME_None, RF_Transient);
	FAgentSpringChain& Chain = Springs->Springs.AddDefaulted_GetRef();
	Chain.Name = TEXT("hair");
	Chain.Bones = {TEXT("hair_01"), TEXT("hair_02"), TEXT("hair_tip")};
	Chain.Stiffness = 1.0;
	Chain.Drag = 0.4;
	Chain.GravityPower = 1.0;
	UAgentSpringData* Stray = NewObject<UAgentSpringData>(GetTransientPackage(), NAME_None, RF_Transient);
	Stray->Springs = Springs->Springs;
	Stray->Springs[0].Bones.Add(TEXT("tail"));

	// Refused, the mesh unchanged: each says why.
	AddExpectedMessagePlain(TEXT("MakePostProcessBlueprint: the mesh is None"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("MakePostProcessBlueprint: the spring data is None"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("has no bone 'tail'"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("has no post-process Anim Blueprint"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	TestNull(TEXT("no mesh"), UAgentAnimGraphLibrary::MakePostProcessBlueprint(nullptr, Springs));
	TestNull(TEXT("no spring data"), UAgentAnimGraphLibrary::MakePostProcessBlueprint(Mesh, nullptr));
	TestNull(TEXT("a spring bone the mesh has not got"), UAgentAnimGraphLibrary::MakePostProcessBlueprint(Mesh, Stray));
	TestTrue(TEXT("no post-process Anim Blueprint after the refusals"), Mesh->GetPostProcessAnimBlueprint() == nullptr);
	TestEqual(TEXT("nothing to play without one"), UAgentReadbackLibrary::PlayPostProcess(Mesh, nullptr, 2.0f).Num(), 0);

	// Made: ABP_SpringFixture_Post beside the mesh, Input Pose -> Spring Bones -> Output Pose, set on the mesh.
	UAnimBlueprint* Blueprint = UAgentAnimGraphLibrary::MakePostProcessBlueprint(Mesh, Springs);
	if (!TestNotNull(TEXT("made"), Blueprint))
	{
		return false;
	}
	TestEqual(TEXT("its name"), Blueprint->GetName(), FString(TEXT("ABP_SpringFixture_Post")));
	TestEqual(TEXT("in the mesh's folder"), FPackageName::GetLongPackagePath(Blueprint->GetOutermost()->GetName()),
		FPackageName::GetLongPackagePath(Mesh->GetOutermost()->GetName()));
	TestTrue(TEXT("for the mesh's skeleton"), Blueprint->TargetSkeleton == Mesh->GetSkeleton());
	TestTrue(TEXT("compiled"), Blueprint->Status == BS_UpToDate || Blueprint->Status == BS_UpToDateWithWarnings);
	TestTrue(TEXT("the mesh's post-process Anim Blueprint"), Mesh->GetPostProcessAnimBlueprint() == Blueprint->GeneratedClass);
	TestEqual(TEXT("input poses"), AnimGraphNodes<UAnimGraphNode_LinkedInputPose>(*Blueprint).Num(), 1);
	TArray<UAnimGraphNode_AgentSpringBones*> Nodes = AnimGraphNodes<UAnimGraphNode_AgentSpringBones>(*Blueprint);
	if (TestEqual(TEXT("spring nodes"), Nodes.Num(), 1))
	{
		TestTrue(TEXT("on the spring data"), Nodes[0]->Node.SpringData == Springs);
	}

	// Played: gravity bends the chain, so its tip moves; the bones before the chain's first do not.
	const TArray<FAgentBoneMotionReadback> Motion = UAgentReadbackLibrary::PlayPostProcess(Mesh, nullptr, 2.0f);
	TestEqual(TEXT("a reading for every bone"), Motion.Num(), 4);
	TestTrue(TEXT("the root not moved"), FMath::IsWithinInclusive(Moved(Motion, TEXT("root")), 0.0f, 1e-3f));
	TestTrue(TEXT("the chain's first joint not moved"), FMath::IsWithinInclusive(Moved(Motion, TEXT("hair_01")), 0.0f, 1e-3f));
	TestTrue(FString::Printf(TEXT("the tip moved over 1 cm (%f)"), Moved(Motion, TEXT("hair_tip"))),
		Moved(Motion, TEXT("hair_tip")) > 1.0f);

	// Made again: the same blueprint rebuilt, one spring node in it still.
	TestTrue(TEXT("the same blueprint"), UAgentAnimGraphLibrary::MakePostProcessBlueprint(Mesh, Springs) == Blueprint);
	TestEqual(TEXT("spring nodes after making it again"), AnimGraphNodes<UAnimGraphNode_AgentSpringBones>(*Blueprint).Num(), 1);
	TestEqual(TEXT("input poses after making it again"), AnimGraphNodes<UAnimGraphNode_LinkedInputPose>(*Blueprint).Num(), 1);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentLocomotionTest, "BlenderAgent.AnimGraph.Locomotion",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentLocomotionTest::RunTest(const FString& Parameters)
{
	USkeletalMesh* Mesh = AgentTest::MakeSkinnedMesh(TEXT("SK_StrideFixture"));
	USkeletalMesh* Other = AgentTest::MakeSkinnedMesh(TEXT("SK_OtherFixture"));
	if (!TestNotNull(TEXT("the fixture mesh"), Mesh) || !TestNotNull(TEXT("the other fixture mesh"), Other))
	{
		return false;
	}
	USkeleton* Skeleton = Mesh->GetSkeleton();
	TMap<FName, UAnimSequence*> Clips;
	Clips.Add(TEXT("Idle"), AgentTest::MakeClip(Skeleton, TEXT("A_Idle"), 1.0));
	Clips.Add(TEXT("Walk"), AgentTest::MakeClip(Skeleton, TEXT("A_Walk"), 5.0));
	Clips.Add(TEXT("Run"), AgentTest::MakeClip(Skeleton, TEXT("A_Run"), 10.0));
	TMap<FName, UAnimSequence*> NoRun = Clips;
	NoRun.Remove(TEXT("Run"));
	TMap<FName, UAnimSequence*> Jog = Clips;
	Jog.Add(TEXT("Jog"), Clips[TEXT("Run")]);
	TMap<FName, UAnimSequence*> NoneWalk = Clips;
	NoneWalk[TEXT("Walk")] = nullptr;
	TMap<FName, UAnimSequence*> Foreign = Clips;
	Foreign[TEXT("Run")] = AgentTest::MakeClip(Other->GetSkeleton(), TEXT("A_OtherRun"), 10.0);

	// Refused, nothing made: each says why.
	AddExpectedMessagePlain(TEXT("MakeLocomotionBlueprint: the skeleton is None"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("the clips must be Idle, Walk and Run"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 2);
	AddExpectedMessagePlain(TEXT("the Walk clip is None"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("the Run clip A_OtherRun is not of SK_StrideFixture_Skeleton"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("PlayLocomotion: the blueprint is None"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("ReadLocomotion: the blueprint is None"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	TestNull(TEXT("no skeleton"), UAgentAnimGraphLibrary::MakeLocomotionBlueprint(nullptr, Clips));
	TestNull(TEXT("no run"), UAgentAnimGraphLibrary::MakeLocomotionBlueprint(Skeleton, NoRun));
	TestNull(TEXT("a state too many"), UAgentAnimGraphLibrary::MakeLocomotionBlueprint(Skeleton, Jog));
	TestNull(TEXT("a None clip"), UAgentAnimGraphLibrary::MakeLocomotionBlueprint(Skeleton, NoneWalk));
	TestNull(TEXT("a clip of another skeleton"), UAgentAnimGraphLibrary::MakeLocomotionBlueprint(Skeleton, Foreign));
	TestEqual(TEXT("nothing to play without a blueprint"),
		UAgentAnimGraphLibrary::PlayLocomotion(Mesh, nullptr, {0.0f}, 1.0f).Num(), 0);
	TestTrue(TEXT("nothing to read without a blueprint"), UAgentAnimGraphLibrary::ReadLocomotion(nullptr).Machine.IsNone());

	// Made: ABP_StrideFixture_Locomotion beside the skeleton, compiled, one state machine Idle -> Walk -> Run on Speed.
	UAnimBlueprint* Blueprint = UAgentAnimGraphLibrary::MakeLocomotionBlueprint(Skeleton, Clips);
	if (!TestNotNull(TEXT("made"), Blueprint))
	{
		return false;
	}
	TestEqual(TEXT("its name"), Blueprint->GetName(), FString(TEXT("ABP_StrideFixture_Locomotion")));
	TestEqual(TEXT("in the skeleton's folder"), FPackageName::GetLongPackagePath(Blueprint->GetOutermost()->GetName()),
		FPackageName::GetLongPackagePath(Skeleton->GetOutermost()->GetName()));
	TestTrue(TEXT("for the skeleton"), Blueprint->TargetSkeleton == Skeleton);
	TestTrue(TEXT("compiled with no errors"), Blueprint->Status == BS_UpToDate || Blueprint->Status == BS_UpToDateWithWarnings);
	TestEqual(TEXT("state machines"), AnimGraphNodes<UAnimGraphNode_StateMachine>(*Blueprint).Num(), 1);
	const FAgentLocomotionReadback Read = UAgentAnimGraphLibrary::ReadLocomotion(Blueprint);
	TestEqual(TEXT("the machine"), Read.Machine, FName(TEXT("Locomotion")));
	TestTrue(TEXT("compiled, as read"), Read.bCompiled);
	TestEqual(TEXT("the 3 states"), Joined(Read.States), FString(TEXT("Idle, Walk, Run")));
	TestEqual(TEXT("each state's clip"), FString::Join(Read.Clips, TEXT(", ")),
		FString::Join(TArray<FString>({Clips[TEXT("Idle")]->GetPathName(), Clips[TEXT("Walk")]->GetPathName(),
						  Clips[TEXT("Run")]->GetPathName()}),
			TEXT(", ")));
	TArray<FString> Rules;
	for (const FAgentLocomotionTransition& Transition : Read.Transitions)
	{
		Rules.Add(FString::Printf(TEXT("%s->%s: %s"), *Transition.FromState.ToString(), *Transition.ToState.ToString(), *Transition.Rule));
		TestEqual(TEXT("a 0.2 s blend"), Transition.Blend, 0.2f);
	}
	TestEqual(TEXT("the transitions"), FString::Join(Rules, TEXT("; ")),
		FString(TEXT("Idle->Walk: Speed > 10; Walk->Idle: Speed < 10; Walk->Run: Speed > 300; Run->Walk: Speed < 300")));

	// Played from rest for 1 s at each speed: the state the thresholds pick.
	const TArray<FName> States = UAgentAnimGraphLibrary::PlayLocomotion(Mesh, Blueprint, {0.0f, 9.0f, 11.0f, 299.0f, 301.0f, 1000.0f}, 1.0f);
	TestEqual(TEXT("the states at 0, 9, 11, 299, 301 and 1000 cm/s"), Joined(States), FString(TEXT("Idle, Idle, Walk, Walk, Run, Run")));
	// A speed that is not a finite number: refused, nothing played.
	AddExpectedMessagePlain(TEXT("PlayLocomotion: speed 1 is not a finite number"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 2);
	TestEqual(TEXT("a NaN speed refused"),
		UAgentAnimGraphLibrary::PlayLocomotion(Mesh, Blueprint, {0.0f, std::numeric_limits<float>::quiet_NaN()}, 1.0f).Num(), 0);
	TestEqual(TEXT("an infinite speed refused"),
		UAgentAnimGraphLibrary::PlayLocomotion(Mesh, Blueprint, {0.0f, std::numeric_limits<float>::infinity()}, 1.0f).Num(), 0);

	// Made again: the same blueprint rebuilt, one state machine of 3 states still.
	TestTrue(TEXT("the same blueprint"), UAgentAnimGraphLibrary::MakeLocomotionBlueprint(Skeleton, Clips) == Blueprint);
	TestEqual(TEXT("state machines after making it again"), AnimGraphNodes<UAnimGraphNode_StateMachine>(*Blueprint).Num(), 1);
	TestEqual(TEXT("states after making it again"), Joined(UAgentAnimGraphLibrary::ReadLocomotion(Blueprint).States),
		FString(TEXT("Idle, Walk, Run")));
	return true;
}

#endif
