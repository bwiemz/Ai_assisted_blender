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
#include "EdGraph/EdGraph.h"
#include "EdGraphSchema_K2.h"
#include "Engine/SkeletalMesh.h"
#include "Misc/AutomationTest.h"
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

#endif
