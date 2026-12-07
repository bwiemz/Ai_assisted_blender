// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentAnimGraphLibrary.h"

#include "AgentSpringData.h"
#include "AnimGraphNode_AgentSpringBones.h"
#include "AnimGraphNode_LinkedInputPose.h"
#include "AnimGraphNode_Root.h"
#include "Animation/AnimBlueprint.h"
#include "Animation/AnimInstance.h"
#include "AssetRegistry/AssetRegistryModule.h"
#include "EdGraph/EdGraph.h"
#include "EdGraphSchema_K2.h"
#include "Engine/SkeletalMesh.h"
#include "Factories/AnimBlueprintFactory.h"
#include "Kismet2/BlueprintEditorUtils.h"
#include "Kismet2/KismetEditorUtilities.h"
#include "Misc/FeedbackContext.h"
#include "Misc/PackageName.h"
#include "UObject/Package.h"

DEFINE_LOG_CATEGORY_STATIC(LogAgentAnimGraph, Log, All);

namespace
{
/** Blueprint's AnimGraph, or None. */
UEdGraph* FindAnimGraph(const UAnimBlueprint& Blueprint)
{
	for (UEdGraph* Graph : Blueprint.FunctionGraphs)
	{
		if (Graph && Graph->GetFName() == UEdGraphSchema_K2::GN_AnimGraph)
		{
			return Graph;
		}
	}
	return nullptr;
}

/** A new node of NodeType in Graph, X across. */
template <typename NodeType>
NodeType* Spawn(UEdGraph& Graph, int32 X)
{
	FGraphNodeCreator<NodeType> Creator(Graph);
	NodeType* Node = Creator.CreateNode();
	Node->NodePosX = X;
	Node->NodePosY = 0;
	Creator.Finalize();
	return Node;
}

/** From's pose into To's pin Input, through the space conversion Unreal's schema puts between them. */
bool Connect(UEdGraphNode& From, UEdGraphNode& To, FName Input)
{
	UEdGraphPin* Out = From.FindPin(TEXT("Pose"), EGPD_Output);
	UEdGraphPin* In = To.FindPin(Input, EGPD_Input);
	return Out && In && From.GetSchema()->TryCreateConnection(Out, In);
}

/** The first bone of Springs Mesh has not got, as "'bone' (where)", or empty. */
FString MissingBone(const USkeletalMesh& Mesh, const UAgentSpringData& Springs)
{
	const FReferenceSkeleton& Bones = Mesh.GetRefSkeleton();
	for (const FAgentSpringChain& Chain : Springs.Springs)
	{
		for (const FName Bone : Chain.Bones)
		{
			if (Bones.FindBoneIndex(Bone) == INDEX_NONE)
			{
				return FString::Printf(TEXT("'%s' (spring '%s')"), *Bone.ToString(), *Chain.Name.ToString());
			}
		}
	}
	for (int32 Index = 0; Index < Springs.Colliders.Num(); ++Index)
	{
		if (Bones.FindBoneIndex(Springs.Colliders[Index].Bone) == INDEX_NONE)
		{
			return FString::Printf(TEXT("'%s' (collider %d)"), *Springs.Colliders[Index].Bone.ToString(), Index);
		}
	}
	return FString();
}
} // namespace

UAnimBlueprint* UAgentAnimGraphLibrary::MakePostProcessBlueprint(USkeletalMesh* Mesh, UAgentSpringData* Springs)
{
	if (!Mesh)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakePostProcessBlueprint: the mesh is None"));
		return nullptr;
	}
	if (!Springs)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakePostProcessBlueprint: the spring data is None"));
		return nullptr;
	}
	USkeleton* Skeleton = Mesh->GetSkeleton();
	if (!Skeleton)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakePostProcessBlueprint: %s has no skeleton"), *Mesh->GetName());
		return nullptr;
	}
	const FString Missing = MissingBone(*Mesh, *Springs);
	if (!Missing.IsEmpty())
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakePostProcessBlueprint: %s has no bone %s"), *Mesh->GetName(), *Missing);
		return nullptr;
	}
	FString Base = Mesh->GetName();
	Base.RemoveFromStart(TEXT("SK_"), ESearchCase::CaseSensitive);
	const FString Name = FString::Printf(TEXT("ABP_%s_Post"), *Base);
	const FString PackageName = FPackageName::GetLongPackagePath(Mesh->GetOutermost()->GetName()) / Name;
	const FString ObjectPath = PackageName + TEXT(".") + Name;
	UObject* Existing = FindObject<UObject>(nullptr, *ObjectPath);
	if (!Existing && FPackageName::DoesPackageExist(PackageName))
	{
		Existing = LoadObject<UObject>(nullptr, *ObjectPath, nullptr, LOAD_NoWarn | LOAD_Quiet);
	}
	UAnimBlueprint* Blueprint = Cast<UAnimBlueprint>(Existing);
	if (Existing && !Blueprint)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakePostProcessBlueprint: %s is a %s, not an Anim Blueprint"), *ObjectPath,
			*Existing->GetClass()->GetName());
		return nullptr;
	}
	if (!Blueprint)
	{
		UAnimBlueprintFactory* Factory = NewObject<UAnimBlueprintFactory>();
		Factory->TargetSkeleton = Skeleton;
		Factory->ParentClass = UAnimInstance::StaticClass();
		Factory->BlueprintType = BPTYPE_Normal;
		Factory->PreviewSkeletalMesh = Mesh;
		Blueprint = Cast<UAnimBlueprint>(Factory->FactoryCreateNew(UAnimBlueprint::StaticClass(), CreatePackage(*PackageName),
			*Name, RF_Public | RF_Standalone | RF_Transactional, nullptr, GWarn));
		if (!Blueprint)
		{
			UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakePostProcessBlueprint: Unreal made no Anim Blueprint at %s"), *ObjectPath);
			return nullptr;
		}
		FAssetRegistryModule::AssetCreated(Blueprint);
	}
	else
	{
		Blueprint->Modify();
		Blueprint->TargetSkeleton = Skeleton;
	}

	UEdGraph* Graph = FindAnimGraph(*Blueprint);
	TArray<UAnimGraphNode_Root*> Roots;
	if (Graph)
	{
		for (UEdGraphNode* Node : TArray<UEdGraphNode*>(Graph->Nodes))
		{
			if (Node && !Node->IsA<UAnimGraphNode_Root>())
			{
				FBlueprintEditorUtils::RemoveNode(Blueprint, Node, /*bDontRecompile=*/true);
			}
		}
		Graph->GetNodesOfClass(Roots);
	}
	if (Roots.Num() != 1)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakePostProcessBlueprint: %s has no AnimGraph with one Output Pose"), *ObjectPath);
		return nullptr;
	}
	UAnimGraphNode_LinkedInputPose* Input = Spawn<UAnimGraphNode_LinkedInputPose>(*Graph, -800);
	UAnimGraphNode_AgentSpringBones* Spring = Spawn<UAnimGraphNode_AgentSpringBones>(*Graph, -400);
	Spring->Node.SpringData = Springs;
	if (!Connect(*Input, *Spring, TEXT("ComponentPose")) || !Connect(*Spring, *Roots[0], TEXT("Result")))
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakePostProcessBlueprint: %s: Unreal's schema refused to wire the AnimGraph"),
			*ObjectPath);
		return nullptr;
	}
	FBlueprintEditorUtils::MarkBlueprintAsStructurallyModified(Blueprint);
	FKismetEditorUtilities::CompileBlueprint(Blueprint);
	if (Blueprint->Status == BS_Error || !Blueprint->GeneratedClass)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakePostProcessBlueprint: %s does not compile (its errors are in the log above)"),
			*ObjectPath);
		return nullptr;
	}
	Mesh->Modify();
	Mesh->SetPostProcessAnimBlueprint(TSubclassOf<UAnimInstance>(Blueprint->GeneratedClass.Get()));
	UE_LOG(LogAgentAnimGraph, Display, TEXT("MakePostProcessBlueprint: %s runs %d spring(s) on %s"), *ObjectPath,
		Springs->Springs.Num(), *Mesh->GetName());
	return Blueprint;
}
