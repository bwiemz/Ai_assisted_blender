// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentAnimGraphLibrary.h"

#include "AgentSpringData.h"
#include "AnimGraphNode_AgentSpringBones.h"
#include "AnimGraphNode_LinkedInputPose.h"
#include "AnimGraphNode_Root.h"
#include "AnimGraphNode_SequencePlayer.h"
#include "AnimGraphNode_StateMachine.h"
#include "AnimGraphNode_StateResult.h"
#include "AnimGraphNode_TransitionResult.h"
#include "AnimStateEntryNode.h"
#include "AnimStateNode.h"
#include "AnimStateTransitionNode.h"
#include "Animation/AnimBlueprint.h"
#include "Animation/AnimBlueprintGeneratedClass.h"
#include "Animation/AnimInstance.h"
#include "Animation/AnimSequence.h"
#include "Animation/Skeleton.h"
#include "AnimationStateGraph.h"
#include "AnimationStateMachineGraph.h"
#include "AnimationTransitionGraph.h"
#include "AssetRegistry/AssetRegistryModule.h"
#include "Components/SkeletalMeshComponent.h"
#include "EdGraph/EdGraph.h"
#include "EdGraphSchema_K2.h"
#include "Engine/SkeletalMesh.h"
#include "Factories/AnimBlueprintFactory.h"
#include "K2Node_CallFunction.h"
#include "K2Node_VariableGet.h"
#include "Kismet/KismetMathLibrary.h"
#include "Kismet2/BlueprintEditorUtils.h"
#include "Kismet2/KismetEditorUtilities.h"
#include "Misc/FeedbackContext.h"
#include "Misc/PackageName.h"
#include "PreviewScene.h"
#include "UObject/Package.h"
#include "UObject/UnrealType.h"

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

/** A new node of NodeType in Graph at (X, Y), Setup run on it before it is finalized (its pins made). */
template <typename NodeType>
NodeType* Spawn(UEdGraph& Graph, int32 X, int32 Y = 0, TFunctionRef<void(NodeType&)> Setup = [](NodeType&) {})
{
	FGraphNodeCreator<NodeType> Creator(Graph);
	NodeType* Node = Creator.CreateNode();
	Node->NodePosX = X;
	Node->NodePosY = Y;
	Setup(*Node);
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
/** The locomotion state machine's name, its Speed variable, and its states in order. */
const FName LocomotionMachine(TEXT("Locomotion"));
const FName SpeedVariable(TEXT("Speed"));
constexpr const TCHAR* LocomotionStates[] = {TEXT("Idle"), TEXT("Walk"), TEXT("Run")};
constexpr int32 NumLocomotionStates = UE_ARRAY_COUNT(LocomotionStates);
/** Speeds (cm/s) between Idle and Walk, and between Walk and Run; each transition's cross-fade (seconds). */
constexpr double WalkSpeed = 10.0;
constexpr double RunSpeed = 300.0;
constexpr float LocomotionBlend = 0.2f;

/** Name without a leading Prefix and a trailing Suffix (case-sensitive). */
FString Stem(const FString& Name, const TCHAR* Prefix, const TCHAR* Suffix)
{
	FString Result = Name;
	Result.RemoveFromStart(Prefix, ESearchCase::CaseSensitive);
	Result.RemoveFromEnd(Suffix, ESearchCase::CaseSensitive);
	return Result;
}

/** Number as a rule writes it: an integral one with no decimals. */
FString RuleNumber(double Number)
{
	const double Rounded = FMath::RoundToDouble(Number);
	return FMath::IsNearlyEqual(Number, Rounded) ? FString::Printf(TEXT("%lld"), static_cast<long long>(Rounded))
		: FString::SanitizeFloat(Number);
}

/** The Anim Blueprint at Folder/Name for Skeleton, as it is or newly made (Preview its preview mesh, may be None);
 * None with a warning from Caller for an asset of another kind there, or none made. */
UAnimBlueprint* FindOrMakeAnimBlueprint(USkeleton& Skeleton, USkeletalMesh* Preview, const FString& Folder, const FString& Name,
	const TCHAR* Caller)
{
	const FString PackageName = Folder / Name;
	const FString ObjectPath = PackageName + TEXT(".") + Name;
	UObject* Existing = FindObject<UObject>(nullptr, *ObjectPath);
	if (!Existing && FPackageName::DoesPackageExist(PackageName))
	{
		Existing = LoadObject<UObject>(nullptr, *ObjectPath, nullptr, LOAD_NoWarn | LOAD_Quiet);
	}
	UAnimBlueprint* Blueprint = Cast<UAnimBlueprint>(Existing);
	if (Existing && !Blueprint)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("%s: %s is a %s, not an Anim Blueprint"), Caller, *ObjectPath,
			*Existing->GetClass()->GetName());
		return nullptr;
	}
	if (Blueprint)
	{
		Blueprint->Modify();
		Blueprint->TargetSkeleton = &Skeleton;
		return Blueprint;
	}
	UAnimBlueprintFactory* Factory = NewObject<UAnimBlueprintFactory>();
	Factory->TargetSkeleton = &Skeleton;
	Factory->ParentClass = UAnimInstance::StaticClass();
	Factory->BlueprintType = BPTYPE_Normal;
	Factory->PreviewSkeletalMesh = Preview;
	Blueprint = Cast<UAnimBlueprint>(Factory->FactoryCreateNew(UAnimBlueprint::StaticClass(), CreatePackage(*PackageName), *Name,
		RF_Public | RF_Standalone | RF_Transactional, nullptr, GWarn));
	if (!Blueprint)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("%s: Unreal made no Anim Blueprint at %s"), Caller, *ObjectPath);
		return nullptr;
	}
	FAssetRegistryModule::AssetCreated(Blueprint);
	return Blueprint;
}

/** Blueprint's AnimGraph emptied but for its Output Pose: that node, or None with a warning from Caller. */
UAnimGraphNode_Root* ClearAnimGraph(UAnimBlueprint& Blueprint, const TCHAR* Caller)
{
	UEdGraph* Graph = FindAnimGraph(Blueprint);
	TArray<UAnimGraphNode_Root*> Roots;
	if (Graph)
	{
		for (UEdGraphNode* Node : TArray<UEdGraphNode*>(Graph->Nodes))
		{
			if (Node && !Node->IsA<UAnimGraphNode_Root>())
			{
				FBlueprintEditorUtils::RemoveNode(&Blueprint, Node, /*bDontRecompile=*/true);
			}
		}
		Graph->GetNodesOfClass(Roots);
	}
	if (Roots.Num() != 1)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("%s: %s has no AnimGraph with one Output Pose"), Caller, *Blueprint.GetPathName());
		return nullptr;
	}
	return Roots[0];
}

/** Blueprint compiled: whether it compiled with no errors (else a warning from Caller). */
bool Compile(UAnimBlueprint& Blueprint, const TCHAR* Caller)
{
	FBlueprintEditorUtils::MarkBlueprintAsStructurallyModified(&Blueprint);
	FKismetEditorUtilities::CompileBlueprint(&Blueprint);
	if (Blueprint.Status == BS_Error || !Blueprint.GeneratedClass)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("%s: %s does not compile (its errors are in the log above)"), Caller,
			*Blueprint.GetPathName());
		return false;
	}
	return true;
}

/** Blueprint's float (double) variable Name, made if it has none and retyped if it is of another type. */
void EnsureRealVariable(UBlueprint& Blueprint, FName Name)
{
	const FEdGraphPinType Real(UEdGraphSchema_K2::PC_Real, UEdGraphSchema_K2::PC_Double, nullptr, EPinContainerType::None, false,
		FEdGraphTerminalType());
	const int32 Index = FBlueprintEditorUtils::FindNewVariableIndex(&Blueprint, Name);
	if (Index == INDEX_NONE)
	{
		FBlueprintEditorUtils::AddMemberVariable(&Blueprint, Name, Real, TEXT("0.0"));
	}
	else if (Blueprint.NewVariables[Index].VarType != Real)
	{
		FBlueprintEditorUtils::ChangeMemberVariableType(&Blueprint, Name, Real);
	}
}

/** Graph's rule node of Transition: Speed compared (Comparison, a UKismetMathLibrary function) with Threshold, into
 * its result. Whether the schema wired it. */
bool WireRule(UAnimStateTransitionNode& Transition, FName Comparison, double Threshold)
{
	UAnimationTransitionGraph* Graph = Cast<UAnimationTransitionGraph>(Transition.BoundGraph);
	UAnimGraphNode_TransitionResult* Result = Graph ? Graph->GetResultNode() : nullptr;
	const UFunction* Function = UKismetMathLibrary::StaticClass()->FindFunctionByName(Comparison);
	if (!Result || !Function)
	{
		return false;
	}
	UK2Node_VariableGet* Speed = Spawn<UK2Node_VariableGet>(*Graph, -400, 0,
		[](UK2Node_VariableGet& Node) { Node.VariableReference.SetSelfMember(SpeedVariable); });
	UK2Node_CallFunction* Compare =
		Spawn<UK2Node_CallFunction>(*Graph, -200, 0, [Function](UK2Node_CallFunction& Node) { Node.SetFromFunction(Function); });
	UEdGraphPin* Value = Speed->FindPin(SpeedVariable, EGPD_Output);
	UEdGraphPin* A = Compare->FindPin(TEXT("A"), EGPD_Input);
	UEdGraphPin* B = Compare->FindPin(TEXT("B"), EGPD_Input);
	UEdGraphPin* Out = Compare->FindPin(TEXT("ReturnValue"), EGPD_Output);
	UEdGraphPin* Enter = Result->FindPin(TEXT("bCanEnterTransition"), EGPD_Input);
	if (!Value || !A || !B || !Out || !Enter)
	{
		return false;
	}
	const UEdGraphSchema* Schema = Graph->GetSchema();
	Schema->TrySetDefaultValue(*B, FString::SanitizeFloat(Threshold));
	return Schema->TryCreateConnection(Value, A) && Schema->TryCreateConnection(Out, Enter);
}

/** Transition's rule as "Speed > 10" (its comparison's and its threshold's), or empty for a rule of another shape. */
FString ReadRule(const UAnimStateTransitionNode& Transition)
{
	const UAnimationTransitionGraph* Graph = Cast<UAnimationTransitionGraph>(Transition.BoundGraph);
	UAnimGraphNode_TransitionResult* Result = Graph ? const_cast<UAnimationTransitionGraph*>(Graph)->GetResultNode() : nullptr;
	const UEdGraphPin* Enter = Result ? Result->FindPin(TEXT("bCanEnterTransition"), EGPD_Input) : nullptr;
	const UK2Node_CallFunction* Compare =
		Enter && Enter->LinkedTo.Num() == 1 ? Cast<UK2Node_CallFunction>(Enter->LinkedTo[0]->GetOwningNode()) : nullptr;
	if (!Compare)
	{
		return FString();
	}
	const FName Function = Compare->FunctionReference.GetMemberName();
	const TCHAR* Operator = Function == GET_FUNCTION_NAME_CHECKED(UKismetMathLibrary, Greater_DoubleDouble) ? TEXT(">")
		: Function == GET_FUNCTION_NAME_CHECKED(UKismetMathLibrary, Less_DoubleDouble)                    ? TEXT("<")
																										   : nullptr;
	const UEdGraphPin* A = Compare->FindPin(TEXT("A"), EGPD_Input);
	const UEdGraphPin* B = Compare->FindPin(TEXT("B"), EGPD_Input);
	const UK2Node_VariableGet* Speed =
		A && A->LinkedTo.Num() == 1 ? Cast<UK2Node_VariableGet>(A->LinkedTo[0]->GetOwningNode()) : nullptr;
	if (!Operator || !B || !B->LinkedTo.IsEmpty() || !Speed)
	{
		return FString();
	}
	return FString::Printf(TEXT("%s %s %s"), *Speed->VariableReference.GetMemberName().ToString(), Operator,
		*RuleNumber(FCString::Atod(*B->DefaultValue)));
}

/** Blueprint's first state machine node, or None. */
UAnimGraphNode_StateMachine* FindStateMachine(const UAnimBlueprint& Blueprint)
{
	UEdGraph* Graph = FindAnimGraph(Blueprint);
	TArray<UAnimGraphNode_StateMachine*> Machines;
	if (Graph)
	{
		Graph->GetNodesOfClass(Machines);
	}
	return Machines.IsEmpty() ? nullptr : Machines[0];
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
	const TCHAR* Caller = TEXT("MakePostProcessBlueprint");
	const FString Name = FString::Printf(TEXT("ABP_%s_Post"), *Stem(Mesh->GetName(), TEXT("SK_"), TEXT("")));
	UAnimBlueprint* Blueprint =
		FindOrMakeAnimBlueprint(*Skeleton, Mesh, FPackageName::GetLongPackagePath(Mesh->GetOutermost()->GetName()), Name, Caller);
	UAnimGraphNode_Root* Root = Blueprint ? ClearAnimGraph(*Blueprint, Caller) : nullptr;
	if (!Root)
	{
		return nullptr;
	}
	UEdGraph* Graph = Root->GetGraph();
	UAnimGraphNode_LinkedInputPose* Input = Spawn<UAnimGraphNode_LinkedInputPose>(*Graph, -800);
	UAnimGraphNode_AgentSpringBones* Spring = Spawn<UAnimGraphNode_AgentSpringBones>(*Graph, -400);
	Spring->Node.SpringData = Springs;
	if (!Connect(*Input, *Spring, TEXT("ComponentPose")) || !Connect(*Spring, *Root, TEXT("Result")))
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakePostProcessBlueprint: %s: Unreal's schema refused to wire the AnimGraph"),
			*Blueprint->GetPathName());
		return nullptr;
	}
	if (!Compile(*Blueprint, Caller))
	{
		return nullptr;
	}
	Mesh->Modify();
	Mesh->SetPostProcessAnimBlueprint(TSubclassOf<UAnimInstance>(Blueprint->GeneratedClass.Get()));
	UE_LOG(LogAgentAnimGraph, Display, TEXT("MakePostProcessBlueprint: %s runs %d spring(s) on %s"), *Blueprint->GetPathName(),
		Springs->Springs.Num(), *Mesh->GetName());
	return Blueprint;
}


UAnimBlueprint* UAgentAnimGraphLibrary::MakeLocomotionBlueprint(USkeleton* Skeleton, const TMap<FName, UAnimSequence*>& Clips)
{
	const TCHAR* Caller = TEXT("MakeLocomotionBlueprint");
	if (!Skeleton)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakeLocomotionBlueprint: the skeleton is None"));
		return nullptr;
	}
	TArray<FString> Keys;
	for (const TPair<FName, UAnimSequence*>& Pair : Clips)
	{
		Keys.Add(Pair.Key.ToString());
	}
	bool bStates = Clips.Num() == NumLocomotionStates;
	for (const TCHAR* State : LocomotionStates)
	{
		bStates = bStates && Clips.Contains(State);
	}
	if (!bStates)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakeLocomotionBlueprint: the clips must be Idle, Walk and Run, not %s"),
			*FString::Join(Keys, TEXT(", ")));
		return nullptr;
	}
	for (const TCHAR* State : LocomotionStates)
	{
		const UAnimSequence* Clip = Clips[State];
		if (!Clip)
		{
			UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakeLocomotionBlueprint: the %s clip is None"), State);
			return nullptr;
		}
		if (Clip->GetSkeleton() != Skeleton)
		{
			UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakeLocomotionBlueprint: the %s clip %s is not of %s"), State, *Clip->GetName(),
				*Skeleton->GetName());
			return nullptr;
		}
	}
	const FString Name = FString::Printf(TEXT("ABP_%s_Locomotion"), *Stem(Skeleton->GetName(), TEXT("SK_"), TEXT("_Skeleton")));
	UAnimBlueprint* Blueprint = FindOrMakeAnimBlueprint(*Skeleton, Skeleton->GetPreviewMesh(),
		FPackageName::GetLongPackagePath(Skeleton->GetOutermost()->GetName()), Name, Caller);
	UAnimGraphNode_Root* Root = Blueprint ? ClearAnimGraph(*Blueprint, Caller) : nullptr;
	if (!Root)
	{
		return nullptr;
	}
	EnsureRealVariable(*Blueprint, SpeedVariable);

	// The machine, into the Output Pose; its states, each playing its clip; Idle first.
	UAnimGraphNode_StateMachine* Machine = Spawn<UAnimGraphNode_StateMachine>(*Root->GetGraph(), -400);
	UAnimationStateMachineGraph* MachineGraph = Machine->EditorStateMachineGraph;
	bool bWired = MachineGraph && MachineGraph->EntryNode && Connect(*Machine, *Root, TEXT("Result"));
	if (bWired)
	{
		FBlueprintEditorUtils::RenameGraph(MachineGraph, LocomotionMachine.ToString());
	}
	TArray<UAnimStateNode*> States;
	for (int32 Index = 0; bWired && Index < NumLocomotionStates; ++Index)
	{
		UAnimStateNode* State = Spawn<UAnimStateNode>(*MachineGraph, 300 * (Index + 1));
		UAnimationStateGraph* StateGraph = Cast<UAnimationStateGraph>(State->BoundGraph);
		UAnimGraphNode_StateResult* Result = StateGraph ? StateGraph->GetResultNode() : nullptr;
		if (!Result)
		{
			bWired = false;
			break;
		}
		FBlueprintEditorUtils::RenameGraph(StateGraph, LocomotionStates[Index]);
		UAnimGraphNode_SequencePlayer* Player = Spawn<UAnimGraphNode_SequencePlayer>(*StateGraph, -300);
		Player->SetAnimationAsset(Clips[LocomotionStates[Index]]);
		bWired = Connect(*Player, *Result, TEXT("Result"));
		States.Add(State);
	}
	bWired = bWired && MachineGraph->GetSchema()->TryCreateConnection(MachineGraph->EntryNode->GetOutputPin(), States[0]->GetInputPin());

	// Idle <-> Walk at WalkSpeed, Walk <-> Run at RunSpeed.
	struct FLink
	{
		int32 From;
		int32 To;
		FName Comparison;
		double Threshold;
	};
	const FLink Links[] = {
		{0, 1, GET_FUNCTION_NAME_CHECKED(UKismetMathLibrary, Greater_DoubleDouble), WalkSpeed},
		{1, 0, GET_FUNCTION_NAME_CHECKED(UKismetMathLibrary, Less_DoubleDouble), WalkSpeed},
		{1, 2, GET_FUNCTION_NAME_CHECKED(UKismetMathLibrary, Greater_DoubleDouble), RunSpeed},
		{2, 1, GET_FUNCTION_NAME_CHECKED(UKismetMathLibrary, Less_DoubleDouble), RunSpeed},
	};
	for (int32 Index = 0; bWired && Index < static_cast<int32>(UE_ARRAY_COUNT(Links)); ++Index)
	{
		const FLink& Link = Links[Index];
		UAnimStateTransitionNode* Transition = Spawn<UAnimStateTransitionNode>(*MachineGraph, 150 + 300 * Link.From, 200 * (Index + 1));
		Transition->CreateConnections(States[Link.From], States[Link.To]);
		Transition->CrossfadeDuration = LocomotionBlend;
		bWired = WireRule(*Transition, Link.Comparison, Link.Threshold);
	}
	if (!bWired)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("MakeLocomotionBlueprint: %s: Unreal's schema refused to wire the state machine"),
			*Blueprint->GetPathName());
		return nullptr;
	}
	if (!Compile(*Blueprint, Caller))
	{
		return nullptr;
	}
	UE_LOG(LogAgentAnimGraph, Display, TEXT("MakeLocomotionBlueprint: %s plays %s, %s and %s"), *Blueprint->GetPathName(),
		*Clips[LocomotionStates[0]]->GetName(), *Clips[LocomotionStates[1]]->GetName(), *Clips[LocomotionStates[2]]->GetName());
	return Blueprint;
}

FAgentLocomotionReadback UAgentAnimGraphLibrary::ReadLocomotion(UAnimBlueprint* Blueprint)
{
	FAgentLocomotionReadback Read;
	if (!Blueprint)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("ReadLocomotion: the blueprint is None"));
		return Read;
	}
	Read.bCompiled = (Blueprint->Status == BS_UpToDate || Blueprint->Status == BS_UpToDateWithWarnings) && Blueprint->GeneratedClass;
	const UAnimGraphNode_StateMachine* Machine = FindStateMachine(*Blueprint);
	const UAnimationStateMachineGraph* MachineGraph = Machine ? Machine->EditorStateMachineGraph.Get() : nullptr;
	if (!MachineGraph)
	{
		return Read;
	}
	Read.Machine = MachineGraph->GetFName();
	for (UEdGraphNode* Node : MachineGraph->Nodes)
	{
		if (const UAnimStateNode* State = Cast<UAnimStateNode>(Node))
		{
			Read.States.Add(FName(State->GetStateName()));
			TArray<UAnimGraphNode_SequencePlayer*> Players;
			if (State->BoundGraph)
			{
				State->BoundGraph->GetNodesOfClass(Players);
			}
			const UAnimationAsset* Clip = Players.Num() == 1 ? Players[0]->GetAnimationAsset() : nullptr;
			Read.Clips.Add(Clip ? Clip->GetPathName() : FString());
		}
	}
	for (UEdGraphNode* Node : MachineGraph->Nodes)
	{
		if (const UAnimStateTransitionNode* Transition = Cast<UAnimStateTransitionNode>(Node))
		{
			const UAnimStateNodeBase* From = Transition->GetPreviousState();
			const UAnimStateNodeBase* To = Transition->GetNextState();
			FAgentLocomotionTransition& Item = Read.Transitions.AddDefaulted_GetRef();
			Item.FromState = From ? FName(From->GetStateName()) : NAME_None;
			Item.ToState = To ? FName(To->GetStateName()) : NAME_None;
			Item.Rule = ReadRule(*Transition);
			Item.Blend = Transition->CrossfadeDuration;
		}
	}
	return Read;
}

TArray<FName> UAgentAnimGraphLibrary::PlayLocomotion(USkeletalMesh* Mesh, UAnimBlueprint* Blueprint, const TArray<float>& Speeds,
	float Seconds)
{
	TArray<FName> States;
	if (!Mesh)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("PlayLocomotion: the mesh is None"));
		return States;
	}
	if (!Blueprint)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("PlayLocomotion: the blueprint is None"));
		return States;
	}
	if (Blueprint->TargetSkeleton != Mesh->GetSkeleton())
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("PlayLocomotion: %s is not for %s's skeleton"), *Blueprint->GetName(), *Mesh->GetName());
		return States;
	}
	UClass* Class = Blueprint->GeneratedClass;
	const FDoubleProperty* Speed = Class ? FindFProperty<FDoubleProperty>(Class, SpeedVariable) : nullptr;
	if (!Class || Blueprint->Status == BS_Error || !Speed)
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("PlayLocomotion: %s is not compiled, or has no float Speed variable"),
			*Blueprint->GetName());
		return States;
	}
	if (!(Seconds > 0.0f && Seconds <= 60.0f))
	{
		UE_LOG(LogAgentAnimGraph, Warning, TEXT("PlayLocomotion: the seconds must be above 0 and at most 60, not %f"), Seconds);
		return States;
	}
	for (int32 Index = 0; Index < Speeds.Num(); ++Index)
	{
		if (!FMath::IsFinite(Speeds[Index]))
		{
			UE_LOG(LogAgentAnimGraph, Warning, TEXT("PlayLocomotion: speed %d is not a finite number (%f)"), Index,
				Speeds[Index]);
			return States;
		}
	}
	FPreviewScene Scene(FPreviewScene::ConstructionValues().SetEditor(true).ShouldSimulatePhysics(false));
	const int32 Updates = FMath::Max(1, FMath::RoundToInt32(Seconds * 60.0f));
	for (const float Value : Speeds)
	{
		USkeletalMeshComponent* Component = NewObject<USkeletalMeshComponent>(GetTransientPackage(), NAME_None, RF_Transient);
		Component->bDisableClothSimulation = true;
		Component->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
		Component->SetSkeletalMeshAsset(Mesh);
		Component->SetAnimationMode(EAnimationMode::AnimationBlueprint);
		Component->SetAnimInstanceClass(Class);
		Scene.AddComponent(Component, FTransform::Identity);
		UAnimInstance* Instance = Component->GetAnimInstance();
		const int32 MachineIndex = Instance ? Instance->GetStateMachineIndex(LocomotionMachine) : INDEX_NONE;
		if (MachineIndex == INDEX_NONE)
		{
			UE_LOG(LogAgentAnimGraph, Warning, TEXT("PlayLocomotion: %s has no %s state machine"), *Blueprint->GetName(),
				*LocomotionMachine.ToString());
			Scene.RemoveComponent(Component);
			return TArray<FName>();
		}
		Speed->SetPropertyValue_InContainer(Instance, Value);
		for (int32 Update = 0; Update < Updates; ++Update)
		{
			Component->TickAnimation(Seconds / Updates, false);
			Component->RefreshBoneTransforms();
		}
		States.Add(Instance->GetCurrentStateName(MachineIndex));
		Scene.RemoveComponent(Component);
	}
	return States;
}
