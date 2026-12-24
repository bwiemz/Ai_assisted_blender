// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AnimNode_AgentSpringBones.h"

#include "Animation/AnimInstanceProxy.h"
#include "AnimationRuntime.h"
#include "BonePose.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(AnimNode_AgentSpringBones)

namespace AgentSprings
{
// Blender's thresholds (in metres there), in centimetres.
constexpr double Tiny = 1e-10;		  // A length that is none (Blender: 1e-12 m).
constexpr double TinySquared = 1e-14; // Blender: 1e-18 m^2.
constexpr double Overlap = 1e-7;	  // How far into a collider counts as in (Blender: 1e-9 m).
constexpr double NoLength = 1e-4;	  // A joint this short has no direction (Blender: 1e-6 m).
constexpr int32 CollisionRounds = 4;  // A capsule's closest point moves as the tail does: a few rounds settle it.

static FVector ClosestOnSegment(const FVector& P, const FVector& A, const FVector& B)
{
	const FVector Axis = B - A;
	const double Length2 = Axis.SizeSquared();
	const double T = Length2 < TinySquared ? 0.0 : FMath::Clamp(((P - A) | Axis) / Length2, 0.0, 1.0);
	return A + T * Axis;
}

/** The point nearest Tail that is Length from Head and Reach from Center (on the circle where the two spheres cut),
 * or, if they do not cut, Tail pushed straight out of the second and put back at its length. */
static FVector OutOfSphere(const FVector& Head, double Length, const FVector& Tail, const FVector& Center, double Reach,
	const FVector& Fallback)
{
	const FVector ToCenter = Center - Head;
	const double Distance = ToCenter.Size();
	if (Distance < Tiny || Distance >= Length + Reach || Distance <= FMath::Abs(Length - Reach))
	{
		const FVector Away = Tail - Center;
		const double AwayNorm = Away.Size();
		const FVector Pushed = Center + (AwayNorm > Tiny ? Away / AwayNorm : Fallback) * Reach;
		const FVector Offset = Pushed - Head;
		const double OffsetNorm = Offset.Size();
		return Head + (OffsetNorm > Tiny ? Offset / OffsetNorm : Fallback) * Length;
	}
	const FVector U = ToCenter / Distance;
	const double Along = (Distance * Distance + Length * Length - Reach * Reach) / (2.0 * Distance);
	const double Radius = FMath::Sqrt(FMath::Max(Length * Length - Along * Along, 0.0));
	FVector Side = (Tail - Head) - ((Tail - Head) | U) * U;
	if (Side.Size() < Tiny)
	{
		Side = Fallback - (Fallback | U) * U;
	}
	if (Side.Size() < Tiny)
	{
		Side = U ^ (FMath::Abs(U.X) < 0.9 ? FVector(1.0, 0.0, 0.0) : FVector(0.0, 1.0, 0.0));
	}
	return Head + U * Along + Side / Side.Size() * Radius;
}
} // namespace AgentSprings

bool FAgentSpringSolver::Init(const FAgentSpringChain& Spring, const FTransform& ParentRest,
	TConstArrayView<FTransform> JointRest, FString& OutError)
{
	const FString Name = Spring.Name.ToString();
	if (JointRest.Num() != Spring.Bones.Num() || JointRest.Num() < 2)
	{
		OutError = FString::Printf(TEXT("spring %s: %d rest transforms for %d joints (at least 2)"), *Name,
			JointRest.Num(), Spring.Bones.Num());
		return false;
	}
	TArray<FTransform> NewRelative;
	TArray<FVector> NewAxis;
	TArray<double> NewLengths;
	NewRelative.Add(JointRest[0].GetRelativeTransform(ParentRest));
	for (int32 Index = 1; Index < JointRest.Num(); ++Index)
	{
		NewRelative.Add(JointRest[Index].GetRelativeTransform(JointRest[Index - 1]));
	}
	for (int32 Index = 0; Index + 1 < JointRest.Num(); ++Index)
	{
		const FVector Tail = JointRest[Index].InverseTransformPosition(JointRest[Index + 1].GetLocation());
		const double Length = Tail.Size();
		if (Length < AgentSprings::NoLength)
		{
			OutError = FString::Printf(TEXT("spring %s: %s starts where %s does"), *Name,
				*Spring.Bones[Index + 1].ToString(), *Spring.Bones[Index].ToString());
			return false;
		}
		NewLengths.Add(Length);
		NewAxis.Add(Tail / Length);
	}
	Stiffness = Spring.Stiffness;
	Drag = Spring.Drag;
	GravityPower = Spring.GravityPower;
	HitRadius = Spring.HitRadius;
	GravityDir = Spring.GravityDir.GetSafeNormal(UE_DOUBLE_SMALL_NUMBER, FVector(0.0, 0.0, -1.0));
	Relative = MoveTemp(NewRelative);
	Axis = MoveTemp(NewAxis);
	Lengths = MoveTemp(NewLengths);
	Reset();
	return true;
}

void FAgentSpringSolver::Reset()
{
	Current.Reset();
	Previous.Reset();
}

void FAgentSpringSolver::TakeMotion(const FAgentSpringSolver& Other)
{
	if (Other.Current.Num() == Lengths.Num())
	{
		Current = Other.Current;
		Previous = Other.Previous;
	}
}

void FAgentSpringSolver::Step(const FTransform& ParentPose, double Dt, const FQuat& ToComponent,
	const FVector& External, TConstArrayView<FAgentSpringCapsule> Colliders, TArray<FTransform>& OutJoints)
{
	const FVector Gravity = ToComponent.RotateVector(GravityDir) * (GravityPower * UnitsPerMeter);
	Run(ParentPose, true, Dt, Gravity, External, Colliders, OutJoints);
}

void FAgentSpringSolver::Pose(const FTransform& ParentPose, TArray<FTransform>& OutJoints)
{
	Run(ParentPose, false, 0.0, FVector::ZeroVector, FVector::ZeroVector, {}, OutJoints);
}

FVector FAgentSpringSolver::Tip() const
{
	return Current.IsEmpty() ? FVector::ZeroVector : Current.Last();
}

void FAgentSpringSolver::Run(const FTransform& ParentPose, bool bAdvance, double Dt, const FVector& Gravity,
	const FVector& External, TConstArrayView<FAgentSpringCapsule> Colliders, TArray<FTransform>& OutJoints)
{
	OutJoints.Reset(Lengths.Num());
	if (Lengths.IsEmpty())
	{
		return;
	}
	FTransform Frame = Relative[0] * ParentPose;
	const bool bFirst = bAdvance && Current.IsEmpty();
	for (int32 Index = 0; Index < Lengths.Num(); ++Index)
	{
		const double Length = Lengths[Index];
		const FVector Head = Frame.GetLocation();
		const FQuat RestRotation = Frame.GetRotation().GetNormalized();
		const FVector RestDir = RestRotation.RotateVector(Axis[Index]);
		FVector Tail;
		if (bAdvance)
		{
			if (bFirst)
			{
				Current.Add(Head + RestDir * Length);
				Previous.Add(Current[Index]);
			}
			const FVector Inertia = (Current[Index] - Previous[Index]) * (1.0 - Drag);
			Tail = Current[Index] + Inertia + RestDir * (Stiffness * UnitsPerMeter * Dt) + (Gravity * Dt + External);
			Tail = Constrain(Head, Tail, Length, RestDir, Colliders);
			Previous[Index] = Current[Index];
			Current[Index] = Tail;
		}
		else
		{
			const FVector Offset = Current.IsValidIndex(Index) ? Current[Index] - Head : FVector::ZeroVector;
			const double Norm = Offset.Size();
			Tail = Head + (Norm > AgentSprings::Tiny ? Offset / Norm : RestDir) * Length;
		}
		const FVector Direction = (Tail - Head) / Length;
		const FQuat Posed = (FQuat::FindBetweenNormals(RestDir, Direction) * RestRotation).GetNormalized();
		OutJoints.Emplace(Posed, Head, Frame.GetScale3D());
		if (Index + 1 < Relative.Num())
		{
			Frame = Relative[Index + 1] * FTransform(Posed, Head);
		}
	}
}

FVector FAgentSpringSolver::Constrain(const FVector& Head, const FVector& InTail, double Length, const FVector& RestDir,
	TConstArrayView<FAgentSpringCapsule> Colliders) const
{
	using namespace AgentSprings;
	const FVector Offset = InTail - Head;
	const double Norm = Offset.Size();
	FVector Tail = Head + (Norm > Tiny ? Offset / Norm : RestDir) * Length;
	for (int32 Round = 0; Round < CollisionRounds; ++Round)
	{
		bool bMoved = false;
		for (const FAgentSpringCapsule& Capsule : Colliders)
		{
			const FVector Closest = ClosestOnSegment(Tail, Capsule.A, Capsule.B);
			const double Reach = Capsule.Radius + HitRadius;
			if (FVector::Dist(Tail, Closest) < Reach - Overlap)
			{
				Tail = OutOfSphere(Head, Length, Tail, Closest, Reach, RestDir);
				bMoved = true;
			}
		}
		if (!bMoved)
		{
			break;
		}
	}
	return Tail;
}

void FAnimNode_AgentSpringBones::Initialize_AnyThread(const FAnimationInitializeContext& Context)
{
	FAnimNode_SkeletalControlBase::Initialize_AnyThread(Context);
	PendingTime = 0.0;
	bReset = true;
}

void FAnimNode_AgentSpringBones::GatherDebugData(FNodeDebugData& DebugData)
{
	FString DebugLine = DebugData.GetNodeName(this);
	DebugLine += FString::Printf(TEXT("(Springs: %d, Colliders: %d)"), Chains.Num(), Colliders.Num());
	DebugData.AddDebugItem(DebugLine);
	ComponentPose.GatherDebugData(DebugData);
}

void FAnimNode_AgentSpringBones::ResetDynamics(ETeleportType InTeleportType)
{
	// The springs move in component space, so a teleport leaves them be; a physics reset puts them at rest.
	if (InTeleportType == ETeleportType::ResetPhysics)
	{
		bReset = true;
	}
}

void FAnimNode_AgentSpringBones::UpdateInternal(const FAnimationUpdateContext& Context)
{
	FAnimNode_SkeletalControlBase::UpdateInternal(Context);
	PendingTime += Context.GetDeltaTime();
}

bool FAnimNode_AgentSpringBones::IsValidToEvaluate(const USkeleton* Skeleton, const FBoneContainer& RequiredBones)
{
	return SpringData != nullptr && !Chains.IsEmpty();
}

void FAnimNode_AgentSpringBones::InitializeBoneReferences(const FBoneContainer& RequiredBones)
{
	TArray<FChain> Previous = MoveTemp(Chains);
	Chains.Reset();
	Colliders.Reset();
	if (SpringData == nullptr)
	{
		return;
	}
	const FReferenceSkeleton& RefSkeleton = RequiredBones.GetReferenceSkeleton();
	const FString Asset = SpringData->GetName();
	for (int32 SpringIndex = 0; SpringIndex < SpringData->Springs.Num(); ++SpringIndex)
	{
		const FAgentSpringChain& Spring = SpringData->Springs[SpringIndex];
		FChain Chain;
		Chain.Spring = SpringIndex;
		TArray<FTransform> Rest;
		bool bUsable = Spring.Bones.Num() >= 2;
		int32 JointBefore = INDEX_NONE;
		for (const FName Bone : Spring.Bones)
		{
			const int32 MeshIndex = RefSkeleton.FindBoneIndex(Bone);
			if (MeshIndex == INDEX_NONE)
			{
				UE_LOG(LogAgentSprings, Warning, TEXT("%s: spring %s: the skeleton has no bone %s"), *Asset,
					*Spring.Name.ToString(), *Bone.ToString());
				bUsable = false;
				break;
			}
			if (JointBefore != INDEX_NONE && RefSkeleton.GetParentIndex(MeshIndex) != JointBefore)
			{
				UE_LOG(LogAgentSprings, Warning, TEXT("%s: spring %s: %s is not the child of the joint before it"),
					*Asset, *Spring.Name.ToString(), *Bone.ToString());
				bUsable = false;
				break;
			}
			const FCompactPoseBoneIndex Compact = RequiredBones.MakeCompactPoseIndex(FMeshPoseBoneIndex(MeshIndex));
			if (!Compact.IsValid())
			{
				bUsable = false; // Not in this LOD.
				break;
			}
			Chain.Joints.Add(Compact);
			Rest.Add(FAnimationRuntime::GetComponentSpaceTransformRefPose(RefSkeleton, MeshIndex));
			JointBefore = MeshIndex;
		}
		if (!bUsable)
		{
			continue;
		}
		const int32 ParentIndex = RefSkeleton.GetParentIndex(RefSkeleton.FindBoneIndex(Spring.Bones[0]));
		FTransform ParentRest = FTransform::Identity;
		if (ParentIndex != INDEX_NONE)
		{
			ParentRest = FAnimationRuntime::GetComponentSpaceTransformRefPose(RefSkeleton, ParentIndex);
			Chain.Parent = RequiredBones.MakeCompactPoseIndex(FMeshPoseBoneIndex(ParentIndex));
		}
		FString Error;
		if (!Chain.Solver.Init(Spring, ParentRest, Rest, Error))
		{
			UE_LOG(LogAgentSprings, Warning, TEXT("%s: %s"), *Asset, *Error);
			continue;
		}
		// A LOD change re-caches the bones: the springs keep moving rather than snap to rest.
		if (const FChain* Earlier = Previous.FindByPredicate([SpringIndex](const FChain& Old) { return Old.Spring == SpringIndex; }))
		{
			Chain.Solver.TakeMotion(Earlier->Solver);
		}
		Chains.Add(MoveTemp(Chain));
	}
	for (const FAgentSpringCollider& Collider : SpringData->Colliders)
	{
		const int32 MeshIndex = RefSkeleton.FindBoneIndex(Collider.Bone);
		if (MeshIndex == INDEX_NONE)
		{
			UE_LOG(LogAgentSprings, Warning, TEXT("%s: a collider's bone %s is not in the skeleton"), *Asset,
				*Collider.Bone.ToString());
			continue;
		}
		const FCompactPoseBoneIndex Compact = RequiredBones.MakeCompactPoseIndex(FMeshPoseBoneIndex(MeshIndex));
		if (!Compact.IsValid())
		{
			continue; // Not in this LOD.
		}
		const FTransform Rest = FAnimationRuntime::GetComponentSpaceTransformRefPose(RefSkeleton, MeshIndex);
		Colliders.Add({Compact, Rest.InverseTransformPosition(Collider.Head), Rest.InverseTransformPosition(Collider.Tail),
			Collider.Radius});
	}
}

void FAnimNode_AgentSpringBones::EvaluateSkeletalControl_AnyThread(FComponentSpacePoseContext& Output,
	TArray<FBoneTransform>& OutBoneTransforms)
{
	check(OutBoneTransforms.Num() == 0);
	if (bReset)
	{
		for (FChain& Chain : Chains)
		{
			Chain.Solver.Reset();
		}
		PendingTime = 0.0;
		bReset = false;
	}
	const double Rate = FMath::Max(static_cast<double>(StepRate), 1.0);
	const double Dt = 1.0 / Rate;
	// A small allowance, so that time summed from frames of exactly one step is not a hair short of it.
	int32 Steps = FMath::FloorToInt32(PendingTime * Rate + 1e-6);
	if (Steps > MaxStepsPerUpdate)
	{
		Steps = FMath::Max(MaxStepsPerUpdate, 1);
		PendingTime = 0.0;
	}
	else
	{
		PendingTime = FMath::Max(PendingTime - Steps * Dt, 0.0);
	}

	const FQuat ToComponent = Output.AnimInstanceProxy->GetComponentTransform().GetRotation().Inverse();
	const FVector External = ToComponent.RotateVector(Wind) * Dt;
	TArray<FAgentSpringCapsule, TInlineAllocator<16>> Capsules;
	for (const FCollider& Collider : Colliders)
	{
		const FTransform& Bone = Output.Pose.GetComponentSpaceTransform(Collider.Bone);
		Capsules.Add({Bone.TransformPosition(Collider.LocalA), Bone.TransformPosition(Collider.LocalB), Collider.Radius});
	}
	TArray<FTransform> Posed;
	for (FChain& Chain : Chains)
	{
		const FTransform ParentPose =
			Chain.Parent.IsValid() ? Output.Pose.GetComponentSpaceTransform(Chain.Parent) : FTransform::Identity;
		if (Steps == 0)
		{
			Chain.Solver.Pose(ParentPose, Posed);
		}
		for (int32 Step = 0; Step < Steps; ++Step)
		{
			Chain.Solver.Step(ParentPose, Dt, ToComponent, External, Capsules, Posed);
		}
		for (int32 Index = 0; Index < Posed.Num(); ++Index)
		{
			OutBoneTransforms.Add(FBoneTransform(Chain.Joints[Index], Posed[Index]));
		}
	}
	OutBoneTransforms.Sort(FCompareBoneTransformIndex());
}
