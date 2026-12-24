// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "AgentSpringData.h"
#include "BoneContainer.h"
#include "BoneControllers/AnimNode_SkeletalControlBase.h"

#include "AnimNode_AgentSpringBones.generated.h"

/** A collision capsule in component space: the segment A-B swept by Radius (a sphere when A == B), centimetres. */
struct BLENDERAGENTRUNTIME_API FAgentSpringCapsule
{
	FVector A = FVector::ZeroVector;
	FVector B = FVector::ZeroVector;
	double Radius = 0.0;
};

/**
 * One spring's simulation, apart from any skeleton: the VRM spring-bone algorithm as Blender's
 * agent.rig.simulate_springs runs it, step for step. Each joint's tail keeps its velocity times (1 - drag), is
 * pulled toward its rest direction (in the parent joint's simulated orientation) by stiffness, falls by gravity,
 * drifts with the external force, keeps its bone's length and is pushed out of the colliders. Everything is in
 * component space and centimetres.
 */
class BLENDERAGENTRUNTIME_API FAgentSpringSolver
{
public:
	/** Blender metres per second to centimetres per second, for stiffness and gravity. */
	static constexpr double UnitsPerMeter = 100.0;

	/** Set up the spring from its settings and its joints' rest transforms in component space (JointRest, one per
	 * joint of Spring.Bones) and its parent's (identity for none). Returns false, saying why in OutError, when the
	 * counts differ or a joint starts where the one before it does. */
	bool Init(const FAgentSpringChain& Spring, const FTransform& ParentRest, TConstArrayView<FTransform> JointRest,
		FString& OutError);

	/** Forget the motion: the next step starts the joints at rest again. */
	void Reset();

	/** Carry Other's motion over, when it simulates as many joints (a LOD change re-making the solver). */
	void TakeMotion(const FAgentSpringSolver& Other);

	/** Advance one step of Dt seconds. ParentPose is the parent's component-space transform now, ToComponent the
	 * rotation from world to component space (for gravity), External a displacement for this step (wind times Dt,
	 * component space). OutJoints gets the simulated joints' component-space transforms (all joints but the last). */
	void Step(const FTransform& ParentPose, double Dt, const FQuat& ToComponent, const FVector& External,
		TConstArrayView<FAgentSpringCapsule> Colliders, TArray<FTransform>& OutJoints);

	/** The joints' transforms for ParentPose without advancing (each tail where it is, at its length); at rest before
	 * the first step. */
	void Pose(const FTransform& ParentPose, TArray<FTransform>& OutJoints);

	/** The chain's end (the last joint's head) in component space after the last step; zero before the first. */
	FVector Tip() const;

	/** The simulated joints: all of Spring.Bones but the last. */
	int32 NumSimulated() const { return Lengths.Num(); }

private:
	void Run(const FTransform& ParentPose, bool bAdvance, double Dt, const FVector& Gravity, const FVector& External,
		TConstArrayView<FAgentSpringCapsule> Colliders, TArray<FTransform>& OutJoints);
	FVector Constrain(const FVector& Head, const FVector& Tail, double Length, const FVector& RestDir,
		TConstArrayView<FAgentSpringCapsule> Colliders) const;

	double Stiffness = 0.0;
	double Drag = 0.0;
	double GravityPower = 0.0;
	double HitRadius = 0.0;
	FVector GravityDir = FVector(0.0, 0.0, -1.0);
	/** Each joint's rest transform relative to the one before (the first: to the spring's parent). */
	TArray<FTransform> Relative;
	/** Each simulated joint's direction to the next joint, in its own rest space. */
	TArray<FVector> Axis;
	TArray<double> Lengths;
	/** Each simulated joint's tail now and one step before. */
	TArray<FVector> Current;
	TArray<FVector> Previous;
};

/**
 * Spring bones from BlenderAgent (a UAgentSpringData, imported from <name>.springs.json), simulated as Blender's
 * agent.rig.simulate_springs does: put it after the animation, as a post-process. It steps at StepRate; set that to
 * the frame rate the springs were previewed at in Blender, since the algorithm depends on the step. The springs'
 * bones must be in the mesh's skeleton; a spring missing a bone at a LOD is skipped there.
 */
USTRUCT(BlueprintInternalUseOnly)
struct BLENDERAGENTRUNTIME_API FAnimNode_AgentSpringBones : public FAnimNode_SkeletalControlBase
{
	GENERATED_BODY()

	/** The springs and colliders. */
	UPROPERTY(EditAnywhere, Category = "Spring Bones")
	TObjectPtr<UAgentSpringData> SpringData = nullptr;

	/** A world-space force, centimetres per second, added like gravity (simulate_springs' wind, times 100). */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Spring Bones", meta = (PinHiddenByDefault))
	FVector Wind = FVector::ZeroVector;

	/** Simulation steps per second: Blender's preview takes one per frame of its scene. */
	UPROPERTY(EditAnywhere, Category = "Spring Bones", meta = (ClampMin = "1"))
	float StepRate = 30.0f;

	/** The most steps one update takes: the rest of a long frame's time is dropped. */
	UPROPERTY(EditAnywhere, Category = "Spring Bones", meta = (ClampMin = "1"))
	int32 MaxStepsPerUpdate = 4;

	// FAnimNode_Base interface
	virtual void Initialize_AnyThread(const FAnimationInitializeContext& Context) override;
	virtual void GatherDebugData(FNodeDebugData& DebugData) override;
	virtual bool NeedsDynamicReset() const override { return true; }
	virtual void ResetDynamics(ETeleportType InTeleportType) override;

	// FAnimNode_SkeletalControlBase interface
	virtual void UpdateInternal(const FAnimationUpdateContext& Context) override;
	virtual void EvaluateSkeletalControl_AnyThread(FComponentSpacePoseContext& Output,
		TArray<FBoneTransform>& OutBoneTransforms) override;
	virtual bool IsValidToEvaluate(const USkeleton* Skeleton, const FBoneContainer& RequiredBones) override;

private:
	virtual void InitializeBoneReferences(const FBoneContainer& RequiredBones) override;

	struct FChain
	{
		/** The spring's index in SpringData->Springs. */
		int32 Spring = INDEX_NONE;
		FAgentSpringSolver Solver;
		FCompactPoseBoneIndex Parent = FCompactPoseBoneIndex(INDEX_NONE);
		TArray<FCompactPoseBoneIndex> Joints;
	};

	struct FCollider
	{
		FCompactPoseBoneIndex Bone = FCompactPoseBoneIndex(INDEX_NONE);
		FVector LocalA = FVector::ZeroVector;
		FVector LocalB = FVector::ZeroVector;
		double Radius = 0.0;
	};

	TArray<FChain> Chains;
	TArray<FCollider> Colliders;
	double PendingTime = 0.0;
	bool bReset = true;
};
