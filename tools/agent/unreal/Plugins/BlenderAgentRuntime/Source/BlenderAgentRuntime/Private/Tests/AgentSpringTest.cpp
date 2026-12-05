// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentSpringData.h"
#include "AnimNode_AgentSpringBones.h"
#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace AgentSpringTest
{
/*
 * The expected tips come from Blender (BlenderAgent 5.3, 2026-12-05), running this with the agent package:
 *
 *   rig: "root" (0, 0, 0)-(0, 0, 1); b0-b3 from (0.1 i, 0, 1) to (0.1 (i + 1), 0, 1), connected, b0's parent "root"
 *   springbone.set_spring(rig, ["b0", "b1", "b2", "b3"], SpringSettings(stiffness=1.0, drag=0.4,
 *       gravity_power=1.0, gravity_dir=(0, 0, -1), hit_radius=0.02), name="chain")   # adds b3_tip
 *   Collide only: springbone.set_colliders(rig, [Capsule("root", radius=0.05, head and tail at
 *       (0.12, -0.1, 0.82) and (0.12, 0.1, 0.82) in the armature, in root's rest space)])
 *   springbone.simulate_springs(rig, frames=120, fps=30)["tips"]["chain"]
 *   springbone.export_springbones(rig, path, format="AGENT_UE")   # the JSON below
 *
 * Settle's tip: (0.13828982, 0, 0.63930434) m; Collide's: (0.23313218, 0, 0.69603086) m. In Unreal (x, -y, z) x 100.
 */
const FVector SettleTip(13.828982412815094, 0.0, 63.93043398857117);
const FVector CollideTip(23.313218355178833, 0.0, 69.6030855178833);
constexpr double ChainLength = 40.0;
constexpr int32 Steps = 120;
constexpr double Dt = 1.0 / 30.0;

const TCHAR* SettleJson = TEXT(R"json({"format": "AGENT_UE", "version": 1, "conventions": {"space": "armature (component) space at rest, UE axes: Blender (x, y, z) = UE (x, -y, z)", "units": "centimetres (armature units x 100)", "gravity_dir": "unit vector in UE world axes"}, "colliders": [], "springs": [{"name": "chain", "bones": ["b0", "b1", "b2", "b3", "b3_tip"], "stiffness": 1.0, "drag": 0.4, "gravity_power": 1.0, "gravity_dir": [0.0, 0.0, -1.0], "hit_radius": 2.0}]})json");

const TCHAR* CollideJson = TEXT(R"json({"format": "AGENT_UE", "version": 1, "conventions": {"space": "armature (component) space at rest, UE axes: Blender (x, y, z) = UE (x, -y, z)", "units": "centimetres (armature units x 100)", "gravity_dir": "unit vector in UE world axes"}, "colliders": [{"bone": "root", "radius": 5.0, "head": [11.999999731779099, 10.000000149011612, 81.99999928474426], "tail": [11.999999731779099, -10.000000149011612, 81.99999928474426]}], "springs": [{"name": "chain", "bones": ["b0", "b1", "b2", "b3", "b3_tip"], "stiffness": 1.0, "drag": 0.4, "gravity_power": 1.0, "gravity_dir": [0.0, 0.0, -1.0], "hit_radius": 2.0}]})json");

/** The rig in Unreal: the root at the origin, b0-b3 and b3_tip 10 cm apart along +X from (0, 0, 100). Their rest
 * rotations are the identity, not Blender's (whose bones point along their Y): the simulation must not depend on
 * the bones' axes. */
TArray<FTransform> RestJoints()
{
	TArray<FTransform> Rest;
	for (int32 Index = 0; Index < 5; ++Index)
	{
		Rest.Add(FTransform(FVector(10.0 * Index, 0.0, 100.0)));
	}
	return Rest;
}

/** Simulate the JSON's one spring for 120 steps at 30 per second, its root bone still, and check its tip against
 * Blender's. */
void Simulate(FAutomationTestBase& Test, const TCHAR* Json, const FVector& Expected)
{
	TArray<FAgentSpringChain> Springs;
	TArray<FAgentSpringCollider> Colliders;
	FString Error;
	const bool bParsed = UAgentSpringData::ParseJson(Json, Springs, Colliders, Error);
	if (!Test.TestTrue(FString::Printf(TEXT("the JSON parses (%s)"), *Error), bParsed)
		|| !Test.TestEqual(TEXT("springs"), Springs.Num(), 1))
	{
		return;
	}
	FAgentSpringSolver Solver;
	const bool bMade = Solver.Init(Springs[0], FTransform::Identity, RestJoints(), Error);
	if (!Test.TestTrue(FString::Printf(TEXT("the solver is made (%s)"), *Error), bMade))
	{
		return;
	}
	Test.TestEqual(TEXT("simulated joints"), Solver.NumSimulated(), 4);
	// The colliders' bone is the root, at rest: their rest positions are where they are.
	TArray<FAgentSpringCapsule> Capsules;
	for (const FAgentSpringCollider& Collider : Colliders)
	{
		Capsules.Add({Collider.Head, Collider.Tail, Collider.Radius});
	}
	TArray<FTransform> Joints;
	for (int32 Step = 0; Step < Steps; ++Step)
	{
		Solver.Step(FTransform::Identity, Dt, FQuat::Identity, FVector::ZeroVector, Capsules, Joints);
	}
	const double Off = FVector::Dist(Solver.Tip(), Expected);
	Test.AddInfo(FString::Printf(TEXT("tip %s, Blender's %s: %.6f cm apart"), *Solver.Tip().ToString(),
		*Expected.ToString(), Off));
	Test.TestTrue(TEXT("the tip is within 5% of the chain's length of Blender's"), Off <= 0.05 * ChainLength);
	Test.TestTrue(TEXT("the tip is within 0.1 mm of Blender's (the same algorithm, in doubles)"), Off <= 0.01);
	Test.TestTrue(TEXT("the chain hangs: its tip fell"), Solver.Tip().Z < 100.0 - 0.5 * ChainLength);
	for (int32 Index = 0; Index < Joints.Num(); ++Index)
	{
		const FVector Next = Index + 1 < Joints.Num() ? Joints[Index + 1].GetLocation() : Solver.Tip();
		Test.TestEqual(FString::Printf(TEXT("joint %d keeps its length"), Index),
			FVector::Dist(Joints[Index].GetLocation(), Next), 10.0, 1e-6);
	}
	for (const FAgentSpringCapsule& Capsule : Capsules)
	{
		const FVector Closest = FMath::ClosestPointOnSegment(Solver.Tip(), Capsule.A, Capsule.B);
		Test.TestTrue(TEXT("the tip is out of the collider"),
			FVector::Dist(Solver.Tip(), Closest) >= Capsule.Radius + Springs[0].HitRadius - 1e-4);
	}
}
} // namespace AgentSpringTest

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentSpringSettleTest, "BlenderAgent.Springs.Settle",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::ProductFilter)

bool FAgentSpringSettleTest::RunTest(const FString& Parameters)
{
	AgentSpringTest::Simulate(*this, AgentSpringTest::SettleJson, AgentSpringTest::SettleTip);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentSpringCollideTest, "BlenderAgent.Springs.Collide",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::ProductFilter)

bool FAgentSpringCollideTest::RunTest(const FString& Parameters)
{
	AgentSpringTest::Simulate(*this, AgentSpringTest::CollideJson, AgentSpringTest::CollideTip);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentSpringPoseTest, "BlenderAgent.Springs.Pose",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::ProductFilter)

bool FAgentSpringPoseTest::RunTest(const FString& Parameters)
{
	TArray<FAgentSpringChain> Springs;
	TArray<FAgentSpringCollider> Colliders;
	FString Error;
	UAgentSpringData::ParseJson(AgentSpringTest::SettleJson, Springs, Colliders, Error);
	FAgentSpringSolver Solver;
	if (!TestTrue(TEXT("the solver is made"), Solver.Init(Springs[0], FTransform::Identity, AgentSpringTest::RestJoints(), Error)))
	{
		return true;
	}
	// Before any step: at rest, following the parent.
	const FTransform Parent(FQuat(FVector::UpVector, UE_DOUBLE_HALF_PI), FVector(5.0, 0.0, 0.0));
	TArray<FTransform> Joints;
	Solver.Pose(Parent, Joints);
	TestEqual(TEXT("posed joints"), Joints.Num(), 4);
	TestEqual(TEXT("b1 at rest, turned with the parent"), Joints[1].GetLocation(), FVector(5.0, 10.0, 100.0), 1e-6);
	TestEqual(TEXT("no tip before a step"), Solver.Tip(), FVector::ZeroVector);
	// Posing leaves the motion as it is.
	Solver.Step(FTransform::Identity, AgentSpringTest::Dt, FQuat::Identity, FVector::ZeroVector, {}, Joints);
	const FVector Tip = Solver.Tip();
	Solver.Pose(FTransform::Identity, Joints);
	TestEqual(TEXT("posing does not step"), Solver.Tip(), Tip);
	// A world rotated a quarter turn about X turns gravity from -Z to -Y in the component.
	FAgentSpringSolver Turned;
	Turned.Init(Springs[0], FTransform::Identity, AgentSpringTest::RestJoints(), Error);
	const FQuat ToComponent = FQuat(FVector::ForwardVector, UE_DOUBLE_HALF_PI).Inverse();
	for (int32 Step = 0; Step < AgentSpringTest::Steps; ++Step)
	{
		Turned.Step(FTransform::Identity, AgentSpringTest::Dt, ToComponent, FVector::ZeroVector, {}, Joints);
	}
	TestTrue(TEXT("gravity follows the component's rotation"),
		FMath::Abs(Turned.Tip().Z - 100.0) < 1e-6 && FMath::Abs(Turned.Tip().Y) > 10.0);
	Solver.Reset();
	TestEqual(TEXT("reset forgets the motion"), Solver.Tip(), FVector::ZeroVector);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentSpringJsonTest, "BlenderAgent.Springs.Json",
	EAutomationTestFlags_ApplicationContextMask | EAutomationTestFlags::ProductFilter)

bool FAgentSpringJsonTest::RunTest(const FString& Parameters)
{
	TArray<FAgentSpringChain> Springs;
	TArray<FAgentSpringCollider> Colliders;
	FString Error;
	TestTrue(TEXT("the collider JSON parses"), UAgentSpringData::ParseJson(AgentSpringTest::CollideJson, Springs, Colliders, Error));
	if (TestEqual(TEXT("springs"), Springs.Num(), 1) && TestEqual(TEXT("colliders"), Colliders.Num(), 1))
	{
		TestEqual(TEXT("joints"), Springs[0].Bones.Num(), 5);
		TestEqual(TEXT("the last joint"), Springs[0].Bones.Last(), FName(TEXT("b3_tip")));
		TestEqual(TEXT("drag"), Springs[0].Drag, 0.4);
		TestEqual(TEXT("hit radius (cm)"), Springs[0].HitRadius, 2.0);
		TestEqual(TEXT("collider bone"), Colliders[0].Bone, FName(TEXT("root")));
		TestEqual(TEXT("collider radius (cm)"), Colliders[0].Radius, 5.0);
	}
	struct FBad
	{
		const TCHAR* Json;
		const TCHAR* Names;
	};
	const FBad Bad[] = {
		{TEXT("not json"), TEXT("not a JSON object")},
		{TEXT(R"({"format": "VRMC_springBone", "version": 1, "springs": [], "colliders": []})"), TEXT("format")},
		{TEXT(R"({"format": "AGENT_UE", "version": 2, "springs": [], "colliders": []})"), TEXT("version")},
		{TEXT(R"({"format": "AGENT_UE", "version": 1, "colliders": []})"), TEXT("springs: expected a list")},
		{TEXT(R"({"format": "AGENT_UE", "version": 1, "springs": [{"name": "a", "bones": ["x"], "stiffness": 1, "drag": 0.4, "gravity_power": 0, "gravity_dir": [0, 0, -1], "hit_radius": 2}], "colliders": []})"), TEXT("springs[0].bones")},
		{TEXT(R"({"format": "AGENT_UE", "version": 1, "springs": [{"name": "a", "bones": ["x", "y"], "stiffness": 1, "drag": 1.5, "gravity_power": 0, "gravity_dir": [0, 0, -1], "hit_radius": 2}], "colliders": []})"), TEXT("springs[0].drag")},
		{TEXT(R"({"format": "AGENT_UE", "version": 1, "springs": [{"name": "a", "bones": ["x", "y"], "stiffness": 1, "drag": 0.4, "gravity_power": 0, "gravity_dir": [0, 0, 0], "hit_radius": 2}], "colliders": []})"), TEXT("springs[0].gravity_dir")},
		{TEXT(R"({"format": "AGENT_UE", "version": 1, "springs": [{"name": "a", "bones": ["x", "y"], "stiffness": "1", "drag": 0.4, "gravity_power": 0, "gravity_dir": [0, 0, -1], "hit_radius": 2}], "colliders": []})"), TEXT("springs[0].stiffness")},
		{TEXT(R"({"format": "AGENT_UE", "version": 1, "springs": [], "colliders": [{"bone": "root", "radius": 0, "head": [0, 0, 0], "tail": [0, 0, 0]}]})"), TEXT("colliders[0].radius")},
		{TEXT(R"({"format": "AGENT_UE", "version": 1, "springs": [], "colliders": [{"bone": "root", "radius": 1, "head": [0, 0], "tail": [0, 0, 0]}]})"), TEXT("colliders[0].head")},
	};
	for (const FBad& Case : Bad)
	{
		TArray<FAgentSpringChain> Kept = Springs;
		TArray<FAgentSpringCollider> KeptColliders = Colliders;
		Error.Reset();
		TestFalse(FString::Printf(TEXT("refused: %s"), Case.Json), UAgentSpringData::ParseJson(Case.Json, Kept, KeptColliders, Error));
		TestTrue(FString::Printf(TEXT("the error (%s) names %s"), *Error, Case.Names), Error.Contains(Case.Names));
		TestEqual(TEXT("a refused JSON leaves the springs"), Kept.Num(), Springs.Num());
		TestEqual(TEXT("a refused JSON leaves the colliders"), KeptColliders.Num(), Colliders.Num());
	}
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
