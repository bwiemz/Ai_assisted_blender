// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentPhysicsLibrary.h"
#include "AgentReadbackLibrary.h"
#include "AssetToolsModule.h"
#include "Engine/SkeletalMesh.h"
#include "HAL/FileManager.h"
#include "Misc/AutomationTest.h"
#include "Misc/FileHelper.h"
#include "Misc/NamePermissionList.h"
#include "Misc/Paths.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/PhysicsConstraintTemplate.h"
#include "PhysicsEngine/SkeletalBodySetup.h"
#include "ReferenceSkeleton.h"
#include "UObject/Package.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace
{
/**
 * A ragdoll of the fixture's three bones, as BlenderAgent's export writes one (component space at
 * rest, centimetres, degrees): capsules on the pelvis and spine, a box on the head; a cone from
 * the spine to the pelvis and a hinge from the head to the spine.
 */
const TCHAR* const Ragdoll = TEXT(R"json({
 "format": "agent.physics", "version": 1, "target": "UE5",
 "bodies": [
  {"bone": "pelvis", "shape": "CAPSULE", "center": [0, 0, 105],
   "axes": {"x": [1, 0, 0], "y": [0, 0, 1], "z": [0, 1, 0]}, "radius": 12, "length": 0, "mass": 10},
  {"bone": "spine", "shape": "CAPSULE", "center": [0, 0, 135],
   "axes": {"x": [1, 0, 0], "y": [0, 0, 1], "z": [0, 1, 0]}, "radius": 10, "length": 15, "mass": 8},
  {"bone": "head", "shape": "BOX", "center": [0, 2, 160],
   "axes": {"x": [1, 0, 0], "y": [0, 0, 1], "z": [0, 1, 0]}, "radius": 8, "length": 4, "mass": 4}
 ],
 "joints": [
  {"bone": "spine", "parent": "pelvis", "kind": "CONE", "swing1": 30, "swing2": 20, "twist": 10,
   "position": [0, 0, 120], "twist_axis": [0, 0, 1], "swing1_axis": [-1, 0, 0], "swing2_axis": [0, 1, 0]},
  {"bone": "head", "parent": "spine", "kind": "HINGE", "swing1": 90, "swing2": 0, "twist": 0,
   "position": [0, 0, 150], "twist_axis": [0, 0, 1], "swing1_axis": [1, 0, 0], "swing2_axis": [0, -1, 0]}
 ]
})json");

/**
 * A skeletal mesh of three bones: the pelvis at 100 cm, the spine 20 cm above it turned 90 degrees
 * about X (its bone space is not component space), the head 30 cm along the spine's Y (above it).
 * A pelvis scaled at rest (as Unreal's import scales a Blender rig's root 100 times) scales the
 * bones below it, whose places are divided by its X scale so that they stay where they are.
 * Its physics asset holds what Unreal would have made: a sphere on the head, and a constraint.
 */
USkeletalMesh* MakeMesh(const FVector& PelvisScale = FVector::OneVector)
{
	USkeletalMesh* Mesh = NewObject<USkeletalMesh>(GetTransientPackage(), NAME_None, RF_Transient);
	{
		FReferenceSkeletonModifier Modifier(Mesh->GetRefSkeleton(), nullptr);
		Modifier.Add(FMeshBoneInfo(TEXT("pelvis"), TEXT("pelvis"), INDEX_NONE),
			FTransform(FQuat::Identity, FVector(0.0, 0.0, 100.0), PelvisScale));
		Modifier.Add(FMeshBoneInfo(TEXT("spine"), TEXT("spine"), 0),
			FTransform(FQuat(FVector::XAxisVector, UE_HALF_PI), FVector(0.0, 0.0, 20.0) / PelvisScale.X));
		Modifier.Add(FMeshBoneInfo(TEXT("head"), TEXT("head"), 1), FTransform(FVector(0.0, 30.0, 0.0) / PelvisScale.X));
	}
	UPhysicsAsset* Asset = NewObject<UPhysicsAsset>(GetTransientPackage(), NAME_None, RF_Transient);
	USkeletalBodySetup* Made = NewObject<USkeletalBodySetup>(Asset, NAME_None, RF_Transient);
	Made->BoneName = TEXT("head");
	Made->AggGeom.SphereElems.AddDefaulted();
	Asset->SkeletalBodySetups.Add(Made);
	UPhysicsConstraintTemplate* Joint = NewObject<UPhysicsConstraintTemplate>(Asset, NAME_None, RF_Transient);
	Joint->DefaultInstance.JointName = TEXT("head");
	Asset->ConstraintSetup.Add(Joint);
	Asset->UpdateBodySetupIndexMap();
	Mesh->SetPhysicsAsset(Asset);
	return Mesh;
}

FString WriteRagdoll(const FString& Name, const FString& Text)
{
	const FString Path = FPaths::Combine(FPaths::AutomationTransientDir(), TEXT("BlenderAgent"), Name);
	FFileHelper::SaveStringToFile(Text, *Path);
	return Path;
}
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentPhysicsBuildTest, "BlenderAgent.Physics.Build",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentPhysicsBuildTest::RunTest(const FString& Parameters)
{
	constexpr double Tolerance = 1e-3;
	USkeletalMesh* Mesh = MakeMesh();
	UPhysicsAsset* Asset = Mesh->GetPhysicsAsset();
	const FString Path = WriteRagdoll(TEXT("Hero.physics.json"), Ragdoll);

	// The JSON's bodies and joints replace those Unreal made, on the mesh's own asset.
	TestTrue(TEXT("built on the mesh's asset"), UAgentPhysicsLibrary::BuildPhysicsAsset(Mesh, Path) == Asset);
	if (!TestEqual(TEXT("bodies"), Asset->SkeletalBodySetups.Num(), 3)
		|| !TestEqual(TEXT("constraints"), Asset->ConstraintSetup.Num(), 2))
	{
		return false;
	}
	const USkeletalBodySetup* Pelvis = Asset->SkeletalBodySetups[0];
	const USkeletalBodySetup* Spine = Asset->SkeletalBodySetups[1];
	const USkeletalBodySetup* Head = Asset->SkeletalBodySetups[2];
	TestEqual(TEXT("first bone"), Pelvis->BoneName, FName(TEXT("pelvis")));
	TestEqual(TEXT("second bone"), Spine->BoneName, FName(TEXT("spine")));
	TestEqual(TEXT("third bone"), Head->BoneName, FName(TEXT("head")));
	TestEqual(TEXT("the head's sphere gone"), Head->AggGeom.SphereElems.Num(), 0);
	if (TestEqual(TEXT("pelvis capsules"), Pelvis->AggGeom.SphylElems.Num(), 1))
	{
		TestEqual(TEXT("pelvis radius"), Pelvis->AggGeom.SphylElems[0].Radius, 12.0f);
		TestEqual(TEXT("pelvis length (a sphere-like capsule)"), Pelvis->AggGeom.SphylElems[0].Length, 0.0f);
		TestTrue(TEXT("pelvis centre, in its bone's space"),
			Pelvis->AggGeom.SphylElems[0].Center.Equals(FVector(0.0, 0.0, 5.0), Tolerance));
	}
	if (TestEqual(TEXT("spine capsules"), Spine->AggGeom.SphylElems.Num(), 1))
	{
		// The spine's bone space is turned 90 degrees about X: component Z is its Y.
		const FTransform Shape = Spine->AggGeom.SphylElems[0].GetTransform();
		TestTrue(TEXT("spine centre, in its bone's space"), Shape.GetLocation().Equals(FVector(0.0, 15.0, 0.0), Tolerance));
		TestTrue(TEXT("spine axis, in its bone's space"),
			Shape.GetUnitAxis(EAxis::Z).Equals(FVector(0.0, 1.0, 0.0), Tolerance));
	}
	if (TestEqual(TEXT("head boxes"), Head->AggGeom.BoxElems.Num(), 1))
	{
		TestEqual(TEXT("head box across"), Head->AggGeom.BoxElems[0].X, 16.0f);
		TestEqual(TEXT("head box across, other way"), Head->AggGeom.BoxElems[0].Y, 16.0f);
		TestEqual(TEXT("head box along"), Head->AggGeom.BoxElems[0].Z, 20.0f);
	}
	TestTrue(TEXT("pelvis mass set"), Pelvis->DefaultInstance.bOverrideMass);
	TestEqual(TEXT("pelvis mass"), Pelvis->DefaultInstance.GetMassOverride(), 10.0f);
	TestEqual(TEXT("head mass"), Head->DefaultInstance.GetMassOverride(), 4.0f);
	// Unreal's default for the bodies it makes: none collides with another.
	TestFalse(TEXT("pelvis and spine do not collide"), Asset->IsCollisionEnabled(0, 1));
	TestFalse(TEXT("pelvis and head do not collide"), Asset->IsCollisionEnabled(0, 2));

	const FConstraintInstance& Cone = Asset->ConstraintSetup[0]->DefaultInstance;
	TestEqual(TEXT("cone child"), Cone.ConstraintBone1, FName(TEXT("spine")));
	TestEqual(TEXT("cone parent"), Cone.ConstraintBone2, FName(TEXT("pelvis")));
	TestEqual(TEXT("cone swing 1"), static_cast<int32>(Cone.GetAngularSwing1Motion()), static_cast<int32>(ACM_Limited));
	TestEqual(TEXT("cone swing 1 limit"), Cone.GetAngularSwing1Limit(), 30.0f);
	TestEqual(TEXT("cone swing 2 limit"), Cone.GetAngularSwing2Limit(), 20.0f);
	TestEqual(TEXT("cone twist"), static_cast<int32>(Cone.GetAngularTwistMotion()), static_cast<int32>(ACM_Limited));
	TestEqual(TEXT("cone twist limit"), Cone.GetAngularTwistLimit(), 10.0f);
	const FConstraintInstance& Hinge = Asset->ConstraintSetup[1]->DefaultInstance;
	TestEqual(TEXT("hinge child"), Hinge.ConstraintBone1, FName(TEXT("head")));
	TestEqual(TEXT("hinge parent"), Hinge.ConstraintBone2, FName(TEXT("spine")));
	TestEqual(TEXT("hinge swing 1"), static_cast<int32>(Hinge.GetAngularSwing1Motion()), static_cast<int32>(ACM_Limited));
	TestEqual(TEXT("hinge swing 1 limit: half its range"), Hinge.GetAngularSwing1Limit(), 45.0f);
	TestEqual(TEXT("hinge swing 2"), static_cast<int32>(Hinge.GetAngularSwing2Motion()), static_cast<int32>(ACM_Locked));
	TestEqual(TEXT("hinge twist"), static_cast<int32>(Hinge.GetAngularTwistMotion()), static_cast<int32>(ACM_Locked));

	// Read back in component space at rest: the JSON's numbers.
	const FAgentRagdollReadback Read = UAgentReadbackLibrary::GetRagdoll(Mesh);
	if (TestEqual(TEXT("bodies read"), Read.Bodies.Num(), 3) && TestEqual(TEXT("joints read"), Read.Joints.Num(), 2))
	{
		// What the asset holds, not Unreal's run-time floor of 0.1 cm for a capsule's length.
		TestEqual(TEXT("read pelvis length"), Read.Bodies[0].Elements[0].Length, 0.0f);
		TestEqual(TEXT("read pelvis radius"), Read.Bodies[0].Elements[0].Radius, 12.0f);
		const FAgentRagdollBodyReadback& Body = Read.Bodies[1];
		TestEqual(TEXT("read bone"), Body.Bone, FName(TEXT("spine")));
		TestEqual(TEXT("read mass"), Body.Mass, 8.0f);
		if (TestEqual(TEXT("read shapes"), Body.Elements.Num(), 1))
		{
			TestEqual(TEXT("read shape"), Body.Elements[0].Shape, FName(TEXT("CAPSULE")));
			TestTrue(TEXT("read centre"), Body.Elements[0].Center.Equals(FVector(0.0, 0.0, 135.0), Tolerance));
			TestTrue(TEXT("read axis"), Body.Elements[0].Axis.Equals(FVector(0.0, 0.0, 1.0), Tolerance));
		}
		if (TestEqual(TEXT("read head shapes"), Read.Bodies[2].Elements.Num(), 1))
		{
			const FAgentRagdollElementReadback& Box = Read.Bodies[2].Elements[0];
			TestEqual(TEXT("read box"), Box.Shape, FName(TEXT("BOX")));
			TestTrue(TEXT("read box size"), Box.Size.Equals(FVector(16.0, 16.0, 20.0), Tolerance));
			TestTrue(TEXT("read box centre"), Box.Center.Equals(FVector(0.0, 2.0, 160.0), Tolerance));
		}
		const FAgentRagdollJointReadback& Joint = Read.Joints[1];
		TestEqual(TEXT("read joint"), Joint.Bone, FName(TEXT("head")));
		TestEqual(TEXT("read parent"), Joint.Parent, FName(TEXT("spine")));
		TestEqual(TEXT("read swing 1"), Joint.Swing1Motion, FName(TEXT("LIMITED")));
		TestEqual(TEXT("read swing 2"), Joint.Swing2Motion, FName(TEXT("LOCKED")));
		TestEqual(TEXT("read swing 1 limit"), Joint.Swing1Limit, 45.0f);
		TestTrue(TEXT("read position"), Joint.Position.Equals(FVector(0.0, 0.0, 150.0), Tolerance));
		TestTrue(TEXT("read parent position"), Joint.ParentPosition.Equals(FVector(0.0, 0.0, 150.0), Tolerance));
		TestTrue(TEXT("read twist axis"), Joint.TwistAxis.Equals(FVector(0.0, 0.0, 1.0), Tolerance));
		TestTrue(TEXT("read swing 1 axis"), Joint.Swing1Axis.Equals(FVector(1.0, 0.0, 0.0), Tolerance));
		// The parent's frame turned half the hinge's range about swing 1: 0 to 90 degrees, one way.
		TestTrue(TEXT("read hinge offset"), Joint.Offset.Equals(FVector(0.0, 0.0, 45.0), 0.01));
		TestTrue(TEXT("read cone offset"), Read.Joints[0].Offset.Equals(FVector::ZeroVector, 0.01));
	}

	// Refused, the asset unchanged: each says why.
	AddExpectedMessagePlain(TEXT("BuildPhysicsAsset: the mesh is None"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("cannot read"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("has no bone 'tail'"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("shape must be CAPSULE or BOX"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("has no body"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("swing1 must be a number from 0 to 180"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("has no physics asset"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("is scaled unevenly at rest"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	const FString Text(Ragdoll);
	TestNull(TEXT("no mesh"), UAgentPhysicsLibrary::BuildPhysicsAsset(nullptr, Path));
	TestNull(TEXT("no file"), UAgentPhysicsLibrary::BuildPhysicsAsset(Mesh, Path + TEXT(".missing")));
	TestNull(TEXT("a bone the mesh lacks"), UAgentPhysicsLibrary::BuildPhysicsAsset(Mesh,
		WriteRagdoll(TEXT("Tail.physics.json"), Text.Replace(TEXT("\"bone\": \"head\", \"shape\""), TEXT("\"bone\": \"tail\", \"shape\"")))));
	TestNull(TEXT("an unknown shape"), UAgentPhysicsLibrary::BuildPhysicsAsset(Mesh,
		WriteRagdoll(TEXT("Sphere.physics.json"), Text.Replace(TEXT("\"BOX\""), TEXT("\"SPHERE\"")))));
	TestNull(TEXT("a joint to a bone with no body"), UAgentPhysicsLibrary::BuildPhysicsAsset(Mesh,
		WriteRagdoll(TEXT("Orphan.physics.json"), Text.Replace(TEXT("\"parent\": \"pelvis\""), TEXT("\"parent\": \"root\"")))));
	TestNull(TEXT("a limit out of range"), UAgentPhysicsLibrary::BuildPhysicsAsset(Mesh,
		WriteRagdoll(TEXT("Wide.physics.json"), Text.Replace(TEXT("\"swing1\": 30"), TEXT("\"swing1\": 200")))));
	USkeletalMesh* Bare = MakeMesh();
	Bare->SetPhysicsAsset(nullptr);
	TestNull(TEXT("a mesh with no physics asset"), UAgentPhysicsLibrary::BuildPhysicsAsset(Bare, Path));
	USkeletalMesh* Uneven = MakeMesh(FVector(2.0, 2.0, 1.0));
	TestNull(TEXT("a bone scaled unevenly at rest"), UAgentPhysicsLibrary::BuildPhysicsAsset(Uneven, Path));
	TestEqual(TEXT("the uneven mesh's asset unchanged"), Uneven->GetPhysicsAsset()->SkeletalBodySetups.Num(), 1);
	TestEqual(TEXT("bodies unchanged"), Asset->SkeletalBodySetups.Num(), 3);
	TestEqual(TEXT("constraints unchanged"), Asset->ConstraintSetup.Num(), 2);
	TestEqual(TEXT("its spine unchanged"), Asset->SkeletalBodySetups[1]->AggGeom.SphylElems.Num(), 1);

	// Bones scaled 100 times at rest (Lyra's): Unreal scales each body's shapes and joint frames by its bone's
	// scale, so the asset stores the sizes divided by it, and the ragdoll is the same in component space.
	USkeletalMesh* Scaled = MakeMesh(FVector(100.0));
	UPhysicsAsset* ScaledAsset = Scaled->GetPhysicsAsset();
	TestTrue(TEXT("built on a scaled skeleton"), UAgentPhysicsLibrary::BuildPhysicsAsset(Scaled, Path) == ScaledAsset);
	if (TestEqual(TEXT("scaled bodies"), ScaledAsset->SkeletalBodySetups.Num(), 3)
		&& TestEqual(TEXT("scaled spine capsules"), ScaledAsset->SkeletalBodySetups[1]->AggGeom.SphylElems.Num(), 1))
	{
		TestEqual(TEXT("scaled spine radius, stored"), ScaledAsset->SkeletalBodySetups[1]->AggGeom.SphylElems[0].Radius, 0.1f);
		TestEqual(TEXT("scaled head box, stored"), ScaledAsset->SkeletalBodySetups[2]->AggGeom.BoxElems[0].Z, 0.2f);
	}
	const FAgentRagdollReadback ScaledRead = UAgentReadbackLibrary::GetRagdoll(Scaled);
	if (TestEqual(TEXT("scaled bodies read"), ScaledRead.Bodies.Num(), 3) && TestEqual(TEXT("scaled joints read"), ScaledRead.Joints.Num(), 2)
		&& TestEqual(TEXT("scaled spine shapes read"), ScaledRead.Bodies[1].Elements.Num(), 1))
	{
		const FAgentRagdollElementReadback& Capsule = ScaledRead.Bodies[1].Elements[0];
		TestEqual(TEXT("scaled spine radius, read"), Capsule.Radius, 10.0f, 1e-3f);
		TestEqual(TEXT("scaled spine length, read"), Capsule.Length, 15.0f, 1e-3f);
		TestEqual(TEXT("scaled pelvis length, read"), ScaledRead.Bodies[0].Elements[0].Length, 0.0f);
		TestTrue(TEXT("scaled spine centre, read"), Capsule.Center.Equals(FVector(0.0, 0.0, 135.0), Tolerance));
		TestTrue(TEXT("scaled head box, read"), ScaledRead.Bodies[2].Elements[0].Size.Equals(FVector(16.0, 16.0, 20.0), Tolerance));
		const FAgentRagdollJointReadback& Joint = ScaledRead.Joints[1];
		TestTrue(TEXT("scaled hinge position"), Joint.Position.Equals(FVector(0.0, 0.0, 150.0), Tolerance));
		TestTrue(TEXT("scaled hinge parent position"), Joint.ParentPosition.Equals(FVector(0.0, 0.0, 150.0), Tolerance));
		TestTrue(TEXT("scaled hinge offset"), Joint.Offset.Equals(FVector(0.0, 0.0, 45.0), 0.01));
	}

	// Built again (a re-import), the same bodies and joints, once each.
	TestTrue(TEXT("built again"), UAgentPhysicsLibrary::BuildPhysicsAsset(Mesh, Path) == Asset);
	TestEqual(TEXT("bodies once"), Asset->SkeletalBodySetups.Num(), 3);
	TestEqual(TEXT("constraints once"), Asset->ConstraintSetup.Num(), 2);
	IFileManager::Get().DeleteDirectory(*FPaths::Combine(FPaths::AutomationTransientDir(), TEXT("BlenderAgent")), false, true);
	return true;
}


IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentPhysicsDeniedTest, "BlenderAgent.Physics.Denied",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentPhysicsDeniedTest::RunTest(const FString& Parameters)
{
	// An editor whose asset class permission list denies physics constraints (Unreal's own check,
	// FPhysicsAssetUtils::CanCreateConstraints): a ragdoll with joints is refused before anything goes, the
	// mesh's physics asset as Unreal made it.
	USkeletalMesh* Mesh = MakeMesh();
	UPhysicsAsset* Asset = Mesh->GetPhysicsAsset();
	const FString Path = WriteRagdoll(TEXT("Denied.physics.json"), Ragdoll);
	const FName Owner(TEXT("BlenderAgentPhysicsDeniedTest"));
	const TSharedRef<FPathPermissionList>& Permissions =
		FAssetToolsModule::GetModule().Get().GetAssetClassPathPermissionList(EAssetClassAction::CreateAsset);
	ON_SCOPE_EXIT
	{
		Permissions->UnregisterOwner(Owner);
		IFileManager::Get().DeleteDirectory(*FPaths::Combine(FPaths::AutomationTransientDir(), TEXT("BlenderAgent")), false, true);
	};
	Permissions->AddDenyListItem(Owner, UPhysicsConstraintTemplate::StaticClass()->GetPathName());
	AddExpectedMessagePlain(TEXT("may not create physics constraints"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	TestNull(TEXT("refused"), UAgentPhysicsLibrary::BuildPhysicsAsset(Mesh, Path));
	TestEqual(TEXT("the body Unreal made kept"), Asset->SkeletalBodySetups.Num(), 1);
	TestEqual(TEXT("the constraint Unreal made kept"), Asset->ConstraintSetup.Num(), 1);
	TestEqual(TEXT("its body still on the head"), Asset->SkeletalBodySetups[0]->BoneName, FName(TEXT("head")));

	// Allowed again: built.
	Permissions->UnregisterOwner(Owner);
	TestTrue(TEXT("built once allowed"), UAgentPhysicsLibrary::BuildPhysicsAsset(Mesh, Path) == Asset);
	TestEqual(TEXT("bodies"), Asset->SkeletalBodySetups.Num(), 3);
	TestEqual(TEXT("constraints"), Asset->ConstraintSetup.Num(), 2);
	return true;
}

#endif
