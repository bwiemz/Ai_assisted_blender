// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentReadbackLibrary.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/SkeletalMeshSocket.h"
#include "Engine/StaticMesh.h"
#include "Engine/StaticMeshSocket.h"
#include "Misc/AutomationTest.h"
#include "PhysicsEngine/BodySetup.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/SkeletalBodySetup.h"
#include "UObject/Package.h"

#if WITH_DEV_AUTOMATION_TESTS

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentReadbackLibraryTest, "BlenderAgent.Readback.Library",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentReadbackLibraryTest::RunTest(const FString& Parameters)
{
	// A physics asset's bodies in order, each with its bone and shapes by kind.
	UPhysicsAsset* Asset = NewObject<UPhysicsAsset>(GetTransientPackage(), NAME_None, RF_Transient);
	USkeletalBodySetup* Pelvis = NewObject<USkeletalBodySetup>(Asset, NAME_None, RF_Transient);
	Pelvis->BoneName = TEXT("pelvis");
	Pelvis->AggGeom.SphylElems.Add(FKSphylElem(10.0f, 20.0f));
	Pelvis->AggGeom.BoxElems.AddDefaulted();
	USkeletalBodySetup* Head = NewObject<USkeletalBodySetup>(Asset, NAME_None, RF_Transient);
	Head->BoneName = TEXT("head");
	Head->AggGeom.SphereElems.AddDefaulted();
	Asset->SkeletalBodySetups.Add(Pelvis);
	Asset->SkeletalBodySetups.Add(Head);
	const TArray<FAgentBodyReadback> Bodies = UAgentReadbackLibrary::GetBodies(Asset);
	if (TestEqual(TEXT("bodies"), Bodies.Num(), 2))
	{
		TestEqual(TEXT("first bone"), Bodies[0].Bone, FName(TEXT("pelvis")));
		TestEqual(TEXT("pelvis capsules"), Bodies[0].Shapes.Capsules, 1);
		TestEqual(TEXT("pelvis boxes"), Bodies[0].Shapes.Boxes, 1);
		TestEqual(TEXT("pelvis spheres"), Bodies[0].Shapes.Spheres, 0);
		TestEqual(TEXT("second bone"), Bodies[1].Bone, FName(TEXT("head")));
		TestEqual(TEXT("head spheres"), Bodies[1].Shapes.Spheres, 1);
	}

	// A static mesh's simple collision by shape; one never built has no levels to read.
	UStaticMesh* Mesh = NewObject<UStaticMesh>(GetTransientPackage(), NAME_None, RF_Transient);
	Mesh->CreateBodySetup();
	Mesh->GetBodySetup()->AggGeom.BoxElems.AddDefaulted();
	Mesh->GetBodySetup()->AggGeom.ConvexElems.AddDefaulted(2);
	const FAgentShapeCounts Collision = UAgentReadbackLibrary::GetCollision(Mesh);
	TestEqual(TEXT("collision boxes"), Collision.Boxes, 1);
	TestEqual(TEXT("collision convexes"), Collision.Convexes, 2);
	TestEqual(TEXT("collision capsules"), Collision.Capsules, 0);
	AddExpectedMessagePlain(TEXT("has no render data"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	TestEqual(TEXT("an unbuilt mesh's levels"), UAgentReadbackLibrary::GetLevels(Mesh).Num(), 0);

	// Sockets: a static mesh's (no bone), a skeletal mesh's own with their bones.
	UStaticMeshSocket* Top = NewObject<UStaticMeshSocket>(Mesh);
	Top->SocketName = TEXT("Top");
	Top->RelativeLocation = FVector(0.0, -5.0, 100.0);
	Mesh->AddSocket(Top);
	const TArray<FAgentSocketReadback> StaticSockets = UAgentReadbackLibrary::GetSockets(Mesh);
	if (TestEqual(TEXT("static sockets"), StaticSockets.Num(), 1))
	{
		TestEqual(TEXT("static socket name"), StaticSockets[0].Name, FName(TEXT("Top")));
		TestEqual(TEXT("static socket bone"), StaticSockets[0].Bone, FName(NAME_None));
		TestEqual(TEXT("static socket place"), StaticSockets[0].Location, FVector(0.0, -5.0, 100.0));
	}
	USkeletalMesh* Skeletal = NewObject<USkeletalMesh>(GetTransientPackage(), NAME_None, RF_Transient);
	USkeletalMeshSocket* Grip = NewObject<USkeletalMeshSocket>(Skeletal);
	Grip->SocketName = TEXT("Grip");
	Grip->BoneName = TEXT("hand_r");
	Grip->RelativeLocation = FVector(1.0, 2.0, 3.0);
	Skeletal->GetMeshOnlySocketList().Add(Grip);  // AddSocket wants the bone in a skeleton this mesh lacks
	const TArray<FAgentSocketReadback> BoneSockets = UAgentReadbackLibrary::GetSockets(Skeletal);
	if (TestEqual(TEXT("skeletal sockets"), BoneSockets.Num(), 1))
	{
		TestEqual(TEXT("skeletal socket bone"), BoneSockets[0].Bone, FName(TEXT("hand_r")));
		TestEqual(TEXT("skeletal socket place"), BoneSockets[0].Location, FVector(1.0, 2.0, 3.0));
	}

	// None (or the wrong kind of object) reads as nothing, with a warning each.
	AddExpectedMessagePlain(TEXT("is not a static or skeletal mesh"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 3);
	AddExpectedMessagePlain(TEXT("has no body setup"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("the physics asset is None"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("the mesh is None"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	TestEqual(TEXT("levels of None"), UAgentReadbackLibrary::GetLevels(nullptr).Num(), 0);
	TestEqual(TEXT("levels of a physics asset"), UAgentReadbackLibrary::GetLevels(Asset).Num(), 0);
	TestEqual(TEXT("collision of None"), UAgentReadbackLibrary::GetCollision(nullptr).Boxes, 0);
	TestEqual(TEXT("bodies of None"), UAgentReadbackLibrary::GetBodies(nullptr).Num(), 0);
	TestEqual(TEXT("bones of None"), UAgentReadbackLibrary::GetBones(nullptr).Num(), 0);
	TestEqual(TEXT("sockets of None"), UAgentReadbackLibrary::GetSockets(nullptr).Num(), 0);
	return true;
}

#endif
