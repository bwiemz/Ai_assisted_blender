// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentGameplayData.h"
#include "AgentTraversalLibrary.h"

#include "Components/StaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Engine/StaticMeshActor.h"
#include "Engine/World.h"
#include "Misc/AutomationTest.h"
#include "Tests/AutomationCommon.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace AgentGameplayQueryTest
{
FAgentLedge Ledge(const TCHAR* Object, const FVector& Start, const FVector& End)
{
	FAgentLedge Out;
	Out.Object = Object;
	Out.Start = Start;
	Out.End = End;
	Out.Normal = FVector(0.0, -1.0, 0.0);
	return Out;
}

FAgentGrapplePoint Grapple(const FVector& Position)
{
	FAgentGrapplePoint Out;
	Out.Position = Position;
	Out.Normal = FVector(0.0, 0.0, 1.0);
	Out.VisibleFrom = 1;
	return Out;
}

/** Ledges: Wall from (0, 0, 100) to (200, 0, 100); Roof from (0, 500, 300) to (0, 700, 300); Twin, Wall's copy (a tie
 * Wall wins); Post, a point at (1000, 0, 0). A vault, Crate, from (0, 300, 80) to (0, 400, 80), and Fence from (0,
 * 1000, 80) to (100, 1000, 80). Grapple points: Near at (500, 0, 600) and Far at (500, 400, 600). */
UAgentGameplayData* MakeData()
{
	UAgentGameplayData* Data = NewObject<UAgentGameplayData>(GetTransientPackage(), NAME_None, RF_Transient);
	Data->Ledges = {Ledge(TEXT("Wall"), FVector(0.0, 0.0, 100.0), FVector(200.0, 0.0, 100.0)),
		Ledge(TEXT("Roof"), FVector(0.0, 500.0, 300.0), FVector(0.0, 700.0, 300.0)),
		Ledge(TEXT("Twin"), FVector(0.0, 0.0, 100.0), FVector(200.0, 0.0, 100.0)),
		Ledge(TEXT("Post"), FVector(1000.0, 0.0, 0.0), FVector(1000.0, 0.0, 0.0))};
	FAgentVault Crate;
	Crate.Object = TEXT("Crate");
	Crate.Start = FVector(0.0, 300.0, 80.0);
	Crate.End = FVector(0.0, 400.0, 80.0);
	Crate.Height = 80.0;
	Crate.Depth = 60.0;
	FAgentVault Fence = Crate;
	Fence.Object = TEXT("Fence");
	Fence.Start = FVector(0.0, 1000.0, 80.0);
	Fence.End = FVector(100.0, 1000.0, 80.0);
	Data->Vaults = {Crate, Fence};
	Data->GrapplePoints = {Grapple(FVector(500.0, 0.0, 600.0)), Grapple(FVector(500.0, 400.0, 600.0))};
	return Data;
}

/** A static Cube (100 cm a side) at Centre, scaled by Scale, in World. */
AStaticMeshActor* Box(UWorld* World, const FVector& Centre, const FVector& Scale)
{
	UStaticMesh* Cube = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube.Cube"));
	AStaticMeshActor* Actor = World->SpawnActor<AStaticMeshActor>(Centre, FRotator::ZeroRotator);
	Actor->GetStaticMeshComponent()->SetStaticMesh(Cube);
	Actor->SetActorScale3D(Scale);
	return Actor;
}
} // namespace AgentGameplayQueryTest

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentGameplayQueryTest, "BlenderAgent.Gameplay.Query",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentGameplayQueryTest::RunTest(const FString& Parameters)
{
	using namespace AgentGameplayQueryTest;
	const UAgentGameplayData* Data = MakeData();

	// Ledges: the nearest by the nearest point of each edge.
	FAgentLedge Found;
	TestTrue(TEXT("a ledge near Wall"), UAgentTraversalLibrary::FindNearestLedge(Data, FVector(100.0, -50.0, 120.0),
		200.0f, Found));
	TestEqual(TEXT("Wall, not its twin (a tie goes to the first)"), Found.Object, FString(TEXT("Wall")));
	TestTrue(TEXT("a ledge near Roof"), UAgentTraversalLibrary::FindNearestLedge(Data, FVector(-30.0, 600.0, 260.0),
		200.0f, Found));
	TestEqual(TEXT("Roof"), Found.Object, FString(TEXT("Roof")));
	TestEqual(TEXT("Roof's start"), Found.Start, FVector(0.0, 500.0, 300.0));
	// Past Wall's end: the distance is to the end, 50 cm from (250, 0, 100).
	TestTrue(TEXT("Wall's end at 50 cm"), UAgentTraversalLibrary::FindNearestLedge(Data, FVector(250.0, 0.0, 100.0),
		50.0f, Found));
	TestEqual(TEXT("Wall again"), Found.Object, FString(TEXT("Wall")));
	TestTrue(TEXT("a point ledge"), UAgentTraversalLibrary::FindNearestLedge(Data, FVector(1000.0, 30.0, 40.0),
		50.0f, Found));
	TestEqual(TEXT("Post"), Found.Object, FString(TEXT("Post")));
	FAgentLedge Kept = Ledge(TEXT("Kept"), FVector::ZeroVector, FVector::ZeroVector);
	TestFalse(TEXT("none within 49 cm"), UAgentTraversalLibrary::FindNearestLedge(Data, FVector(250.0, 0.0, 100.0),
		49.0f, Kept));
	TestFalse(TEXT("no data"), UAgentTraversalLibrary::FindNearestLedge(nullptr, FVector::ZeroVector, 1.0e6f, Kept));
	TestFalse(TEXT("a negative distance"), UAgentTraversalLibrary::FindNearestLedge(Data, FVector(100.0, 0.0, 100.0),
		-1.0f, Kept));
	TestEqual(TEXT("Out unchanged when nothing is found"), Kept.Object, FString(TEXT("Kept")));

	// Vaults.
	FAgentVault Vault;
	TestTrue(TEXT("a vault near Crate"), UAgentTraversalLibrary::FindVault(Data, FVector(50.0, 350.0, 0.0), 150.0f,
		Vault));
	TestEqual(TEXT("Crate"), Vault.Object, FString(TEXT("Crate")));
	TestEqual(TEXT("its height"), Vault.Height, 80.0);
	TestTrue(TEXT("a vault near Fence"), UAgentTraversalLibrary::FindVault(Data, FVector(60.0, 950.0, 80.0), 150.0f,
		Vault));
	TestEqual(TEXT("Fence"), Vault.Object, FString(TEXT("Fence")));
	TestFalse(TEXT("no vault within 10 cm"), UAgentTraversalLibrary::FindVault(Data, FVector(50.0, 350.0, 0.0), 10.0f,
		Vault));
	TestEqual(TEXT("the vault unchanged"), Vault.Object, FString(TEXT("Fence")));

	// Grapple points without a world: every point can be seen.
	FAgentGrapplePoint Point;
	const FVector Location(500.0, 100.0, 600.0);
	const FVector Eyes(0.0, 200.0, 1000.0);
	TestTrue(TEXT("a grapple point, no world"), UAgentTraversalLibrary::FindGrapplePoint(nullptr, Data, Location,
		1000.0f, Eyes, Point));
	TestEqual(TEXT("Near, the nearest"), Point.Position, FVector(500.0, 0.0, 600.0));
	TestFalse(TEXT("none within 99 cm"), UAgentTraversalLibrary::FindGrapplePoint(nullptr, Data, Location, 99.0f, Eyes,
		Point));

	// In a world: a pillar between the eyes and Near hides it; Far stands on a cube's top face, which does not.
	FTestWorldWrapper Wrapper;
	if (!TestTrue(TEXT("a test world"), Wrapper.CreateTestWorld(EWorldType::Game)))
	{
		return false;
	}
	UWorld* World = Wrapper.GetTestWorld();
	AStaticMeshActor* Pillar = Box(World, FVector(250.0, 100.0, 800.0), FVector(0.5, 0.5, 4.0));
	Box(World, FVector(500.0, 400.0, 550.0), FVector(1.0, 1.0, 1.0));
	Wrapper.TickTestWorld();
	TestTrue(TEXT("a grapple point the eyes see"), UAgentTraversalLibrary::FindGrapplePoint(World, Data, Location,
		1000.0f, Eyes, Point));
	TestEqual(TEXT("Far: Near is hidden"), Point.Position, FVector(500.0, 400.0, 600.0));
	TestTrue(TEXT("from beside the pillar"), UAgentTraversalLibrary::FindGrapplePoint(World, Data, Location, 1000.0f,
		FVector(500.0, -200.0, 1000.0), Point));
	TestEqual(TEXT("Near, seen from elsewhere"), Point.Position, FVector(500.0, 0.0, 600.0));
	TestFalse(TEXT("Far is beyond 299 cm"), UAgentTraversalLibrary::FindGrapplePoint(World, Data, Location, 299.0f,
		Eyes, Point));
	// The looker's own body hides nothing from its eyes: the pillar, as the looker (the world context, or a component
	// of it, as an ability or a character's Blueprint passes), does not hide Near.
	TestTrue(TEXT("the looker's own body hides nothing"), UAgentTraversalLibrary::FindGrapplePoint(Pillar, Data,
		Location, 1000.0f, Eyes, Point));
	TestEqual(TEXT("Near, past the looker's own body"), Point.Position, FVector(500.0, 0.0, 600.0));
	TestTrue(TEXT("nor a component of it"), UAgentTraversalLibrary::FindGrapplePoint(Pillar->GetStaticMeshComponent(),
		Data, Location, 1000.0f, Eyes, Point));
	TestEqual(TEXT("Near, past the looker's own component"), Point.Position, FVector(500.0, 0.0, 600.0));
	Wrapper.DestroyTestWorld(false);

	// The distance to a segment the queries measure by, and the abilities report.
	const FVector Start(0.0, 0.0, 100.0);
	const FVector End(200.0, 0.0, 100.0);
	TestEqual(TEXT("beside a segment"), UAgentTraversalLibrary::SegmentDistance(FVector(100.0, -50.0, 100.0), Start, End), 50.0);
	TestEqual(TEXT("past its end"), UAgentTraversalLibrary::SegmentDistance(FVector(203.0, 4.0, 100.0), Start, End), 5.0);
	TestEqual(TEXT("before its start"), UAgentTraversalLibrary::SegmentDistance(FVector(-6.0, 0.0, 108.0), Start, End), 10.0);
	TestEqual(TEXT("a segment that is a point"), UAgentTraversalLibrary::SegmentDistance(FVector(3.0, 4.0, 0.0),
		FVector::ZeroVector, FVector::ZeroVector), 5.0);
	return true;
}

#endif
