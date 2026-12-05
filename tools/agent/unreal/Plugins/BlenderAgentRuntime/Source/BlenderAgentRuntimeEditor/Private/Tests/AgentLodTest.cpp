// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentLodLibrary.h"
#include "AgentReadbackLibrary.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/SkinnedAssetCommon.h"
#include "Misc/AutomationTest.h"
#include "Rendering/SkeletalMeshLODModel.h"
#include "Rendering/SkeletalMeshModel.h"
#include "UObject/Package.h"

#if WITH_DEV_AUTOMATION_TESTS

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentLodScreenSizesTest, "BlenderAgent.Lod.ScreenSizes",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentLodScreenSizesTest::RunTest(const FString& Parameters)
{
	// A skeletal mesh of two levels: each gets its size, and the readback finds it on that level.
	USkeletalMesh* Mesh = NewObject<USkeletalMesh>(GetTransientPackage(), NAME_None, RF_Transient);
	Mesh->AddLODInfo();
	Mesh->AddLODInfo();
	Mesh->GetImportedModel()->LODModels.Add(new FSkeletalMeshLODModel());
	Mesh->GetImportedModel()->LODModels.Add(new FSkeletalMeshLODModel());
	TestTrue(TEXT("set"), UAgentLodLibrary::SetScreenSizes(Mesh, {1.0f, 0.4f}));
	TestEqual(TEXT("level 1's size"), Mesh->GetLODInfo(1)->ScreenSize.Default, 0.4f);
	const TArray<FAgentLevelReadback> Levels = UAgentReadbackLibrary::GetLevels(Mesh);
	if (TestEqual(TEXT("levels read"), Levels.Num(), 2))
	{
		TestEqual(TEXT("level 0's size read"), Levels[0].ScreenSize, 1.0f);
		TestEqual(TEXT("level 1's size read"), Levels[1].ScreenSize, 0.4f);
	}

	// Refused, the mesh as it was: the wrong count, a size not above 0, None.
	AddExpectedMessagePlain(TEXT("has 2 LOD levels, not 3"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("is not a number above 0"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 2);
	AddExpectedMessagePlain(TEXT("SetScreenSizes: the mesh is None"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	TestFalse(TEXT("three sizes for two levels"), UAgentLodLibrary::SetScreenSizes(Mesh, {1.0f, 0.5f, 0.25f}));
	TestFalse(TEXT("a zero size"), UAgentLodLibrary::SetScreenSizes(Mesh, {1.0f, 0.0f}));
	TestFalse(TEXT("a NaN size"), UAgentLodLibrary::SetScreenSizes(Mesh, {FMath::Sqrt(-1.0f), 0.5f}));
	TestFalse(TEXT("None"), UAgentLodLibrary::SetScreenSizes(nullptr, {1.0f}));
	TestEqual(TEXT("level 0's size kept"), Mesh->GetLODInfo(0)->ScreenSize.Default, 1.0f);
	TestEqual(TEXT("level 1's size kept"), Mesh->GetLODInfo(1)->ScreenSize.Default, 0.4f);
	return true;
}

#endif
