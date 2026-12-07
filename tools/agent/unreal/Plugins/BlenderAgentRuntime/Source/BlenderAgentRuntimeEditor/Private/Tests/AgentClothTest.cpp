// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentClothLibrary.h"
#include "AgentReadbackLibrary.h"
#include "AgentTestMesh.h"
#include "Algo/Reverse.h"
#include "ClothingAssetBase.h"
#include "Engine/SkeletalMesh.h"
#include "Misc/AutomationTest.h"
#include "Rendering/SkeletalMeshLODModel.h"
#include "Rendering/SkeletalMeshLODRenderData.h"
#include "Rendering/SkeletalMeshModel.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "UObject/UObjectHash.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace
{
/** The Skirt grid's masks, each point's values its own (to tell which point a vertex took them from): max distance
 * 5 cm a row down plus 0.25 cm a column across, the backstop radius 2 cm a row plus 0.5 cm a column. */
void SkirtMasks(TArray<float>& MaxDistance, TArray<float>& Backstop)
{
	for (int32 Index = 0; Index < 16; ++Index)
	{
		MaxDistance.Add(5.0f * (Index / 4) + 0.25f * (Index % 4));
		Backstop.Add(2.0f * (Index / 4) + 0.5f * (Index % 4));
	}
}

/** Whether Mesh's clothing asset at Index is the one whose GUID is Guid. */
bool IsAsset(const USkeletalMesh& Mesh, int32 Index, const FGuid& Guid)
{
	const TArray<UClothingAssetBase*>& Assets = Mesh.GetMeshClothingAssets();
	return Assets.IsValidIndex(Index) && Assets[Index] && Assets[Index]->GetAssetGuid() == Guid;
}

/** The index in SkirtPoints of the point at Vertex, or INDEX_NONE. */
int32 SkirtIndex(const FVector& Vertex)
{
	const TArray<FVector> Points = AgentTest::SkirtPoints();
	return Points.IndexOfByPredicate([&Vertex](const FVector& Point) { return Point.Equals(Vertex, 1e-3); });
}
} // namespace

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentClothBuildTest, "BlenderAgent.Cloth.Build",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentClothBuildTest::RunTest(const FString& Parameters)
{
	USkeletalMesh* Mesh = AgentTest::MakeSkinnedMesh(TEXT("SK_ClothFixture"));
	if (!TestNotNull(TEXT("the fixture mesh"), Mesh))
	{
		return false;
	}
	// The points in reverse order: a vertex takes the values of the point nearest it, not of its index.
	TArray<FVector> Points = AgentTest::SkirtPoints();
	TArray<float> MaxDistance;
	TArray<float> Backstop;
	SkirtMasks(MaxDistance, Backstop);
	Algo::Reverse(Points);
	Algo::Reverse(MaxDistance);
	Algo::Reverse(Backstop);
	const FName Skirt(TEXT("Skirt"));

	// Refused, the mesh unchanged: each says why.
	AddExpectedMessagePlain(TEXT("CreateClothFromMask: the mesh is None"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("has no LOD 1"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("no section of LOD 0 uses the slot 'Cape'"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("need one value each"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 2);
	AddExpectedMessagePlain(TEXT("max distance 3 must be a number 0 or above"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("backstop 2 must be a number 0 or above"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("point 5 is not finite"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("the preset must be skirt, coat or scarf"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("has no point within 0.5 cm"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	AddExpectedMessagePlain(TEXT("too small for Unreal's cloth"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	TestFalse(TEXT("no mesh"), UAgentClothLibrary::CreateClothFromMask(nullptr, 0, Skirt, Points, MaxDistance, Backstop, TEXT("skirt")));
	TestFalse(TEXT("no such LOD"), UAgentClothLibrary::CreateClothFromMask(Mesh, 1, Skirt, Points, MaxDistance, Backstop, TEXT("skirt")));
	TestFalse(TEXT("no section with that slot"),
		UAgentClothLibrary::CreateClothFromMask(Mesh, 0, TEXT("Cape"), Points, MaxDistance, Backstop, TEXT("skirt")));
	TArray<float> Short = MaxDistance;
	Short.Pop();
	TestFalse(TEXT("a value short"), UAgentClothLibrary::CreateClothFromMask(Mesh, 0, Skirt, Points, Short, Backstop, TEXT("skirt")));
	TestFalse(TEXT("no points"), UAgentClothLibrary::CreateClothFromMask(Mesh, 0, Skirt, {}, {}, {}, TEXT("skirt")));
	TArray<float> Negative = MaxDistance;
	Negative[3] = -1.0f;
	TestFalse(TEXT("a negative max distance"),
		UAgentClothLibrary::CreateClothFromMask(Mesh, 0, Skirt, Points, Negative, Backstop, TEXT("skirt")));
	TArray<float> NotANumber = Backstop;
	NotANumber[2] = NAN;
	TestFalse(TEXT("a backstop not a number"),
		UAgentClothLibrary::CreateClothFromMask(Mesh, 0, Skirt, Points, MaxDistance, NotANumber, TEXT("skirt")));
	TArray<FVector> Infinite = Points;
	Infinite[5].X = INFINITY;
	TestFalse(TEXT("a point not finite"),
		UAgentClothLibrary::CreateClothFromMask(Mesh, 0, Skirt, Infinite, MaxDistance, Backstop, TEXT("skirt")));
	TestFalse(TEXT("an unknown preset"),
		UAgentClothLibrary::CreateClothFromMask(Mesh, 0, Skirt, Points, MaxDistance, Backstop, TEXT("cape")));
	TArray<FVector> Elsewhere = Points;
	for (FVector& Point : Elsewhere)
	{
		Point.Y += 2.0;
	}
	TestFalse(TEXT("points not the slot's"),
		UAgentClothLibrary::CreateClothFromMask(Mesh, 0, Skirt, Elsewhere, MaxDistance, Backstop, TEXT("skirt")));
	TestFalse(TEXT("triangles too small"), UAgentClothLibrary::CreateClothFromMask(Mesh, 0, TEXT("Tiny"),
		AgentTest::TinyPoints(), {1.0f, 1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}, TEXT("skirt")));
	TestEqual(TEXT("no clothing after the refusals"), Mesh->GetMeshClothingAssets().Num(), 0);

	// Made: bound to the Skirt section, each vertex with its nearest point's values, the skirt preset.
	if (!TestTrue(TEXT("made"),
			UAgentClothLibrary::CreateClothFromMask(Mesh, 0, Skirt, Points, MaxDistance, Backstop, TEXT("skirt"))))
	{
		return false;
	}
	TArray<FAgentClothReadback> Cloth = UAgentReadbackLibrary::GetCloth(Mesh);
	if (!TestEqual(TEXT("clothing assets"), Cloth.Num(), 1))
	{
		return false;
	}
	TestEqual(TEXT("bound at LOD 0"), Cloth[0].Lod, 0);
	TestEqual(TEXT("bound to the Skirt section"), Cloth[0].Material, Skirt);
	TestEqual(TEXT("the section's index"), Cloth[0].Section, 1);
	if (TestEqual(TEXT("simulated vertices"), Cloth[0].Vertices.Num(), 16)
		&& TestEqual(TEXT("max distances"), Cloth[0].MaxDistance.Num(), 16)
		&& TestEqual(TEXT("backstop radii"), Cloth[0].BackstopRadius.Num(), 16)
		&& TestEqual(TEXT("backstop distances"), Cloth[0].BackstopDistance.Num(), 16))
	{
		TArray<float> WantMax;
		TArray<float> WantBackstop;
		SkirtMasks(WantMax, WantBackstop);
		for (int32 Vertex = 0; Vertex < 16; ++Vertex)
		{
			const int32 Index = SkirtIndex(Cloth[0].Vertices[Vertex]);
			if (!TestTrue(FString::Printf(TEXT("vertex %d is a skirt point"), Vertex), Index != INDEX_NONE))
			{
				continue;
			}
			TestNearlyEqual(FString::Printf(TEXT("vertex %d max distance"), Vertex), Cloth[0].MaxDistance[Vertex], WantMax[Index], 1e-3f);
			TestNearlyEqual(FString::Printf(TEXT("vertex %d backstop radius"), Vertex), Cloth[0].BackstopRadius[Vertex],
				WantBackstop[Index], 1e-3f);
			TestNearlyEqual(FString::Printf(TEXT("vertex %d backstop distance"), Vertex), Cloth[0].BackstopDistance[Vertex], 0.0f, 1e-6f);
		}
	}
	TestNearlyEqual(TEXT("skirt edge stiffness"), Cloth[0].EdgeStiffness, 1.0f, 1e-6f);
	TestNearlyEqual(TEXT("skirt bending stiffness"), Cloth[0].BendingStiffness, 0.5f, 1e-6f);
	TestNearlyEqual(TEXT("skirt damping"), Cloth[0].Damping, 0.01f, 1e-6f);
	TestNearlyEqual(TEXT("skirt gravity scale"), Cloth[0].GravityScale, 1.0f, 1e-6f);

	// Made again as a coat: the section's clothing replaced, not added to.
	TestTrue(TEXT("made again"),
		UAgentClothLibrary::CreateClothFromMask(Mesh, 0, Skirt, Points, MaxDistance, Backstop, TEXT("coat")));
	Cloth = UAgentReadbackLibrary::GetCloth(Mesh);
	if (TestEqual(TEXT("clothing assets after making it again"), Cloth.Num(), 1))
	{
		TestEqual(TEXT("still on the Skirt section"), Cloth[0].Material, Skirt);
		TestNearlyEqual(TEXT("coat bending stiffness"), Cloth[0].BendingStiffness, 0.8f, 1e-6f);
		TestNearlyEqual(TEXT("coat damping"), Cloth[0].Damping, 0.03f, 1e-6f);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentClothRebuildTest, "BlenderAgent.Cloth.Rebuild",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentClothRebuildTest::RunTest(const FString& Parameters)
{
	USkeletalMesh* Mesh = AgentTest::MakeSkinnedMesh(TEXT("SK_ClothRebuild"));
	if (!TestNotNull(TEXT("the fixture mesh"), Mesh))
	{
		return false;
	}
	TArray<float> SkirtMax;
	TArray<float> SkirtBackstop;
	SkirtMasks(SkirtMax, SkirtBackstop);
	const TArray<float> HairMax = {0.0f, 0.0f, 0.0f, 4.0f, 4.0f, 4.0f};
	// Two cloths, then the first made again (as a re-import does). A section names its clothing by its place in the
	// mesh's list of clothing assets, so taking the first one's old asset out moves the second's place down.
	if (!TestTrue(TEXT("the skirt"), UAgentClothLibrary::CreateClothFromMask(Mesh, 0, TEXT("Skirt"), AgentTest::SkirtPoints(),
			SkirtMax, SkirtBackstop, TEXT("skirt")))
		|| !TestTrue(TEXT("the hair"), UAgentClothLibrary::CreateClothFromMask(Mesh, 0, TEXT("Hair"), AgentTest::HairPoints(),
			HairMax, HairMax, TEXT("scarf"))))
	{
		return false;
	}
	const TArray<FAgentClothReadback> Before = UAgentReadbackLibrary::GetCloth(Mesh);
	const FAgentClothReadback* FirstSkirt =
		Before.FindByPredicate([](const FAgentClothReadback& Item) { return Item.Material == FName(TEXT("Skirt")); });
	if (!TestNotNull(TEXT("the skirt's clothing"), FirstSkirt))
	{
		return false;
	}
	const FString SkirtName = FirstSkirt->Name;
	TestTrue(TEXT("the skirt made again"), UAgentClothLibrary::CreateClothFromMask(Mesh, 0, TEXT("Skirt"), AgentTest::SkirtPoints(),
		SkirtMax, SkirtBackstop, TEXT("coat")));

	TestEqual(TEXT("clothing assets"), Mesh->GetMeshClothingAssets().Num(), 2);
	int32 Held = 0;
	ForEachObjectWithOuter(
		Mesh, [&Held](UObject* Object) { Held += Object->IsA<UClothingAssetBase>() ? 1 : 0; }, EGetObjectsFlags::None);
	TestEqual(TEXT("clothing assets the mesh holds (the replaced one gone)"), Held, 2);
	const TArray<FAgentClothReadback> After = UAgentReadbackLibrary::GetCloth(Mesh);
	const FAgentClothReadback* Skirt =
		After.FindByPredicate([](const FAgentClothReadback& Item) { return Item.Material == FName(TEXT("Skirt")); });
	if (TestNotNull(TEXT("the skirt's clothing made again"), Skirt))
	{
		TestEqual(TEXT("the skirt's clothing keeps its name"), Skirt->Name, SkirtName);
	}

	// Every clothed section, in the model, its build data and the render data, names its own clothing asset. Unreal's
	// mesh build binds every clothing asset again (FLODUtilities::RestoreClothingFromBackup), which sets these places
	// anew, so they hold even without RemoveCloth's own fixup; they catch an engine that stops doing so.
	const FSkeletalMeshLODModel& Model = Mesh->GetImportedModel()->LODModels[0];
	int32 Clothed = 0;
	for (int32 Index = 0; Index < Model.Sections.Num(); ++Index)
	{
		const FSkelMeshSection& Section = Model.Sections[Index];
		if (!Section.ClothingData.IsValid())
		{
			continue;
		}
		++Clothed;
		TestTrue(FString::Printf(TEXT("section %d names its clothing"), Index),
			IsAsset(*Mesh, Section.CorrespondClothAssetIndex, Section.ClothingData.AssetGuid));
		const FSkelMeshSourceSectionUserData* User = Model.UserSectionsData.Find(Section.OriginalDataSectionIndex);
		TestTrue(FString::Printf(TEXT("section %d's build data names its clothing"), Index),
			User && IsAsset(*Mesh, User->CorrespondClothAssetIndex, User->ClothingData.AssetGuid));
	}
	TestEqual(TEXT("clothed sections"), Clothed, 2);
	const FSkeletalMeshLODRenderData& Render = Mesh->GetResourceForRendering()->LODRenderData[0];
	for (int32 Index = 0; Index < Render.RenderSections.Num(); ++Index)
	{
		const FSkelMeshRenderSection& Section = Render.RenderSections[Index];
		if (Section.ClothingData.IsValid())
		{
			TestTrue(FString::Printf(TEXT("render section %d names its clothing"), Index),
				IsAsset(*Mesh, Section.CorrespondClothAssetIndex, Section.ClothingData.AssetGuid));
		}
	}
	return true;
}

#endif
