// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentClothLibrary.h"
#include "AgentClothTesting.h"
#include "AgentReadbackLibrary.h"
#include "AgentTestMesh.h"
#include "Algo/Reverse.h"
#include "ClothingAssetBase.h"
#include "ClothingAssetFactoryInterface.h"
#include "ClothingSystemEditorInterfaceModule.h"
#include "Engine/SkeletalMesh.h"
#include "Misc/AutomationTest.h"
#include "Modules/ModuleManager.h"
#include "Rendering/SkeletalMeshLODModel.h"
#include "Rendering/SkeletalMeshLODRenderData.h"
#include "Rendering/SkeletalMeshModel.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "SkeletalMeshClothingSystemUtilities.h"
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

/** How many clothing assets Mesh holds (listed or not). */
int32 Held(USkeletalMesh& Mesh)
{
	int32 Total = 0;
	ForEachObjectWithOuter(
		&Mesh, [&Total](UObject* Object) { Total += Object->IsA<UClothingAssetBase>() ? 1 : 0; }, EGetObjectsFlags::None);
	return Total;
}

/** That each clothed section of Mesh's LOD 0, in the model and its build data, names its own clothing asset (Kind
 * says when), and that Clothed sections are. */
void ExpectNamed(FAutomationTestBase& Test, const USkeletalMesh& Mesh, const FString& Kind, int32 Clothed)
{
	const FSkeletalMeshLODModel& Model = Mesh.GetImportedModel()->LODModels[0];
	int32 Found = 0;
	for (int32 Index = 0; Index < Model.Sections.Num(); ++Index)
	{
		const FSkelMeshSection& Section = Model.Sections[Index];
		if (!Section.ClothingData.IsValid())
		{
			continue;
		}
		++Found;
		Test.TestTrue(FString::Printf(TEXT("%s: section %d names its clothing"), *Kind, Index),
			IsAsset(Mesh, Section.CorrespondClothAssetIndex, Section.ClothingData.AssetGuid));
		const FSkelMeshSourceSectionUserData* User = Model.UserSectionsData.Find(Section.OriginalDataSectionIndex);
		Test.TestTrue(FString::Printf(TEXT("%s: section %d's build data names its clothing"), *Kind, Index),
			User && IsAsset(Mesh, User->CorrespondClothAssetIndex, User->ClothingData.AssetGuid));
	}
	Test.TestEqual(FString::Printf(TEXT("%s: clothed sections"), *Kind), Found, Clothed);
}

/** The Skirt and Hair cloths made on Mesh as BlenderAgent.Cloth.Rebuild makes them; false if either is refused. */
bool MakeSkirtAndHair(FAutomationTestBase& Test, USkeletalMesh* Mesh)
{
	TArray<float> SkirtMax;
	TArray<float> SkirtBackstop;
	SkirtMasks(SkirtMax, SkirtBackstop);
	const TArray<float> HairMax = {0.0f, 0.0f, 0.0f, 4.0f, 4.0f, 4.0f};
	return Test.TestTrue(TEXT("the skirt"), UAgentClothLibrary::CreateClothFromMask(Mesh, 0, TEXT("Skirt"),
			   AgentTest::SkirtPoints(), SkirtMax, SkirtBackstop, TEXT("skirt")))
		&& Test.TestTrue(TEXT("the hair"), UAgentClothLibrary::CreateClothFromMask(Mesh, 0, TEXT("Hair"), AgentTest::HairPoints(),
			   HairMax, HairMax, TEXT("scarf")));
}

/** The Skirt cloth made again on Mesh with Preset. */
bool MakeSkirtAgain(USkeletalMesh* Mesh, const TCHAR* Preset)
{
	TArray<float> SkirtMax;
	TArray<float> SkirtBackstop;
	SkirtMasks(SkirtMax, SkirtBackstop);
	return UAgentClothLibrary::CreateClothFromMask(Mesh, 0, TEXT("Skirt"), AgentTest::SkirtPoints(), SkirtMax, SkirtBackstop,
		Preset);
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


IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentClothFailTest, "BlenderAgent.Cloth.Fail",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentClothFailTest::RunTest(const FString& Parameters)
{
	using AgentClothTesting::EFailure;
	USkeletalMesh* Mesh = AgentTest::MakeSkinnedMesh(TEXT("SK_ClothFail"));
	if (!TestNotNull(TEXT("the fixture mesh"), Mesh) || !MakeSkirtAndHair(*this, Mesh))
	{
		return false;
	}
	const TArray<UClothingAssetBase*> Listed = Mesh->GetMeshClothingAssets();
	const TArray<FAgentClothReadback> Before = UAgentReadbackLibrary::GetCloth(Mesh);
	ON_SCOPE_EXIT
	{
		AgentClothTesting::NextFailure = EFailure::None;
	};
	// Unreal making no clothing from the section, or refusing to bind it: false with an error, the section keeps the
	// clothing it had (the first cloth's place in the list too, which the second's section names), and the mesh holds
	// no new asset.
	AddExpectedMessagePlain(TEXT("keeps the clothing it had"), ELogVerbosity::Error, EAutomationExpectedMessageFlags::Contains, 2);
	AddExpectedMessagePlain(TEXT("as LOD1 does not exist"), ELogVerbosity::Warning, EAutomationExpectedMessageFlags::Contains, 1);
	for (const EFailure Failure : {EFailure::Factory, EFailure::Bind})
	{
		const FString Kind = Failure == EFailure::Factory ? TEXT("no clothing made") : TEXT("the bind refused");
		AgentClothTesting::NextFailure = Failure;
		{
			// The places as this library leaves them, before Unreal's mesh build binds every clothing asset anew (held
			// off by this outer scope): the hair's section, after the skirt's place, names the hair again.
			FScopedSkeletalMeshPostEditChange Unbuilt(Mesh);
			TestFalse(FString::Printf(TEXT("%s: refused"), *Kind), MakeSkirtAgain(Mesh, TEXT("coat")));
			ExpectNamed(*this, *Mesh, Kind + TEXT(" (before the build)"), 2);
		}
		TestTrue(FString::Printf(TEXT("%s: met"), *Kind), AgentClothTesting::NextFailure == EFailure::None);
		TestTrue(FString::Printf(TEXT("%s: the same clothing assets, in the same places"), *Kind),
			Mesh->GetMeshClothingAssets() == Listed);
		TestEqual(FString::Printf(TEXT("%s: clothing assets the mesh holds"), *Kind), Held(*Mesh), 2);
		const TArray<FAgentClothReadback> After = UAgentReadbackLibrary::GetCloth(Mesh);
		if (TestEqual(FString::Printf(TEXT("%s: cloths read back"), *Kind), After.Num(), Before.Num()))
		{
			for (int32 Index = 0; Index < After.Num(); ++Index)
			{
				TestEqual(FString::Printf(TEXT("%s: cloth %d's name"), *Kind, Index), After[Index].Name, Before[Index].Name);
				TestEqual(FString::Printf(TEXT("%s: cloth %d's section"), *Kind, Index), After[Index].Section,
					Before[Index].Section);
				TestEqual(FString::Printf(TEXT("%s: cloth %d's slot"), *Kind, Index), After[Index].Material,
					Before[Index].Material);
				TestNearlyEqual(FString::Printf(TEXT("%s: cloth %d's bending stiffness (its preset kept)"), *Kind, Index),
					After[Index].BendingStiffness, Before[Index].BendingStiffness, 1e-6f);
			}
		}
		ExpectNamed(*this, *Mesh, Kind, 2);
	}

	// Asked again with nothing failing: made, nothing the failures left in its way.
	{
		FScopedSkeletalMeshPostEditChange Unbuilt(Mesh);
		TestTrue(TEXT("made after the failures"), MakeSkirtAgain(Mesh, TEXT("coat")));
		ExpectNamed(*this, *Mesh, TEXT("made (before the build)"), 2);
	}
	TestEqual(TEXT("clothing assets the mesh holds then"), Held(*Mesh), 2);
	const TArray<FAgentClothReadback> Made = UAgentReadbackLibrary::GetCloth(Mesh);
	const FAgentClothReadback* Skirt =
		Made.FindByPredicate([](const FAgentClothReadback& Item) { return Item.Material == FName(TEXT("Skirt")); });
	if (TestNotNull(TEXT("the skirt's clothing"), Skirt))
	{
		TestNearlyEqual(TEXT("the skirt a coat now"), Skirt->BendingStiffness, 0.8f, 1e-6f);
	}
	ExpectNamed(*this, *Mesh, TEXT("made"), 2);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentClothDropTest, "BlenderAgent.Cloth.Drop",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentClothDropTest::RunTest(const FString& Parameters)
{
	USkeletalMesh* Mesh = AgentTest::MakeSkinnedMesh(TEXT("SK_ClothDrop"));
	if (!TestNotNull(TEXT("the fixture mesh"), Mesh) || !MakeSkirtAndHair(*this, Mesh))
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
	const int32 SkirtSection = FirstSkirt->Section;

	// A cloth file without the skirt (a re-export that dropped it): the skirt's clothing removed, the hair's kept.
	TestEqual(TEXT("the skirt's section cleared"), UAgentClothLibrary::RemoveClothExcept(Mesh, {TEXT("Hair")}), 1);
	TArray<FAgentClothReadback> After = UAgentReadbackLibrary::GetCloth(Mesh);
	if (TestEqual(TEXT("cloths left"), After.Num(), 1))
	{
		TestEqual(TEXT("the hair's"), After[0].Material, FName(TEXT("Hair")));
	}
	TestEqual(TEXT("clothing assets listed"), Mesh->GetMeshClothingAssets().Num(), 1);
	TestEqual(TEXT("clothing assets the mesh holds"), Held(*Mesh), 1);
	ExpectNamed(*this, *Mesh, TEXT("the skirt dropped"), 1);
	TestEqual(TEXT("nothing more to drop"), UAgentClothLibrary::RemoveClothExcept(Mesh, {TEXT("Hair")}), 0);

	// Clothing BlenderAgent did not make (Unreal's editor makes it with the same factory) is left alone: with no cloth
	// file at all, only the hair's goes.
	UClothingAssetFactoryBase* Factory =
		FModuleManager::LoadModuleChecked<FClothingSystemEditorInterfaceModule>(TEXT("ClothingSystemEditorInterface"))
			.GetClothingAssetFactory();
	FSkeletalMeshClothBuildParams Params;
	Params.LodIndex = 0;
	Params.SourceSection = SkirtSection;
	Params.AssetName = TEXT("HandMade");
	Params.bRemoveFromMesh = false;
	UClothingAssetBase* HandMade = Factory != nullptr ? Factory->CreateFromSkeletalMesh(Mesh, Params) : nullptr;
	if (!TestNotNull(TEXT("clothing made by hand"), HandMade))
	{
		return false;
	}
	Mesh->AddClothingAsset(HandMade);
	TestTrue(TEXT("bound by hand"),
		FSkeletalMeshClothingSystemUtilities::AssignClothingToSection(Mesh, HandMade, 0, SkirtSection, 0, nullptr));
	TestEqual(TEXT("no cloth file: the hair's section cleared"), UAgentClothLibrary::RemoveClothExcept(Mesh, {}), 1);
	After = UAgentReadbackLibrary::GetCloth(Mesh);
	if (TestEqual(TEXT("cloths left then"), After.Num(), 1))
	{
		TestEqual(TEXT("the one made by hand"), After[0].Name, HandMade->GetName());
	}
	ExpectNamed(*this, *Mesh, TEXT("the hair dropped"), 1);

	AddExpectedMessagePlain(TEXT("RemoveClothExcept: the mesh is None"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	TestEqual(TEXT("no mesh"), UAgentClothLibrary::RemoveClothExcept(nullptr, {}), -1);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentClothDropAllTest, "BlenderAgent.Cloth.DropAll",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentClothDropAllTest::RunTest(const FString& Parameters)
{
	// Every cloth taken off in one call rebuilds the mesh once, not once a section. Made in both orders, so that one
	// mesh takes off first the clothing listed first, moving the other's place before it is taken off.
	for (const bool bSkirtFirst : {true, false})
	{
		const FString Order = bSkirtFirst ? TEXT("skirt first") : TEXT("hair first");
		USkeletalMesh* Mesh = AgentTest::MakeSkinnedMesh(bSkirtFirst ? TEXT("SK_ClothDropAllA") : TEXT("SK_ClothDropAllB"));
		if (!TestNotNull(TEXT("the fixture mesh"), Mesh))
		{
			return false;
		}
		const TArray<float> HairMax = {0.0f, 0.0f, 0.0f, 4.0f, 4.0f, 4.0f};
		const bool bHair = bSkirtFirst || UAgentClothLibrary::CreateClothFromMask(Mesh, 0, TEXT("Hair"),
			AgentTest::HairPoints(), HairMax, HairMax, TEXT("scarf"));
		const bool bMade = bSkirtFirst ? MakeSkirtAndHair(*this, Mesh) : bHair && MakeSkirtAgain(Mesh, TEXT("skirt"));
		if (!TestTrue(FString::Printf(TEXT("%s: both cloths made"), *Order), bMade)
			|| !TestEqual(FString::Printf(TEXT("%s: two clothing assets"), *Order), Mesh->GetMeshClothingAssets().Num(), 2))
		{
			return false;
		}
		int32 Rebuilds = 0;
		const FDelegateHandle Counting = Mesh->GetOnMeshChanged().AddLambda([&Rebuilds]() { ++Rebuilds; });
		const int32 Removed = UAgentClothLibrary::RemoveClothExcept(Mesh, {});
		Mesh->GetOnMeshChanged().Remove(Counting);
		TestEqual(FString::Printf(TEXT("%s: both sections cleared"), *Order), Removed, 2);
		TestEqual(FString::Printf(TEXT("%s: one rebuild"), *Order), Rebuilds, 1);
		TestEqual(FString::Printf(TEXT("%s: no cloth left"), *Order), UAgentReadbackLibrary::GetCloth(Mesh).Num(), 0);
		TestEqual(FString::Printf(TEXT("%s: no clothing asset listed"), *Order), Mesh->GetMeshClothingAssets().Num(), 0);
		TestEqual(FString::Printf(TEXT("%s: none held"), *Order), Held(*Mesh), 0);
		ExpectNamed(*this, *Mesh, Order, 0);
	}
	return true;
}

#endif
