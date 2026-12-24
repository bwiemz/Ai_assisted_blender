// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentSpringData.h"
#include "AgentSpringDataFactory.h"
#include "HAL/FileManager.h"
#include "Misc/AutomationTest.h"
#include "Misc/FeedbackContext.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "UObject/Package.h"

#if WITH_DEV_AUTOMATION_TESTS

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentSpringImportTest, "BlenderAgent.Springs.Import",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::ProductFilter)

bool FAgentSpringImportTest::RunTest(const FString& Parameters)
{
	UAgentSpringDataFactory* Factory = NewObject<UAgentSpringDataFactory>();
	TestTrue(TEXT("takes <name>.springs.json"), Factory->FactoryCanImport(TEXT("/x/Hero.springs.json")));
	TestFalse(TEXT("leaves other JSON"), Factory->FactoryCanImport(TEXT("/x/Hero.json")));
	TestFalse(TEXT("leaves the physics JSON"), Factory->FactoryCanImport(TEXT("/x/Hero.physics.json")));

	const FString Folder = FPaths::Combine(FPaths::ProjectSavedDir(), TEXT("AgentSpringImportTest"));
	const FString Good = FPaths::Combine(Folder, TEXT("Hero.springs.json"));
	const FString Bad = FPaths::Combine(Folder, TEXT("Broken.springs.json"));
	FFileHelper::SaveStringToFile(TEXT(R"({"format": "AGENT_UE", "version": 1, "colliders": [{"bone": "spine", "radius": 8.0, "head": [0, 0, 100], "tail": [0, 0, 130]}], "springs": [{"name": "hair", "bones": ["hair_01", "hair_02", "hair_02_tip"], "stiffness": 1.5, "drag": 0.5, "gravity_power": 0.2, "gravity_dir": [0, 0, -1], "hit_radius": 1.0}]})"), *Good);
	FFileHelper::SaveStringToFile(TEXT(R"({"format": "AGENT_UE", "version": 1, "springs": [{"name": "hair"}], "colliders": []})"), *Bad);

	bool bCanceled = false;
	UObject* Made = Factory->FactoryCreateFile(UAgentSpringData::StaticClass(), GetTransientPackage(),
		TEXT("DA_Hero_Springs"), RF_Transient, Good, nullptr, GWarn, bCanceled);
	const UAgentSpringData* Data = Cast<UAgentSpringData>(Made);
	if (TestNotNull(TEXT("the springs asset"), Data))
	{
		TestEqual(TEXT("its name"), Data->GetFName(), FName(TEXT("DA_Hero_Springs")));
		if (TestEqual(TEXT("springs"), Data->Springs.Num(), 1) && TestEqual(TEXT("colliders"), Data->Colliders.Num(), 1))
		{
			TestEqual(TEXT("joints"), Data->Springs[0].Bones.Num(), 3);
			TestEqual(TEXT("stiffness"), Data->Springs[0].Stiffness, 1.5);
			TestEqual(TEXT("collider tail (cm)"), Data->Colliders[0].Tail, FVector(0.0, 0.0, 130.0));
		}
	}
	AddExpectedError(TEXT("is not BlenderAgent springs"), EAutomationExpectedErrorFlags::Contains, 1);
	UObject* Refused = Factory->FactoryCreateFile(UAgentSpringData::StaticClass(), GetTransientPackage(),
		TEXT("DA_Broken_Springs"), RF_Transient, Bad, nullptr, GWarn, bCanceled);
	TestNull(TEXT("a broken file makes no asset"), Refused);
	IFileManager::Get().DeleteDirectory(*Folder, false, true);
	return true;
}

#endif // WITH_DEV_AUTOMATION_TESTS
