// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentDataFactories.h"
#include "AgentGameplayData.h"

#include "Misc/AutomationTest.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace AgentGameplayImportTest
{
/* export_gameplay's file for UE5: two ledges, a vault, two grapple points, a climbable wall and a tagged trigger. */
const TCHAR* GameplayJson = TEXT(R"json({"format": "AGENT_GAMEPLAY", "target": "UE5", "units": {"per_meter": 100.0},
"ledges": [{"object": "Wall", "start": [0.0, 0.0, 100.0], "end": [200.0, 0.0, 100.0], "normal": [0.0, -1.0, 0.0]},
 {"object": "Roof", "start": [0.0, 500.0, 300.0], "end": [0.0, 700.0, 300.0], "normal": [-1.0, 0.0, 0.0]}],
"vaults": [{"object": "Crate", "start": [0.0, 300.0, 80.0], "end": [0.0, 400.0, 80.0], "normal": [1.0, 0.0, 0.0], "height": 80.0, "depth": 60.0}],
"grapple_points": [{"position": [500.0, 0.0, 600.0], "normal": [0.0, 0.0, 1.0], "visible_from": 3},
 {"position": [500.0, 400.0, 600.0], "normal": [0.0, 0.0, 1.0], "visible_from": 0}],
"climbable": [{"object": "Wall", "faces": 4, "min": [0.0, 0.0, 0.0], "max": [200.0, 20.0, 100.0]}],
"tags": [{"object": "Door", "kind": "TRIGGER", "data": {"radius": 2, "label": "door", "on": [1, 2]}, "location": [10.0, 20.0, 30.0], "rotation": [0.0, 0.0, 0.7071067811865476, 0.7071067811865476], "scale": [1.0, 2.0, 1.0], "min": [0.0, 10.0, 20.0], "max": [20.0, 30.0, 40.0]}],
"filepath": "/tmp/gameplay.json"})json");

/** The same file with Old replaced by New (once: the test fails if Old is not there). */
FString Changed(FAutomationTestBase& Test, const TCHAR* Old, const TCHAR* New)
{
	const FString Text(GameplayJson);
	Test.TestTrue(FString::Printf(TEXT("the fixture holds %s"), Old), Text.Contains(Old));
	return Text.Replace(Old, New);
}

FString Saved(const FString& Name, const FString& Text)
{
	const FString Path = FPaths::Combine(FPaths::AutomationTransientDir(), TEXT("BlenderAgentGameplay"), Name);
	FFileHelper::SaveStringToFile(Text, *Path);
	return Path;
}

UObject* Imported(UAgentGameplayDataFactory* Factory, UClass* Class, const FString& Text)
{
	const TCHAR* Buffer = *Text;
	return Factory->FactoryCreateText(Class, GetTransientPackage(), MakeUniqueObjectName(GetTransientPackage(), Class),
		RF_Transient, nullptr, TEXT("json"), Buffer, Buffer + Text.Len(), nullptr);
}
} // namespace AgentGameplayImportTest

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentGameplayImportTest, "BlenderAgent.Gameplay.Import",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentGameplayImportTest::RunTest(const FString& Parameters)
{
	using namespace AgentGameplayImportTest;
	UAgentGameplayDataFactory* Factory = NewObject<UAgentGameplayDataFactory>();
	const FString File = Saved(TEXT("district_gameplay.json"), GameplayJson);
	TestTrue(TEXT("takes an AGENT_GAMEPLAY file"), Factory->FactoryCanImport(File));
	TestFalse(TEXT("leaves an AGENT_LAYOUT file"), Factory->FactoryCanImport(Saved(TEXT("layout.json"),
		Changed(*this, TEXT("AGENT_GAMEPLAY"), TEXT("AGENT_LAYOUT")))));
	TestFalse(TEXT("leaves a file that is not JSON"), Factory->FactoryCanImport(Saved(TEXT("broken.json"),
		TEXT("{\"format\": \"AGENT_GAMEPLAY\""))));
	TestFalse(TEXT("leaves a missing file"), Factory->FactoryCanImport(File + TEXT(".missing")));
	TestFalse(TEXT("an AGENT_VEHICLE factory leaves it"), NewObject<UAgentVehicleDataFactory>()->FactoryCanImport(File));

	UAgentGameplayData* Data = Cast<UAgentGameplayData>(Imported(Factory, UAgentGameplayData::StaticClass(),
		GameplayJson));
	if (!TestNotNull(TEXT("imported"), Data))
	{
		return false;
	}
	// The fixture's counts.
	TestEqual(TEXT("ledges"), Data->Ledges.Num(), 2);
	TestEqual(TEXT("vaults"), Data->Vaults.Num(), 1);
	TestEqual(TEXT("grapple points"), Data->GrapplePoints.Num(), 2);
	TestEqual(TEXT("climbable"), Data->Climbable.Num(), 1);
	TestEqual(TEXT("tagged"), Data->Tagged.Num(), 1);
	if (Data->Ledges.Num() == 2 && Data->Vaults.Num() == 1 && Data->GrapplePoints.Num() == 2
		&& Data->Climbable.Num() == 1 && Data->Tagged.Num() == 1)
	{
		TestEqual(TEXT("ledge 1's object"), Data->Ledges[1].Object, FString(TEXT("Roof")));
		TestEqual(TEXT("ledge 1's end"), Data->Ledges[1].End, FVector(0.0, 700.0, 300.0));
		TestEqual(TEXT("ledge 1's normal"), Data->Ledges[1].Normal, FVector(-1.0, 0.0, 0.0));
		TestEqual(TEXT("the vault's height"), Data->Vaults[0].Height, 80.0);
		TestEqual(TEXT("the vault's depth"), Data->Vaults[0].Depth, 60.0);
		TestEqual(TEXT("grapple 0 seen from"), Data->GrapplePoints[0].VisibleFrom, 3);
		TestEqual(TEXT("grapple 1's position"), Data->GrapplePoints[1].Position, FVector(500.0, 400.0, 600.0));
		TestEqual(TEXT("the wall's faces"), Data->Climbable[0].Faces, 4);
		TestEqual(TEXT("the wall's max"), Data->Climbable[0].Max, FVector(200.0, 20.0, 100.0));
		const FAgentTaggedObject& Door = Data->Tagged[0];
		TestEqual(TEXT("the tag's object"), Door.Object, FString(TEXT("Door")));
		TestEqual(TEXT("the tag's kind"), Door.Kind, FString(TEXT("TRIGGER")));
		TestEqual(TEXT("its data: a number as JSON"), Door.Data.FindRef(TEXT("radius")), FString(TEXT("2")));
		TestEqual(TEXT("its data: a string as it is"), Door.Data.FindRef(TEXT("label")), FString(TEXT("door")));
		TestEqual(TEXT("its data: a list as JSON"), Door.Data.FindRef(TEXT("on")), FString(TEXT("[1,2]")));
		TestTrue(TEXT("its rotation"), Door.Rotation.Equals(FQuat(0.0, 0.0, 0.7071067811865476, 0.7071067811865476),
			1e-9));
		TestEqual(TEXT("its scale"), Door.Scale, FVector(1.0, 2.0, 1.0));
		TestEqual(TEXT("its location"), Door.Location, FVector(10.0, 20.0, 30.0));
		TestEqual(TEXT("its min"), Door.Min, FVector(0.0, 10.0, 20.0));
	}

	// Bad files are refused, naming the field, and leave the asset as it was.
	const TPair<FString, FString> Refused[] = {
		{Changed(*this, TEXT("\"AGENT_GAMEPLAY\""), TEXT("\"AGENT_LAYOUT\"")), TEXT("format")},
		{Changed(*this, TEXT("\"target\": \"UE5\""), TEXT("\"target\": \"UNITY\"")), TEXT("target")},
		{Changed(*this, TEXT("\"per_meter\": 100.0"), TEXT("\"per_meter\": 1.0")), TEXT("units")},
		{Changed(*this, TEXT("\"start\": [0.0, 0.0, 100.0]"), TEXT("\"start\": [0.0, 100.0]")), TEXT("ledges[0].start")},
		{Changed(*this, TEXT("\"object\": \"Roof\""), TEXT("\"object\": 7")), TEXT("ledges[1].object")},
		{Changed(*this, TEXT("\"height\": 80.0"), TEXT("\"height\": -1.0")), TEXT("vaults[0].height")},
		{Changed(*this, TEXT("\"visible_from\": 3"), TEXT("\"visible_from\": -3")), TEXT("grapple_points[0].visible_from")},
		{Changed(*this, TEXT("\"visible_from\": 0"), TEXT("\"visible_from\": 0.5")), TEXT("grapple_points[1].visible_from")},
		{Changed(*this, TEXT("\"faces\": 4"), TEXT("\"faces\": \"4\"")), TEXT("climbable[0].faces")},
		{Changed(*this, TEXT("\"kind\": \"TRIGGER\""), TEXT("\"kind\": 1")), TEXT("tags[0].kind")},
		{Changed(*this, TEXT("\"data\": {"), TEXT("\"data\": [], \"was\": {")), TEXT("tags[0].data")},
		{Changed(*this, TEXT("0.7071067811865476, 0.7071067811865476]"), TEXT("0.7071067811865476]")),
			TEXT("tags[0].rotation")},
		{Changed(*this, TEXT("[0.0, 0.0, 0.7071067811865476, 0.7071067811865476]"), TEXT("[0.0, 0.0, 0.0, 0.0]")),
			TEXT("tags[0].rotation: a zero quaternion")},
		{Changed(*this, TEXT("\"climbable\": ["), TEXT("\"climbing\": [")), TEXT("climbable")},
		{TEXT("[1, 2]"), TEXT("not a JSON object")},
	};
	for (const TPair<FString, FString>& Case : Refused)
	{
		FAgentGameplayContents Out;
		FString Error;
		TestFalse(FString::Printf(TEXT("refuses a bad %s"), *Case.Value), UAgentGameplayData::ParseJson(Case.Key, Out,
			Error));
		TestTrue(FString::Printf(TEXT("'%s' names %s"), *Error, *Case.Value), Error.Contains(Case.Value));
		TestEqual(TEXT("Out untouched"), Out.Ledges.Num(), 0);
		TestFalse(TEXT("LoadJson refuses it"), Data->LoadJson(Case.Key, Error));
		TestEqual(TEXT("the asset keeps its ledges"), Data->Ledges.Num(), 2);
	}
	TestNull(TEXT("the factory makes nothing of a bad file"), Imported(Factory, UAgentGameplayData::StaticClass(),
		Refused[3].Key));

	// A tag's rotation is kept normalised, as the Agent JSON node takes it (D116).
	FAgentGameplayContents Scaled;
	FString ScaledError;
	if (TestTrue(TEXT("reads a tag turned by a quaternion of length 2"), UAgentGameplayData::ParseJson(
			Changed(*this, TEXT("[0.0, 0.0, 0.7071067811865476, 0.7071067811865476]"), TEXT("[0.0, 0.0, 1.4142135623730951, 1.4142135623730951]")),
			Scaled, ScaledError))
		&& TestEqual(TEXT("one tag"), Scaled.Tagged.Num(), 1))
	{
		TestTrue(TEXT("its rotation normalised"), Scaled.Tagged[0].Rotation.Equals(
			FQuat(0.0, 0.0, 0.7071067811865476, 0.7071067811865476), 1e-9));
		TestTrue(TEXT("of length 1"), Scaled.Tagged[0].Rotation.IsNormalized());
	}
	return true;
}

#endif
