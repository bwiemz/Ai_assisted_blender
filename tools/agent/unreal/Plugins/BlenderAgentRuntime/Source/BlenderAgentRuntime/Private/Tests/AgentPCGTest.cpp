// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "PCGAgentJsonSettings.h"

#include "Data/PCGPointArrayData.h"
#include "Metadata/PCGMetadata.h"
#include "Metadata/PCGMetadataAttributeTpl.h"
#include "Misc/AutomationTest.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace AgentPCGTest
{
/* terrain.export_points' file for 10 points (UE5), point i at (100 i, -50 i, 10 i) cm, with a Kind ("prop" every
 * third, else "foliage") and a Scale (1 + i / 2) for each. */
const TCHAR* PointsJson = TEXT(R"json({"format": "AGENT_POINTS", "target": "UE5", "units": {"per_meter": 100.0}, "count": 10,
"points": [[0.0, 0.0, 0.0], [100.0, -50.0, 10.0], [200.0, -100.0, 20.0], [300.0, -150.0, 30.0], [400.0, -200.0, 40.0],
[500.0, -250.0, 50.0], [600.0, -300.0, 60.0], [700.0, -350.0, 70.0], [800.0, -400.0, 80.0], [900.0, -450.0, 90.0]],
"attributes": {"Kind": ["prop", "foliage", "foliage", "prop", "foliage", "foliage", "prop", "foliage", "foliage", "prop"],
"Scale": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]}, "filepath": "/tmp/points.json"})json");

/* export_layout's file for UE5: a lamp turned 90 degrees about Z and scaled 2, and a house. */
const TCHAR* LayoutJson = TEXT(R"json({"format": "AGENT_LAYOUT", "target": "UE5", "units": {"per_meter": 100.0},
"cell_size": 128.0, "assets": {"Lamp": 1, "House": 1},
"placements": [
 {"asset": "Lamp", "transform": {"location": [100.0, 200.0, 0.0], "rotation": [0.0, 0.0, 0.7071067811865476, 0.7071067811865476], "scale": [2.0, 2.0, 2.0]}, "cell": [0, -1]},
 {"asset": "House", "transform": {"location": [-500.0, 0.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]}, "cell": [-1, 0]}],
"cells": [{"cell": [0, -1], "origin": [0.0, 0.0, 0.0]}, {"cell": [-1, 0], "origin": [-12800.0, 0.0, 0.0]}],
"skipped": [], "content": {"Lamp": "/Game/Lamp/SM_Lamp", "House": "/Game/House/SM_House"},
"filepath": "/tmp/layout.json", "script": "/tmp/import_layout.py"})json");

/* export_gameplay's file for UE5: a ledge 2 m long along X, a vault, a grapple point, a climbable wall and a tag. */
const TCHAR* GameplayJson = TEXT(R"json({"format": "AGENT_GAMEPLAY", "target": "UE5", "units": {"per_meter": 100.0},
"ledges": [{"object": "Wall", "start": [0.0, 0.0, 100.0], "end": [200.0, 0.0, 100.0], "normal": [0.0, -1.0, 0.0]}],
"vaults": [{"object": "Crate", "start": [0.0, 300.0, 80.0], "end": [0.0, 400.0, 80.0], "normal": [1.0, 0.0, 0.0], "height": 80.0, "depth": 60.0}],
"grapple_points": [{"position": [500.0, 0.0, 600.0], "normal": [0.0, 0.0, 1.0], "visible_from": 3}],
"climbable": [{"object": "Wall", "faces": 4, "min": [0.0, 0.0, 0.0], "max": [200.0, 20.0, 100.0]}],
"tags": [{"object": "Door", "kind": "trigger", "data": {"radius": 2}, "location": [10.0, 20.0, 30.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0], "min": [0.0, 10.0, 20.0], "max": [20.0, 30.0, 40.0]}],
"filepath": "/tmp/gameplay.json"})json");

UPCGBasePointData* Filled(const FAgentPCGPoints& Points)
{
	UPCGBasePointData* Data = NewObject<UPCGPointArrayData>();
	AgentPCGJson::Fill(Points, Data);
	return Data;
}

FString StringAt(const UPCGBasePointData* Data, const TCHAR* Name, int32 Index)
{
	const FPCGMetadataAttribute<FString>* Attribute = Data->ConstMetadata()->GetConstTypedAttribute<FString>(FName(Name));
	return Attribute ? Attribute->GetValueFromItemKey(Data->GetConstMetadataEntryValueRange()[Index]) : TEXT("<none>");
}

double NumberAt(const UPCGBasePointData* Data, const TCHAR* Name, int32 Index)
{
	const FPCGMetadataAttribute<double>* Attribute = Data->ConstMetadata()->GetConstTypedAttribute<double>(FName(Name));
	return Attribute ? Attribute->GetValueFromItemKey(Data->GetConstMetadataEntryValueRange()[Index]) : -1.0e30;
}
}  // namespace AgentPCGTest

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentPCGJsonTest, "BlenderAgent.PCG.Json",
								 EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentPCGJsonTest::RunTest(const FString& Parameters)
{
	using namespace AgentPCGTest;

	// Ten points with their attributes.
	FAgentPCGPoints Points;
	FString Error;
	TestTrue(FString::Printf(TEXT("the points file is read: %s"), *Error), AgentPCGJson::Parse(PointsJson, Points, Error));
	TestEqual(TEXT("its format"), Points.Format, FString(TEXT("AGENT_POINTS")));
	TestEqual(TEXT("10 points"), Points.Num(), 10);
	const UPCGBasePointData* Data = Filled(Points);
	TestEqual(TEXT("10 points in the point data"), Data->GetNumPoints(), 10);
	if (Data->GetNumPoints() == 10)
	{
		TestTrue(TEXT("point 4 where the file puts it"),
				 Data->GetConstTransformValueRange()[4].GetLocation().Equals(FVector(400.0, -200.0, 40.0)));
		TestEqual(TEXT("point 3 is a prop"), StringAt(Data, TEXT("Kind"), 3), FString(TEXT("prop")));
		TestEqual(TEXT("point 4 is foliage"), StringAt(Data, TEXT("Kind"), 4), FString(TEXT("foliage")));
		TestEqual(TEXT("point 4's Scale"), NumberAt(Data, TEXT("Scale"), 4), 3.0);
		TestEqual(TEXT("point 9's Scale"), NumberAt(Data, TEXT("Scale"), 9), 5.5);
		TestEqual(TEXT("density 1"), static_cast<double>(Data->GetConstDensityValueRange()[0]), 1.0);
	}

	// A layout: a point per placement, its mesh by attribute.
	FAgentPCGPoints Layout;
	TestTrue(FString::Printf(TEXT("the layout file is read: %s"), *Error), AgentPCGJson::Parse(LayoutJson, Layout, Error));
	const UPCGBasePointData* Placed = Filled(Layout);
	TestEqual(TEXT("a point per placement"), Placed->GetNumPoints(), 2);
	if (Placed->GetNumPoints() == 2)
	{
		const FTransform Lamp = Placed->GetConstTransformValueRange()[0];
		TestTrue(TEXT("the lamp where it stands"), Lamp.GetLocation().Equals(FVector(100.0, 200.0, 0.0)));
		TestTrue(TEXT("... turned 90 degrees about Z"), Lamp.GetRotation().GetForwardVector().Equals(FVector(0.0, 1.0, 0.0), 1e-6));
		TestTrue(TEXT("... and scaled 2"), Lamp.GetScale3D().Equals(FVector(2.0)));
		TestEqual(TEXT("a placement"), StringAt(Placed, TEXT("Kind"), 0), FString(TEXT("placement")));
		TestEqual(TEXT("its asset"), StringAt(Placed, TEXT("Asset"), 1), FString(TEXT("House")));
		const FPCGMetadataAttribute<FSoftObjectPath>* Mesh =
			Placed->ConstMetadata()->GetConstTypedAttribute<FSoftObjectPath>(FName(TEXT("Mesh")));
		TestTrue(TEXT("a Mesh attribute of object paths"), Mesh != nullptr);
		if (Mesh)
		{
			TestEqual(TEXT("the lamp's static mesh"),
					  Mesh->GetValueFromItemKey(Placed->GetConstMetadataEntryValueRange()[0]).ToString(),
					  FString(TEXT("/Game/Lamp/SM_Lamp.SM_Lamp")));
		}
		TestEqual(TEXT("its cell"), NumberAt(Placed, TEXT("CellY"), 0), -1.0);
	}

	// Gameplay: a point per ledge, vault, grapple point, climbable mesh and tag.
	FAgentPCGPoints Gameplay;
	TestTrue(FString::Printf(TEXT("the gameplay file is read: %s"), *Error), AgentPCGJson::Parse(GameplayJson, Gameplay, Error));
	const UPCGBasePointData* Marked = Filled(Gameplay);
	TestEqual(TEXT("five markers"), Marked->GetNumPoints(), 5);
	if (Marked->GetNumPoints() == 5)
	{
		TArray<FString> Kinds;
		for (int32 Index = 0; Index < 5; ++Index)
		{
			Kinds.Add(StringAt(Marked, TEXT("Kind"), Index));
		}
		TestEqual(TEXT("their kinds"), FString::Join(Kinds, TEXT(",")), FString(TEXT("ledge,vault,grapple,climbable,tag")));
		const FTransform Ledge = Marked->GetConstTransformValueRange()[0];
		TestTrue(TEXT("the ledge's point at its middle"), Ledge.GetLocation().Equals(FVector(100.0, 0.0, 100.0)));
		TestTrue(TEXT("... X along it"), Ledge.GetRotation().GetForwardVector().Equals(FVector(1.0, 0.0, 0.0), 1e-6));
		TestEqual(TEXT("... its length"), NumberAt(Marked, TEXT("Length"), 0), 200.0);
		TestEqual(TEXT("the vault's height"), NumberAt(Marked, TEXT("Height"), 1), 80.0);
		TestTrue(TEXT("the grapple point's Z along its normal"),
				 Marked->GetConstTransformValueRange()[2].GetRotation().GetUpVector().Equals(FVector(0.0, 0.0, 1.0), 1e-6));
		TestEqual(TEXT("... seen from 3 places"), NumberAt(Marked, TEXT("VisibleFrom"), 2), 3.0);
		TestTrue(TEXT("the climbable mesh at its bounds' centre"),
				 Marked->GetConstTransformValueRange()[3].GetLocation().Equals(FVector(100.0, 10.0, 50.0)));
		TestEqual(TEXT("the tag's kind"), StringAt(Marked, TEXT("Tag"), 4), FString(TEXT("trigger")));
		TestEqual(TEXT("a ledge has no tag"), StringAt(Marked, TEXT("Tag"), 0), FString());
		TestEqual(TEXT("the ledge's object"), StringAt(Marked, TEXT("Object"), 0), FString(TEXT("Wall")));
	}

	// Points without a Kind are "point".
	FAgentPCGPoints Plain;
	TestTrue(TEXT("points with no attributes are read"), AgentPCGJson::Parse(TEXT(R"json({"format": "AGENT_POINTS", "target": "UE5", "count": 1, "points": [[1.0, 2.0, 3.0]], "attributes": {}})json"), Plain, Error));
	TestEqual(TEXT("... each a point"), StringAt(Filled(Plain), TEXT("Kind"), 0), FString(TEXT("point")));

	// Refusals: false, saying what is wrong, and nothing read.
	const TArray<TPair<FString, FString>> Refused = {
		{TEXT("not json"), TEXT("JSON")},
		{TEXT(R"json({"format": "AGENT_FX", "target": "UE5"})json"), TEXT("AGENT_FX")},
		{TEXT(R"json({"format": "AGENT_POINTS", "target": "GODOT", "points": [], "attributes": {}})json"), TEXT("GODOT")},
		{TEXT(R"json({"format": "AGENT_POINTS", "target": "UE5", "points": [[1.0, 2.0]], "attributes": {}})json"), TEXT("points[0]")},
		{TEXT(R"json({"format": "AGENT_POINTS", "target": "UE5", "points": [[1.0, 2.0, 3.0]], "attributes": {"Kind": ["a", "b"]}})json"), TEXT("Kind")},
		{TEXT(R"json({"format": "AGENT_POINTS", "target": "UE5", "points": [[1.0, 2.0, 3.0]], "attributes": {"Flag": [true]}})json"), TEXT("Flag")},
		{TEXT(R"json({"format": "AGENT_POINTS", "target": "UE5", "points": [[1.0, 2.0, 3.0]], "attributes": {"Kind": [1.0]}})json"), TEXT("Kind")},
		{TEXT(R"json({"format": "AGENT_LAYOUT", "target": "UE5", "placements": [{"asset": "Lamp", "transform": {"location": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]}, "cell": [0, 0]}], "content": {}})json"), TEXT("Lamp")},
		{TEXT(R"json({"format": "AGENT_GAMEPLAY", "target": "UE5", "ledges": [{"object": "Wall", "start": [0.0, 0.0], "end": [1.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0]}]})json"), TEXT("ledges[0].start")},
	};
	for (const TPair<FString, FString>& Case : Refused)
	{
		FAgentPCGPoints Out;
		FString Why;
		const bool bRead = AgentPCGJson::Parse(Case.Key, Out, Why);
		TestFalse(FString::Printf(TEXT("refused (%s): %s"), *Case.Value, *Why), bRead);
		TestTrue(FString::Printf(TEXT("... saying %s: %s"), *Case.Value, *Why), Why.Contains(Case.Value));
		TestEqual(FString::Printf(TEXT("... nothing read (%s)"), *Case.Value), Out.Num(), 0);
	}
	return true;
}

#endif  // WITH_DEV_AUTOMATION_TESTS
