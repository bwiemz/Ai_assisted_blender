// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentDataFactories.h"
#include "AgentTestMesh.h"
#include "AgentTestWheel.h"
#include "AgentVehicleData.h"

#include "ChaosWheeledVehicleMovementComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/CollisionProfile.h"
#include "Engine/SkeletalMesh.h"
#include "Editor.h"
#include "Engine/World.h"
#include "GameFramework/Pawn.h"
#include "Misc/AutomationTest.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "ScopedTransaction.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/SkeletalBodySetup.h"
#include "ReferenceSkeleton.h"
#include "Tests/AutomationCommon.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace AgentVehicleTest
{
/* export_vehicle's file for UE5: the test car of agent's tests (a 4.2 m body, wheels of radius 33 cm, 22 cm wide),
 * rigged facing Blender's +X: Unreal's +X, along which Chaos drives (its left is -Y). */
const TCHAR* VehicleJson = TEXT(R"json({"format": "AGENT_VEHICLE", "target": "UE5", "units": {"per_meter": 100.0},
"armature": "Body_Rig", "forward": [1.0, 0.0, 0.0],
"wheels": [{"slot": "FL", "bone": "wheel_FL", "position": [135.0, -85.0, 33.0], "radius": 33.0, "width": 22.0},
 {"slot": "FR", "bone": "wheel_FR", "position": [135.0, 85.0, 33.0], "radius": 34.0, "width": 22.0},
 {"slot": "RL", "bone": "wheel_RL", "position": [-135.0, -85.0, 33.0], "radius": 35.0, "width": 24.0},
 {"slot": "RR", "bone": "wheel_RR", "position": [-135.0, 85.0, 33.0], "radius": 36.0, "width": 24.0}],
"wheelbase": 270.0, "track_front": 170.0, "track_rear": 170.0, "mass": 1500.0, "center_of_mass": [0.0, 5.0, 60.0],
"filepath": "/tmp/car.vehicle.json"})json");

FString Changed(FAutomationTestBase& Test, const TCHAR* Old, const TCHAR* New)
{
	const FString Text(VehicleJson);
	Test.TestTrue(FString::Printf(TEXT("the fixture holds %s"), Old), Text.Contains(Old));
	return Text.Replace(Old, New);
}

FString Saved(const FString& Name, const FString& Text)
{
	const FString Path = FPaths::Combine(FPaths::AutomationTransientDir(), TEXT("BlenderAgentVehicle"), Name);
	FFileHelper::SaveStringToFile(Text, *Path);
	return Path;
}

FChaosWheelSetup Setup(UClass* Class, const TCHAR* Bone, const FVector& Offset)
{
	FChaosWheelSetup Out;
	Out.WheelClass = Class;
	Out.BoneName = Bone;
	Out.AdditionalOffset = Offset;
	return Out;
}

/** Component's wheels made as Chaos makes them when its physics starts (CreateWheels): one of each setup's class,
 * then each set up (Init). */
void MakeWheels(UChaosWheeledVehicleMovementComponent* Component)
{
	Component->Wheels.Reset();
	for (const FChaosWheelSetup& Each : Component->WheelSetups)
	{
		Component->Wheels.Add(NewObject<UChaosVehicleWheel>(Component, Each.WheelClass));
	}
	for (int32 Index = 0; Index < Component->Wheels.Num(); ++Index)
	{
		Component->Wheels[Index]->Init(Component, Index);
	}
}
} // namespace AgentVehicleTest

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentVehicleApplyTest, "BlenderAgent.Vehicle.Apply",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentVehicleApplyTest::RunTest(const FString& Parameters)
{
	using namespace AgentVehicleTest;
	// The factory takes AGENT_VEHICLE files only.
	UAgentVehicleDataFactory* Factory = NewObject<UAgentVehicleDataFactory>();
	const FString File = Saved(TEXT("car.vehicle.json"), VehicleJson);
	TestTrue(TEXT("takes an AGENT_VEHICLE file"), Factory->FactoryCanImport(File));
	TestFalse(TEXT("leaves an AGENT_GAMEPLAY file"), Factory->FactoryCanImport(Saved(TEXT("gameplay.json"),
		Changed(*this, TEXT("AGENT_VEHICLE"), TEXT("AGENT_GAMEPLAY")))));
	TestFalse(TEXT("an AGENT_GAMEPLAY factory leaves it"),
		NewObject<UAgentGameplayDataFactory>()->FactoryCanImport(File));
	const FString Text(VehicleJson);
	const TCHAR* Buffer = *Text;
	UAgentVehicleData* Data = Cast<UAgentVehicleData>(Factory->FactoryCreateText(UAgentVehicleData::StaticClass(),
		GetTransientPackage(), MakeUniqueObjectName(GetTransientPackage(), UAgentVehicleData::StaticClass()),
		RF_Transient, nullptr, TEXT("json"), Buffer, Buffer + Text.Len(), nullptr));
	if (!TestNotNull(TEXT("imported"), Data) || !TestEqual(TEXT("four wheels"), Data->Wheels.Num(), 4))
	{
		return false;
	}
	TestEqual(TEXT("its armature"), Data->Armature, FString(TEXT("Body_Rig")));
	TestEqual(TEXT("FR's bone"), Data->Wheels[1].Bone, FName(TEXT("wheel_FR")));
	TestEqual(TEXT("RL's slot"), Data->Wheels[2].Slot, FName(TEXT("RL")));
	TestEqual(TEXT("RL's position"), Data->Wheels[2].Position, FVector(-135.0, -85.0, 33.0));
	TestEqual(TEXT("RR's radius"), Data->Wheels[3].Radius, 36.0);
	TestEqual(TEXT("its mass"), Data->Mass, 1500.0);
	TestEqual(TEXT("its wheelbase"), Data->Wheelbase, 270.0);
	TestEqual(TEXT("its forward"), Data->Forward, FVector(1.0, 0.0, 0.0));
	TestEqual(TEXT("its centre of mass"), Data->CenterOfMass, FVector(0.0, 5.0, 60.0));

	// No wheels at all: ApplyTo would leave the vehicle none.
	const int32 WheelsStart = Text.Find(TEXT("\"wheels\": ["));
	const int32 WheelsEnd = Text.Find(TEXT("\"wheelbase\""));
	TestTrue(TEXT("the fixture lists its wheels"), WheelsStart != INDEX_NONE && WheelsEnd > WheelsStart);
	const FString NoWheels = Text.Left(WheelsStart) + TEXT("\"wheels\": [],\n") + Text.Mid(WheelsEnd);
	const TPair<FString, FString> Refused[] = {
		{Changed(*this, TEXT("\"target\": \"UE5\""), TEXT("\"target\": \"GODOT\"")), TEXT("target")},
		{NoWheels, TEXT("wheels: expected at least one wheel")},
		// Two wheels on one bone (or in one slot) would be one wheel twice.
		{Changed(*this, TEXT("\"bone\": \"wheel_FR\""), TEXT("\"bone\": \"wheel_FL\"")), TEXT("wheels[1].bone")},
		{Changed(*this, TEXT("\"slot\": \"FR\""), TEXT("\"slot\": \"FL\"")), TEXT("wheels[1].slot")},
		{Changed(*this, TEXT("\"radius\": 33.0"), TEXT("\"radius\": 0.0")), TEXT("wheels[0].radius")},
		{Changed(*this, TEXT("\"slot\": \"FR\""), TEXT("\"slot\": \"XX\"")), TEXT("wheels[1].slot")},
		{Changed(*this, TEXT("\"bone\": \"wheel_RL\""), TEXT("\"bone\": \"\"")), TEXT("wheels[2].bone")},
		{Changed(*this, TEXT("\"mass\": 1500.0"), TEXT("\"mass\": -1.0")), TEXT("mass")},
		{Changed(*this, TEXT("\"forward\": [1.0, 0.0, 0.0]"), TEXT("\"forward\": [0.0, 0.0, 0.0]")), TEXT("forward")},
		{Changed(*this, TEXT("\"center_of_mass\": [0.0, 5.0, 60.0]"), TEXT("\"center_of_mass\": [0.0, 5.0]")),
			TEXT("center_of_mass")},
	};
	for (const TPair<FString, FString>& Case : Refused)
	{
		FAgentVehicleContents Out;
		FString Error;
		TestFalse(FString::Printf(TEXT("refuses a bad %s"), *Case.Value), UAgentVehicleData::ParseJson(Case.Key, Out,
			Error));
		TestTrue(FString::Printf(TEXT("'%s' names %s"), *Error, *Case.Value), Error.Contains(Case.Value));
		TestFalse(TEXT("LoadJson refuses it"), Data->LoadJson(Case.Key, Error));
		TestEqual(TEXT("the asset keeps its wheels"), Data->Wheels.Num(), 4);
	}

	// No component: refused.
	AddExpectedMessagePlain(TEXT("ApplyTo: the component is None"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	TestFalse(TEXT("no component"), Data->ApplyTo(nullptr));

	// A bare component: the setups, mass and centre of mass, as given (no skeletal mesh).
	UChaosWheeledVehicleMovementComponent* Component = NewObject<UChaosWheeledVehicleMovementComponent>(
		GetTransientPackage(), NAME_None, RF_Transient);
	Component->WheelSetups = {Setup(UAgentTestFrontWheel::StaticClass(), TEXT("wheel_FL"), FVector(0.0, 0.0, 5.0)),
		Setup(UChaosVehicleWheel::StaticClass(), TEXT("wheel_RL"), FVector(1.0, 0.0, 0.0)),
		Setup(UChaosVehicleWheel::StaticClass(), TEXT("old_bone"), FVector::ZeroVector)};
	TestTrue(TEXT("applied"), Data->ApplyTo(Component));
	if (!TestEqual(TEXT("a setup per wheel"), Component->WheelSetups.Num(), 4))
	{
		return false;
	}
	const TCHAR* Bones[] = {TEXT("wheel_FL"), TEXT("wheel_FR"), TEXT("wheel_RL"), TEXT("wheel_RR")};
	for (int32 Index = 0; Index < 4; ++Index)
	{
		TestEqual(FString::Printf(TEXT("setup %d's bone"), Index), Component->WheelSetups[Index].BoneName,
			FName(Bones[Index]));
	}
	TestEqual(TEXT("FL keeps its own wheel class"), Component->WheelSetups[0].WheelClass.Get(),
		UAgentTestFrontWheel::StaticClass());
	TestEqual(TEXT("FL keeps its offset"), Component->WheelSetups[0].AdditionalOffset, FVector(0.0, 0.0, 5.0));
	TestEqual(TEXT("FR is a BlenderAgent wheel"), Component->WheelSetups[1].WheelClass.Get(),
		UAgentVehicleWheel::StaticClass());
	TestEqual(TEXT("RL's plain Chaos wheel is replaced"), Component->WheelSetups[2].WheelClass.Get(),
		UAgentVehicleWheel::StaticClass());
	TestEqual(TEXT("RL keeps its offset"), Component->WheelSetups[2].AdditionalOffset, FVector(1.0, 0.0, 0.0));
	TestEqual(TEXT("the mass"), static_cast<double>(Component->Mass), 1500.0);
	TestTrue(TEXT("the centre of mass override on"), Component->bEnableCenterOfMassOverride);
	TestEqual(TEXT("the centre of mass as given"), Component->CenterOfMassOverride, FVector(0.0, 5.0, 60.0));

	// The wheel radii set: the wheels Chaos makes from the setups take them.
	MakeWheels(Component);
	const double Radii[] = {33.0, 34.0, 35.0, 36.0};
	const double Widths[] = {22.0, 22.0, 24.0, 24.0};
	for (int32 Index = 0; Index < 4; ++Index)
	{
		TestEqual(FString::Printf(TEXT("wheel %d's radius"), Index), static_cast<double>(Component->Wheels[Index]->WheelRadius),
			Radii[Index]);
		TestEqual(FString::Printf(TEXT("wheel %d's width"), Index), static_cast<double>(Component->Wheels[Index]->WheelWidth),
			Widths[Index]);
	}
	TestTrue(TEXT("FL still steers"), Component->Wheels[0]->bAffectedBySteering);
	TestEqual(TEXT("the class default untouched"),
		static_cast<double>(GetDefault<UAgentVehicleWheel>()->WheelRadius), 32.0);

	// Applied again to wheels already made: they take the new sizes.
	FString Error;
	TestTrue(TEXT("a bigger car"), Data->LoadJson(FString(VehicleJson).Replace(TEXT("\"radius\": 33.0"),
		TEXT("\"radius\": 40.0")), Error));
	TestTrue(TEXT("applied again"), Data->ApplyTo(Component));
	TestEqual(TEXT("the made wheel resized"), static_cast<double>(Component->Wheels[0]->WheelRadius), 40.0);

	// An editor undo of ApplyTo takes the wheel sizes it recorded back with the setups: the wheels Chaos makes then
	// take the old radius.
	UChaosWheeledVehicleMovementComponent* Edited = NewObject<UChaosWheeledVehicleMovementComponent>(
		GetTransientPackage(), NAME_None, RF_Transient | RF_Transactional);
	TestTrue(TEXT("the small car"), Data->LoadJson(VehicleJson, Error));
	TestTrue(TEXT("applied to the edited component"), Data->ApplyTo(Edited));
	TestTrue(TEXT("the big car"), Data->LoadJson(FString(VehicleJson).Replace(TEXT("\"radius\": 33.0"),
		TEXT("\"radius\": 40.0")), Error));
	if (TestNotNull(TEXT("an editor that can undo"), GEditor))
	{
		{
			const FScopedTransaction Transaction(FText::FromString(TEXT("BlenderAgent.Vehicle.Apply")));
			TestTrue(TEXT("applied in a transaction"), Data->ApplyTo(Edited));
		}
		const UAgentVehicleWheelSizes* Recorded = Edited->GetAssetUserData<UAgentVehicleWheelSizes>();
		if (TestNotNull(TEXT("sizes recorded"), Recorded) && TestEqual(TEXT("four recorded"), Recorded->Wheels.Num(), 4))
		{
			TestEqual(TEXT("FL's new size recorded"), Recorded->Wheels[0].Radius, 40.0);
		}
		TestTrue(TEXT("undone"), GEditor->UndoTransaction());
		Recorded = Edited->GetAssetUserData<UAgentVehicleWheelSizes>();
		if (TestNotNull(TEXT("sizes still recorded"), Recorded) && TestEqual(TEXT("four still"), Recorded->Wheels.Num(), 4))
		{
			TestEqual(TEXT("FL's old size back"), Recorded->Wheels[0].Radius, 33.0);
		}
		MakeWheels(Edited);
		TestEqual(TEXT("the wheel made after the undo is the old size"), static_cast<double>(Edited->Wheels[0]->WheelRadius), 33.0);
	}

	// A car rigged facing another way (vehicle.rig's default, Blender's -Y, is Unreal's +Y): set up all the same, with
	// a warning that Chaos will drive it along +X, sideways.
	TestTrue(TEXT("a car facing +Y"), Data->LoadJson(FString(VehicleJson).Replace(TEXT("\"forward\": [1.0, 0.0, 0.0]"),
		TEXT("\"forward\": [0.0, 1.0, 0.0]")), Error));
	AddExpectedMessagePlain(TEXT("faces (0, 1, 0), but Chaos drives a vehicle along +X"), ELogVerbosity::Warning,
		EAutomationExpectedMessageFlags::Contains, 1);
	TestTrue(TEXT("applied facing +Y"), Data->ApplyTo(Component));
	TestEqual(TEXT("its mass all the same"), static_cast<double>(Component->Mass), 1500.0);
	TestTrue(TEXT("facing +X again"), Data->LoadJson(VehicleJson, Error));

	// With a skeletal mesh whose root body is on hair_01 (150 cm up): the centre of mass in that body's frame.
	USkeletalMesh* Mesh = AgentTest::MakeSkinnedMesh(TEXT("AgentVehicleTestMesh"));
	if (!TestNotNull(TEXT("a skinned mesh"), Mesh))
	{
		return false;
	}
	UPhysicsAsset* Physics = NewObject<UPhysicsAsset>(GetTransientPackage(), NAME_None, RF_Transient);
	USkeletalBodySetup* Body = NewObject<USkeletalBodySetup>(Physics);
	Body->BoneName = TEXT("hair_01");
	Physics->SkeletalBodySetups.Add(Body);
	Physics->UpdateBodySetupIndexMap();
	Mesh->SetPhysicsAsset(Physics);
	USkeletalMeshComponent* Moved = NewObject<USkeletalMeshComponent>(GetTransientPackage(), NAME_None, RF_Transient);
	Moved->SetSkeletalMeshAsset(Mesh);
	TestEqual(TEXT("in hair_01's frame"), UAgentVehicleData::InRootBodyFrame(Moved, FVector(0.0, 5.0, 60.0)),
		FVector(0.0, 5.0, -90.0));
	TestEqual(TEXT("no mesh: as given"), UAgentVehicleData::InRootBodyFrame(nullptr, FVector(1.0, 2.0, 3.0)),
		FVector(1.0, 2.0, 3.0));
	// Unreal's import scales a Blender rig 100 times on its root bone (a UE5 export without unit bones): hair_01 is
	// then 1.5 units up a root scaled 100, still 150 cm up. Chaos moves the body unscaled: the frame is the bone's
	// place and turn, not its scale.
	USkeletalMesh* ScaledMesh = AgentTest::MakeSkinnedMesh(TEXT("AgentVehicleTestScaled"));
	if (!TestNotNull(TEXT("a mesh to scale"), ScaledMesh))
	{
		return false;
	}
	{
		FReferenceSkeletonModifier Rescaled(ScaledMesh->GetRefSkeleton(), ScaledMesh->GetSkeleton());
		Rescaled.UpdateRefPoseTransform(ScaledMesh->GetRefSkeleton().FindBoneIndex(TEXT("root")),
			FTransform(FQuat::Identity, FVector::ZeroVector, FVector(100.0)));
		Rescaled.UpdateRefPoseTransform(ScaledMesh->GetRefSkeleton().FindBoneIndex(TEXT("hair_01")),
			FTransform(FVector(0.0, 0.0, 1.5)));
	}
	ScaledMesh->SetPhysicsAsset(Physics);
	USkeletalMeshComponent* ScaledBody = NewObject<USkeletalMeshComponent>(GetTransientPackage(), NAME_None, RF_Transient);
	ScaledBody->SetSkeletalMeshAsset(ScaledMesh);
	TestEqual(TEXT("in hair_01's frame, unscaled, under a root scaled 100"),
		UAgentVehicleData::InRootBodyFrame(ScaledBody, FVector(0.0, 5.0, 60.0)), FVector(0.0, 5.0, -90.0));
	Component->UpdatedComponent = Moved;
	Component->UpdatedPrimitive = Moved;
	TestTrue(TEXT("applied to a vehicle with a mesh"), Data->ApplyTo(Component));
	TestEqual(TEXT("the centre of mass in the body's frame"), Component->CenterOfMassOverride, FVector(0.0, 5.0, -90.0));

	// In a game world, Chaos makes the vehicle when its physics starts, building each simulated wheel from its class's
	// default (32 cm): each simulates at the file's radius and width all the same, with the drive Chaos set up (an
	// all-wheel drive powers the front axle's wheel).
	FTestWorldWrapper Wrapper;
	if (!TestTrue(TEXT("a game world"), Wrapper.CreateTestWorld(EWorldType::Game)))
	{
		return false;
	}
	USkeletalMesh* CarMesh = AgentTest::MakeSkinnedMesh(TEXT("AgentVehicleTestCar"));
	if (!TestNotNull(TEXT("a car mesh"), CarMesh))
	{
		Wrapper.DestroyTestWorld(false);
		return false;
	}
	UPhysicsAsset* CarPhysics = NewObject<UPhysicsAsset>(GetTransientPackage(), NAME_None, RF_Transient);
	USkeletalBodySetup* Chassis = NewObject<USkeletalBodySetup>(CarPhysics);
	Chassis->BoneName = TEXT("root");
	Chassis->AggGeom.BoxElems.Add(FKBoxElem(400.0f, 180.0f, 100.0f));
	CarPhysics->SkeletalBodySetups.Add(Chassis);
	CarPhysics->UpdateBodySetupIndexMap();
	CarMesh->SetPhysicsAsset(CarPhysics);
	APawn* Car = Wrapper.GetTestWorld()->SpawnActor<APawn>();
	USkeletalMeshComponent* CarBody = NewObject<USkeletalMeshComponent>(Car, TEXT("Body"));
	CarBody->SetSkeletalMeshAsset(CarMesh);
	CarBody->SetCollisionProfileName(UCollisionProfile::PhysicsActor_ProfileName);
	CarBody->SetSimulatePhysics(true);
	Car->SetRootComponent(CarBody);
	CarBody->RegisterComponent();
	UAgentTestVehicleMovement* Driven = NewObject<UAgentTestVehicleMovement>(Car, TEXT("Movement"));
	Driven->SetUpdatedComponent(CarBody);
	// The test mesh has no wheel bones: the offsets place the wheels.
	Driven->WheelSetups = {Setup(UAgentTestFrontWheel::StaticClass(), TEXT("wheel_FL"), FVector(135.0, -85.0, 33.0)),
		Setup(UAgentVehicleWheel::StaticClass(), TEXT("wheel_FR"), FVector(135.0, 85.0, 33.0)),
		Setup(UAgentVehicleWheel::StaticClass(), TEXT("wheel_RL"), FVector(-135.0, -85.0, 33.0)),
		Setup(UAgentVehicleWheel::StaticClass(), TEXT("wheel_RR"), FVector(-135.0, 85.0, 33.0))};
	Driven->EngineSetup.TorqueCurve.GetRichCurve()->AddKey(0.0f, 400.0f);
	Driven->DifferentialSetup.DifferentialType = EVehicleDifferential::AllWheelDrive;
	TestTrue(TEXT("applied to a vehicle in a game world"), Data->ApplyTo(Driven));
	Driven->RegisterComponent();
	for (int32 Index = 0; Index < 4; ++Index)
	{
		const Chaos::FSimpleWheelSim* Simulated = Driven->SimulatedWheel(Index);
		if (!TestNotNull(FString::Printf(TEXT("Chaos simulates wheel %d"), Index), Simulated))
		{
			break;
		}
		TestEqual(FString::Printf(TEXT("wheel %d simulated at its radius"), Index),
			static_cast<double>(Simulated->Setup().WheelRadius), Radii[Index]);
		TestEqual(FString::Printf(TEXT("wheel %d rolling at its radius"), Index),
			static_cast<double>(Simulated->GetEffectiveRadius()), Radii[Index]);
		TestEqual(FString::Printf(TEXT("wheel %d simulated at its width"), Index),
			static_cast<double>(Simulated->Setup().WheelWidth), Widths[Index]);
	}
	if (const Chaos::FSimpleWheelSim* Front = Driven->SimulatedWheel(0))
	{
		TestTrue(TEXT("the drive powers the front wheel"), Front->Setup().EngineEnabled);
		TestTrue(TEXT("with a share of the torque"), Front->Setup().TorqueRatio > 0.0f);
	}
	TestEqual(TEXT("the class default still 32 cm"),
		static_cast<double>(GetDefault<UAgentVehicleWheel>()->WheelRadius), 32.0);
	Wrapper.DestroyTestWorld(false);
	return true;
}

#endif
