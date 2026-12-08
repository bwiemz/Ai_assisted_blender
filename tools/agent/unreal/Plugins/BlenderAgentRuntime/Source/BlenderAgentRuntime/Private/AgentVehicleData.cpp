// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentVehicleData.h"

#include "AnimationRuntime.h"
#include "ChaosWheeledVehicleMovementComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Dom/JsonObject.h"
#include "Dom/JsonValue.h"
#include "Engine/SkeletalMesh.h"
#include "GameFramework/Actor.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/SkeletalBodySetup.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(AgentVehicleData)

DEFINE_LOG_CATEGORY(LogAgentVehicle);

namespace AgentVehicleJson
{
using FObject = TSharedPtr<FJsonObject>;

/** agent.vehicle.SLOTS. */
static const TCHAR* Slots[] = {TEXT("FL"), TEXT("FR"), TEXT("ML"), TEXT("MR"), TEXT("RL"), TEXT("RR")};

static bool Fail(FString& OutError, const FString& Message)
{
	OutError = Message;
	return false;
}

static bool IsNumber(const TSharedPtr<FJsonValue>& Value, double& Out)
{
	return Value.IsValid() && Value->Type == EJson::Number && Value->TryGetNumber(Out) && FMath::IsFinite(Out);
}

static bool Number(const FObject& Object, const FString& Where, const TCHAR* Field, double& Out, FString& OutError)
{
	if (!IsNumber(Object->TryGetField(Field), Out))
	{
		return Fail(OutError, FString::Printf(TEXT("%s%s: expected a number"), *Where, Field));
	}
	return true;
}

static bool Vector(const FObject& Object, const FString& Where, const TCHAR* Field, FVector& Out, FString& OutError)
{
	const TArray<TSharedPtr<FJsonValue>>* Values = nullptr;
	if (!Object->TryGetArrayField(Field, Values) || Values->Num() != 3)
	{
		return Fail(OutError, FString::Printf(TEXT("%s%s: expected 3 numbers"), *Where, Field));
	}
	for (int32 Axis = 0; Axis < 3; ++Axis)
	{
		double Value = 0.0;
		if (!IsNumber((*Values)[Axis], Value))
		{
			return Fail(OutError, FString::Printf(TEXT("%s%s: expected 3 numbers"), *Where, Field));
		}
		Out[Axis] = Value;
	}
	return true;
}

static bool Wheel(const FObject& Object, const FString& Where, FAgentWheel& Out, FString& OutError)
{
	FString Slot;
	if (!Object->TryGetStringField(TEXT("slot"), Slot) || !TArrayView<const TCHAR*>(Slots).ContainsByPredicate(
		[&Slot](const TCHAR* Each) { return Slot == Each; }))
	{
		return Fail(OutError, FString::Printf(TEXT("%sslot: expected one of FL, FR, ML, MR, RL, RR"), *Where));
	}
	FString Bone;
	if (!Object->TryGetStringField(TEXT("bone"), Bone) || Bone.IsEmpty())
	{
		return Fail(OutError, FString::Printf(TEXT("%sbone: expected a bone name"), *Where));
	}
	Out.Slot = FName(*Slot);
	Out.Bone = FName(*Bone);
	if (!Vector(Object, Where, TEXT("position"), Out.Position, OutError)
		|| !Number(Object, Where, TEXT("radius"), Out.Radius, OutError)
		|| !Number(Object, Where, TEXT("width"), Out.Width, OutError))
	{
		return false;
	}
	if (Out.Radius <= 0.0)
	{
		return Fail(OutError, FString::Printf(TEXT("%sradius: must be above 0, not %g"), *Where, Out.Radius));
	}
	if (Out.Width <= 0.0)
	{
		return Fail(OutError, FString::Printf(TEXT("%swidth: must be above 0, not %g"), *Where, Out.Width));
	}
	return true;
}
} // namespace AgentVehicleJson

namespace AgentVehicleSimulation
{
/**
 * Reaches Chaos's simulation of a vehicle, which UChaosVehicleMovementComponent keeps protected with no getter: a
 * pointer to the member, formed in a class derived from it (as C++ allows), reads it on any component. Never made.
 */
struct FReach final : UChaosVehicleMovementComponent
{
	/** Component's simulation; null before Chaos makes its vehicle. */
	static UChaosVehicleSimulation* Of(UChaosVehicleMovementComponent& Component)
	{
		return (Component.*(&FReach::VehicleSimulationPT)).Get();
	}
};
} // namespace AgentVehicleSimulation

bool UAgentVehicleData::ParseJson(const FString& Text, FAgentVehicleContents& Out, FString& OutError)
{
	using namespace AgentVehicleJson;
	FObject Root;
	if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) || !Root.IsValid())
	{
		return Fail(OutError, TEXT("not a JSON object"));
	}
	FString Format;
	if (!Root->TryGetStringField(TEXT("format"), Format) || Format != TEXT("AGENT_VEHICLE"))
	{
		return Fail(OutError, TEXT("format: expected \"AGENT_VEHICLE\" (agent.vehicle.export_vehicle)"));
	}
	FString Target;
	if (!Root->TryGetStringField(TEXT("target"), Target) || Target != TEXT("UE5"))
	{
		return Fail(OutError, TEXT("target: expected \"UE5\" (export_vehicle(..., target=\"UE5\")): other engines' axes "
			"and units are not Unreal's"));
	}
	const FObject* Units = nullptr;
	double PerMeter = 0.0;
	if (!Root->TryGetObjectField(TEXT("units"), Units) || !IsNumber((*Units)->TryGetField(TEXT("per_meter")), PerMeter)
		|| PerMeter != 100.0)
	{
		return Fail(OutError, TEXT("units.per_meter: expected 100 (centimetres)"));
	}
	FAgentVehicleContents Read;
	if (!Root->TryGetStringField(TEXT("armature"), Read.Armature))
	{
		return Fail(OutError, TEXT("armature: expected a string"));
	}
	if (!Vector(Root, FString(), TEXT("forward"), Read.Forward, OutError))
	{
		return false;
	}
	if (!Read.Forward.Normalize(UE_DOUBLE_SMALL_NUMBER))
	{
		return Fail(OutError, TEXT("forward: is zero"));
	}
	const TArray<TSharedPtr<FJsonValue>>* Listed = nullptr;
	if (!Root->TryGetArrayField(TEXT("wheels"), Listed))
	{
		return Fail(OutError, TEXT("wheels: expected a list"));
	}
	for (int32 Index = 0; Index < Listed->Num(); ++Index)
	{
		const FObject* Object = nullptr;
		const FString Where = FString::Printf(TEXT("wheels[%d]."), Index);
		if (!(*Listed)[Index].IsValid() || !(*Listed)[Index]->TryGetObject(Object))
		{
			return Fail(OutError, FString::Printf(TEXT("wheels[%d]: expected an object"), Index));
		}
		if (!Wheel(*Object, Where, Read.Wheels.AddDefaulted_GetRef(), OutError))
		{
			return false;
		}
		// One wheel twice would get one size, or two setups on one bone.
		const FAgentWheel& Parsed = Read.Wheels.Last();
		for (int32 Earlier = 0; Earlier < Index; ++Earlier)
		{
			if (Read.Wheels[Earlier].Bone == Parsed.Bone)
			{
				return Fail(OutError, FString::Printf(TEXT("%sbone: %s is wheels[%d]'s bone too"), *Where,
					*Parsed.Bone.ToString(), Earlier));
			}
			if (Read.Wheels[Earlier].Slot == Parsed.Slot)
			{
				return Fail(OutError, FString::Printf(TEXT("%sslot: %s is wheels[%d]'s slot too"), *Where,
					*Parsed.Slot.ToString(), Earlier));
			}
		}
	}
	if (Read.Wheels.IsEmpty())
	{
		// ApplyTo would leave the vehicle no wheels.
		return Fail(OutError, TEXT("wheels: expected at least one wheel"));
	}
	if (!Number(Root, FString(), TEXT("wheelbase"), Read.Wheelbase, OutError)
		|| !Number(Root, FString(), TEXT("track_front"), Read.TrackFront, OutError)
		|| !Number(Root, FString(), TEXT("track_rear"), Read.TrackRear, OutError)
		|| !Number(Root, FString(), TEXT("mass"), Read.Mass, OutError)
		|| !Vector(Root, FString(), TEXT("center_of_mass"), Read.CenterOfMass, OutError))
	{
		return false;
	}
	if (Read.Wheelbase < 0.0 || Read.TrackFront < 0.0 || Read.TrackRear < 0.0)
	{
		return Fail(OutError, TEXT("wheelbase, track_front and track_rear: must not be negative"));
	}
	if (Read.Mass <= 0.0)
	{
		return Fail(OutError, FString::Printf(TEXT("mass: must be above 0, not %g"), Read.Mass));
	}
	Out = MoveTemp(Read);
	return true;
}

bool UAgentVehicleData::LoadJson(const FString& Text, FString& OutError)
{
	FAgentVehicleContents Read;
	if (!ParseJson(Text, Read, OutError))
	{
		return false;
	}
	Modify();
	Armature = MoveTemp(Read.Armature);
	Forward = Read.Forward;
	Wheels = MoveTemp(Read.Wheels);
	Wheelbase = Read.Wheelbase;
	TrackFront = Read.TrackFront;
	TrackRear = Read.TrackRear;
	Mass = Read.Mass;
	CenterOfMass = Read.CenterOfMass;
	return true;
}

bool UAgentVehicleData::ApplyTo(UChaosWheeledVehicleMovementComponent* Component) const
{
	if (Component == nullptr)
	{
		UE_LOG(LogAgentVehicle, Warning, TEXT("ApplyTo: the component is None"));
		return false;
	}
	if (!Forward.Equals(FVector::ForwardVector, 1e-3))
	{
		// + 0.0: never "-0".
		UE_LOG(LogAgentVehicle, Warning, TEXT("ApplyTo: %s faces (%.3g, %.3g, %.3g), but Chaos drives a vehicle along +X: "
			"rig it facing Blender's +X for Unreal (agent.vehicle.rig(..., forward=(1, 0, 0)))"), *GetName(),
			Forward.X + 0.0, Forward.Y + 0.0, Forward.Z + 0.0);
	}
	TArray<FChaosWheelSetup> Setups;
	for (const FAgentWheel& Wheel : Wheels)
	{
		FChaosWheelSetup& Setup = Setups.AddDefaulted_GetRef();
		Setup.BoneName = Wheel.Bone;
		Setup.WheelClass = UAgentVehicleWheel::StaticClass();
		Setup.AdditionalOffset = FVector::ZeroVector;
		for (const FChaosWheelSetup& Had : Component->WheelSetups)
		{
			if (Had.BoneName == Wheel.Bone)
			{
				Setup.AdditionalOffset = Had.AdditionalOffset;
				if (Had.WheelClass != nullptr && Had.WheelClass->IsChildOf(UAgentVehicleWheel::StaticClass()))
				{
					Setup.WheelClass = Had.WheelClass;
				}
				break;
			}
		}
	}
	USkeletalMeshComponent* Mesh = Cast<USkeletalMeshComponent>(Component->UpdatedPrimitive);
	if (Mesh == nullptr && Component->GetOwner() != nullptr)
	{
		Mesh = Cast<USkeletalMeshComponent>(Component->GetOwner()->GetRootComponent());
	}
	UAgentVehicleWheelSizes* Sizes = Component->GetAssetUserData<UAgentVehicleWheelSizes>();
	Component->Modify();
	if (Sizes == nullptr)
	{
		Sizes = NewObject<UAgentVehicleWheelSizes>(Component, NAME_None, RF_Transactional);
		Component->AddAssetUserData(Sizes);
	}
	else
	{
		Sizes->SetFlags(RF_Transactional);  // one an earlier build recorded without it
		Sizes->Modify();
	}
	Sizes->Wheels = Wheels;
	Component->WheelSetups = MoveTemp(Setups);
	Component->Mass = static_cast<float>(Mass);
	Component->bEnableCenterOfMassOverride = true;
	Component->CenterOfMassOverride = InRootBodyFrame(Mesh, CenterOfMass);
	// Wheels already made (the physics running): the new sizes now; then the vehicle made again from the setups.
	for (int32 Index = 0; Index < Component->Wheels.Num(); ++Index)
	{
		if (Component->Wheels[Index] != nullptr && Component->WheelSetups.IsValidIndex(Index))
		{
			UAgentVehicleWheel::Resize(Component->Wheels[Index], Sizes, Component->WheelSetups[Index].BoneName);
		}
	}
	if (Component->IsPhysicsStateCreated())
	{
		Component->RecreatePhysicsState();
	}
	return true;
}

FVector UAgentVehicleData::InRootBodyFrame(const USkeletalMeshComponent* Mesh, const FVector& Point)
{
	const USkeletalMesh* Asset = Mesh != nullptr ? Mesh->GetSkeletalMeshAsset() : nullptr;
	const UPhysicsAsset* Physics = Mesh != nullptr ? Mesh->GetPhysicsAsset() : nullptr;
	if (Asset == nullptr || Physics == nullptr)
	{
		return Point;
	}
	const int32 Body = Mesh->FindRootBodyIndex();
	if (!Physics->SkeletalBodySetups.IsValidIndex(Body) || Physics->SkeletalBodySetups[Body] == nullptr)
	{
		return Point;
	}
	const FReferenceSkeleton& Skeleton = Asset->GetRefSkeleton();
	const int32 Bone = Skeleton.FindBoneIndex(Physics->SkeletalBodySetups[Body]->BoneName);
	if (Bone == INDEX_NONE)
	{
		return Point;
	}
	// Chaos moves the body unscaled (a Blender rig's bones carry Unreal's import scale of 100): its place and turn.
	return FAnimationRuntime::GetComponentSpaceTransformRefPose(Skeleton, Bone).InverseTransformPositionNoScale(Point);
}

void UAgentVehicleWheel::Init(UChaosWheeledVehicleMovementComponent* InVehicleSim, int32 InWheelIndex)
{
	bool bResized = false;
	if (InVehicleSim != nullptr && InVehicleSim->WheelSetups.IsValidIndex(InWheelIndex))
	{
		bResized = Resize(this, InVehicleSim->GetAssetUserData<UAgentVehicleWheelSizes>(),
			InVehicleSim->WheelSetups[InWheelIndex].BoneName);
	}
	Super::Init(InVehicleSim, InWheelIndex);
	if (bResized)
	{
		SimulateOwnSize(*InVehicleSim, InWheelIndex);
	}
}

void UAgentVehicleWheel::SimulateOwnSize(UChaosWheeledVehicleMovementComponent& Vehicle, int32 Index)
{
	UChaosVehicleSimulation* Simulation = AgentVehicleSimulation::FReach::Of(Vehicle);
	if (Simulation == nullptr || !Simulation->PVehicle.IsValid() || !Simulation->PVehicle->Wheels.IsValidIndex(Index))
	{
		return;  // No vehicle made (outside a game world's physics): nothing simulates the wheel yet.
	}
	// Chaos made the simulated wheel from the class default's setup (SetupVehicle), then gave it its drive; it makes
	// the wheels (CreateWheels) before it adds the vehicle to its manager, so the physics thread does not run it yet.
	Chaos::FSimpleWheelSim& Simulated = Simulation->PVehicle->Wheels[Index];
	SimulatedConfig = Simulated.Setup();
	SimulatedConfig.WheelRadius = WheelRadius;
	SimulatedConfig.WheelWidth = WheelWidth;
	Simulation->InitializeWheel(Index, &SimulatedConfig);
}

bool UAgentVehicleWheel::Resize(UChaosVehicleWheel* Wheel, const UAgentVehicleWheelSizes* Sizes, FName Bone)
{
	if (Wheel == nullptr || Sizes == nullptr)
	{
		return false;
	}
	for (const FAgentWheel& Each : Sizes->Wheels)
	{
		if (Each.Bone == Bone)
		{
			Wheel->WheelRadius = static_cast<float>(Each.Radius);
			Wheel->WheelWidth = static_cast<float>(Each.Width);
			return true;
		}
	}
	return false;
}
