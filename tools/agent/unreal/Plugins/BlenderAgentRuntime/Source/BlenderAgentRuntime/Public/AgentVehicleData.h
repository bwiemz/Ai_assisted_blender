// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "ChaosVehicleWheel.h"
#include "Engine/AssetUserData.h"
#include "Engine/DataAsset.h"

#include "AgentVehicleData.generated.h"

class UChaosWheeledVehicleMovementComponent;
class USkeletalMeshComponent;

BLENDERAGENTRUNTIME_API DECLARE_LOG_CATEGORY_EXTERN(LogAgentVehicle, Log, All);

/** A wheel from Blender (agent.vehicle.export_vehicle): its Slot (FL, FR, ML, MR, RL or RR), the Bone the wheel
 * setup attaches it to, its centre (Position, in the vehicle's component space) and its Radius and Width, all in
 * centimetres. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIME_API FAgentWheel
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Vehicle")
	FName Slot;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Vehicle")
	FName Bone;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Vehicle")
	FVector Position = FVector::ZeroVector;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Vehicle", meta = (ClampMin = "0"))
	double Radius = 0.0;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Vehicle", meta = (ClampMin = "0"))
	double Width = 0.0;
};

/** Everything an AGENT_VEHICLE file holds, as UAgentVehicleData::ParseJson reads it. */
struct BLENDERAGENTRUNTIME_API FAgentVehicleContents
{
	FString Armature;
	FVector Forward = FVector::ZeroVector;
	TArray<FAgentWheel> Wheels;
	double Wheelbase = 0.0;
	double TrackFront = 0.0;
	double TrackRear = 0.0;
	double Mass = 0.0;
	FVector CenterOfMass = FVector::ZeroVector;
};

/** A wheeled vehicle as BlenderAgent exports it for UE5 (agent.vehicle.export_vehicle, the AGENT_VEHICLE format):
 * lengths in centimetres, positions in the vehicle's component space (its skeletal mesh's, from the root bone at
 * rest), Unreal's axes. ApplyTo sets a Chaos wheeled vehicle up with it. */
UCLASS(BlueprintType)
class BLENDERAGENTRUNTIME_API UAgentVehicleData : public UDataAsset
{
	GENERATED_BODY()

public:
	/** The Blender armature the vehicle was rigged with. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Vehicle")
	FString Armature;

	/** The way the vehicle faces, a unit vector: +X for Chaos, which drives a vehicle along its +X. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Vehicle")
	FVector Forward = FVector::ZeroVector;

	/** Front to rear, left before right. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Vehicle")
	TArray<FAgentWheel> Wheels;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Vehicle")
	double Wheelbase = 0.0;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Vehicle")
	double TrackFront = 0.0;

	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Vehicle")
	double TrackRear = 0.0;

	/** Kilograms. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Vehicle", meta = (ClampMin = "0"))
	double Mass = 0.0;

	/** In the vehicle's component space. */
	UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Vehicle")
	FVector CenterOfMass = FVector::ZeroVector;

	/** Read an AGENT_VEHICLE file written for UE5: at least one wheel, no two on one bone or in one slot. On bad
	 * input, returns false and says why in OutError (naming the field, such as "wheels[0].radius"); Out is then
	 * unchanged. */
	static bool ParseJson(const FString& Text, FAgentVehicleContents& Out, FString& OutError);

	/** Replace the vehicle with the JSON's (ParseJson); on bad input the asset is unchanged. */
	bool LoadJson(const FString& Text, FString& OutError);

	/**
	 * Set Component up with this vehicle:
	 * - its wheel setups become one per wheel, in order, on the wheel's bone, each a UAgentVehicleWheel (which takes
	 *   its radius and width from here); where the component already had a setup on that bone, its AdditionalOffset
	 *   is kept, and its class too if it is a subclass of UAgentVehicleWheel (another class could not take the
	 *   radius, so it is replaced); setups on other bones go;
	 * - its mass;
	 * - its centre of mass override, on, at CenterOfMass in the frame of the body Chaos moves: the rest pose of the
	 *   root body's bone (USkeletalMeshComponent::FindRootBodyIndex) of the skeletal mesh it moves (its updated
	 *   component, else its owner's root component), or as given without one.
	 * Wheels the component already made (its physics running) take the new radius and width, and its physics state
	 * is made again so that the new setup takes effect.
	 * A vehicle facing other than +X is set up all the same, with a warning: Chaos drives it along +X, sideways.
	 * Returns false (logging why) and leaves Component unchanged if it is null.
	 */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Vehicle")
	bool ApplyTo(UChaosWheeledVehicleMovementComponent* Component) const;

	/** Point (component space) in the rest frame of Mesh's root physics body: its bone's place and turn at rest,
	 * not its scale (Chaos moves bodies unscaled; Unreal's import scales a Blender rig's bones 100 times). Point
	 * itself when Mesh is null or has no skeletal mesh, physics asset or body. */
	static FVector InRootBodyFrame(const USkeletalMeshComponent* Mesh, const FVector& Point);
};

/** The wheels UAgentVehicleData::ApplyTo last gave a vehicle movement component, kept on it for its wheels (an
 * editor undo of ApplyTo takes them back with the setups). */
UCLASS()
class BLENDERAGENTRUNTIME_API UAgentVehicleWheelSizes : public UAssetUserData
{
	GENERATED_BODY()

public:
	UPROPERTY()
	TArray<FAgentWheel> Wheels;
};

/** A Chaos wheel sized by BlenderAgent: when the vehicle makes it, it takes the radius and width that
 * UAgentVehicleData::ApplyTo recorded for its setup's bone, and Chaos simulates it at them (Chaos builds a simulated
 * wheel from its class default's setup, so the wheel gives the simulation a setup of its own: Chaos's, with its drive,
 * at this radius and width). Subclass it for steering, brakes and the rest (as Unreal's vehicle template has front
 * and rear wheel classes); ApplyTo keeps such a subclass. */
UCLASS(BlueprintType, Blueprintable)
class BLENDERAGENTRUNTIME_API UAgentVehicleWheel : public UChaosVehicleWheel
{
	GENERATED_BODY()

public:
	virtual void Init(UChaosWheeledVehicleMovementComponent* InVehicleSim, int32 InWheelIndex) override;

	/** Set Wheel's radius and width from Sizes' wheel on Bone, if it has one; false otherwise. */
	static bool Resize(UChaosVehicleWheel* Wheel, const UAgentVehicleWheelSizes* Sizes, FName Bone);

private:
	/** Point the wheel Vehicle simulates at Index at SimulatedConfig: its setup, at this wheel's radius and width. */
	void SimulateOwnSize(UChaosWheeledVehicleMovementComponent& Vehicle, int32 Index);

	/** What the vehicle's simulation reads for this wheel once it is sized (see SimulateOwnSize). */
	Chaos::FSimpleWheelConfig SimulatedConfig;
};
