// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "PCGElement.h"
#include "PCGSettings.h"

#include "PCGAgentJsonSettings.generated.h"

class UPCGBasePointData;

/** Points read from one of BlenderAgent's engine files: each point's transform, in Unreal's axes and centimetres,
 * and its attributes, one value per point in each column. Every point has a Kind (a string). */
struct BLENDERAGENTRUNTIME_API FAgentPCGPoints
{
	/** The file's format: AGENT_LAYOUT, AGENT_GAMEPLAY or AGENT_POINTS. */
	FString Format;
	TArray<FTransform> Transforms;
	TMap<FName, TArray<FString>> Strings;
	TMap<FName, TArray<double>> Numbers;
	TMap<FName, TArray<FVector>> Vectors;
	/** Object paths, such as a placement's static mesh. */
	TMap<FName, TArray<FSoftObjectPath>> Paths;

	int32 Num() const { return Transforms.Num(); }
	void Reset();
};

namespace AgentPCGJson
{
/** Text read into Out: true, or false with Error saying what is wrong and Out empty. Logs nothing. */
BLENDERAGENTRUNTIME_API bool Parse(const FString& Text, FAgentPCGPoints& Out, FString& Error);

/** Points into Data: a point per transform (density 1, a seed from its position) and an attribute per column. */
BLENDERAGENTRUNTIME_API void Fill(const FAgentPCGPoints& Points, UPCGBasePointData* Data);
}  // namespace AgentPCGJson

/**
 * Agent JSON: a PCG node that reads one of BlenderAgent's engine files (written for UE5) into points with attributes,
 * for graphs to filter by attribute and spawn from.
 * - AGENT_LAYOUT (agent.export.layout.export_layout): a point per placement, at its transform. Kind "placement",
 *   Asset, Mesh (the static mesh the asset's own export makes, for a spawner's by-attribute mesh selector), CellX
 *   and CellY.
 * - AGENT_GAMEPLAY (agent.gameplay.export_gameplay): a point per ledge and vault (at its middle, X along it), grapple
 *   point (Z along its normal), climbable mesh (at the centre of its faces' bounds) and tag (at its transform).
 *   Kind "ledge", "vault", "grapple", "climbable" or "tag"; Object, Normal, Length, Height, Depth, VisibleFrom,
 *   Faces, Tag (a tag's kind) and Data (a tag's data, as JSON), empty or 0 where they do not apply.
 * - AGENT_POINTS (agent.terrain.export_points): a point per position, with its attributes as written (numbers or
 *   strings), and Kind "point" unless they hold one.
 */
UCLASS(BlueprintType, ClassGroup = (Procedural))
class BLENDERAGENTRUNTIME_API UPCGAgentJsonSettings : public UPCGSettings
{
	GENERATED_BODY()

public:
#if WITH_EDITOR
	virtual FName GetDefaultNodeName() const override { return FName(TEXT("AgentJson")); }
	virtual FText GetDefaultNodeTitle() const override;
	virtual FText GetNodeTooltipText() const override;
	virtual EPCGSettingsType GetType() const override { return EPCGSettingsType::Spatial; }
#endif

protected:
	virtual TArray<FPCGPinProperties> InputPinProperties() const override { return {}; }
	virtual TArray<FPCGPinProperties> OutputPinProperties() const override { return DefaultPointOutputPinProperties(); }
	virtual FPCGElementPtr CreateElement() const override;

public:
	/** The JSON file: an absolute path, or one relative to the project's folder. */
	UPROPERTY(BlueprintReadWrite, EditAnywhere, Category = Settings, meta = (PCG_Overridable))
	FString FilePath;
};

class FPCGAgentJsonElement : public IPCGElement
{
public:
	/** The file can change while the settings stay the same: an earlier result is never reused. */
	virtual bool IsCacheable(const UPCGSettings* InSettings) const override { return false; }

protected:
	virtual bool ExecuteInternal(FPCGContext* Context) const override;
};
