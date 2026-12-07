// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentClothLibrary.h"

#include "Algo/Find.h"
#include "ChaosCloth/ChaosClothConfig.h"
#include "ClothingAsset.h"
#include "ClothingAssetFactoryInterface.h"
#include "ClothingSystemEditorInterfaceModule.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/SkinnedAssetCommon.h"
#include "Modules/ModuleManager.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "Rendering/SkeletalMeshLODModel.h"
#include "Rendering/SkeletalMeshModel.h"
#include "SkeletalMeshClothingSystemUtilities.h"
#include "SkeletalMeshTypes.h"
#include "UObject/Package.h"

DEFINE_LOG_CATEGORY_STATIC(LogAgentCloth, Log, All);

namespace
{
/** A preset's Chaos cloth settings. */
struct FClothPreset
{
	const TCHAR* Name;
	float EdgeStiffness;
	float BendingStiffness;
	float Damping;
	float GravityScale;
};

const FClothPreset Presets[] = {
	{TEXT("skirt"), 1.0f, 0.5f, 0.01f, 1.0f},
	{TEXT("coat"), 1.0f, 0.8f, 0.03f, 1.0f},
	{TEXT("scarf"), 0.9f, 0.2f, 0.005f, 0.7f},
};

/** How far a section vertex may be from the point it takes its values from, centimetres. */
constexpr double Reach = 0.5;

/** The material slot Mesh renders section Index of LOD Lod with: its LOD info's material map's, else its own. */
FName SectionSlot(const USkeletalMesh& Mesh, int32 Lod, int32 Index, const FSkelMeshSection& Section)
{
	int32 Slot = Section.MaterialIndex;
	if (const FSkeletalMeshLODInfo* Info = Mesh.GetLODInfo(Lod))
	{
		if (Info->LODMaterialMap.IsValidIndex(Index) && Mesh.IsValidMaterialIndex(Info->LODMaterialMap[Index]))
		{
			Slot = Info->LODMaterialMap[Index];
		}
	}
	return Mesh.GetMaterials().IsValidIndex(Slot) ? Mesh.GetMaterials()[Slot].MaterialSlotName : NAME_None;
}

/** Points bucketed in cubes Reach on a side, to find the one nearest a place. */
class FPointGrid
{
public:
	explicit FPointGrid(const TArray<FVector>& InPoints) : Points(InPoints)
	{
		for (int32 Index = 0; Index < Points.Num(); ++Index)
		{
			Cells.FindOrAdd(CellOf(Points[Index])).Add(Index);
		}
	}

	/** The index of the point nearest Place and within Reach of it (the lowest of equals), or INDEX_NONE. */
	int32 Nearest(const FVector& Place) const
	{
		const FIntVector Cell = CellOf(Place);
		int32 Best = INDEX_NONE;
		double BestSquared = Reach * Reach;
		for (int32 X = -1; X <= 1; ++X)
		{
			for (int32 Y = -1; Y <= 1; ++Y)
			{
				for (int32 Z = -1; Z <= 1; ++Z)
				{
					const TArray<int32>* Found = Cells.Find(Cell + FIntVector(X, Y, Z));
					for (const int32 Index : Found ? *Found : TArray<int32>())
					{
						const double Squared = FVector::DistSquared(Points[Index], Place);
						if (Squared < BestSquared || (Squared == BestSquared && (Best == INDEX_NONE || Index < Best)))
						{
							Best = Index;
							BestSquared = Squared;
						}
					}
				}
			}
		}
		return Best;
	}

private:
	static int32 Coordinate(double Value)
	{
		return static_cast<int32>(FMath::Clamp(FMath::FloorToDouble(Value / Reach), -2.0e9, 2.0e9));
	}

	static FIntVector CellOf(const FVector& Place)
	{
		return FIntVector(Coordinate(Place.X), Coordinate(Place.Y), Coordinate(Place.Z));
	}

	const TArray<FVector>& Points;
	TMap<FIntVector, TArray<int32>> Cells;
};

/** LodData's mask for Target, made if it has none, set to Values and enabled. */
void SetMask(FClothLODDataCommon& LodData, EWeightMapTargetCommon Target, const TCHAR* Name, TArray<float>&& Values)
{
	FPointWeightMap* Map = LodData.PointWeightMaps.FindByPredicate(
		[Target](const FPointWeightMap& Item) { return Item.CurrentTarget == static_cast<uint8>(Target); });
	if (!Map)
	{
		Map = &LodData.PointWeightMaps.AddDefaulted_GetRef();
	}
	Map->Name = Name;
	Map->Values = MoveTemp(Values);
	Map->CurrentTarget = static_cast<uint8>(Target);
	Map->bEnabled = true;
}

/** Asset's masks painted (each simulated vertex from its nearest point) and its Chaos config set to Settings. */
void Paint(UClothingAssetCommon& Asset, const FPointGrid& Grid, const TArray<float>& MaxDistance,
	const TArray<float>& Backstop, const FClothPreset& Settings)
{
	FClothLODDataCommon& LodData = Asset.LodData[0];
	TArray<float> Max;
	TArray<float> Radius;
	TArray<float> Distance;
	for (const FVector3f& Vertex : LodData.PhysicalMeshData.Vertices)
	{
		// Every simulated vertex is one of the sections' (checked within Reach of a point); 0 pins one that is not.
		const int32 Index = Grid.Nearest(FVector(Vertex));
		Max.Add(Index == INDEX_NONE ? 0.0f : MaxDistance[Index]);
		Radius.Add(Index == INDEX_NONE ? 0.0f : Backstop[Index]);
		Distance.Add(0.0f);
	}
	SetMask(LodData, EWeightMapTargetCommon::MaxDistance, TEXT("MaxDistance"), MoveTemp(Max));
	SetMask(LodData, EWeightMapTargetCommon::BackstopRadius, TEXT("BackstopRadius"), MoveTemp(Radius));
	SetMask(LodData, EWeightMapTargetCommon::BackstopDistance, TEXT("BackstopDistance"), MoveTemp(Distance));

	UChaosClothConfig* Config = Asset.GetClothConfig<UChaosClothConfig>();
	if (!Config)
	{
		const FName ConfigName = UChaosClothConfig::StaticClass()->GetFName();
		Config = NewObject<UChaosClothConfig>(&Asset, ConfigName, RF_Transactional);
		Asset.ClothConfigs.Add(ConfigName, Config);
	}
	Config->EdgeStiffnessWeighted = {Settings.EdgeStiffness, Settings.EdgeStiffness};
	Config->BendingStiffnessWeighted = {Settings.BendingStiffness, Settings.BendingStiffness};
	Config->DampingCoefficient = Settings.Damping;
	Config->bUseGravityOverride = false;
	Config->GravityScale = Settings.GravityScale;
	Asset.ApplyParameterMasks(/*bUpdateFixedVertData=*/false, /*bInvalidateDerivedDataCache=*/true);
}

/**
 * Mesh's clothing on LOD Lod's section Section, if any, unbound; its asset removed when no section uses it now, as
 * Unreal's own Delete removes one (SClothAssetSelector): out of the mesh's list and renamed out of its package (so a
 * new one can take its name), and each section whose clothing came after it in the list moved down one place, its
 * build data too. A section names its clothing by that place, and the renderer finds its simulation by it.
 */
void RemoveCloth(USkeletalMesh& Mesh, int32 Lod, int32 Section)
{
	UClothingAssetBase* Old = Mesh.GetSectionClothingAsset(Lod, Section);
	if (!Old)
	{
		return;
	}
	FScopedSkeletalMeshPostEditChange Rebuild(&Mesh);  // one rebuild, once the places are right
	FSkeletalMeshClothingSystemUtilities::RemoveClothingFromSection(&Mesh, Lod, Section, nullptr);
	// Whether another section still uses it is read from the imported model, which the unbind has just changed:
	// GetClothingAssetsInUse reads the render data, which the rebuild above refreshes only when this returns.
	const FGuid& Guid = Old->GetAssetGuid();
	for (const FSkeletalMeshLODModel& Model : Mesh.GetImportedModel()->LODModels)
	{
		for (const FSkelMeshSection& Each : Model.Sections)
		{
			if (Each.ClothingData.AssetGuid == Guid)
			{
				return;
			}
		}
	}
	int32 Removed = INDEX_NONE;
	if (!Mesh.GetMeshClothingAssets().Find(Old, Removed))
	{
		return;
	}
	Mesh.GetMeshClothingAssets().RemoveAt(Removed);
	Old->Rename(nullptr, GetTransientPackage());
	for (FSkeletalMeshLODModel& Model : Mesh.GetImportedModel()->LODModels)
	{
		for (FSkelMeshSection& Each : Model.Sections)
		{
			if (Each.CorrespondClothAssetIndex > Removed)
			{
				--Each.CorrespondClothAssetIndex;
				FSkelMeshSourceSectionUserData& User = Model.UserSectionsData.FindOrAdd(Each.OriginalDataSectionIndex);
				User.CorrespondClothAssetIndex = Each.CorrespondClothAssetIndex;
				User.ClothingData = Each.ClothingData;
			}
		}
	}
}
} // namespace

bool UAgentClothLibrary::CreateClothFromMask(USkeletalMesh* Mesh, int32 Lod, FName Material, const TArray<FVector>& Points,
	const TArray<float>& MaxDistance, const TArray<float>& Backstop, const FString& Preset)
{
	if (!Mesh)
	{
		UE_LOG(LogAgentCloth, Warning, TEXT("CreateClothFromMask: the mesh is None"));
		return false;
	}
	FSkeletalMeshModel* Model = Mesh->GetImportedModel();
	if (!Model)
	{
		UE_LOG(LogAgentCloth, Warning, TEXT("CreateClothFromMask: %s has no imported model"), *Mesh->GetName());
		return false;
	}
	if (!Model->LODModels.IsValidIndex(Lod))
	{
		UE_LOG(LogAgentCloth, Warning, TEXT("CreateClothFromMask: %s has no LOD %d"), *Mesh->GetName(), Lod);
		return false;
	}
	const FClothPreset* Settings = Algo::FindByPredicate(
		Presets, [&Preset](const FClothPreset& Item) { return Preset.Equals(Item.Name, ESearchCase::CaseSensitive); });
	if (!Settings)
	{
		UE_LOG(LogAgentCloth, Warning, TEXT("CreateClothFromMask: the preset must be skirt, coat or scarf, not '%s'"), *Preset);
		return false;
	}
	if (Points.IsEmpty() || MaxDistance.Num() != Points.Num() || Backstop.Num() != Points.Num())
	{
		UE_LOG(LogAgentCloth, Warning,
			TEXT("CreateClothFromMask: %d points, %d max distances and %d backstops: there must be points, and they need "
				 "one value each"),
			Points.Num(), MaxDistance.Num(), Backstop.Num());
		return false;
	}
	for (int32 Index = 0; Index < Points.Num(); ++Index)
	{
		const FVector& Point = Points[Index];
		if (!FMath::IsFinite(Point.X) || !FMath::IsFinite(Point.Y) || !FMath::IsFinite(Point.Z))
		{
			UE_LOG(LogAgentCloth, Warning, TEXT("CreateClothFromMask: point %d is not finite"), Index);
			return false;
		}
		if (!FMath::IsFinite(MaxDistance[Index]) || MaxDistance[Index] < 0.0f)
		{
			UE_LOG(LogAgentCloth, Warning, TEXT("CreateClothFromMask: max distance %d must be a number 0 or above, not %f"),
				Index, MaxDistance[Index]);
			return false;
		}
		if (!FMath::IsFinite(Backstop[Index]) || Backstop[Index] < 0.0f)
		{
			UE_LOG(LogAgentCloth, Warning, TEXT("CreateClothFromMask: backstop %d must be a number 0 or above, not %f"), Index,
				Backstop[Index]);
			return false;
		}
	}

	const FSkeletalMeshLODModel& LodModel = Model->LODModels[Lod];
	TArray<int32> Sections;
	for (int32 Index = 0; Index < LodModel.Sections.Num(); ++Index)
	{
		if (SectionSlot(*Mesh, Lod, Index, LodModel.Sections[Index]) == Material)
		{
			Sections.Add(Index);
		}
	}
	if (Sections.IsEmpty())
	{
		UE_LOG(LogAgentCloth, Warning, TEXT("CreateClothFromMask: no section of LOD %d uses the slot '%s' on %s"), Lod,
			*Material.ToString(), *Mesh->GetName());
		return false;
	}
	const FPointGrid Grid(Points);
	for (const int32 Index : Sections)
	{
		const FSkelMeshSection& Section = LodModel.Sections[Index];
		for (int32 Vertex = 0; Vertex < Section.SoftVertices.Num(); ++Vertex)
		{
			const FVector Place(Section.SoftVertices[Vertex].Position);
			if (Grid.Nearest(Place) == INDEX_NONE)
			{
				UE_LOG(LogAgentCloth, Warning,
					TEXT("CreateClothFromMask: %s: vertex %d of section %d (at %s) has no point within 0.5 cm: the points are "
						 "not the slot's vertices at rest"),
					*Mesh->GetName(), Vertex, Index, *Place.ToString());
				return false;
			}
		}
		// Unreal's cloth refuses a section with such a triangle (UClothingAssetFactory::ImportToLodInternal's test).
		for (uint32 Triangle = 0; Triangle < Section.NumTriangles; ++Triangle)
		{
			const uint32 First = Section.BaseIndex + Triangle * 3;
			const FVector A(Section.SoftVertices[LodModel.IndexBuffer[First] - Section.BaseVertexIndex].Position);
			const FVector B(Section.SoftVertices[LodModel.IndexBuffer[First + 1] - Section.BaseVertexIndex].Position);
			const FVector C(Section.SoftVertices[LodModel.IndexBuffer[First + 2] - Section.BaseVertexIndex].Position);
			if (((B - A) ^ (C - A)).SizeSquared() <= UE_SMALL_NUMBER)
			{
				UE_LOG(LogAgentCloth, Warning,
					TEXT("CreateClothFromMask: %s: triangle %u of section %d is too small for Unreal's cloth (its area is "
						 "under 5e-5 cm squared)"),
					*Mesh->GetName(), Triangle, Index);
				return false;
			}
		}
	}
	UClothingAssetFactoryBase* Factory =
		FModuleManager::LoadModuleChecked<FClothingSystemEditorInterfaceModule>(TEXT("ClothingSystemEditorInterface"))
			.GetClothingAssetFactory();
	if (!Factory)
	{
		UE_LOG(LogAgentCloth, Warning, TEXT("CreateClothFromMask: Unreal has no clothing asset factory"));
		return false;
	}

	for (const int32 Index : Sections)
	{
		RemoveCloth(*Mesh, Lod, Index);
		FSkeletalMeshClothBuildParams Params;
		Params.LodIndex = Lod;
		Params.SourceSection = Index;
		Params.AssetName = FString::Printf(TEXT("%s_Cloth_%d"), *Material.ToString(), Index);
		Params.PhysicsAsset = Mesh->GetPhysicsAsset();
		Params.bRemoveFromMesh = false;
		UClothingAssetCommon* Asset = Cast<UClothingAssetCommon>(Factory->CreateFromSkeletalMesh(Mesh, Params));
		if (!Asset || Asset->LodData.IsEmpty())
		{
			UE_LOG(LogAgentCloth, Error,
				TEXT("CreateClothFromMask: %s: Unreal made no clothing from section %d (see LogClothingAsset); the sections "
					 "before it have theirs"),
				*Mesh->GetName(), Index);
			return false;
		}
		Mesh->AddClothingAsset(Asset);
		Paint(*Asset, Grid, MaxDistance, Backstop, *Settings);
		FString Error;
		if (!FSkeletalMeshClothingSystemUtilities::AssignClothingToSection(Mesh, Asset, Lod, Index, 0, &Error))
		{
			UE_LOG(LogAgentCloth, Error, TEXT("CreateClothFromMask: %s: %s; the sections before it have their clothing"),
				*Mesh->GetName(), *Error);
			return false;
		}
	}
	UE_LOG(LogAgentCloth, Display, TEXT("CreateClothFromMask: %s: %d section(s) of slot '%s' at LOD %d have %s cloth"),
		*Mesh->GetName(), Sections.Num(), *Material.ToString(), Lod, Settings->Name);
	return true;
}
