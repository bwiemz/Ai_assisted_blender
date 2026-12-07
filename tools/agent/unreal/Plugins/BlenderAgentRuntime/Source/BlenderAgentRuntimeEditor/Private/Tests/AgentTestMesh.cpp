// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentTestMesh.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "Animation/AnimData/IAnimationDataController.h"
#include "Animation/AnimSequence.h"
#include "Animation/Skeleton.h"
#include "BoneWeights.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/SkinnedAssetCommon.h"
#include "Misc/FrameRate.h"
#include "Misc/Guid.h"
#include "Misc/PackageName.h"
#include "ReferenceSkeleton.h"
#include "SkeletalMeshAttributes.h"
#include "SkinnedAssetCompiler.h"
#include "StaticToSkeletalMeshConverter.h"
#include "UObject/Package.h"

namespace
{
/** Rows x Columns points from Corner (the top left), Step apart along +X and -Z, made into triangles of Slot's
 * polygon group; each point is on the bone ColumnBone gives for its column. */
void AddGrid(FMeshDescription& Description, FName Slot, int32 Rows, int32 Columns, const FVector3f& Corner,
	float Step, TFunctionRef<int32(int32)> ColumnBone)
{
	FSkeletalMeshAttributes Attributes(Description);
	TVertexAttributesRef<FVector3f> Positions = Attributes.GetVertexPositions();
	TVertexInstanceAttributesRef<FVector3f> Normals = Attributes.GetVertexInstanceNormals();
	TVertexInstanceAttributesRef<FVector2f> UVs = Attributes.GetVertexInstanceUVs();
	TPolygonGroupAttributesRef<FName> Slots = Attributes.GetPolygonGroupMaterialSlotNames();
	FSkinWeightsVertexAttributesRef Weights = Attributes.GetVertexSkinWeights();

	const FPolygonGroupID Group = Description.CreatePolygonGroup();
	Slots[Group] = Slot;
	TArray<FVertexInstanceID> Corners;
	for (int32 Row = 0; Row < Rows; ++Row)
	{
		for (int32 Column = 0; Column < Columns; ++Column)
		{
			const FVertexID Vertex = Description.CreateVertex();
			Positions[Vertex] = Corner + FVector3f(Column * Step, 0.0f, -Row * Step);
			Weights.Set(Vertex, UE::AnimationCore::FBoneWeights::Create(
				{UE::AnimationCore::FBoneWeight(static_cast<FBoneIndexType>(ColumnBone(Column)), 1.0f)}));
			const FVertexInstanceID Instance = Description.CreateVertexInstance(Vertex);
			Normals[Instance] = FVector3f(0.0f, -1.0f, 0.0f);
			UVs.Set(Instance, 0, FVector2f(static_cast<float>(Column) / (Columns - 1), static_cast<float>(Row) / (Rows - 1)));
			Corners.Add(Instance);
		}
	}
	for (int32 Row = 0; Row + 1 < Rows; ++Row)
	{
		for (int32 Column = 0; Column + 1 < Columns; ++Column)
		{
			const FVertexInstanceID TopLeft = Corners[Row * Columns + Column];
			const FVertexInstanceID TopRight = Corners[Row * Columns + Column + 1];
			const FVertexInstanceID BottomLeft = Corners[(Row + 1) * Columns + Column];
			const FVertexInstanceID BottomRight = Corners[(Row + 1) * Columns + Column + 1];
			const FVertexInstanceID First[3] = {TopLeft, BottomLeft, BottomRight};
			const FVertexInstanceID Second[3] = {TopLeft, BottomRight, TopRight};
			Description.CreateTriangle(Group, First);
			Description.CreateTriangle(Group, Second);
		}
	}
}
} // namespace

namespace AgentTest
{
TArray<FVector> SkirtPoints()
{
	TArray<FVector> Points;
	for (int32 Row = 0; Row < 4; ++Row)
	{
		for (int32 Column = 0; Column < 4; ++Column)
		{
			Points.Add(FVector(-15.0 + 10.0 * Column, 0.0, 100.0 - 10.0 * Row));
		}
	}
	return Points;
}

TArray<FVector> HairPoints()
{
	TArray<FVector> Points;
	for (int32 Row = 0; Row < 2; ++Row)
	{
		for (int32 Column = 0; Column < 3; ++Column)
		{
			Points.Add(FVector(10.0 * Column, 0.0, 155.0 - 10.0 * Row));
		}
	}
	return Points;
}

TArray<FVector> TinyPoints()
{
	return {FVector(40.0, 0.0, 100.0), FVector(40.005, 0.0, 100.0), FVector(40.0, 0.0, 99.995),
		FVector(40.005, 0.0, 99.995)};
}

USkeletalMesh* MakeSkinnedMesh(const FString& Name)
{
	const FString Folder = FString::Printf(TEXT("/Temp/BlenderAgentTest/%s"), *FGuid::NewGuid().ToString());
	UPackage* Package = CreatePackage(*FString::Printf(TEXT("%s/%s"), *Folder, *Name));
	USkeletalMesh* Mesh = NewObject<USkeletalMesh>(Package, *Name, RF_Public | RF_Standalone | RF_Transient);

	FReferenceSkeleton Bones;
	{
		FReferenceSkeletonModifier Modifier(Bones, nullptr);
		Modifier.Add(FMeshBoneInfo(TEXT("root"), TEXT("root"), INDEX_NONE), FTransform::Identity);
		Modifier.Add(FMeshBoneInfo(TEXT("hair_01"), TEXT("hair_01"), 0), FTransform(FVector(0.0, 0.0, 150.0)));
		Modifier.Add(FMeshBoneInfo(TEXT("hair_02"), TEXT("hair_02"), 1), FTransform(FVector(10.0, 0.0, 0.0)));
		Modifier.Add(FMeshBoneInfo(TEXT("hair_tip"), TEXT("hair_tip"), 2), FTransform(FVector(10.0, 0.0, 0.0)));
	}

	FMeshDescription Description;
	FSkeletalMeshAttributes Attributes(Description);
	Attributes.Register();
	AddGrid(Description, TEXT("Body"), 2, 2, FVector3f(-10.0f, 0.0f, 125.0f), 20.0f, [](int32) { return 0; });
	AddGrid(Description, TEXT("Skirt"), 4, 4, FVector3f(-15.0f, 0.0f, 100.0f), 10.0f, [](int32) { return 0; });
	AddGrid(Description, TEXT("Hair"), 2, 3, FVector3f(0.0f, 0.0f, 155.0f), 10.0f, [](int32 Column) { return Column + 1; });
	AddGrid(Description, TEXT("Tiny"), 2, 2, FVector3f(40.0f, 0.0f, 100.0f), 0.005f, [](int32) { return 0; });

	const TArray<FSkeletalMaterial> Materials{FSkeletalMaterial(nullptr, FName(TEXT("Body"))),
		FSkeletalMaterial(nullptr, FName(TEXT("Skirt"))), FSkeletalMaterial(nullptr, FName(TEXT("Hair"))),
		FSkeletalMaterial(nullptr, FName(TEXT("Tiny")))};
	FStaticToSkeletalMeshConverter::FInitializationParams Params;
	Params.Materials = Materials;
	const FMeshDescription* Descriptions[] = {&Description};
	if (!FStaticToSkeletalMeshConverter::InitializeSkeletalMeshFromMeshDescriptions(Mesh, Descriptions, Bones, Params))
	{
		return nullptr;
	}
	USkeleton* Skeleton = NewObject<USkeleton>(
		CreatePackage(*FString::Printf(TEXT("%s/%s_Skeleton"), *Folder, *Name)), *(Name + TEXT("_Skeleton")),
		RF_Public | RF_Standalone | RF_Transient);
	Skeleton->MergeAllBonesToBoneTree(Mesh);
	Mesh->SetSkeleton(Skeleton);
	USkinnedAsset* const Built[] = {Mesh};
	FSkinnedAssetCompilingManager::Get().FinishCompilation(Built);
	return Mesh;
}

UAnimSequence* MakeClip(USkeleton* Skeleton, const FString& Name, double Swing)
{
	const FString Folder = FPackageName::GetLongPackagePath(Skeleton->GetOutermost()->GetName());
	UAnimSequence* Clip = NewObject<UAnimSequence>(CreatePackage(*(Folder / Name)), *Name, RF_Public | RF_Standalone | RF_Transient);
	Clip->SetSkeleton(Skeleton);
	const FReferenceSkeleton& Bones = Skeleton->GetReferenceSkeleton();
	const FName Tip = TEXT("hair_tip");
	const FTransform Rest = Bones.GetRefBonePose()[Bones.FindBoneIndex(Tip)];
	constexpr int32 Frames = 30;
	IAnimationDataController& Controller = Clip->GetController();
	Controller.OpenBracket(FText::FromString(TEXT("MakeClip")), false);
	Controller.InitializeModel();
	Controller.SetFrameRate(FFrameRate(Frames, 1), false);
	Controller.SetNumberOfFrames(Frames, false);
	Controller.AddBoneCurve(Tip, false);
	TArray<FVector3f> Positions;
	TArray<FQuat4f> Rotations;
	TArray<FVector3f> Scales;
	for (int32 Key = 0; Key <= Frames; ++Key)
	{
		const double Seconds = static_cast<double>(Key) / Frames;
		Positions.Add(FVector3f(Rest.GetTranslation() + FVector(Swing * FMath::Sin(Seconds * UE_TWO_PI), 0.0, 0.0)));
		Rotations.Add(FQuat4f(Rest.GetRotation()));
		Scales.Add(FVector3f(Rest.GetScale3D()));
	}
	Controller.SetBoneTrackKeys(Tip, Positions, Rotations, Scales, false);
	Controller.NotifyPopulated();
	Controller.CloseBracket(false);
	Clip->bLoop = true;
	return Clip;
}
} // namespace AgentTest

#endif
