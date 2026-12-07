// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentReadbackLibrary.h"

#include "Animation/MorphTarget.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/SkeletalMeshSocket.h"
#include "Engine/SkinnedAssetCommon.h"
#include "Engine/StaticMesh.h"
#include "Engine/StaticMeshSocket.h"
#include "Engine/Texture.h"
#include "MeshDescription.h"
#include "PhysicsEngine/BodySetup.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/SkeletalBodySetup.h"
#include "ReferenceSkeleton.h"
#include "Rendering/SkeletalMeshLODModel.h"
#include "Rendering/SkeletalMeshModel.h"
#include "StaticMeshAttributes.h"
#include "StaticMeshResources.h"
#include "TextureCompiler.h"

DEFINE_LOG_CATEGORY_STATIC(LogAgentReadback, Log, All);

namespace
{
FAgentShapeCounts Count(const FKAggregateGeom& Geometry)
{
	FAgentShapeCounts Counts;
	Counts.Spheres = Geometry.SphereElems.Num();
	Counts.Boxes = Geometry.BoxElems.Num();
	Counts.Capsules = Geometry.SphylElems.Num() + Geometry.TaperedCapsuleElems.Num();
	Counts.Convexes = Geometry.ConvexElems.Num();
	return Counts;
}

void Grow(FAgentLevelReadback& Level, const FVector3f& Point)
{
	const FVector Position(Point);
	if (!Level.bHasBounds)
	{
		Level.Min = Position;
		Level.Max = Position;
		Level.bHasBounds = true;
		return;
	}
	Level.Min = Level.Min.ComponentMin(Position);
	Level.Max = Level.Max.ComponentMax(Position);
}

TArray<FAgentLevelReadback> StaticLevels(const UStaticMesh* Mesh)
{
	TArray<FAgentLevelReadback> Levels;
	const FStaticMeshRenderData* RenderData = Mesh->GetRenderData();
	if (!RenderData)
	{
		UE_LOG(LogAgentReadback, Warning, TEXT("%s has no render data: no levels read"), *Mesh->GetPathName());
		return Levels;
	}
	for (int32 Index = 0; Index < RenderData->LODResources.Num(); ++Index)
	{
		const FStaticMeshLODResources& Resources = RenderData->LODResources[Index];
		FAgentLevelReadback& Level = Levels.AddDefaulted_GetRef();
		Level.Triangles = Resources.GetNumTriangles();
		Level.Vertices = Resources.GetNumVertices();
		Level.RenderScreenSize = Index < MAX_STATIC_MESH_LODS ? RenderData->ScreenSize[Index].Default : 0.0f;
		Level.ScreenSize = !Mesh->GetAutoComputeLODScreenSize() && Mesh->IsSourceModelValid(Index)
			? Mesh->GetSourceModel(Index).ScreenSize.Default
			: Level.RenderScreenSize;
		if (const FMeshDescription* Description = Mesh->GetMeshDescription(Index))
		{
			const TVertexAttributesConstRef<FVector3f> Positions = FStaticMeshConstAttributes(*Description).GetVertexPositions();
			for (const FVertexID Vertex : Description->Vertices().GetElementIDs())
			{
				Grow(Level, Positions[Vertex]);
			}
			continue;
		}
		// A level the editor made (reduced) has no source: its render data's positions, if kept.
		const FPositionVertexBuffer& Buffer = Resources.VertexBuffers.PositionVertexBuffer;
		if (Buffer.GetVertexData() != nullptr)
		{
			for (uint32 Vertex = 0; Vertex < Buffer.GetNumVertices(); ++Vertex)
			{
				Grow(Level, Buffer.VertexPosition(Vertex));
			}
		}
	}
	return Levels;
}

TArray<FAgentLevelReadback> SkeletalLevels(USkeletalMesh* Mesh)
{
	TArray<FAgentLevelReadback> Levels;
	const FSkeletalMeshModel* Model = Mesh->GetImportedModel();
	if (!Model)
	{
		UE_LOG(LogAgentReadback, Warning, TEXT("%s has no imported model: no levels read"), *Mesh->GetPathName());
		return Levels;
	}
	for (int32 Index = 0; Index < Model->LODModels.Num(); ++Index)
	{
		FAgentLevelReadback& Level = Levels.AddDefaulted_GetRef();
		if (const FSkeletalMeshLODInfo* Info = Mesh->GetLODInfo(Index))
		{
			Level.ScreenSize = Info->ScreenSize.Default;
		}
		for (const FSkelMeshSection& Section : Model->LODModels[Index].Sections)
		{
			if (Section.bDisabled)
			{
				continue;
			}
			Level.Triangles += static_cast<int32>(Section.NumTriangles);
			Level.Vertices += Section.SoftVertices.Num();
			for (const FSoftSkinVertex& Vertex : Section.SoftVertices)
			{
				Grow(Level, Vertex.Position);
			}
		}
		for (const TObjectPtr<UMorphTarget>& Morph : Mesh->GetMorphTargets())
		{
			if (Morph && Morph->HasDataForLOD(Index))
			{
				Level.MorphTargets.Add(Morph->GetFName());
			}
		}
		Level.MorphTargets.Sort(FNameLexicalLess());
	}
	return Levels;
}
} // namespace

TArray<FAgentLevelReadback> UAgentReadbackLibrary::GetLevels(UObject* Mesh)
{
	if (const UStaticMesh* Static = Cast<UStaticMesh>(Mesh))
	{
		return StaticLevels(Static);
	}
	if (USkeletalMesh* Skeletal = Cast<USkeletalMesh>(Mesh))
	{
		return SkeletalLevels(Skeletal);
	}
	UE_LOG(LogAgentReadback, Warning, TEXT("GetLevels: %s is not a static or skeletal mesh"),
		Mesh ? *Mesh->GetPathName() : TEXT("None"));
	return {};
}

TArray<FAgentSocketReadback> UAgentReadbackLibrary::GetSockets(UObject* Mesh)
{
	TArray<FAgentSocketReadback> Sockets;
	if (const UStaticMesh* Static = Cast<UStaticMesh>(Mesh))
	{
		for (const TObjectPtr<UStaticMeshSocket>& Socket : Static->Sockets)
		{
			if (Socket)
			{
				FAgentSocketReadback& Found = Sockets.AddDefaulted_GetRef();
				Found.Name = Socket->SocketName;
				Found.Location = Socket->RelativeLocation;
			}
		}
		return Sockets;
	}
	if (const USkeletalMesh* Skeletal = Cast<USkeletalMesh>(Mesh))
	{
		for (const USkeletalMeshSocket* Socket : Skeletal->GetActiveSocketList())
		{
			if (Socket)
			{
				FAgentSocketReadback& Found = Sockets.AddDefaulted_GetRef();
				Found.Name = Socket->SocketName;
				Found.Bone = Socket->BoneName;
				Found.Location = Socket->RelativeLocation;
			}
		}
		return Sockets;
	}
	UE_LOG(LogAgentReadback, Warning, TEXT("GetSockets: %s is not a static or skeletal mesh"),
		Mesh ? *Mesh->GetPathName() : TEXT("None"));
	return Sockets;
}

FAgentShapeCounts UAgentReadbackLibrary::GetCollision(UStaticMesh* Mesh)
{
	const UBodySetup* Setup = Mesh ? Mesh->GetBodySetup() : nullptr;
	if (!Setup)
	{
		UE_LOG(LogAgentReadback, Warning, TEXT("GetCollision: %s has no body setup"),
			Mesh ? *Mesh->GetPathName() : TEXT("None"));
		return {};
	}
	return Count(Setup->AggGeom);
}

TArray<FAgentBodyReadback> UAgentReadbackLibrary::GetBodies(UPhysicsAsset* PhysicsAsset)
{
	TArray<FAgentBodyReadback> Bodies;
	if (!PhysicsAsset)
	{
		UE_LOG(LogAgentReadback, Warning, TEXT("GetBodies: the physics asset is None"));
		return Bodies;
	}
	for (const TObjectPtr<USkeletalBodySetup>& Setup : PhysicsAsset->SkeletalBodySetups)
	{
		if (Setup)
		{
			FAgentBodyReadback& Body = Bodies.AddDefaulted_GetRef();
			Body.Bone = Setup->BoneName;
			Body.Shapes = Count(Setup->AggGeom);
		}
	}
	return Bodies;
}

TArray<FAgentBoneReadback> UAgentReadbackLibrary::GetBones(USkeletalMesh* Mesh)
{
	TArray<FAgentBoneReadback> Bones;
	if (!Mesh)
	{
		UE_LOG(LogAgentReadback, Warning, TEXT("GetBones: the mesh is None"));
		return Bones;
	}
	const FReferenceSkeleton& Skeleton = Mesh->GetRefSkeleton();
	for (int32 Index = 0; Index < Skeleton.GetNum(); ++Index)
	{
		FAgentBoneReadback& Bone = Bones.AddDefaulted_GetRef();
		Bone.Name = Skeleton.GetBoneName(Index);
		const int32 Parent = Skeleton.GetParentIndex(Index);
		Bone.Parent = Parent >= 0 ? Skeleton.GetBoneName(Parent) : NAME_None;
	}
	return Bones;
}

int64 UAgentReadbackLibrary::GetTextureMemory(UTexture* Texture)
{
	if (!Texture)
	{
		UE_LOG(LogAgentReadback, Warning, TEXT("GetTextureMemory: the texture is None"));
		return -1;
	}
	// An import compiles its textures asynchronously: until it is done, the platform data is a placeholder's.
	FTextureCompilingManager::Get().FinishCompilation({Texture});
	return static_cast<int64>(Texture->CalcTextureMemorySizeEnum(TMC_AllMips));
}
