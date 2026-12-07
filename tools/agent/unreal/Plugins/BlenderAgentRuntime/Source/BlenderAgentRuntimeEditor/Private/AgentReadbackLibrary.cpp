// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentReadbackLibrary.h"

#include "Animation/MorphTarget.h"
#include "AnimationRuntime.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/SkeletalMeshSocket.h"
#include "Engine/SkinnedAssetCommon.h"
#include "Engine/StaticMesh.h"
#include "Engine/StaticMeshSocket.h"
#include "Engine/Texture.h"
#include "Engine/Texture2D.h"
#include "GameFramework/Actor.h"
#include "MeshDescription.h"
#include "PhysicsEngine/BodySetup.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/PhysicsConstraintTemplate.h"
#include "PhysicsEngine/SkeletalBodySetup.h"
#include "ReferenceSkeleton.h"
#include "Rendering/SkeletalMeshLODModel.h"
#include "Rendering/SkeletalMeshLODRenderData.h"
#include "Rendering/SkeletalMeshModel.h"
#include "Rendering/SkeletalMeshRenderData.h"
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
		for (const FStaticMeshSection& Section : Resources.Sections)
		{
			if (Section.NumTriangles > 0) // the scene proxy draws no empty section
			{
				Level.Slots.Add(Section.MaterialIndex);
			}
		}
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
	const FSkeletalMeshRenderData* RenderData = Mesh->GetResourceForRendering();
	for (int32 Index = 0; Index < Model->LODModels.Num(); ++Index)
	{
		FAgentLevelReadback& Level = Levels.AddDefaulted_GetRef();
		const FSkeletalMeshLODInfo* Info = Mesh->GetLODInfo(Index);
		if (Info)
		{
			Level.ScreenSize = Info->ScreenSize.Default;
		}
		if (RenderData && RenderData->LODRenderData.IsValidIndex(Index))
		{
			const TArray<FSkelMeshRenderSection>& Sections = RenderData->LODRenderData[Index].RenderSections;
			for (int32 Section = 0; Section < Sections.Num(); ++Section)
			{
				if (Sections[Section].bDisabled || Sections[Section].NumTriangles == 0)
				{
					continue; // FSkeletalMeshSceneProxy draws neither
				}
				// As FSkeletalMeshSceneProxy routes it: the LOD's material map, where its entry is a slot.
				int32 Slot = Sections[Section].MaterialIndex;
				if (Info && Info->LODMaterialMap.IsValidIndex(Section) && Mesh->IsValidMaterialIndex(Info->LODMaterialMap[Section]))
				{
					Slot = Info->LODMaterialMap[Section];
				}
				Level.Slots.Add(Slot);
			}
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

namespace
{
FName MotionName(EAngularConstraintMotion Motion)
{
	return Motion == ACM_Free ? FName(TEXT("FREE")) : Motion == ACM_Limited ? FName(TEXT("LIMITED")) : FName(TEXT("LOCKED"));
}

FAgentRagdollElementReadback Element(const FName Shape, const FTransform& Place)
{
	FAgentRagdollElementReadback Read;
	Read.Shape = Shape;
	Read.Center = Place.GetLocation();
	Read.Axis = Place.GetUnitAxis(EAxis::Z);
	return Read;
}
}

FAgentRagdollReadback UAgentReadbackLibrary::GetRagdoll(USkeletalMesh* Mesh)
{
	FAgentRagdollReadback Read;
	if (!Mesh || !Mesh->GetPhysicsAsset())
	{
		UE_LOG(LogAgentReadback, Warning, TEXT("GetRagdoll: %s"), Mesh ? TEXT("the mesh has no physics asset") : TEXT("the mesh is None"));
		return Read;
	}
	const FReferenceSkeleton& Skeleton = Mesh->GetRefSkeleton();
	// A bone at rest in component space (a body on a bone the mesh lacks: at the origin).
	auto Rest = [&Skeleton](FName Bone)
	{
		const int32 Index = Skeleton.FindBoneIndex(Bone);
		return Index == INDEX_NONE ? FTransform::Identity : FAnimationRuntime::GetComponentSpaceTransformRefPose(Skeleton, Index);
	};
	const UPhysicsAsset* Asset = Mesh->GetPhysicsAsset();
	for (const TObjectPtr<USkeletalBodySetup>& Setup : Asset->SkeletalBodySetups)
	{
		if (!Setup)
		{
			continue;
		}
		FAgentRagdollBodyReadback& Body = Read.Bodies.AddDefaulted_GetRef();
		Body.Bone = Setup->BoneName;
		Body.Mass = Setup->DefaultInstance.bOverrideMass ? Setup->DefaultInstance.GetMassOverride() : -1.0f;
		// Sizes as the asset holds them, scaled as Unreal scales them by the bone's scale at rest: a capsule's
		// radius by the larger of X and Y and its length by Z (GetScaledRadius), a box by each axis. Not Unreal's
		// run-time floors (0.1 cm), so a sphere-like capsule reads length 0.
		const FTransform Bone = Rest(Setup->BoneName);
		const FVector Scale = Bone.GetScale3D().GetAbs();
		for (const FKSphylElem& Capsule : Setup->AggGeom.SphylElems)
		{
			FAgentRagdollElementReadback& Shape = Body.Elements.Add_GetRef(Element(TEXT("CAPSULE"), Capsule.GetTransform() * Bone));
			Shape.Radius = static_cast<float>(Capsule.Radius * FMath::Max(Scale.X, Scale.Y));
			Shape.Length = static_cast<float>(Capsule.Length * Scale.Z);
		}
		for (const FKBoxElem& Box : Setup->AggGeom.BoxElems)
		{
			FAgentRagdollElementReadback& Shape = Body.Elements.Add_GetRef(Element(TEXT("BOX"), Box.GetTransform() * Bone));
			Shape.Size = FVector(Box.X, Box.Y, Box.Z) * Scale;
			Shape.Radius = static_cast<float>(Shape.Size.X / 2.0);
			Shape.Length = static_cast<float>(Shape.Size.Z - Shape.Size.X);
		}
	}
	for (const TObjectPtr<UPhysicsConstraintTemplate>& Template : Asset->ConstraintSetup)
	{
		if (!Template)
		{
			continue;
		}
		const FConstraintInstance& Instance = Template->DefaultInstance;
		FAgentRagdollJointReadback& Joint = Read.Joints.AddDefaulted_GetRef();
		Joint.Bone = Instance.ConstraintBone1;
		Joint.Parent = Instance.ConstraintBone2;
		Joint.Swing1Motion = MotionName(Instance.GetAngularSwing1Motion());
		Joint.Swing2Motion = MotionName(Instance.GetAngularSwing2Motion());
		Joint.TwistMotion = MotionName(Instance.GetAngularTwistMotion());
		Joint.Swing1Limit = Instance.GetAngularSwing1Limit();
		Joint.Swing2Limit = Instance.GetAngularSwing2Limit();
		Joint.TwistLimit = Instance.GetAngularTwistLimit();
		const FTransform Child = Instance.GetRefFrame(EConstraintFrame::Frame1) * Rest(Instance.ConstraintBone1);
		const FTransform Parent = Instance.GetRefFrame(EConstraintFrame::Frame2) * Rest(Instance.ConstraintBone2);
		// The parent's frame in the child's: the shorter way round, as a rotation vector in degrees.
		FQuat Offset = Child.GetRotation().Inverse() * Parent.GetRotation();
		if (Offset.W < 0.0)
		{
			Offset = FQuat(-Offset.X, -Offset.Y, -Offset.Z, -Offset.W);
		}
		Joint.Offset = FMath::RadiansToDegrees(Offset.ToRotationVector());
		Joint.Position = Child.GetLocation();
		Joint.ParentPosition = Parent.GetLocation();
		Joint.TwistAxis = Child.GetUnitAxis(EAxis::X);
		Joint.Swing1Axis = Child.GetUnitAxis(EAxis::Z);
	}
	return Read;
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
	if (const UTexture2D* Texture2D = Cast<UTexture2D>(Texture); Texture2D && Texture2D->IsCurrentlyVirtualTextured())
	{
		// CalcTextureMemorySizeEnum gives a virtual texture 0 (its pages live in a shared pool): a budget wants the
		// data the pool streams from. CalcTextureMemorySize is not exported; its streaming override is, by vtable.
		const UStreamableRenderAsset* Asset = Texture2D;
		return static_cast<int64>(Asset->CalcCumulativeLODSize(Texture2D->GetNumMips()));
	}
	return static_cast<int64>(Texture->CalcTextureMemorySizeEnum(TMC_AllMips));
}

bool UAgentReadbackLibrary::IsHLODRelevant(AActor* Actor)
{
	if (!Actor)
	{
		UE_LOG(LogAgentReadback, Warning, TEXT("IsHLODRelevant: the actor is None"));
		return false;
	}
	return Actor->IsHLODRelevant();
}
