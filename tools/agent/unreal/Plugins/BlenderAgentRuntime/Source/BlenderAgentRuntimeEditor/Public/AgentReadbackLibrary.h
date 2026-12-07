// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include "AgentReadbackLibrary.generated.h"

class AActor;
class UPhysicsAsset;
class USkeletalMesh;
class UStaticMesh;
class UTexture;

/** Collision shapes, by kind: of a static mesh's simple collision or of one physics body. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIMEEDITOR_API FAgentShapeCounts
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	int32 Spheres = 0;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	int32 Boxes = 0;

	/** Capsules (sphyls) and tapered capsules. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	int32 Capsules = 0;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	int32 Convexes = 0;
};

/** One body of a physics asset: its bone and its shapes. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIMEEDITOR_API FAgentBodyReadback
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FName Bone;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FAgentShapeCounts Shapes;
};

/** One LOD level of a mesh as the engine holds it. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIMEEDITOR_API FAgentLevelReadback
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	int32 Triangles = 0;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	int32 Vertices = 0;

	/** Whether Min and Max hold the level's bounds (false when its positions cannot be read). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	bool bHasBounds = false;

	/** The lowest corner of the level's positions, in the mesh's space (centimetres). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FVector Min = FVector::ZeroVector;

	/** The highest corner of the level's positions, in the mesh's space (centimetres). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FVector Max = FVector::ZeroVector;

	/** The morph targets with data on this level, by name in lexical order. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	TArray<FName> MorphTargets;

	/** The screen size the engine switches to this level at (its default, not a platform's): a static mesh's
	 * LOD settings (its source model's, which a cook builds the render data from) unless it computes them,
	 * a skeletal mesh's LOD info. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	float ScreenSize = 0.0f;

	/** A static mesh's screen size in the editor's render data (0 for a skeletal mesh). Unreal 5.9 leaves it
	 * 0 after an Interchange import with custom LODs; kept as evidence, not compared. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	float RenderScreenSize = 0.0f;

	/** The material slot of each section the engine draws on this level, in order, as its scene proxy resolves
	 * it: a static mesh's render sections' slots; a skeletal mesh's render sections' through the LOD's material
	 * map (an entry that is no slot, INDEX_NONE among them, keeps the section's own). Disabled and empty
	 * sections are left out, as the renderer skips them; empty without render data. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	TArray<int32> Slots;
};

/** One bone of a skeletal mesh's reference skeleton and its parent (None for a root). */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIMEEDITOR_API FAgentBoneReadback
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FName Name;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FName Parent;
};

/** One socket of a mesh: its name, its bone (None on a static mesh) and its place relative to it. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIMEEDITOR_API FAgentSocketReadback
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FName Name;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FName Bone;

	/** Relative to the bone (a skeletal mesh's) or to the mesh (a static mesh's), in centimetres. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FVector Location = FVector::ZeroVector;
};

/** What an imported mesh holds, for BlenderAgent's engine round-trip (tools/agent/unreal/roundtrip.py) and
 * performance report (perf.py): the engine's Python reads neither a skeletal mesh's levels and their screen sizes
 * nor which levels a morph target has data on, nor a physics asset's bodies, nor a static mesh's collision by
 * shape or its sockets, nor a texture's size with all its mips, nor how the renderer resolves a section's
 * slot, nor whether an actor goes into HLODs. */
UCLASS()
class BLENDERAGENTRUNTIMEEDITOR_API UAgentReadbackLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Each LOD level of Mesh, a static or skeletal mesh, level 0 first. A static mesh's triangles and vertices
	 * are its render data's; its bounds are its imported positions' (its source mesh description), else its
	 * render data's when those are kept on the CPU. A skeletal mesh's are its imported model's (enabled
	 * sections only), with the morph targets that have data on each level. Each level's screen size is its
	 * LOD settings' (static) or LOD info's (skeletal). Empty, with a warning, for None, another kind of
	 * object, or a mesh with no render data or imported model. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Readback")
	static TArray<FAgentLevelReadback> GetLevels(UObject* Mesh);

	/** Mesh's sockets in order: a static mesh's, or a skeletal mesh's own then its skeleton's (as the engine
	 * finds them). Empty, with a warning, for None or another kind of object. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Readback")
	static TArray<FAgentSocketReadback> GetSockets(UObject* Mesh);

	/** Mesh's simple collision, by shape (all zero, with a warning, for None or a mesh with no body setup). */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Readback")
	static FAgentShapeCounts GetCollision(UStaticMesh* Mesh);

	/** PhysicsAsset's bodies in order: each one's bone and shapes (empty, with a warning, for None). */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Readback")
	static TArray<FAgentBodyReadback> GetBodies(UPhysicsAsset* PhysicsAsset);

	/** Mesh's reference skeleton in order, each bone with its parent (empty, with a warning, for None). */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Readback")
	static TArray<FAgentBoneReadback> GetBones(USkeletalMesh* Mesh);

	/** The bytes Texture takes with every mip loaded, for the running platform's format (5.9's Python reads only
	 * the mips resident now, which streaming decides). Finishes the texture's compilation first. A virtual 2D
	 * texture counts its whole size too (Unreal's own count gives it 0, its pages being in a shared pool); 0 is
	 * Unreal's answer for a size it cannot work out; -1, with a warning, for None. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Readback")
	static int64 GetTextureMemory(UTexture* Texture);

	/** Whether Unreal's HLOD builds take Actor (AActor::IsHLODRelevant, not reachable from 5.9's Python): never a
	 * skinned mesh's actor; a static mesh's unless it or its component is excluded or movable. False, with a
	 * warning, for None. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Readback")
	static bool IsHLODRelevant(AActor* Actor);
};
