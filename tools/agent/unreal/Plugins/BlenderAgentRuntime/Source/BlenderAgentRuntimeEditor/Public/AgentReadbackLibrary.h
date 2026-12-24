// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include "AgentReadbackLibrary.generated.h"

class AActor;
class UAnimSequenceBase;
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

/** One shape of a ragdoll body, in its skeletal mesh's component space at rest (centimetres), its sizes as Unreal
 * scales them by its bone's scale at rest. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIMEEDITOR_API FAgentRagdollElementReadback
{
	GENERATED_BODY()

	/** CAPSULE or BOX (the shapes a ragdoll JSON holds; a body's other shapes are only counted). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FName Shape;

	/** A capsule's radius; half a box's size along its X. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	float Radius = 0.0f;

	/** A capsule's segment, between its two spheres' centres; a box's size along its Z less its size along X. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	float Length = 0.0f;

	/** A box's size along its X, Y and Z; zero for a capsule. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FVector Size = FVector::ZeroVector;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FVector Center = FVector::ZeroVector;

	/** The shape's Z axis, along which a capsule lies. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FVector Axis = FVector::ZeroVector;
};

/** One body of a skeletal mesh's physics asset, for its ragdoll. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIMEEDITOR_API FAgentRagdollBodyReadback
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FName Bone;

	/** Its mass in kilograms when set (its body instance's mass override); -1 when Unreal works it out. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	float Mass = -1.0f;

	/** Its capsules, then its boxes. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	TArray<FAgentRagdollElementReadback> Elements;
};

/** One constraint of a skeletal mesh's physics asset, in its component space at rest (centimetres, degrees). */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIMEEDITOR_API FAgentRagdollJointReadback
{
	GENERATED_BODY()

	/** The child's bone (the constraint's first). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FName Bone;

	/** The parent's bone (the constraint's second). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FName Parent;

	/** FREE, LIMITED or LOCKED: about the child frame's Z axis. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FName Swing1Motion;

	/** About its Y axis. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FName Swing2Motion;

	/** About its X axis. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FName TwistMotion;

	/** Each limit, either way of the frames' alignment. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	float Swing1Limit = 0.0f;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	float Swing2Limit = 0.0f;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	float TwistLimit = 0.0f;

	/** The parent's frame turned from the child's at rest, as a rotation vector in degrees on the child frame's
	 * X (twist), Y (swing 2) and Z (swing 1): each limit's range is centred there. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FVector Offset = FVector::ZeroVector;

	/** The child's frame's origin. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FVector Position = FVector::ZeroVector;

	/** The parent's frame's origin (the same place, for a joint that holds at rest). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FVector ParentPosition = FVector::ZeroVector;

	/** The child frame's X axis. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FVector TwistAxis = FVector::ZeroVector;

	/** The child frame's Z axis. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FVector Swing1Axis = FVector::ZeroVector;
};

/** A skeletal mesh's ragdoll: its physics asset's bodies and constraints, in order. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIMEEDITOR_API FAgentRagdollReadback
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	TArray<FAgentRagdollBodyReadback> Bodies;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	TArray<FAgentRagdollJointReadback> Joints;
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

/** One clothing asset of a skeletal mesh: the section it is bound to, its simulation mesh and masks, and the Chaos
 * settings BlenderAgent's presets set. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIMEEDITOR_API FAgentClothReadback
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FString Name;

	/** The LOD and section it is bound to (INDEX_NONE for both when it is bound to none). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	int32 Lod = INDEX_NONE;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	int32 Section = INDEX_NONE;

	/** The material slot of that section, as the renderer resolves it (None when unbound). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FName Material;

	/** Its first LOD's simulation mesh: the section's vertices (welded), in component space at rest, centimetres. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	TArray<FVector> Vertices;

	/** Each vertex's max distance, backstop distance and backstop radius, in centimetres (empty for a mask the
	 * simulation mesh has not got). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	TArray<float> MaxDistance;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	TArray<float> BackstopDistance;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	TArray<float> BackstopRadius;

	/** Its Chaos cloth config's edge and bending stiffness (their low values), damping and gravity scale (each
	 * -1 when it has no Chaos config). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	float EdgeStiffness = -1.0f;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	float BendingStiffness = -1.0f;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	float Damping = -1.0f;

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	float GravityScale = -1.0f;
};

/** How far a skeletal mesh's post-process Anim Blueprint moved one bone in a play. */
USTRUCT(BlueprintType)
struct BLENDERAGENTRUNTIMEEDITOR_API FAgentBoneMotionReadback
{
	GENERATED_BODY()

	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	FName Bone;

	/** The farthest it got from where the animation alone put it, in the component's space, centimetres. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|Readback")
	float MaxDisplacement = 0.0f;
};

/** What an imported mesh holds, for BlenderAgent's engine round-trip (tools/agent/unreal/roundtrip.py) and
 * performance report (perf.py): the engine's Python reads neither a skeletal mesh's levels and their screen sizes
 * nor which levels a morph target has data on, nor a physics asset's bodies and constraints, nor a static mesh's collision by
 * shape or its sockets, nor a texture's size with all its mips, nor how the renderer resolves a section's
 * slot, nor whether an actor goes into HLODs, nor a clothing asset's binding and masks, nor what a
 * post-process Anim Blueprint does when played. */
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

	/** Mesh's physics asset as a ragdoll: each body's mass and capsules and boxes, each constraint's bones, motions,
	 * limits and frames, placed by Mesh's reference pose in its component space at rest (5.9's Python reaches
	 * neither list). Empty, with a warning, for None or a mesh with no physics asset. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Readback")
	static FAgentRagdollReadback GetRagdoll(USkeletalMesh* Mesh);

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

	/** Mesh's clothing assets in order (empty, with a warning, for None). */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Readback")
	static TArray<FAgentClothReadback> GetCloth(USkeletalMesh* Mesh);

	/**
	 * Every bone of Mesh, in order, with the farthest Mesh's post-process Anim Blueprint moved it while Mesh
	 * played Animation (looping; its reference pose for None) for Seconds at 60 updates a second, cloth
	 * simulation off: the distance between its place in a component running the post-process Anim Blueprint and
	 * in one with it disabled, ticked alike in a preview world. Empty, with a warning, for a mesh that is None or
	 * has no post-process Anim Blueprint, or Seconds not above 0 or above 60.
	 */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Readback")
	static TArray<FAgentBoneMotionReadback> PlayPostProcess(USkeletalMesh* Mesh, UAnimSequenceBase* Animation,
		float Seconds);
};
