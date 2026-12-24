// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include "AgentMotionMatchingLibrary.generated.h"

class UAnimSequence;
class UPoseSearchDatabase;
class USkeleton;

/** A motion-matching database as Unreal holds it (MakeMotionDatabase's). */
USTRUCT(BlueprintType)
struct BLENDERAGENTMOTIONMATCHINGEDITOR_API FAgentMotionDatabaseReadback
{
	GENERATED_BODY()

	/** Its schema's path; empty for none. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|MotionMatching")
	FString Schema;

	/** The schema's channels, as "<kind> <bone> <time offset>" ("Position pelvis -0.40": its place 0.4 s before). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|MotionMatching")
	TArray<FString> Channels;

	/** Its animations' paths, in its order. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|MotionMatching")
	TArray<FString> Clips;

	/** The poses its index holds (0 when it has none). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|MotionMatching")
	int32 Poses = 0;

	/** Its index built (built now if it was not, and waited for). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|MotionMatching")
	bool bBuilt = false;
};

/** The pose a database's search found. */
USTRUCT(BlueprintType)
struct BLENDERAGENTMOTIONMATCHINGEDITOR_API FAgentPoseMatch
{
	GENERATED_BODY()

	/** Its index in the database's index; -1 when none was found. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|MotionMatching")
	int32 Pose = INDEX_NONE;

	/** The path of the animation it is of. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|MotionMatching")
	FString Clip;

	/** Its time in that animation, in seconds. */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|MotionMatching")
	float Time = 0.0f;

	/** Its cost (lower: nearer the query). */
	UPROPERTY(BlueprintReadOnly, Category = "BlenderAgent|MotionMatching")
	float Cost = 0.0f;
};

/** Motion-matching (PoseSearch) databases of BlenderAgent's clips. 5.9's Python can make neither: its schema and
 * database factories ask for their skeleton and schema in a dialog, a database's animations are no Python property,
 * and its index is built in C++ only. */
UCLASS()
class BLENDERAGENTMOTIONMATCHINGEDITOR_API UAgentMotionMatchingLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/**
	 * Skeleton's motion-matching database of Clips: PSS_<name>, a schema of Skeleton sampled 30 times a second
	 * matching each foot's place and velocity and the pelvis's path (its place 0.4 s and 0.2 s before and now, and
	 * its velocity), and PSD_<name>, a database of that schema searched by brute force, holding Clips, both in
	 * Skeleton's folder (name being Skeleton's name without a leading SK_ and a trailing _Skeleton). Its index is
	 * built and waited for. Assets already there are rebuilt so. The caller saves both.
	 *
	 * Nothing is made or changed, and None is returned with a warning (LogAgentMotionMatching), for: a skeleton that
	 * is None; no clips; a clip that is None or not of Skeleton; no feet; a pelvis or foot Skeleton has not got; or an
	 * asset of another kind at either path. None is returned with a warning, the assets made, when the index does not
	 * build.
	 */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|MotionMatching")
	static UPoseSearchDatabase* MakeMotionDatabase(USkeleton* Skeleton, const TArray<UAnimSequence*>& Clips, FName Pelvis,
		const TArray<FName>& Feet);

	/** Database as Unreal holds it, its index built if it was not. Empty, with a warning, for a database that is None. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|MotionMatching")
	static FAgentMotionDatabaseReadback ReadMotionDatabase(UPoseSearchDatabase* Database);

	/**
	 * The pose Database's search finds for Clip's pose at Time (seconds): a query built, as motion matching builds
	 * one from a character's pose history, from Clip's component-space pose over the 0.5 s up to Time (a looping
	 * clip's wrapped, any other's held at its start), the character not moving. Pose -1, with a warning, for: a
	 * database or clip that is None; a clip not of the database's skeleton; a time outside the clip; or a database
	 * whose index does not build.
	 */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|MotionMatching")
	static FAgentPoseMatch MatchPose(UPoseSearchDatabase* Database, UAnimSequence* Clip, float Time);
};
