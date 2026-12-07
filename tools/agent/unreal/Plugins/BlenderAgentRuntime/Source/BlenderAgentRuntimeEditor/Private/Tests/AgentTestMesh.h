// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"

#if WITH_DEV_AUTOMATION_TESTS

class UAnimSequence;
class USkeletalMesh;
class USkeleton;

namespace AgentTest
{
/**
 * A skinned skeletal mesh built as Unreal builds an imported one (from a mesh description, render data and
 * all), named Name in a new package of its own under /Temp/BlenderAgentTest, with a skeleton of its own.
 *
 * - Bones: root at the origin; hair_01 at (0, 0, 150), hair_02 10 cm along +X from it, hair_tip 10 cm along +X
 *   from that (a chain held out level, which gravity would bend).
 * - Slot Body: one quad from (-10, 0, 125) to (10, 0, 105), on root.
 * - Slot Skirt: a 4 x 4 grid of points 10 cm apart from (-15, 0, 100) to (15, 0, 70) (SkirtPoints), on root.
 * - Slot Hair: a strip from (0, 0, 155) to (20, 0, 145), each column on the hair bone at its place.
 * - Slot Tiny: one quad 0.005 cm across at (40, 0, 100) (TinyPoints), on root: triangles too small for cloth.
 *
 * None, with the converter's error logged, if Unreal could not build it.
 */
USkeletalMesh* MakeSkinnedMesh(const FString& Name);

/** The Skirt slot's points, in centimetres, row by row from the top, each row from -X to +X. */
TArray<FVector> SkirtPoints();

/** The Hair slot's points, in centimetres, row by row from the top, each row from -X to +X. */
TArray<FVector> HairPoints();

/** The Tiny slot's points, in centimetres. */
TArray<FVector> TinyPoints();

/**
 * A looping 1 s animation of Skeleton (a skeleton MakeSkinnedMesh made) at 30 frames a second, named Name in a new
 * package beside Skeleton's: hair_tip swings Swing cm along +X and back (Swing * sin(2 pi t) from its rest), every
 * other bone at rest.
 */
UAnimSequence* MakeClip(USkeleton* Skeleton, const FString& Name, double Swing);
} // namespace AgentTest

#endif
