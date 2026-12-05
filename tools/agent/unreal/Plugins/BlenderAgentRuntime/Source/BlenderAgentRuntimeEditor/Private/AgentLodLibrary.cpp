// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentLodLibrary.h"

#include "Engine/SkeletalMesh.h"
#include "Engine/SkinnedAssetCommon.h"

DEFINE_LOG_CATEGORY_STATIC(LogAgentLod, Log, All);

bool UAgentLodLibrary::SetScreenSizes(USkeletalMesh* Mesh, const TArray<float>& ScreenSizes)
{
	if (!Mesh)
	{
		UE_LOG(LogAgentLod, Warning, TEXT("SetScreenSizes: the mesh is None"));
		return false;
	}
	if (ScreenSizes.Num() != Mesh->GetLODNum())
	{
		UE_LOG(LogAgentLod, Warning, TEXT("SetScreenSizes: %s has %d LOD levels, not %d"), *Mesh->GetPathName(),
			Mesh->GetLODNum(), ScreenSizes.Num());
		return false;
	}
	for (const float Size : ScreenSizes)
	{
		if (!FMath::IsFinite(Size) || Size <= 0.0f)
		{
			UE_LOG(LogAgentLod, Warning, TEXT("SetScreenSizes: %s: screen size %f is not a number above 0"),
				*Mesh->GetPathName(), Size);
			return false;
		}
	}
	Mesh->Modify();
	for (int32 Index = 0; Index < ScreenSizes.Num(); ++Index)
	{
		Mesh->GetLODInfo(Index)->ScreenSize = FPerPlatformFloat(ScreenSizes[Index]);
	}
	Mesh->MarkPackageDirty();
	return true;
}
