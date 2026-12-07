// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

using UnrealBuildTool;

public class BlenderAgentMotionMatchingEditor : ModuleRules
{
	public BlenderAgentMotionMatchingEditor(ReadOnlyTargetRules Target) : base(Target)
	{
		// No precompiled headers: a shared PCH would be the engine's, which this build only reads.
		PCHUsage = PCHUsageMode.NoPCHs;
		PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "PoseSearch" });
		PrivateDependencyModuleNames.AddRange(new string[]
		{
			"UnrealEd", "AssetRegistry", "Chooser", "AnimationCore",
			// A clip's component-space pose at a time (UAnimPoseExtensions), for MatchPose's query.
			"AnimationBlueprintLibrary",
		});
	}
}
