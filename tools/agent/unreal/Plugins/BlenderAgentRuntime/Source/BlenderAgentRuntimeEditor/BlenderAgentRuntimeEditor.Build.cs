// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

using UnrealBuildTool;

public class BlenderAgentRuntimeEditor : ModuleRules
{
	public BlenderAgentRuntimeEditor(ReadOnlyTargetRules Target) : base(Target)
	{
		// No precompiled headers: a shared PCH would be the engine's, which this build only reads.
		PCHUsage = PCHUsageMode.NoPCHs;
		PublicDependencyModuleNames.AddRange(new string[]
		{
			"Core", "CoreUObject", "Engine", "AnimGraph", "AnimGraphRuntime", "BlenderAgentRuntime",
		});
		PrivateDependencyModuleNames.AddRange(new string[]
		{
			"BlueprintGraph", "UnrealEd", "MeshDescription", "StaticMeshDescription", "Json", "PhysicsUtilities",
		});
	}
}
