// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

using UnrealBuildTool;

public class BlenderAgentRuntime : ModuleRules
{
	public BlenderAgentRuntime(ReadOnlyTargetRules Target) : base(Target)
	{
		// No precompiled headers: a shared PCH would be the engine's, which this build only reads.
		PCHUsage = PCHUsageMode.NoPCHs;
		// PCG: the Agent JSON node (UPCGAgentJsonSettings), a PCG settings class.
		PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "AnimGraphRuntime", "PCG" });
		PrivateDependencyModuleNames.AddRange(new string[] { "Json" });
	}
}
