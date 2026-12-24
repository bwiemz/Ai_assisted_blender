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
			// The physics test's asset class permission list (FPhysicsAssetUtils::CanCreateConstraints reads it).
			"AssetTools",
			// Cloth from BlenderAgent's masks (AgentClothLibrary) and its readback.
			"ClothingSystemRuntimeCommon", "ClothingSystemRuntimeInterface", "ClothingSystemEditorInterface",
			"SkeletalMeshEditor", "ChaosCloth",
			// The automation tests' skinned mesh, built from a mesh description.
			"SkeletalMeshDescription", "SkeletalMeshUtilitiesCommon", "AnimationCore",
			"AssetRegistry",
			// Effects (AgentFxLibrary): Niagara's external edit utilities, and JSON in and out.
			"Niagara", "NiagaraCore", "NiagaraEditor", "JsonUtilities",
			// PCG generation (AgentPCGLibrary).
			"PCG",
			// The gameplay and vehicle factories, and the vehicle test's Chaos component.
			"ChaosVehicles",
			// The abilities test and its test ability (here, an editor module, so that a packaged game has neither).
			"BlenderAgentAbilities", "GameplayAbilities", "GameplayTags", "GameplayTasks",
		});
	}
}
