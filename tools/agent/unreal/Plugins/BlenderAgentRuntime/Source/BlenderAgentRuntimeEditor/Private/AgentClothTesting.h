// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

/** A failure of Unreal's for UAgentClothLibrary::CreateClothFromMask to meet, asked for by BlenderAgent.Cloth.Fail:
 * Unreal's own fail only on input the library refuses first. Never asked for outside the automation tests.
 * Include it after CoreMinimal.h (which defines WITH_DEV_AUTOMATION_TESTS); without it NextFailure is not declared,
 * and its definition and the tests do not compile. */
namespace AgentClothTesting
{
enum class EFailure
{
	None,
	/** Unreal's clothing asset factory makes none, leaving the asset it began in the mesh (as a failed
	 * ImportToLodInternal does). */
	Factory,
	/** Unreal's AssignClothingToSection refuses the new clothing (it is bound at a LOD it does not have). */
	Bind,
};

#if defined(WITH_DEV_AUTOMATION_TESTS) && WITH_DEV_AUTOMATION_TESTS
/** The failure the next section CreateClothFromMask makes clothing for meets. */
extern EFailure NextFailure;
#endif

/** Whether the failure asked for is Failure, which is then no longer asked for. Always false outside the automation
 * tests. */
inline bool Take([[maybe_unused]] EFailure Failure)
{
#if defined(WITH_DEV_AUTOMATION_TESTS) && WITH_DEV_AUTOMATION_TESTS
	if (NextFailure == Failure)
	{
		NextFailure = EFailure::None;
		return true;
	}
#endif
	return false;
}
} // namespace AgentClothTesting
