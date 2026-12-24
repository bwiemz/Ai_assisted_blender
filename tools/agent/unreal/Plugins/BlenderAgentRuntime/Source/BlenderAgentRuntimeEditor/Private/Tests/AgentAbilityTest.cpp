// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentGameplayData.h"
#include "AgentTraversalAbility.h"
#include "AgentTestAbility.h"

#include "AbilitySystemComponent.h"
#include "Components/SceneComponent.h"
#include "Engine/World.h"
#include "GameFramework/Actor.h"
#include "Misc/AutomationTest.h"
#include "Tests/AutomationCommon.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace AgentAbilityTest
{
/** An actor in World at Location with an ability system (owner Owner, else itself; avatar itself) and, given Data, a
 * UAgentGameplayDataComponent holding it. */
AActor* Character(UWorld* World, const FVector& Location, UAgentGameplayData* Data, AActor* Owner = nullptr)
{
	AActor* Actor = World->SpawnActor<AActor>();
	USceneComponent* Root = NewObject<USceneComponent>(Actor, TEXT("Root"));
	Actor->SetRootComponent(Root);
	Root->RegisterComponent();
	Actor->SetActorLocation(Location);
	if (Data != nullptr)
	{
		UAgentGameplayDataComponent* Holder = NewObject<UAgentGameplayDataComponent>(Actor, TEXT("Gameplay"));
		Holder->GameplayData = Data;
		Holder->RegisterComponent();
	}
	UAbilitySystemComponent* Abilities = NewObject<UAbilitySystemComponent>(Actor, TEXT("Abilities"));
	Abilities->RegisterComponent();
	Abilities->InitAbilityActorInfo(Owner != nullptr ? Owner : Actor, Actor);
	return Actor;
}

/** Give Actor's ability system Ability and activate it: the instance it ran, or null if it could not activate. */
UAgentTraversalAbility* Activated(FAutomationTestBase& Test, AActor* Actor, TSubclassOf<UAgentTraversalAbility> Ability)
{
	UAbilitySystemComponent* Abilities = Actor->FindComponentByClass<UAbilitySystemComponent>();
	const FGameplayAbilitySpecHandle Handle = Abilities->GiveAbility(FGameplayAbilitySpec(Ability, 1));
	if (!Test.TestTrue(FString::Printf(TEXT("%s activates"), *Ability->GetName()), Abilities->TryActivateAbility(Handle)))
	{
		return nullptr;
	}
	const FGameplayAbilitySpec* Spec = Abilities->FindAbilitySpecFromHandle(Handle);
	Test.TestFalse(FString::Printf(TEXT("%s has ended"), *Ability->GetName()), Spec->IsActive());
	return Cast<UAgentTraversalAbility>(Spec->GetPrimaryInstance());
}

void Expect(FAutomationTestBase& Test, const UAgentTraversalAbility* Ran, const TCHAR* Words)
{
	if (Test.TestNotNull(TEXT("an instance"), Ran))
	{
		Test.TestTrue(FString::Printf(TEXT("'%s' says '%s'"), *Ran->LastTarget, Words), Ran->LastTarget.Contains(Words));
	}
}
} // namespace AgentAbilityTest

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentAbilityTargetTest, "BlenderAgent.Abilities.Target",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentAbilityTargetTest::RunTest(const FString& Parameters)
{
	using namespace AgentAbilityTest;
	UAgentGameplayData* Data = NewObject<UAgentGameplayData>(GetTransientPackage(), NAME_None, RF_Transient);
	FAgentLedge Wall;
	Wall.Object = TEXT("Wall");
	Wall.Start = FVector(0.0, 0.0, 100.0);
	Wall.End = FVector(200.0, 0.0, 100.0);
	FAgentVault Crate;
	Crate.Object = TEXT("Crate");
	Crate.Start = FVector(0.0, 300.0, 80.0);
	Crate.End = FVector(0.0, 400.0, 80.0);
	Crate.Height = 80.0;
	FAgentGrapplePoint Anchor;
	Anchor.Position = FVector(500.0, 0.0, 600.0);
	Data->Ledges = {Wall};
	Data->Vaults = {Crate};
	Data->GrapplePoints = {Anchor};

	FTestWorldWrapper Wrapper;
	if (!TestTrue(TEXT("a test world"), Wrapper.CreateTestWorld(EWorldType::Game)) || !Wrapper.BeginPlayInTestWorld())
	{
		return false;
	}
	UWorld* World = Wrapper.GetTestWorld();
	// Each ability finds its target near its avatar in the owner's data, says so, keeps it, and ends.
	const UAgentTraversalAbility* Grabbed = Activated(*this, Character(World, FVector(100.0, -50.0, 120.0), Data),
		UAgentAbility_LedgeGrab::StaticClass());
	Expect(*this, Grabbed, TEXT("ledge on Wall"));
	if (const UAgentAbility_LedgeGrab* Grab = Cast<UAgentAbility_LedgeGrab>(Grabbed))
	{
		TestEqual(TEXT("the ledge kept"), Grab->Ledge.Object, FString(TEXT("Wall")));
		TestEqual(TEXT("its start kept"), Grab->Ledge.Start, Wall.Start);
		TestEqual(TEXT("its end kept"), Grab->Ledge.End, Wall.End);
	}
	const UAgentTraversalAbility* Vaulted = Activated(*this, Character(World, FVector(50.0, 350.0, 0.0), Data),
		UAgentAbility_Vault::StaticClass());
	Expect(*this, Vaulted, TEXT("vault on Crate"));
	if (const UAgentAbility_Vault* Vault = Cast<UAgentAbility_Vault>(Vaulted))
	{
		TestEqual(TEXT("the vault kept"), Vault->Vault.Object, FString(TEXT("Crate")));
		TestEqual(TEXT("its height kept"), Vault->Vault.Height, 80.0);
	}
	const UAgentTraversalAbility* Grappled = Activated(*this, Character(World, FVector(480.0, 50.0, 600.0), Data),
		UAgentAbility_Grapple::StaticClass());
	Expect(*this, Grappled, TEXT("grapple point at (500, 0, 600)"));
	if (const UAgentAbility_Grapple* Grapple = Cast<UAgentAbility_Grapple>(Grappled))
	{
		TestEqual(TEXT("the grapple point kept"), Grapple->GrapplePoint.Position, Anchor.Position);
	}
	// Nothing near: it says so, keeps none, and ends.
	const UAgentTraversalAbility* Missed = Activated(*this, Character(World, FVector(5000.0, 0.0, 0.0), Data),
		UAgentAbility_LedgeGrab::StaticClass());
	Expect(*this, Missed, TEXT("no ledge within 200 cm"));
	if (const UAgentAbility_LedgeGrab* Grab = Cast<UAgentAbility_LedgeGrab>(Missed))
	{
		TestTrue(TEXT("no ledge kept"), Grab->Ledge.Object.IsEmpty());
	}
	// The data from the avatar when the owner holds none.
	AActor* Player = Character(World, FVector(5000.0, 5000.0, 0.0), nullptr);
	Expect(*this, Activated(*this, Character(World, FVector(100.0, -50.0, 120.0), Data, Player),
		UAgentAbility_LedgeGrab::StaticClass()), TEXT("ledge on Wall"));
	// No data anywhere.
	Expect(*this, Activated(*this, Player, UAgentAbility_Vault::StaticClass()), TEXT("no gameplay data"));
	// A Blueprint subclass's ActivateAbility event takes over once a target is found, LastTarget set: the ability
	// stays active for it to move the avatar and end. With nothing found the ability ends as before.
	AActor* Climber = Character(World, FVector(100.0, -50.0, 120.0), Data);
	UAbilitySystemComponent* Abilities = Climber->FindComponentByClass<UAbilitySystemComponent>();
	const FGameplayAbilitySpecHandle Handle =
		Abilities->GiveAbility(FGameplayAbilitySpec(UAgentTestScriptedLedgeGrab::StaticClass(), 1));
	TestTrue(TEXT("the scripted ledge grab activates"), Abilities->TryActivateAbility(Handle));
	const FGameplayAbilitySpec* Spec = Abilities->FindAbilitySpecFromHandle(Handle);
	if (TestNotNull(TEXT("its spec"), Spec))
	{
		TestTrue(TEXT("its Blueprint has it: still active"), Spec->IsActive());
		const UAgentAbility_LedgeGrab* Scripted = Cast<UAgentAbility_LedgeGrab>(Spec->GetPrimaryInstance());
		Expect(*this, Scripted, TEXT("ledge on Wall"));
		// Its ActivateAbility event reads the ledge itself, not only LastTarget's words.
		if (Scripted != nullptr)
		{
			TestEqual(TEXT("the event's ledge"), Scripted->Ledge.Object, FString(TEXT("Wall")));
			TestEqual(TEXT("the event's ledge's end"), Scripted->Ledge.End, Wall.End);
		}
	}
	Abilities->CancelAllAbilities();
	Expect(*this, Activated(*this, Character(World, FVector(5000.0, 0.0, 0.0), Data),
		UAgentTestScriptedLedgeGrab::StaticClass()), TEXT("no ledge within 200 cm"));
	Wrapper.EndPlayInTestWorld();
	Wrapper.DestroyTestWorld(false);
	// The test ability is the editor module's: a packaged game, which has no editor modules, does not carry it.
	TestEqual(TEXT("the test ability's module"), UAgentTestScriptedLedgeGrab::StaticClass()->GetOutermost()->GetName(),
		FString(TEXT("/Script/BlenderAgentRuntimeEditor")));
	return true;
}

#endif
