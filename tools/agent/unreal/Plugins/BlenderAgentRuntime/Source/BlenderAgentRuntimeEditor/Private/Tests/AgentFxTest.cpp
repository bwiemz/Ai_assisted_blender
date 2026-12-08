// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentFxLibrary.h"
#include "Dom/JsonObject.h"
#include "Misc/AutomationTest.h"
#include "NiagaraEmitter.h"
#include "NiagaraSpriteRendererProperties.h"
#include "NiagaraSystem.h"
#include "NiagaraSystemFactoryNew.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "UObject/Package.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace
{
const TCHAR* const MinimalEmitter = TEXT("/Niagara/DefaultAssets/Templates/Emitters/Minimal.Minimal");
const TCHAR* const Stacks[] = {
	TEXT("EmitterSpawnScript"), TEXT("EmitterUpdateScript"), TEXT("ParticleSpawnScript"), TEXT("ParticleUpdateScript")};

/** An empty system, as the editor's "new system" makes one, in the transient package. */
UNiagaraSystem* MakeSystem()
{
	UNiagaraSystem* System = NewObject<UNiagaraSystem>(GetTransientPackage(), NAME_None, RF_Transient | RF_Transactional);
	UNiagaraSystemFactoryNew::InitializeSystem(System, true);
	return System;
}

TSharedPtr<FJsonObject> Parse(const FString& Text)
{
	TSharedPtr<FJsonObject> Object;
	TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Text);
	FJsonSerializer::Deserialize(Reader, Object);
	return Object;
}

bool Ok(const FString& Result)
{
	const TSharedPtr<FJsonObject> Object = Parse(Result);
	bool bOk = false;
	return Object.IsValid() && Object->TryGetBoolField(TEXT("ok"), bOk) && bOk;
}

/** The first emitter's first float input that a local value can set: its stack, module and name. */
bool FirstFloatInput(const TSharedPtr<FJsonObject>& Read, FString& Script, FString& Module, FString& Input)
{
	const TArray<TSharedPtr<FJsonValue>>* Emitters = nullptr;
	if (!Read.IsValid() || !Read->TryGetArrayField(TEXT("emitters"), Emitters) || Emitters->IsEmpty())
	{
		return false;
	}
	const TSharedPtr<FJsonObject>* Scripts = nullptr;
	if (!(*Emitters)[0]->AsObject()->TryGetObjectField(TEXT("scripts"), Scripts))
	{
		return false;
	}
	for (const TCHAR* Stack : Stacks)
	{
		const TArray<TSharedPtr<FJsonValue>>* Modules = nullptr;
		if (!(*Scripts)->TryGetArrayField(Stack, Modules))
		{
			continue;
		}
		for (const TSharedPtr<FJsonValue>& ModuleValue : *Modules)
		{
			const TSharedPtr<FJsonObject> ModuleObject = ModuleValue->AsObject();
			for (const TSharedPtr<FJsonValue>& InputValue : ModuleObject->GetArrayField(TEXT("inputs")))
			{
				const TSharedPtr<FJsonObject> InputObject = InputValue->AsObject();
				const TSharedPtr<FJsonObject>* Value = nullptr;
				if (InputObject->GetBoolField(TEXT("editable")) && !InputObject->GetBoolField(TEXT("dynamic"))
					&& !InputObject->GetBoolField(TEXT("static_switch"))
					&& InputObject->TryGetObjectField(TEXT("value"), Value)
					&& (*Value)->GetStringField(TEXT("kind")) == TEXT("NiagaraFloat"))
				{
					Script = Stack;
					Module = ModuleObject->GetStringField(TEXT("module"));
					Input = InputObject->GetStringField(TEXT("name"));
					return true;
				}
			}
		}
	}
	return false;
}

/** Input Input of module Module in stack Script of the first emitter, as Read gives it. */
TSharedPtr<FJsonObject> InputJson(const TSharedPtr<FJsonObject>& Read, const FString& Script, const FString& Module,
	const FString& Input)
{
	const TSharedPtr<FJsonObject> Emitter = Read->GetArrayField(TEXT("emitters"))[0]->AsObject();
	for (const TSharedPtr<FJsonValue>& ModuleValue : Emitter->GetObjectField(TEXT("scripts"))->GetArrayField(Script))
	{
		if (ModuleValue->AsObject()->GetStringField(TEXT("module")) != Module)
		{
			continue;
		}
		for (const TSharedPtr<FJsonValue>& InputValueJson : ModuleValue->AsObject()->GetArrayField(TEXT("inputs")))
		{
			if (InputValueJson->AsObject()->GetStringField(TEXT("name")) == Input)
			{
				return InputValueJson->AsObject();
			}
		}
	}
	return nullptr;
}

/** The value of input Input of module Module in stack Script of the first emitter, as Read gives it. */
TSharedPtr<FJsonObject> InputValue(const TSharedPtr<FJsonObject>& Read, const FString& Script, const FString& Module,
	const FString& Input)
{
	const TSharedPtr<FJsonObject> Found = InputJson(Read, Script, Module, Input);
	return Found.IsValid() ? Found->GetObjectField(TEXT("value")) : nullptr;
}

FString InputEdit(const FString& Script, const FString& Module, const FString& Input, const FString& Value)
{
	return FString::Printf(TEXT("[{\"op\": \"input\", \"emitter\": \"Probe\", \"script\": \"%s\", \"module\": \"%s\", "
		"\"input\": [\"%s\"], %s}]"), *Script, *Module, *Input, *Value);
}

FString AddProbe()
{
	return FString::Printf(TEXT("[{\"op\": \"add_emitter\", \"template\": \"%s\", \"name\": \"Probe\"}]"), MinimalEmitter);
}
} // namespace

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentFxEditTest, "BlenderAgent.Fx.Edit",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentFxEditTest::RunTest(const FString& Parameters)
{
	TestFalse(TEXT("no system: refused"), Ok(UAgentFxLibrary::EditFxSystem(nullptr, TEXT("[]"))));
	TestEqual(TEXT("no system: nothing read"), UAgentFxLibrary::ReadFxSystem(nullptr), FString());
	UNiagaraSystem* System = MakeSystem();
	TestFalse(TEXT("no JSON list: refused"), Ok(UAgentFxLibrary::EditFxSystem(System, TEXT("{\"op\": \"clear\"}"))));
	TestFalse(TEXT("an unknown operation: refused"),
		Ok(UAgentFxLibrary::EditFxSystem(System, TEXT("[{\"op\": \"explode\"}]"))));
	TestEqual(TEXT("refusals change nothing"), System->GetEmitterHandles().Num(), 0);

	const FString Added = UAgentFxLibrary::EditFxSystem(System, AddProbe());
	if (!TestTrue(FString::Printf(TEXT("the template is added: %s"), *Added), Ok(Added)))
	{
		return false;
	}
	TSharedPtr<FJsonObject> Read = Parse(UAgentFxLibrary::ReadFxSystem(System));
	if (!TestTrue(TEXT("it reads back"), Read.IsValid() && Read->GetArrayField(TEXT("emitters")).Num() == 1))
	{
		return false;
	}
	const TSharedPtr<FJsonObject> Emitter = Read->GetArrayField(TEXT("emitters"))[0]->AsObject();
	TestEqual(TEXT("its name"), Emitter->GetStringField(TEXT("name")), FString(TEXT("Probe")));
	TestTrue(TEXT("its renderers"), Emitter->GetArrayField(TEXT("renderers")).Num() >= 1);

	// The emitter's own properties: its bounds fixed (as a VAT's are), then read back.
	const FString Bounds = UAgentFxLibrary::EditFxSystem(System, TEXT("[{\"op\": \"emitter\", \"emitter\": \"Probe\", "
		"\"properties\": {\"CalculateBoundsMode\": \"Fixed\", \"FixedBounds\": {\"Min\": {\"X\": -1, \"Y\": -2, \"Z\": -3}, "
		"\"Max\": {\"X\": 4, \"Y\": 5, \"Z\": 6}, \"IsValid\": true}}}]"));
	TestTrue(FString::Printf(TEXT("the bounds are fixed: %s"), *Bounds), Ok(Bounds));
	const FVersionedNiagaraEmitterData* Versioned = System->GetEmitterHandles()[0].GetEmitterData();
	TestTrue(TEXT("the emitter holds them"), Versioned != nullptr
		&& Versioned->CalculateBoundsMode == ENiagaraEmitterCalculateBoundMode::Fixed
		&& Versioned->FixedBounds.Min.Equals(FVector(-1.0, -2.0, -3.0)) && Versioned->FixedBounds.Max.Equals(FVector(4.0, 5.0, 6.0)));
	Read = Parse(UAgentFxLibrary::ReadFxSystem(System));
	const TArray<TSharedPtr<FJsonValue>>* Emitters = nullptr;
	const TSharedPtr<FJsonObject>* Properties = nullptr;
	const TSharedPtr<FJsonObject>* Box = nullptr;
	const TSharedPtr<FJsonObject>* Max = nullptr;
	FString Mode;
	double MaxZ = 0.0;
	TestTrue(TEXT("they read back"), Read.IsValid() && Read->TryGetArrayField(TEXT("emitters"), Emitters)
		&& Emitters->Num() == 1 && (*Emitters)[0]->AsObject()->TryGetObjectField(TEXT("properties"), Properties)
		&& (*Properties)->TryGetStringField(TEXT("CalculateBoundsMode"), Mode) && Mode.EndsWith(TEXT("Fixed"))
		&& (*Properties)->TryGetObjectField(TEXT("FixedBounds"), Box) && (*Box)->TryGetObjectField(TEXT("Max"), Max)
		&& (*Max)->TryGetNumberField(TEXT("Z"), MaxZ) && FMath::IsNearlyEqual(MaxZ, 6.0));

	FString Script, Module, Input;
	if (!TestTrue(TEXT("a float input to set"), FirstFloatInput(Read, Script, Module, Input)))
	{
		return false;
	}
	const FString Set = UAgentFxLibrary::EditFxSystem(System, InputEdit(Script, Module, Input, TEXT("\"value\": {\"Value\": 0.25}")));
	TestTrue(FString::Printf(TEXT("%s.%s set: %s"), *Module, *Input, *Set), Ok(Set));
	Read = Parse(UAgentFxLibrary::ReadFxSystem(System));
	const TSharedPtr<FJsonObject> Value = InputValue(Read, Script, Module, Input);
	double Number = 0.0;
	TestTrue(TEXT("its value reads back"), Value.IsValid()
		&& Value->GetObjectField(TEXT("data"))->TryGetNumberField(TEXT("Value"), Number) && FMath::IsNearlyEqual(Number, 0.25));
	// A value must name every field of its type: a misspelt one would leave the input as it was.
	const FString Misspelt = UAgentFxLibrary::EditFxSystem(System, InputEdit(Script, Module, Input, TEXT("\"value\": {\"Valu\": 0.5}")));
	TestFalse(FString::Printf(TEXT("a misspelt field: refused: %s"), *Misspelt), Ok(Misspelt));
	TestTrue(FString::Printf(TEXT("the refusal names the missing field: %s"), *Misspelt), Misspelt.Contains(TEXT("names no Value")));

	// A dynamic input reads back with its own inputs: a uniform range has a minimum and a maximum, both floats.
	const FString Ranged = UAgentFxLibrary::EditFxSystem(System, InputEdit(Script, Module, Input,
		TEXT("\"dynamic\": \"/Niagara/DynamicInputs/UniformRange/UniformRangedFloat.UniformRangedFloat\"")));
	TestTrue(FString::Printf(TEXT("%s.%s made dynamic: %s"), *Module, *Input, *Ranged), Ok(Ranged));
	Read = Parse(UAgentFxLibrary::ReadFxSystem(System));
	const TSharedPtr<FJsonObject> Dynamic = InputJson(Read, Script, Module, Input);
	const TArray<TSharedPtr<FJsonValue>>* Chain = nullptr;
	TestTrue(TEXT("it reads back dynamic, with its chain"), Dynamic.IsValid() && Dynamic->GetBoolField(TEXT("dynamic"))
		&& Dynamic->TryGetArrayField(TEXT("chain"), Chain));
	int32 Floats = 0;
	for (const TSharedPtr<FJsonValue>& Link : Chain != nullptr ? *Chain : TArray<TSharedPtr<FJsonValue>>())
	{
		Floats += Link->AsObject()->GetStringField(TEXT("type")) == TEXT("NiagaraFloat")
			&& Link->AsObject()->GetObjectField(TEXT("value"))->GetStringField(TEXT("kind")) == TEXT("NiagaraFloat");
	}
	TestTrue(FString::Printf(TEXT("a minimum and a maximum: %d float inputs"), Floats), Floats >= 2);

	// Renderers: the template's sprite renderer's sub-image grid set; a mesh renderer added, then removed.
	const FString Grid = UAgentFxLibrary::EditFxSystem(System, TEXT("[{\"op\": \"renderer\", \"emitter\": \"Probe\", "
		"\"index\": 0, \"properties\": {\"SubImageSize\": {\"X\": 4, \"Y\": 2}}}]"));
	TestTrue(FString::Printf(TEXT("the grid is set: %s"), *Grid), Ok(Grid));
	const UNiagaraSpriteRendererProperties* Sprite = Cast<UNiagaraSpriteRendererProperties>(
		System->GetEmitterHandles()[0].GetEmitterData()->GetRenderers()[0]);
	TestTrue(TEXT("the sprite renderer has it"), Sprite != nullptr && Sprite->SubImageSize == FVector2D(4.0, 2.0));
	const int32 Before = System->GetEmitterHandles()[0].GetEmitterData()->GetRenderers().Num();
	const FString Mesh = UAgentFxLibrary::EditFxSystem(System, TEXT("[{\"op\": \"add_renderer\", \"emitter\": \"Probe\", "
		"\"class\": \"/Script/Niagara.NiagaraMeshRendererProperties\"}]"));
	TestTrue(FString::Printf(TEXT("a mesh renderer is added: %s"), *Mesh), Ok(Mesh)
		&& Parse(Mesh)->GetArrayField(TEXT("renderers")).Num() == 1);
	TestEqual(TEXT("one more renderer"), System->GetEmitterHandles()[0].GetEmitterData()->GetRenderers().Num(), Before + 1);
	const FString Removed = UAgentFxLibrary::EditFxSystem(System, FString::Printf(TEXT("[{\"op\": \"remove_renderer\", "
		"\"emitter\": \"Probe\", \"index\": %d}]"), Before));
	TestTrue(FString::Printf(TEXT("and removed: %s"), *Removed), Ok(Removed));
	TestEqual(TEXT("as many as before"), System->GetEmitterHandles()[0].GetEmitterData()->GetRenderers().Num(), Before);

	// A failing operation stops the list there, saying which.
	const FString Failed = UAgentFxLibrary::EditFxSystem(System, FString::Printf(TEXT("[{\"op\": \"enable_module\", "
		"\"emitter\": \"Probe\", \"script\": \"%s\", \"module\": \"%s\", \"enabled\": true}, %s"), *Script, *Module,
		*InputEdit(Script, TEXT("NoSuchModule"), Input, TEXT("\"value\": {\"Value\": 1}")).RightChop(1)));
	const TSharedPtr<FJsonObject> FailedJson = Parse(Failed);
	TestFalse(FString::Printf(TEXT("a module it lacks: refused: %s"), *Failed), Ok(Failed));
	TestTrue(TEXT("after the first"), FailedJson.IsValid() && FailedJson->GetIntegerField(TEXT("done")) == 1
		&& FailedJson->GetArrayField(TEXT("errors")).Num() > 0);

	// A later operation sees what an earlier one in the same list revealed: the emitter's own life cycle shows its
	// loop behaviour, and several loops show their count.
	const FString Loops = UAgentFxLibrary::EditFxSystem(System, FString::Printf(TEXT("[%s, %s, %s]"),
		*InputEdit(TEXT("EmitterUpdateScript"), TEXT("EmitterState"), TEXT("Life Cycle Mode"), TEXT("\"value\": \"Self\"")).Mid(1).LeftChop(1),
		*InputEdit(TEXT("EmitterUpdateScript"), TEXT("EmitterState"), TEXT("Loop Behavior"), TEXT("\"value\": \"Multiple\"")).Mid(1).LeftChop(1),
		*InputEdit(TEXT("EmitterUpdateScript"), TEXT("EmitterState"), TEXT("Loop Count"), TEXT("\"value\": {\"Value\": 3}")).Mid(1).LeftChop(1)));
	TestTrue(FString::Printf(TEXT("switches, then the input they reveal, in one list: %s"), *Loops), Ok(Loops));
	const TSharedPtr<FJsonObject> Count = InputValue(Parse(UAgentFxLibrary::ReadFxSystem(System)), TEXT("EmitterUpdateScript"),
		TEXT("EmitterState"), TEXT("Loop Count"));
	TestTrue(TEXT("the loop count reads back"), Count.IsValid() && Count->HasField(TEXT("data"))
		&& Count->GetObjectField(TEXT("data"))->GetIntegerField(TEXT("Value")) == 3);

	// Cleared: no emitter.
	TestTrue(TEXT("cleared"), Ok(UAgentFxLibrary::EditFxSystem(System, TEXT("[{\"op\": \"clear\"}]"))));
	TestEqual(TEXT("no emitter left"), System->GetEmitterHandles().Num(), 0);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FAgentFxCompileTest, "BlenderAgent.Fx.Compile",
	EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FAgentFxCompileTest::RunTest(const FString& Parameters)
{
	TestFalse(TEXT("no system"), UAgentFxLibrary::CompileFxSystem(nullptr));
	UNiagaraSystem* System = MakeSystem();
	if (!TestTrue(TEXT("the template is added"), Ok(UAgentFxLibrary::EditFxSystem(System, AddProbe()))))
	{
		return false;
	}
	TestTrue(TEXT("it compiles"), UAgentFxLibrary::CompileFxSystem(System));
	TSharedPtr<FJsonObject> Read = Parse(UAgentFxLibrary::ReadFxSystem(System));
	TestTrue(TEXT("no compile error read back"), Read.IsValid() && !Read->GetObjectField(TEXT("compile"))->GetBoolField(TEXT("errors")));
	FString Script, Module, Input;
	if (!TestTrue(TEXT("a float input to break"), FirstFloatInput(Read, Script, Module, Input)))
	{
		return false;
	}
	const FString Broken = UAgentFxLibrary::EditFxSystem(System, InputEdit(Script, Module, Input, TEXT("\"hlsl\": \"1.0 +* nonsense(\"")));
	TestTrue(FString::Printf(TEXT("a broken expression is set: %s"), *Broken), Ok(Broken));
	// The compiler may log the error too: whatever it logs from here is expected (-1: any number of times).
	AddExpectedError(TEXT("."), EAutomationExpectedErrorFlags::Contains, -1);
	TestFalse(TEXT("it no longer compiles"), UAgentFxLibrary::CompileFxSystem(System));
	Read = Parse(UAgentFxLibrary::ReadFxSystem(System));
	TestTrue(TEXT("its error is read back"), Read.IsValid() && Read->GetObjectField(TEXT("compile"))->GetBoolField(TEXT("errors")));
	return true;
}

#endif
