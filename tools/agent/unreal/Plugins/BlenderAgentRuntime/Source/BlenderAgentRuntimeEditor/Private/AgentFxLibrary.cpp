// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentFxLibrary.h"

#include "Dom/JsonObject.h"
#include "Dom/JsonValue.h"
#include "JsonObjectConverter.h"
#include "NiagaraEmitter.h"
#include "NiagaraExternalSystemEditorUtilities.h"
#include "NiagaraRendererProperties.h"
#include "NiagaraScript.h"
#include "NiagaraSystem.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"
#include "StructUtils/InstancedStruct.h"

DEFINE_LOG_CATEGORY_STATIC(LogAgentFx, Log, All);

namespace
{
// Only what NiagaraEditor exports is linked here (its utilities' statics and constructors): the input wrappers'
// StaticStruct and the item reference's setters are not exported, so the structs are found by name and the
// references' fields set directly.

const TCHAR* const ScriptStacks[] = {
	TEXT("EmitterSpawnScript"), TEXT("EmitterUpdateScript"), TEXT("ParticleSpawnScript"), TEXT("ParticleUpdateScript")};

const TCHAR* const CompileStatuses[] = {
	TEXT("Unknown"), TEXT("Dirty"), TEXT("Error"), TEXT("UpToDate"), TEXT("BeingCreated"), TEXT("UpToDateWithWarnings"),
	TEXT("ComputeUpToDateWithWarnings")};

const TCHAR* const Severities[] = {TEXT("Log"), TEXT("Display"), TEXT("Warning"), TEXT("Error")};

FString JsonText(const TSharedRef<FJsonObject>& Object)
{
	FString Text;
	const TSharedRef<TJsonWriter<>> Writer = TJsonWriterFactory<>::Create(&Text);
	FJsonSerializer::Serialize(Object, Writer);
	return Text;
}

FString StatusName(uint8 Status)
{
	return Status < UE_ARRAY_COUNT(CompileStatuses) ? CompileStatuses[Status] : TEXT("Unknown");
}

/** NiagaraEditor's struct Name (an input value's wrapper), found by name. */
const UScriptStruct* EditorStruct(const TCHAR* Name)
{
	return FindObject<UScriptStruct>(nullptr, *FString::Printf(TEXT("/Script/NiagaraEditor.%s"), Name));
}

/** Memory for a value of wrapper Name in Value, as the wrapper's C++ type. */
template <typename T>
T* Wrapper(FNiagaraExt_StackInputValue& Value, const TCHAR* Name, TArray<FString>& Errors)
{
	const UScriptStruct* Struct = EditorStruct(Name);
	if (Struct == nullptr || Struct->GetStructureSize() != sizeof(T))
	{
		Errors.Add(FString::Printf(TEXT("NiagaraEditor has no struct %s as this plugin was built against"), Name));
		return nullptr;
	}
	Value.InitializeAs(Struct);
	return reinterpret_cast<T*>(Value.GetMutableMemory());
}

FNiagaraExt_StackItemReference Reference(UNiagaraSystem* System, const TSharedPtr<FJsonObject>& Edit)
{
	FNiagaraExt_StackItemReference Ref(System);
	FString Text;
	if (Edit->TryGetStringField(TEXT("emitter"), Text))
	{
		Ref.EmitterName = FName(Text);
	}
	if (Edit->TryGetStringField(TEXT("script"), Text))
	{
		Ref.ScriptName = FName(Text);
	}
	if (Edit->TryGetStringField(TEXT("module"), Text))
	{
		Ref.ModuleName = FName(Text);
	}
	int32 Index = INDEX_NONE;
	if (Edit->TryGetNumberField(TEXT("index"), Index))
	{
		Ref.RendererIndex = Index;
	}
	const TArray<TSharedPtr<FJsonValue>>* Names = nullptr;
	if (Edit->TryGetArrayField(TEXT("input"), Names))
	{
		for (const TSharedPtr<FJsonValue>& Name : *Names)
		{
			Ref.InputNameStack.Add(FName(Name->AsString()));
		}
	}
	return Ref;
}

/** The context's errors since Count, moved to Errors: whether there were none. */
bool Clean(FNiagaraExternalEditContext& Context, int32 Count, TArray<FString>& Errors)
{
	for (int32 Index = Count; Index < Context.Errors.Num(); ++Index)
	{
		Errors.Add(Context.Errors[Index].ToString());
	}
	return Context.Errors.Num() == Count;
}

bool SetInput(UNiagaraSystem* System, const TSharedPtr<FJsonObject>& Edit, FNiagaraExternalEditContext& Context,
	TArray<FString>& Errors)
{
	const FNiagaraExt_StackItemReference Ref = Reference(System, Edit);
	if (Ref.EmitterName.IsNone() || Ref.ScriptName.IsNone() || Ref.ModuleName.IsNone() || Ref.InputNameStack.IsEmpty())
	{
		Errors.Add(TEXT("an input needs its emitter, script, module and input"));
		return false;
	}
	const int32 Count = Context.Errors.Num();
	FNiagaraExt_StackInputTopology Topology;
	UNiagaraExternalEditUtilities::GetStackInputTopology(Ref, Topology, Context);
	if (!Clean(Context, Count, Errors))
	{
		return false;
	}
	FNiagaraExt_StackInputValue Value;
	FString Text;
	const TSharedPtr<FJsonObject>* Object = nullptr;
	if (Edit->TryGetStringField(TEXT("hlsl"), Text))
	{
		FNiagaraExt_StackInputData_HlslExpression* Data = Wrapper<FNiagaraExt_StackInputData_HlslExpression>(
			Value, TEXT("NiagaraExt_StackInputData_HlslExpression"), Errors);
		if (Data == nullptr)
		{
			return false;
		}
		Data->HlslExpression = Text;
	}
	else if (Edit->TryGetStringField(TEXT("linked"), Text))
	{
		FNiagaraExt_StackInputData_Linked* Data = Wrapper<FNiagaraExt_StackInputData_Linked>(
			Value, TEXT("NiagaraExt_StackInputData_Linked"), Errors);
		if (Data == nullptr)
		{
			return false;
		}
		Data->LinkedVariable.Name = FName(Text);
		Data->LinkedVariable.Type = Topology.Type;
	}
	else if (Edit->TryGetStringField(TEXT("dynamic"), Text))
	{
		UNiagaraScript* Script = LoadObject<UNiagaraScript>(nullptr, *Text);
		if (Script == nullptr)
		{
			Errors.Add(FString::Printf(TEXT("no dynamic input script %s"), *Text));
			return false;
		}
		FNiagaraExt_StackInputData_DynamicInput* Data = Wrapper<FNiagaraExt_StackInputData_DynamicInput>(
			Value, TEXT("NiagaraExt_StackInputData_DynamicInput"), Errors);
		if (Data == nullptr)
		{
			return false;
		}
		Data->DynamicInputAsset = Script;
	}
	else if (Edit->TryGetObjectField(TEXT("data_interface"), Object))
	{
		FNiagaraExt_StackInputData_DataInterface* Data = Wrapper<FNiagaraExt_StackInputData_DataInterface>(
			Value, TEXT("NiagaraExt_StackInputData_DataInterface"), Errors);
		if (Data == nullptr)
		{
			return false;
		}
		Data->PropertyValues = JsonText(Object->ToSharedRef());
	}
	else if (Topology.Type.GetEnum() != nullptr && Edit->TryGetStringField(TEXT("value"), Text))
	{
		FNiagaraExt_StackInputData_Enum* Data = Wrapper<FNiagaraExt_StackInputData_Enum>(
			Value, TEXT("NiagaraExt_StackInputData_Enum"), Errors);
		if (Data == nullptr)
		{
			return false;
		}
		Data->Enum = Topology.Type.GetEnum();
		Data->EnumName = FName(Text);
		Data->DisplayName = FText::FromString(Text);
	}
	else if (Edit->TryGetObjectField(TEXT("value"), Object))
	{
		UScriptStruct* Struct = Topology.Type.GetScriptStruct();
		if (Struct == nullptr || Topology.Type.GetEnum() != nullptr)
		{
			Errors.Add(FString::Printf(TEXT("input %s is of type %s, which takes no local value of fields"),
				*Topology.Name.ToString(), *Topology.Type.GetName()));
			return false;
		}
		// Every field of the type must be named (in any case, as the converter matches them), else a
		// misspelt one would leave the input as it was. Checked here, so the refusal names the field.
		TArray<FString> Missing;
		for (TFieldIterator<FProperty> Field(Struct); Field; ++Field)
		{
			const FString Name = Struct->GetAuthoredNameForField(*Field);
			if (!(*Object)->HasField(Name))
			{
				Missing.Add(Name);
			}
		}
		if (!Missing.IsEmpty())
		{
			Errors.Add(FString::Printf(TEXT("the value is no %s: it names no %s (name every one of its fields)"),
				*Struct->GetName(), *FString::Join(Missing, TEXT(", "))));
			return false;
		}
		Value.InitializeAs(Struct);
		if (!FJsonObjectConverter::JsonObjectToUStruct(Object->ToSharedRef(), Struct, Value.GetMutableMemory(), 0, 0,
				/*bStrictMode=*/true))
		{
			Errors.Add(FString::Printf(TEXT("the value is no %s (name every one of its fields)"), *Struct->GetName()));
			return false;
		}
	}
	else
	{
		Errors.Add(TEXT("an input needs a value, hlsl, linked, dynamic or data_interface"));
		return false;
	}
	UNiagaraExternalEditUtilities::SetStackInputData(Ref, Value, Context);
	return Clean(Context, Count, Errors);
}

bool Apply(UNiagaraSystem* System, const TSharedPtr<FJsonObject>& Edit, FNiagaraExternalEditContext& Context,
	TArray<FString>& Errors, TArray<TSharedPtr<FJsonValue>>& Renderers)
{
	const FString Op = Edit->GetStringField(TEXT("op"));
	const int32 Count = Context.Errors.Num();
	const TSharedPtr<FJsonObject>* Properties = nullptr;
	FString Text;
	if (Op == TEXT("clear"))
	{
		FNiagaraExt_SystemSummary Summary;
		UNiagaraExternalEditUtilities::GetSystemSummary(System, Summary, Context);
		for (const FNiagaraExt_EmitterSummary& Emitter : Summary.Emitters)
		{
			FNiagaraExt_StackItemReference Ref(System, Emitter.EmitterName);
			UNiagaraExternalEditUtilities::RemoveEmitter(Ref, Context);
		}
		return Clean(Context, Count, Errors);
	}
	if (Op == TEXT("add_emitter"))
	{
		const FString Name = Edit->GetStringField(TEXT("name"));
		UNiagaraEmitter* Template = LoadObject<UNiagaraEmitter>(nullptr, *Edit->GetStringField(TEXT("template")));
		if (Template == nullptr || Name.IsEmpty())
		{
			Errors.Add(FString::Printf(TEXT("add_emitter needs an emitter asset (template: %s) and a name"),
				*Edit->GetStringField(TEXT("template"))));
			return false;
		}
		FNiagaraExt_EmitterTopology Topology;
		UNiagaraExternalEditUtilities::AddEmitter(Template, FName(Name), Topology, Context);
		if (Clean(Context, Count, Errors) && Topology.EmitterName != FName(Name))
		{
			Errors.Add(FString::Printf(TEXT("the emitter was named %s, not %s (taken?)"), *Topology.EmitterName.ToString(),
				*Name));
		}
		return Context.Errors.Num() == Count && Errors.IsEmpty();
	}
	if (Op == TEXT("input"))
	{
		return SetInput(System, Edit, Context, Errors);
	}
	const FNiagaraExt_StackItemReference Ref = Reference(System, Edit);
	if (Ref.EmitterName.IsNone())
	{
		Errors.Add(FString::Printf(TEXT("%s needs an emitter"), *Op));
		return false;
	}
	if (Op == TEXT("enable_module"))
	{
		bool bEnabled = true;
		if (Ref.ScriptName.IsNone() || Ref.ModuleName.IsNone() || !Edit->TryGetBoolField(TEXT("enabled"), bEnabled))
		{
			Errors.Add(TEXT("enable_module needs a script, a module and enabled"));
			return false;
		}
		UNiagaraExternalEditUtilities::SetModuleEnabled(Ref, bEnabled, Context);
		return Clean(Context, Count, Errors);
	}
	if (Op == TEXT("emitter") && Edit->TryGetObjectField(TEXT("properties"), Properties))
	{
		FNiagaraExt_EmitterData Data;
		Data.PropertyValues = JsonText(Properties->ToSharedRef());
		UNiagaraExternalEditUtilities::SetEmitterData(Ref, Data, Context);
		return Clean(Context, Count, Errors);
	}
	if (Op == TEXT("add_renderer") && Edit->TryGetStringField(TEXT("class"), Text))
	{
		UClass* Class = LoadObject<UClass>(nullptr, *Text);
		if (Class == nullptr || !Class->IsChildOf(UNiagaraRendererProperties::StaticClass()))
		{
			Errors.Add(FString::Printf(TEXT("%s is no Niagara renderer class"), *Text));
			return false;
		}
		FNiagaraExt_StackItemReference Location(System, Ref.EmitterName);
		FNiagaraExt_RendererRef Added;
		UNiagaraExternalEditUtilities::AddRenderer(Location, Class, Added, Context);
		if (!Clean(Context, Count, Errors))
		{
			return false;
		}
		Renderers.Add(MakeShared<FJsonValueNumber>(Added.RendererIndex));
		return true;
	}
	if ((Op == TEXT("remove_renderer") || Op == TEXT("renderer")) && Ref.RendererIndex == INDEX_NONE)
	{
		Errors.Add(FString::Printf(TEXT("%s needs a renderer index"), *Op));
		return false;
	}
	if (Op == TEXT("remove_renderer"))
	{
		UNiagaraExternalEditUtilities::RemoveRenderer(Ref, Context);
		return Clean(Context, Count, Errors);
	}
	if (Op == TEXT("renderer") && Edit->TryGetObjectField(TEXT("properties"), Properties))
	{
		FNiagaraExt_RendererData Data;
		Data.PropertyValues = JsonText(Properties->ToSharedRef());
		UNiagaraExternalEditUtilities::SetRendererData(Ref, Data, Context);
		return Clean(Context, Count, Errors);
	}
	Errors.Add(FString::Printf(TEXT("unknown operation %s, or it lacks its fields"), *Op));
	return false;
}

TSharedRef<FJsonObject> ValueJson(const FNiagaraExt_StackInputValue& Value)
{
	TSharedRef<FJsonObject> Object = MakeShared<FJsonObject>();
	const UScriptStruct* Struct = Value.GetScriptStruct();
	Object->SetStringField(TEXT("kind"), Struct != nullptr ? Struct->GetName() : TEXT("None"));
	TSharedRef<FJsonObject> Data = MakeShared<FJsonObject>();
	if (Struct != nullptr)
	{
		FJsonObjectConverter::UStructToJsonObject(Struct, Value.GetMemory(), Data, 0, 0, nullptr,
			EJsonObjectConversionFlags::SkipStandardizeCase);
	}
	Object->SetObjectField(TEXT("data"), Data);
	return Object;
}

/** A dynamic input's own inputs, each with its value and, if dynamic too, its own (as "chain"). */
TArray<TSharedPtr<FJsonValue>> ChainJson(const TArray<FNiagaraExt_DynamicInputChainRef>& Inputs)
{
	TArray<TSharedPtr<FJsonValue>> Out;
	for (const FNiagaraExt_DynamicInputChainRef& Ref : Inputs)
	{
		const FNiagaraExt_DynamicInputChain& Link = Ref.Get();
		TSharedRef<FJsonObject> LinkJson = MakeShared<FJsonObject>();
		LinkJson->SetStringField(TEXT("name"), Link.Name.ToString());
		LinkJson->SetStringField(TEXT("type"), Link.Type.GetName());
		LinkJson->SetBoolField(TEXT("visible"), Link.bIsVisible);
		LinkJson->SetBoolField(TEXT("editable"), Link.bIsEditable);
		LinkJson->SetBoolField(TEXT("static_switch"), Link.bIsStaticSwitch);
		LinkJson->SetObjectField(TEXT("value"), ValueJson(Link.Value));
		if (!Link.Inputs.IsEmpty())
		{
			LinkJson->SetArrayField(TEXT("chain"), ChainJson(Link.Inputs));
		}
		Out.Add(MakeShared<FJsonValueObject>(LinkJson));
	}
	return Out;
}

TArray<TSharedPtr<FJsonValue>> StackJson(UNiagaraSystem* System, FName Emitter, const FNiagaraExt_ScriptStackTopology& Stack,
	FNiagaraExternalEditContext& Context)
{
	FNiagaraExt_StackItemReference Ref(System, Emitter, Stack.ScriptName);
	TArray<FNiagaraExt_ModuleInputValues> Values;
	UNiagaraExternalEditUtilities::GetScriptStackInputValues(Ref, Values, Context);
	TArray<TSharedPtr<FJsonValue>> Modules;
	for (const FNiagaraExt_ModuleTopology& Module : Stack.Modules)
	{
		const FNiagaraExt_ModuleInputValues* ModuleValues = Values.FindByPredicate(
			[&Module](const FNiagaraExt_ModuleInputValues& Each) { return Each.ModuleName == Module.ModuleName; });
		TSharedRef<FJsonObject> ModuleJson = MakeShared<FJsonObject>();
		ModuleJson->SetStringField(TEXT("module"), Module.ModuleName.ToString());
		ModuleJson->SetStringField(TEXT("script"), Module.ModuleScript != nullptr ? Module.ModuleScript->GetPathName() : FString());
		ModuleJson->SetBoolField(TEXT("enabled"), Module.Enabled);
		ModuleJson->SetBoolField(TEXT("set_parameters"), Module.bIsSetParametersModule);
		TArray<TSharedPtr<FJsonValue>> Inputs;
		for (const FNiagaraExt_StackInputTopology& Input : Module.Inputs)
		{
			TSharedRef<FJsonObject> InputJson = MakeShared<FJsonObject>();
			InputJson->SetStringField(TEXT("name"), Input.Name.ToString());
			InputJson->SetStringField(TEXT("type"), Input.Type.GetName());
			InputJson->SetBoolField(TEXT("visible"), Input.bIsVisible);
			InputJson->SetBoolField(TEXT("editable"), Input.bIsEditable);
			InputJson->SetBoolField(TEXT("dynamic"), Input.bIsDynamic);
			InputJson->SetBoolField(TEXT("static_switch"), Input.bIsStaticSwitch);
			if (Input.bIsDynamic)
			{
				FNiagaraExt_StackItemReference InputRef(System, Emitter, Stack.ScriptName, Module.ModuleName);
				InputRef.InputNameStack.Add(Input.Name);
				FNiagaraExt_DynamicInputChainRef Chain;
				UNiagaraExternalEditUtilities::GetDynamicInputChain(InputRef, Chain, Context);
				InputJson->SetArrayField(TEXT("chain"), ChainJson(Chain.Get().Inputs));
			}
			if (ModuleValues != nullptr)
			{
				const FNiagaraExt_StackInputValueEntry* Entry = ModuleValues->Inputs.FindByPredicate(
					[&Input](const FNiagaraExt_StackInputValueEntry& Each) { return Each.Name == Input.Name; });
				if (Entry != nullptr)
				{
					InputJson->SetObjectField(TEXT("value"), ValueJson(Entry->Value));
				}
			}
			Inputs.Add(MakeShared<FJsonValueObject>(InputJson));
		}
		ModuleJson->SetArrayField(TEXT("inputs"), Inputs);
		Modules.Add(MakeShared<FJsonValueObject>(ModuleJson));
	}
	return Modules;
}
} // namespace

FString UAgentFxLibrary::EditFxSystem(UNiagaraSystem* System, const FString& EditsJson)
{
	TSharedRef<FJsonObject> Result = MakeShared<FJsonObject>();
	TArray<FString> Errors;
	TArray<TSharedPtr<FJsonValue>> Renderers;
	int32 Done = 0;
	TArray<TSharedPtr<FJsonValue>> Edits;
	const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(EditsJson);
	if (System == nullptr)
	{
		Errors.Add(TEXT("no system"));
	}
	else if (!FJsonSerializer::Deserialize(Reader, Edits))
	{
		Errors.Add(TEXT("the edits are no JSON list"));
	}
	else
	{
		for (const TSharedPtr<FJsonValue>& Edit : Edits)
		{
			// A context per operation: a context's view model caches the stack, so after a static switch changes, the
			// inputs it reveals or hides would still read as they were until the next context.
			FNiagaraExternalEditContext Context(System);
			const TSharedPtr<FJsonObject>* Object = nullptr;
			if (!Edit->TryGetObject(Object) || !(*Object)->HasTypedField<EJson::String>(TEXT("op")))
			{
				Errors.Add(FString::Printf(TEXT("edit %d is no object with an op"), Done));
				break;
			}
			if (!Apply(System, *Object, Context, Errors, Renderers))
			{
				Errors.Insert(FString::Printf(TEXT("edit %d (%s) failed"), Done, *(*Object)->GetStringField(TEXT("op"))), 0);
				break;
			}
			++Done;
		}
		if (Done > 0)
		{
			System->MarkPackageDirty();
		}
	}
	for (const FString& Error : Errors)
	{
		UE_LOG(LogAgentFx, Warning, TEXT("EditFxSystem: %s"), *Error);
	}
	TArray<TSharedPtr<FJsonValue>> ErrorValues;
	for (const FString& Error : Errors)
	{
		ErrorValues.Add(MakeShared<FJsonValueString>(Error));
	}
	Result->SetBoolField(TEXT("ok"), Errors.IsEmpty());
	Result->SetArrayField(TEXT("errors"), ErrorValues);
	Result->SetNumberField(TEXT("done"), Done);
	Result->SetArrayField(TEXT("renderers"), Renderers);
	return JsonText(Result);
}

FString UAgentFxLibrary::ReadFxSystem(UNiagaraSystem* System)
{
	if (System == nullptr)
	{
		return FString();
	}
	FNiagaraExternalEditContext Context(System);
	TSharedRef<FJsonObject> Result = MakeShared<FJsonObject>();
	FNiagaraExt_SystemSummary Summary;
	UNiagaraExternalEditUtilities::GetSystemSummary(System, Summary, Context);
	Result->SetStringField(TEXT("name"), System->GetName());
	Result->SetStringField(TEXT("path"), System->GetPathName());
	TArray<TSharedPtr<FJsonValue>> User;
	for (const FNiagaraExt_UserVariable& Variable : Summary.UserVariables)
	{
		TSharedRef<FJsonObject> VariableJson = MakeShared<FJsonObject>();
		VariableJson->SetStringField(TEXT("name"), Variable.Name.ToString());
		VariableJson->SetStringField(TEXT("type"), Variable.Type.GetName());
		User.Add(MakeShared<FJsonValueObject>(VariableJson));
	}
	Result->SetArrayField(TEXT("user"), User);
	TArray<TSharedPtr<FJsonValue>> Emitters;
	for (const FNiagaraExt_EmitterSummary& Emitter : Summary.Emitters)
	{
		FNiagaraExt_StackItemReference Ref(System, Emitter.EmitterName);
		FNiagaraExt_EmitterTopology Topology;
		UNiagaraExternalEditUtilities::GetEmitterTopology(Ref, Topology, Context);
		TSharedRef<FJsonObject> EmitterJson = MakeShared<FJsonObject>();
		EmitterJson->SetStringField(TEXT("name"), Emitter.EmitterName.ToString());
		EmitterJson->SetBoolField(TEXT("enabled"), Emitter.bEnabled);
		EmitterJson->SetStringField(TEXT("sim_target"), Emitter.SimTarget == ENiagaraSimTarget::CPUSim ? TEXT("CPU") : TEXT("GPU"));
		TSharedRef<FJsonObject> Scripts = MakeShared<FJsonObject>();
		for (const FNiagaraExt_ScriptStackTopology* Stack : {&Topology.EmitterSpawnScript, &Topology.EmitterUpdateScript,
				 &Topology.ParticleSpawnScript, &Topology.ParticleUpdateScript})
		{
			Scripts->SetArrayField(Stack->ScriptName.ToString(), StackJson(System, Emitter.EmitterName, *Stack, Context));
		}
		EmitterJson->SetObjectField(TEXT("scripts"), Scripts);
		FNiagaraExt_EmitterData EmitterData;
		UNiagaraExternalEditUtilities::GetEmitterData(Ref, EmitterData, Context);
		TSharedPtr<FJsonObject> EmitterProperties;
		const TSharedRef<TJsonReader<>> EmitterReader = TJsonReaderFactory<>::Create(EmitterData.PropertyValues);
		if (FJsonSerializer::Deserialize(EmitterReader, EmitterProperties) && EmitterProperties.IsValid())
		{
			EmitterJson->SetObjectField(TEXT("properties"), EmitterProperties);
		}
		TArray<TSharedPtr<FJsonValue>> Renderers;
		for (const FNiagaraExt_RendererRef& Renderer : Topology.Renderers)
		{
			FNiagaraExt_StackItemReference RendererRef(System, Emitter.EmitterName);
			RendererRef.RendererIndex = Renderer.RendererIndex;
			FNiagaraExt_RendererData Data;
			UNiagaraExternalEditUtilities::GetRendererData(RendererRef, Data, Context);
			TSharedRef<FJsonObject> RendererJson = MakeShared<FJsonObject>();
			RendererJson->SetNumberField(TEXT("index"), Renderer.RendererIndex);
			RendererJson->SetStringField(TEXT("class"), Renderer.RendererClass != nullptr ? Renderer.RendererClass->GetPathName() : FString());
			TSharedPtr<FJsonObject> Properties;
			const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(Data.PropertyValues);
			if (FJsonSerializer::Deserialize(Reader, Properties) && Properties.IsValid())
			{
				RendererJson->SetObjectField(TEXT("properties"), Properties);
			}
			Renderers.Add(MakeShared<FJsonValueObject>(RendererJson));
		}
		EmitterJson->SetArrayField(TEXT("renderers"), Renderers);
		Emitters.Add(MakeShared<FJsonValueObject>(EmitterJson));
	}
	Result->SetArrayField(TEXT("emitters"), Emitters);
	FNiagaraExt_SystemCompileState State;
	UNiagaraExternalEditUtilities::GetSystemCompileState(System, State, Context);
	TSharedRef<FJsonObject> Compile = MakeShared<FJsonObject>();
	Compile->SetStringField(TEXT("status"), StatusName(static_cast<uint8>(State.AggregateStatus)));
	Compile->SetBoolField(TEXT("compiling"), State.bIsCompiling);
	Compile->SetBoolField(TEXT("errors"), State.bHasErrors);
	Compile->SetBoolField(TEXT("warnings"), State.bHasWarnings);
	TArray<TSharedPtr<FJsonValue>> Scripts;
	for (const FNiagaraExt_ScriptCompileInfo& Script : State.Scripts)
	{
		TSharedRef<FJsonObject> ScriptJson = MakeShared<FJsonObject>();
		ScriptJson->SetStringField(TEXT("emitter"), Script.EmitterName.ToString());
		ScriptJson->SetStringField(TEXT("script"), Script.ScriptName.ToString());
		ScriptJson->SetStringField(TEXT("status"), StatusName(static_cast<uint8>(Script.LastCompileStatus)));
		ScriptJson->SetStringField(TEXT("error"), Script.ErrorSummary);
		TArray<TSharedPtr<FJsonValue>> Events;
		for (const FNiagaraExt_CompileEvent& Event : Script.CompileEvents)
		{
			TSharedRef<FJsonObject> EventJson = MakeShared<FJsonObject>();
			const uint8 Severity = static_cast<uint8>(Event.Severity);
			EventJson->SetStringField(TEXT("severity"), Severity < UE_ARRAY_COUNT(Severities) ? Severities[Severity] : TEXT("Log"));
			EventJson->SetStringField(TEXT("message"), Event.Message);
			Events.Add(MakeShared<FJsonValueObject>(EventJson));
		}
		ScriptJson->SetArrayField(TEXT("events"), Events);
		Scripts.Add(MakeShared<FJsonValueObject>(ScriptJson));
	}
	Compile->SetArrayField(TEXT("scripts"), Scripts);
	Result->SetObjectField(TEXT("compile"), Compile);
	TArray<TSharedPtr<FJsonValue>> ReadErrors;
	for (const FText& Error : Context.Errors)
	{
		ReadErrors.Add(MakeShared<FJsonValueString>(Error.ToString()));
	}
	Result->SetArrayField(TEXT("errors"), ReadErrors);
	return JsonText(Result);
}

bool UAgentFxLibrary::CompileFxSystem(UNiagaraSystem* System)
{
	if (System == nullptr)
	{
		return false;
	}
	System->RequestCompile(false);
	System->WaitForCompilationComplete(false, false);
	FNiagaraExternalEditContext Context(System);
	FNiagaraExt_SystemCompileState State;
	UNiagaraExternalEditUtilities::GetSystemCompileState(System, State, Context);
	return !State.bHasErrors && Context.Errors.IsEmpty();
}
