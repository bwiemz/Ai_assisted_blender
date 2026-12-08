// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"

#include "AgentFxLibrary.generated.h"

class UNiagaraSystem;

/** Niagara systems for BlenderAgent's effects (tools/agent/unreal/fx.py): the engine's Python can make an empty
 * system but cannot add an emitter, set a module's input, edit a renderer or read a compile's result. This passes
 * those edits to Niagara's own external edit utilities (UNiagaraExternalEditUtilities, Unreal 5.9's editor API for
 * editing a system from outside its editor, marked experimental), one after another as a JSON list names them,
 * and reads a system back as JSON. */
UCLASS()
class BLENDERAGENTRUNTIMEEDITOR_API UAgentFxLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Apply EditsJson's operations to System in order: a JSON array of objects, each with an "op". Each operation
	 * runs in an edit context of its own, so an input a static switch reveals (Loop Count, once Loop Behavior is
	 * Multiple) can be set by the next operation:
	 *
	 * - "clear": remove every emitter.
	 * - "add_emitter": a copy of the emitter asset "template" (an object path), named "name".
	 * - "input": set the input "input" (a list of names: the module's input, then a dynamic input's, and so on) of
	 *   the module "module" in the stack "script" (EmitterSpawnScript, EmitterUpdateScript, ParticleSpawnScript or
	 *   ParticleUpdateScript) of the emitter "emitter", to one of: "value" (a local value: a JSON object of
	 *   every one of the input's own type's fields, such as {"Value": 2} for a float, or an enum entry's name), "hlsl" (an expression),
	 *   "linked" (the name of a parameter of the input's type), "dynamic" (a dynamic input script's object path) or
	 *   "data_interface" (a JSON object of the data interface's properties).
	 * - "enable_module": the module "module" in "script" of "emitter" on or off ("enabled").
	 * - "emitter": the properties of "emitter" (FVersionedNiagaraEmitterData's, and Name and bIsEnabled) from the
	 *   JSON object "properties".
	 * - "add_renderer": a renderer of the class "class" (an object path, such as
	 *   /Script/Niagara.NiagaraMeshRendererProperties) on "emitter".
	 * - "remove_renderer": the renderer "index" of "emitter".
	 * - "renderer": the properties of renderer "index" of "emitter" from the JSON object "properties".
	 *
	 * Returns a JSON object: "ok", "errors" (strings), "done" (how many operations were applied) and "renderers" (the
	 * index of each renderer added). It stops at the first operation that fails, with "ok" false and the reason in
	 * "errors": the operations before it stay applied, so a system that may fail is built fresh and saved only once it
	 * compiles (a saved system edited again in place reads back as edited but may not draw). A null system, or edits
	 * that are no JSON array, change nothing. The system is not compiled (CompileFxSystem). */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Fx")
	static FString EditFxSystem(UNiagaraSystem* System, const FString& EditsJson);

	/** System as JSON: "name", "user" (its user parameters: "name" and "type"), "emitters" (each "name", "enabled",
	 * "sim_target", "scripts" (each stack's modules, in order: "module", "enabled", "set_parameters" and "inputs",
	 * each "name", "type", "visible", "editable", "dynamic", "static_switch", "value": the value's "kind" (its
	 * struct's name, such as NiagaraFloat or NiagaraExt_StackInputData_Linked) and "data", its fields, and for a
	 * dynamic input "chain": its own inputs, each read the same way, with a "chain" of its own if dynamic too),
	 * "properties" (the emitter's own, as an "emitter" edit sets them: FVersionedNiagaraEmitterData's, such as
	 * CalculateBoundsMode and FixedBounds, and Name and bIsEnabled) and "renderers"
	 * (each "index", "class" and "properties")), "compile" (the last compile's: "status" (worst of the scripts':
	 * Unknown, Dirty, Error, UpToDate, BeingCreated, UpToDateWithWarnings or ComputeUpToDateWithWarnings), "compiling",
	 * "errors", "warnings" and "scripts", each "emitter", "script", "status", "error" and "events" (each "severity"
	 * and "message")) and "errors" (what could not be read). An empty string for a null system. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Fx")
	static FString ReadFxSystem(UNiagaraSystem* System);

	/** Compile System's scripts now and wait for them: true when none has an error. False for a null system. */
	UFUNCTION(BlueprintCallable, Category = "BlenderAgent|Fx")
	static bool CompileFxSystem(UNiagaraSystem* System);
};
