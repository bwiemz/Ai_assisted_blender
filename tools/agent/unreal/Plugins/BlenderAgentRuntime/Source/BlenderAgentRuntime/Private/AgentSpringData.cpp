// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentSpringData.h"

#include "Dom/JsonObject.h"
#include "Dom/JsonValue.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(AgentSpringData)

DEFINE_LOG_CATEGORY(LogAgentSprings);

namespace AgentSpringJson
{
static bool Fail(FString& OutError, const FString& Message)
{
	OutError = Message;
	return false;
}

/** A JSON number (Unreal's TryGetNumber also takes a string of one: not here). */
static bool IsNumber(const TSharedPtr<FJsonValue>& Value, double& Out)
{
	return Value.IsValid() && Value->Type == EJson::Number && Value->TryGetNumber(Out) && FMath::IsFinite(Out);
}

static bool Number(const TSharedPtr<FJsonObject>& Object, const FString& Where, const TCHAR* Field, double& Out,
	FString& OutError)
{
	if (!IsNumber(Object->TryGetField(Field), Out))
	{
		return Fail(OutError, FString::Printf(TEXT("%s.%s: expected a number"), *Where, Field));
	}
	return true;
}

static bool Name(const TSharedPtr<FJsonObject>& Object, const FString& Where, const TCHAR* Field, FName& Out,
	FString& OutError)
{
	FString Text;
	if (!Object->TryGetStringField(Field, Text) || Text.IsEmpty())
	{
		return Fail(OutError, FString::Printf(TEXT("%s.%s: expected a bone name"), *Where, Field));
	}
	Out = FName(*Text);
	return true;
}

static bool Vector(const TSharedPtr<FJsonObject>& Object, const FString& Where, const TCHAR* Field, FVector& Out,
	FString& OutError)
{
	const TArray<TSharedPtr<FJsonValue>>* Values = nullptr;
	if (!Object->TryGetArrayField(Field, Values) || Values->Num() != 3)
	{
		return Fail(OutError, FString::Printf(TEXT("%s.%s: expected 3 numbers"), *Where, Field));
	}
	for (int32 Axis = 0; Axis < 3; ++Axis)
	{
		double Value = 0.0;
		if (!IsNumber((*Values)[Axis], Value))
		{
			return Fail(OutError, FString::Printf(TEXT("%s.%s: expected 3 numbers"), *Where, Field));
		}
		Out[Axis] = Value;
	}
	return true;
}

static bool Objects(const TSharedPtr<FJsonObject>& Root, const TCHAR* Field, TArray<TSharedPtr<FJsonObject>>& Out,
	FString& OutError)
{
	const TArray<TSharedPtr<FJsonValue>>* Values = nullptr;
	if (!Root->TryGetArrayField(Field, Values))
	{
		return Fail(OutError, FString::Printf(TEXT("%s: expected a list"), Field));
	}
	for (int32 Index = 0; Index < Values->Num(); ++Index)
	{
		const TSharedPtr<FJsonObject>* Object = nullptr;
		if (!(*Values)[Index].IsValid() || !(*Values)[Index]->TryGetObject(Object))
		{
			return Fail(OutError, FString::Printf(TEXT("%s[%d]: expected an object"), Field, Index));
		}
		Out.Add(*Object);
	}
	return true;
}

static bool Spring(const TSharedPtr<FJsonObject>& Object, const FString& Where, FAgentSpringChain& Out,
	FString& OutError)
{
	FString Text;
	if (!Object->TryGetStringField(TEXT("name"), Text))
	{
		return Fail(OutError, FString::Printf(TEXT("%s.name: expected a string"), *Where));
	}
	Out.Name = FName(*Text);
	const TArray<TSharedPtr<FJsonValue>>* Bones = nullptr;
	if (!Object->TryGetArrayField(TEXT("bones"), Bones) || Bones->Num() < 2)
	{
		return Fail(OutError, FString::Printf(TEXT("%s.bones: expected at least 2 bone names"), *Where));
	}
	for (const TSharedPtr<FJsonValue>& Bone : *Bones)
	{
		if (!Bone.IsValid() || !Bone->TryGetString(Text) || Text.IsEmpty())
		{
			return Fail(OutError, FString::Printf(TEXT("%s.bones: expected bone names"), *Where));
		}
		Out.Bones.Add(FName(*Text));
	}
	if (!Number(Object, Where, TEXT("stiffness"), Out.Stiffness, OutError)
		|| !Number(Object, Where, TEXT("drag"), Out.Drag, OutError)
		|| !Number(Object, Where, TEXT("gravity_power"), Out.GravityPower, OutError)
		|| !Number(Object, Where, TEXT("hit_radius"), Out.HitRadius, OutError)
		|| !Vector(Object, Where, TEXT("gravity_dir"), Out.GravityDir, OutError))
	{
		return false;
	}
	if (Out.Stiffness < 0.0 || Out.GravityPower < 0.0 || Out.HitRadius < 0.0)
	{
		return Fail(OutError, FString::Printf(TEXT("%s: stiffness, gravity_power and hit_radius must not be negative"),
			*Where));
	}
	if (Out.Drag < 0.0 || Out.Drag > 1.0)
	{
		return Fail(OutError, FString::Printf(TEXT("%s.drag: must be in [0, 1], not %g"), *Where, Out.Drag));
	}
	if (!Out.GravityDir.Normalize(UE_DOUBLE_SMALL_NUMBER))
	{
		return Fail(OutError, FString::Printf(TEXT("%s.gravity_dir: is zero"), *Where));
	}
	return true;
}

static bool Collider(const TSharedPtr<FJsonObject>& Object, const FString& Where, FAgentSpringCollider& Out,
	FString& OutError)
{
	if (!Name(Object, Where, TEXT("bone"), Out.Bone, OutError)
		|| !Number(Object, Where, TEXT("radius"), Out.Radius, OutError)
		|| !Vector(Object, Where, TEXT("head"), Out.Head, OutError)
		|| !Vector(Object, Where, TEXT("tail"), Out.Tail, OutError))
	{
		return false;
	}
	if (Out.Radius <= 0.0)
	{
		return Fail(OutError, FString::Printf(TEXT("%s.radius: must be above 0, not %g"), *Where, Out.Radius));
	}
	return true;
}
} // namespace AgentSpringJson

bool UAgentSpringData::ParseJson(const FString& Text, TArray<FAgentSpringChain>& OutSprings,
	TArray<FAgentSpringCollider>& OutColliders, FString& OutError)
{
	using namespace AgentSpringJson;
	TSharedPtr<FJsonObject> Root;
	if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) || !Root.IsValid())
	{
		return Fail(OutError, TEXT("not a JSON object"));
	}
	FString Format;
	if (!Root->TryGetStringField(TEXT("format"), Format) || Format != TEXT("AGENT_UE"))
	{
		return Fail(OutError, TEXT("format: expected \"AGENT_UE\" (agent.rig.export_springbones(format=\"AGENT_UE\"))"));
	}
	double Version = 0.0;
	if (!IsNumber(Root->TryGetField(TEXT("version")), Version) || Version != 1.0)
	{
		return Fail(OutError, TEXT("version: expected 1"));
	}
	TArray<TSharedPtr<FJsonObject>> SpringObjects;
	TArray<TSharedPtr<FJsonObject>> ColliderObjects;
	if (!Objects(Root, TEXT("springs"), SpringObjects, OutError) || !Objects(Root, TEXT("colliders"), ColliderObjects, OutError))
	{
		return false;
	}
	TArray<FAgentSpringChain> Springs;
	for (int32 Index = 0; Index < SpringObjects.Num(); ++Index)
	{
		if (!Spring(SpringObjects[Index], FString::Printf(TEXT("springs[%d]"), Index), Springs.AddDefaulted_GetRef(), OutError))
		{
			return false;
		}
	}
	TArray<FAgentSpringCollider> Colliders;
	for (int32 Index = 0; Index < ColliderObjects.Num(); ++Index)
	{
		if (!Collider(ColliderObjects[Index], FString::Printf(TEXT("colliders[%d]"), Index), Colliders.AddDefaulted_GetRef(), OutError))
		{
			return false;
		}
	}
	OutSprings = MoveTemp(Springs);
	OutColliders = MoveTemp(Colliders);
	return true;
}

bool UAgentSpringData::LoadJson(const FString& Text, FString& OutError)
{
	TArray<FAgentSpringChain> NewSprings;
	TArray<FAgentSpringCollider> NewColliders;
	if (!ParseJson(Text, NewSprings, NewColliders, OutError))
	{
		return false;
	}
	Modify();
	Springs = MoveTemp(NewSprings);
	Colliders = MoveTemp(NewColliders);
	return true;
}
