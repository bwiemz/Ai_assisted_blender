// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentGameplayData.h"

#include "Dom/JsonObject.h"
#include "Dom/JsonValue.h"
#include "GameFramework/Actor.h"
#include "Policies/CondensedJsonPrintPolicy.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(AgentGameplayData)

DEFINE_LOG_CATEGORY(LogAgentGameplay);

namespace AgentGameplayJson
{
using FObject = TSharedPtr<FJsonObject>;

static bool Fail(FString& OutError, const FString& Message)
{
	OutError = Message;
	return false;
}

/** A finite JSON number (Unreal's TryGetNumber also takes a string of one: not here). */
static bool IsNumber(const TSharedPtr<FJsonValue>& Value, double& Out)
{
	return Value.IsValid() && Value->Type == EJson::Number && Value->TryGetNumber(Out) && FMath::IsFinite(Out);
}

static bool Number(const FObject& Object, const FString& Where, const TCHAR* Field, double& Out, FString& OutError)
{
	if (!IsNumber(Object->TryGetField(Field), Out))
	{
		return Fail(OutError, FString::Printf(TEXT("%s.%s: expected a number"), *Where, Field));
	}
	return true;
}

static bool NotNegative(const FObject& Object, const FString& Where, const TCHAR* Field, double& Out,
	FString& OutError)
{
	if (!Number(Object, Where, Field, Out, OutError))
	{
		return false;
	}
	if (Out < 0.0)
	{
		return Fail(OutError, FString::Printf(TEXT("%s.%s: must not be negative, not %g"), *Where, Field, Out));
	}
	return true;
}

/** A whole number from 0 to MAX_int32. */
static bool Count(const FObject& Object, const FString& Where, const TCHAR* Field, int32& Out, FString& OutError)
{
	double Value = 0.0;
	if (!IsNumber(Object->TryGetField(Field), Value) || Value < 0.0 || Value > MAX_int32 || Value != FMath::RoundToDouble(Value))
	{
		return Fail(OutError, FString::Printf(TEXT("%s.%s: expected a whole number, at least 0"), *Where, Field));
	}
	Out = static_cast<int32>(Value);
	return true;
}

static bool Text(const FObject& Object, const FString& Where, const TCHAR* Field, FString& Out, FString& OutError)
{
	const TSharedPtr<FJsonValue> Value = Object->TryGetField(Field);
	if (!Value.IsValid() || Value->Type != EJson::String)
	{
		return Fail(OutError, FString::Printf(TEXT("%s.%s: expected a string"), *Where, Field));
	}
	Out = Value->AsString();
	return true;
}

/** Count finite numbers at Field, into Out. */
static bool Numbers(const FObject& Object, const FString& Where, const TCHAR* Field, int32 Count, double* Out,
	FString& OutError)
{
	const TArray<TSharedPtr<FJsonValue>>* Values = nullptr;
	if (!Object->TryGetArrayField(Field, Values) || Values->Num() != Count)
	{
		return Fail(OutError, FString::Printf(TEXT("%s.%s: expected %d numbers"), *Where, Field, Count));
	}
	for (int32 Index = 0; Index < Count; ++Index)
	{
		if (!IsNumber((*Values)[Index], Out[Index]))
		{
			return Fail(OutError, FString::Printf(TEXT("%s.%s: expected %d numbers"), *Where, Field, Count));
		}
	}
	return true;
}

static bool Vector(const FObject& Object, const FString& Where, const TCHAR* Field, FVector& Out, FString& OutError)
{
	double Values[3];
	if (!Numbers(Object, Where, Field, 3, Values, OutError))
	{
		return false;
	}
	Out = FVector(Values[0], Values[1], Values[2]);
	return true;
}

/** The objects listed at Root's Field. */
static bool Objects(const FObject& Root, const TCHAR* Field, TArray<FObject>& Out, FString& OutError)
{
	const TArray<TSharedPtr<FJsonValue>>* Values = nullptr;
	if (!Root->TryGetArrayField(Field, Values))
	{
		return Fail(OutError, FString::Printf(TEXT("%s: expected a list"), Field));
	}
	for (int32 Index = 0; Index < Values->Num(); ++Index)
	{
		const FObject* Object = nullptr;
		if (!(*Values)[Index].IsValid() || !(*Values)[Index]->TryGetObject(Object))
		{
			return Fail(OutError, FString::Printf(TEXT("%s[%d]: expected an object"), Field, Index));
		}
		Out.Add(*Object);
	}
	return true;
}

/** A tag's data value as FAgentTaggedObject keeps it: a string as it is, anything else as its JSON text. */
static FString Plain(const TSharedPtr<FJsonValue>& Value)
{
	FString Out;
	switch (Value.IsValid() ? Value->Type : EJson::Null)
	{
	case EJson::String:
		return Value->AsString();
	case EJson::Number:
		return FString::Printf(TEXT("%.17g"), Value->AsNumber());
	case EJson::Boolean:
		return Value->AsBool() ? TEXT("true") : TEXT("false");
	case EJson::Array:
	{
		const TSharedRef<TJsonWriter<TCHAR, TCondensedJsonPrintPolicy<TCHAR>>> Writer =
			TJsonWriterFactory<TCHAR, TCondensedJsonPrintPolicy<TCHAR>>::Create(&Out);
		FJsonSerializer::Serialize(Value->AsArray(), Writer);
		return Out;
	}
	case EJson::Object:
	{
		const TSharedRef<TJsonWriter<TCHAR, TCondensedJsonPrintPolicy<TCHAR>>> Writer =
			TJsonWriterFactory<TCHAR, TCondensedJsonPrintPolicy<TCHAR>>::Create(&Out);
		FJsonSerializer::Serialize(Value->AsObject().ToSharedRef(), Writer);
		return Out;
	}
	default:
		return TEXT("null");
	}
}

static bool Ledge(const FObject& Object, const FString& Where, FAgentLedge& Out, FString& OutError)
{
	return Text(Object, Where, TEXT("object"), Out.Object, OutError)
		&& Vector(Object, Where, TEXT("start"), Out.Start, OutError)
		&& Vector(Object, Where, TEXT("end"), Out.End, OutError)
		&& Vector(Object, Where, TEXT("normal"), Out.Normal, OutError);
}

static bool Vault(const FObject& Object, const FString& Where, FAgentVault& Out, FString& OutError)
{
	return Text(Object, Where, TEXT("object"), Out.Object, OutError)
		&& Vector(Object, Where, TEXT("start"), Out.Start, OutError)
		&& Vector(Object, Where, TEXT("end"), Out.End, OutError)
		&& Vector(Object, Where, TEXT("normal"), Out.Normal, OutError)
		&& NotNegative(Object, Where, TEXT("height"), Out.Height, OutError)
		&& NotNegative(Object, Where, TEXT("depth"), Out.Depth, OutError);
}

static bool Grapple(const FObject& Object, const FString& Where, FAgentGrapplePoint& Out, FString& OutError)
{
	return Vector(Object, Where, TEXT("position"), Out.Position, OutError)
		&& Vector(Object, Where, TEXT("normal"), Out.Normal, OutError)
		&& Count(Object, Where, TEXT("visible_from"), Out.VisibleFrom, OutError);
}

static bool Climbing(const FObject& Object, const FString& Where, FAgentClimbable& Out, FString& OutError)
{
	return Text(Object, Where, TEXT("object"), Out.Object, OutError)
		&& Count(Object, Where, TEXT("faces"), Out.Faces, OutError)
		&& Vector(Object, Where, TEXT("min"), Out.Min, OutError)
		&& Vector(Object, Where, TEXT("max"), Out.Max, OutError);
}

static bool TaggedObject(const FObject& Object, const FString& Where, FAgentTaggedObject& Out, FString& OutError)
{
	double Rotation[4];
	if (!Text(Object, Where, TEXT("object"), Out.Object, OutError)
		|| !Text(Object, Where, TEXT("kind"), Out.Kind, OutError)
		|| !Vector(Object, Where, TEXT("location"), Out.Location, OutError)
		|| !Numbers(Object, Where, TEXT("rotation"), 4, Rotation, OutError)
		|| !Vector(Object, Where, TEXT("scale"), Out.Scale, OutError)
		|| !Vector(Object, Where, TEXT("min"), Out.Min, OutError)
		|| !Vector(Object, Where, TEXT("max"), Out.Max, OutError))
	{
		return false;
	}
	// As the Agent JSON PCG node reads a rotation: a zero quaternion is refused, any other one
	// normalised (a quaternion written by hand, or rounded, need not be of length 1).
	Out.Rotation = FQuat(Rotation[0], Rotation[1], Rotation[2], Rotation[3]);
	if (Out.Rotation.SizeSquared() < UE_SMALL_NUMBER)
	{
		return Fail(OutError, FString::Printf(TEXT("%s.rotation: a zero quaternion is no rotation"), *Where));
	}
	Out.Rotation.Normalize();
	const FObject* Data = nullptr;
	if (!Object->TryGetObjectField(TEXT("data"), Data))
	{
		return Fail(OutError, FString::Printf(TEXT("%s.data: expected an object"), *Where));
	}
	for (const auto& Entry : (*Data)->Values)  // keys are shared strings in 5.9's JSON objects
	{
		Out.Data.Add(FString(Entry.Key.ToView()), Plain(Entry.Value));
	}
	return true;
}

/** Each object listed at Root's Field read by Read into Out, or false naming the first bad one. */
template <typename T, typename F>
static bool Each(const FObject& Root, const TCHAR* Field, F Read, TArray<T>& Out, FString& OutError)
{
	TArray<FObject> Listed;
	if (!Objects(Root, Field, Listed, OutError))
	{
		return false;
	}
	for (int32 Index = 0; Index < Listed.Num(); ++Index)
	{
		if (!Read(Listed[Index], FString::Printf(TEXT("%s[%d]"), Field, Index), Out.AddDefaulted_GetRef(), OutError))
		{
			return false;
		}
	}
	return true;
}
} // namespace AgentGameplayJson

bool UAgentGameplayData::ParseJson(const FString& Text, FAgentGameplayContents& Out, FString& OutError)
{
	using namespace AgentGameplayJson;
	FObject Root;
	if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) || !Root.IsValid())
	{
		return Fail(OutError, TEXT("not a JSON object"));
	}
	FString Format;
	if (!Root->TryGetStringField(TEXT("format"), Format) || Format != TEXT("AGENT_GAMEPLAY"))
	{
		return Fail(OutError, TEXT("format: expected \"AGENT_GAMEPLAY\" (agent.gameplay.export_gameplay)"));
	}
	FString Target;
	if (!Root->TryGetStringField(TEXT("target"), Target) || Target != TEXT("UE5"))
	{
		return Fail(OutError, TEXT("target: expected \"UE5\" (export_gameplay(..., target=\"UE5\")): other engines' axes "
			"and units are not Unreal's"));
	}
	const FObject* Units = nullptr;
	double PerMeter = 0.0;
	if (!Root->TryGetObjectField(TEXT("units"), Units) || !IsNumber((*Units)->TryGetField(TEXT("per_meter")), PerMeter)
		|| PerMeter != 100.0)
	{
		return Fail(OutError, TEXT("units.per_meter: expected 100 (centimetres)"));
	}
	FAgentGameplayContents Read;
	if (!Each(Root, TEXT("ledges"), Ledge, Read.Ledges, OutError)
		|| !Each(Root, TEXT("vaults"), Vault, Read.Vaults, OutError)
		|| !Each(Root, TEXT("grapple_points"), Grapple, Read.GrapplePoints, OutError)
		|| !Each(Root, TEXT("climbable"), Climbing, Read.Climbable, OutError)
		|| !Each(Root, TEXT("tags"), TaggedObject, Read.Tagged, OutError))
	{
		return false;
	}
	Out = MoveTemp(Read);
	return true;
}

bool UAgentGameplayData::LoadJson(const FString& Text, FString& OutError)
{
	FAgentGameplayContents Read;
	if (!ParseJson(Text, Read, OutError))
	{
		return false;
	}
	Modify();
	Ledges = MoveTemp(Read.Ledges);
	Vaults = MoveTemp(Read.Vaults);
	GrapplePoints = MoveTemp(Read.GrapplePoints);
	Climbable = MoveTemp(Read.Climbable);
	Tagged = MoveTemp(Read.Tagged);
	return true;
}

UAgentGameplayData* UAgentGameplayDataComponent::Find(const AActor* Owner, const AActor* Avatar)
{
	for (const AActor* Actor : {Owner, Avatar})
	{
		const UAgentGameplayDataComponent* Holder =
			Actor != nullptr ? Actor->FindComponentByClass<UAgentGameplayDataComponent>() : nullptr;
		if (Holder != nullptr && Holder->GameplayData != nullptr)
		{
			return Holder->GameplayData;
		}
	}
	return nullptr;
}
