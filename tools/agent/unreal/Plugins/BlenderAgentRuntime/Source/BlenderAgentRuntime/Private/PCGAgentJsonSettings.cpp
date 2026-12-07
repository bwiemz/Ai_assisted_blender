// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "PCGAgentJsonSettings.h"

#include "Data/PCGBasePointData.h"
#include "Dom/JsonObject.h"
#include "Dom/JsonValue.h"
#include "Helpers/PCGHelpers.h"
#include "Metadata/PCGMetadata.h"
#include "Metadata/PCGMetadataAttributeTpl.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "PCGContext.h"
#include "Policies/CondensedJsonPrintPolicy.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"

#define LOCTEXT_NAMESPACE "PCGAgentJson"

// Named, not anonymous, namespaces: the module builds as one unity file with its other sources.
namespace AgentPCGJsonRead
{
using FValues = TArray<TSharedPtr<FJsonValue>>;

/** Reads one file's values. Each call returns false on a bad value, keeping the first error, which names where
 * in the file it is (as "placements[3].transform.location"). */
struct FReader
{
	FString Error;

	bool Fail(const FString& Message)
	{
		if (Error.IsEmpty())
		{
			Error = Message;
		}
		return false;
	}

	/** Object's list Key (absent: none, unless bRequired). */
	bool List(const TSharedPtr<FJsonObject>& Object, const TCHAR* Key, const FValues*& Out, bool bRequired)
	{
		static const FValues None;
		const TSharedPtr<FJsonValue> Value = Object->TryGetField(Key);
		if (!Value.IsValid() && !bRequired)
		{
			Out = &None;
			return true;
		}
		if (!Value.IsValid() || !Value->TryGetArray(Out))
		{
			return Fail(FString::Printf(TEXT("%s: expected a list"), Key));
		}
		return true;
	}

	bool Item(const TSharedPtr<FJsonValue>& Value, const FString& Where, TSharedPtr<FJsonObject>& Out)
	{
		const TSharedPtr<FJsonObject>* Found = nullptr;
		if (!Value.IsValid() || !Value->TryGetObject(Found) || !Found->IsValid())
		{
			return Fail(FString::Printf(TEXT("%s: expected an object"), *Where));
		}
		Out = *Found;
		return true;
	}

	bool Number(const TSharedPtr<FJsonValue>& Value, const FString& Where, double& Out)
	{
		if (!Value.IsValid() || Value->Type != EJson::Number || !FMath::IsFinite(Value->AsNumber()))
		{
			return Fail(FString::Printf(TEXT("%s: expected a finite number"), *Where));
		}
		Out = Value->AsNumber();
		return true;
	}

	bool Number(const TSharedPtr<FJsonObject>& Object, const TCHAR* Key, const FString& Where, double& Out)
	{
		return Number(Object->TryGetField(Key), FString::Printf(TEXT("%s.%s"), *Where, Key), Out);
	}

	bool Numbers(const TSharedPtr<FJsonValue>& Value, int32 Count, const FString& Where, TArray<double>& Out)
	{
		const FValues* Items = nullptr;
		if (!Value.IsValid() || !Value->TryGetArray(Items) || Items->Num() != Count)
		{
			return Fail(FString::Printf(TEXT("%s: expected %d numbers"), *Where, Count));
		}
		Out.Reset(Count);
		for (int32 Index = 0; Index < Count; ++Index)
		{
			double Number_ = 0.0;
			if (!Number((*Items)[Index], FString::Printf(TEXT("%s[%d]"), *Where, Index), Number_))
			{
				return false;
			}
			Out.Add(Number_);
		}
		return true;
	}

	bool Vector(const TSharedPtr<FJsonObject>& Object, const TCHAR* Key, const FString& Where, FVector& Out)
	{
		TArray<double> Found;
		if (!Numbers(Object->TryGetField(Key), 3, FString::Printf(TEXT("%s.%s"), *Where, Key), Found))
		{
			return false;
		}
		Out = FVector(Found[0], Found[1], Found[2]);
		return true;
	}

	/** A quaternion written (x, y, z, w), normalised; a zero one is refused. */
	bool Rotation(const TSharedPtr<FJsonObject>& Object, const TCHAR* Key, const FString& Where, FQuat& Out)
	{
		TArray<double> Found;
		const FString Here = FString::Printf(TEXT("%s.%s"), *Where, Key);
		if (!Numbers(Object->TryGetField(Key), 4, Here, Found))
		{
			return false;
		}
		Out = FQuat(Found[0], Found[1], Found[2], Found[3]);
		if (Out.SizeSquared() < UE_SMALL_NUMBER)
		{
			return Fail(FString::Printf(TEXT("%s: a zero quaternion is no rotation"), *Here));
		}
		Out.Normalize();
		return true;
	}

	bool String(const TSharedPtr<FJsonObject>& Object, const TCHAR* Key, const FString& Where, FString& Out)
	{
		if (!Object->TryGetStringField(Key, Out))
		{
			return Fail(FString::Printf(TEXT("%s.%s: expected a string"), *Where, Key));
		}
		return true;
	}
};

/** An attribute name PCG reads as an attribute: letters, digits and _, not starting with a digit. */
bool IsAttributeName(const FString& Name)
{
	if (Name.IsEmpty() || FChar::IsDigit(Name[0]))
	{
		return false;
	}
	for (const TCHAR Character : Name)
	{
		if (!FChar::IsAlnum(Character) && Character != TEXT('_'))
		{
			return false;
		}
	}
	return true;
}

/** A static mesh's object path from a package path: /Game/Lamp/SM_Lamp is /Game/Lamp/SM_Lamp.SM_Lamp. */
FSoftObjectPath ObjectPath(const FString& Path)
{
	return FSoftObjectPath(Path.Contains(TEXT(".")) ? Path : FString::Printf(TEXT("%s.%s"), *Path, *FPaths::GetBaseFilename(Path)));
}

/** A rotation turning X to Along with Z kept up (the identity for no direction). */
FQuat AlongX(const FVector& Along)
{
	return Along.IsNearlyZero() ? FQuat::Identity : FRotationMatrix::MakeFromXZ(Along.GetSafeNormal(), FVector::UpVector).ToQuat();
}

bool ReadLayout(FReader& Reader, const TSharedPtr<FJsonObject>& Root, FAgentPCGPoints& Out)
{
	const FValues* Placements = nullptr;
	if (!Reader.List(Root, TEXT("placements"), Placements, true))
	{
		return false;
	}
	const TSharedPtr<FJsonObject>* Content = nullptr;
	if (!Root->TryGetObjectField(TEXT("content"), Content) || !Content->IsValid())
	{
		return Reader.Fail(TEXT("content: expected each asset's static mesh (a layout exported for UE5)"));
	}
	TArray<FString> Kinds, Assets;
	TArray<FSoftObjectPath> Meshes;
	TArray<double> CellX, CellY;
	for (int32 Index = 0; Index < Placements->Num(); ++Index)
	{
		const FString Where = FString::Printf(TEXT("placements[%d]"), Index);
		TSharedPtr<FJsonObject> Placement, Moved;
		FString Asset, Mesh;
		FVector Location, Scale;
		FQuat Rotation;
		TArray<double> Cell;
		if (!Reader.Item((*Placements)[Index], Where, Placement) || !Reader.String(Placement, TEXT("asset"), Where, Asset)
			|| !Reader.Item(Placement->TryGetField(TEXT("transform")), Where + TEXT(".transform"), Moved)
			|| !Reader.Vector(Moved, TEXT("location"), Where + TEXT(".transform"), Location)
			|| !Reader.Rotation(Moved, TEXT("rotation"), Where + TEXT(".transform"), Rotation)
			|| !Reader.Vector(Moved, TEXT("scale"), Where + TEXT(".transform"), Scale)
			|| !Reader.Numbers(Placement->TryGetField(TEXT("cell")), 2, Where + TEXT(".cell"), Cell))
		{
			return false;
		}
		if (!(*Content)->TryGetStringField(Asset, Mesh) || Mesh.IsEmpty())
		{
			return Reader.Fail(FString::Printf(TEXT("%s: the asset %s has no static mesh in content"), *Where, *Asset));
		}
		Out.Transforms.Add(FTransform(Rotation, Location, Scale));
		Kinds.Add(TEXT("placement"));
		Assets.Add(Asset);
		Meshes.Add(ObjectPath(Mesh));
		CellX.Add(Cell[0]);
		CellY.Add(Cell[1]);
	}
	Out.Strings.Add(TEXT("Kind"), MoveTemp(Kinds));
	Out.Strings.Add(TEXT("Asset"), MoveTemp(Assets));
	Out.Paths.Add(TEXT("Mesh"), MoveTemp(Meshes));
	Out.Numbers.Add(TEXT("CellX"), MoveTemp(CellX));
	Out.Numbers.Add(TEXT("CellY"), MoveTemp(CellY));
	return true;
}

/** Gameplay markers: their columns, every marker a value in each (empty or 0 where it does not apply). */
struct FMarkers
{
	TArray<FString> Kind, Object, Tag, Data;
	TArray<FVector> Normal;
	TArray<double> Length, Height, Depth, VisibleFrom, Faces;

	/** A marker of Kind at Transform; its other values are set on the last entries after. */
	void Add(FAgentPCGPoints& Out, const TCHAR* InKind, const FTransform& Transform)
	{
		Out.Transforms.Add(Transform);
		Kind.Add(InKind);
		Object.AddDefaulted();
		Tag.AddDefaulted();
		Data.AddDefaulted();
		Normal.Add(FVector::ZeroVector);
		Length.Add(0.0);
		Height.Add(0.0);
		Depth.Add(0.0);
		VisibleFrom.Add(0.0);
		Faces.Add(0.0);
	}

	void MoveTo(FAgentPCGPoints& Out)
	{
		Out.Strings.Add(TEXT("Kind"), MoveTemp(Kind));
		Out.Strings.Add(TEXT("Object"), MoveTemp(Object));
		Out.Strings.Add(TEXT("Tag"), MoveTemp(Tag));
		Out.Strings.Add(TEXT("Data"), MoveTemp(Data));
		Out.Vectors.Add(TEXT("Normal"), MoveTemp(Normal));
		Out.Numbers.Add(TEXT("Length"), MoveTemp(Length));
		Out.Numbers.Add(TEXT("Height"), MoveTemp(Height));
		Out.Numbers.Add(TEXT("Depth"), MoveTemp(Depth));
		Out.Numbers.Add(TEXT("VisibleFrom"), MoveTemp(VisibleFrom));
		Out.Numbers.Add(TEXT("Faces"), MoveTemp(Faces));
	}
};

/** Ledges or vaults (Key): each at its middle, X along it. */
bool ReadEdges(FReader& Reader, const TSharedPtr<FJsonObject>& Root, const TCHAR* Key, const TCHAR* Kind, bool bVault,
			   FAgentPCGPoints& Out, FMarkers& Markers)
{
	const FValues* Edges = nullptr;
	if (!Reader.List(Root, Key, Edges, false))
	{
		return false;
	}
	for (int32 Index = 0; Index < Edges->Num(); ++Index)
	{
		const FString Where = FString::Printf(TEXT("%s[%d]"), Key, Index);
		TSharedPtr<FJsonObject> Edge;
		FString Object;
		FVector Start, End, Normal;
		double Height = 0.0, Depth = 0.0;
		if (!Reader.Item((*Edges)[Index], Where, Edge) || !Reader.String(Edge, TEXT("object"), Where, Object)
			|| !Reader.Vector(Edge, TEXT("start"), Where, Start) || !Reader.Vector(Edge, TEXT("end"), Where, End)
			|| !Reader.Vector(Edge, TEXT("normal"), Where, Normal)
			|| (bVault && (!Reader.Number(Edge, TEXT("height"), Where, Height) || !Reader.Number(Edge, TEXT("depth"), Where, Depth))))
		{
			return false;
		}
		Markers.Add(Out, Kind, FTransform(AlongX(End - Start), (Start + End) * 0.5));
		Markers.Object.Last() = Object;
		Markers.Normal.Last() = Normal;
		Markers.Length.Last() = FVector::Dist(Start, End);
		Markers.Height.Last() = Height;
		Markers.Depth.Last() = Depth;
	}
	return true;
}

bool ReadGameplay(FReader& Reader, const TSharedPtr<FJsonObject>& Root, FAgentPCGPoints& Out)
{
	FMarkers Markers;
	if (!ReadEdges(Reader, Root, TEXT("ledges"), TEXT("ledge"), false, Out, Markers)
		|| !ReadEdges(Reader, Root, TEXT("vaults"), TEXT("vault"), true, Out, Markers))
	{
		return false;
	}
	const FValues* Anchors = nullptr;
	if (!Reader.List(Root, TEXT("grapple_points"), Anchors, false))
	{
		return false;
	}
	for (int32 Index = 0; Index < Anchors->Num(); ++Index)
	{
		const FString Where = FString::Printf(TEXT("grapple_points[%d]"), Index);
		TSharedPtr<FJsonObject> Anchor;
		FVector Position, Normal;
		double Seen = 0.0;
		if (!Reader.Item((*Anchors)[Index], Where, Anchor) || !Reader.Vector(Anchor, TEXT("position"), Where, Position)
			|| !Reader.Vector(Anchor, TEXT("normal"), Where, Normal) || !Reader.Number(Anchor, TEXT("visible_from"), Where, Seen))
		{
			return false;
		}
		const FQuat Rotation = Normal.IsNearlyZero() ? FQuat::Identity : FRotationMatrix::MakeFromZ(Normal.GetSafeNormal()).ToQuat();
		Markers.Add(Out, TEXT("grapple"), FTransform(Rotation, Position));
		Markers.Normal.Last() = Normal;
		Markers.VisibleFrom.Last() = Seen;
	}
	const FValues* Climbable = nullptr;
	if (!Reader.List(Root, TEXT("climbable"), Climbable, false))
	{
		return false;
	}
	for (int32 Index = 0; Index < Climbable->Num(); ++Index)
	{
		const FString Where = FString::Printf(TEXT("climbable[%d]"), Index);
		TSharedPtr<FJsonObject> Wall;
		FString Object;
		FVector Min, Max;
		double Faces = 0.0;
		if (!Reader.Item((*Climbable)[Index], Where, Wall) || !Reader.String(Wall, TEXT("object"), Where, Object)
			|| !Reader.Number(Wall, TEXT("faces"), Where, Faces) || !Reader.Vector(Wall, TEXT("min"), Where, Min)
			|| !Reader.Vector(Wall, TEXT("max"), Where, Max))
		{
			return false;
		}
		Markers.Add(Out, TEXT("climbable"), FTransform((Min + Max) * 0.5));
		Markers.Object.Last() = Object;
		Markers.Faces.Last() = Faces;
	}
	const FValues* Tags = nullptr;
	if (!Reader.List(Root, TEXT("tags"), Tags, false))
	{
		return false;
	}
	for (int32 Index = 0; Index < Tags->Num(); ++Index)
	{
		const FString Where = FString::Printf(TEXT("tags[%d]"), Index);
		TSharedPtr<FJsonObject> Tagged;
		FString Object, Kind, Data;
		FVector Location, Scale;
		FQuat Rotation;
		if (!Reader.Item((*Tags)[Index], Where, Tagged) || !Reader.String(Tagged, TEXT("object"), Where, Object)
			|| !Reader.String(Tagged, TEXT("kind"), Where, Kind) || !Reader.Vector(Tagged, TEXT("location"), Where, Location)
			|| !Reader.Rotation(Tagged, TEXT("rotation"), Where, Rotation) || !Reader.Vector(Tagged, TEXT("scale"), Where, Scale))
		{
			return false;
		}
		const TSharedPtr<FJsonObject>* Fields = nullptr;
		if (Tagged->TryGetObjectField(TEXT("data"), Fields) && Fields->IsValid())
		{
			const TSharedRef<TJsonWriter<TCHAR, TCondensedJsonPrintPolicy<TCHAR>>> Writer =
				TJsonWriterFactory<TCHAR, TCondensedJsonPrintPolicy<TCHAR>>::Create(&Data);
			FJsonSerializer::Serialize(Fields->ToSharedRef(), Writer);
		}
		Markers.Add(Out, TEXT("tag"), FTransform(Rotation, Location, Scale));
		Markers.Object.Last() = Object;
		Markers.Tag.Last() = Kind;
		Markers.Data.Last() = Data;
	}
	Markers.MoveTo(Out);
	return true;
}

bool ReadPoints(FReader& Reader, const TSharedPtr<FJsonObject>& Root, FAgentPCGPoints& Out)
{
	const FValues* Points = nullptr;
	if (!Reader.List(Root, TEXT("points"), Points, true))
	{
		return false;
	}
	for (int32 Index = 0; Index < Points->Num(); ++Index)
	{
		TArray<double> Position;
		if (!Reader.Numbers((*Points)[Index], 3, FString::Printf(TEXT("points[%d]"), Index), Position))
		{
			return false;
		}
		Out.Transforms.Add(FTransform(FVector(Position[0], Position[1], Position[2])));
	}
	const int32 Count = Points->Num();
	const TSharedPtr<FJsonObject>* Attributes = nullptr;
	if (Root->HasField(TEXT("attributes")) && (!Root->TryGetObjectField(TEXT("attributes"), Attributes) || !Attributes->IsValid()))
	{
		return Reader.Fail(TEXT("attributes: expected an object of lists"));
	}
	if (Attributes)
	{
		for (const auto& Field : (*Attributes)->Values)
		{
			const FString Name(Field.Key.ToView());
			const FValues* Values = nullptr;
			if (!IsAttributeName(Name))
			{
				return Reader.Fail(FString::Printf(TEXT("attributes: %s is not an attribute name (letters, digits and _)"), *Name));
			}
			if (!Field.Value.IsValid() || !Field.Value->TryGetArray(Values) || Values->Num() != Count)
			{
				return Reader.Fail(FString::Printf(TEXT("attributes.%s: expected %d values, one per point"), *Name, Count));
			}
			const bool bStrings = Values->IsEmpty() || (*Values)[0]->Type == EJson::String;
			if (Name == TEXT("Kind") && !bStrings)
			{
				return Reader.Fail(TEXT("attributes.Kind: expected strings"));
			}
			TArray<FString> Strings;
			TArray<double> Numbers;
			for (int32 Index = 0; Index < Count; ++Index)
			{
				const TSharedPtr<FJsonValue>& Value = (*Values)[Index];
				const FString Where = FString::Printf(TEXT("attributes.%s[%d]"), *Name, Index);
				if (bStrings)
				{
					if (!Value.IsValid() || Value->Type != EJson::String)
					{
						return Reader.Fail(FString::Printf(TEXT("%s: expected a string, as the values before it"), *Where));
					}
					Strings.Add(Value->AsString());
				}
				else
				{
					double Number = 0.0;
					if (!Reader.Number(Value, FString::Printf(TEXT("%s (only numbers or only strings)"), *Where), Number))
					{
						return false;
					}
					Numbers.Add(Number);
				}
			}
			if (bStrings)
			{
				Out.Strings.Add(FName(*Name), MoveTemp(Strings));
			}
			else
			{
				Out.Numbers.Add(FName(*Name), MoveTemp(Numbers));
			}
		}
	}
	if (!Out.Strings.Contains(TEXT("Kind")))
	{
		TArray<FString> Kinds;
		Kinds.Init(TEXT("point"), Count);
		Out.Strings.Add(TEXT("Kind"), MoveTemp(Kinds));
	}
	return true;
}

template <typename T>
void AddColumns(UPCGMetadata* Metadata, const TMap<FName, TArray<T>>& Columns, const TConstArrayView<int64> Entries)
{
	for (const TPair<FName, TArray<T>>& Column : Columns)
	{
		FPCGMetadataAttribute<T>* Attribute = Metadata->FindOrCreateAttribute<T>(Column.Key, T{}, /*bAllowsInterpolation=*/false);
		if (!Attribute)
		{
			continue;
		}
		for (int32 Index = 0; Index < Entries.Num(); ++Index)
		{
			Attribute->SetValue(Entries[Index], Column.Value[Index]);
		}
	}
}
}  // namespace AgentPCGJsonRead

void FAgentPCGPoints::Reset()
{
	Format.Reset();
	Transforms.Reset();
	Strings.Reset();
	Numbers.Reset();
	Vectors.Reset();
	Paths.Reset();
}

bool AgentPCGJson::Parse(const FString& Text, FAgentPCGPoints& Out, FString& Error)
{
	using namespace AgentPCGJsonRead;
	Out.Reset();
	Error.Reset();
	TSharedPtr<FJsonObject> Root;
	if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) || !Root.IsValid())
	{
		Error = TEXT("the file is not a JSON object");
		return false;
	}
	FString Format, Target;
	if (!Root->TryGetStringField(TEXT("format"), Format))
	{
		Error = TEXT("no format: expected AGENT_LAYOUT, AGENT_GAMEPLAY or AGENT_POINTS");
		return false;
	}
	if (Format != TEXT("AGENT_LAYOUT") && Format != TEXT("AGENT_GAMEPLAY") && Format != TEXT("AGENT_POINTS"))
	{
		Error = FString::Printf(TEXT("%s is not a format this node reads (AGENT_LAYOUT, AGENT_GAMEPLAY or AGENT_POINTS)"), *Format);
		return false;
	}
	if (!Root->TryGetStringField(TEXT("target"), Target) || Target != TEXT("UE5"))
	{
		Error = FString::Printf(TEXT("the file is written for %s, not UE5: export it with target=\"UE5\""),
								Target.IsEmpty() ? TEXT("no target") : *Target);
		return false;
	}
	FReader Reader;
	FAgentPCGPoints Read;
	const bool bRead = Format == TEXT("AGENT_LAYOUT")	  ? ReadLayout(Reader, Root, Read)
					   : Format == TEXT("AGENT_GAMEPLAY") ? ReadGameplay(Reader, Root, Read)
														  : ReadPoints(Reader, Root, Read);
	if (!bRead)
	{
		Error = Reader.Error;
		return false;
	}
	Read.Format = Format;
	Out = MoveTemp(Read);
	return true;
}

void AgentPCGJson::Fill(const FAgentPCGPoints& Points, UPCGBasePointData* Data)
{
	using namespace AgentPCGJsonRead;
	check(Data);
	const int32 Count = Points.Num();
	Data->SetNumPoints(Count);
	Data->AllocateProperties(EPCGPointNativeProperties::Transform | EPCGPointNativeProperties::Seed | EPCGPointNativeProperties::MetadataEntry);
	auto Transforms = Data->GetTransformValueRange();
	auto Seeds = Data->GetSeedValueRange();
	auto Entries = Data->GetMetadataEntryValueRange();
	UPCGMetadata* Metadata = Data->MutableMetadata();
	TArray<int64> Keys;
	Keys.Reserve(Count);
	for (int32 Index = 0; Index < Count; ++Index)
	{
		const FTransform& Transform = Points.Transforms[Index];
		Transforms[Index] = Transform;
		Seeds[Index] = PCGHelpers::ComputeSeedFromPosition(Transform.GetLocation());
		Entries[Index] = Metadata->AddEntry();
		Keys.Add(Entries[Index]);
	}
	AddColumns<FString>(Metadata, Points.Strings, Keys);
	AddColumns<double>(Metadata, Points.Numbers, Keys);
	AddColumns<FVector>(Metadata, Points.Vectors, Keys);
	AddColumns<FSoftObjectPath>(Metadata, Points.Paths, Keys);
}

#if WITH_EDITOR
FText UPCGAgentJsonSettings::GetDefaultNodeTitle() const
{
	return LOCTEXT("NodeTitle", "Agent JSON");
}

FText UPCGAgentJsonSettings::GetNodeTooltipText() const
{
	return LOCTEXT("NodeTooltip", "Reads a BlenderAgent layout, gameplay or points file (written for UE5) into points with attributes.");
}
#endif

FPCGElementPtr UPCGAgentJsonSettings::CreateElement() const
{
	return MakeShared<FPCGAgentJsonElement>();
}

bool FPCGAgentJsonElement::ExecuteInternal(FPCGContext* Context) const
{
	check(Context);
	const UPCGAgentJsonSettings* Settings = Context->GetInputSettings<UPCGAgentJsonSettings>();
	check(Settings);
	const FString Path = FPaths::IsRelative(Settings->FilePath) ? FPaths::Combine(FPaths::ProjectDir(), Settings->FilePath)
																: Settings->FilePath;
	FString Text;
	if (Settings->FilePath.IsEmpty() || !FFileHelper::LoadFileToString(Text, *Path))
	{
		PCGE_LOG(Error, GraphAndLog, FText::Format(LOCTEXT("NoFile", "Agent JSON: cannot read '{0}'"), FText::FromString(Path)));
		return true;
	}
	FAgentPCGPoints Points;
	FString Error;
	if (!AgentPCGJson::Parse(Text, Points, Error))
	{
		PCGE_LOG(Error, GraphAndLog,
				 FText::Format(LOCTEXT("BadFile", "Agent JSON: {0}: {1}"), FText::FromString(Path), FText::FromString(Error)));
		return true;
	}
	UPCGBasePointData* Data = FPCGContext::NewPointData_AnyThread(Context);
	AgentPCGJson::Fill(Points, Data);
	FPCGTaggedData& Output = Context->OutputData.TaggedData.Emplace_GetRef();
	Output.Data = Data;
	return true;
}

#undef LOCTEXT_NAMESPACE
