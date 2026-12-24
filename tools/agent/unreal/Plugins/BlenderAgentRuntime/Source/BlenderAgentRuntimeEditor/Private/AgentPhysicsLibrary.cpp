// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentPhysicsLibrary.h"

#include "AnimationRuntime.h"
#include "Dom/JsonObject.h"
#include "Dom/JsonValue.h"
#include "Engine/SkeletalMesh.h"
#include "Misc/FileHelper.h"
#include "PhysicsAssetUtils.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/PhysicsConstraintTemplate.h"
#include "PhysicsEngine/SkeletalBodySetup.h"
#include "ReferenceSkeleton.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

DEFINE_LOG_CATEGORY_STATIC(LogAgentPhysics, Log, All);

namespace AgentPhysicsJson
{
/** How far a unit axis of the file may be from length 1, and two axes from a right angle (cosine). */
constexpr double AxisTolerance = 1e-2;
/** How far a bone's scale at rest may be, on any axis, from its X scale (a fraction of it). */
constexpr double ScaleTolerance = 1e-3;

enum class EKind : uint8
{
	Hinge,
	Cone,
	Locked,
};

struct FBody
{
	FName Bone;
	bool bBox = false;
	FVector Center = FVector::ZeroVector;
	FVector AxisX = FVector::XAxisVector;
	FVector AxisY = FVector::YAxisVector;
	double Radius = 0.0;
	double Length = 0.0;
	double Mass = 0.0;
	/** The bone's scale at rest, the same on every axis: Unreal scales the body's shapes by it. */
	double Scale = 1.0;
};

struct FJoint
{
	FName Bone;
	FName Parent;
	EKind Kind = EKind::Locked;
	double Swing1 = 0.0;
	double Swing2 = 0.0;
	double Twist = 0.0;
	FVector Position = FVector::ZeroVector;
	FVector TwistAxis = FVector::XAxisVector;
	FVector Swing1Axis = FVector::ZAxisVector;
};

static bool Fail(FString& OutError, const FString& Message)
{
	OutError = Message;
	return false;
}

/** A JSON number, finite (Unreal's TryGetNumber also takes a string of one: not here). */
static bool IsNumber(const TSharedPtr<FJsonValue>& Value, double& Out)
{
	return Value.IsValid() && Value->Type == EJson::Number && Value->TryGetNumber(Out) && FMath::IsFinite(Out);
}

/** Field of Object as a number from Low to High (above Low when bAboveLow). */
static bool Number(const TSharedPtr<FJsonObject>& Object, const FString& Where, const TCHAR* Field, double Low,
	double High, bool bAboveLow, double& Out, FString& OutError)
{
	if (!IsNumber(Object->TryGetField(Field), Out) || Out < Low || (bAboveLow && Out == Low) || Out > High)
	{
		return Fail(OutError, FString::Printf(TEXT("%s: %s must be a number %s %g%s"), *Where, Field,
			bAboveLow ? TEXT("above") : TEXT("from"), Low,
			High < TNumericLimits<double>::Max() ? *FString::Printf(TEXT(" to %g"), High) : TEXT("")));
	}
	return true;
}

static bool Vector(const TSharedPtr<FJsonObject>& Object, const FString& Where, const TCHAR* Field, FVector& Out,
	FString& OutError)
{
	const TArray<TSharedPtr<FJsonValue>>* Values = nullptr;
	if (!Object->TryGetArrayField(Field, Values) || Values->Num() != 3)
	{
		return Fail(OutError, FString::Printf(TEXT("%s: %s must be 3 numbers"), *Where, Field));
	}
	for (int32 Axis = 0; Axis < 3; ++Axis)
	{
		double Value = 0.0;
		if (!IsNumber((*Values)[Axis], Value))
		{
			return Fail(OutError, FString::Printf(TEXT("%s: %s must be 3 numbers"), *Where, Field));
		}
		Out[Axis] = Value;
	}
	return true;
}

/** Field of Object as a unit vector. */
static bool Axis(const TSharedPtr<FJsonObject>& Object, const FString& Where, const TCHAR* Field, FVector& Out,
	FString& OutError)
{
	if (!Vector(Object, Where, Field, Out, OutError))
	{
		return false;
	}
	if (FMath::Abs(Out.Size() - 1.0) > AxisTolerance)
	{
		return Fail(OutError, FString::Printf(TEXT("%s: %s must be a unit vector, not %s"), *Where, Field, *Out.ToString()));
	}
	Out.Normalize();
	return true;
}

static bool Square(const FVector& A, const FVector& B, const FString& Where, const TCHAR* What, FString& OutError)
{
	if (FMath::Abs(FVector::DotProduct(A, B)) > AxisTolerance)
	{
		return Fail(OutError, FString::Printf(TEXT("%s: %s must be at right angles"), *Where, What));
	}
	return true;
}

static bool Name(const TSharedPtr<FJsonObject>& Object, const FString& Where, const TCHAR* Field, FName& Out,
	FString& OutError)
{
	FString Text;
	if (!Object->TryGetStringField(Field, Text) || Text.IsEmpty())
	{
		return Fail(OutError, FString::Printf(TEXT("%s: %s must be a bone name"), *Where, Field));
	}
	Out = FName(*Text);
	return true;
}

static bool Objects(const TSharedPtr<FJsonObject>& Root, const TCHAR* Field, TArray<TSharedPtr<FJsonObject>>& Out,
	FString& OutError)
{
	const TArray<TSharedPtr<FJsonValue>>* Values = nullptr;
	if (!Root->TryGetArrayField(Field, Values))
	{
		return Fail(OutError, FString::Printf(TEXT("%s must be a list"), Field));
	}
	for (int32 Index = 0; Index < Values->Num(); ++Index)
	{
		const TSharedPtr<FJsonObject>* Object = nullptr;
		if (!(*Values)[Index].IsValid() || !(*Values)[Index]->TryGetObject(Object))
		{
			return Fail(OutError, FString::Printf(TEXT("%s[%d] must be an object"), Field, Index));
		}
		Out.Add(*Object);
	}
	return true;
}

/**
 * Bone of Mesh at rest in its component space: it must be there, and scaled the same on every axis (above 0), as
 * Unreal's import scales a Blender rig (100 times, from its armature object). Unreal scales a body's shapes by its
 * bone's scale, a capsule's radius by the larger of X and Y: only a uniform scale keeps the file's shapes.
 */
static bool Rest(const USkeletalMesh* Mesh, FName Bone, const FString& Where, FTransform& Out, FString& OutError)
{
	const FReferenceSkeleton& Skeleton = Mesh->GetRefSkeleton();
	const int32 Index = Skeleton.FindBoneIndex(Bone);
	if (Index == INDEX_NONE)
	{
		return Fail(OutError, FString::Printf(TEXT("%s: %s has no bone '%s'"), *Where, *Mesh->GetName(), *Bone.ToString()));
	}
	Out = FAnimationRuntime::GetComponentSpaceTransformRefPose(Skeleton, Index);
	const FVector Scale = Out.GetScale3D();
	if (!(Scale.X > 0.0) || !Scale.Equals(FVector(Scale.X), Scale.X * ScaleTolerance))
	{
		return Fail(OutError, FString::Printf(TEXT("%s: bone '%s' is scaled unevenly at rest (%s): Unreal would stretch "
			"its shapes (a bone's scale must be the same on every axis, above 0)"), *Where, *Bone.ToString(),
			*Scale.ToString()));
	}
	return true;
}

static bool ReadBody(const USkeletalMesh* Mesh, const TSharedPtr<FJsonObject>& Object, int32 Index, FBody& Out,
	FString& OutError)
{
	if (!Name(Object, FString::Printf(TEXT("bodies[%d]"), Index), TEXT("bone"), Out.Bone, OutError))
	{
		return false;
	}
	const FString Where = FString::Printf(TEXT("body of '%s'"), *Out.Bone.ToString());
	FTransform Bone;
	if (!Rest(Mesh, Out.Bone, Where, Bone, OutError))
	{
		return false;
	}
	Out.Scale = Bone.GetScale3D().X;
	FString Shape;
	Object->TryGetStringField(TEXT("shape"), Shape);
	if (Shape != TEXT("CAPSULE") && Shape != TEXT("BOX"))
	{
		return Fail(OutError, FString::Printf(TEXT("%s: shape must be CAPSULE or BOX, not '%s'"), *Where, *Shape));
	}
	Out.bBox = Shape == TEXT("BOX");
	const TSharedPtr<FJsonObject>* Axes = nullptr;
	if (!Object->TryGetObjectField(TEXT("axes"), Axes))
	{
		return Fail(OutError, FString::Printf(TEXT("%s: axes must hold x and y"), *Where));
	}
	return Vector(Object, Where, TEXT("center"), Out.Center, OutError)
		&& Axis(*Axes, Where, TEXT("x"), Out.AxisX, OutError) && Axis(*Axes, Where, TEXT("y"), Out.AxisY, OutError)
		&& Square(Out.AxisX, Out.AxisY, Where, TEXT("axes x and y"), OutError)
		&& Number(Object, Where, TEXT("radius"), 0.0, TNumericLimits<double>::Max(), true, Out.Radius, OutError)
		&& Number(Object, Where, TEXT("length"), 0.0, TNumericLimits<double>::Max(), false, Out.Length, OutError)
		&& Number(Object, Where, TEXT("mass"), 0.0, TNumericLimits<double>::Max(), true, Out.Mass, OutError);
}

static bool ReadJoint(const TSharedPtr<FJsonObject>& Object, int32 Index, const TSet<FName>& Bodies, FJoint& Out,
	FString& OutError)
{
	if (!Name(Object, FString::Printf(TEXT("joints[%d]"), Index), TEXT("bone"), Out.Bone, OutError))
	{
		return false;
	}
	const FString Where = FString::Printf(TEXT("joint of '%s'"), *Out.Bone.ToString());
	if (!Name(Object, Where, TEXT("parent"), Out.Parent, OutError))
	{
		return false;
	}
	for (const FName Bone : {Out.Bone, Out.Parent})
	{
		if (!Bodies.Contains(Bone))
		{
			return Fail(OutError, FString::Printf(TEXT("%s: bone '%s' has no body"), *Where, *Bone.ToString()));
		}
	}
	if (Out.Bone == Out.Parent)
	{
		return Fail(OutError, FString::Printf(TEXT("%s: its parent is its own bone"), *Where));
	}
	FString Kind;
	Object->TryGetStringField(TEXT("kind"), Kind);
	if (Kind == TEXT("HINGE"))
	{
		Out.Kind = EKind::Hinge;
	}
	else if (Kind == TEXT("CONE"))
	{
		Out.Kind = EKind::Cone;
	}
	else if (Kind == TEXT("LOCKED"))
	{
		Out.Kind = EKind::Locked;
	}
	else
	{
		return Fail(OutError, FString::Printf(TEXT("%s: kind must be HINGE, CONE or LOCKED, not '%s'"), *Where, *Kind));
	}
	return Number(Object, Where, TEXT("swing1"), 0.0, 180.0, false, Out.Swing1, OutError)
		&& Number(Object, Where, TEXT("swing2"), 0.0, 180.0, false, Out.Swing2, OutError)
		&& Number(Object, Where, TEXT("twist"), 0.0, 180.0, false, Out.Twist, OutError)
		&& Vector(Object, Where, TEXT("position"), Out.Position, OutError)
		&& Axis(Object, Where, TEXT("twist_axis"), Out.TwistAxis, OutError)
		&& Axis(Object, Where, TEXT("swing1_axis"), Out.Swing1Axis, OutError)
		&& Square(Out.TwistAxis, Out.Swing1Axis, Where, TEXT("twist_axis and swing1_axis"), OutError);
}

/** Text as a ragdoll for Mesh: every body and joint read and checked, or false and why. */
static bool Read(const USkeletalMesh* Mesh, const FString& Text, TArray<FBody>& OutBodies, TArray<FJoint>& OutJoints,
	FString& OutError)
{
	TSharedPtr<FJsonObject> Root;
	if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) || !Root.IsValid())
	{
		return Fail(OutError, TEXT("not a JSON object"));
	}
	FString Format, Target;
	double Version = 0.0;
	if (!Root->TryGetStringField(TEXT("format"), Format) || Format != TEXT("agent.physics")
		|| !IsNumber(Root->TryGetField(TEXT("version")), Version) || Version != 1.0)
	{
		return Fail(OutError, TEXT("not a ragdoll (format agent.physics, version 1)"));
	}
	if (!Root->TryGetStringField(TEXT("target"), Target) || Target != TEXT("UE5"))
	{
		return Fail(OutError, FString::Printf(TEXT("a ragdoll for '%s', not UE5: its axes and units are not Unreal's"), *Target));
	}
	TArray<TSharedPtr<FJsonObject>> Bodies, Joints;
	if (!Objects(Root, TEXT("bodies"), Bodies, OutError) || !Objects(Root, TEXT("joints"), Joints, OutError))
	{
		return false;
	}
	if (Bodies.IsEmpty())
	{
		return Fail(OutError, TEXT("bodies must not be empty"));
	}
	TSet<FName> Bones;
	for (int32 Index = 0; Index < Bodies.Num(); ++Index)
	{
		FBody& Body = OutBodies.AddDefaulted_GetRef();
		if (!ReadBody(Mesh, Bodies[Index], Index, Body, OutError))
		{
			return false;
		}
		bool bTwice = false;
		Bones.Add(Body.Bone, &bTwice);
		if (bTwice)
		{
			return Fail(OutError, FString::Printf(TEXT("two bodies on bone '%s'"), *Body.Bone.ToString()));
		}
	}
	TSet<FName> Jointed;
	for (int32 Index = 0; Index < Joints.Num(); ++Index)
	{
		FJoint& Joint = OutJoints.AddDefaulted_GetRef();
		if (!ReadJoint(Joints[Index], Index, Bones, Joint, OutError))
		{
			return false;
		}
		bool bTwice = false;
		Jointed.Add(Joint.Bone, &bTwice);
		if (bTwice)
		{
			return Fail(OutError, FString::Printf(TEXT("two joints on bone '%s'"), *Joint.Bone.ToString()));
		}
	}
	return true;
}

/** Bone of Mesh at rest in its component space (Read checked it is there, scaled evenly). */
static FTransform RestOf(const USkeletalMesh* Mesh, FName Bone)
{
	const FReferenceSkeleton& Skeleton = Mesh->GetRefSkeleton();
	return FAnimationRuntime::GetComponentSpaceTransformRefPose(Skeleton, Skeleton.FindBoneIndex(Bone));
}

/** Motion for an angle of Degrees either way: limited, or locked at 0. */
static EAngularConstraintMotion Motion(double Degrees)
{
	return Degrees > 0.0 ? ACM_Limited : ACM_Locked;
}
}

UPhysicsAsset* UAgentPhysicsLibrary::BuildPhysicsAsset(USkeletalMesh* Mesh, const FString& JsonPath)
{
	using namespace AgentPhysicsJson;
	if (!Mesh)
	{
		UE_LOG(LogAgentPhysics, Warning, TEXT("BuildPhysicsAsset: the mesh is None"));
		return nullptr;
	}
	UPhysicsAsset* Asset = Mesh->GetPhysicsAsset();
	if (!Asset)
	{
		UE_LOG(LogAgentPhysics, Warning, TEXT("BuildPhysicsAsset: %s has no physics asset (make one first: "
			"SkeletalMeshEditorSubsystem.create_physics_asset)"), *Mesh->GetName());
		return nullptr;
	}
	FString Text;
	if (!FFileHelper::LoadFileToString(Text, *JsonPath))
	{
		UE_LOG(LogAgentPhysics, Warning, TEXT("BuildPhysicsAsset: cannot read '%s'"), *JsonPath);
		return nullptr;
	}
	TArray<FBody> Bodies;
	TArray<FJoint> Joints;
	FString Error;
	if (!Read(Mesh, Text, Bodies, Joints, Error))
	{
		UE_LOG(LogAgentPhysics, Warning, TEXT("BuildPhysicsAsset: %s: %s; %s is unchanged"), *JsonPath, *Error,
			*Asset->GetName());
		return nullptr;
	}

	// Asked before anything goes: denied, CreateNewConstraint would fail with the old bodies gone.
	if (!Joints.IsEmpty() && !FPhysicsAssetUtils::CanCreateConstraints())
	{
		UE_LOG(LogAgentPhysics, Warning, TEXT("BuildPhysicsAsset: this editor may not create physics constraints (its asset "
			"class permission list denies them); %s is unchanged"), *Asset->GetName());
		return nullptr;
	}

	// Every body and constraint Unreal made goes (their collision pairs with them), then the file's.
	Asset->Modify();
	while (Asset->ConstraintSetup.Num() > 0)
	{
		FPhysicsAssetUtils::DestroyConstraint(Asset, Asset->ConstraintSetup.Num() - 1);
	}
	while (Asset->SkeletalBodySetups.Num() > 0)
	{
		FPhysicsAssetUtils::DestroyBody(Asset, Asset->SkeletalBodySetups.Num() - 1);
	}
	// Unreal's own defaults for the bodies it makes: none collides with another.
	const FPhysAssetCreateParams Params;
	for (const FBody& Body : Bodies)
	{
		USkeletalBodySetup* Setup = Asset->SkeletalBodySetups[FPhysicsAssetUtils::CreateNewBody(Asset, Body.Bone, Params)];
		Setup->Modify();
		Setup->AggGeom.EmptyElements();
		// The shape's Z axis on the file's y: a capsule lies along it. Its place in the bone's space (SetTransform
		// keeps no scale) and its sizes are the file's divided by the bone's scale, which Unreal multiplies back.
		const FTransform Place(FRotationMatrix::MakeFromZX(Body.AxisY, Body.AxisX).ToQuat(), Body.Center);
		const FTransform Local = Place.GetRelativeTransform(RestOf(Mesh, Body.Bone));
		const double Radius = Body.Radius / Body.Scale;
		const double Length = Body.Length / Body.Scale;
		if (Body.bBox)
		{
			const float Across = static_cast<float>(2.0 * Radius);
			FKBoxElem Box(Across, Across, static_cast<float>(Length + 2.0 * Radius));
			Box.SetTransform(Local);
			Setup->AggGeom.BoxElems.Add(Box);
		}
		else
		{
			FKSphylElem Capsule(static_cast<float>(Radius), static_cast<float>(Length));
			Capsule.SetTransform(Local);
			Setup->AggGeom.SphylElems.Add(Capsule);
		}
		Setup->DefaultInstance.SetMassOverride(static_cast<float>(Body.Mass), true);
		Setup->InvalidatePhysicsData();
		Setup->CreatePhysicsMeshes();
	}
	for (const FJoint& Joint : Joints)
	{
		UPhysicsConstraintTemplate* Template = Asset->ConstraintSetup[FPhysicsAssetUtils::CreateNewConstraint(Asset, Joint.Bone)];
		FConstraintInstance& Instance = Template->DefaultInstance;
		Instance.ConstraintBone1 = Joint.Bone;
		Instance.ConstraintBone2 = Joint.Parent;
		// Twist about the frame's X, swing 1 about its Z, swing 2 about its Y; every limit is symmetric about the
		// frames' alignment, so a hinge's 0 to swing1 is half that either way of a parent frame turned half.
		const FQuat Child = FRotationMatrix::MakeFromXZ(Joint.TwistAxis, Joint.Swing1Axis).ToQuat();
		FQuat Parent = Child;
		if (Joint.Kind == EKind::Hinge)
		{
			Parent = FQuat(Child.GetAxisZ(), FMath::DegreesToRadians(Joint.Swing1 / 2.0)) * Child;
			Instance.SetAngularSwing1Limit(Motion(Joint.Swing1), static_cast<float>(Joint.Swing1 / 2.0));
			Instance.SetAngularSwing2Limit(ACM_Locked, 0.0f);
			Instance.SetAngularTwistLimit(ACM_Locked, 0.0f);
		}
		else if (Joint.Kind == EKind::Cone)
		{
			Instance.SetAngularSwing1Limit(Motion(Joint.Swing1), static_cast<float>(Joint.Swing1));
			Instance.SetAngularSwing2Limit(Motion(Joint.Swing2), static_cast<float>(Joint.Swing2));
			Instance.SetAngularTwistLimit(Motion(Joint.Twist), static_cast<float>(Joint.Twist));
		}
		else
		{
			Instance.SetAngularSwing1Limit(ACM_Locked, 0.0f);
			Instance.SetAngularSwing2Limit(ACM_Locked, 0.0f);
			Instance.SetAngularTwistLimit(ACM_Locked, 0.0f);
		}
		// Each frame in its bone's space: SetRefFrame keeps the position (divided by the bone's scale, which
		// Unreal's ScalePosition multiplies back) and the unit axes.
		Instance.SetRefFrame(EConstraintFrame::Frame1,
			FTransform(Child, Joint.Position).GetRelativeTransform(RestOf(Mesh, Joint.Bone)));
		Instance.SetRefFrame(EConstraintFrame::Frame2,
			FTransform(Parent, Joint.Position).GetRelativeTransform(RestOf(Mesh, Joint.Parent)));
		Template->SetDefaultProfile(Instance);
	}
	Asset->UpdateBodySetupIndexMap();
	Asset->UpdateBoundsBodiesArray();
	Asset->MarkPackageDirty();
	Asset->PostEditChange();
	Asset->RefreshPhysicsAssetChange();
	UE_LOG(LogAgentPhysics, Log, TEXT("BuildPhysicsAsset: %s holds %d bodies and %d joints from %s"), *Asset->GetName(),
		Bodies.Num(), Joints.Num(), *JsonPath);
	return Asset;
}
