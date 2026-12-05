// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "CoreMinimal.h"
#include "AnimGraphNode_SkeletalControlBase.h"
#include "AnimNode_AgentSpringBones.h"

#include "AnimGraphNode_AgentSpringBones.generated.h"

/** The AnimGraph node of FAnimNode_AgentSpringBones: BlenderAgent's spring bones, simulated after the animation. */
UCLASS()
class BLENDERAGENTRUNTIMEEDITOR_API UAnimGraphNode_AgentSpringBones : public UAnimGraphNode_SkeletalControlBase
{
	GENERATED_BODY()

public:
	UPROPERTY(EditAnywhere, Category = "Settings")
	FAnimNode_AgentSpringBones Node;

	// UEdGraphNode interface
	virtual FText GetNodeTitle(ENodeTitleType::Type TitleType) const override;
	virtual FText GetTooltipText() const override;

protected:
	// UAnimGraphNode_SkeletalControlBase interface
	virtual FText GetControllerDescription() const override;
	virtual const FAnimNode_SkeletalControlBase* GetNode() const override { return &Node; }
};
