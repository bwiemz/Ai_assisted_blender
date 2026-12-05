// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AnimGraphNode_AgentSpringBones.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(AnimGraphNode_AgentSpringBones)

#define LOCTEXT_NAMESPACE "AgentSpringBones"

FText UAnimGraphNode_AgentSpringBones::GetControllerDescription() const
{
	return LOCTEXT("Description", "Spring Bones (BlenderAgent)");
}

FText UAnimGraphNode_AgentSpringBones::GetTooltipText() const
{
	return LOCTEXT("Tooltip", "Simulates the spring bones of a BlenderAgent springs asset (DA_<name>_Springs, imported "
		"from <name>.springs.json) as Blender's preview does. Put it after the animation; set Step Rate to the frame "
		"rate the springs were previewed at.");
}

FText UAnimGraphNode_AgentSpringBones::GetNodeTitle(ENodeTitleType::Type TitleType) const
{
	if (TitleType == ENodeTitleType::ListView || TitleType == ENodeTitleType::MenuTitle || Node.SpringData == nullptr)
	{
		return GetControllerDescription();
	}
	return FText::Format(LOCTEXT("Title", "{0}\n{1}"), GetControllerDescription(),
		FText::FromString(Node.SpringData->GetName()));
}

#undef LOCTEXT_NAMESPACE
