// SPDX-FileCopyrightText: 2026 Blender Authors
//
// SPDX-License-Identifier: GPL-2.0-or-later

#include "AgentPCGLibrary.h"

#include "PCGComponent.h"
#include "PCGGraph.h"

bool UAgentPCGLibrary::Generate(UPCGComponent* Component, bool bForce)
{
	if (!Component || !Component->GetGraph())
	{
		return false;
	}
	Component->GenerateLocal(bForce);
	return true;
}

bool UAgentPCGLibrary::IsGenerating(const UPCGComponent* Component)
{
	return Component && Component->IsGenerating();
}
