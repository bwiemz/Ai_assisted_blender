#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# Check the style of the agent's Python files, as GitHub does for each pull request.
#
# Usage: tools/agent/lint.sh [ruff check args, such as --fix, or files...]

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Another version has other rules. uv fetches this one the first time.
ruff=(uvx --quiet ruff@0.17.8 check)

options=()
paths=()
for arg in "$@"; do
    if [[ "${arg}" == -* ]]; then options+=("${arg}"); else paths+=("${arg}"); fi
done
if [[ ${#paths[@]} -eq 0 ]]; then
    paths=(scripts/modules/agent scripts/modules/agent_labels scripts/modules/agent_generator
        scripts/modules/agent_listener scripts/modules/agent_speaker scripts/modules/agent_tracker
        scripts/addons_core/agent_bridge tests/python/agent tools/agent)
fi
exec "${ruff[@]}" ${options[@]+"${options[@]}"} "${paths[@]}"
