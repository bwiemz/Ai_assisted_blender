#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# Type-check the agent toolkit (paths and rules in pyrightconfig.json at the repository root)
# against fake-bpy-module stubs installed in a typing-only venv, created on first use.
#
# Usage: tools/agent/typecheck.sh [basedpyright args...]

set -euo pipefail

root="${BLENDER_AGENT_ROOT:-${HOME}/BlenderAgent}"
venv="${root}/.venv-typing"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ ! -x "${venv}/bin/python" ]]; then
    uv venv "${venv}" --python 3.13 -q
    uv pip install --python "${venv}/bin/python" -q fake-bpy-module numpy
fi

cd "${repo}"
exec basedpyright --pythonpath "${venv}/bin/python" "$@"

