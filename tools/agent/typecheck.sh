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
basedpyright --pythonpath "${venv}/bin/python" "$@"

# BlenderAgent's own MCP server files, against the installed server's venv (it has `mcp`).
mcp_venv_python="${root}/install/mcp_server/.venv/bin/python"
if [[ -x "${mcp_venv_python}" ]]; then
    basedpyright -p tools/agent/mcp_server --pythonpath "${mcp_venv_python}" "$@"
else
    echo "skipped MCP server files: run tools/agent/install.sh first (needs ${mcp_venv_python})" >&2
fi
