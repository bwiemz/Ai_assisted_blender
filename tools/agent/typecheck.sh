#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# Type-check the agent toolkit (paths and rules in pyrightconfig.json at the repository root)
# against fake-bpy-module stubs installed in a typing-only venv, created on first use.
#
# Those stubs miss much of what Blender has, so typing-baseline.json lists what is found and
# known: only something new fails. To take the findings of today as known: --writebaseline.
#
# Usage: tools/agent/typecheck.sh [basedpyright args...]

set -euo pipefail

root="${BLENDER_AGENT_ROOT:-${HOME}/BlenderAgent}"
venv="${root}/.venv-typing"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ ! -x "${venv}/bin/python" ]]; then
    uv venv "${venv}" --python 3.13 -q
fi
# Takes no time when they are there. Other versions find other things.
uv pip sync --python "${venv}/bin/python" -q "${repo}/tools/agent/typing-requirements.txt"
PATH="${venv}/bin:${PATH}"
# Each thread reads the stubs for itself, some 1.5 GB: more than four help little.
threads="$(getconf _NPROCESSORS_ONLN)"
threads="$((threads < 4 ? threads : 4))"

cd "${repo}"

# Options go to every check; file paths go to the check whose project holds them. With no
# paths, all four projects are checked whole.
options=()
toolkit_paths=()
server_paths=()
critic_paths=()
triage_paths=()
for arg in "$@"; do
    if [[ "${arg}" == -* ]]; then
        options+=("${arg}")
    elif [[ "$(realpath -m "${arg}")" == "${repo}/tools/agent/mcp_server"* ]]; then
        server_paths+=("${arg}")
    elif [[ "$(realpath -m "${arg}")" == "${repo}/tools/agent/critic"* ]]; then
        critic_paths+=("${arg}")
    elif [[ "$(realpath -m "${arg}")" == "${repo}/tools/agent/triage"* ]]; then
        triage_paths+=("${arg}")
    else
        toolkit_paths+=("${arg}")
    fi
done
any_paths=$(( ${#toolkit_paths[@]} + ${#server_paths[@]} + ${#critic_paths[@]} + ${#triage_paths[@]} ))

status=0
if [[ ${any_paths} -eq 0 || ${#toolkit_paths[@]} -gt 0 ]]; then
    basedpyright --threads "${threads}" --pythonpath "${venv}/bin/python" "${options[@]}" "${toolkit_paths[@]}" || status=$?
fi

# BlenderAgent's own MCP server files, against the installed server's venv (it has `mcp`).
if [[ ${any_paths} -eq 0 || ${#server_paths[@]} -gt 0 ]]; then
    mcp_venv_python="${root}/install/mcp_server/.venv/bin/python"
    if [[ -x "${mcp_venv_python}" ]]; then
        basedpyright -p tools/agent/mcp_server --pythonpath "${mcp_venv_python}" "${options[@]}" \
            "${server_paths[@]}" || status=$?
    else
        echo "skipped MCP server files: run tools/agent/install.sh first (needs ${mcp_venv_python})" >&2
    fi
fi

# The critic and its models, against the installed critic's venv (it has torch and transformers).
if [[ ${any_paths} -eq 0 || ${#critic_paths[@]} -gt 0 ]]; then
    critic_venv_python="${root}/install/critic/.venv/bin/python"
    if [[ -x "${critic_venv_python}" ]]; then
        basedpyright -p tools/agent/critic --pythonpath "${critic_venv_python}" "${options[@]}" \
            "${critic_paths[@]}" || status=$?
    else
        echo "skipped the critic: run tools/agent/install.sh first (needs ${critic_venv_python})" >&2
    fi
fi

# The triage app, against the installed triage venv (it has FastAPI).
if [[ ${any_paths} -eq 0 || ${#triage_paths[@]} -gt 0 ]]; then
    triage_venv_python="${root}/install/triage/.venv/bin/python"
    if [[ -x "${triage_venv_python}" ]]; then
        basedpyright -p tools/agent/triage --pythonpath "${triage_venv_python}" "${options[@]}" \
            "${triage_paths[@]}" || status=$?
    else
        echo "skipped the triage app: run tools/agent/install.sh first (needs ${triage_venv_python})" >&2
    fi
fi
exit "${status}"
