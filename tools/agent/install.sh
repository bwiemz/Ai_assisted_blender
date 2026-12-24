#!/usr/bin/env bash
# Install the BlenderAgent build next to (never over) a stock Blender.
#
#   tools/agent/install.sh
#
# - installs the build into ${BLENDER_AGENT_INSTALL_DIR}
# - copies Cycles GPU kernels from a stock build of the same Cycles source, unless build.sh made them
# - creates the portable config folder so this build never reads ~/.config/blender
# - applies the build's preferences (online access, auto-exec, Agent MCP Bridge enabled);
#   other preferences are loaded and kept
# - installs the MCP server copy with API docs generated from this build
# - copies tools/agent/unreal (the Unreal round-trip and its plugin) to ${root}/install/unreal,
#   where agent.export.verify(..., unreal=True) finds it once the worktree is gone
# - copies tools/agent/critic (the critic worker) to ${root}/install/critic and syncs its venv
# - copies tools/agent/triage (the triage web app) to ${root}/install/triage and syncs its venv
# - links ~/.local/bin/blender-agent
set -euo pipefail

# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
# A stock build of this version, whose Cycles kernels can be used if its Cycles is the same.
stock_dir="${BLENDER_AGENT_STOCK_DIR:-}"
if [[ -z "${stock_dir}" ]]; then
  for candidate in "${HOME}/Downloads/blender-${version}"*linux* "${HOME}/Downloads/blender-${version}"*linux*/blender-*; do
    if [[ -d "${candidate}/${version}/scripts" ]]; then
      stock_dir="${candidate}"
    fi
  done
fi
readonly stock_dir
readonly mcp_dst="${root}/install/mcp_server"
readonly unreal_dst="${root}/install/unreal"
readonly critic_dst="${root}/install/critic"
readonly triage_dst="${root}/install/triage"
# Stock Blender MCP extension: only read, to copy its bundled user manual.
readonly stock_mcp_dir="${BLENDER_AGENT_STOCK_MCP_DIR:-${HOME}/.config/Claude/Claude Extensions/ant.dir.gh.blender.blender-mcp}"

refuse_protected "${install_dir}" "the install directory"
refuse_protected "${mcp_dst}" "the MCP server directory"
refuse_protected "${unreal_dst}" "the Unreal tools directory"
refuse_protected "${critic_dst}" "the critic worker directory"
refuse_protected "${triage_dst}" "the triage app directory"

# Blender's own variables would move the user config out of portable/; the agent build ignores them.
agent_blender=(env -u BLENDER_USER_RESOURCES -u BLENDER_USER_CONFIG -u BLENDER_USER_SCRIPTS
  -u BLENDER_USER_EXTENSIONS -u BLENDER_USER_DATAFILES "${install_dir}/blender")

cmake --install "${build_dir}" >/dev/null

# Cycles GPU kernels run only with the Cycles source they were compiled from: with another's, a
# render crashes or draws garbage. build.sh compiles them when it can; else a stock build's are
# copied, if its kernel source is this build's; else there are none, and Cycles uses the CPU.
readonly cycles_dst="${install_dir}/${version}/scripts/addons_core/cycles"
readonly cycles_src="${stock_dir}/${version}/scripts/addons_core/cycles"
if ! grep -q '^WITH_CYCLES_CUDA_BINARIES:BOOL=ON$' "${build_dir}/CMakeCache.txt"; then
  # Ones left by an earlier install may be of an older source.
  rm -f "${cycles_dst}"/lib/kernel_*.zst
  if [[ -n "${stock_dir}" ]] && same_cycles_source "${cycles_dst}/source" "${cycles_src}/source"; then
    mkdir -p "${cycles_dst}/lib"
    cp "${cycles_src}"/lib/kernel_sm_*.cubin.zst "${cycles_src}"/lib/kernel_compute_*.ptx.zst \
      "${cycles_src}"/lib/kernel_optix*.ptx.zst "${cycles_dst}/lib/" 2>/dev/null || true
    echo "copied Cycles GPU kernels from ${stock_dir}"
  else
    cat >&2 <<EOF
No Cycles GPU kernels: Cycles renders on the CPU (EEVEE still draws on the GPU). To get them, either
- install a CUDA toolkit (12.9 or 13) and run tools/agent/build.sh and this script again, or
- set BLENDER_AGENT_STOCK_DIR to a stock Blender ${version} built from the same Cycles source.
EOF
  fi
fi

# A folder named "portable" next to the binary makes Blender keep its config there.
mkdir -p "${install_dir}/portable"
"${agent_blender[@]}" --background --python-exit-code 1 \
  --python "${src_dir}/tools/agent/agent_userprefs.py" >/dev/null 2>&1 || {
  echo "writing preferences failed; rerun: ${install_dir}/blender -b --python ${src_dir}/tools/agent/agent_userprefs.py" >&2
  exit 1
}

# MCP server: a stable copy outside the worktree, so the MCP entry survives worktree removal.
if [[ -d "${src_dir}/tools/agent/mcp_server" ]]; then
  mkdir -p "${mcp_dst}"
  # Excluded paths are also protected from --delete: the venv and the docs made below.
  rsync -a --delete --exclude ".venv" --exclude "__pycache__" --exclude "*.egg-info" \
    --exclude "/blmcp/data/api" --exclude "/blmcp/data/manual" \
    "${src_dir}/tools/agent/mcp_server/" "${mcp_dst}/"

  # Python API reference generated from this build, in the layout the doc-search tools read.
  api_dst="${mcp_dst}/blmcp/data/api"
  api_tmp="$(mktemp -d)"
  "${agent_blender[@]}" --background --factory-startup -noaudio --python-exit-code 1 \
    --python "${src_dir}/doc/python_api/sphinx_doc_gen.py" -- --output "${api_tmp}" >/dev/null 2>&1 || {
    rm -rf "${api_tmp}"
    echo "generating the API reference failed" >&2
    exit 1
  }
  rm -rf "${api_dst}"
  mkdir -p "${api_dst}/examples"
  cp "${api_tmp}"/sphinx-in/*.rst "${api_dst}/"
  cp -r "${api_tmp}/sphinx-in/bpy_types_enum_items" "${api_dst}/"
  cp "${src_dir}"/doc/python_api/examples/*.py "${api_dst}/examples/"
  rm -rf "${api_tmp}"
  # The agent toolkit's reference (agent.*.rst, _agent.rst), from the installed package's docstrings.
  "${agent_blender[@]}" --background --factory-startup -noaudio --python-exit-code 1 \
    --python "${src_dir}/tools/agent/agent_api_rst.py" -- "${api_dst}" >/dev/null 2>&1 || {
    echo "generating the agent API reference failed" >&2
    exit 1
  }

  # The user manual is not generated from code: copy the stock extension's copy once, if present.
  manual_src="${stock_mcp_dir}/blmcp/data/manual"
  if [[ ! -d "${mcp_dst}/blmcp/data/manual" && -d "${manual_src}" ]]; then
    cp -r "${manual_src}" "${mcp_dst}/blmcp/data/manual"
  fi

  (cd "${mcp_dst}" && uv sync --quiet)
  # Parse the pages ahead, so the first search of a session does not wait for it.
  (cd "${mcp_dst}" && uv run --quiet --no-sync python -m blmcp.tools_helpers.rst_doc_search) ||
    echo "parsing the documentation ahead failed: the first searches will be slower" >&2
fi

# Unreal tools: the round-trip (roundtrip.py and the scripts it runs in the editor) and the
# BlenderAgentRuntime plugin's sources; tests and caches stay behind.
mkdir -p "${unreal_dst}"
rsync -a --delete --exclude "__pycache__" --exclude "test_*.py" \
  "${src_dir}/tools/agent/unreal/" "${unreal_dst}/"

# Critic worker: learned models in their own venv, never in Blender's Python. It takes a copy of
# agent_labels (the GPU lock); the weights stay in ${root}/models (HF_HOME), outside the install,
# so a reinstall keeps them.
mkdir -p "${critic_dst}"
rsync -a --delete --exclude ".venv" --exclude "__pycache__" --exclude "test_*.py" --exclude "/agent_labels" \
  "${src_dir}/tools/agent/critic/" "${critic_dst}/"
rsync -a --delete --exclude "__pycache__" \
  "${src_dir}/scripts/modules/agent_labels/" "${critic_dst}/agent_labels/"
(cd "${critic_dst}" && uv sync --quiet --locked)

# Triage app: the labelling page (FastAPI on 127.0.0.1) in its own venv, with a copy of
# agent_labels; start it with ${triage_dst}/.venv/bin/python ${triage_dst}/app.py.
mkdir -p "${triage_dst}"
rsync -a --delete --exclude ".venv" --exclude "__pycache__" --exclude "test_*.py" --exclude "/agent_labels" \
  "${src_dir}/tools/agent/triage/" "${triage_dst}/"
rsync -a --delete --exclude "__pycache__" \
  "${src_dir}/scripts/modules/agent_labels/" "${triage_dst}/agent_labels/"
(cd "${triage_dst}" && uv sync --quiet --locked)

# The spend gate (paid-generation ledger and Claude Code hooks): installed here the first time.
# Replacing installed gate files needs a terminal (Brandon's), so the agent cannot widen its caps.
if ! python3 "${src_dir}/tools/agent/spend/spend.py" install; then
  echo "spend gate left as installed in ${root}/install/spend" >&2
fi

mkdir -p "${HOME}/.local/bin"
ln -sfn "${install_dir}/blender" "${HOME}/.local/bin/blender-agent"
echo "installed $("${install_dir}/blender" --version 2>/dev/null | head -1) at ${install_dir}"
