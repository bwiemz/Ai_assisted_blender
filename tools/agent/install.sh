#!/usr/bin/env bash
# Install the BlenderAgent build next to (never over) the stock Blender 5.3.
#
#   tools/agent/install.sh
#
# - installs the build into ${BLENDER_AGENT_INSTALL_DIR}
# - copies Cycles GPU kernels from the stock 5.3.0 release (Cycles is unmodified)
# - creates the portable config folder so this build never reads ~/.config/blender/5.3
# - applies the build's preferences (online access, auto-exec, Agent MCP Bridge enabled);
#   other preferences are loaded and kept
# - installs the MCP server copy with API docs generated from this build
# - copies tools/agent/unreal (the Unreal round-trip and its plugin) to ${root}/install/unreal,
#   where agent.export.verify(..., unreal=True) finds it once the worktree is gone
# - copies tools/agent/critic (the critic worker) to ${root}/install/critic and syncs its venv
# - copies tools/agent/triage (the triage web app) to ${root}/install/triage and syncs its venv
# - links ~/.local/bin/blender-agent
set -euo pipefail

src_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly src_dir
readonly root="${BLENDER_AGENT_ROOT:-${HOME}/BlenderAgent}"
readonly build_dir="${BLENDER_AGENT_BUILD_DIR:-${root}/build}"
readonly install_dir="${BLENDER_AGENT_INSTALL_DIR:-${root}/install/blender-5.3-agent}"
readonly stock_dir="${BLENDER_AGENT_STOCK_DIR:-${HOME}/Downloads/blender-5.3.0-linux-x64/blender-5.3.0-linux-x64}"
readonly mcp_dst="${root}/install/mcp_server"
readonly unreal_dst="${root}/install/unreal"
readonly critic_dst="${root}/install/critic"
readonly triage_dst="${root}/install/triage"
# Stock Blender MCP extension: only read, to copy its bundled user manual.
readonly stock_mcp_dir="${BLENDER_AGENT_STOCK_MCP_DIR:-${HOME}/.config/Claude/Claude Extensions/ant.dir.gh.blender.blender-mcp}"

# Never install over the stock 5.3, its config or its MCP extension, whatever the environment says.
refuse_protected() {
  local path protected
  path="$(realpath -m "$1")"
  if [[ "${path}" == "/" || "${path}" == "$(realpath -m "${HOME}")" ]]; then
    echo "refusing $2: ${path}" >&2
    exit 1
  fi
  for protected in "${HOME}/Downloads/blender-5.3.0-linux-x64" "${HOME}/.config/blender" \
      "${HOME}/.config/Claude/Claude Extensions" "${HOME}/.local/bin/blender" "${HOME}/UE5.9-src"; do
    protected="$(realpath -m "${protected}")"
    if [[ "${path}" == "${protected}" || "${path}" == "${protected}/"* ]]; then
      echo "refusing $2: ${path} is inside ${protected}, which belongs to the stock Blender setup or the engine source" >&2
      exit 1
    fi
  done
}
refuse_protected "${install_dir}" "the install directory"
refuse_protected "${mcp_dst}" "the MCP server directory"
refuse_protected "${unreal_dst}" "the Unreal tools directory"
refuse_protected "${critic_dst}" "the critic worker directory"
refuse_protected "${triage_dst}" "the triage app directory"

# Blender's own variables would move the user config out of portable/; the agent build ignores them.
agent_blender=(env -u BLENDER_USER_RESOURCES -u BLENDER_USER_CONFIG -u BLENDER_USER_SCRIPTS
  -u BLENDER_USER_EXTENSIONS -u BLENDER_USER_DATAFILES "${install_dir}/blender")

cmake --install "${build_dir}" >/dev/null

# Cycles GPU kernels: same Cycles source as the stock 5.3.0, so its kernels are binary compatible.
readonly kernel_src="${stock_dir}/5.3/scripts/addons_core/cycles/lib"
readonly kernel_dst="${install_dir}/5.3/scripts/addons_core/cycles/lib"
mkdir -p "${kernel_dst}"
shopt -s nullglob
for kernel in "${kernel_src}"/kernel_sm_*.cubin.zst "${kernel_src}"/kernel_compute_*.ptx.zst \
    "${kernel_src}"/kernel_optix*.ptx.zst; do
  [[ -e "${kernel_dst}/$(basename "${kernel}")" ]] || cp "${kernel}" "${kernel_dst}/"
done
shopt -u nullglob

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
