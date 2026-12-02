#!/usr/bin/env bash
# Install the BlenderAgent build next to (never over) the stock Blender 5.3.
#
#   tools/agent/install.sh [--reset-prefs]
#
# - installs the build into ${BLENDER_AGENT_INSTALL_DIR}
# - copies Cycles GPU kernels from the stock 5.3.0 release (Cycles is unmodified)
# - creates the portable config folder so this build never reads ~/.config/blender/5.3
# - writes default preferences on first install (or with --reset-prefs)
# - installs the MCP server copy and links ~/.local/bin/blender-agent
set -euo pipefail

src_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly src_dir
readonly root="${BLENDER_AGENT_ROOT:-${HOME}/BlenderAgent}"
readonly build_dir="${BLENDER_AGENT_BUILD_DIR:-${root}/build}"
readonly install_dir="${BLENDER_AGENT_INSTALL_DIR:-${root}/install/blender-5.3-agent}"
readonly stock_dir="${BLENDER_AGENT_STOCK_DIR:-${HOME}/Downloads/blender-5.3.0-linux-x64/blender-5.3.0-linux-x64}"
readonly mcp_dst="${root}/install/mcp_server"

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
if [[ ! -f "${install_dir}/portable/config/userpref.blend" || "${1:-}" == "--reset-prefs" ]]; then
  "${install_dir}/blender" --background --python "${src_dir}/tools/agent/agent_userprefs.py" \
    >/dev/null 2>&1 || {
    echo "writing preferences failed; rerun: ${install_dir}/blender -b --python ${src_dir}/tools/agent/agent_userprefs.py" >&2
    exit 1
  }
fi

# MCP server: a stable copy outside the worktree, so the MCP entry survives worktree removal.
if [[ -d "${src_dir}/tools/agent/mcp_server" ]]; then
  mkdir -p "${mcp_dst}"
  rsync -a --delete --exclude ".venv" --exclude "__pycache__" "${src_dir}/tools/agent/mcp_server/" "${mcp_dst}/"
  (cd "${mcp_dst}" && uv sync --quiet)
fi

mkdir -p "${HOME}/.local/bin"
ln -sfn "${install_dir}/blender" "${HOME}/.local/bin/blender-agent"
echo "installed $("${install_dir}/blender" --version 2>/dev/null | head -1) at ${install_dir}"
