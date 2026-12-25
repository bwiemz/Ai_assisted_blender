# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# Paths and guards shared by build.sh, install.sh and run_tests.sh (sourced, never run). The
# folders carry the version of this source, so a build of the next one never lands on this one's.
# shellcheck shell=bash

src_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly src_dir

# "504" in BKE_blender_version.h is 5.4.
version_number="$(sed -n 's/^#define BLENDER_VERSION \([0-9]*\)$/\1/p' \
  "${src_dir}/source/blender/blenkernel/BKE_blender_version.h")"
if [[ ! "${version_number}" =~ ^[0-9]{3,}$ ]]; then
  echo "cannot read BLENDER_VERSION from ${src_dir}/source/blender/blenkernel/BKE_blender_version.h" >&2
  exit 1
fi
readonly version="$((version_number / 100)).$((version_number % 100))"

readonly root="${BLENDER_AGENT_ROOT:-${HOME}/BlenderAgent}"
readonly build_dir="${BLENDER_AGENT_BUILD_DIR:-${root}/build-${version}}"
readonly install_dir="${BLENDER_AGENT_INSTALL_DIR:-${root}/install/blender-${version}-agent}"

# The commit of the precompiled libraries this source pins.
lib_wanted="$(git -C "${src_dir}" ls-tree HEAD lib/linux_x64 2>/dev/null | awk '{print $3}' || true)"
readonly lib_wanted

# The libraries to build with: those this source pins, wherever they are kept (beside another version's they have a
# folder of their own), or else the first there are.
find_libraries() {
  local candidate first=""
  for candidate in "$(sed -n 's/^LIBDIR:[A-Z]*=//p' "${build_dir}/CMakeCache.txt" 2>/dev/null || true)" \
      "${root}/lib-${version}/linux_x64" "${root}/lib/linux_x64" "${src_dir}/lib/linux_x64"; do
    # (A checkout without them has an empty folder there.)
    [[ -n "${candidate}" && -n "$(ls -A "${candidate}" 2>/dev/null)" ]] || continue
    if [[ -n "${lib_wanted}" && "$(git -C "${candidate}" rev-parse HEAD 2>/dev/null)" == "${lib_wanted}" ]]; then
      echo "${candidate}"
      return
    fi
    first="${first:-${candidate}}"
  done
  echo "${first:-${root}/lib/linux_x64}"
}
lib_dir="${BLENDER_AGENT_LIB_DIR:-$(find_libraries)}"
readonly lib_dir

# Never write to a stock Blender, its config or its MCP extension, whatever the environment says.
refuse_protected() {
  local path protected
  path="$(realpath -m "$1")"
  if [[ "${path}" == "/" || "${path}" == "$(realpath -m "${HOME}")" ]]; then
    echo "refusing $2: ${path}" >&2
    exit 1
  fi
  for protected in "${HOME}"/Downloads/blender-[0-9]* "${HOME}/.config/blender" \
      "${HOME}/.config/Claude/Claude Extensions" "${HOME}/.local/bin/blender" "${HOME}/UE5.9-src"; do
    protected="$(realpath -m "${protected}")"
    if [[ "${path}" == "${protected}" || "${path}" == "${protected}/"* ]]; then
      echo "refusing $2: ${path} is inside ${protected}, which belongs to the stock Blender setup or the engine source" >&2
      exit 1
    fi
  done
}

# Whether every Cycles kernel source file under $1 is the same under $2 (both are a "source"
# folder of an installed Cycles add-on). Compiled kernels run only with the source they are from.
same_cycles_source() {
  local file found=0
  [[ -d "$1/kernel" && -d "$2/kernel" ]] || return 1
  while IFS= read -r -d '' file; do
    found=1
    cmp -s "$1/${file}" "$2/${file}" || return 1
  done < <(cd "$1" && find kernel util -type f -print0)
  [[ "${found}" -eq 1 ]]
}
