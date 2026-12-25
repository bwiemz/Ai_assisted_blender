#!/usr/bin/env bash
# Configure and build the BlenderAgent fork of Blender (the version of this source).
#
# Layout (override with the environment variables below; <version> is this source's, as in 5.4):
#   ${BLENDER_AGENT_ROOT}/lib/linux_x64     precompiled libraries, at the commit this source pins as
#                                           its lib/linux_x64 submodule (BLENDER_AGENT_LIB_DIR); or in
#                                           lib-<version>/linux_x64, beside another version's
#   ${BLENDER_AGENT_ROOT}/deps/optix        OptiX 9.0 SDK headers (github.com/NVIDIA/optix-dev)
#   ${BLENDER_AGENT_ROOT}/deps/dlss         DLSS SDK headers (github.com/NVIDIA/DLSS, include/ only)
#   ${BLENDER_AGENT_ROOT}/build-<version>   CMake/Ninja build directory (BLENDER_AGENT_BUILD_DIR)
#   ${BLENDER_AGENT_ROOT}/install/...       install prefix used by install.sh
#
# Cycles GPU kernels: compiled here for this computer's NVIDIA GPU when a CUDA 12.9 or 13 toolkit
# (nvcc) is found; that takes a while the first time and after Cycles changes. BLENDER_AGENT_CUDA_ARCH
# names other architectures ("sm_120 sm_86") or "none". Without them install.sh looks for a stock
# build of the very same Cycles source to copy its kernels from.
set -euo pipefail

# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
readonly jobs="${BLENDER_AGENT_JOBS:-$(nproc)}"

refuse_protected "${install_dir}" "the install directory"
refuse_protected "${build_dir}" "the build directory"

# The libraries of another version configure, and then fail to compile or link much later.
lib_found="$(git -C "${lib_dir}" rev-parse HEAD 2>/dev/null || true)"
if [[ ! -d "${lib_dir}" || ( -n "${lib_wanted}" && -e "${lib_dir}/.git" && "${lib_found}" != "${lib_wanted}" ) ]]; then
  if [[ "${BLENDER_AGENT_ANY_LIBS:-0}" != "1" ]]; then
    cat >&2 <<EOF
The precompiled libraries in ${lib_dir} are not the ones Blender ${version} needs
(${lib_found:-none} there, ${lib_wanted} wanted). To get them:
  git clone --filter=blob:none --no-checkout https://projects.blender.org/blender/lib-linux_x64.git "${lib_dir}"  # if missing
  git -C "${lib_dir}" fetch origin ${lib_wanted}
  git -C "${lib_dir}" checkout ${lib_wanted}
  git -C "${lib_dir}" lfs pull
or set BLENDER_AGENT_ANY_LIBS=1 to build with what is there.
EOF
    exit 2
  fi
fi

# The CUDA toolkit is often installed outside PATH.
find_nvcc() {
  local candidate
  for candidate in "$(command -v nvcc || true)" "${CUDA_PATH:-/nonexistent}/bin/nvcc" /opt/cuda/bin/nvcc \
      /usr/local/cuda/bin/nvcc; do
    if [[ -n "${candidate}" && -x "${candidate}" ]]; then
      echo "${candidate}"
      return
    fi
  done
}

cuda_arch="${BLENDER_AGENT_CUDA_ARCH:-}"
nvcc="$(find_nvcc)"
if [[ -z "${cuda_arch}" && -n "${nvcc}" ]] && command -v nvidia-smi >/dev/null; then
  # "12.0" -> sm_120, one per kind of GPU.
  cuda_arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' .' | sort -u \
    | sed -n 's/^\([0-9][0-9]*\)$/sm_\1/p' | paste -sd ' ')"
fi
kernels=(-DWITH_CYCLES_CUDA_BINARIES=OFF)
if [[ -n "${cuda_arch}" && "${cuda_arch}" != "none" ]]; then
  if [[ -z "${nvcc}" ]]; then
    echo "BLENDER_AGENT_CUDA_ARCH=${cuda_arch} needs a CUDA toolkit: no nvcc found" >&2
    exit 2
  fi
  echo "Cycles GPU kernels: ${cuda_arch} and OptiX, with ${nvcc}"
  kernels=(-DWITH_CYCLES_CUDA_BINARIES=ON "-DCYCLES_CUDA_BINARIES_ARCH=${cuda_arch// /;}"
    -DCUDA_TOOLKIT_ROOT_DIR="$(dirname "$(dirname "${nvcc}")")")
fi

# ccache makes a rebuild after a merge or a branch switch take minutes instead of the whole time.
on_if_found() { if command -v "$1" >/dev/null; then echo ON; else echo OFF; fi; }

# Values that must win over blender_release.cmake, whose set(... FORCE) only runs on the
# first configure; re-applying them as -D on every configure keeps them stable.
overrides=(
  -DCMAKE_BUILD_TYPE=Release
  -DLIBDIR="${lib_dir}"
  -DCMAKE_INSTALL_PREFIX="${install_dir}"
  -DWITH_INSTALL_PORTABLE=ON
  -DWITH_COMPILER_CCACHE="$(on_if_found ccache)"
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
  -DWITH_CYCLES_DEVICE_CUDA=ON
  -DWITH_CYCLES_DEVICE_OPTIX=ON
  -DOPTIX_ROOT_DIR="${root}/deps/optix"
  -DWITH_DLSS=ON
  -DDLSS_SDK_ROOT="${root}/deps/dlss"
  -DWITH_CYCLES_HIP_BINARIES=OFF
  -DWITH_CYCLES_DEVICE_HIP=OFF
  -DWITH_CYCLES_DEVICE_HIPRT=OFF
  -DWITH_CYCLES_ONEAPI_BINARIES=OFF
  -DWITH_CYCLES_DEVICE_ONEAPI=OFF
  "${kernels[@]}"
)

if [[ ! -f "${build_dir}/build.ninja" ]]; then
  cmake -S "${src_dir}" -B "${build_dir}" -G Ninja \
    -C "${src_dir}/build_files/cmake/config/blender_release.cmake" "${overrides[@]}"
fi
# Second pass so the overrides beat the FORCE'd cache values of the release config.
cmake -S "${src_dir}" -B "${build_dir}" "${overrides[@]}" >/dev/null

cmake --build "${build_dir}" -j "${jobs}"
