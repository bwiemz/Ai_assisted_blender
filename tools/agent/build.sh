#!/usr/bin/env bash
# Configure (on first run) and build the BlenderAgent fork of Blender 5.3.
#
# Layout (override with the environment variables below):
#   ${BLENDER_AGENT_ROOT}/lib/linux_x64   precompiled libraries (blender-v5.3-release, commit e92f1a5)
#   ${BLENDER_AGENT_ROOT}/deps/optix      OptiX 9.0 SDK headers (github.com/NVIDIA/optix-dev)
#   ${BLENDER_AGENT_ROOT}/deps/dlss       DLSS SDK headers (github.com/NVIDIA/DLSS, include/ only)
#   ${BLENDER_AGENT_ROOT}/build           CMake/Ninja build directory
#   ${BLENDER_AGENT_ROOT}/install/...     install prefix used by install.sh
#
# Cycles GPU kernels are NOT compiled here: Cycles is unmodified, so install.sh copies the
# kernels shipped with the official 5.3.0 release (saves hours of nvcc time).
set -euo pipefail

src_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly src_dir
readonly root="${BLENDER_AGENT_ROOT:-${HOME}/BlenderAgent}"
readonly build_dir="${BLENDER_AGENT_BUILD_DIR:-${root}/build}"
readonly install_dir="${BLENDER_AGENT_INSTALL_DIR:-${root}/install/blender-5.3-agent}"
readonly jobs="${BLENDER_AGENT_JOBS:-$(nproc)}"

# Values that must win over blender_release.cmake, whose set(... FORCE) only runs on the
# first configure; re-applying them as -D on every configure keeps them stable.
overrides=(
  -DCMAKE_BUILD_TYPE=Release
  -DLIBDIR="${root}/lib/linux_x64"
  -DCMAKE_INSTALL_PREFIX="${install_dir}"
  -DWITH_INSTALL_PORTABLE=ON
  -DWITH_COMPILER_CCACHE=OFF
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
  -DWITH_CYCLES_CUDA_BINARIES=OFF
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
)

if [[ ! -f "${build_dir}/build.ninja" ]]; then
  cmake -S "${src_dir}" -B "${build_dir}" -G Ninja \
    -C "${src_dir}/build_files/cmake/config/blender_release.cmake" "${overrides[@]}"
fi
# Second pass so the overrides beat the FORCE'd cache values of the release config.
cmake -S "${src_dir}" -B "${build_dir}" "${overrides[@]}" >/dev/null

cmake --build "${build_dir}" -j "${jobs}"
