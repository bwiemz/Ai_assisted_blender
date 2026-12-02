#!/usr/bin/env bash
# Run BlenderAgent's Python tests inside the installed custom Blender.
#
#   tools/agent/run_tests.sh                 all tests/python/agent/test_*.py
#   tools/agent/run_tests.sh test_sculpt     one file
#   tools/agent/run_tests.sh 'test_mesh_*'   a glob (quote it)
#
# Exit code 0 only when every selected file passes. Logs go to ${BLENDER_AGENT_ROOT}/test-logs.
set -euo pipefail

src_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly src_dir
readonly root="${BLENDER_AGENT_ROOT:-${HOME}/BlenderAgent}"
readonly blender="${BLENDER_AGENT_BIN:-${root}/install/blender-5.3-agent/blender}"
readonly log_dir="${root}/test-logs"

pattern="${1:-test_*}"
pattern="${pattern%.py}"

if [[ ! -x "${blender}" ]]; then
  echo "No installed build at ${blender}; run tools/agent/build.sh and tools/agent/install.sh" >&2
  exit 2
fi

shopt -s nullglob
# shellcheck disable=SC2206  # the pattern is meant to glob
files=("${src_dir}"/tests/python/agent/${pattern}.py)
if [[ ${#files[@]} -eq 0 ]]; then
  echo "No test files match ${pattern}" >&2
  exit 2
fi

mkdir -p "${log_dir}"
failed=()
for file in "${files[@]}"; do
  name="$(basename "${file}" .py)"
  log="${log_dir}/${name}.log"
  start=${SECONDS}
  if "${blender}" --background --factory-startup --enable-autoexec --python-exit-code 1 \
      --python "${src_dir}/tools/agent/test_bootstrap.py" -- "${file}" >"${log}" 2>&1; then
    echo "PASS ${name} ($((SECONDS - start)) s)"
  else
    echo "FAIL ${name} ($((SECONDS - start)) s) — ${log}"
    grep -E "^(FAIL|ERROR):|Error|assert|Traceback" "${log}" | head -20 || true
    failed+=("${name}")
  fi
done

if [[ ${#failed[@]} -gt 0 ]]; then
  echo "${#failed[@]} failed: ${failed[*]}"
  exit 1
fi
echo "all ${#files[@]} passed"
