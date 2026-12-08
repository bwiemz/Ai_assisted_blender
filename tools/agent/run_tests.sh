#!/usr/bin/env bash
# Run BlenderAgent's Python tests inside the installed custom Blender.
#
#   tools/agent/run_tests.sh                 all tests/python/agent/test_*.py, then the
#                                            end-to-end MCP test (tools/agent/mcp_smoke.py)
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

# Every toolkit result is checked against the keys its function declares (agent/_result.py).
export AGENT_CHECK_RESULTS="${AGENT_CHECK_RESULTS:-1}"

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

# End-to-end MCP test of the installed stack, on full runs only.
mcp_python="${root}/install/mcp_server/.venv/bin/python"
if [[ -z "${1:-}" && -x "${mcp_python}" ]]; then
  log="${log_dir}/mcp_smoke.log"
  start=${SECONDS}
  if "${mcp_python}" "${src_dir}/tools/agent/mcp_smoke.py" >"${log}" 2>&1; then
    echo "PASS mcp_smoke ($((SECONDS - start)) s)"
  else
    echo "FAIL mcp_smoke ($((SECONDS - start)) s) — ${log}"
    grep -E "^FAIL|Error" "${log}" | head -20 || true
    failed+=("mcp_smoke")
  fi
  files+=("mcp_smoke")
fi

# Tools-side tests that need no Blender (stdlib only), with the system Python, on full runs only.
plain_tests=(
  "tools/agent/test_agent_labels.py"
  "tools/agent/test_install.py"
  "tools/agent/spend/test_spend.py"
  "tools/agent/test_validate_gap6_ue.py"
  "tools/agent/unreal/test_perf.py"
  "tools/agent/unreal/test_anim.py"
  "tools/agent/unreal/test_fx.py"
  "tools/agent/unreal/test_world.py"
  "tools/agent/unreal/test_pcg.py"
  "tools/agent/unreal/test_ue_runner.py"
  "tools/agent/unreal/test_gym.py"
  "tools/agent/unreal/test_ue_ticks.py"
)
if [[ -z "${1:-}" ]]; then
  for test in "${plain_tests[@]}"; do
    name="$(basename "${test}" .py)"
    log="${log_dir}/${name}.log"
    start=${SECONDS}
    if python3 "${src_dir}/${test}" >"${log}" 2>&1; then
      echo "PASS ${name} ($((SECONDS - start)) s)"
    else
      echo "FAIL ${name} ($((SECONDS - start)) s) — ${log}"
      grep -E "^(FAIL|ERROR):|Error" "${log}" | head -20 || true
      failed+=("${name}")
    fi
    files+=("${name}")
  done
fi

# Tools-side tests that need their own installed venv, on full runs only.
venv_tests=(
  "tools/agent/triage/test_app.py:${root}/install/triage/.venv/bin/python"
)
if [[ -z "${1:-}" ]]; then
  for entry in "${venv_tests[@]}"; do
    test="${entry%%:*}"
    python="${entry#*:}"
    name="$(basename "${test}" .py)"
    log="${log_dir}/${name}.log"
    start=${SECONDS}
    if [[ ! -x "${python}" ]]; then
      echo "FAIL ${name} — no ${python}; run tools/agent/install.sh"
      failed+=("${name}")
    elif "${python}" "${src_dir}/${test}" >"${log}" 2>&1; then
      echo "PASS ${name} ($((SECONDS - start)) s)"
    else
      echo "FAIL ${name} ($((SECONDS - start)) s) — ${log}"
      grep -E "^(FAIL|ERROR):|Error" "${log}" | head -20 || true
      failed+=("${name}")
    fi
    files+=("${name}")
  done
fi

if [[ ${#failed[@]} -gt 0 ]]; then
  echo "${#failed[@]} failed: ${failed[*]}"
  exit 1
fi
echo "all ${#files[@]} passed"
