#!/usr/bin/env bash
# Run BlenderAgent's Python tests inside the installed custom Blender.
#
#   tools/agent/run_tests.sh                 all tests/python/agent/test_*.py, then the
#                                            end-to-end MCP test (tools/agent/mcp_smoke.py)
#   tools/agent/run_tests.sh test_sculpt     one file
#   tools/agent/run_tests.sh 'test_mesh_*'   a glob (quote it)
#
# Several files run at once, each in its own Blender: BLENDER_AGENT_TEST_JOBS of them, by default
# one per 4 threads and per 6 GB of free memory. Exit code 0 only when every selected file passes.
# Logs go to ${BLENDER_AGENT_ROOT}/test-logs.
set -euo pipefail

# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
readonly blender="${BLENDER_AGENT_BIN:-${install_dir}/blender}"
readonly log_dir="${root}/test-logs"

default_jobs() {
  local by_cpu by_memory
  by_cpu=$(($(nproc) / 4))
  by_memory=$(($(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0) / 6291456))
  echo $((by_cpu < by_memory ? (by_cpu > 1 ? by_cpu : 1) : (by_memory > 1 ? by_memory : 1)))
}
readonly test_jobs="${BLENDER_AGENT_TEST_JOBS:-$(default_jobs)}"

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
status_dir="$(mktemp -d)"
trap 'rm -rf "${status_dir}"' EXIT

# run <name> <command...>: one line for a pass, the errors for a failure, and its name for the total.
run() {
  local name="$1" log="${log_dir}/$1.log" start=${SECONDS} report
  shift
  if "$@" >"${log}" 2>&1; then
    echo "PASS ${name} ($((SECONDS - start)) s)"
  else
    report="$(grep -E "^(FAIL|ERROR)|Error|assert|Traceback" "${log}" | head -20 || true)"
    printf 'FAIL %s (%s s) — %s\n%s\n' "${name}" "$((SECONDS - start))" "${log}" "${report}"
    touch "${status_dir}/${name}"
  fi
}

# Wait until another test may start.
free_slot() {
  while (($(jobs -rp | wc -l) >= test_jobs)); do
    wait -n || true
  done
}

for file in "${files[@]}"; do
  free_slot
  run "$(basename "${file}" .py)" "${blender}" --background --factory-startup --enable-autoexec \
    --python-exit-code 1 --python "${src_dir}/tools/agent/test_bootstrap.py" -- "${file}" &
done
wait
total=${#files[@]}

if [[ -z "${1:-}" ]]; then
  # Tools-side tests that need no Blender (stdlib only), with the system Python.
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
    "tools/agent/unreal/test_sync.py"
    "tools/agent/unreal/test_ue_runner.py"
    "tools/agent/unreal/test_gym.py"
    "tools/agent/unreal/test_toon_master.py"
    "tools/agent/unreal/test_ue_ticks.py"
  )
  for test in "${plain_tests[@]}"; do
    free_slot
    # The bpy-side install test has the same file name: keep its log.
    name="$(basename "${test}" .py)"
    [[ "${name}" == "test_install" ]] && name="test_install_scripts"
    run "${name}" python3 "${src_dir}/${test}" &
  done
  wait
  total=$((total + ${#plain_tests[@]}))

  # Tools-side tests that need their own installed venv.
  triage_python="${root}/install/triage/.venv/bin/python"
  if [[ -x "${triage_python}" ]]; then
    run test_app "${triage_python}" "${src_dir}/tools/agent/triage/test_app.py"
  else
    echo "FAIL test_app — no ${triage_python}; run tools/agent/install.sh"
    touch "${status_dir}/test_app"
  fi
  total=$((total + 1))

  # End-to-end MCP test of the installed stack, alone: it times jobs and bridges.
  mcp_python="${root}/install/mcp_server/.venv/bin/python"
  if [[ -x "${mcp_python}" ]]; then
    run mcp_smoke "${mcp_python}" "${src_dir}/tools/agent/mcp_smoke.py"
    total=$((total + 1))
  fi
fi

failed=("${status_dir}"/*)
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "${#failed[@]} of ${total} failed: ${failed[*]##*/}"
  exit 1
fi
echo "all ${total} passed"
