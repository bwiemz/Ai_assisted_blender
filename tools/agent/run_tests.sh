#!/usr/bin/env bash
# Run BlenderAgent's Python tests inside the installed custom Blender: run_tests.py, which says more.
#
#   tools/agent/run_tests.sh                 all tests/python/agent/test_*.py, the tools' own tests, then
#                                            the end-to-end MCP test (tools/agent/mcp_smoke.py)
#   tools/agent/run_tests.sh test_sculpt     one file
#   tools/agent/run_tests.sh 'test_mesh_*'   a glob (quote it)
set -euo pipefail
exec python3 "$(dirname "${BASH_SOURCE[0]}")/run_tests.py" "$@"
