# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Run one BlenderAgent test file inside Blender.

Usage::

    blender -b --factory-startup --enable-autoexec --python-exit-code 1 \\
        --python tools/agent/test_bootstrap.py -- tests/python/agent/test_x.py [TestCase.test_name ...]

The worktree's ``scripts/modules`` and ``scripts/addons_core`` are put first on ``sys.path``
(and any already imported ``agent`` package or ``agent_bridge`` add-on is dropped), so Python
changes are tested without reinstalling the build.
"""

import runpy
import sys
import unittest
from pathlib import Path


def _script_args() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def _use_worktree_modules() -> None:
    worktree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(worktree / "scripts" / "addons_core"))
    sys.path.insert(0, str(worktree / "scripts" / "modules"))
    packages = ("agent", "agent_bridge")
    for name in [m for m in sys.modules if m in packages or m.startswith(tuple(f"{p}." for p in packages))]:
        del sys.modules[name]


def main() -> None:
    args = _script_args()
    if not args:
        raise SystemExit("usage: ... --python test_bootstrap.py -- <test_file.py> [test names]")
    test_file = Path(args[0]).resolve()
    _use_worktree_modules()
    sys.path.insert(0, str(test_file.parent))

    namespace = runpy.run_path(str(test_file), run_name="agent_test")
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    selected = set(args[1:])
    for obj in list(namespace.values()):
        if isinstance(obj, type) and issubclass(obj, unittest.TestCase) and obj is not unittest.TestCase:
            for name in loader.getTestCaseNames(obj):
                if not selected or obj.__name__ in selected or f"{obj.__name__}.{name}" in selected:
                    suite.addTest(obj(name))

    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    sys.stdout.flush()
    if not result.wasSuccessful() or result.testsRun == 0:
        sys.exit(1)


main()
