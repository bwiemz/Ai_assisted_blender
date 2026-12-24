# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Checks of what ``build.sh`` and ``install.sh`` share (``common.sh``): the version, the guard on the
folders they write, and which Cycles kernels fit; with no install. Run with any Python 3.11+::

    python3 tools/agent/test_install.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent


def shell(script: str, *args: Path | str, home: Path) -> subprocess.CompletedProcess[str]:
    """``script`` run after ``common.sh`` is sourced, with ``home`` as HOME."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("BLENDER_AGENT_")}
    return subprocess.run(["bash", "-euo", "pipefail", "-c", f'source "{TOOLS / "common.sh"}"\n{script}', "test",
                           *map(str, args)], capture_output=True, text=True, env={**env, "HOME": str(home)}, check=False,
                          timeout=30)


def refuse(path: Path, home: Path) -> subprocess.CompletedProcess[str]:
    """``refuse_protected`` run on ``path``, with ``home`` as HOME."""
    return shell('refuse_protected "$1" "the folder under test"', path, home=home)


class PathsTest(unittest.TestCase):
    def test_the_folders_carry_this_source_s_version(self) -> None:
        header = (TOOLS.parents[1] / "source/blender/blenkernel/BKE_blender_version.h").read_text(encoding="utf-8")
        found = re.search(r"^#define BLENDER_VERSION (\d+)$", header, re.MULTILINE)
        assert found is not None
        version = f"{int(found.group(1)) // 100}.{int(found.group(1)) % 100}"
        with tempfile.TemporaryDirectory() as folder:
            told = shell('printf "%s\n" "${version}" "${install_dir}" "${build_dir}"', home=Path(folder))
            self.assertEqual(told.stdout.splitlines(), [
                version, f"{folder}/BlenderAgent/install/blender-{version}-agent", f"{folder}/BlenderAgent/build-{version}"])
            env = {key: value for key, value in os.environ.items() if not key.startswith("BLENDER_AGENT_")}
            python = subprocess.run([sys.executable, "-c", "import agent_paths; print(agent_paths.BLENDER)"], cwd=TOOLS,
                                    capture_output=True, text=True, env={**env, "HOME": folder}, check=True)
            self.assertEqual(python.stdout.strip(), f"{folder}/BlenderAgent/install/blender-{version}-agent/blender")


class CyclesSourceTest(unittest.TestCase):
    def test_kernels_fit_only_the_same_source(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            for name in ("ours", "stock"):
                for part in ("kernel/svm", "util"):
                    (home / name / part).mkdir(parents=True)
                (home / name / "kernel/svm/svm.h").write_text("int a;\n", encoding="utf-8")
                (home / name / "util/math.h").write_text("int b;\n", encoding="utf-8")
            (home / "stock/kernel/device_hip.h").write_text("", encoding="utf-8")  # A device ours is built without.

            def same() -> bool:
                return shell('same_cycles_source "$1" "$2"', home / "ours", home / "stock", home=home).returncode == 0

            self.assertTrue(same())
            (home / "stock/kernel/svm/svm.h").write_text("int a, c;\n", encoding="utf-8")
            self.assertFalse(same())
            (home / "stock/kernel/svm/svm.h").unlink()
            self.assertFalse(same())
            self.assertNotEqual(shell('same_cycles_source "$1" "$2"', home / "none", home / "none", home=home).returncode, 0)


class RefuseProtectedTest(unittest.TestCase):
    def test_the_engine_source_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            refused = refuse(home / "UE5.9-src" / "Engine" / "Plugins" / "BlenderAgent", home)
            self.assertEqual(refused.returncode, 1, refused.stderr)
            self.assertIn("engine source", refused.stderr)

    def test_the_stock_blender_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            for stock in ("blender-5.3.0-linux-x64", "blender-5.4.0-alpha-linux.x86_64"):
                (home / "Downloads" / stock).mkdir(parents=True)
            for path in (home / ".config" / "blender" / "5.3", home / "Downloads" / "blender-5.3.0-linux-x64" / "lib",
                         home / "Downloads" / "blender-5.4.0-alpha-linux.x86_64" / "blender",
                         home / ".local" / "bin" / "blender", home):
                with self.subTest(path=path):
                    self.assertEqual(refuse(path, home).returncode, 1)

    def test_other_folders_are_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            for path in (home / "BlenderAgent" / "install", home / "UE5.9-src-copy"):  # a sibling is not inside
                with self.subTest(path=path):
                    allowed = refuse(path, home)
                    self.assertEqual((allowed.returncode, allowed.stderr), (0, ""))


if __name__ == "__main__":
    unittest.main()
