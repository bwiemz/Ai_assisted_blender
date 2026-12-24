# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Checks of ``install.sh``'s guard on the folders it writes, with no install. Run with any Python
3.11+::

    python3 tools/agent/test_install.py
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

INSTALL = Path(__file__).resolve().parent / "install.sh"


def refuse(path: Path, home: Path) -> subprocess.CompletedProcess[str]:
    """``install.sh``'s own ``refuse_protected`` run on ``path``, with ``home`` as HOME."""
    text = INSTALL.read_text(encoding="utf-8")
    found = re.search(r"^refuse_protected\(\) \{\n.*?^\}\n", text, re.MULTILINE | re.DOTALL)
    assert found is not None, "install.sh has no refuse_protected function"
    script = f'{found.group(0)}refuse_protected "$1" "the folder under test"\n'
    return subprocess.run(["bash", "-c", script, "refuse", str(path)], capture_output=True, text=True,
                          env={**os.environ, "HOME": str(home)}, check=False, timeout=30)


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
            for path in (home / ".config" / "blender" / "5.3", home / "Downloads" / "blender-5.3.0-linux-x64" / "lib",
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
