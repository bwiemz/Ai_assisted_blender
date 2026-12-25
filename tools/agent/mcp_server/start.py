# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Start the MCP server of a downloaded BlenderAgent, with the Python inside that Blender::

    <python> -I <this file>

``packages``, beside this file, holds the libraries it needs. Tools that start a Blender start the
one it came with, unless ``BLENDER_PATH`` names another. ``--parse-reference`` reads the API
reference ahead, once, so that the first search does not have to.
"""

import os
import site
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _blender() -> Path:
    if sys.platform == "darwin":
        return HERE.parents[1] / "MacOS" / "Blender"
    return HERE.parent / ("blender.exe" if sys.platform == "win32" else "blender")


def main() -> None:
    """Find the libraries and Blender, then serve until the client goes."""
    sys.path.insert(0, str(HERE))
    site.addsitedir(str(HERE / "packages"))  # not only a path: on Windows one of them brings a .pth file
    _ = os.environ.setdefault("BLENDER_PATH", str(_blender()))
    if "--parse-reference" in sys.argv:
        import runpy

        del sys.argv[1:]
        _ = runpy.run_module("blmcp.tools_helpers.rst_doc_search", run_name="__main__")
        return
    import blmcp

    _ = blmcp.main()


if __name__ == "__main__":
    main()
