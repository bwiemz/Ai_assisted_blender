# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Tries a recipe for ``agent.recipes.save``: run in a background Blender as
``blender -b --factory-startup --python-exit-code 1 --python _recipe_runner.py -- <job.json>``.
"""

import json
import sys
from pathlib import Path


def main() -> None:
    from agent import recipes

    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
    told = recipes._try(job)  # the other half of the module that started this
    _ = Path(job["told"]).write_text(json.dumps(told), encoding="utf-8")


if __name__ == "__main__":  # Blender runs --python scripts as __main__
    main()
