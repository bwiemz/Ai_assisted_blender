# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The worker side of ``agent.pdg``: run in a background Blender as
``blender -b --factory-startup --python-exit-code 1 --python _pdg_runner.py -- <job.json>``.

The job names a task script, the work item and the upstream results. The script's
``run(item, inputs)`` returns a dict, written as JSON next to the job (atomically). Any error
leaves a traceback on stderr and a non-zero exit code.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(args) != 1:
        raise SystemExit("usage: blender -b --python _pdg_runner.py -- <job.json>")
    job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    script = Path(job["script"])
    spec = importlib.util.spec_from_file_location("agent_pdg_task", script)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {script}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(script.parent))  # the script may import its neighbours
    spec.loader.exec_module(module)
    run = getattr(module, "run", None)
    if not callable(run):
        raise TypeError(f"{script} has no run(item, inputs) function")
    result = run(job["item"], job["inputs"])
    if result is None:
        result = {}
    if not isinstance(result, dict):
        raise TypeError(f"run() returned a {type(result).__name__}, not a dict")
    # Fails here, in the worker, if the result is not JSON (NaN and infinity are not JSON).
    text = json.dumps(result, allow_nan=False)
    target = Path(job["result"])
    partial = target.with_name(target.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, target)


if __name__ == "__main__":  # Blender runs --python scripts as __main__
    main()
