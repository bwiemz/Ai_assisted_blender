# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Where the generator keeps things (stdlib only)."""

from __future__ import annotations

__all__ = ("MODELS_VARIABLE", "comfyui", "home", "jobs", "models", "python", "root")

import os
from pathlib import Path

#: A folder of model files to use instead of the generator's own, such as ComfyUI's ``models``.
MODELS_VARIABLE = "BLENDER_AGENT_GENERATOR_MODELS"


def root() -> Path:
    """BlenderAgent's folder: ``$BLENDER_AGENT_ROOT``, else ``~/BlenderAgent``."""
    return Path(os.environ.get("BLENDER_AGENT_ROOT") or Path.home() / "BlenderAgent").expanduser().absolute()


def home() -> Path:
    """The generator's folder: its program, packages and models."""
    return root() / "generator"


def comfyui() -> Path:
    return home() / "ComfyUI"


def python() -> Path:
    """The Python of the generator's own venv."""
    return home() / ".venv" / "bin" / "python"


def models() -> Path:
    """The model files' folder: ``$BLENDER_AGENT_GENERATOR_MODELS``, else ``models`` in ``home()``."""
    given = os.environ.get(MODELS_VARIABLE)
    return Path(given).expanduser().absolute() if given else home() / "models"


def jobs() -> Path:
    """The folder of the generated models, one folder each."""
    return root() / "generated"
