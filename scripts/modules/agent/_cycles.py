# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Which device Cycles renders on (shared by ``render``, ``texture``, ``foliage`` and ``vfx``)."""

from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Any, Literal

import bpy

__all__ = ("BACKENDS", "backend_devices", "device_for", "enabled", "preferences", "use_gpu")

Device = Literal["AUTO", "GPU", "CPU"]

#: GPU backends, the fastest first: OptiX traces rays on the RT cores CUDA leaves idle.
BACKENDS: tuple[str, ...] = ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI")
#: Kernel files each backend loads from the add-on's ``lib`` folder (none for Metal, built from source).
_KERNELS: dict[str, tuple[str, ...]] = {
    "OPTIX": ("kernel_optix*.ptx.zst",),
    "CUDA": ("kernel_sm_*.cubin.zst", "kernel_compute_*.ptx.zst"),
    "HIP": ("kernel_*.fatbin.zst",),
    "ONEAPI": ("*oneapi*",),
}


def preferences() -> Any:
    """The Cycles add-on's preferences, or None when it is not enabled."""
    addon = bpy.context.preferences.addons.get("cycles")
    return getattr(addon, "preferences", None)


def _has_kernels(backend: str) -> bool:
    """
    Whether this build has render kernels for ``backend``. A build made without them still lists the
    GPU, and a render on it fails (or compiles kernels for minutes).
    """
    if backend not in _KERNELS:
        return platform.system() == "Darwin"
    import cycles  # pyright: ignore[reportMissingImports]  # the add-on, found once it is enabled

    if backend == "ONEAPI" and cycles.__file__ is not None:
        # The oneAPI kernels are a shared library beside Blender's own.
        roots = [Path(cycles.__file__).parent / "lib", Path(bpy.app.binary_path).parent / "lib"]
    else:
        roots = [Path(str(cycles.__file__)).parent / "lib"]
    return any(next(root.glob(pattern), None) is not None for root in roots for pattern in _KERNELS[backend])


def backend_devices(backend: str) -> list[Any]:
    """
    The preferences' entries of ``backend``'s GPUs whose driver is recent enough. Not a virtual Mac's
    ("Apple Paravirtual device"), which has only a part of Metal: Cycles starts on it and never ends.
    """
    prefs = preferences()
    if prefs is None:
        return []
    try:
        entries = prefs.get_devices_for_type(backend)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return []  # a build without this backend
    return [entry for entry in entries if entry.type == backend and getattr(entry, "meets_driver_requirement", True)
            and "paravirtual" not in str(entry.name).lower()]


def _backends() -> list[str]:
    """The backends compiled into this build, the fastest first."""
    prefs = preferences()
    if prefs is None:
        return []
    known = {item[0] for item in prefs.get_device_types(bpy.context)}
    return [backend for backend in BACKENDS if backend in known]


def enabled() -> str:
    """The GPU backend Cycles uses now, or ``"NONE"``: chosen in the preferences, with a GPU switched on."""
    prefs = preferences()
    if prefs is None:
        return "NONE"
    backend = prefs.get_compute_device_type()
    if backend == "NONE" or not any(entry.use for entry in backend_devices(backend)):
        return "NONE"
    return str(backend)


def use_gpu(backend: str | None = None) -> str:
    """
    Let Cycles use this computer's GPUs: ``backend``, or the fastest one that has a GPU and render
    kernels here. The preferences change for this session only (they are not marked as changed, so
    Blender does not save them on exit).

    :return: The backend now in use, or ``"NONE"`` (nothing changed).
    """
    prefs = preferences()
    if prefs is None:
        return "NONE"
    if backend is not None and backend not in BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(BACKENDS)}, not {backend!r}")
    for name in _backends():
        # A backend asked for by name may compile its kernels at the first render.
        if (backend is not None and name != backend) or (backend is None and not _has_kernels(name)):
            continue
        found = backend_devices(name)
        if not found:
            continue
        saved = bpy.context.preferences
        dirty = saved.is_dirty
        prefs.compute_device_type = name
        for entry in prefs.devices:
            # The CPU beside a GPU slows it down: the GPU waits for the CPU's tiles.
            entry.use = entry.type == name
        saved.is_dirty = dirty
        return name
    return "NONE"


def device_for(device: Device | str) -> Literal["GPU", "CPU"]:
    """
    What to set ``scene.cycles.device`` to. ``"AUTO"`` and ``"GPU"`` are the GPU when the
    preferences have one, or, when they name no backend, when ``use_gpu`` finds one (not with
    ``BLENDER_AGENT_GPU=0`` in the environment); the CPU otherwise.
    """
    if device not in ("AUTO", "GPU", "CPU"):
        raise ValueError(f"device must be 'AUTO', 'GPU' or 'CPU', not {device!r}")
    if device == "CPU" or os.environ.get("BLENDER_AGENT_GPU", "1").strip() == "0":
        return "CPU"
    prefs = preferences()
    if prefs is None:
        return "CPU"
    if prefs.get_compute_device_type() != "NONE":  # The user chose: their GPUs, or none of them.
        return "GPU" if enabled() != "NONE" else "CPU"
    return "GPU" if use_gpu() != "NONE" else "CPU"
