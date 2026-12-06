# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The critic worker's memory and VRAM policy (stdlib only).

``mode``: a GPU with at least ``RESIDENT_VRAM`` bytes (decimal, as ``nvidia-smi`` reports: this
machine's 34.2 GB qualifies) keeps its models loaded between scores (``RESIDENT``, unloaded after
an idle spell); anything less, or no CUDA, loads, scores and exits per asset, one model at a time
(``PER_ASSET``).

``memory_ok``: the worker runs under a RAM cap (``BLENDER_AGENT_CRITIC_MEMORY``, ``DEFAULT_CAP``,
from ``LEAST_CAP`` to ``MOST_CAP``), and starts only when the machine's available memory less the
cap leaves ``FREE_FLOOR`` (16 GiB) for everything else.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import cast

__all__ = ("CAP_VARIABLE", "DEFAULT_CAP", "FREE_FLOOR", "LEAST_CAP", "MOST_CAP", "PER_ASSET", "RESIDENT",
           "RESIDENT_VRAM", "memory_cap", "memory_ok", "mode", "parse_size", "read_meminfo")

RESIDENT = "RESIDENT"
PER_ASSET = "PER_ASSET"
#: Bytes of VRAM from which models stay resident: 32 GB, decimal.
RESIDENT_VRAM = 32 * 10**9
#: Bytes of RAM that must stay free besides the worker's cap.
FREE_FLOOR = 16 * 2**30
CAP_VARIABLE = "BLENDER_AGENT_CRITIC_MEMORY"
DEFAULT_CAP = "8G"
LEAST_CAP = 6 * 2**30
MOST_CAP = 8 * 2**30

_UNITS = {"": 1, "K": 2**10, "M": 2**20, "G": 2**30}
_SIZE = re.compile(r"(\d+(?:\.\d+)?)([KMG]?)")


def mode(vram_bytes: int | None) -> str:
    """
    The worker's mode for a GPU with ``vram_bytes`` of memory.

    :param vram_bytes: The GPU's memory in bytes, or None without CUDA.
    :returns: ``RESIDENT`` from ``RESIDENT_VRAM`` bytes up, else ``PER_ASSET``.
    :raises TypeError: For ``vram_bytes`` that is not an int or None.
    :raises ValueError: For a negative ``vram_bytes``.
    """
    value = cast(object, vram_bytes)
    if value is None:
        return PER_ASSET
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"vram_bytes must be an int or None, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"vram_bytes must not be negative, not {value}")
    return RESIDENT if value >= RESIDENT_VRAM else PER_ASSET


def parse_size(text: str) -> int:
    """
    Bytes in a size as systemd writes one: ``8G``, ``7.5G``, ``6144M`` (binary units).

    :raises TypeError: For ``text`` that is not a string.
    :raises ValueError: For text that is not such a size.
    """
    if not isinstance(cast(object, text), str):
        raise TypeError(f"text must be a size such as '8G', not {type(text).__name__}")
    found = _SIZE.fullmatch(text.strip().upper())
    if found is None:
        raise ValueError(f"text must be a size such as '8G' or '6144M', not {text!r}")
    return int(float(found.group(1)) * _UNITS[found.group(2)])


def memory_cap(environ: Mapping[str, str] | None = None) -> int:
    """
    The worker's RAM cap in bytes: ``BLENDER_AGENT_CRITIC_MEMORY`` (``DEFAULT_CAP`` when unset).

    :raises ValueError: For a value that is not a size, or one outside ``LEAST_CAP`` to
        ``MOST_CAP`` (6G to 8G).
    """
    held = (os.environ if environ is None else environ).get(CAP_VARIABLE) or DEFAULT_CAP
    try:
        cap = parse_size(held)
    except ValueError:
        raise ValueError(f"{CAP_VARIABLE} must be a size such as '8G', not {held!r}") from None
    if not LEAST_CAP <= cap <= MOST_CAP:
        raise ValueError(f"{CAP_VARIABLE} must be from 6G to 8G, not {held!r}")
    return cap


def read_meminfo(text: str) -> dict[str, int]:
    """
    ``/proc/meminfo``'s fields in bytes, by name (``MemAvailable``, ``MemTotal``…).

    :raises TypeError: For ``text`` that is not a string.
    """
    if not isinstance(cast(object, text), str):
        raise TypeError(f"text must be /proc/meminfo's text, not {type(text).__name__}")
    found: dict[str, int] = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        words = rest.split()
        if words and words[0].isdigit():
            found[name.strip()] = int(words[0]) * (1024 if len(words) > 1 and words[1] == "kB" else 1)
    return found


def memory_ok(meminfo: Mapping[str, int], cap: int | None = None) -> tuple[bool, str]:
    """
    Whether the worker may start: ``MemAvailable`` less its ``cap`` leaves ``FREE_FLOOR``.

    :param meminfo: ``read_meminfo``'s fields (bytes).
    :param cap: The worker's cap in bytes; None: ``memory_cap()``.
    :returns: (True, "") or (False, why not, in GiB).
    :raises TypeError: For ``meminfo`` that is not a mapping, or a ``cap`` that is not an int.
    :raises ValueError: For ``meminfo`` without ``MemAvailable``.
    """
    held = cast(object, meminfo)
    if not isinstance(held, Mapping):
        raise TypeError(f"meminfo must be read_meminfo's fields, not {type(held).__name__}")
    available = cast(Mapping[str, object], held).get("MemAvailable")
    if isinstance(available, bool) or not isinstance(available, int):
        # ValueError: a mapping of the right type that lacks the field
        raise ValueError("meminfo has no MemAvailable")  # noqa: TRY004
    limit = memory_cap() if cap is None else cast(object, cap)
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError(f"cap must be bytes (an int), not {type(limit).__name__}")
    left = available - limit
    if left < FREE_FLOOR:
        return False, (f"{available / 2**30:.1f} GiB available less the critic's {limit / 2**30:.1f} GiB cap leaves "
                       f"{left / 2**30:.1f} GiB, under the {FREE_FLOOR / 2**30:.0f} GiB that must stay free")
    return True, ""
