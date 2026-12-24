# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The defect router: a fixed table from a critique's defect (``agent.critique.DEFECTS``) to the
polish operators that address it, in the order to try them, and the parameters to try each at.

``route(critique, tried=..., direction=...)`` takes the critique's one flaw (``{"part", "defect",
"severity"}``, as ``agent.critique.submit`` gives it) and gives the next ``STEPS`` attempts not yet
in ``tried``, each ``{"op", "params", "part", "attempt"}``: ``agent.polish.apply(obj, op, part,
**params)`` runs it, and ``attempt`` is what to add to ``tried`` once it has been tried.

- **Strength:** severity 1, 2 and 3 move each parameter the router strengthens (``Param.stronger``)
  a third, two thirds and all the way from its default to its bound (or to its ``Param.reach``,
  where all the way would be too hard: a weld of 1 mm, holes of 64 sides): ``high`` towards
  ``high``, ``low`` towards ``low``; a count is rounded, though at least one step from its
  default, and ``none`` parameters and choices keep their defaults.
- **Direction:** an operator with signed parameters (``both``: scales, offsets, angles, bulge)
  moves only those, all one way: ``direction="larger"`` towards ``high``, ``"smaller"`` towards
  ``low``. The critique's fixed JSON carries no direction, so the caller gives it (the loop
  derives it from the concept); without one each such operator is two attempts, ``"<op>:+"``
  then ``"<op>:-"``, never both in one ``route`` (applied together they would cancel), and one
  ``route`` gives at most one signed operator (two shape changes compound: a lattice scale times
  a part scale overshoots, and the pair could not tell which helped). Any other operator is one
  attempt, ``"<op>"``; an operator's own name in ``tried`` marks all of its attempts tried.
  ``tried`` holds one flaw's attempts: keep it per part and defect, as operators recur across
  defects. A name in it that is no attempt at the defect (a misspelling, another defect's) is
  refused, not ignored.
- **REGENERATE:** a defect no bounded edit fixes (``inconsistent_back``, ``melted_subpart``) routes
  to ``REGENERATE`` alone: the loop's answer is a new generation, not an operator.
- **Authored normals:** ``keep_normals=True`` leaves out ``SETS_NORMALS``, the operators that
  replace the part's custom normals, for a part shaded by normals made on purpose (a hero face's,
  from its proxy: ``agent.hero.base_character``), which a critic judging MATCAP would trade away.

Typical use::

    steps = agent.polish.router.route({"part": "arm_L", "defect": "lumpy", "severity": 2})
    agent.polish.apply(hero, steps[0]["op"], steps[0]["part"], **steps[0]["params"])
    nxt = agent.polish.router.next_attempt(flaw, [steps[0]["attempt"]])   # None once exhausted
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

from .._numbers import number, real, shown
from ..schema import suggest
from ._core import OPERATORS, Param

__all__ = ("DIRECTIONS", "REGENERATE", "SETS_NORMALS", "STEPS", "TABLE", "next_attempt", "route")

#: The table's answer to a defect no bounded edit fixes: generate the part (or asset) again.
REGENERATE = "REGENERATE"
#: Each defect's operators, in the order to try them.
TABLE: dict[str, tuple[str, ...]] = {
    "proportion_drift": ("adjust_proportion_lattice", "part_scale", "part_translate"),
    "silhouette_drift": ("adjust_proportion_lattice", "part_rotate", "part_scale"),
    "lumpy": ("smooth_lumps", "recalc_weighted_normals", "transfer_normal_cage"),
    "melted_edges": ("sharpen_creases", "bevel_hard_edges", "recalc_weighted_normals"),
    "face_artifact": ("transfer_normal_cage", "recalc_weighted_normals", "fix_normals"),
    "bad_topology": ("relax_topology", "clean_part_topology"),
    "plastic": ("roughness_breakup", "edge_wear", "shadow_tint_from_ao"),
    "flat_material": ("top_down_gradient", "shadow_tint_from_ao", "edge_wear"),
    "inconsistent_back": (REGENERATE,),
    "melted_subpart": (REGENERATE,),
}
#: The operators that replace the part's custom normals (``route``'s ``keep_normals`` leaves them out).
SETS_NORMALS: tuple[str, ...] = ("transfer_normal_cage", "recalc_weighted_normals")
#: The directions a caller may give: which way signed parameters move.
DIRECTIONS: tuple[str, ...] = ("larger", "smaller")
#: The most attempts ``route`` gives at once.
STEPS = 2
_KEYS = ("part", "defect", "severity")


def _flaw(critique: object) -> tuple[str, str, int]:
    """The critique's part, defect and severity, else an error naming what is wrong."""
    if not isinstance(critique, Mapping):
        raise TypeError(f"critique must be one flaw {{'part', 'defect', 'severity'}}, not {shown(critique)}")
    given = cast(Mapping[str, object], critique)
    extra = sorted(str(k) for k in given if k not in _KEYS)
    if extra:
        raise ValueError(f"critique has unknown keys {extra}; a flaw holds {', '.join(_KEYS)}")
    missing = [k for k in _KEYS if k not in given]
    if missing:
        raise ValueError(f"critique lacks {', '.join(missing)}; a flaw holds {', '.join(_KEYS)}")
    part, defect, severity = given["part"], given["defect"], given["severity"]
    if not isinstance(part, str) or not part:
        raise TypeError(f"critique.part must be a part's name, not {shown(part)}")
    if not isinstance(defect, str):
        raise TypeError(f"critique.defect must be a defect's name, not {shown(defect)}")
    if defect not in TABLE:
        raise ValueError(f"critique.defect: unknown defect {defect!r}{suggest(defect, TABLE)}; "
                         f"defects: {', '.join(TABLE)}")
    if isinstance(severity, bool) or not real(severity):
        raise TypeError(f"critique.severity must be 1, 2 or 3, not {shown(severity)}")
    value = number(severity, "critique.severity", low=1, high=3)
    if value not in (1.0, 2.0, 3.0):  # 2.0 is a whole number to JSON, as critique.submit takes it
        raise ValueError(f"critique.severity must be 1, 2 or 3, not {shown(severity)}")
    return part, defect, int(value)


def _names(defect: str) -> list[str]:
    """Every name ``tried`` may hold for ``defect``: its operators' own and their attempts'."""
    names: list[str] = []
    for op in TABLE[defect]:
        names += [op, f"{op}:+", f"{op}:-"] if _signed(op) else [op]
    return names


def _tried(tried: object, defect: str) -> set[str]:
    if isinstance(tried, (str, bytes)) or not isinstance(tried, Sequence):
        raise TypeError(f"tried must be a list of attempts ('<op>', '<op>:+', '<op>:-'), not {shown(tried)}")
    items = list(tried)
    known = _names(defect)
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"tried must hold attempts' names, not {shown(item)}")
        if item not in known:
            raise ValueError(f"tried: {item!r} is no attempt at {defect}{suggest(item, known)}; its attempts: "
                             f"{', '.join(known)} (keep tried per part and defect)")
    return cast(set[str], set(items))


def _direction(direction: object) -> str | None:
    if direction is None:
        return None
    if not isinstance(direction, str) or direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {', '.join(DIRECTIONS)} or None, not {shown(direction)}")
    return direction


def _value(param: Param, towards: float, share: float) -> float | int | str:
    """``param`` moved ``share`` of the way from its default to ``towards``; a count rounded, though
    one step from its default at least (severity 1 would round bevel segments 2.33 back to 2)."""
    default = param.default
    if isinstance(default, str):
        return default
    moved = default + share * (towards - default)
    if param.unit != "count":
        return moved
    counted = round(moved)
    if counted == default and towards != default:
        counted += 1 if towards > default else -1
    return counted


def _far(param: Param) -> float:
    """Where severity 3 takes a parameter the router strengthens: its ``reach``, else its bound."""
    if param.reach is not None:
        return param.reach
    return param.high if param.stronger == "high" else param.low


def _params(op: str, sign: int, share: float) -> dict[str, Any]:
    """Operator ``op``'s parameters for one attempt: signed ones moved ``sign`` ways when it has
    any (the rest at their defaults), else every strengthened one."""
    params = OPERATORS[op].params
    signed = any(p.stronger == "both" for p in params)
    values: dict[str, Any] = {}
    for p in params:
        if p.stronger == "both":
            values[p.name] = _value(p, p.high if sign > 0 else p.low, share)
        elif p.stronger in ("high", "low") and not signed:
            values[p.name] = _value(p, _far(p), share)
        else:
            values[p.name] = p.default
    return values


def _signed(op: str) -> bool:
    """Whether operator ``op`` has signed parameters (``Param.stronger`` ``both``)."""
    return op != REGENERATE and any(p.stronger == "both" for p in OPERATORS[op].params)


def _attempts(defect: str, direction: str | None) -> list[tuple[str, str, int]]:
    """Each attempt of ``defect``'s operators in order: (op, attempt name, sign)."""
    found: list[tuple[str, str, int]] = []
    for op in TABLE[defect]:
        if not _signed(op):
            found.append((op, op, 1))
            continue
        signs = (1, -1) if direction is None else ((1,) if direction == "larger" else (-1,))
        found += [(op, f"{op}:{'+' if sign > 0 else '-'}", sign) for sign in signs]
    return found


def route(critique: Mapping[str, Any], *, tried: Sequence[str] = (), direction: str | None = None,
          keep_normals: bool = False) -> list[dict[str, Any]]:
    """
    The next attempts at a critique's flaw (module notes): up to ``STEPS`` of its defect's
    operators' attempts not in ``tried``, in ``TABLE`` order, each ``{"op", "params", "part",
    "attempt"}``, no operator twice and at most one signed one; ``REGENERATE`` comes alone (``params`` empty). Empty once
    every attempt is tried.

    :param critique: ``{"part", "defect", "severity"}``: the defect one of ``TABLE``'s, severity
        1 to 3.
    :param tried: Attempts already tried (their ``attempt``, or an operator's name for all of its),
        each one of the defect's.
    :param direction: ``"larger"`` or ``"smaller"`` for signed parameters; None: each way in turn.
    :param keep_normals: Leave out ``SETS_NORMALS``: the part's custom normals are made on purpose.
    :raises TypeError: For a critique, ``tried``, field or ``keep_normals`` of the wrong type.
    :raises ValueError: For an unknown defect or key, a missing key, a severity other than 1 to 3,
        an unknown direction, or a name in ``tried`` that is no attempt at the defect.
    """
    part, defect, severity = _flaw(cast(object, critique))
    done = _tried(cast(object, tried), defect)
    way = _direction(cast(object, direction))
    if not isinstance(cast(object, keep_normals), bool):  # MCP callers send any JSON type
        raise TypeError(f"keep_normals must be True or False, not {shown(keep_normals)}")
    if keep_normals:
        done |= set(SETS_NORMALS)
    share = severity / 3.0
    steps: list[dict[str, Any]] = []
    for op, attempt, sign in _attempts(defect, way):
        if attempt in done or op in done or any(step["op"] == op for step in steps):
            continue  # one way per call: "<op>:+" then "<op>:-" together would cancel
        if op == REGENERATE:  # alone: after other attempts it waits for them
            if steps:
                break
            return [{"op": REGENERATE, "params": {}, "part": part, "attempt": REGENERATE}]
        if _signed(op) and any(_signed(step["op"]) for step in steps):
            break  # one shape change per call: two compound, and the pair could not tell them apart
        steps.append({"op": op, "params": _params(op, sign, share), "part": part, "attempt": attempt})
        if len(steps) == STEPS:
            break
    return steps


def next_attempt(critique: Mapping[str, Any], tried: Sequence[str], *, direction: str | None = None,
                 keep_normals: bool = False) -> list[dict[str, Any]] | None:
    """
    ``route``'s attempts at ``critique`` past ``tried``, or None once its defect's operators are
    exhausted (the loop then stops, or regenerates).

    :raises TypeError: As ``route``.
    :raises ValueError: As ``route``.
    """
    steps = route(critique, tried=tried, direction=direction, keep_normals=keep_normals)
    return steps or None
