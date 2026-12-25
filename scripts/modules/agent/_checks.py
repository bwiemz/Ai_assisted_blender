# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""What a checkup (``checkup``) looks for, in plain words. It loads nothing: a panel reads it as Blender starts."""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ("BUDGETS", "CHECKS", "LEVELS", "USES", "Check")

#: What a model is for, which decides what matters.
USES: dict[str, tuple[str, str]] = {
    "RENDER": ("Pictures", "Renders and animation: only what can be seen"),
    "GAME": ("A Game", "Also what a game engine has trouble with, and how heavy it is"),
    "PRINT": ("3D Printing", "Also whether it is one closed solid with walls thick enough"),
}

#: How bad a finding is, worst first.
LEVELS: tuple[str, ...] = ("PROBLEM", "WARNING", "TIP")

#: Triangles one object may have before it counts as heavy.
BUDGETS: dict[str, int] = {"RENDER": 3_000_000, "GAME": 50_000, "PRINT": 2_000_000}

_P, _W, _T = LEVELS


@dataclass(frozen=True)
class Check:
    """
    One thing that can be wrong.

    :ivar title: What the list says; ``{n}`` is how many, ``{s}`` an s when there are more than one.
    :ivar note: What it means and why it matters.
    :ivar levels: How bad it is for each of ``USES``; it is not looked for in one that is left out.
    :ivar fix: What the button says, or empty when it needs a person.
    :ivar safe: *Fix All* may do it: it takes nothing away that could have been meant.
    :ivar shows: It is a place on the mesh, so it can be selected.
    """

    title: str
    note: str
    levels: dict[str, str] = field(default_factory=dict)
    fix: str = ""
    safe: bool = False
    shows: bool = False


def _all(level: str, **other: str) -> dict[str, str]:
    return {**dict.fromkeys(USES, level), **other}


#: Every check by its code, in the order fixes are made: what a fix may bring about is mended after it.
CHECKS: dict[str, Check] = {
    "TWICE": Check("There twice", "Another object just like it is in the same place. They flicker, and count double",
                   _all(_P), "Remove the Copy", safe=True),
    "MISSING_PICTURE": Check("{n} picture file{s} missing",
                             "It shows pink where the picture should be. File > External "
                             "Data > Find Missing Files looks for it in a folder", _all(_P), "Use What Was Found",
                             safe=True),
    "NO_FACES": Check("Nothing to see", "The mesh has no faces, so it does not render", _all(_T)),
    "LOOSE": Check("{n} loose point{s}",
                   "Points and edges that belong to no face. They cannot be seen, but upset sizes, "
                   "physics and other programs", _all(_W), "Remove Them", safe=True, shows=True),
    "ZERO_AREA": Check("{n} face{s} with no area", "Faces squashed to a line. They shade black or break smoothing",
                       _all(_W), "Remove Them", safe=True, shows=True),
    "DOUBLED_FACES": Check("{n} face{s} there twice", "Two faces lie on top of each other, so they flicker",
                           _all(_P), "Remove the Copies", safe=True, shows=True),
    "NOT_JOINED": Check("{n} edge{s} not joined",
                        "Faces that meet but do not share their edge. Light shows through, and "
                        "they come apart when the mesh bends", _all(_W, PRINT=_P), "Join Them", safe=True, shows=True),
    "INSIDE_FACES": Check("{n} hidden wall{s} inside",
                          "Faces in the middle of the shape where more than two meet at an "
                          "edge. They are never seen and spoil smoothing", _all(_W, PRINT=_P), "Remove Them",
                          safe=True, shows=True),
    "BRANCHING": Check("{n} edge{s} shared by too many faces",
                       "Three or more faces meet at one edge, so it has no clear "
                       "inside and outside", {"RENDER": _T, "GAME": _T, "PRINT": _P}, shows=True),
    "HOLES": Check("{n} hole{s}", "Small gaps in the surface where faces are missing", _all(_W, PRINT=_P), "Fill Them",
                   safe=True, shows=True),
    "OPEN": Check("Open in {n} place{s}", "The surface ends there, so it is a shell and not a solid", {"PRINT": _P},
                  "Close It", shows=True),
    "INSIDE_OUT": Check("{n} face{s} inside out",
                        "They face the wrong way: black or see-through in games, and wrong for "
                        "bevels, hair and printing", _all(_P), "Turn Them Round", safe=True, shows=True),
    "STRAY": Check("{n} stray bit{s}", "Tiny pieces that touch nothing else of the model", _all(_W), "Remove Them",
                   shows=True),
    "CROSSING": Check("Surfaces go through each other", "It is not one clean solid. Some slicers print that hollow or "
                      "leave parts out", {"PRINT": _W}, "Make One Solid"),
    "THIN": Check("Thin walls", "Walls thinner than {least:g} mm may not print, or break", {"PRINT": _W}, shows=True),
    "NO_PICTURE_MAP": Check("Pictures cannot stick to it",
                            "Its material uses pictures, but the mesh has no UV map that "
                            "says where on it they go", _all(_P), "Unwrap It", safe=True),
    "NO_UV": Check("No UV map", "Textures and baked light need one", {"GAME": _W}, "Unwrap It", safe=True),
    "BLURRED_CORNERS": Check("Corners look smeared",
                             "Smooth shading runs across sharp corners, so flat sides look dented",
                             _all(_W, PRINT=_T), "Sharpen Them", safe=True, shows=True),
    "FACETED": Check("Looks faceted", "Every face is shaded flat, though they are parts of a curve", {"RENDER": _T,
                     "GAME": _T}, "Shade Smooth"),
    "MIRRORED_SCALE": Check("Turned over by its scale",
                            "A negative scale turns the object inside out in other programs",
                            _all(_W), "Apply the Scale", safe=True),
    "UNEVEN_SCALE": Check("Stretched by its scale", "Its scale differs by direction, so bevels, thickness and what is "
                          "attached to it come out uneven", {"RENDER": _T, "GAME": _W, "PRINT": _T}, "Apply the Scale",
                          safe=True),
    "SCALE": Check("Scale is not applied", "Its scale is {scale}. Engines and physics expect 1", {"GAME": _T},
                   "Apply the Scale", safe=True),
    "TINY": Check("Only {size} in size", "That is often a model made in another unit, and light and physics then look "
                  "wrong", _all(_W), "Make It {goal}"),
    "HUGE": Check("{size} in size", "That is often a model made in another unit, and light and physics then look wrong",
                  _all(_W), "Make It {goal}"),
    "HEAVY": Check("{n} triangles", "More than the {budget} set for one object. It gets slow", _all(_W),
                   "Reduce to {budget}"),
    "FLOATING": Check("Floats {gap} above {under}", "Nothing holds it up", {"RENDER": _T, "GAME": _T}, "Set It Down"),
    "FLICKER": Check("Flickers with {other}", "Faces of both lie in the same plane, so neither is clearly in front",
                     {"RENDER": _W, "GAME": _W}, "Move It 1 mm", safe=True),
    "FAR_ORIGIN": Check("Its origin is far away", "The point it turns and scales about is {gap} from it",
                        {"RENDER": _T, "GAME": _W}, "Move the Origin to It"),
    "NO_MATERIAL": Check("No material", "It renders plain grey. The Materials panel has some to put on it", {"RENDER": _T, "GAME": _T}),
    "UNUSED_SLOTS": Check("{n} material{s} not used", "In its list, but on none of its faces. Engines draw each one "
                          "separately", {"GAME": _T}, "Remove Them", safe=True),
    "NOT_RENDERED": Check("Will not be in renders", "You see it here, but it is switched off for rendering",
                          {"RENDER": _T}, "Show It in Renders"),
    "NGONS": Check("{n} face{s} with more than 4 corners", "The engine cuts them into triangles its own way, which can "
                   "change their shape and shading", {"GAME": _T}, "Cut Into Triangles"),
    "TOO_MANY_INFLUENCES": Check("{n} point{s} moved by too many bones", "The engine drops some of them, so they move "
                                 "wrongly", {"GAME": _W}, "Keep the Strongest", safe=True),
    "UNWEIGHTED_VERTICES": Check("{n} point{s} no bone moves", "They stay behind when the character moves",
                                 {"GAME": _P}),
    "LEAF_BONES": Check("{n} bone{s} that move nothing", "End bones another program added", {"GAME": _T},
                        "Remove Them"),
    "MULTIPLE_ROOT_BONES": Check("Several root bones", "The engine wants one bone that all others hang from",
                                 {"GAME": _W}),
    "ARMATURE_NOT_AT_ORIGIN": Check("The skeleton is not at the centre", "It comes into the engine moved by as much",
                                    {"GAME": _W}),
    "TEXTURE_NOT_POWER_OF_TWO": Check("Picture size does not suit engines", "Sides of 512, 1024, 2048 and so on can be "
                                      "made smaller with distance and compressed", {"GAME": _T}),
    "KEYED_DEFORM_DROPPED": Check("Some of its movement will be left out", "It has shape keys and other deforming "
                                  "modifiers; this file format keeps only the keys", {"GAME": _W}),
    "NO_CAMERA": Check("No camera", "Blender cannot render without one", {"RENDER": _T}, "Add One"),
    "NO_LIGHT": Check("No light", "The scene has no lamp and a black sky, so renders are black", {"RENDER": _T},
                      "Light It"),
}
