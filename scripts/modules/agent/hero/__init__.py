# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The hero character's core (gap list 6, G58-G61): one base character every hero is shaped from.

``base`` holds its base meshes as data this package owns (``hero/data/hero_base.blend``, CC0):
MPFB2's body, cut below the head, with its build targets as ``build_*`` shape keys, and Human Base
Meshes' stylized head; ``base.load("BODY" | "HEAD")`` appends one into the scene, and
``base.join_neck(body, head)`` joins them into one closed mesh (parts ``body``, ``neck``, ``head``)
whose build keys carry the head along.

``character`` builds the hero base character from them: :func:`base_character` gives the joined
base at a height with its landmarks, parts, face shading, rig, skin and pose correctives, and
records its topology (:func:`topology_hash`), which ``agent.gate.check`` holds T1 characters to
(``hero_topology``); :func:`face_loops` counts the edge loops around its eyes and mouth.

``sliders`` shapes it: ``sliders.build(obj)`` makes the library of ``hero/keys.json`` (50-100 shape
keys by group, with ranges and mirror symmetry) on a base character, and ``sliders.set(obj,
values)`` sets them, clamped to their ranges.

``proportions`` changes how it is built, skeleton and all: ``proportions.set(obj, heads_tall=3)`` or ``{"legs": 1.2}``.

``marks`` finds both from points marked on drawings (chin, eye corners, shoulders, knees ...): ``marks.fit(obj, {"front":
{"chin": [512, 210], ...}, "right": {...}})`` solves all the drawings together, at once and without rendering, and tells
which marks contradict the others.

``fit`` fits them to a concept sheet: ``fit.to_concept(obj, concept)`` searches the sliders whose
silhouettes (and marked regions: eyes, mouth, hands) best match the concept's views, returning the
best sets for a pairwise tournament. Name the keys the concept differs in (``keys=``): left out,
every slider that moves the silhouette is fitted, more than the default budget settles.
:func:`measure` gives the hero's height, girths and lengths, and ``outfit`` dresses it:
``outfit.fit(obj, spec)`` makes hair, garments sized from those measurements, details and
accessories with the existing generators, each stamped with parts and bound to the rig.

``looks`` colours it: ``looks.shade(obj, skin=...)`` gives skin, hair, clothes and eyes each the shadow, outline and shine
that suit their colour, the hair a ring of light, and the forehead the fringe's shadow.

Typical use::

    body = agent.hero.base.load("BODY")
    head = agent.hero.base.load("HEAD")
    body["agent_provenance"]["licence"]        # "CC0-1.0"
    joined = agent.hero.base.join_neck(body, head)
    joined["max_normal_angle"], joined["gap"]  # the seam's checks

    hero = agent.hero.base_character(height=1.6)
    agent.hero.face_loops(bpy.data.objects[hero["mesh"]])["eye_loops"]
    agent.hero.sliders.build(bpy.data.objects[hero["mesh"]])
    agent.hero.sliders.set(bpy.data.objects[hero["mesh"]], {"eye_size": 0.5, "jaw_taper": 0.3})
    found = agent.hero.fit.to_concept(bpy.data.objects[hero["mesh"]], {"front": front, "right": side},
                                      keys=["head_size", "leg_length", "shoulder_width"], origin="TOP")
    found["candidates"]                        # the best sets, for critique.tournament_packets
    agent.hero.measure(bpy.data.objects[hero["mesh"]])["heads_tall"]
"""

from __future__ import annotations

from . import base, character, fit, looks, marks, outfit, proportions, sliders
from .character import base_character, face_loops, topology_hash
from .fit import measure

__all__ = ("base", "base_character", "character", "face_loops", "fit", "looks", "marks", "measure", "outfit",
           "proportions", "sliders", "topology_hash")
