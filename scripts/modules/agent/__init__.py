# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
agent: BlenderAgent's toolkit for building and checking game assets headlessly.

Submodules (imported on first use, e.g. ``agent.health.report(obj)``):

- ``health``      mesh health report (topology, poles, self-intersections, UVs)
- ``snapshot``    multi-view diagnostic images (clay, wire, normals, attributes)
- ``schema``      live node/RNA schema reflection and a validated node-tree builder
- ``render``      renders with the real materials: the GPU found and used, three qualities, beauty sheets,
                  stills, animations that pick up where they stopped
- ``memory``      where a file's memory goes; copies merged, unused data and reloadable pixels let go
- ``checkup``     all that is wrong with the models in one list, in plain words, and how to mend each
- ``contact``     what floats, sinks in, almost touches or z-fights; setting objects down on others
- ``checkpoint``  in-memory checkpoints and rollback transactions
- ``sculpt``      headless sculpt strokes and sculpt layers
- ``retopo``      guided quad remesh, anime head template, template fitting
- ``normals``     stylized custom normals, outline normals in colours/UVs
- ``face_sdf``    face shadow SDF threshold maps
- ``rig``         rig builder, face shapes, RBF correctives, secondary chains, spring bones
- ``animal``      four-legged animals: bodies to start from, a skeleton for any mesh of one, gaits that suit its size
- ``filmstrip``   an animation in one picture, many frames over a still floor, and measured: feet that slide,
                  joints that jump or shake, a broken loop
- ``scenemap``    where everything is, which places on floors and tables are free, and where a thing fits
- ``recipes``     a sequence of steps that worked, kept under a name: made again with other settings, changed
                  in place
- ``skin``        voxel skinning, weight checks, deformation diagnostics
- ``texture``     mesh maps, layer stacks, multi-channel bakes, channel packing
- ``uv``          islands, texel density, straightening, packing, trim sheets
- ``garment``     2D pattern garments: panels, seams, sewing and draping onto a body
- ``texgraph``    tiling texture graphs (Substance-style) to PBR maps, materials and engine packages
- ``terrain``     heightfields, hydraulic/thermal erosion, terrain masks, engine heightmaps, scattering
- ``landscape``   whole landscapes in a call: rivers, waterfalls, lakes, caves, biomes with their plants; any
                  of them alone
- ``landmarks``   what one finds one's way by: watchtowers, castles, temples, lighthouses, standing stones, whole or
                  in ruins; and ruins of any building, with rubble and ivy
- ``interior``    furnished rooms and homes: a kitchen, a tavern, a house of rooms, one piece of furniture; or
                  furniture for the walls there are
- ``lighting``    a scene lit in a mood, fitted to it: golden hour, horror, a product shot; and back again
- ``breaking``    walls, windows, crates or whole buildings broken into pieces that fit, how they come down, and that
                  for a game engine
- ``play``        walk through the scene as in a game, through Godot: doors open, small things can be pushed and
                  thrown, glass breaks
- ``people``      characters who do things: walk somewhere round what is in the way, sit on a chair, wave, pick a
                  cup up and put it down, talk with each other
- ``speech``      typed lines spoken by a voice on this computer, or recorded, with what the lips do to them
- ``weather``     rain, storms, snow and fog over any scene, with wet or white ground; each number can be keyframed
- ``materials``   worn metal, mossy stone, wet wood, bricks, cloth ... with settings to change, or one of a photo
- ``shots``       good camera angles of whatever the scene is, with pictures to choose from
- ``composition`` whether a view of a landscape, a town or a room is a good picture: its faults and what helps,
                  a better frame, what one sees along a path
- ``pointing``    what the person at Blender means by "this": their selection, their viewpoint and what
                  they circled or drew an arrow to
- ``create``      what the Create panel makes: towns, buildings, trees, characters, hair, clothes and more
                  from a few settings, changed after in place
- ``foliage``     trees and plants from growth rules: bark, junctions, leaf cards, LODs, wind data
- ``wrangle``     VEX-style attribute snippets compiled to Geometry Nodes modifiers
- ``pdg``         batch task graphs: work items in parallel worker Blenders, cached by content
- ``sim``         cloth, soft bodies, grains and strands cached per frame; Mantaflow and Bullet bakes
- ``vfx``         vertex animation textures (VAT) and flipbook sprite sheets for game engines
- ``mocap``       characterisation and retargeting between humanoid rigs, BVH included
- ``export``      game-engine export: pre-flight checks and fixes, LODs, collision, sockets
- ``usd``         layered USD assets: variants, override layers, Storm look-dev renders
- ``dense``       region edits on dense meshes without Edit mode; masked bulk operations
- ``scene_scale`` massive scenes: audit, shared meshes, instancing, display budget, frozen rigs
- ``reference``   concept turnarounds: split a sheet into views, match the model's silhouettes
- ``ingest``      image-to-3D meshes: import, clean, stand upright, symmetry
- ``generate``    pictures to 3D models on this computer's graphics card, in the background
- ``hand``        modelling, sculpting and painting by hand, at the pixels of a picture that is looked at and drawn on
- ``video_motion`` the movement of somebody in a video, put on a character
- ``hair``        anime hair: ribbons and clumps from guides, a check against the head, bone chains
- ``hairstyle``   whole hairstyles of clumped, tapering locks: fringes, lengths, tails and buns from settings
- ``motion``      keyframes from intent: pose assets, mirroring, blocking with anticipation and overshoot,
                  walk and run cycles, ready-made actions, follow-through on spring bones
- ``lipsync``     words to phonemes and visemes, tracks from TTS timings or a WAV, keyed shape keys,
                  the inside of the mouth
- ``shapes``      lofts, sweeps, lathes, tubes, arches, roofs, stairs and railings with clean quads and
                  UVs; rebuilt with new arguments
- ``toon``        anime cel-shading look-dev: toon materials, inverted-hull outlines, one shared light
- ``style``       style guides as data (palette, per-class budgets and proportions) and checks of assets
                  against them
- ``eyes``        anime eyes: eye textures, eye surfaces closing a head's eye holes, gaze, highlight cards
- ``expressions`` expression textures: eye cells, texture swaps through an atlas, overlays a shape key brings in
- ``anim_layers`` animation layers on an armature: override and additive layers over a base, evaluated, merged
- ``modstack``    a non-destructive Edit Poly stack (extrude, inset, bevel, delete...), instanced, collapsed
- ``hardsurface`` mid-poly hard surface: chamfered edges and weighted normals
- ``insert``      insert meshes laid on a surface, singly or along a curve, as ZBrush's IMM brushes
- ``job``         long jobs (the agent_job_* MCP tools): progress, saving what a job made, loading it
- ``script``      background scripts: their options, a clean file to start from, a result a caller reads
- ``image``       images as numpy arrays with the row order stated: read, write, grids, text, to Blender
- ``parts``       part ids: named face regions stamped by every generator, kept through joins, LODs and HLODs
- ``gate``        Gate 1: an asset's deterministic checks per tier and kind (health, scale, UVs, size, budget)
- ``critique``    Gate 3: rubric packets for a vision-model critic, fixed-JSON critiques, pairwise judging in
                  both orders, round-robin ranking
- ``defects``     deliberate defects (lumpy, melted edges, proportion drift, inconsistent back, plastic) for
                  the defect benchmark, and picking a learned gate's threshold
- ``polish``      bounded polish operators on one part (proportions, lumps, creases, symmetry...), each
                  undone when it fails or breaks the mesh
- ``evidence``    what can be measured of a part's quality without a critic: surface, silhouette, material
- ``loop``        the refinement loop: checkpoint a part, critique it, apply the router's operators, keep a
                  step only when Gate 1 holds and a pairwise judgement prefers it, else roll back
- ``hero``        the hero character's core: its CC0 base meshes (an MPFB2 body with build keys, a stylized
                  head)
- ``regen``       part regeneration: the concept cropped to a part for a paid image-to-3D call, its result
                  integrated in the part's place
- ``kit``         modular building kits: pieces made to one grid, checked against it, assembled cell by cell
- ``building``    buildings: facades from a split grammar in a style, whole buildings on a footprint or
                  put together from pieces they share, interior cards, floor plans
- ``themes``      styles for whole places, houses, streets and land: ready-made, one's own, or captured
                  from what was made
- ``city``        cities: road networks, blocks and lots, terrain levelled for the roads, road meshes,
                  street furniture, bridges, railways and a building on every lot
- ``dressing``    set dressing: where props can go, props placed by rules, moss, dirt, wet and snow masks
- ``decals``      mesh decals: decal pictures, decals projected onto a mesh, decals scattered by rules
- ``cinematic``   cutscenes: framed camera shots with moves, a timeline, dialogue on heads, export to
                  OpenTimelineIO and engine sequences
- ``variants``    character variants on one skeleton for crowds: outfits, recolours, body morphs, crowd LODs
                  and VAT clips
- ``rocks``       faceted rocks: a hull chiselled by planar cuts, soft normals, box-mapped UVs
- ``water``       rivers on a heightfield: a course traced down its flow, a water surface, flow and shore maps
- ``geology``     rock formations: arches, hoodoos, buttes, basalt columns, sea stacks, put where a landscape has them
- ``gameplay``    gameplay metadata: ledges, climbable walls, grapple points, vaults, tags, engine export
- ``vehicle``     wheeled vehicles: wheels found on a model, a rig with wheel and door bones, engine setup numbers
- ``library``     a local asset library: assets added with their facts, searched, compared, loaded; Blender catalogs

Conventions: world-space metres unless a docstring says "object space"; images are row-major
with the bottom row first; UVs are Blender UVs (v = 0 at the bottom).

Call ``agent.docs()`` for this overview, ``agent.docs("sculpt")`` for a module's functions and
``agent.docs("sculpt.stroke")`` for one function.
"""

from __future__ import annotations

import importlib
import inspect
import sys
from collections.abc import Callable
from types import ModuleType
from typing import TYPE_CHECKING, override

from _agent import __version__ as core_version

from . import _result

if TYPE_CHECKING:
    # Submodules load lazily through ``__getattr__`` below; this tells type checkers they exist.
    # Add each submodule here when it is created.
    from . import anim_layers as anim_layers
    from . import animal as animal
    from . import breaking as breaking
    from . import building as building
    from . import checkpoint as checkpoint
    from . import checkup as checkup
    from . import cinematic as cinematic
    from . import city as city
    from . import composition as composition
    from . import contact as contact
    from . import create as create
    from . import critique as critique
    from . import decals as decals
    from . import defects as defects
    from . import dense as dense
    from . import dressing as dressing
    from . import evidence as evidence
    from . import export as export
    from . import expressions as expressions
    from . import eyes as eyes
    from . import face_sdf as face_sdf
    from . import filmstrip as filmstrip
    from . import foliage as foliage
    from . import gameplay as gameplay
    from . import garment as garment
    from . import gate as gate
    from . import generate as generate
    from . import geology as geology
    from . import hair as hair
    from . import hairstyle as hairstyle
    from . import hand as hand
    from . import hardsurface as hardsurface
    from . import health as health
    from . import hero as hero
    from . import image as image
    from . import ingest as ingest
    from . import insert as insert
    from . import interior as interior
    from . import job as job
    from . import kit as kit
    from . import landmarks as landmarks
    from . import landscape as landscape
    from . import library as library
    from . import lighting as lighting
    from . import lipsync as lipsync
    from . import loop as loop
    from . import materials as materials
    from . import memory as memory
    from . import mocap as mocap
    from . import modstack as modstack
    from . import motion as motion
    from . import normals as normals
    from . import parts as parts
    from . import pdg as pdg
    from . import people as people
    from . import play as play
    from . import pointing as pointing
    from . import polish as polish
    from . import recipes as recipes
    from . import reference as reference
    from . import regen as regen
    from . import render as render
    from . import retopo as retopo
    from . import rig as rig
    from . import rocks as rocks
    from . import scene_scale as scene_scale
    from . import scenemap as scenemap
    from . import schema as schema
    from . import script as script
    from . import sculpt as sculpt
    from . import shapes as shapes
    from . import shots as shots
    from . import sim as sim
    from . import skin as skin
    from . import snapshot as snapshot
    from . import speech as speech
    from . import style as style
    from . import terrain as terrain
    from . import texgraph as texgraph
    from . import texture as texture
    from . import themes as themes
    from . import toon as toon
    from . import usd as usd
    from . import uv as uv
    from . import variants as variants
    from . import vehicle as vehicle
    from . import vfx as vfx
    from . import video_motion as video_motion
    from . import water as water
    from . import weather as weather
    from . import wrangle as wrangle

__all__ = (
    "core_version",
    "docs",
)

SUBMODULES: tuple[str, ...] = (
    "health",
    "checkup",
    "snapshot",
    "render",
    "memory",
    "schema",
    "contact",
    "checkpoint",
    "sculpt",
    "retopo",
    "normals",
    "face_sdf",
    "rig",
    "animal",
    "filmstrip",
    "scenemap",
    "recipes",
    "skin",
    "texture",
    "themes",
    "uv",
    "garment",
    "texgraph",
    "terrain",
    "foliage",
    "wrangle",
    "pdg",
    "sim",
    "vfx",
    "video_motion",
    "mocap",
    "export",
    "usd",
    "dense",
    "scene_scale",
    "anim_layers",
    "modstack",
    "hardsurface",
    "insert",
    "job",
    "script",
    "image",
    "reference",
    "ingest",
    "generate",
    "hair",
    "hairstyle",
    "hand",
    "motion",
    "lipsync",
    "speech",
    "shapes",
    "toon",
    "style",
    "eyes",
    "expressions",
    "kit",
    "building",
    "city",
    "dressing",
    "decals",
    "cinematic",
    "variants",
    "landmarks",
    "landscape",
    "interior",
    "lighting",
    "materials",
    "shots",
    "composition",
    "create",
    "pointing",
    "rocks",
    "water",
    "weather",
    "breaking",
    "people",
    "play",
    "gameplay",
    "geology",
    "vehicle",
    "library",
    "parts",
    "gate",
    "critique",
    "defects",
    "polish",
    "evidence",
    "loop",
    "hero",
    "regen",
)


def __getattr__(name: str) -> ModuleType:
    if name in SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module 'agent' has no attribute {name!r}")


#: Longest value shown in full in a signature or a module listing.
_SHORT = 80
#: Longest value shown for a constant asked for by name.
_LONG = 4000


class _Shown:
    """Stands in for a value in a signature, printed as ``text``."""

    def __init__(self, text: str) -> None:
        self.text: str = text

    @override
    def __repr__(self) -> str:
        return self.text


def _defined_in(value: object, module: ModuleType) -> bool:
    return str(getattr(value, "__module__", module.__name__)).startswith(module.__name__)


def _public_names(module: ModuleType) -> list[str]:
    names = getattr(module, "__all__", None)
    if names is None:
        names = [n for n in vars(module) if not n.startswith("_")]
    return [str(n) for n in names]


def _public_members(module: ModuleType) -> list[tuple[str, object]]:
    """Functions and classes defined in ``module`` (or its own submodules), in ``__all__`` order."""
    members: list[tuple[str, object]] = []
    for name in _public_names(module):
        value = getattr(module, name, None)
        if (inspect.isfunction(value) or inspect.isclass(value)) and _defined_in(value, module):
            members.append((name, value))
    return members


def _constants(module: ModuleType) -> list[tuple[str, object]]:
    """Public data in ``module``'s ``__all__`` (tables such as ``BRUSHES``)."""
    names = getattr(module, "__all__", ())
    found: list[tuple[str, object]] = []
    for name in names:
        value = getattr(module, name, None)
        if value is not None and not callable(value) and not isinstance(value, ModuleType):
            found.append((str(name), value))
    return found


def _submodules(module: ModuleType) -> list[tuple[str, ModuleType]]:
    return [(name, value) for name in _public_names(module)
            if isinstance(value := getattr(module, name, None), ModuleType) and _defined_in(value, module)]


def _value_text(value: object, limit: int) -> str:
    text = repr(value)
    if len(text) <= limit:
        return text
    size = f", {len(value)} items" if isinstance(value, (dict, list, tuple, set, frozenset)) else ""
    return f"{text[:limit]}... ({type(value).__name__}{size})"


def _short_default(value: Callable[..., object], default: object) -> object:
    """A long default by the name of the module constant it is, else elided."""
    if default is inspect.Parameter.empty or len(repr(default)) <= _SHORT:
        return default
    module = sys.modules.get(str(getattr(value, "__module__", "")))
    for name, constant in vars(module).items() if module is not None else ():
        if constant is default and not name.startswith("_"):
            return _Shown(name)
    return _Shown("...")


def _signature(value: object, *, drop_self: bool = False) -> str:
    if not callable(value):
        return ""
    try:
        sig = inspect.signature(value)
    except (TypeError, ValueError):
        return "(...)"
    parameters = [p.replace(default=_short_default(value, p.default)) for p in sig.parameters.values()]
    if drop_self and parameters and parameters[0].name in {"self", "cls"}:
        parameters = parameters[1:]
    return str(sig.replace(parameters=parameters))


def _summary(value: object) -> str:
    return (inspect.getdoc(value) or "").split("\n", 1)[0]


def _methods(cls: type) -> list[tuple[str, object]]:
    found: list[tuple[str, object]] = []
    for name, member in vars(cls).items():
        if name.startswith("_"):
            continue
        if isinstance(member, (staticmethod, classmethod)):
            found.append((name, member.__func__))
        elif inspect.isfunction(member) or isinstance(member, property):
            found.append((name, member))
    return found


def _describe(path: str, value: object) -> str:
    if isinstance(value, ModuleType):
        lines = [f"{path}: {inspect.getdoc(value) or ''}", ""]
        lines += [f"- {name}{_signature(member)}: {_summary(member)}" for name, member in _public_members(value)]
        constants = _constants(value)
        if constants:
            lines += ["", "Constants (ask for one by name for its full value):"]
            lines += [f"- {name} = {_value_text(constant, _SHORT)}" for name, constant in constants]
        modules = _submodules(value)
        if modules:
            lines += ["", "Submodules:"] + [f"- {name}: {_summary(module)}" for name, module in modules]
        return "\n".join(lines)
    if inspect.isclass(value):
        lines = [f"{path}{_signature(value)}", "", inspect.getdoc(value) or ""]
        methods = _methods(value)
        if methods:
            lines += ["", "Methods (ask for one by name for its full docstring):"]
            for name, member in methods:
                kind = " (property)" if isinstance(member, property) else _signature(member, drop_self=True)
                lines.append(f"- {name}{kind}: {_summary(member)}")
        return "\n".join(lines)
    if callable(value) or isinstance(value, property):
        text = f"{path}{_signature(value, drop_self=True)}\n\n{inspect.getdoc(value) or ''}"
        returns = _result.describe(value)
        return f"{text}\n\n{returns}" if returns else text
    return f"{path} = {_value_text(value, _LONG)}"


def docs(topic: str | None = None) -> str:
    """
    Return reference text for the agent toolkit.

    :param topic: None for the overview; a submodule ("sculpt", or "rig.rbf") for its
        functions, classes and constants with one-line summaries; a class
        ("texture.LayerStack") for its docstring and methods; a function or method
        ("sculpt.stroke", "texture.LayerStack.add_image") for its full docstring; or a constant
        ("skin.MOTIONS") for its value.
    :raises ValueError: For an unknown or private name.
    """
    if topic is None:
        lines = [f"agent (core {core_version})", "", inspect.cleandoc(__doc__ or "")]
        return "\n".join(lines)

    module_name, _, rest = topic.partition(".")
    if module_name not in SUBMODULES:
        raise ValueError(f"unknown topic {topic!r}; submodules: {', '.join(SUBMODULES)}")
    try:
        module = importlib.import_module(f".{module_name}", __name__)
    except ImportError as ex:
        return f"agent.{module_name} is not available in this build: {ex}"

    value: object = module
    path = f"agent.{module_name}"
    for part in rest.split(".") if rest else ():
        public = part in _public_names(value) if isinstance(value, ModuleType) else hasattr(value, part)
        if not part or part.startswith("_") or not public:
            raise ValueError(f"{path} has no {part!r}")
        value = getattr(value, part)
        path = f"{path}.{part}"
    return _describe(path, value)
