# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave custom properties, nodes and collections untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The game's project: the scene as ``agent.export.sync`` sends it to Godot, and beside it what makes a game of it: the
player (``_game``, copied in), what each thing does, the pieces of what breaks, the sky, and where one begins.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast, final

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from ..export._fingerprint import digest
from ..export._looks import look
from ..export._project import Sent, deliver
from ..export._shared import clean, put
from ._pieces import Broken, break_up, print_of
from ._roles import Body, Roles, along, marked, roles_of, turned
from ._sky import Sky, inside, sky_of
from ._start import Start, start_of

__all__ = ("FORMAT", "GAME", "Built", "build", "home", "project_of", "ready", "to_blender", "to_godot")

Floats = npt.NDArray[np.float64]

FORMAT = "AGENT_PLAY"
#: Raised when what the game reads is written otherwise.
_VERSION = 1
#: Where a project has the game's scripts, and what is played with them.
GAME, _PLAYED = "addons/blender_play", "blender_play"
#: Hidden from Godot: what was made for the game, and what it is asked and says.
_KEPT = ".play"
_SOURCE = Path(__file__).with_name("_game")
#: A sky of one colour that is darker than this lights nothing: a new scene's is.
_DARK = 0.12
#: What a project of our own begins as. Its settings are the person's from then on.
_PROJECT = """; Engine configuration file.
; Made by Blender to play {title}. What Blender writes here is in blender/, blender_play/ and addons/.

config_version=5

[application]

config/name={title}
run/main_scene="res://addons/blender_play/play.tscn"

[display]

window/size/viewport_width=1280
window/size/viewport_height=720

[physics]

3d/physics_engine="Jolt Physics"

[rendering]

anti_aliasing/quality/msaa_3d=2
lights_and_shadows/directional_shadow/size=4096
lights_and_shadows/directional_shadow/soft_shadow_filter_quality=3
lights_and_shadows/positional_shadow/soft_shadow_filter_quality=3
lights_and_shadows/positional_shadow/atlas_size=8192
textures/default_filters/anisotropic_filtering_level=3
"""


@dataclass
class Built:
    """What was made of a scene."""

    project: Path
    name: str
    #: Changes with anything Godot has to take in, or the game to look at anew.
    print: str
    start: Start
    roles: Roles
    #: What is not made yet for want of time, and what could not be.
    waiting: list[str] = field(default_factory=list[str])
    failed: dict[str, str] = field(default_factory=dict[str, str])
    notes: list[str] = field(default_factory=list[str])

    @property
    def folder(self) -> Path:
        """Where in the project the game finds what is played."""
        return self.project / _PLAYED / self.name


def home() -> Path:
    """The folder of the projects made here."""
    from agent_generator import places

    return places.root() / "play"


def project_of(scene: bpy.types.Scene) -> Path:
    """The project of a scene: one for each file, and for each scene in it."""
    path = bpy.data.filepath
    stem = clean(Path(path).stem if path else "Untitled") or "Untitled"
    return home() / f"{stem}-{digest(path, scene.name)[:6]}"


def kept(project: Path) -> Path:
    """The folder in a project that Godot does not look at."""
    return project / _KEPT


def to_godot(at: Vector) -> list[float]:
    """A place or direction as the game has it."""
    return [round(at.x, 4), round(at.z, 4), round(-at.y, 4)]


def to_blender(at: list[float]) -> list[float]:
    """A place or direction of the game as it is here."""
    return [round(at[0], 3), round(-at[2], 3), round(at[1], 3)]


def ready(project: Path, title: str) -> bool:
    """Have a project with the game's scripts in it; whether anything of that was written."""
    wrote = False
    settings = project / "project.godot"
    if not settings.is_file():
        project.mkdir(parents=True, exist_ok=True)
        put(settings, _PROJECT.format(title=json.dumps(title, ensure_ascii=False)).encode())
        wrote = True
    for file in sorted(path for path in _SOURCE.iterdir() if path.suffix in (".gd", ".tscn")):
        target, contents = project / GAME / file.name, file.read_bytes()
        if not target.is_file() or target.read_bytes() != contents:
            target.parent.mkdir(parents=True, exist_ok=True)
            put(target, contents)
            wrote = True
    return wrote


# -- What of it is a game's ------------------------------------------------------------------------


def _numbers(points: Floats) -> list[float]:
    return np.round(points, 4).ravel().tolist()


def _bounds(sent: Sent, water: list[str]) -> tuple[Vector, Vector]:
    """The corners of all there is, but for the sea."""
    lows: list[Floats] = []
    highs: list[Floats] = []
    for name, model in sent.models.items():
        obj = bpy.data.objects.get(model.who[0][0]) if model.who else None
        if obj is None or name in water or "agent_stage" in obj:
            continue
        box = np.array([each[:] for each in cast(Any, obj).bound_box], dtype=np.float64)
        places = np.stack(model.places)
        corners = np.einsum("nij,kj->nki", places[:, :3, :3], box) + places[:, None, :3, 3]
        lows.append(corners.min(axis=(0, 1)))
        highs.append(corners.max(axis=(0, 1)))
    if not lows:
        return Vector((-1.0, -1.0, 0.0)), Vector((1.0, 1.0, 2.0))
    return Vector(np.min(lows, axis=0).tolist()), Vector(np.max(highs, axis=0).tolist())


def _breaks_at(body: Body) -> float:
    """How sudden a change of speed (m/s) breaks something that falls."""
    kind = max(body.kinds, key=lambda each: body.kinds[each])
    if body.kinds.get("GLASS", 0.0) + body.kinds.get("CERAMIC", 0.0) > 0.3:
        return 3.0
    return {"ICE": 4.0, "WOOD": 7.0, "STONE": 9.0, "BRICKS": 7.0, "CONCRETE": 9.0}.get(kind, 14.0)


def _count(body: Body, scale: float, stands: bool) -> int:
    """How many pieces something breaks into."""
    size = float((body.high - body.low).max()) * scale
    if not stands:
        return 12 if size < 0.4 else 20 if size < 0.9 else 36
    return 45 if size < 2.2 else 120 if size < 6.0 else 220


@final
class _Pieces:
    """The pieces of what breaks, each made once."""

    def __init__(self, sent: Sent, built: Built, until: float | None) -> None:
        self.sent, self.built, self.until = sent, built, until
        self.path = kept(built.project) / f"{built.name}-pieces.json"
        try:
            self.had = cast("dict[str, dict[str, Any]]", json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            self.had = {}
        self.now: dict[str, dict[str, Any]] = {}
        self.made = 0

    def of(self, model: str, count: int, only_glass: bool) -> tuple[str, Broken] | None:
        """The file of a model's pieces, and what the game needs to know of them; None when there is none yet."""
        file = f"pieces/{model}{' glass' if only_glass else ''} {count}.glb"
        if file in self.now:
            held = self.now[file]
        else:
            wanted = print_of(self.sent, model, count, only_glass)
            held: dict[str, Any] = self.had.get(file, {})
            if held.get("print") != wanted or not ("why" in held or (self.built.folder / file).is_file()):
                if self.until is not None and self.made and time.perf_counter() > self.until:
                    self.built.waiting.append(f"pieces of {model}")
                    if held:
                        self.now[file] = held  # for the next time; what is there may not fit any more
                    return None
                self.made += 1
                held = {"print": wanted}
                try:
                    held["of"] = break_up(self.sent, model, count, only_glass=only_glass, into=self.built.folder / file)
                except (OSError, RuntimeError, ValueError) as ex:
                    held["why"] = str(ex)
            self.now[file] = held
        if "why" in held:
            self.built.failed[f"pieces of {model}"] = held["why"]
            return None
        return file, held["of"]

    def keep(self) -> None:
        """Remember them for the next time, and take away those that nothing breaks into any more."""
        text = json.dumps(self.now, ensure_ascii=False)
        if self.now != self.had:
            put(self.path, text.encode())
        folder = self.built.folder / "pieces"
        wanted = {file.partition("/")[2] for file in self.now}
        for path in folder.glob("*.glb") if folder.is_dir() else ():
            if path.name not in wanted:
                path.unlink(missing_ok=True)
                path.with_name(path.name + ".import").unlink(missing_ok=True)


def _things(sent: Sent, built: Built, until: float | None) -> dict[str, Any]:
    """What each thing does, as the game reads it."""
    roles = built.roles
    of = {who: name for name, model in sent.models.items() for who, holder in model.who if not holder}
    shapes = {name: [_numbers(turned(points)) for points in given] for name, given in roles.rocks.items()}
    out: dict[str, Any] = {
        "airy": roles.airy, "water": roles.water, "hidden": roles.hidden, "trunks": roles.trunks,
        "passes": [sent.called[name] for name in roles.passes], "doors": [], "loose": [], "breaks": [], "broken": {}}
    for name, door in roles.doors.items():
        body = roles.bodies[name]
        shapes[of[name]] = [_numbers(turned(points)) for points in body.shapes]
        out["doors"].append({
            "node": sent.called[name], "model": of[name], "hinge": _numbers(turned(door.hinge)),
            "middle": _numbers(turned(door.middle)), "shut": door.shut, "wide": door.shut + door.wide, "both": door.both})
    for name in roles.loose:
        body = roles.bodies[name]
        shapes[of[name]] = [_numbers(turned(points)) for points in body.shapes]
        out["loose"].append({
            "node": sent.called[name], "model": of[name], "mass": round(body.mass, 4), "friction": body.friction,
            "bounce": body.bounce, "along": along(sent.called, bpy.data.objects[name])})
    pieces = _Pieces(sent, built, until)
    for name in roles.breaks:
        body, obj = roles.bodies[name], bpy.data.objects[name]
        stands = name not in roles.loose
        scale = np.abs(np.array(obj.matrix_world.to_scale(), dtype=np.float64))
        found = pieces.of(of[name], _count(body, float(scale.max()), stands), stands and "GLASS" in body.kinds)
        if found is None:
            continue
        file, about = found
        out["broken"][file] = about
        out["breaks"].append({"node": sent.called[name], "pieces": file, "stands": stands,
                              "weighs": round(float(np.prod(scale)), 5), "breaks_at": _breaks_at(body)})
    pieces.keep()
    out["shapes"] = shapes
    return out


def _moves(sent: Sent) -> dict[str, str]:
    """The movement each figure is in the middle of."""
    out: dict[str, str] = {}
    for figure in sent.figures.values():
        data = figure.armature.animation_data
        action = None if data is None else data.action
        if action is not None and figure.armature.name in sent.called:
            out[sent.called[figure.armature.name]] = action.name
    return out


def _held(path: Path) -> dict[str, Any]:
    try:
        said = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return cast("dict[str, Any]", said) if isinstance(said, dict) else {}


def _glows(scene: bpy.types.Scene) -> bool:
    """Whether anything but lamps gives light."""
    seen = {slot.material for obj in scene.objects if obj.visible_get() for slot in obj.material_slots}
    return any(max(look(material).emission) > 0.0 or "emission" in look(material).pictures for material in seen
               if material is not None)


def _light(scene: bpy.types.Scene, built: Built, before: Mapping[str, Any]) -> dict[str, Any]:
    """The sky and the light in the shade, as the game reads it."""
    was: dict[str, Any] = dict(before.get("sky") or {})
    path = built.folder / "sky.hdr"
    known = str(was.get("print", "")) if not was.get("picture") or path.is_file() else ""
    found: Sky | None = sky_of(scene.world, known)
    sky = was
    if found is not None:
        sky.clear()
        sky.update(print=found.print, picture="sky.hdr" if found.picture else "", color=list(found.colour),
                   open=list(found.open), own_sun=None)
        if found.sun is not None:
            sky["own_sun"] = {"toward": to_godot(Vector(found.sun.toward)), "color": list(found.sun.colour),
                              "energy": found.sun.energy}
        if found.picture:
            path.parent.mkdir(parents=True, exist_ok=True)
            put(path, found.picture)
        else:
            path.unlink(missing_ok=True)
            path.with_name(path.name + ".import").unlink(missing_ok=True)
    lamps = {cast(Any, obj.data).type for obj in scene.objects if obj.type == 'LIGHT' and obj.visible_get()}
    sky["sun"] = None if 'SUN' in lamps else sky["own_sun"]
    sky["inside"] = [0.3 * each for each in sky["open"]]
    sky["day"] = not lamps and not sky["picture"] and max(sky["color"]) < _DARK and not _glows(scene)
    if sky["day"]:
        built.notes.append("Nothing lights the scene: it is played by daylight")
    elif built.start.inside:
        shade = inside(scene, (built.start.at + Vector((0.0, 0.0, 1.5)))[:])
        if shade is not None:
            sky["inside"] = [round(each, 5) for each in shade]
    sky["starts_inside"] = built.start.inside
    return sky


def _view(scene: bpy.types.Scene) -> dict[str, Any]:
    """How bright the picture is and how its colours are shown."""
    settings: Any = scene.view_settings
    soft = str(settings.view_transform) not in ("Standard", "Raw", "False Color")
    return {"exposure": round(2.0 ** float(settings.exposure), 4), "tone": "SOFT" if soft else "PLAIN"}


def build(scene: bpy.types.Scene, *, start: str, detail: str, patience: float | None,
          view: tuple[Vector, Vector] | None, called: dict[str, str]) -> Built:
    """
    Make a game of a scene, or bring it up to date.

    :param start: One of ``STARTS``.
    :param detail: How finely what only Blender draws is drawn, as ``sync.send`` has it.
    :param patience: Seconds for drawing, and again for breaking things up; None: as long as it takes.
    :param called: Filled with what the game calls each object.
    """
    title = Path(bpy.data.filepath).stem or scene.name
    project = project_of(scene)
    wrote = ready(project, title)
    name = clean(scene.name) or "Scene"
    sent = deliver("GODOT", keep=False, folder=str(project), name=name, collection="", solid=True, detail=detail,
                   patience=patience)
    called.update(sent.called)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    roles = roles_of(sent, depsgraph)
    low, high = _bounds(sent, roles.water)
    path = project / _PLAYED / name / "play.json"
    before = _held(path)
    if before.get("version") != _VERSION:
        before = {}
    airy = {who for model in (*roles.airy, *roles.hidden) for who, _holder in sent.models[model].who} | set(roles.passes)
    wet = {who for model in roles.water for who, _holder in sent.models[model].who}
    begins = start_of(scene, depsgraph, start, airy=airy | {obj.name for obj in scene.objects if marked(obj) == "PASSES"},
                      water=wet, low=low, high=high, view=view)
    built = Built(project, name, "", begins, roles, [str(each) for each in sent.told["waiting"]],
                  {str(key): str(why) for key, why in sent.told["failed"].items()})
    things = _things(sent, built, None if patience is None else time.perf_counter() + patience)
    size = max(high.x - low.x, high.y - low.y)
    # A room has nothing outside it to step on; a land ends where it ends.
    floor = round(low.z, 3) if size < 45.0 or not begins.ground else None
    made: dict[str, Any] = {
        "format": FORMAT, "version": _VERSION, "title": title, "level": sent.level,
        "start": {"at": to_godot(begins.at), "look": to_godot(begins.look)}, "floor": floor, "low": round(low.z, 3),
        "size": round(size, 2), **things, "moves": _moves(sent), "sky": _light(scene, built, before),
        "view": _view(scene)}
    text = json.dumps(made, ensure_ascii=False, separators=(",", ":"))
    built.print = digest(sent.state["revision"], sent.state["levels"], text, _own_files())
    if wrote or built.print != _print_of(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        put(path, json.dumps({**made, "print": built.print}, ensure_ascii=False, separators=(",", ":")).encode())
    return built


def _print_of(path: Path) -> str:
    return str(_held(path).get("print", ""))


def _own_files() -> str:
    """What the game's scripts are now."""
    return digest(*(file.read_bytes() for file in sorted(_SOURCE.iterdir()) if file.suffix in (".gd", ".tscn")))
