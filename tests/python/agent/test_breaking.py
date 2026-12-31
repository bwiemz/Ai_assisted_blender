# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportOptionalSubscript=false, reportArgumentType=false, reportCallIssue=false

"""
``agent.breaking``: pieces are closed, fill what they were, break as their material does and the same way each time; they
come down by themselves, what is held stands, and mending leaves the file as it was; the files for game engines; and the
Break panel.
"""

import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from typing import Any, cast, override

import _agent
import addon_utils
import bpy
import numpy as np
import numpy.typing as npt
from agent import _mcp, breaking, export, image
from agent._breakage import KINDS, PIECE, RECORD, WAYS, WHOLE, kind_of_words
from agent.breaking._flat import Flat
from agent.breaking._out import rest_of

Floats = npt.NDArray[np.float64]
Vec = tuple[float, float, float]


def state() -> dict[str, list[str]]:
    kinds = ("objects", "collections", "meshes", "materials", "lights", "worlds", "cameras", "images", "node_groups", "scenes",
             "actions", "armatures")
    return {kind: sorted(block.name for block in getattr(bpy.data, kind)) for kind in kinds}


def material(name: str, colour: Vec = (0.5, 0.5, 0.5)) -> bpy.types.Material:
    made = bpy.data.materials.new(name)
    shader = next(node for node in made.node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
    shader.inputs["Base Color"].default_value = (*colour, 1.0)
    return made


def box(name: str, low: Vec, high: Vec, look: bpy.types.Material | None = None) -> bpy.types.Object:
    points = [(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    if look is not None:
        mesh.materials.append(look)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def wall(look: str = "Stone", name: str = "Wall") -> bpy.types.Object:
    return box(name, (-2.0, -0.15, 0.0), (2.0, 0.15, 2.5), material(look))


def pieces_of(name: str) -> list[bpy.types.Object]:
    return sorted((obj for obj in bpy.data.objects[name].children if PIECE in obj), key=lambda obj: cast(int, obj[PIECE]))


def volume(mesh: bpy.types.Mesh) -> float:
    corners = Flat.of(mesh).points[_triangles(mesh)]
    return float(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6.0)


def _triangles(mesh: bpy.types.Mesh) -> npt.NDArray[np.int32]:
    mesh.calc_loop_triangles()
    found = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", found)
    return found.reshape(-1, 3)


def places(name: str, frame: int | None = None) -> Floats:
    """Where the pieces are at a frame after the break, or where they were cut: until then they are hidden."""
    empty = bpy.data.objects[name]
    if frame is None:
        return np.array([(empty.matrix_world @ rest_of(obj)).translation[:] for obj in pieces_of(name)])
    bpy.context.scene.frame_set(frame)
    return np.array([obj.matrix_world.translation[:] for obj in pieces_of(name)])


class Clean(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)


class NativeTests(Clean):
    """``_agent.rigid_break`` and ``_agent.joint_areas``."""

    def fall(self, **changes: Any) -> tuple[Floats, npt.NDArray[np.int32], Floats]:
        """Two cubes on each other, one metre over the ground."""
        cube = np.array([(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)], dtype=np.float64)
        given: dict[str, Any] = {
            "hull_points": np.concatenate((cube, cube)), "hull_offsets": np.array([0, 8, 16], np.int32),
            "hull_piece": np.array([0, 1], np.int32), "centers": np.array([(0, 0, 1.5), (0, 0, 2.5)], np.float64),
            "masses": np.full(2, 100.0), "frictions": np.full(2, 0.7), "bounces": np.zeros(2), "anchors": np.zeros(2),
            "bonds": np.array([(0, 1)], np.int32), "bond_values": np.array([(1e9, 1e9)], np.float64),
            "events": np.zeros((0, 8)), "statics": [], "movers": []} | changes
        order = ("hull_points", "hull_offsets", "hull_piece", "centers", "masses", "frictions", "bounces", "anchors", "bonds",
                 "bond_values", "events", "statics", "movers")
        rest = {"frames": 49, "fps": 24.0, "substeps": 10, "gravity": (0.0, 0.0, -9.81), "velocity": (0.0, 0.0, 0.0),
                "spin": (0.0, 0.0, 0.0), "floor": 0.0, "seed": 0} | {k: v for k, v in changes.items() if k not in order}
        moved, freed, breaks = _agent.rigid_break(*(given[key] for key in order), **rest)
        return (np.frombuffer(moved, np.float64).reshape(-1, 2, 7), np.frombuffer(freed, np.int32),
                np.frombuffer(breaks, np.float64).reshape(-1, 6))

    def test_it_falls_lands_and_stays_one_when_it_is_strong(self) -> None:
        moved, freed, _breaks = self.fall()
        self.assertAlmostEqual(moved[4, 0, 2], 1.5 - 0.5 * 9.81 * (4 / 24) ** 2, delta=0.03)
        np.testing.assert_allclose(moved[-1, :, 2], (0.5, 1.5), atol=0.05)
        np.testing.assert_allclose(moved[-1, 1, :3] - moved[-1, 0, :3], (0, 0, 1), atol=1e-5)  # still one
        self.assertEqual(freed.tolist(), [0, 0])

    def test_a_weak_joint_breaks_and_nothing_sinks_into_the_ground(self) -> None:
        moved, _freed, breaks = self.fall(bond_values=np.array([(1.0, 1e9)]))
        self.assertGreater(len(breaks), 0)
        self.assertGreater(np.abs(moved[-1, 1, :3] - moved[-1, 0, :3] - (0, 0, 1)).max(), 1e-4)
        self.assertGreater(moved[:, :, 2].min(), 0.44)

    def test_a_fast_blow_goes_to_what_it_hits_and_is_not_lost(self) -> None:
        # Bullet leaves open which piece of a wall it is that something fast is about to hit: it was whatever stood in memory.
        cube = np.array([(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)], dtype=np.float64)
        wall = [(k * 0.4, 0.0, 0.3) for k in range(7)]
        for target in range(7):
            blows = []
            for speed in (20.0, 60.0):
                _moved, _freed, breaks = self.fall(
                    hull_points=np.concatenate([*(cube * (0.4, 0.3, 0.6) for _k in wall), cube * 0.12]),
                    hull_offsets=np.arange(9, dtype=np.int32) * 8, hull_piece=np.arange(8, dtype=np.int32),
                    centers=np.array([*wall, (target * 0.4, -1.0, 0.3)]), masses=np.array([100.0] * 7 + [20.0]),
                    frictions=np.full(8, 0.6), bounces=np.full(8, 0.1), anchors=np.array([50.0] * 7 + [0.0]),
                    bonds=np.array([(k, k + 1) for k in range(6)], np.int32), bond_values=np.tile((50.0, 1e5), (6, 1)),
                    events=np.array([(0.0, 7, 0.0, speed, 0.0, 0.0, 0.0, 0.0)]), frames=6, substeps=8)
                self.assertEqual(breaks[:2, 1].tolist(), [7.0, float(target)])  # the stone sets off, then hits
                blows.append(breaks[1, 2])
            self.assertGreater(blows[1], 1.5 * blows[0])

    def test_nothing_goes_through_a_thin_floor(self) -> None:
        points = np.array([(-9, -9, 0), (9, -9, 0), (9, 9, 0), (-9, 9, 0)], dtype=np.float64)
        for turn in (1, -1):  # whichever way its faces look
            tris = np.array([(0, 1, 2), (0, 2, 3)], np.int32)[:, ::turn].copy()
            for speed in (0.0, 30.0, 300.0):
                with self.subTest(turn=turn, speed=speed):
                    moved, _freed, _breaks = self.fall(bond_values=np.array([(1.0, 1.0)]), floor=-50.0, substeps=4,
                                                       statics=[(points, tris)], velocity=(0.0, 0.0, -speed))
                    inside = np.abs(moved[:, :, :2]).max(axis=(0, 2)) < 8.5
                    self.assertTrue(inside.any())
                    self.assertGreater(moved[:, inside, 2].min(), 0.0)

    def test_what_is_fixed_hangs_until_it_is_torn_off(self) -> None:
        moved, freed, _breaks = self.fall(anchors=np.array([1e9, 1e9]))
        np.testing.assert_allclose(moved[-1, :, 2], (1.5, 2.5), atol=1e-6)
        self.assertEqual(freed.tolist(), [-1, -1])
        torn, freed, _breaks = self.fall(anchors=np.array([1e9, 1e9]),
                                         events=np.array([(0.25, 1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0)]))
        self.assertEqual(int(freed[0]), -1)
        self.assertGreater(int(freed[1]), 3)
        self.assertGreater(torn[-1, 1, 0], 0.4)

    def test_it_says_what_is_wrong_with_what_it_is_given(self) -> None:
        for name, value in (("masses", np.array([100.0, -1.0])), ("hull_piece", np.array([0, 5], np.int32)),
                            ("bonds", np.array([(0, 7)], np.int32)), ("frames", 0), ("fps", 0.0),
                            ("centers", np.full((2, 3), np.nan))):
            with self.subTest(name), self.assertRaises((ValueError, OverflowError)):
                _ = self.fall(**{name: value})

    def test_joint_areas(self) -> None:
        one, two = box("A", (0, 0, 0), (1, 1, 1)).data, box("B", (1.0, 0.25, 0.25), (2.0, 0.75, 0.75)).data
        points = [np.array([v.co[:] for v in mesh.vertices]) for mesh in (one, two)]
        tris = [_triangles(one), _triangles(two) + 8]
        pairs, values = _agent.joint_areas(
            np.concatenate(points).astype(np.float32), np.concatenate(tris), np.array([0, 8, 16], np.int32),
            np.array([0, 12, 24], np.int32), np.array([0.01, 0.01]))
        self.assertEqual(np.frombuffer(pairs, np.int32).tolist(), [0, 1])
        found = np.frombuffer(values, np.float64)
        self.assertAlmostEqual(found[0], 0.25, delta=0.02)
        np.testing.assert_allclose(found[2:5], (1.0, 0.5, 0.5), atol=0.05)
        np.testing.assert_allclose(np.abs(found[5:8]), (1.0, 0.0, 0.0), atol=0.05)


class ShatterTests(Clean):
    def test_pieces_are_closed_and_fill_what_it_was(self) -> None:
        for look in ("Stone", "Bricks", "Wood", "Glass", "Porcelain", "Ice", "Concrete"):
            with self.subTest(look):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                made = breaking.shatter(wall(look), 40, seed=3)
                found = pieces_of(made["broken"])
                self.assertEqual(len(found), made["pieces"])
                self.assertGreaterEqual(made["pieces"], 25)
                self.assertTrue(all(Flat.of(obj.data).closed for obj in found))
                self.assertAlmostEqual(sum(volume(obj.data) for obj in found), 4.0 * 0.3 * 2.5, delta=0.03)
                self.assertEqual(list(made["kinds"]), [kind_of_words([look.lower()])])
                self.assertAlmostEqual(made["mass"], KINDS[next(iter(made["kinds"]))].density * 3.0, delta=0.012 * made["mass"])
                self.assertEqual(made["uncut"], 0)
                self.assertGreater(made["joints"], made["pieces"] - 1)

    def test_it_breaks_the_same_way_each_time_and_another_with_another_seed(self) -> None:
        def corners(seed: int) -> list[bytes]:
            made = breaking.shatter(bpy.data.objects["Wall"], 30, seed=seed)
            return [Flat.of(obj.data).points.tobytes() for obj in pieces_of(made["broken"])]

        _ = wall()
        first = corners(1)
        self.assertEqual(first, corners(1))
        self.assertNotEqual(first, corners(2))

    def test_pieces_are_smaller_where_it_is_struck(self) -> None:
        made = breaking.shatter(wall(), 80, at=(1.5, 0.0, 0.5))
        found = pieces_of(made["broken"])
        far = np.linalg.norm(np.array([obj.matrix_world.translation[:] for obj in found]) - (1.5, 0.0, 0.5), axis=1)
        sizes = np.array([volume(obj.data) for obj in found])
        self.assertLess(sizes[far < 0.6].mean(), 0.35 * sizes[far > 2.0].mean())

    def test_the_outside_keeps_its_material_and_the_broken_faces_get_one(self) -> None:
        thing = wall()
        made = breaking.shatter(thing, 20)
        for obj in pieces_of(made["broken"]):
            flat = Flat.of(obj.data)
            facing, _areas, middles = flat.normals()
            names = [slot.material.name for slot in obj.material_slots]
            middles = middles + np.array(obj.matrix_world.translation[:])
            surface = np.isclose(np.abs(middles[:, 1]), 0.15, atol=1e-4) & (np.abs(facing[:, 1]) > 0.99)
            for face in np.flatnonzero(surface):
                self.assertNotIn("Inside", names[flat.slots[face]])
        self.assertEqual(thing.data.materials[0].name, "Stone")

    def test_metal_only_comes_apart_into_its_parts(self) -> None:
        look = material("Steel")
        parts = [box(f"Part {k}", (k * 1.0, 0, 0), (k * 1.0 + 0.9, 1, 1), look) for k in range(3)]
        made = breaking.shatter(parts, 60, name="Machine")
        self.assertEqual((made["pieces"], made["uncut"], made["kinds"]), (3, 3, {"METAL": 3}))
        self.assertTrue(made["broken"].startswith("Machine"))

    def test_mending_leaves_the_file_as_it_was(self) -> None:
        thing, other = wall(), box("Lintel", (-2, -0.2, 2.5), (2, 0.2, 2.8), material("Oak"))
        other.hide_render = True
        before = state()
        made = breaking.smash([thing, other], "BLAST", pieces=30, seconds=0.5)
        self.assertTrue(thing.hide_viewport and thing.hide_render)
        self.assertEqual([one["name"] for one in breaking.broken_things()], [made["broken"]])
        told = breaking.mend(pieces_of(made["broken"])[3])  # any of its pieces will do
        self.assertEqual(sorted(told["restored"]), ["Lintel", "Wall"])
        self.assertEqual(told["removed"], made["pieces"])
        self.assertEqual(state(), before)
        self.assertFalse(thing.hide_viewport or thing.hide_render or other.hide_viewport)
        self.assertTrue(other.hide_render)
        self.assertEqual(breaking.broken_things(), [])

    def test_breaking_it_again_starts_from_the_whole(self) -> None:
        first = breaking.shatter(wall(), 20)
        again = breaking.shatter(first["broken"], 40, material="GLASS")
        self.assertEqual(again["kinds"], {"GLASS": again["pieces"]})
        self.assertEqual(len(breaking.broken_things()), 1)

    def test_what_is_wrong_is_said(self) -> None:
        thing = wall()
        for error, given in ((ValueError, {"pieces": 1}), (ValueError, {"material": "CHEESE"}), (ValueError, {"rough": 2.0}),
                             (TypeError, {"pieces": 3.5}), (ValueError, {"at": (0.0, 1.0)})):
            with self.subTest(given), self.assertRaises(error):
                _ = breaking.shatter(thing, **{"pieces": 10, **given})
        with self.assertRaisesRegex(ValueError, "not broken"):
            _ = breaking.mend(thing)
        thing.hide_viewport = True
        with self.assertRaisesRegex(ValueError, "hidden"):
            _ = breaking.shatter(thing, 10)

    def test_words_say_what_it_is(self) -> None:
        self.assertEqual(kind_of_words(["wall", "glass"]), "GLASS")
        self.assertEqual(kind_of_words(["old", "bricks"]), "BRICKS")
        self.assertIsNone(kind_of_words(["material", "001"]))


class MovementTests(Clean):
    @override
    def setUp(self) -> None:
        super().setUp()
        _ = box("Ground", (-8, -8, -0.2), (8, 8, 0), material("Soil"))

    def test_a_blow_leaves_a_hole_and_the_wall_stands(self) -> None:
        made = breaking.smash(wall(), "HIT", pieces=90, at=(0, -0.15, 1.3), direction=(0, 1, 0), frame=10, seconds=2.0)
        self.assertEqual((made["way"], made["breaks_at"] >= 10, made["frames"]), ("HIT", True, [10, 58]))
        self.assertGreater(made["loose"], 3)
        self.assertLess(made["loose"], 0.6 * made["pieces"])
        before, after = places(made["broken"]), places(made["broken"], 58)
        moved = np.linalg.norm(after - before, axis=1)
        near = np.linalg.norm(before[:, [0, 2]] - (0, 1.3), axis=1)
        self.assertGreater(np.median(moved[near < 0.25]), 0.5)
        self.assertLess(np.median(moved[near > 1.4]), 0.01)
        self.assertGreater((after - before)[near < 0.25, 1].mean(), 0.2)  # the way it was hit
        self.assertGreater(after[:, 2].min(), -0.02)

    def test_the_whole_is_seen_until_it_breaks(self) -> None:
        made = breaking.smash(wall(), "HIT", pieces=20, frame=10, seconds=1.0)
        scene, empty = bpy.context.scene, bpy.data.objects[made["broken"]]
        whole = next(obj for obj in empty.children if WHOLE in obj)
        for frame, seen in ((1, True), (made["breaks_at"] - 1, True), (made["breaks_at"], False), (30, False)):
            scene.frame_set(frame)
            self.assertEqual((not whole.hide_render, not whole.hide_viewport), (seen, seen), frame)
            self.assertEqual({obj.hide_render for obj in pieces_of(made["broken"])}, {seen}, frame)

    def test_a_drop_lands_and_breaks(self) -> None:
        pot = box("Vase", (-0.15, -0.15, 0.0), (0.15, 0.15, 0.4), material("Porcelain"))
        made = breaking.smash(pot, "DROP", pieces=30, height=1.0, frame=1, seconds=2.0)
        self.assertAlmostEqual(made["lifted"], 1.0, delta=0.01)
        self.assertGreater(made["loose"], 0)
        fall = (made["breaks_at"] - 1) / 24.0
        self.assertAlmostEqual(fall, (2.0 / 9.81) ** 0.5, delta=0.1)
        after = places(made["broken"], 49)
        self.assertGreater(after[:, 2].min(), -0.01)
        self.assertLess(after[:, 2].max(), 0.45)

    def test_a_collapse_brings_it_down(self) -> None:
        tower = box("Tower", (-1, -1, 0), (1, 1, 6), material("Concrete"))
        made = breaking.smash(tower, "COLLAPSE", pieces=80, frame=1, seconds=4.0)
        before, after = places(made["broken"]), places(made["broken"], 97)
        self.assertLess(after[:, 2].max(), 0.75 * before[:, 2].max())
        self.assertGreater(after[:, 2].min(), -0.05)

    def test_a_ram_goes_through_it(self) -> None:
        ball = box("Ball", (-0.4, -0.4, 0.8), (0.4, 0.4, 1.6), material("Steel"))
        for frame, y in ((1, -3.0), (25, 3.0)):
            ball.location.y = y
            _ = ball.keyframe_insert("location", frame=frame)
        thing = wall("Bricks")
        with self.assertRaisesRegex(ValueError, "RAM needs"):
            _ = breaking.smash(thing, "RAM", pieces=30)
        made = breaking.smash(thing, "RAM", pieces=80, by=ball, frame=1, seconds=2.0)
        self.assertGreater(made["loose"], 4)
        self.assertGreaterEqual(made["breaks_at"], 9)
        self.assertLessEqual(made["breaks_at"], 14)
        after = places(made["broken"], 49)
        inside = (np.abs(after[:, 0]) < 0.25) & (np.abs(after[:, 2] - 1.2) < 0.25) & (np.abs(after[:, 1]) < 0.15)
        self.assertFalse(inside.any())

    def test_a_soft_touch_breaks_nothing(self) -> None:
        made = breaking.smash(wall(), "HIT", pieces=20, strength=0.0001, seconds=0.5)
        self.assertEqual((made["loose"], made["breaks_at"]), (0, None))
        bpy.context.scene.frame_set(12)
        self.assertEqual({obj.hide_render for obj in pieces_of(made["broken"])}, {True})

    def test_the_same_pieces_move_another_way_and_the_same_again(self) -> None:
        first = breaking.smash(wall(), "HIT", pieces=30, seconds=1.0, frame=1)
        kept = [obj.name for obj in pieces_of(first["broken"])]
        actions = len(bpy.data.actions)
        end, given, moved = [], [], []
        real = _agent.rigid_break

        def noted(*values: Any, **options: Any) -> Any:
            given.append([*(np.array(value) for value in values if not isinstance(value, list)), *map(np.array, options.values())])
            moved.append(real(*values, **options))
            return moved[-1]

        for _time in range(2):
            with unittest.mock.patch.object(_agent, "rigid_break", noted):
                told = breaking.simulate(first["broken"], "BLAST", strength=2.0, seconds=1.0, frame=1)
            self.assertEqual((told["way"], [obj.name for obj in pieces_of(first["broken"])]), ("BLAST", kept))
            end.append(places(first["broken"], 25))
        # From cause to effect, so that the first that fails says where it comes from: what is given, how it moves, where it is seen.
        for number, (one, other) in enumerate(zip(*given, strict=True)):
            np.testing.assert_array_equal(one, other, f"what goes into the simulation, number {number}")
        for number, (one, other) in enumerate(zip(*moved, strict=True)):
            kind = np.int32 if number == 1 else np.float64
            np.testing.assert_array_equal(np.frombuffer(one, dtype=kind), np.frombuffer(other, dtype=kind), f"what comes out of it, number {number}")
        np.testing.assert_array_equal(end[0], end[1], "where the pieces are seen")
        self.assertLessEqual(len(bpy.data.actions), actions)

    def test_it_can_be_looked_at(self) -> None:
        made = breaking.smash(wall(), "HIT", pieces=20, seconds=1.0)
        before = state()
        with tempfile.TemporaryDirectory() as folder:
            told = breaking.film(made["broken"], f"{folder}/film.png", count=2, size=96, samples=1)
            picture = image.read(told["path"], origin="TOP")
        self.assertEqual((told["camera"], len(told["frames"])), ("OWN", 2))
        self.assertGreater(picture[..., :3].std(), 0.02)
        self.assertEqual(state(), before)


class GameTests(Clean):
    def test_every_engine_and_form(self) -> None:
        thing = wall("Bricks")
        made = breaking.smash(thing, "HIT", pieces=20, seconds=0.5, frame=1)
        before, frame = state(), bpy.context.scene.frame_current
        for target in ("UE5", "UNITY", "GODOT"):
            for what in breaking.WHAT:
                with self.subTest(target=target, what=what), tempfile.TemporaryDirectory() as folder:
                    pictures = 256 if target == "GODOT" else None
                    told = breaking.export(made["broken"], folder, target, what=what, pictures=pictures)
                    checked = export.verify(told["manifest_path"])
                    self.assertTrue(checked["ok"], checked)
                    self.assertEqual((told["pieces"], told["frames"]), (made["pieces"], 13 if what == "ANIMATION" else 0))
                    facts = json.loads(Path(folder, told["facts"]).read_text(encoding="utf-8"))
                    self.assertEqual(len(facts["pieces"]), made["pieces"])
                    self.assertAlmostEqual(sum(piece["mass"] for piece in facts["pieces"]), made["mass"], delta=0.01 * made["mass"])
                    self.assertEqual(any(name.endswith("_albedo.png") for name in told["files"]), pictures is not None)
                    self.assertEqual(bool(told["notes"]), (target, what) == ("UE5", "PIECES"))
                    if (target, what) == ("UE5", "PIECES"):  # it would make one mesh of all
                        self.assertFalse([name for name in told["files"] if name.endswith(".py")])
                self.assertEqual(state(), before)
        self.assertEqual(bpy.context.scene.frame_current, frame)

    def test_loose_pieces_come_back_where_they_were(self) -> None:
        made = breaking.shatter(wall(), 15)
        with self.assertRaisesRegex(ValueError, "simulate it first"):
            _ = breaking.export(made["broken"], "/tmp/none", "GODOT")
        want = {f"Wall_{k:03d}": np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
                for k, obj in enumerate(pieces_of(made["broken"]))}
        with tempfile.TemporaryDirectory() as folder:
            _ = breaking.export(made["broken"], folder, "GODOT", what="PIECES", pictures=None)
            old = set(bpy.data.objects)
            _ = bpy.ops.import_scene.gltf(filepath=str(next(Path(folder).glob("*.glb"))))
            bpy.context.view_layer.update()
            found = {obj.name.split(".")[0]: obj for obj in set(bpy.data.objects) - old if obj.type == 'MESH'}
        for name, points in want.items():
            got = np.array([found[name].matrix_world @ v.co for v in found[name].data.vertices])
            np.testing.assert_allclose((got.min(axis=0), got.max(axis=0)), (points.min(axis=0), points.max(axis=0)), atol=1e-4)


class BridgeTests(Clean):
    def test_agents_break_mend_and_export(self) -> None:
        _ = wall("Glass", "Pane")
        told = _mcp.break_thing()
        self.assertEqual((list(told["ways"]), list(told["materials"]), told["broken"]), (list(WAYS), list(KINDS), []))
        made = _mcp.break_thing(["Pane"], "HIT", {"pieces": 20, "seconds": 0.5}, picture=False)
        self.assertEqual(made["kinds"], {"GLASS": made["pieces"]})
        other = _mcp.break_thing(made["broken"], "BLAST", {"seconds": 0.5}, same_pieces=True, picture=False)
        self.assertEqual((other["way"], other["pieces"]), ("BLAST", made["pieces"]))
        with tempfile.TemporaryDirectory() as folder:
            written = _mcp.break_export(made["broken"], folder, {"target": "GODOT", "what": "PIECES", "pictures": None})
            self.assertTrue(Path(written["manifest_path"]).is_file())
        self.assertEqual(_mcp.break_thing(["Pane"], "MEND")["restored"], ["Pane"])
        only = _mcp.break_thing("Pane", "SHATTER", {"pieces": 10}, picture=False)
        self.assertNotIn("way", only)
        for objects, options, same in ((None, {"pieces": 10}, False), (["Pane", "Pane"], {}, True), (["Nothing"], {}, False)):
            with self.subTest(objects), self.assertRaises((KeyError, ValueError)):
                _ = _mcp.break_thing(objects, "HIT", options, same_pieces=same)

    def test_the_panel(self) -> None:
        loaded = addon_utils.enable("agent_bridge")
        self.assertIsNotNone(loaded)
        self.addCleanup(addon_utils.disable, "agent_bridge")
        scene, thing = bpy.context.scene, wall()
        thing.select_set(True)
        bpy.context.view_layer.objects.active = thing
        given = scene.agent_break_panel
        given.pieces, given.seconds, given.material = 15, 0.5, "WOOD"
        self.assertEqual(bpy.ops.agent_bridge.break_thing(way="HIT"), {'FINISHED'})
        empty = bpy.context.active_object
        self.assertEqual(json.loads(empty[RECORD])["material"], "WOOD")
        kept = len(pieces_of(empty.name))
        given.same_pieces = True
        self.assertEqual(bpy.ops.agent_bridge.break_thing(way="BLAST"), {'FINISHED'})
        self.assertEqual((bpy.context.active_object, len(pieces_of(empty.name))), (empty, kept))
        with self.assertRaisesRegex(RuntimeError, "moving object"):
            _ = bpy.ops.agent_bridge.break_thing(way="RAM")
        with self.assertRaisesRegex(RuntimeError, "Save the .blend"):
            _ = bpy.ops.agent_bridge.break_export()
        with tempfile.TemporaryDirectory() as folder:
            given.folder, given.target, given.what = folder, "GODOT", "PIECES"
            self.assertEqual(bpy.ops.agent_bridge.break_export(), {'FINISHED'})
            self.assertTrue(list(Path(folder).glob("*.glb")))
        self.assertEqual(bpy.ops.agent_bridge.break_mend(), {'FINISHED'})
        self.assertEqual(bpy.context.active_object, thing)
        self.assertEqual(breaking.broken_things(), [])


if __name__ == "__main__":
    unittest.main()
