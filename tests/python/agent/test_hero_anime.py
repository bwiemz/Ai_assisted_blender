# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false

"""The hero's anime head (agent.hero.anime), its drawn lines (agent.hero.drawn) and eyes on the whole character: clean
quads in mirror images, loops round the eyes and the mouth, lids that close over the eyes at every eye size, lines and eyes
that follow the sliders and the expressions, and the topology the gate holds it to."""

import os
import tempfile
import unittest
from collections import Counter
from typing import Any, ClassVar, cast, override

import bpy
import numpy as np
import numpy.typing as npt
from agent import _hung, _lids, eyes, hero, parts, toon
from agent.hero import anime, drawn, sliders
from agent.retopo.templates import LANDMARKS, VERTEX_GROUPS
from agent.rig import face_shapes

Floats = npt.NDArray[np.float64]
LIDS = ("eyeBlinkLeft", "eyeHappyL", "eyeClosedFlatL")


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    return mesh


def positions(obj: bpy.types.Object, key: str | None = None) -> Floats:
    mesh = mesh_of(obj)
    co = np.zeros(len(mesh.vertices) * 3)
    if key is None:
        mesh.vertices.foreach_get("co", co)
    else:
        keys = mesh.shape_keys
        assert keys is not None
        keys.key_blocks[key].data.foreach_get("co", co)
    return co.reshape(-1, 3)


def lines_of(obj: bpy.types.Object) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], Floats]:
    """The points of the drawn lines, the skin's vertices each hangs on and its share in each."""
    mesh = mesh_of(obj)
    found: list[Floats] = []
    for name in (_hung.ROOTS, _hung.SHARES):
        values = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
        cast(bpy.types.FloatVectorAttribute, mesh.attributes[name]).data.foreach_get("vector", values)
        found.append(values.reshape(-1, 3).astype(np.float64))
    points = np.flatnonzero(found[1].sum(axis=1) > 0.5)
    return points, np.rint(found[0][points]).astype(np.int64), found[1][points]


def opening(obj: bpy.types.Object, side: str) -> npt.NDArray[np.int64]:
    """The vertices of the eye's open border."""
    mesh = mesh_of(obj)
    group = obj.vertex_groups[f"eye_ring_{side}"].index
    inside = {v.index for v in mesh.vertices if any(g.group == group and g.weight > 0.99 for g in v.groups)}
    uses = Counter(key for face in mesh.polygons for key in face.edge_keys)
    rim = sorted({v for key, count in uses.items() if count == 1 and set(key) <= inside for v in key})
    return np.array(rim, dtype=np.int64)


def _nearest(co: Floats, point: Floats) -> tuple[int, float]:
    """The one of ``co`` nearest ``point``, and how far it is."""
    away: Floats = np.linalg.norm(co - point, axis=1)
    k = int(away.argmin())
    return k, away[k].item()


def farthest_twin(co: Floats) -> float:
    """How far the point worst off is from the nearest mirror image of another."""
    return max(_nearest(co, point)[1] for point in co * (-1.0, 1.0, 1.0))


def tall(co: Floats) -> float:
    return co[:, 2].max().item() - co[:, 2].min().item()


def gap(obj: bpy.types.Object, values: dict[str, float], side: str = "L") -> float:
    """The widest gap between the lids with shape keys at ``values``, as a share of the open eye's height."""
    rest = positions(obj, "Basis")
    at = rest + sum((value * (positions(obj, key) - rest) for key, value in values.items()), np.zeros_like(rest))
    rim = opening(obj, side)
    upper = rim[rest[rim, 2] > rest[rim, 2].mean()]
    lower = np.setdiff1d(rim, upper)
    x = np.linspace(float(rest[rim, 0].min()), float(rest[rim, 0].max()), 9)[1:-1]

    def height(verts: npt.NDArray[np.int64]) -> Floats:
        order = verts[np.argsort(at[verts, 0])]
        return np.asarray(np.interp(x, at[order, 0], at[order, 2]), dtype=np.float64)

    return (height(upper) - height(lower)).max().item() / tall(rest[rim])


def clear_file() -> None:
    bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)


class AnimeHeadTest(unittest.TestCase):
    head: ClassVar[bpy.types.Object]

    @override
    @classmethod
    def setUpClass(cls) -> None:
        clear_file()
        cls.head = anime.head()

    def test_clean_quads_in_mirror_images(self) -> None:
        mesh, co = mesh_of(self.head), positions(self.head)
        self.assertEqual({len(face.vertices) for face in mesh.polygons}, {4})
        self.assertGreater(len(mesh.polygons), 1200)
        self.assertLess(len(mesh.polygons), 2500)
        uses = Counter(key for face in mesh.polygons for key in face.edge_keys)
        self.assertLessEqual(max(uses.values()), 2)
        self.assertLess(farthest_twin(co), 1e-5)
        self.assertAlmostEqual(float(co[:, 2].max()), 0.235, delta=0.002)

    def test_loops_run_round_the_eyes_and_the_mouth(self) -> None:
        found = hero.face_loops(self.head)
        self.assertGreaterEqual(min(cast(dict[str, int], found["eye_loops"]).values()), 3)
        self.assertGreaterEqual(cast(int, found["mouth_loops"]), 3)

    def test_carries_what_the_template_does(self) -> None:
        marks = cast(dict[str, int], cast(Any, self.head["agent_landmarks"]).to_dict())
        self.assertEqual(set(marks), set(LANDMARKS))
        self.assertLessEqual(set(VERTEX_GROUPS), {group.name for group in self.head.vertex_groups})
        self.assertEqual(set(parts.names(self.head).values()), {"neck", "head", "face", "ear_L", "ear_R"})
        co = positions(self.head)
        for name, vert in marks.items():
            if name.endswith("_L"):
                twin = co[marks[name[:-1] + "R"]]
                self.assertLess(float(np.abs(co[vert] * (-1.0, 1.0, 1.0) - twin).max()), 1e-5, name)

    def test_its_settings_shape_it(self) -> None:
        lean, wide_eyed = anime.head(jaw=1.0), anime.head(eye_height=1.2)
        for made in (lean, wide_eyed):
            self.addCleanup(bpy.data.objects.remove, made)
        usual, co = positions(self.head), positions(lean)
        low = np.abs(usual[:, 2] - 0.02) < 0.006
        front = low & (usual[:, 1] < -0.03)
        self.assertLess(float(np.abs(co[front, 0]).max()), float(np.abs(usual[front, 0]).max()))
        rim = opening(self.head, "L")
        self.assertGreater(tall(positions(wide_eyed)[rim]), 1.1 * tall(usual[rim]))
        with self.assertRaisesRegex(ValueError, "eye_width"):
            _ = anime.head(eye_width=3.0)


class DrawnLinesTest(unittest.TestCase):
    head: bpy.types.Object  # pyright: ignore[reportUninitializedInstanceVariable]

    @override
    def setUp(self) -> None:
        clear_file()
        self.head = anime.head()

    def test_lines_lie_on_the_skin(self) -> None:
        """Each point is near the place on the skin it hangs on: a wing or a lock of lash reaches a centimetre at most."""
        before = len(mesh_of(self.head).vertices)
        made = drawn.lines(self.head)
        points, roots, shares = lines_of(self.head)
        self.assertEqual(points.tolist(), list(range(before, len(mesh_of(self.head).vertices))))
        self.assertEqual(int(made["faces"]), len(mesh_of(self.head).polygons) - 1 - max(
            k for k, face in enumerate(mesh_of(self.head).polygons) if max(face.vertices) < before))
        co = positions(self.head)
        hung = (co[roots] * shares[:, :, None]).sum(axis=1)
        self.assertLess(float(np.linalg.norm(co[points] - hung, axis=1).max()), 0.0125)
        self.assertLess(farthest_twin(co[points]), 1e-5)

    def test_no_outline_round_the_lines(self) -> None:
        _ = toon.setup(self.head)
        made = drawn.lines(self.head)
        mesh = mesh_of(self.head)
        settings = toon.settings_of(self.head)
        assert settings is not None and settings.outline_attribute is not None
        rgba = np.zeros(len(mesh.loops) * 4, dtype=np.float32)
        colours = cast(bpy.types.FloatColorAttribute, mesh.color_attributes[settings.outline_attribute])
        colours.data.foreach_get("color", rgba)
        wide = rgba.reshape(-1, 4)[:, 3]
        slot = mesh.materials.find(cast(str, made["material"]))
        for face in mesh.polygons:
            self.assertEqual({float(wide[k]) for k in face.loop_indices}, {0.0 if face.material_index == slot else 1.0})

    def test_drawn_again_they_replace_the_old(self) -> None:
        first = drawn.lines(self.head)
        count, slots = len(mesh_of(self.head).polygons), len(self.head.material_slots)
        again = drawn.lines(self.head, brow=0.0)
        self.assertEqual(len(self.head.material_slots), slots)
        self.assertLess(cast(int, again["faces"]), cast(int, first["faces"]))
        self.assertEqual(len(mesh_of(self.head).polygons),
                         count - cast(int, first["faces"]) + cast(int, again["faces"]))

    def test_shapes_made_before_or_after_move_them_alike(self) -> None:
        other = anime.head(name="Other")
        _ = face_shapes.add_arkit_shapes(self.head)
        _ = drawn.lines(self.head)
        _ = drawn.lines(other)
        _ = face_shapes.add_arkit_shapes(other)
        for key in ("eyeBlinkLeft", "browInnerUp", "mouthSmileRight"):
            np.testing.assert_allclose(positions(self.head, key), positions(other, key), atol=2e-6, err_msg=key)
        points = lines_of(self.head)[0]
        moved = positions(self.head, "eyeBlinkLeft")[points] - positions(self.head, "Basis")[points]
        self.assertGreater(float(np.abs(moved).max()), 0.01)  # the lashes come down with the lid

    def test_refuses_a_head_without_openings(self) -> None:
        with self.assertRaisesRegex(TypeError, "obj"):
            _ = drawn.lines(cast(Any, "head"))
        bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.object
        assert cube is not None
        with self.assertRaisesRegex(ValueError, "agent_landmarks"):
            _ = drawn.lines(cube)


class AnimeHeroTest(unittest.TestCase):
    path: ClassVar[str]
    built: ClassVar[dict[str, Any]]
    obj: bpy.types.Object  # pyright: ignore[reportUninitializedInstanceVariable]

    @override
    @classmethod
    def setUpClass(cls) -> None:
        clear_file()
        cls.built = hero.base_character(style="ANIME")
        obj = bpy.data.objects[str(cls.built["mesh"])]
        _ = sliders.build(obj)
        _ = face_shapes.add_arkit_shapes(obj)
        _ = face_shapes.add_anime_shapes(obj)
        cls.path = os.path.join(tempfile.mkdtemp(prefix="agent_anime_"), "hero.blend")
        _ = bpy.ops.wm.save_as_mainfile(filepath=cls.path)

    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.open_mainfile(filepath=self.path)
        self.obj = bpy.data.objects[self.built["mesh"]]

    def test_the_whole_character(self) -> None:
        obj = self.obj
        self.assertEqual(self.built["eyes"], [eye.name for eye in eyes.of(obj)])
        self.assertEqual(len(self.built["eyes"]), 2)
        self.assertEqual(self.built["topology"], hero.topology_hash(obj))
        self.assertEqual(cast(Any, obj["agent_hero"]).to_dict(), {"topology": self.built["topology"]})
        marks = cast(dict[str, int], self.built["landmarks"])
        self.assertLessEqual(set(LANDMARKS) | set(hero.character.BODY_LANDMARKS), set(marks))
        co = positions(obj)
        self.assertAlmostEqual(float(np.ptp(co[:, 2])), 1.65, delta=1e-3)
        head = float(co[marks["crown"], 2] - co[marks["chin"], 2])
        self.assertTrue(5.3 < 1.65 / head < 6.8, 1.65 / head)
        # The loops round the eyes are on the head alone: joined, the body's stray weights are not in them.
        group = obj.vertex_groups["eye_ring_L"].index
        rings = [v.index for v in mesh_of(obj).vertices if any(g.group == group and g.weight > 0.0 for g in v.groups)]
        self.assertGreater(float(co[rings, 2].min()), float(co[marks["chin"], 2]))

    def test_redrawn_lines_keep_the_record_true(self) -> None:
        _ = drawn.lines(self.obj, brow=0.0)
        self.assertEqual(cast(Any, self.obj["agent_hero"]).to_dict(), {"topology": hero.topology_hash(self.obj)})

    def test_lids_close_at_every_size_of_eye(self) -> None:
        for lid in LIDS:
            self.assertLess(gap(self.obj, {lid: 1.0}), 0.05, lid)
            for slider in _lids.SIZING:
                for value in (-1.0, 1.0):
                    keys = {lid: 1.0, slider: value, f"{lid}+{slider}": value}
                    self.assertLess(abs(gap(self.obj, keys)), 0.06, keys)
        self.assertGreater(gap(self.obj, {"eyeBlinkLeft": 1.0, "eye_openness": 1.0}), 0.1)  # what the extra key is for

    def test_the_extra_lid_keys_follow_both(self) -> None:
        keys = mesh_of(self.obj).shape_keys
        assert keys is not None
        keys.key_blocks["eyeBlinkLeft"].value, keys.key_blocks["eye_size"].value = 0.5, 0.8
        bpy.context.view_layer.update()
        evaluated = cast(bpy.types.Mesh, self.obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
        self.assertIsNotNone(evaluated)
        self.assertAlmostEqual(keys.key_blocks["eyeBlinkLeft+eye_size"].value, 0.4, places=5)

    def test_eyes_and_lines_follow_the_sliders(self) -> None:
        rest = positions(self.obj, "Basis")
        points, roots, shares = lines_of(self.obj)
        for key in ("eye_size", "eye_spacing", "eye_tilt", "head_size", "jaw_width"):
            shift = positions(self.obj, key) - rest
            np.testing.assert_allclose(shift[points], (shift[roots] * shares[:, :, None]).sum(axis=1), atol=2e-6,
                                       err_msg=key)
        eye = eyes.of(self.obj)[0]
        rim = opening(self.obj, "L")
        for key in ("eye_size", "eye_spacing", "eye_openness", "eye_height"):
            shift = (positions(self.obj, key) - rest)[rim]
            own = positions(eye, key) - positions(eye, "Basis")
            face = positions(eye, "Basis")
            for at, move in zip(rest[rim][::5], shift[::5], strict=True):
                self.assertLess(np.abs(own[_nearest(face, at)[0]] - move).max().item(), 0.0012, key)
        keys = mesh_of(eye).shape_keys
        assert keys is not None
        self.assertNotIn("eyeBlinkLeft", keys.key_blocks)
        self.assertNotIn("jaw_width", keys.key_blocks)

    def test_refuses_what_it_does_not_know(self) -> None:
        with self.assertRaisesRegex(ValueError, "style"):
            _ = hero.base_character(style="OIL")
        with self.assertRaisesRegex(ValueError, "face"):
            _ = hero.base_character(face={"jaw": 1.0})
        with self.assertRaisesRegex(ValueError, "beard"):
            _ = hero.base_character(style="ANIME", face={"beard": 1.0})


if __name__ == "__main__":
    unittest.main()
