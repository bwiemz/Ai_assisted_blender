# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false

"""``agent.hand`` where cloth falls and figures are posed."""

import math
import unittest
from typing import Any, ClassVar, override

import bpy
import numpy as np
from agent import hand, hero
from agent.hand import _eyes
from agent.hand._work import history
from hand_cases import Case, ball, empty, places, shown
from mathutils import Vector
from mathutils.bvhtree import BVHTree


class Settle(Case):
    """Letting cloth fall."""

    def skirt(self, **options: Any) -> bpy.types.Object:
        """A cone with pleats round the middle, open below."""
        _ = self.do({"do": "revolve", "profile": [[228 + 3 * k, 110 + 5 * k] for k in range(26)], "axis": [[200, 100], [200, 300]], "sides": 144, "pleats": 9, "fold": 12, "close": False,
                     "name": "Skirt", **options}, view=self.canvas())
        return bpy.data.objects["Skirt"]

    def sheet(self, name: str = "Sheet", fine: int = 1) -> bpy.types.Object:
        """A curtain that leans back by half a right angle, 1 wide and 1.4 long."""
        down, wide = 28 * fine + 1, 20 * fine + 1
        spots = [(x, 0.7 * (1.0 - z), 1.0 - (1.0 - z)) for z in np.linspace(1.0, 0.0, down) for x in np.linspace(-0.5, 0.5, wide)]
        faces = [(wide * r + c, wide * r + wide + c, wide * r + wide + 1 + c, wide * r + 1 + c) for r in range(down - 1) for c in range(wide - 1)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(spots, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.update()
        return obj

    def lengths(self, obj: bpy.types.Object) -> Any:
        ends = np.array([edge.vertices[:] for edge in obj.data.edges])
        where = places(obj)
        return np.linalg.norm(where[ends[:, 0]] - where[ends[:, 1]], axis=1)

    def test_a_sheet_hangs_down_from_its_top_and_keeps_its_size(self) -> None:
        cloth = self.sheet()
        before, long = places(cloth), self.lengths(cloth)
        told = self.do({"do": "settle", "on": "Sheet"}, view=self.canvas())["steps"][0]
        after = places(cloth)
        np.testing.assert_allclose(after[:21], before[:21], atol=1e-5)  # its top is held
        low = after[-21:]
        self.assertLess(float(np.abs(low[:, 1]).max()), 0.12)  # it leaned back by 0.7
        self.assertAlmostEqual(float(low[:, 2].mean()), 1.0 - math.hypot(1.0, 0.7), delta=0.05)
        self.assertLess(float(np.quantile(np.abs(self.lengths(cloth) / long - 1.0), 0.95)), 0.05)
        self.assertLess(told["stretched"], 0.02)
        self.assertGreater(told["moved_px"], 50)
        _ = hand.undo()
        np.testing.assert_allclose(places(cloth), before, atol=1e-6)

    def test_the_more_it_keeps_the_less_it_falls(self) -> None:
        moved = [self.do({"do": "settle", "on": self.sheet(f"Sheet{k}").name, "keep": keep}, view=self.canvas())["steps"][0]["moved_px"] for k, keep in enumerate((0.0, 0.5, 0.9))]
        self.assertGreater(moved[0], 1.2 * moved[1])
        self.assertGreater(moved[1], 2.0 * moved[2])

    def test_the_stiffer_it_is_the_fewer_small_folds_it_gets(self) -> None:
        """A curtain swings against a row of knobs."""
        for k in range(5):
            _ = ball(f"Knob{k}", at=(0.2 * k - 0.4, 0.0, 0.2), radius=0.05)
        waves = {}
        for stiff in (0.8, 1.0):
            cloth = self.sheet(f"Sheet{stiff}", fine=3)
            before = places(cloth)
            _ = self.do({"do": "settle", "on": cloth.name, "onto": "Knob*", "stiff": stiff, "time": 1.0}, view=self.canvas())
            went = (places(cloth) - before).reshape(85, 61, 3)
            waves[stiff] = float(np.linalg.norm(went[2:] - 2.0 * went[1:-1] + went[:-2], axis=2)[20:].max())  # below where it is held
            bpy.data.objects.remove(cloth)
        self.assertLess(waves[1.0], 0.95 * waves[0.8])

    def test_wind_blows_across_the_picture_and_toward_the_viewer(self) -> None:
        view = self.canvas()
        for wind, axis, way, least in (([-0.4, 0], 0, -1, 0.05), ([0.4, 0], 0, 1, 0.05), ([0, 0, 0.4], 1, -1, 0.3), ([0, 0, -0.4], 1, 1, 0.3)):
            with self.subTest(wind=wind):
                cloth = self.sheet()
                _ = self.do({"do": "settle", "on": cloth.name, "wind": wind}, view=view)
                self.assertGreater(float(way * places(cloth)[-21:, axis].mean()), least)  # held all along its top it hardly gives sideways
                bpy.data.objects.remove(cloth)

    def test_cloth_that_was_swept_leans_with_the_wind_and_lies_on_the_leg_there(self) -> None:
        """The lower it hangs the farther it goes, its top not at all; and it goes round a leg in its way, not through it."""
        ways = {}
        for swept in ([0, 0], [90, 0], [0, -20, 40]):
            empty()
            leg = np.array((-0.25, 0.0))
            bpy.ops.mesh.primitive_cylinder_add(radius=0.12, depth=2.0, location=(leg[0], leg[1], -0.6))  # below the waist
            bpy.context.object.name = "Leg"
            cloth = self.skirt(sides=60, pleats=5)
            before = places(cloth)
            _ = self.do({"do": "settle", "on": "Skirt", "onto": "Leg", "swept": swept, "keep": 0.8, "lift": 1, "time": 0.5}, view=self.canvas())
            after = places(cloth)
            top, low = before[:, 2] > before[:, 2].max() - 0.01, before[:, 2] < before[:, 2].min() + 0.05
            np.testing.assert_allclose(after[top], before[top], atol=1e-4)
            self.assertGreater(float(np.linalg.norm(after[after[:, 2] < 0.38, :2] - leg, axis=1).min()), 0.11, swept)
            half = np.abs(before[:, 2] - 0.5 * (before[:, 2].max() + before[:, 2].min())) < 0.05
            ways[str(swept)] = [(after - before)[some].mean(axis=0) for some in (low, half)]
        still, across, nearer = ways.values()
        self.assertGreater(across[0][0] - still[0][0], 0.6, ways)  # 90 pixels are 0.9, but for where the leg holds it back
        self.assertLess(across[1][0] - still[1][0], 0.55 * (across[0][0] - still[0][0]), ways)
        self.assertLess(nearer[0][1] - still[0][1], -0.2, ways)
        self.assertGreater(nearer[0][2] - still[0][2], 0.05, ways)
        with self.assertRaisesRegex(TypeError, "swept must be .*pixels"):
            _ = self.do({"do": "settle", "on": "Skirt", "swept": 40}, view=self.canvas())

    def test_it_comes_to_lie_on_what_is_under_it(self) -> None:
        _ = ball("Body", at=(0.0, 0.0, 0.3), radius=0.55)
        _ = ball("Thigh", at=(0.0, -0.35, -0.5), radius=0.5)
        cloth = self.skirt()
        solid = [np.array((0.0, 0.0, 0.3)), np.array((0.0, -0.35, -0.5))]
        told = self.do({"do": "settle", "on": "Skirt", "onto": ["Body", "Thigh"], "lift": 2}, view=self.canvas())
        after = places(cloth)
        self.assertGreater(told["steps"][0]["moved_px"], 5)
        self.assertGreater(float(np.linalg.norm(after - solid[1], axis=1).min()), 0.49)
        self.assertEqual([note for note in told["notes"] if "inside" in note], [])

    def test_what_is_held_stays(self) -> None:
        cloth = self.sheet()
        before = places(cloth)
        half = [[x, y] for x, y in ((100, 90), (300, 90), (300, 150), (100, 150))]  # a pixel is a hundredth: down to 0.5
        _ = self.do({"do": "settle", "on": "Sheet", "held": half}, view=self.canvas())
        still = before[:, 2] > 0.52
        np.testing.assert_allclose(places(cloth)[still], before[still], atol=1e-5)
        self.assertGreater(float(np.linalg.norm(places(cloth) - before, axis=1)[-21:].min()), 0.1)
        with self.assertRaisesRegex(ValueError, "held"):
            _ = self.do({"do": "settle", "on": "Sheet", "held": [[1, 1], [9, 1], [9, 9]]}, view=self.canvas())

    def test_its_lining_and_its_trim_go_along_and_a_belt_does_not(self) -> None:
        _ = self.skirt()
        view = self.canvas()
        _ = self.do({"do": "faces", "op": "COVER", "on": "Skirt", "all": True, "by": -1, "name": "Lining"}, {"do": "trim", "path": [[200, 236]], "on": "Skirt", "width": 5, "section": "ROUND", "name": "Rim"}, view=view)
        _ = ball("Head", at=(0.0, 0.0, 1.4), radius=0.3)
        names = ("Skirt", "Lining", "Rim")
        before = [places(bpy.data.objects[name]) for name in names]
        gap = BVHTree.FromPolygons(before[0].tolist(), [face.vertices[:] for face in bpy.data.objects["Skirt"].data.polygons])
        off = [gap.find_nearest(Vector(place))[3] for place in before[2].tolist()]
        told = self.do({"do": "settle", "on": "Skirt"}, view=view)["steps"][0]
        self.assertEqual(sorted(told["with"]), ["Lining", "Rim"])
        after = [places(bpy.data.objects[name]) for name in names]
        self.assertGreater(float(np.linalg.norm(after[0] - before[0], axis=1).max()), 0.05)
        np.testing.assert_allclose(np.linalg.norm(after[0] - after[1], axis=1), np.linalg.norm(before[0] - before[1], axis=1), atol=0.02)
        gap = BVHTree.FromPolygons(after[0].tolist(), [face.vertices[:] for face in bpy.data.objects["Skirt"].data.polygons])
        np.testing.assert_allclose(np.array([gap.find_nearest(Vector(place))[3] for place in after[2].tolist()], dtype=np.float64), np.array(off, dtype=np.float64), atol=0.03)
        told = self.do({"do": "settle", "on": "Skirt", "with": []}, view=view)["steps"][0]
        self.assertEqual(told["with"], [])

    def test_what_lies_over_folds_is_not_torn_by_them(self) -> None:
        """A sash round a pleated skirt touches the crests alone: the cloth nearest to it is now one side of a fold, now the other, and these go apart."""
        _ = self.skirt(fold=24)
        view = self.canvas()
        _ = self.do({"do": "revolve", "profile": [[256 + 3 * k, 118 + 5 * k] for k in range(22)], "axis": [[200, 100], [200, 300]], "sides": 144, "close": False, "name": "Sash"}, view=view)
        sash = bpy.data.objects["Sash"]
        ends = np.array([edge.vertices[:] for edge in sash.data.edges])
        before, long = places(sash), self.lengths(sash)
        told = self.do({"do": "settle", "on": "Skirt", "with": "Sash", "keep": 0.35, "time": 0.7}, view=view)["steps"][0]
        self.assertEqual(told["with"], ["Sash"])
        went = places(sash) - before
        self.assertGreater(float(np.linalg.norm(went, axis=1).max()), 0.05)
        apart = np.linalg.norm(went[ends[:, 0]] - went[ends[:, 1]], axis=1) / long
        self.assertLess(float(np.quantile(apart, 0.99)), 0.25)

    def test_wrong_words(self) -> None:
        _ = self.sheet()
        view = self.canvas()
        for step, said in (({"on": "Sheet", "onto": "Sheet"}, "in 'on' too"), ({"on": "Sheet", "wind": 3}, "wind"), ({"on": "Sheet", "keep": 2}, "keep"), ({"on": "Nothing"}, "Nothing")):
            with self.subTest(step=step), self.assertRaisesRegex(Exception, said):
                _ = self.do({"do": "settle", **step}, view=view)


class Posed(unittest.TestCase):
    """A figure with a skeleton, made once and put back after each test."""

    figure: ClassVar[bpy.types.Object]
    body: ClassVar[bpy.types.Object]
    tall: ClassVar[float]
    view: str = ""

    @classmethod
    @override
    def setUpClass(cls) -> None:
        empty()
        _ = hero.base_character()
        cls.figure = next(obj for obj in bpy.data.objects if obj.type == 'ARMATURE')
        cls.body = max((obj for obj in bpy.data.objects if obj.type == 'MESH' and obj.find_armature() == cls.figure), key=lambda obj: len(obj.data.vertices))
        cls.tall = float(cls.body.dimensions.z)

    @override
    def setUp(self) -> None:
        history.clear()
        self.view = str(hand.look(view="front", at=(0, 0, 0.5 * self.tall), across=1.4 * self.tall, size=600)["view"])

    @override
    def tearDown(self) -> None:
        while history:
            _ = hand.undo(force=True)

    def do(self, *steps: dict[str, Any]) -> dict[str, Any]:
        return hand.do(list(steps), view=self.view, draw=False)

    def bases(self) -> Any:
        return np.array([bone.matrix_basis[:] for bone in self.figure.pose.bones]).reshape(-1, 4, 4)

    def test_every_stance_stands_and_goes_again(self) -> None:
        before = self.bases()
        for stance in hand._pose.STANCES:
            with self.subTest(stance=stance):
                told = self.do({"do": "pose", "stance": stance, "on": self.figure.name})["steps"][0]
                self.assertGreater(float(np.abs(self.bases() - before).max()), 0.05)
                self.assertTrue({"head", "hand_l", "hand_r", "foot_l", "foot_r"} <= set(told["joints"]))
                if stance not in {"LEAP", "SIT", "KNEEL"}:  # both feet near the ground, the head above everything
                    ys = {part: at[1] for part, at in told["joints"].items()}
                    self.assertEqual(min(ys, key=lambda part: ys[part]) in {"head", "hand_l", "hand_r"}, True, ys)
                    self.assertGreater(min(ys["foot_l"], ys["foot_r"]), max(ys["knee_l"], ys["knee_r"]))
                _ = hand.undo()
                np.testing.assert_allclose(self.bases(), before, atol=1e-6)

    def test_a_pose_tells_how_the_figure_stands(self) -> None:
        name = self.figure.name
        stands = self.do({"do": "pose", "stance": "POISE", "on": name})["steps"][0]["stands"]
        self.assertEqual(stands["on"], "foot_r")  # the left knee is the free one
        self.assertGreater(stands["knees"]["r"], stands["knees"]["l"] + 15)
        self.assertLess(stands["hips"] * stands["shoulders"], 0)  # they answer one another
        self.assertLess(abs(stands["head_past"]), 0.05 * 600 / 1.4)
        _ = hand.undo()
        level = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name})["steps"][0]["stands"]
        self.assertEqual([level[part] for part in ("hips", "waist", "shoulders")], [0, 0, 0])
        self.assertNotIn("on", level)  # both legs alike
        tipped = self.do({"do": "pose", "turn": {"pelvis": ["tilt", 15]}, "on": name})["steps"][0]["stands"]
        self.assertAlmostEqual(abs(tipped["hips"]), 15, delta=3)
        self.assertAlmostEqual(tipped["waist"], tipped["hips"], delta=2)  # a belt goes with the hips
        # bent back low down the belt is level again, high up it is not, whatever the hips do
        found = {}
        for bone in ("spine_01", "spine_04"):
            found[bone] = self.do({"do": "pose", "turn": {bone: ["tilt", -15]}, "on": name})["steps"][0]["stands"]
            _ = hand.undo()
            self.assertAlmostEqual(found[bone]["hips"], tipped["hips"], delta=1)
        self.assertLess(abs(found["spine_01"]["waist"]), 4)
        self.assertGreater(abs(found["spine_04"]["waist"]), 10)
        self.assertLess(max(abs(entry["shoulders"]) for entry in found.values()), 4)
        side = str(hand.look(view="right", at=(0, 0, 0.5 * self.tall), across=1.4 * self.tall, size=600)["view"])
        ends = hand.do([{"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name}], view=side, draw=False)["steps"][0]["stands"]
        self.assertFalse({"hips", "waist", "shoulders"} & set(ends))  # seen from the end of those lines
        self.assertIn("knees", ends)

    def test_a_pose_tells_a_forearm_that_looks_short(self) -> None:
        name, scale = self.figure.name, 600 / 1.4  # pixels to the figure's height
        first = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name})["steps"][0]
        hand_, elbow, shoulder = (np.array(first["joints"][part], dtype=float) for part in ("hand_l", "elbow_l", "shoulder_l"))
        out = float(np.sign(hand_[0] - shoulder[0]))
        told = {}
        for way, step in {"beside": {"to": [elbow[0] + out * 0.15 * scale, elbow[1]]}, "ahead": {"to": elbow.tolist(), "nearer": 0.15 * scale}}.items():
            down = [elbow[0], elbow[1] + 0.2 * scale, 0]
            told[way] = self.do({"do": "pose", "at": hand_.tolist(), **step, "toward": down, "on": name})["steps"][0]["stands"]["arms"]["l"]
            _ = hand.undo()
        upper = first["stands"]["arms"]["l"][0]
        self.assertAlmostEqual(upper, 1.0, delta=0.15)
        self.assertGreater(told["beside"][1], told["ahead"][1] + 0.25)  # the same forearm, seen from its side and from its end
        side = str(hand.look(view="right", at=(0, 0, 0.5 * self.tall), across=1.4 * self.tall, size=600)["view"])
        ends = hand.do([{"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name}], view=side, draw=False)["steps"][0]["stands"]["arms"]["l"]
        self.assertLess(ends[0], upper)  # an arm held out aside is shorter from there

    def test_a_pose_tells_a_knee_that_sticks_out(self) -> None:
        name, scale = self.figure.name, 600 / 1.4  # pixels to the figure's height
        joints = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name})["steps"][0]["joints"]
        foot, knee, other = (np.array(joints[part], dtype=float) for part in ("foot_l", "knee_l", "foot_r"))
        out = float(np.sign(foot[0] - other[0]))  # which way in the picture is away from the other leg
        told = {}
        for way in ("aside", "ahead"):
            to = {"aside": [knee[0] + out * 0.3 * scale, knee[1], 0.02 * scale], "ahead": [foot[0], knee[1], 0.3 * scale]}[way]
            steps = [{"do": "pose", "at": foot.tolist(), "to": [foot[0], foot[1] - 0.08 * scale], "toward": to, "on": name}]
            told[way] = self.do(*steps)["steps"][0]["stands"]
            _ = hand.undo()
        kinks = {way: out * (entry["legs"]["l"][0] - entry["legs"]["l"][1]) for way, entry in told.items()}
        self.assertGreater(kinks["aside"], 40)  # the thigh leans out and the shin comes back
        self.assertLess(abs(kinks["ahead"]), 12)  # bent as far, but to the viewer
        self.assertAlmostEqual(told["aside"]["knees"]["l"], told["ahead"]["knees"]["l"], delta=4)
        self.assertLess(max(abs(lean) for lean in told["aside"]["legs"]["r"]), 12)  # the other leg stands

    def test_a_coat_tail_does_not_bend_with_the_knee(self) -> None:
        across, down = np.meshgrid(np.linspace(0.06, 0.13, 3), np.linspace(0.52, 0.08, 23))
        spots = self.tall * np.stack([across, np.full(across.shape, 0.16), down], axis=-1).reshape(-1, 3)
        index = np.arange(across.size).reshape(across.shape)
        faces = np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], axis=-1).reshape(-1, 4)
        mesh = bpy.data.meshes.new("Tail")
        mesh.from_pydata(spots.tolist(), [], faces.tolist())
        tail = bpy.data.objects.new("Tail", mesh)
        bpy.context.collection.objects.link(tail)
        bpy.context.view_layer.update()
        try:
            _ = self.do({"do": "pose", "stance": "KNEEL", "on": self.figure.name})
            bones = self.figure.pose.bones
            bent = min(bones[f"thigh_{side}"].vector.normalized().dot(bones[f"calf_{side}"].vector.normalized()) for side in "lr")
            self.assertLess(bent, 0.5)  # a knee does
            shown_ = tail.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            rows = np.array([tuple(tail.matrix_world @ vertex.co) for vertex in shown_.vertices]).reshape(23, 3, 3).mean(axis=1)
            steps = np.diff(rows[4:], axis=0)
            steps /= np.linalg.norm(steps, axis=1, keepdims=True)
            self.assertGreater(float((steps[1:] * steps[:-1]).sum(axis=1).min()), 0.9)
            self.assertGreater(float(steps[0] @ steps[-1]), 0.75)
        finally:
            _ = hand.undo(force=True)
            bpy.data.objects.remove(tail)

    def limb(self, obj: bpy.types.Object, bones: tuple[str, str, str]) -> tuple[Any, float, float]:
        """How far out of the bend a posed limb reaches, how far its inner edge is, both from the joint, and the way out of the bend."""
        bpy.context.view_layer.update()
        ends = [np.array((self.figure.matrix_world @ self.figure.pose.bones[name].head)[:]) for name in bones]
        ways = [(end - ends[1]) / np.linalg.norm(end - ends[1]) for end in (ends[0], ends[2])]
        out = -(ways[0] + ways[1]) / np.linalg.norm(ways[0] + ways[1])
        shown_ = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        off = np.array([tuple(obj.matrix_world @ vertex.co) for vertex in shown_.vertices]) - ends[1]
        across, axis = off @ (ways[0] - ways[1]), off @ np.cross(ways[0], ways[1])
        height = (off @ out)[(np.linalg.norm(off, axis=1) < 0.07 * self.tall) & (np.abs(across) < 0.015 * self.tall) & (np.abs(axis) < 0.02 * self.tall)]
        return out, float(height.max()), float(height.min())

    def around(self, obj: bpy.types.Object, bones: tuple[str, str], share: float) -> tuple[Any, float]:
        """The vertices round a limb at a place between two joints, from its middle line, as it was built; and how wide it is there."""
        ends = [np.array((self.figure.matrix_world @ self.figure.data.bones[name].head_local)[:]) for name in bones]
        way = ends[1] - ends[0]
        off = places(obj) - ends[0]
        t = off @ way / float(way @ way)
        out = off - t[:, None] * way
        out = out[(np.abs(t - share) < 0.05) & (np.linalg.norm(out, axis=1) < 0.09 * self.tall)]
        return out, float(np.median(np.linalg.norm(out, axis=1)))

    def test_a_limb_gets_its_form(self) -> None:
        """Narrow above the elbow, wide below it and slim at the wrist, on one side or both, and nothing else moves."""
        arm, before = ("upperarm_l", "lowerarm_l", "hand_l"), places(self.body)
        at = (((arm[0], arm[1]), 0.85, 0.85), ((arm[1], arm[2]), 0.25, 1.15), ((arm[1], arm[2]), 0.85, 0.8))
        was = [self.around(self.body, bones, share)[1] for bones, share, _want in at]
        width = [[0.5, 1.0], [0.8, 0.85], [0.9, 0.85], [1.15, 1.15], [1.35, 1.15], [1.8, 0.8], [1.95, 0.8]]
        for turned in (False, True):  # a pose makes no difference to it
            with self.subTest(posed=turned):
                pose = [{"do": "pose", "turn": {"forearm_l": ["flex", 70]}, "on": self.figure.name}] if turned else []
                told = self.do(*pose, {"do": "limb", "at": "arm_l", "width": width, "on": self.body.name})["steps"][-1]
                self.assertEqual((list(told["limbs"]), told["on"]), (["arm_l"], [self.body.name]))
                for (bones, share, want), old in zip(at, was, strict=True):
                    self.assertAlmostEqual(self.around(self.body, bones, share)[1] / old, want, delta=0.04)
                moved = np.linalg.norm(places(self.body) - before, axis=1)
                self.assertLess(float(moved[before[:, 0] < 0.05 * self.tall].max()), 1e-5)
                _ = hand.undo()
                np.testing.assert_allclose(places(self.body), before, atol=1e-6)
        both = self.do({"do": "limb", "at": "arm_l", "width": width, "mirror": "X", "on": self.body.name})["steps"][0]
        self.assertEqual(sorted(both["limbs"]), ["arm_l", "arm_r"])
        self.assertLess(both["limbs"]["arm_r"][-1][1], 0.85 * both["limbs"]["arm_r"][3][1])

    def test_a_limb_swells_to_one_side(self) -> None:
        """A calf is full on its outer side, and a stocking over it goes along; a kneecap lies in front."""
        view = str(hand.look(view="front", at=(0, 0, 0.3 * self.tall), across=0.6 * self.tall, size=600)["view"])
        eye = _eyes.held(view).view
        knee, foot = (eye.project(np.array([(self.figure.matrix_world @ self.figure.pose.bones[name].head)[:]]))[0][0] for name in ("calf_l", "foot_l"))
        area = [[knee[0] - 70, knee[1]], [knee[0] + 70, knee[1]], [foot[0] + 70, foot[1] - 20], [foot[0] - 70, foot[1] - 20]]
        _ = hand.do([{"do": "faces", "op": "COVER", "on": self.body.name, "area": area, "through": True, "by": 2.0, "name": "Stocking"}], view=view, draw=False)
        stocking, bones = bpy.data.objects["Stocking"], ("calf_l", "foot_l")

        def sides(obj: bpy.types.Object, share: float) -> Any:
            out, _wide = self.around(obj, bones, share)
            return np.array([out[:, 0].max(), -out[:, 0].min(), -out[:, 1].min()])  # outer, inner, front

        old = {obj.name: sides(obj, 0.3) for obj in (self.body, stocking)}
        pixel, swells = 0.6 * self.tall / 600, [{"at": 1.3, "side": "OUT", "by": 8}]
        pole = ball("Pole", at=(0.3 * self.tall, 0.0, 0.3 * self.tall), radius=0.02)  # what stands beside the leg is not on it
        try:
            for tied in (False, True):  # it lies on the leg, whether it is tied to the bones by now or not
                pose = [{"do": "pose", "stance": "STAND", "on": self.figure.name, "wear": ["Stocking"]}] if tied else []
                told = hand.do([*pose, {"do": "limb", "at": "leg_l", "swells": swells}], view=view, draw=False)["steps"][-1]
                self.assertEqual(sorted(told["on"]), sorted([self.body.name, "Stocking"]))
                for obj in (self.body, stocking):
                    with self.subTest(on=obj.name, tied=tied):
                        grown = (sides(obj, 0.3) - old[obj.name]) / pixel
                        self.assertGreater(grown[0], 5.5)
                        self.assertLess(abs(grown[1]), 1.0)
                if not tied:
                    _ = hand.undo()
        finally:
            bpy.data.objects.remove(pole)
        knee_was = sides(self.body, 0.0)
        _ = hand.do([{"do": "limb", "at": "leg_l", "swells": [{"at": 1.0, "side": "front", "by": 6, "long": 0.12, "wide": 0.25}]}], view=view, draw=False)
        grown = (sides(self.body, 0.0) - knee_was) / pixel
        self.assertGreater(grown[2], 3.0)
        self.assertLess(float(np.abs(grown[:2]).max()), 1.0)

    def test_a_trunk_gets_its_form(self) -> None:
        """A waist, and ribs that swell to both sides or to one, in front beside the middle; arms, legs and head stay where they are."""
        before, pixel = places(self.body), 1.4 * self.tall / 600
        low, waist, high = (np.array((self.figure.matrix_world @ self.figure.data.bones[name].head_local)[:]) for name in ("pelvis", "spine_03", "neck_01"))
        was = self.around(self.body, ("pelvis", "spine_03"), 0.95)[1]
        told = self.do({"do": "limb", "at": "trunk", "width": [[0.5, 1.0], [0.85, 0.85], [1.05, 0.85], [1.4, 1.0]], "on": self.body.name})["steps"][0]
        self.assertEqual((list(told["limbs"]), told["on"]), (["trunk"], [self.body.name]))
        self.assertAlmostEqual(self.around(self.body, ("pelvis", "spine_03"), 0.95)[1] / was, 0.85, delta=0.04)
        far = (np.abs(before[:, 0]) > 0.2 * self.tall) | (before[:, 2] > high[2] + 0.04 * self.tall) | (before[:, 2] < low[2] - 0.12 * self.tall)
        self.assertLess(float(np.linalg.norm(places(self.body) - before, axis=1)[far].max()), 1e-5)
        _ = hand.undo()
        ribs = np.abs(before[:, 2] - (waist + 0.4 * (high - waist))[2]) < 0.02 * self.tall
        ribs &= np.abs(before[:, 0]) < 0.1 * self.tall
        for swell, both, front in (({"side": "OUT"}, True, False), ({"side": "LEFT"}, False, False), ({"side": "FRONT", "aside": 40, "wide": 0.25}, True, True)):
            with self.subTest(swell=swell):
                _ = self.do({"do": "limb", "at": "trunk", "swells": [{"at": 1.4, "by": 5, "wide": 0.35, **swell}], "on": self.body.name})
                moved = np.linalg.norm(places(self.body) - before, axis=1) / pixel
                _ = hand.undo()
                left, right = moved[ribs & (before[:, 0] > 0.02 * self.tall)].max(), moved[ribs & (before[:, 0] < -0.02 * self.tall)].max()
                middle = moved[ribs & (np.abs(before[:, 0]) < 0.006 * self.tall)].max()
                self.assertGreater(left, 3.5)
                self.assertLess(middle, 0.6 * left)
                if both:
                    self.assertAlmostEqual(right, left, delta=0.5)
                else:
                    self.assertLess(right, 0.1)
                most = before[ribs][moved[ribs].argmax()]
                self.assertEqual(bool(waist[1] - most[1] > abs(most[0])), front)
        for wrong, why in (({"at": "trunk", "swells": [{"at": 1, "side": "IN", "by": 3}]}, "for trunk"), ({"at": "arm_l", "swells": [{"at": 1, "side": "LEFT", "by": 3}]}, "for arm_l"),
                           ({"at": "trunk", "swells": [{"at": 1, "side": "OUT", "aside": 20, "by": 3}]}, "off FRONT or BACK")):
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                _ = self.do({"do": "limb", "on": self.body.name, **wrong})

    def test_a_limb_says_why_not(self) -> None:
        for step, error in (({"at": "arm"}, "arm_l"), ({"at": [5, 5]}, "no arm or leg is near"), ({"width": [[1.2, 1], [0.9, 1]]}, "go up"), ({"width": [0.9, 0.8]}, "pairs"),
                            ({"swells": [{"at": 1, "side": "LEFT", "by": 3}]}, "side must be"), ({"swells": [{"at": 1, "by": 3}]}, "needs"), ({"swells": [{"at": 1, "side": "IN", "by": 3, "size": 2}]}, "no 'size'")):
            with self.subTest(step=step), self.assertRaisesRegex((ValueError, TypeError), error):
                _ = self.do({"do": "limb", "at": "arm_l", "on": self.body.name, **step})
        before = places(self.body)
        told = self.do({"do": "limb", "at": "leg_r"})["steps"][0]
        self.assertEqual((told["moved_px"], told["limbs"]["leg_r"][0]), (0.0, [0.5, 1.0]))
        np.testing.assert_allclose(places(self.body), before)

    def test_a_bent_joint_gets_its_bone(self) -> None:
        name, before = self.figure.name, places(self.body)
        turns = {"forearm_l": ["flex", 80], "forearm_r": ["flex", 120], "thigh_l": ["flex", 60], "calf_l": ["flex", 85]}
        joints = self.do({"do": "pose", "turn": turns, "on": name})["steps"][0]["joints"]
        for at, bones in (("elbow_l", ("upperarm_l", "lowerarm_l", "hand_l")), ("elbow_r", ("upperarm_r", "lowerarm_r", "hand_r")), ("knee_l", ("thigh_l", "calf_l", "foot_l"))):
            for where in (at, joints[at]):
                with self.subTest(joint=at, where=where):
                    _out, was, inner = self.limb(self.body, bones)
                    told = self.do({"do": "joint", "at": where, "on": self.body.name})["steps"][0]
                    self.assertEqual((told["joint"], told["on"]), (at, [self.body.name]))
                    self.assertGreater(told["moved_px"], 1.0)
                    _out, now, crease = self.limb(self.body, bones)
                    self.assertGreater(now, was + 0.002 * self.tall)  # a point
                    if told["bent"] < 130:  # in a sharper bend the two halves lie side by side there
                        self.assertGreaterEqual(crease, inner - 0.001 * self.tall)
                    moved = np.linalg.norm(places(self.body) - before, axis=1)
                    self.assertLess(int((moved > 1e-5).sum()), 0.2 * len(moved))  # only what is near it
                    _ = hand.undo()
                    np.testing.assert_allclose(places(self.body), before, atol=1e-6)

    def test_a_joint_takes_along_what_lies_on_the_limb(self) -> None:
        """A sleeve over the elbow and a glove that ends below it stay on the arm; a mesh too coarse for a corner gets finer."""
        name = self.figure.name
        view = str(hand.look(view="front", at=(0.25 * self.tall, 0, 0.75 * self.tall), across=0.6 * self.tall, size=600)["view"])
        eye = _eyes.held(view).view
        bones = self.figure.pose.bones
        marks = eye.project(np.array([(self.figure.matrix_world @ bones[f"{part}_l"].head)[:] for part in ("upperarm", "lowerarm", "hand")]))[0]

        def piece(start: Any, end: Any, wide: float = 60.0) -> list[list[float]]:
            way = (end - start) / np.linalg.norm(end - start)
            side = wide * np.array((-way[1], way[0]))
            return [spot.tolist() for spot in (start + side, end + side, end - side, start - side)]

        shoulder, elbow, wrist = marks
        cover = {"do": "faces", "op": "COVER", "on": self.body.name, "through": True}
        _ = hand.do([{**cover, "area": piece(shoulder + 0.5 * (elbow - shoulder), wrist), "by": 1.0, "name": "Sleeve"},
                     {**cover, "area": piece(elbow + 0.4 * (wrist - elbow), wrist), "by": 2.5, "name": "Glove"},
                     {"do": "pose", "turn": {"forearm_l": ["flex", 85]}, "on": name}], view=view, draw=False)
        sleeve, glove = bpy.data.objects["Sleeve"], bpy.data.objects["Glove"]
        count = len(sleeve.data.vertices)
        _out, was, _inner = self.limb(sleeve, ("upperarm_l", "lowerarm_l", "hand_l"))
        old = places(glove)
        told = self.do({"do": "joint", "at": "elbow_l", "on": ["Sleeve", "Glove"], "point": 0.9})["steps"][0]
        self.assertEqual(told["on"], ["Sleeve", "Glove"])
        _out, now, _inner = self.limb(sleeve, ("upperarm_l", "lowerarm_l", "hand_l"))
        self.assertGreater(now, was + 0.004 * self.tall)
        self.assertGreaterEqual(len(sleeve.data.vertices), count)
        self.assertGreater(float(np.abs(places(glove) - old).max()), 1e-4)

    def test_a_joint_says_why_not(self) -> None:
        name = self.figure.name
        for step, error in (({"at": "elbow_l"}, "straight"), ({"at": "elbow"}, "elbow_l"), ({"at": [5, 5]}, "no elbow or knee is near"), ({"at": "knee_l", "point": 2}, "point")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, error):
                _ = self.do({"do": "pose", "turn": {"forearm_l": ["flex", -25]}, "on": name}, {"do": "joint", "on": self.body.name, **step})
        stone = ball("Stone", at=(0.6, 0.0, 1.0), radius=0.05)
        try:
            with self.assertRaisesRegex(ValueError, "not a mesh tied"):
                _ = self.do({"do": "pose", "turn": {"forearm_l": ["flex", 80]}, "on": name, "wear": []}, {"do": "joint", "at": "elbow_l", "on": [self.body.name, "Stone"]})
        finally:
            bpy.data.objects.remove(stone)

    def test_long_hair_hangs_down_again(self) -> None:
        """What a tilted head swings aside falls straight below it, as long as it was, and stays where it is held."""
        name, tall = self.figure.name, self.tall
        across, down = np.meshgrid(np.linspace(-0.03, 0.03, 4), np.linspace(0.93, 0.5, 40))
        spots = tall * np.stack([across, np.full(across.shape, 0.14), down], axis=-1).reshape(-1, 3)
        index = np.arange(across.size).reshape(across.shape)
        mesh = bpy.data.meshes.new("Lock")
        mesh.from_pydata(spots.tolist(), [], np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], axis=-1).reshape(-1, 4).tolist())
        lock = bpy.data.objects.new("Lock", mesh)
        bpy.context.collection.objects.link(lock)
        bpy.context.view_layer.update()

        def line() -> Any:
            """The middle of each row, as it is seen."""
            bpy.context.view_layer.update()
            shown_ = lock.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            return np.array([tuple(lock.matrix_world @ vertex.co) for vertex in shown_.vertices]).reshape(40, 4, 3).mean(axis=1)

        def long(rows: Any) -> float:
            return float(np.linalg.norm(np.diff(rows, axis=0), axis=1).sum())

        def aside(rows: Any) -> float:
            """How far from upright its lower third is, in degrees."""
            way = rows[-1] - rows[-14]
            return math.degrees(math.acos(-way[2] / np.linalg.norm(way)))

        try:
            with self.assertRaisesRegex(ValueError, "tied to no skeleton"):
                _ = self.do({"do": "hang", "on": "Lock"})
            _ = self.do({"do": "pose", "turn": {"head": ["tilt", 0.0]}, "on": name, "wear": ["Lock"]})
            self.assertEqual({lock.vertex_groups[entry.group].name for vertex in lock.data.vertices for entry in vertex.groups if entry.weight > 0.5}, {"head"})
            _ = self.do({"do": "pose", "turn": {"head": ["tilt", 25]}, "on": name})
            swung, before = line(), places(lock)
            self.assertGreater(aside(swung), 20.0)
            with self.assertRaisesRegex(ValueError, "nothing of it is below"):
                _ = self.do({"do": "hang", "on": "Lock", "at": [300, 595]})
            for keep, most in ((0.0, 2.0), (0.5, 16.0)):
                with self.subTest(keep=keep):
                    told = self.do({"do": "hang", "on": "Lock", "keep": keep})["steps"][0]
                    self.assertEqual(told["on"], ["Lock"])
                    self.assertAlmostEqual(told["swung"], 25.0, delta=2.0)
                    rows = line()
                    self.assertLess(aside(rows), most)
                    self.assertAlmostEqual(long(rows), long(swung), delta=0.01 * long(swung))
                    np.testing.assert_allclose(rows[0], swung[0], atol=1e-5)
                    _ = hand.undo()
                    np.testing.assert_allclose(places(lock), before, atol=1e-6)
        finally:
            while history:
                _ = hand.undo(force=True)
            bpy.data.objects.remove(lock)

    def test_long_hair_streams_in_a_wind(self) -> None:
        """Its ends go with the wind more than what is near the head, as long as it was, and a ribbon stays on it."""
        name, tall = self.figure.name, self.tall
        across, down = np.meshgrid(np.linspace(-0.05, 0.05, 6), np.linspace(0.93, 0.5, 40))
        index = np.arange(across.size).reshape(across.shape)
        quads = np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], axis=-1).reshape(-1, 4).tolist()
        made = []
        for what, behind in (("Lock", 0.14), ("Ribbon", 0.146)):
            mesh = bpy.data.meshes.new(what)
            mesh.from_pydata((tall * np.stack([across, np.full(across.shape, behind), down], axis=-1)).reshape(-1, 3).tolist(), [], quads)
            made.append(bpy.data.objects.new(what, mesh))
            bpy.context.collection.objects.link(made[-1])

        def rows(obj: bpy.types.Object) -> Any:
            bpy.context.view_layer.update()
            shown_ = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            return np.array([tuple(obj.matrix_world @ vertex.co) for vertex in shown_.vertices]).reshape(40, 6, 3)

        def long(line: Any) -> float:
            return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())

        both = ["Lock", "Ribbon"]
        try:
            _ = self.do({"do": "pose", "turn": {"head": ["tilt", 10]}, "on": name, "wear": both})
            swung = rows(made[0])
            _ = self.do({"do": "hang", "on": both, "keep": 0.0})
            plumb = rows(made[0]).mean(axis=1)
            _ = hand.undo()
            for wind, way in (([0.4, 0.0], 1.0), ([-0.4, -0.1], -1.0)):
                with self.subTest(wind=wind):
                    _ = self.do({"do": "hang", "on": both, "keep": 0.0, "wind": wind})
                    lock, ribbon = rows(made[0]), rows(made[1])
                    _ = hand.undo()
                    aside = way * (lock.mean(axis=1) - plumb)[:, 0] / tall  # seen from the front, x runs to the right
                    self.assertGreater(aside[-1], 0.08)
                    self.assertGreater(aside[-1], 3.0 * aside[13])
                    self.assertGreater(aside[13], 0.0)
                    was = long(swung.mean(axis=1))
                    self.assertAlmostEqual(long(lock.mean(axis=1)), was, delta=0.04 * was)
                    apart = np.linalg.norm(ribbon - lock, axis=2) / tall
                    np.testing.assert_allclose(apart, 0.006, atol=0.002)
                    np.testing.assert_allclose(lock[0], swung[0], atol=1e-5)
            for wind in ([0.4], "left", [9.0, 0.0]):
                with self.subTest(wind=wind), self.assertRaisesRegex((TypeError, ValueError), "wind"):
                    _ = self.do({"do": "hang", "on": both, "wind": wind})
        finally:
            while history:
                _ = hand.undo(force=True)
            for obj in made:
                bpy.data.objects.remove(obj)

    def test_a_hand_goes_to_the_pixel(self) -> None:
        told = self.do({"do": "pose", "stance": "STAND", "on": self.figure.name})["steps"][0]
        x, y = told["joints"]["hand_l"]
        goal = [x + 20, y - 110]
        told = self.do({"do": "pose", "at": [x, y], "to": goal, "on": self.figure.name})["steps"][0]
        np.testing.assert_allclose(told["joints"]["hand_l"], goal, atol=14)  # the skin there is, its joint is a little behind

    def test_a_hand_points_and_faces_where_it_is_told(self) -> None:
        name = self.figure.name
        joints = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name})["steps"][0]["joints"]
        bones = self.figure.pose.bones
        for side, way in (("l", 1), ("r", -1)):
            x, y = joints[f"hand_{side}"]
            goal = [x + 30 * way, y - 90]
            for fingers, palm in ([[goal[0] - 60 * way, goal[1] - 60], [goal[0], goal[1], 100]], [[goal[0], goal[1] - 100, 40], [goal[0] - 100 * way, goal[1]]]):
                with self.subTest(side=side, fingers=fingers, palm=palm):
                    told = self.do({"do": "pose", "at": [x, y], "to": goal, "toward": [goal[0] + 80 * way, goal[1] + 80], "fingers": fingers, "palm": palm, "on": name})["steps"][0]
                    there = told["joints"][f"hand_{side}"]
                    np.testing.assert_allclose(there, goal, atol=20)
                    wrist, index, middle, pinky = (np.array((self.figure.matrix_world @ bones[f"{part}_{side}"].head)[:]) for part in ("hand", "index_01", "middle_01", "pinky_01"))
                    _ = hand.undo()

                    def toward(spot: list[int], there: Any = there) -> Any:  # right, up and out of a picture from the front
                        way_ = np.array((spot[0] - there[0], -spot[2] if len(spot) > 2 else 0, there[1] - spot[1]), dtype=np.float64)
                        return way_ / np.linalg.norm(way_)

                    along = (middle - wrist) / np.linalg.norm(middle - wrist)
                    self.assertGreater(float(along @ toward(fingers)), 0.99)
                    faces = np.cross(index - pinky, along) * -way  # out of the palm
                    self.assertGreater(float(faces @ toward(palm)), 0.0)
                    level = toward(palm) - along * float(along @ toward(palm))
                    self.assertGreater(float(faces @ level) / float(np.linalg.norm(faces) * np.linalg.norm(level)), 0.95)
        with self.assertRaisesRegex(ValueError, "not on a hand"):
            _ = self.do({"do": "pose", "at": joints["knee_l"], "fingers": [10, 10], "on": name})

    def test_a_joint_is_held_through_what_covers_it(self) -> None:
        """Where a step told that a hand or a foot is, the next one can take hold of it, though a wide sleeve lies over it."""
        name = self.figure.name
        joints = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name})["steps"][0]["joints"]
        for part, way in (("hand_l", (20, -60)), ("foot_r", (-12, -20))):
            with self.subTest(part=part):
                x, y = joints[part]
                _ = self.do({"do": "add", "kind": "BOX", "at": [x, y], "size": 60, "nearer": 60, "name": "Cover"})
                goal = [x + way[0], y + way[1]]
                there = self.do({"do": "pose", "at": [x, y], "to": goal, "on": name})["steps"][0]["joints"][part]
                np.testing.assert_allclose(there, goal, atol=4)
                _ = hand.undo(2)

    def test_a_posed_thing_is_moved_where_it_is_seen(self) -> None:
        """What hangs on a raised arm lies far from where it was made; a touch to it belongs where the picture shows it."""
        x, y = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": self.figure.name})["steps"][0]["joints"]["hand_l"]
        _ = hand.undo()
        _ = self.do({"do": "add", "kind": "BOX", "at": [x, y], "size": 36, "nearer": 30, "name": "Cube"})
        cube = bpy.data.objects["Cube"]

        def seen() -> Any:
            shown_ = cube.evaluated_get(bpy.context.evaluated_depsgraph_get())
            corners = np.array([(shown_.matrix_world @ vertex.co)[:] for vertex in shown_.data.vertices])
            return hand._eyes.held(self.view).view.project(corners)[0].mean(axis=0)

        made = seen()
        _ = self.do({"do": "pose", "turn": {"upperarm_l": ["flex", 60]}, "wear": "Cube", "on": self.figure.name})
        there = seen()
        self.assertGreater(float(np.linalg.norm(there - made)), 60.0)
        _ = self.do({"do": "move", "on": "Cube", "from": there.tolist(), "to": (there + (30.0, 12.0)).tolist(), "width": 4000})
        np.testing.assert_allclose(seen() - there, (30.0, 12.0), atol=2.0)

    def test_the_other_side_of_a_posed_thing_goes_too(self) -> None:
        """A rig never lies exactly as it was built, and a figure is touched up in its pose: 'mirror' is not lost for that."""
        before = places(self.body)
        joints = self.do({"do": "pose", "turn": {"upperarm_l": ["flex", 50]}, "on": self.figure.name})["steps"][0]["joints"]
        x, y = joints["knee_l"]
        for mirror, sides in (("", 1), ("X", 2)):
            with self.subTest(mirror=mirror):
                _ = self.do({"do": "move", "on": self.body.name, "from": [x, y], "to": [x + 12, y], "width": 60, "mirror": mirror})
                moved = places(self.body) - before
                far = np.linalg.norm(moved, axis=1)
                self.assertGreater(float(far.max()), 0.01)
                most = [float(far[side].max()) for side in (before[:, 0] > 0.02, before[:, 0] < -0.02)]
                self.assertEqual(sum(value > 0.5 * max(most) for value in most), sides)
                if sides == 2:
                    left, right = moved[before[:, 0] > 0.02].sum(axis=0), moved[before[:, 0] < -0.02].sum(axis=0)
                    np.testing.assert_allclose(left * (-1.0, 1.0, 1.0), right, atol=0.05 * float(np.linalg.norm(left)))
                _ = hand.undo()
                np.testing.assert_allclose(places(self.body), before, atol=1e-6)

    def test_what_is_worn_comes_along(self) -> None:
        told = self.do({"do": "pose", "stance": "STAND", "on": self.figure.name})["steps"][0]
        _ = hand.undo()
        start = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": self.figure.name})["steps"][0]["joints"]["head"]
        _ = hand.undo()
        _ = self.do({"do": "add", "kind": "BOX", "at": [start[0], start[1] - 60], "size": 30, "name": "Hat"})
        hat = bpy.data.objects["Hat"]
        before = np.array(hat.matrix_world)[:3, 3]
        told = self.do({"do": "pose", "stance": "CAST", "wear": "Hat", "on": self.figure.name})["steps"][0]
        self.assertEqual(told["tied"], ["Hat"])
        self.assertEqual(hat.find_armature(), self.figure)
        sight = hat.evaluated_get(bpy.context.evaluated_depsgraph_get())
        corners = np.array([(sight.matrix_world @ vertex.co)[:] for vertex in sight.data.vertices])
        rest = np.array([(hat.matrix_world @ vertex.co)[:] for vertex in hat.data.vertices])
        self.assertGreater(float(np.linalg.norm(corners.mean(axis=0) - rest.mean(axis=0))), 0.02)
        # Hard: a box stays a box.
        for places_ in (corners, rest):
            places_ -= places_.mean(axis=0)
        np.testing.assert_allclose(np.linalg.norm(corners, axis=1), np.linalg.norm(rest, axis=1), rtol=0.02)
        _ = hand.undo()
        self.assertIsNone(hat.find_armature())
        np.testing.assert_allclose(np.array(hat.matrix_world)[:3, 3], before, atol=1e-6)

    def test_a_glove_stays_on_the_skin_of_a_bent_arm(self) -> None:
        """What lies on the skin bends just as it does, and swells with it: no skin comes through."""
        joints = self.do({"do": "pose", "stance": "STAND", "rest": True, "on": self.figure.name})["steps"][0]["joints"]
        _ = hand.undo()
        joints = self.do({"do": "pose", "rest": True, "on": self.figure.name})["steps"][0]["joints"]
        a, b = np.array(joints["shoulder_l"], dtype=float), np.array(joints["hand_l"], dtype=float)
        along = (b - a) / np.linalg.norm(b - a)
        aside = np.array([-along[1], along[0]]) * 45.0
        from_, to = a + 0.3 * (b - a), a + 0.9 * (b - a)
        area = [(from_ + aside).tolist(), (to + aside).tolist(), (to - aside).tolist(), (from_ - aside).tolist()]
        _ = self.do({"do": "faces", "op": "COVER", "on": self.body.name, "area": area, "through": True, "by": 0.5, "name": "Glove"})
        glove = bpy.data.objects["Glove"]
        self.assertGreater(len(glove.data.vertices), 50)
        _ = self.do({"do": "pose", "turn": {"forearm_l": ["flex", 75]}, "on": self.figure.name})
        self.assertEqual(glove.find_armature(), self.figure)
        graph = bpy.context.evaluated_depsgraph_get()
        for modifier in self.body.modifiers:  # the skin alone, without the hull that its line is drawn with
            modifier.show_viewport = modifier.type == 'ARMATURE'
        graph.update()
        skin = self.body.evaluated_get(graph)
        tree = BVHTree.FromPolygons([skin.matrix_world @ vertex.co for vertex in skin.data.vertices], [face.vertices[:] for face in skin.data.polygons])
        worn = glove.evaluated_get(graph)
        over = []
        for vertex in worn.data.vertices:
            spot = worn.matrix_world @ vertex.co
            near, normal, _index, _far = tree.find_nearest(spot)
            assert near is not None
            over.append((spot - near).dot(normal))
        for modifier in self.body.modifiers:
            modifier.show_viewport = True
        self.assertGreater(float((np.array(over) > 0.0).mean()), 0.985)

    def test_a_sheet_over_a_bent_arm(self) -> None:
        """It lies where the arm is now, and goes with it from then on; on a figure that stands as it was built it is tied with the rest."""
        name = self.figure.name

        def cover(joints: Any, sheet: str, **more: Any) -> bpy.types.Object:
            a, b = np.array(joints["elbow_l"], dtype=float), np.array(joints["hand_l"], dtype=float)
            aside = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a) * 30.0
            ends = [a + 0.3 * (b - a), a + 0.7 * (b - a)]
            area = [(ends[0] + aside).tolist(), (ends[1] + aside).tolist(), (ends[1] - aside).tolist(), (ends[0] - aside).tolist()]
            _ = self.do({"do": "faces", "op": "COVER", "on": self.body.name, "area": area, "through": True, "by": 1, "name": sheet, **more})
            return bpy.data.objects[sheet]

        def off(sheet: bpy.types.Object) -> float:
            graph = bpy.context.evaluated_depsgraph_get()
            skin, worn = self.body.evaluated_get(graph), sheet.evaluated_get(graph)
            tree = BVHTree.FromPolygons([skin.matrix_world @ vertex.co for vertex in skin.data.vertices], [face.vertices[:] for face in skin.data.polygons])
            return max(tree.find_nearest(worn.matrix_world @ vertex.co)[3] for vertex in worn.data.vertices)

        for modifier in self.body.modifiers:
            modifier.show_viewport = modifier.type == 'ARMATURE'
        joints = self.do({"do": "pose", "rest": True, "on": name})["steps"][0]["joints"]
        self.assertIsNone(cover(joints, "Early").find_armature())
        _ = hand.undo()
        joints = self.do({"do": "pose", "turn": {"forearm_l": ["flex", 80]}, "wear": [], "on": name})["steps"][0]["joints"]
        with self.assertRaisesRegex(ValueError, "one side after the other"):
            _ = cover(joints, "Both", mirror="X")
        sheet = cover(joints, "Sleeve")
        self.assertGreater(len(sheet.data.vertices), 20)
        self.assertEqual(sheet.find_armature(), self.figure)
        self.assertLess(off(sheet), 0.006 * self.tall)
        _ = self.do({"do": "pose", "turn": {"forearm_l": ["flex", -50], "upperarm_l": ["abduct", 30]}, "wear": [], "on": name})
        self.assertLess(off(sheet), 0.006 * self.tall)
        for modifier in self.body.modifiers:
            modifier.show_viewport = True

    def test_a_rim_stays_on_its_cuff(self) -> None:
        """What lies on a thing goes as that does where a limb bends: by the skin alone, the two would sink into each other."""
        scale = 600 / (1.4 * self.tall)

        def at(x: float, z: float) -> list[float]:
            return [300 + x * self.tall * scale, 300 - (z - 0.5) * self.tall * scale]

        def off() -> Any:
            graph = bpy.context.evaluated_depsgraph_get()
            rim, cuff = (bpy.data.objects[name].evaluated_get(graph) for name in ("Rim", "Cuff"))
            tree = BVHTree.FromPolygons([cuff.matrix_world @ vertex.co for vertex in cuff.data.vertices], [face.vertices[:] for face in cuff.data.polygons])
            return np.array([tree.find_nearest(rim.matrix_world @ vertex.co)[3] for vertex in rim.data.vertices])

        knee = float(self.figure.matrix_world.to_translation().z + self.figure.data.bones["calf_l"].head_local.z) / self.tall
        _ = self.do({"do": "band", "path": [at(0.0, knee), at(0.2, knee)], "width": 40, "on": self.body.name, "lift": 3, "name": "Cuff"})
        _ = self.do({"do": "band", "path": [at(0.0, knee + 0.02), at(0.2, knee + 0.02)], "width": 5, "on": "Cuff", "lift": 1, "name": "Rim"})
        before = off()
        _ = self.do({"do": "pose", "turn": {"calf_l": ["flex", 60]}, "on": self.figure.name})
        parted = np.abs(off() - before)
        self.assertLess(float(np.percentile(parted, 95)), 0.003 * self.tall)  # tied by the skin alone, 0.0064

    def test_coat_tails_hang_smoothly_with_their_lining(self) -> None:
        """What hangs behind both legs goes with each a little: no jump from one place to the next, and none between a cloth and what lines it."""
        side = str(hand.look(view="right", at=(0, 0, 0.5 * self.tall), across=1.4 * self.tall, size=600)["view"])
        scale = 600 / 1.4

        def at(y: float, z: float) -> list[float]:
            return [300 + y * scale, 300 - (z - 0.5) * scale]

        tails = {"do": "revolve", "profile": [at(0.05, 0.62), at(0.12, 0.52), at(0.20, 0.40), at(0.30, 0.22)], "axis": [at(0.0, 0.62), at(0.05, 0.2)], "sides": 160, "pleats": 12, "fold": 8,
                 "vary": 0.8, "close": False, "depth": self.body.name, "name": "Cone"}
        _ = hand.do([tails, {"do": "faces", "op": "COVER", "on": "Cone", "area": [at(0.02, 0.63), at(0.02, 0.5), at(0.12, 0.3), at(0.2, 0.2), at(0.5, 0.2), at(0.5, 0.63)], "through": True,
                             "by": 0, "name": "Tail"}, {"do": "remove", "on": "Cone"}, {"do": "faces", "op": "COVER", "on": "Tail", "all": True, "by": -1, "name": "Lining"}], view=side, draw=False)
        cloth, lining = bpy.data.objects["Tail"], bpy.data.objects["Lining"]
        rest = places(cloth)
        ends = np.array([edge.vertices[:] for edge in cloth.data.edges])
        long = np.linalg.norm(rest[ends[:, 0]] - rest[ends[:, 1]], axis=1)
        apart = np.linalg.norm(rest - places(lining), axis=1)
        _ = self.do({"do": "pose", "turn": {"thigh_l": [["flex", 35], ["abduct", 12]], "calf_l": ["flex", 60], "thigh_r": ["twist", 20]}, "on": self.figure.name})
        graph = bpy.context.evaluated_depsgraph_get()
        moved = [np.array([(sight.matrix_world @ vertex.co)[:] for vertex in sight.data.vertices]) for sight in (cloth.evaluated_get(graph), lining.evaluated_get(graph))]
        steps = moved[0] - rest
        self.assertGreater(float(np.linalg.norm(steps, axis=1).max()), 0.02 * self.tall)
        jump = np.linalg.norm(steps[ends[:, 0]] - steps[ends[:, 1]], axis=1) / np.maximum(long, 0.002 * self.tall)
        self.assertLess(float(jump.max()), 2.1)  # cut to four bones before a leg's were made one, 2.6
        self.assertLess(float(np.quantile(np.abs(np.linalg.norm(moved[0] - moved[1], axis=1) - apart), 0.99)), 0.0008 * self.tall)  # tied each by itself, 0.0016
        for obj in (cloth, lining):
            self.assertLessEqual(max(sum(entry.weight > 1e-6 for entry in vertex.groups) for vertex in obj.data.vertices), 8)

    def test_a_vest_bends_in_wide_curves(self) -> None:
        """The skin's weights have creases on the trunk, where a bone is one too many for a place: what is worn over it does not take them on."""
        def at(x: float, z: float) -> list[float]:
            return [300 + x * 600 / 1.4, 300 - (z - 0.5) * 600 / 1.4]

        _ = self.do({"do": "faces", "op": "COVER", "on": self.body.name, "area": [at(-0.075, 0.79), at(0.075, 0.79), at(0.075, 0.63), at(-0.075, 0.63)], "by": 3, "name": "Vest"})
        vest = bpy.data.objects["Vest"]
        rest, count = places(vest), len(vest.data.vertices)
        a, b = np.array([edge.vertices[:] for edge in vest.data.edges]).T
        once = np.bincount([loop.edge_index for loop in vest.data.loops], minlength=len(a)) < 2
        inner = np.abs(rest[:, 0]) < 0.055 * self.tall
        inner[np.concatenate([a[once], b[once]])] = False
        _ = self.do({"do": "pose", "turn": {"spine_02": [["flex", 14], ["twist", 12]], "spine_04": ["flex", -10], "upperarm_l": ["abduct", -50], "upperarm_r": ["abduct", -30]}, "on": self.figure.name})
        sight = vest.evaluated_get(bpy.context.evaluated_depsgraph_get())
        moved = np.array([(sight.matrix_world @ vertex.co)[:] for vertex in sight.data.vertices]) - rest
        self.assertGreater(float(np.linalg.norm(moved, axis=1).max()), 0.03 * self.tall)
        near = 1.0 / np.maximum(np.linalg.norm(rest[a] - rest[b], axis=1), 1e-4 * self.tall)
        whole = np.bincount(a, near, count) + np.bincount(b, near, count)
        around = np.column_stack([np.bincount(a, near * moved[b, k], count) + np.bincount(b, near * moved[a, k], count) for k in range(3)]) / whole[:, None]
        long = 2.0 * (np.bincount(a, minlength=count) + np.bincount(b, minlength=count)) / whole
        crease = np.linalg.norm(around - moved, axis=1) / long
        self.assertLess(float(np.quantile(crease[inner], 0.98)), 0.06)  # with the skin's own weights 0.29

    def test_a_hand_takes_hold_of_a_pole(self) -> None:
        name = self.figure.name
        joints = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name})["steps"][0]["joints"]
        x, y = joints["hand_l"]
        goal = [x + 24, y - 60]
        _ = self.do({"do": "revolve", "profile": [[goal[0] + 3.5, 60], [goal[0] + 3.5, 560]], "axis": [[goal[0], 60], [goal[0], 560]], "nearer": 70, "sides": 24, "name": "Pole"})
        pole = bpy.data.objects["Pole"]
        before, middle = places(pole), places(pole).mean(axis=0)
        told = self.do({"do": "pose", "at": [x, y], "to": goal, "holds": "Pole", "toward": [x + 60, y + 80], "on": name})
        step = told["steps"][0]
        self.assertEqual(set(step["touching"]), {"thumb", "index", "middle", "ring", "pinky"}, told["notes"])
        self.assertIsNone(pole.find_armature())  # what is held is not worn
        np.testing.assert_allclose(places(pole), before, atol=1e-6)
        bones = self.figure.pose.bones
        spots = {part: np.array((self.figure.matrix_world @ bones[f"{part}_l"].tail)[:])[:2] - middle[:2] for part in ("index_03", "middle_03", "ring_03", "thumb_03")}
        palm = np.array((self.figure.matrix_world @ bones["middle_01_l"].head)[:])[:2] - middle[:2]
        for part, spot in spots.items():
            self.assertLess(float(np.linalg.norm(spot)), 0.024 * self.tall, part)
        for part in ("index_03", "middle_03", "ring_03"):  # round it, to the other side
            self.assertLess(float(spots[part] @ palm) / float(np.linalg.norm(spots[part]) * np.linalg.norm(palm)), 0.6, part)
        ends = {finger: np.array((self.figure.matrix_world @ bones[f"{finger}_02_l"].tail)[:]) for finger in ("index", "middle", "ring", "pinky")}
        roots = {finger: np.array((self.figure.matrix_world @ bones[f"{finger}_01_l"].head)[:]) for finger in ends}
        for one, other in (("index", "middle"), ("middle", "ring"), ("ring", "pinky")):  # side by side, as in a fist
            apart = np.linalg.norm(ends[one] - ends[other]) / np.linalg.norm(roots[one] - roots[other])
            self.assertLess(float(apart), 1.3, (one, other))
        _ = hand.undo()
        for wrong, why in (({"at": [x, y], "holds": "Pole", "fingers": [10, 10]}, "holds"), ({"holds": "Pole"}, "at"), ({"at": joints["knee_l"], "holds": "Pole"}, "hand")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, why):
                _ = self.do({"do": "pose", **wrong, "on": name})

    def test_a_hand_closes_round_a_thin_staff(self) -> None:
        """Each joint of a finger bends as far as brings its own part against it: none stands off it, as when all bend alike."""
        name = self.figure.name
        joints = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": name})["steps"][0]["joints"]
        x, y = joints["hand_l"]
        goal = [x + 24, y - 60]
        _ = self.do({"do": "revolve", "profile": [[goal[0] + 2.2, 60], [goal[0] + 2.2, 560]], "axis": [[goal[0], 60], [goal[0], 560]], "nearer": 70, "sides": 24, "name": "Staff"})
        middle = places(bpy.data.objects["Staff"]).mean(axis=0)
        told = self.do({"do": "pose", "at": [x, y], "to": goal, "holds": "Staff", "toward": [x + 60, y + 80], "on": name})
        self.assertLessEqual({"index", "middle", "ring", "pinky"}, set(told["steps"][0]["touching"]))
        gaps = []
        for finger in ("index", "middle", "ring", "pinky"):
            for k in (2, 3):
                bone = self.figure.pose.bones[f"{finger}_0{k}_l"]
                spot = self.figure.matrix_world @ ((bone.head + bone.tail) / 2.0)
                gaps.append(float(np.linalg.norm(np.array(spot[:])[:2] - middle[:2])) / self.tall)
        self.assertLess(float(np.mean(gaps)), 0.0100)  # 0.0103 for fingers that bend alike in all their joints, 0.0096 so

    def test_what_is_stiff_keeps_its_shape_at_a_joint(self) -> None:
        """A cuff of metal or stiff leather does not bend with the elbow in it, whether it is made stiff as it is tied or later."""
        name = self.figure.name
        joints = self.do({"do": "pose", "rest": True, "on": name})["steps"][0]["joints"]
        _ = hand.undo()
        a, b = (np.array(joints[part], dtype=np.float64) for part in ("elbow_l", "hand_l"))
        along = (b - a) / np.linalg.norm(b - a)
        aside = np.array([-along[1], along[0]]) * 30.0
        bent = {"do": "pose", "turn": {"forearm_l": ["flex", 80]}, "on": name}

        def spans() -> Any:
            shown_ = bpy.data.objects["Cuff"].evaluated_get(bpy.context.evaluated_depsgraph_get())
            spots = np.array([(shown_.matrix_world @ vertex.co)[:] for vertex in shown_.data.vertices])[::7]
            return np.linalg.norm(spots[:, None] - spots[None], axis=2)

        for how in ("soft", "at once", "later"):
            with self.subTest(how=how):
                _ = self.do({"do": "band", "path": [(a - aside).tolist(), (a + aside).tolist()], "width": 60, "on": self.body.name, "lift": 4, "name": "Cuff"})
                before = spans()
                if how == "later":
                    _ = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "wear": "Cuff", "on": name})
                _ = self.do(bent if how == "soft" else {**bent, "stiff": "Cuff"})
                self.assertEqual(bpy.data.objects["Cuff"].find_armature(), self.figure)
                change = float(np.abs(spans() - before).max()) / self.tall
                (self.assertGreater if how == "soft" else self.assertLess)(change, 0.01 if how == "soft" else 1e-4)
                _ = hand.undo(3 if how == "later" else 2)

    def test_a_stiff_cuff_and_its_rim_are_one_piece(self) -> None:
        """Each for itself, the two would go with two bones and part; on the other arm the same things go with that one."""
        name = self.figure.name
        joints = self.do({"do": "pose", "rest": True, "on": name})["steps"][0]["joints"]
        _ = hand.undo()
        a, b = (np.array(joints[part], dtype=np.float64) for part in ("elbow_l", "hand_l"))
        along = (b - a) / np.linalg.norm(b - a)
        aside = np.array([-along[1], along[0]]) * 30.0

        def band(at: Any, what: str) -> dict[str, Any]:
            return {"do": "band", "path": [(at - aside).tolist(), (at + aside).tolist()], "width": 16, "on": self.body.name, "lift": 4, "name": what, "mirror": "X"}

        def spots(what: str) -> Any:
            shown_ = bpy.data.objects[what].evaluated_get(bpy.context.evaluated_depsgraph_get())
            return np.array([(shown_.matrix_world @ vertex.co)[:] for vertex in shown_.data.vertices])[::5]

        _ = self.do(band(a - 22.0 * along, "Upper"), band(a + 22.0 * along, "Lower"))
        left = [spots(what)[:, 0] > 0.0 for what in ("Upper", "Lower")]
        self.assertTrue(all(0 < side.sum() < len(side) for side in left))

        def apart(side: int) -> Any:
            here, there = (spots(what)[own if side else ~own] for what, own in zip(("Upper", "Lower"), left, strict=True))
            return np.linalg.norm(here[:, None] - there[None], axis=2)

        before = apart(0), apart(1)
        for stiff, parts in ((["Upper", "Lower"], True), ([["Upper", "Lower"]], False)):
            with self.subTest(stiff=stiff):
                _ = self.do({"do": "pose", "turn": {"forearm_l": ["flex", 80], "forearm_r": ["flex", 50]}, "stiff": stiff, "on": name})
                for side in (1, 0):
                    change = float(np.abs(apart(side) - before[side]).max()) / self.tall
                    (self.assertGreater if parts else self.assertLess)(change, 0.005 if parts else 1e-4)
                _ = hand.undo()

    def test_what_is_tied_forgets_the_bones_it_had(self) -> None:
        """A sheet laid over a tied glove comes with that one's weights: added to its own, it would follow both."""
        joints = self.do({"do": "pose", "turn": {"head": ["twist", 0.01]}, "on": self.figure.name})["steps"][0]["joints"]
        _ = self.do({"do": "add", "kind": "BOX", "at": joints["hand_l"], "size": 30, "nearer": 20, "name": "Cube"})
        cube = bpy.data.objects["Cube"]
        cube.vertex_groups.new(name="thigh_r").add(range(len(cube.data.vertices)), 0.75, 'REPLACE')

        def shares() -> Any:
            return [{cube.vertex_groups[entry.group].name: round(entry.weight, 3) for entry in vertex.groups if entry.weight > 0.0} for vertex in cube.data.vertices]

        before = shares()
        _ = self.do({"do": "pose", "turn": {"thigh_r": ["flex", 40]}, "wear": "Cube", "on": self.figure.name})
        for entry in shares():
            self.assertNotIn("thigh_r", entry)
            self.assertAlmostEqual(sum(entry.values()), 1.0, places=2)
        _ = hand.undo()
        self.assertEqual(shares(), before)

    def test_under_a_jaw_it_is_dark(self) -> None:
        """The map of a face's shadow is made for light from the side; with the light above, what lies under the jaw is in the shade."""
        from agent._eye import see
        _ = self.do({"do": "light", "side": 0, "height": 55})
        head = 0.9 * self.tall
        near: dict[str, Any] = {"stand": (0.0, -2.0, head - 1.3), "toward": (0.0, 0.0, head - 0.02), "lens": 160, "size": 600, "grid": False}
        lit, plain = (shown(hand.look(mode=mode, **near))[..., :3].mean(axis=-1) for mode in ("LIT", "FLAT"))
        sight = see(hand._eyes.held(str(hand.look(**near)["view"])).view)
        rows, columns = np.nonzero(sight.part >= 0)
        under = sight.at(rows, columns)[3][:, 2] < -0.68
        self.assertGreater(int(under.sum()), 500)
        shade = (lit / np.maximum(plain, 1e-3))[rows[under], columns[under]]
        self.assertLess(float((shade > 0.93).mean()), 0.02)

    def test_skin_under_clothes_is_left_out(self) -> None:
        """What a stocking covers cannot come through it; round its top, and under a skirt, the skin is there."""
        graph = bpy.context.evaluated_depsgraph_get()

        def skin(low: float, high: float) -> int:
            own = self.body.evaluated_get(graph)
            return sum(low < (own.matrix_world @ vertex.co).z < high for vertex in own.data.vertices)

        scale = 600 / (1.4 * self.tall)
        y = [300 - (z - 0.5) * self.tall * scale for z in (0.40, 0.10)]
        knee, thigh = (0.15 * self.tall, 0.35 * self.tall), (0.415 * self.tall, 0.455 * self.tall)
        before = skin(*knee), skin(*thigh)
        _ = self.do({"do": "faces", "op": "COVER", "on": self.body.name, "area": [[180, y[0]], [420, y[0]], [420, y[1]], [180, y[1]]], "through": True, "by": 1.5, "name": "Stockings"},
                    {"do": "revolve", "profile": [[300 + r * self.tall * scale, 300 - (z - 0.5) * self.tall * scale] for r, z in ((0.08, 0.6), (0.17, 0.38))],
                     "axis": [[300, 200], [300, 400]], "close": False, "name": "Skirt"})
        _ = self.do({"do": "pose", "stance": "STAND", "on": self.figure.name})
        self.assertEqual(self.body.modifiers["under clothes"].type, 'MASK')
        graph.update()
        self.assertLess(skin(*knee), 0.1 * before[0])
        self.assertGreater(skin(*thigh), 0.8 * before[1])
        _ = hand.undo()
        self.assertNotIn("under clothes", self.body.modifiers)
        self.assertNotIn("under clothes", self.body.vertex_groups)

    def test_a_short_step_does_not_lift_a_skirt(self) -> None:
        """Its hem hangs from the hips, with the trim on it, and a boot goes with its leg all the same."""
        scale = 600 / (1.4 * self.tall)

        def at(x: float, z: float) -> list[float]:
            return [300 + x * self.tall * scale, 300 - (z - 0.5) * self.tall * scale]

        def moved(name: str) -> Any:
            obj = bpy.data.objects[name]
            own = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            now = np.array([(own.matrix_world @ vertex.co)[:] for vertex in own.data.vertices])[:len(obj.data.vertices)]
            return now, now - places(obj)

        _ = self.do({"do": "revolve", "profile": [at(0.08, 0.6), at(0.17, 0.42)], "axis": [at(0, 0.6), at(0, 0.4)], "close": False, "name": "Skirt"},
                    {"do": "trim", "path": [at(0.17, 0.42)], "on": "Skirt", "width": 4, "name": "Hem"},
                    {"do": "faces", "op": "COVER", "on": self.body.name, "area": [at(-0.2, 0.2), at(0.2, 0.2), at(0.2, 0.1), at(-0.2, 0.1)], "through": True, "by": 1.5, "name": "Boots"},
                    {"do": "pose", "turn": {"thigh_l": ["flex", 25]}, "on": self.figure.name})
        rest = places(bpy.data.objects["Hem"])
        _now, went = moved("Hem")
        front = rest[:, 1] < rest[:, 1].min() + 0.05 * self.tall
        self.assertLess(float(np.abs(went[front][:, 2]).max()), 0.035 * self.tall)  # with the leg it would go up more than twice as far
        skirt, _went = moved("Skirt")
        hem, _went = moved("Hem")
        tree = BVHTree.FromPolygons([tuple(spot) for spot in skirt], [face.vertices[:] for face in bpy.data.objects["Skirt"].data.polygons])
        self.assertLess(max(tree.find_nearest(tuple(spot))[3] for spot in hem), 0.012 * self.tall)
        _now, went = moved("Boots")
        self.assertGreater(float(np.linalg.norm(went, axis=1).max()), 0.1 * self.tall)

    def test_nothing_is_left_of_a_pose_that_fails(self) -> None:
        before = self.bases()
        with self.assertRaisesRegex(ValueError, "step 2 of 2"):
            _ = self.do({"do": "pose", "stance": "CAST", "on": self.figure.name}, {"do": "remove", "on": "Nobody"})
        np.testing.assert_allclose(self.bases(), before, atol=1e-6)

    def test_hands_and_turns(self) -> None:
        before = self.bases()
        _ = self.do({"do": "pose", "hands": {"L": "FIST"}, "on": self.figure.name})
        moved = np.abs(self.bases() - before).max(axis=(1, 2)) > 0.01
        names = [bone.name for bone, yes in zip(self.figure.pose.bones, moved, strict=True) if yes]
        self.assertGreaterEqual(len(names), 12)
        told = self.do({"do": "pose", "turn": {"forearm_l": ["flex", 60]}, "on": self.figure.name})["steps"][0]
        self.assertEqual(told["figure"], self.figure.name)
        for step, words in (({"turn": {"forearm_l": ["wave", 9]}}, "motion"), ({"turn": {"wing": ["flex", 9]}}, "wing"), ({"stance": "STANT"}, "STAND"),
                            ({"hands": "CLAW"}, "hands"), ({"to": [9, 9]}, "at"), ({}, "stance")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, words):
                _ = self.do({"do": "pose", "on": self.figure.name, **step})


if __name__ == "__main__":
    import sys
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
