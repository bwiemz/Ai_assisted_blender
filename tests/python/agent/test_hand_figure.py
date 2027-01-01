# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false

"""``agent.hand``: the ready figure, what makes her someone else, how hair and skirt follow a pose, and the portrait of the guide."""

import json
import re
import unittest
from typing import Any, override
from unittest import mock

import bpy
import numpy as np
from agent import hand
from agent.hand import _dye, _ready
from agent.hand._clear import wall_of
from agent.hand._pixels import read_part
from agent.hand._pose import STANCES
from agent.hand._work import Journal, Work
from hand_cases import Case, plane
from mathutils import Vector
from mathutils.bvhtree import BVHTree

VIEW: dict[str, Any] = {"stand": (0, -6, 1.1), "toward": (0, 0, 0.95), "lens": 80, "size": (300, 480)}


def posed(name: str) -> Any:
    """Where a thing's vertices are in the world as it shows, pose and all."""
    obj = bpy.data.objects[name].evaluated_get(bpy.context.evaluated_depsgraph_get())
    out = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
    obj.data.vertices.foreach_get("co", out)
    matrix = np.array(obj.matrix_world)
    return out.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def counts() -> tuple[int, ...]:
    data = bpy.data
    return tuple(len(home) for home in (data.objects, data.meshes, data.images, data.materials, data.node_groups, data.armatures, data.collections, data.libraries))


def mean_of(piece: str) -> Any:
    """The mean colour that a piece is painted, each channel 0 to 255."""
    picture = bpy.data.images[f"{piece}_paint"]
    return read_part(picture, 0, 0, *picture.size)[..., :3].reshape(-1, 3).mean(axis=0)


class Figure(Case):
    """The figure in one step."""

    def view(self) -> str:
        return str(hand.look(**VIEW)["view"])

    def make(self, view: str | None = None, **options: Any) -> dict[str, Any]:
        told = self.do({"do": "figure", "name": "Mira", **options}, view=view or self.view())
        self.assertEqual(told["notes"], [])
        return dict(told["steps"][0])

    def test_she_stands_on_the_ground_where_asked_as_tall_as_asked(self) -> None:
        _ = plane(size=20.0)
        view = self.view()
        told = self.make(view, at=[200, 430], metres=1.5)
        self.assertEqual((told["made"], told["skeleton"], told["stance"], told["mood"]), ("Mira", "Mira_rig", "STAND", "CALM"))
        place, = hand.places_at([[200, 430]], view, on="Ground")
        assert place is not None
        np.testing.assert_allclose(told["place"], place, atol=0.002)
        boots, body = posed("Mira_BootSoles"), posed("Mira")
        self.assertAlmostEqual(float(boots[:, 2].min()), 0.0, delta=0.012)
        self.assertAlmostEqual(float(np.concatenate([body, posed("Mira_HairTop")])[:, 2].max()), 1.5, delta=0.09)  # she stands at ease
        np.testing.assert_allclose(body[:, :2].mean(axis=0), place[:2], atol=0.12)
        # She looks at the viewer, who is to the left of straight ahead of her.
        eyes = np.concatenate([posed("Mira_Eye_L"), posed("Mira_Eye_R")]).mean(axis=0)[:2] - posed("Mira_HairBack").mean(axis=0)[:2]
        to = np.array(VIEW["stand"][:2]) - np.array(place[:2])
        self.assertGreater(float(eyes @ to) / float(np.linalg.norm(eyes) * np.linalg.norm(to)), 0.93)
        for names in told["wears"].values():
            for name in names:
                self.assertIn(name, bpy.data.objects)
        # And she shows, near white and dark blue, not as grey clay.
        seen = self.seen(view, mode="FLAT", without=["Ground"])
        self.assertGreater(float((np.ptp(seen, axis=2) > 0.2).mean()), 0.02)

    def test_undo_leaves_nothing(self) -> None:
        view, before = self.view(), counts()
        for options in ({}, {"colours": "EMBER", "hair": "BOB", "skirt": "LONG", "without": ["COAT", "BELT"], "metres": 1.2}):
            _ = self.make(view, **options)
            self.assertNotEqual(counts(), before)
            self.assertEqual(hand.undo()["notes"], [])
            self.assertEqual(counts(), before)

    def test_a_second_one_shares_nothing_that_is_painted(self) -> None:
        view = self.view()
        _ = self.make(view)
        groups, first = len(bpy.data.node_groups), mean_of("Mira_Skirt")
        _ = self.make(view, name="Ada", colours="EMBER")
        self.assertEqual(len(bpy.data.node_groups), groups)
        np.testing.assert_array_equal(mean_of("Mira_Skirt"), first)
        red = mean_of("Ada_Skirt")
        self.assertGreater(red[0], red[2] + 25)
        self.assertGreater(first[2], first[0] + 10)
        self.assertEqual({obj.find_armature().name for obj in bpy.data.objects if obj.name.startswith("Ada") and obj.type == 'MESH' and obj.find_armature()}, {"Ada_rig"})

    def test_a_colour_for_a_part_changes_that_part(self) -> None:
        view = self.view()
        _ = self.make(view)
        plain = {piece: mean_of(piece) for piece in ("Mira", "Mira_Skirt", "Mira_HairBack", "Mira_Eye_L")}
        _ = hand.undo()
        _ = self.make(view, colours={"hair": "#2e2a30", "tips": "#2e2a30"})
        self.assertLess(mean_of("Mira_HairBack").mean(), plain["Mira_HairBack"].mean() - 60)
        np.testing.assert_allclose(mean_of("Mira_Skirt"), plain["Mira_Skirt"], atol=1.0)
        np.testing.assert_allclose(mean_of("Mira_Eye_L"), plain["Mira_Eye_L"], atol=1.0)
        _ = hand.undo()
        # A colour that is seen: the pixel of something in the picture.
        bpy.ops.mesh.primitive_cube_add(size=0.5, location=(1.0, 0, 1))
        bpy.context.object.name = "Red"
        self.do({"do": "paint", "on": "Red", "all": True, "colour": "#c02020"}, view=view)
        spot = hand.pixels_at([(1.0, -0.25, 1.0)], view)[0]
        assert spot is not None
        _ = self.make(view, colours={"palette": "FROST", "main": {"at": [round(entry) for entry in spot]}})
        skirt = mean_of("Mira_Skirt")
        self.assertGreater(skirt[0], skirt[2] + 25)

    def test_one_garment_has_a_colour_of_its_own(self) -> None:
        view = self.view()
        plain, own = self.make(view, colours="EMBER"), self.make(view, name="Nell", colours={"palette": "EMBER", "gloves": "#4a1018", "BOOTS": "#2a2026", "STOCKINGS": "#e8d8c8"})
        self.assertEqual(len(plain["wears"]), len(own["wears"]))
        for piece, colour, others in (("Gloves", (0x4a, 0x10, 0x18), False), ("GloveArms", (0x4a, 0x10, 0x18), False), ("Boots", (0x2a, 0x20, 0x26), True)):
            was, now = mean_of(f"Mira_{piece}"), mean_of(f"Nell_{piece}")
            self.assertGreater(was.mean(), 150, piece)
            np.testing.assert_allclose(now, colour, atol=45 if others else 14, err_msg=piece)
        self.assertGreater(mean_of("Nell_Stockings").mean(), mean_of("Mira_Stockings").mean() + 60)
        for same in ("Skirt", "Jacket", "BootTrim"):  # the metal on the boots is still metal
            np.testing.assert_allclose(mean_of(f"Nell_{same}"), mean_of(f"Mira_{same}"), atol=1.0, err_msg=same)
        # White light on dark cloth is no sheen but a spot.
        masks = [read_part(bpy.data.images[f"{name}_Gloves_masks"], 0, 0, *bpy.data.images[f"{name}_Gloves_masks"].size)[..., 0].max() for name in ("Mira", "Nell")]
        self.assertLess(masks[1], 0.3 * masks[0])

    def test_hair_runs_into_its_tips_without_a_step(self) -> None:
        root, tips = (np.array([int(colour[k:k + 2], 16) for k in (1, 3, 5)], dtype=np.float64) for colour in (_ready._HAIR, _ready._TIPS))
        strands = np.rint(root + (tips - root) * np.linspace(0, 1, 25)[:, None]).astype(np.uint8)[None]
        for hair, end in (("#d9502e", "#ffc062"), ("#1f2a30", "#e04a7a"), ("#f0d890", "#8a4a30")):
            told = _ready._colours({"hair": hair, "tips": end})
            new = _dye.dyed(strands, _ready._wanted({"set": "HAIR", "kind": "HAIR"}, "HairBack", told))[0].astype(float)
            np.testing.assert_allclose(new[0], told["hair"] * 255, atol=26)
            np.testing.assert_allclose(new[-1], told["tips"] * 255, atol=26)
            steps = np.linalg.norm(np.diff(new, axis=0), axis=1)
            self.assertLess(steps.max(), 0.16 * steps.sum(), hair)  # of 24 steps none is a leap
            self.assertLess(steps.sum(), 1.4 * float(np.linalg.norm(new[-1] - new[0])), hair)  # and it goes by no third colour

    def test_gloves_close_at_the_wrist(self) -> None:
        told = self.make(stance="REST")
        bones = bpy.data.objects[told["skeleton"]].data.bones
        for side in ("l", "r"):
            wrist, elbow = (np.array(bones[f"{bone}_{side}"].head_local) for bone in ("hand", "lowerarm"))
            along = (wrist - elbow) / np.linalg.norm(wrist - elbow)
            reach = {}
            for piece in ("Gloves", "GloveArms"):
                at = posed(f"Mira_{piece}") - np.array(bpy.data.objects[told["skeleton"]].location) - wrist
                far = at @ along
                near = np.linalg.norm(at - far[:, None] * along, axis=1) < 0.08
                reach[piece] = far[near & (far > -0.25)]
            # The hand's part goes well up into the sleeve's, so that no skin shows when the hand bends.
            self.assertLess(reach["Gloves"].min(), reach["GloveArms"].max() - 0.06)

    def test_skin_takes_its_colour_and_keeps_its_blush(self) -> None:
        colours = np.array([[0xfd, 0xee, 0xe7], [0xf8, 0xc4, 0xb8], [60, 50, 50]], dtype=np.uint8)[None]
        brown = np.array([0xc9, 0x8e, 0x6a]) / 255.0
        skin, blush, line = _dye.dyed(colours, [_dye.Family(_ready._SKIN, brown, beside=True)])[0].astype(int)
        np.testing.assert_allclose(skin, [0xc9, 0x8e, 0x6a], atol=20)
        self.assertGreater(blush[0] - blush[1], skin[0] - skin[1])  # redder than the skin round it
        self.assertLess(blush[0] - blush[1], 130)  # and no paint
        self.assertLess(line.max(), 90)
        self.assertLess(np.ptp(line), 45)  # a dark line stays one

    def test_hair_and_skirt_are_as_long_as_asked(self) -> None:
        view = self.view()
        ends: dict[str, float] = {}
        for cut in _ready.HAIRCUTS:
            _ = self.make(view, hair=cut, stance="REST")
            ends[cut] = float(posed("Mira_HairBack")[:, 2].min())
            _ = hand.undo()
        self.assertLess(ends["LONG"], ends["SHOULDER"] - 0.3)
        self.assertLess(ends["SHOULDER"], ends["BOB"] - 0.05)
        hems: dict[str, float] = {}
        for length in _ready.SKIRTS:
            _ = self.make(view, skirt=length, stance="REST")
            hems[length] = float(posed("Mira_Petticoat")[:, 2].min())
            self.assertGreater(hems[length], 0.03)  # clear of the ground
            _ = hand.undo()
        self.assertGreater(hems["SHORT"], hems["KNEE"] + 0.15)
        self.assertGreater(hems["KNEE"], hems["LONG"] + 0.2)

    def test_each_mood_is_another_face(self) -> None:
        view = self.view()
        faces = {}
        for mood in _ready.MOODS:
            _ = self.make(view, mood=mood, stance="REST")
            picture = bpy.data.images["Mira_paint"]
            faces[mood] = read_part(picture, 0, 0, *picture.size)[..., :3].copy()
            self.assertEqual([image.name for image in bpy.data.images if "mood" in image.name], [])
            _ = hand.undo()
        for k, one in enumerate(_ready.MOODS):
            for other in _ready.MOODS[k + 1:]:
                self.assertGreater(int((np.abs(faces[one].astype(int) - faces[other]).max(axis=2) > 24).sum()), 300, (one, other))

    def test_what_is_left_off_is_not_there(self) -> None:
        told = self.make(without=list(_ready.SETS))
        self.assertEqual(set(told["wears"]) & set(_ready.SETS), set())
        for name in ("Mira_Coat", "Mira_Petticoat", "Mira_HairBow", "Mira_Belt"):
            self.assertNotIn(name, bpy.data.objects)
        self.assertIn("Mira_Skirt", bpy.data.objects)

    def test_what_it_cannot_be(self) -> None:
        view, before = self.view(), counts()
        for options, why in (({"colours": "BLUE"}, "NIGHT"), ({"colours": {"hat": "#ffffff"}}, "hair"), ({"colours": {"hair": "blond"}}, "#rrggbb|colour"),
                             ({"hair": "#ff0000"}, "LONG"), ({"skirt": "MINI"}, "KNEE"), ({"mood": "HAPPY"}, "SMILE"), ({"stance": "DANCE"}, "GREET"),
                             ({"without": ["SHOES"]}, "HAIRPIN"), ({"metres": 0}, "metres"), ({"at": [10, 10]}, "stand on"), ({"name": ""}, "name")):
            with self.subTest(options=options):
                with self.assertRaisesRegex((ValueError, TypeError), why):
                    _ = self.do({"do": "figure", **options}, view=view)
                self.assertEqual(counts(), before)
        _ = self.make(view, stance="REST")
        with self.assertRaisesRegex(ValueError, "free"):
            _ = self.make(view)

    def test_a_file_that_was_not_fetched_says_how(self) -> None:
        with mock.patch.object(_ready, "DATA", _ready.DATA.with_name("LICENSES.md")), \
                mock.patch.object(_ready, "_LFS_POINTER", _ready.DATA.with_name("LICENSES.md").read_bytes()[:16]), self.assertRaisesRegex((ValueError, OSError, RuntimeError), "git lfs"):
            _ = self.make()


class Follows(Case):
    """Hair and skirt in every pose of her."""

    at: str = ""

    @override
    def setUp(self) -> None:
        super().setUp()
        self.at = str(hand.look(**VIEW)["view"])

    def inside(self) -> float:
        """How much of the skirt below the hips is within the legs, a share of its vertices."""
        work = Work(hand._eyes.held(self.at), Journal(self.at))
        wall = wall_of(work, [bpy.data.objects[name] for name in ("Mira", "Mira_Stockings")], below=True)
        skirt = posed("Mira_Skirt")
        rig = bpy.data.objects["Mira_rig"]
        skirt = skirt[skirt[:, 2] < min((rig.matrix_world @ rig.pose.bones[name].head).z for name in ("thigh_l", "thigh_r")) - 0.06]
        near = wall.surface.nearest(skirt)
        corners, shares = wall.surface.weights(near)
        on = np.einsum("nk,nkd->nd", shares, wall.surface.positions[corners])
        return float((np.einsum("nd,nd->n", skirt - on, wall.surface.normals(near.triangle)) < -0.002).mean())

    def test_the_skirt_goes_round_the_legs(self) -> None:
        _ = self.do({"do": "figure", "name": "Mira", "skirt": "KNEE"}, view=self.at)
        for stance in ("READY", "WALK", "GREET", "PONDER"):
            with self.subTest(stance=stance):
                told = self.do({"do": "pose", "on": "Mira", "stance": stance}, view=self.at)
                self.assertEqual(told["notes"], [])
                self.assertLess(self.inside(), 0.004)
                with mock.patch.object(_ready, "clear"):  # and would be in them, were it let hang as it is bound
                    _ = self.do({"do": "pose", "on": "Mira", "stance": stance}, view=self.at)
                    self.assertGreater(self.inside(), 0.006)
        told = self.do({"do": "pose", "on": "Mira", "stance": "LEAP"}, view=self.at)
        self.assertRegex(" ".join(told["notes"]), "too far for the cloth")

    def test_the_petticoat_stays_under_the_petals(self) -> None:
        """Its pleats came out through them when the hips tilt, there where one sees it: at their lower edge."""
        for stance in ("STAND", "POISE", "GREET", "WALK", "CAST", "READY"):
            with self.subTest(stance=stance):
                _ = self.do({"do": "figure", "name": "Mira", "stance": stance}, view=self.at)
                under, over = posed("Mira_Petticoat"), posed("Mira_SkirtUnder")
                mesh = bpy.data.objects["Mira_SkirtUnder"].data
                sheet = BVHTree.FromPolygons(over.tolist(), [tuple(face.vertices) for face in mesh.polygons])
                low = under[under[:, 2] < over[:, 2].min() + 0.13]
                away = (low - over.mean(axis=0)) * (1.0, 1.0, 0.0)
                away /= np.linalg.norm(away, axis=1)[:, None]
                hits = [sheet.ray_cast(Vector(place - 0.05 * way), Vector(way), 0.1)[3] for place, way in zip(low, away, strict=True)]
                gaps = np.array([hit - 0.05 for hit in hits if hit is not None])
                self.assertGreater(len(gaps), 500)
                self.assertGreater(float(gaps.min()), 0.0)
                _ = hand.undo()

    def test_the_hair_hangs(self) -> None:
        _ = self.do({"do": "figure", "name": "Mira", "stance": "REST"}, view=self.at)
        head = {"head": ["tilt", 25]}
        with mock.patch.object(_ready, "hang"):
            _ = self.do({"do": "pose", "on": "Mira", "turn": head}, view=self.at)
            stiff = posed("Mira_HairBack")
        _ = hand.undo()
        _ = self.do({"do": "pose", "on": "Mira", "turn": head}, view=self.at)
        hangs = posed("Mira_HairBack")
        low = stiff[:, 2] < stiff[:, 2].min() + 0.15
        middle = float(posed("Mira_Bodice")[:, 0].mean())
        self.assertLess(abs(float(hangs[low, 0].mean()) - middle), 0.5 * abs(float(stiff[low, 0].mean()) - middle))

    def test_no_pose_stays_in_the_next(self) -> None:
        pieces = ("Mira_Skirt", "Mira_Coat", "Mira_HairBack", "Mira_Ribbons")
        _ = self.do({"do": "figure", "name": "Mira", "stance": "GREET"}, view=self.at)
        first = [posed(name) for name in pieces]
        for stance in ("READY", "LEAP"):
            _ = self.do({"do": "pose", "on": "Mira", "stance": stance}, view=self.at)
        self.assertGreater(float(np.abs(posed("Mira_Skirt") - first[0]).max()), 0.05)
        _ = self.do({"do": "pose", "on": "Mira", "stance": "GREET"}, view=self.at)
        for name, was in zip(pieces, first, strict=True):
            np.testing.assert_allclose(posed(name), was, atol=1e-4, err_msg=name)
        # The same when it is undone.
        for _ in range(3):
            self.assertEqual(hand.undo()["notes"], [])
        for name, was in zip(pieces, first, strict=True):
            np.testing.assert_allclose(posed(name), was, atol=1e-4, err_msg=name)

    def test_what_is_drawn_on_her_stays(self) -> None:
        _ = self.do({"do": "figure", "name": "Mira", "stance": "GREET"}, view=self.at)
        spot = hand.pixels_at([posed("Mira_Skirt")[posed("Mira_Skirt")[:, 1].argmin()]], self.at)[0]
        assert spot is not None
        before = np.array([vertex.co[:] for vertex in bpy.data.objects["Mira_Skirt"].data.vertices])
        _ = self.do({"do": "sculpt", "on": "Mira_Skirt", "brush": "DRAW", "path": [spot, [spot[0] + 8, spot[1]]], "width": 40, "strength": 1}, view=self.at)
        drawn = np.array([vertex.co[:] for vertex in bpy.data.objects["Mira_Skirt"].data.vertices]) - before
        self.assertGreater(float(np.abs(drawn).max()), 0.002)
        _ = self.do({"do": "pose", "on": "Mira", "stance": "READY"}, {"do": "pose", "on": "Mira", "stance": "GREET"}, view=self.at)
        after = np.array([vertex.co[:] for vertex in bpy.data.objects["Mira_Skirt"].data.vertices]) - before
        most = np.abs(drawn).max(axis=1) > 0.6 * np.abs(drawn).max()
        self.assertGreater(float((after[most] * drawn[most]).sum() / (drawn[most] ** 2).sum()), 0.6)

    def test_a_distant_picture_poses_her_alike(self) -> None:
        _ = self.do({"do": "figure", "name": "Mira", "stance": "READY"}, view=self.at)
        near = posed("Mira_Skirt")
        _ = hand.undo()
        far = str(hand.look(stand=(0, -90, 6), toward=(0, 0, 1), lens=30, size=(300, 200))["view"])
        _ = self.do({"do": "figure", "name": "Mira", "stance": "READY"}, view=far)
        np.testing.assert_allclose(posed("Mira_Skirt"), near, atol=1e-5)

    def test_every_stance_can_be_asked_for(self) -> None:
        for stance in STANCES:
            with self.subTest(stance=stance):
                told = self.do({"do": "figure", "name": "Mira", "stance": stance}, view=self.at)["steps"][0]
                self.assertEqual(set(told["joints"]) >= {"head", "hand_l", "knee_r"}, True)
                self.assertTrue(np.isfinite(posed("Mira_Skirt")).all())
                _ = hand.undo()


class Portrait(Case):
    """The guide's portrait, as an agent would run it."""

    def test_the_recipe_runs_as_it_stands(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        view_of, *parts = [json.loads(block) for block in re.findall(r"```json\n(.*?)```", hand.guide("portrait"), re.DOTALL)]
        self.assertEqual(len(parts), 5)
        view = str(hand.look(**view_of)["view"])
        told: dict[str, Any] = {}
        for part in parts:
            answer = hand.do(part, view=view, draw=False)
            self.assertEqual([note for note in answer["notes"] if "LIT" not in note], [])
            told.update({step["do"]: step for step in answer["steps"]})
        shows = {entry["name"]: entry["share"] for entry in hand.look(view=view, mode="FLAT")["shows"]}
        for name, least in (("Mira_Skirt", 0.01), ("Mira_HairBack", 0.002), ("Mira_Jacket", 0.003), ("Meadow", 0.2), ("Fir", 0.001), ("Staff", 0.002),
                            ("StaffGold", 0.001), ("StaffStone", 0.0003)):
            self.assertGreater(shows.get(name, 0.0), least, (name, shows))
        # Her head is whole in the picture, before the sky, and her feet are too.
        joints = told["pose"]["joints"]
        width, height = view_of["size"]
        for part in ("head", "foot_l", "foot_r", "hand_r", "hand_l"):
            x, y = joints[part]
            self.assertTrue(0.04 * width < x < 0.96 * width and 0.06 * height < y < 0.96 * height, (part, joints[part]))
        self.assertGreaterEqual(len(told["pose"]["touching"]), 4)  # she holds the staff
        self.assertIn(told["figure"]["joints"]["hand_l"], [step["at"] for step in parts[3] if step["do"] == "pose"])  # as the text says

    def test_the_forest_can_take_the_place_of_the_hills(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        view_of, ground, *_rest = [json.loads(block) for block in re.findall(r"```json\n(.*?)```", hand.guide("portrait"), re.DOTALL)]
        forest, = [json.loads(block) for block in re.findall(r"```json forest\n(.*?)```", hand.guide("portrait"), re.DOTALL)]
        view = str(hand.look(**view_of)["view"])
        _ = hand.do(ground, view=view, draw=False)
        self.assertEqual(hand.do(forest, view=view, draw=False)["notes"], [])
        shows = {entry["name"]: entry for entry in hand.look(view=view, mode="FLAT")["shows"]}
        # The two broad trees stand beside the picture, one at each side, and reach into it; between them the sky is free for her head.
        for tree, side in (("Tree", 0), ("Tree.001", 1)):
            self.assertGreater(shows[tree]["share"], 0.05)
            left, _top, right, _bottom = shows[tree]["box"]
            self.assertTrue(right < 480 if side == 0 else left > 480, (tree, shows[tree]["box"]))


if __name__ == "__main__":
    _ = unittest.main(argv=["-"])
