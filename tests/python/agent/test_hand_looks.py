# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportArgumentType=false

"""``agent.hand`` where it says what things are made of: finishes, pictures on them, trims, hair and lines."""

import math
import unittest
from typing import Any, ClassVar

import bpy
import numpy as np
from agent import face_sdf, hand, toon
from agent.hand import _eyes, _finish
from agent.hand._work import CAST_ON, LAID_OUT
from hand_cases import SIZE, Case, ball, empty, places, plane


class Finished(Case):
    """What things are made of, and the trims on them."""

    def test_no_seam_shows_through_a_finish(self) -> None:
        """What a finish paints goes on past the edges of the pieces it is laid out in, or the old colour shines through there."""
        from agent.hand import _finish
        view = self.canvas(across=0.6)
        ring_ = [[200 + 90 * math.cos(k * math.pi / 12), 200 + 90 * math.sin(k * math.pi / 12)] for k in range(24)]
        _ = self.do({"do": "form", "outline": ring_, "thick": 60, "name": "Gem", "colour": "#40d0c8"}, {"do": "finish", "on": "Gem", "kind": "GEM"}, view=view)
        obj = bpy.data.objects["Gem"]
        settings = toon.settings_of(obj)
        assert settings is not None and isinstance(settings.base_color, str) and isinstance(settings.ilm, str)
        for name, channels in ((settings.base_color, 3), (settings.ilm, 1)):
            with self.subTest(picture=name):
                image = bpy.data.images[name]
                size = image.size[0]
                values = np.empty(size * size * image.channels, dtype=np.float32)
                image.pixels.foreach_get(values)
                values = values.reshape(size, size, -1)[..., :channels]
                covered = np.zeros((size, size), dtype=np.bool_)
                covered.ravel()[_finish._laid(obj, obj.data.uv_layers.active.name, size).texels] = True
                self.assertLess(float(covered.mean()), 0.99)
                beside = np.zeros_like(covered)
                nearest = np.full((size, size), 9.0)
                for down, right in ((-1, -1), (-1, 1), (1, -1), (1, 1), (0, 1), (0, -1), (1, 0), (-1, 0)):
                    there = np.roll(covered, (down, right), axis=(0, 1)) & ~covered
                    beside |= there
                    off = np.abs(np.roll(values, (down, right), axis=(0, 1)) - values).max(axis=2)
                    nearest[there] = np.minimum(nearest[there], off[there])
                self.assertLess(float(nearest[beside].max()), 0.12)

    def test_each_kind_has_its_own_look(self) -> None:
        from agent.hand._finish import KINDS
        view = self.canvas()
        for kind in KINDS:
            with self.subTest(kind=kind):
                _ = self.do({"do": "add", "kind": "BALL", "at": [200, 200], "size": 200, "name": kind, "colour": "#a06040"}, {"do": "finish", "on": kind, "kind": kind}, view=view)
                settings = toon.settings_of(bpy.data.objects[kind])
                assert settings is not None
                self.assertIsInstance(settings.base_color, str)
                shadow = np.array(settings.shadow_tint[:3])
                if kind == "GLOW":
                    np.testing.assert_allclose(shadow, 1.0)
                else:
                    self.assertLess(float(shadow.min()), 0.9)
                    self.assertGreater(float(np.ptp(shadow)), 0.02)  # a shade has a hue of its own
                _ = self.do({"do": "remove", "on": kind}, view=view)

    def test_metal_shines_and_cloth_does_not(self) -> None:
        view = self.canvas()
        light: dict[str, Any] = {"do": "light", "side": 20, "height": 40, "glow": 0}
        found = {}
        for kind in ("METAL", "CLOTH"):
            _ = self.do({"do": "add", "kind": "BALL", "at": [200, 200], "size": 200, "name": kind, "colour": "#a07830"}, {"do": "finish", "on": kind, "kind": kind}, light, view=view)
            found[kind] = float(np.percentile(self.seen(view)[120:280, 120:280].min(axis=-1), 99.5))
            _ = self.do({"do": "remove", "on": kind}, view=view)
        self.assertGreater(found["METAL"], found["CLOTH"] + 0.15, found)

    def test_folds_are_painted_and_a_smooth_cloth_is_not(self) -> None:
        """The light passes over pleats, so their shade is in the colours: about as dark on blue as on white, and none where they run out."""
        view = self.canvas()
        for name, colour, pleats in (("White", "#f4f0e8", 14), ("Blue", "#3a50c0", 14), ("Plain", "#f4f0e8", 0)):
            with self.subTest(name=name):
                _ = self.do({"do": "revolve", "profile": [[180, 100], [90, 300]], "axis": [[200, 60], [200, 340]], "close": False, "sides": 160, "name": name, "colour": colour,
                             **({"pleats": pleats, "fold": 22} if pleats else {})}, {"do": "finish", "on": name, "kind": "CLOTH", "corners": 1}, view=view)
                seen = self.seen(view, mode="FLAT").mean(axis=-1)
                hem, waist = seen[270:285, 130:270].mean(axis=0), seen[102:105, 190:210].mean(axis=0)
                deep = hem < 0.86 * np.percentile(hem, 90)
                if pleats:
                    self.assertGreater(int((np.diff(deep.astype(int)) == 1).sum()), 2)  # one shade in each pleat
                    self.assertTrue(0.15 < float(deep.mean()) < 0.6, deep.mean())
                    self.assertGreater(float(waist.min() / waist.max()), 0.9)
                else:
                    self.assertFalse(bool(deep.any()))
                bpy.data.objects.remove(bpy.data.objects[name])

    def test_the_shade_of_a_fold_is_a_wedge_with_a_clean_border(self) -> None:
        """It comes to a point where the fold begins and is wide at the hem, and goes from light to dark within a few pixels."""
        view = self.canvas()
        _ = self.do({"do": "revolve", "profile": [[180, 60], [90, 340]], "axis": [[200, 40], [200, 360]], "close": False, "sides": 200, "name": "Cloth", "colour": "#f4f0e8",
                     "pleats": 9, "fold": 30}, {"do": "finish", "on": "Cloth", "kind": "CLOTH", "corners": 1, "width": 0}, view=view)
        seen = self.seen(view, mode="FLAT").mean(axis=-1)
        wide, soft = {}, {}
        for row in range(100, 331, 10):
            half = round(0.8 * (20 + 90 * (row - 60) / 280))
            line = seen[row, 200 - half:200 + half]
            light = float(np.percentile(line, 90))
            deep = (light - line) / (0.24 * light)
            shades = max(int((np.diff((deep > 0.5).astype(int)) == 1).sum()), 1)
            wide[row] = float((deep > 0.5).sum()) / shades / half
            soft[row] = float(((deep > 0.2) & (deep < 0.8)).sum()) / shades
        self.assertGreater(wide[330], 0.05, wide)
        self.assertGreater(wide[330], 2.5 * wide[210], wide)
        self.assertLess(max(soft.values()), 2.5, soft)

    def test_a_line_between_what_is_flush_is_whole(self) -> None:
        """Where a trim sinks into its cloth neither is in front: the line lies all along on one of them, and does not go over pixel by pixel."""
        from agent._eye import see
        from agent.hand._picture import _edges
        for name, way in (("Cloth", 1.0), ("Trim", -1.0)):  # they meet in a groove, a little aslant in the picture
            obj = plane(name, size=1.0, cuts=20)
            for vertex in obj.data.vertices:
                off, up = vertex.co.x + 0.5, 2.0 * vertex.co.y
                vertex.co = (way * off + 0.04 * up, -1.5 * off, up)
        sight = see(hand._eyes.held(self.canvas()).view)
        covered = sight.part >= 0
        rows, columns = np.nonzero(covered)
        _part, _face, spots, normals = sight.at(rows, columns)
        lined = _edges(sight, covered, spots, normals)[130:270, 180:220]
        self.assertGreater(float(lined.any(axis=1).mean()), 0.9)
        self.assertEqual(len(np.unique(sight.part[130:270, 180:220][lined])), 1)

    def test_a_line_along_an_aslant_trim_has_no_gaps(self) -> None:
        """With each step of an aslant border the cloth is found a little nearer or farther behind the trim: the line goes on over them all."""
        from agent._eye import see
        from agent.hand._picture import _edges
        for wide, thick, off in ((8, 3, 15), (20, 4, 15), (20, 3, 30), (20, 4, 8)):
            with self.subTest(wide=wide, thick=thick, off=off):
                empty()
                _ = plane("Cloth", 4.0, 20)
                view = self.canvas(view="top")
                _ = self.do({"do": "trim", "rim": False, "path": [[200 - off, 380], [200 + off, 20]], "width": wide, "thick": thick, "on": "Cloth", "name": "Trim"},
                            view=view)
                sight = see(hand._eyes.held(self.canvas(view="top")).view)
                covered = sight.part >= 0
                rows, columns = np.nonzero(covered)
                _part, _face, spots, normals = sight.at(rows, columns)
                lined = _edges(sight, covered, spots, normals)
                trim = sight.part == next(k for k, entry in enumerate(sight.parts) if entry.owner.name == "Trim")
                first = trim.argmax(axis=1)
                self.assertTrue(all(lined[row, first[row] - 1:first[row] + 2].any() for row in range(60, 340)))

    def test_a_dark_line_on_white_is_as_wide_when_made_smaller(self) -> None:
        """Half a line is half as dark, wherever it falls between the pixels: else an aslant one is a row of steps."""
        from agent.hand._lit import halved
        for at in range(6, 10):
            picture = np.ones((4, 16, 4), dtype=np.float32)
            picture[:, at:at + 2, :3] = 0.0
            small = halved(picture)
            self.assertEqual(small.shape, (2, 8, 4))
            self.assertAlmostEqual(float((1.0 - small[0, :, 0]).sum()), 1.0, places=5)
            self.assertLess(float((1.0 - small[0, :, 0]).max()), 0.8)

    def test_locks_part_softly_within_a_head_of_hair(self) -> None:
        """Its outline is drawn whole; a lock that lies before another one of the same hair has half a line, and a trim a whole one."""
        dark = {}
        for name, kind in (("Hair", "HAIR"), ("Cloth", "CLOTH")):
            empty()
            view = self.canvas()
            _ = self.do({"do": "draw", "section": "LOCK", "path": [[200, 60], [200, 340]], "width": 160, "name": name, "colour": "#c0b0e0"},
                        {"do": "draw", "section": "LOCK", "path": [[200, 60], [200, 340]], "width": 60, "nearer": 60, "name": "Over", "colour": "#c0b0e0"},
                        {"do": "merge", "op": "JOIN", "on": name, "with": ["Over"]}, view=view)
            if kind == "CLOTH":
                del bpy.data.objects[name]["agent_hand_lock"]
            rows = []
            for width in ({"width": 0}, {"width": 0.02}):  # without a line, and with it
                _ = self.do({"do": "finish", "on": name, "kind": kind, "corners": 0, "edges": 0, **width}, view=view)
                rows.append(self.seen(view)[196:204].mean(axis=(0, 2)))
            dark[name] = [float((rows[0] - rows[1])[part].max()) for part in (slice(100, 140), slice(155, 185))]
        self.assertGreater(dark["Hair"][0], 0.8 * dark["Cloth"][0], dark)
        self.assertLess(dark["Hair"][1], 0.7 * dark["Cloth"][1], dark)
        self.assertGreater(dark["Hair"][1], 0.02, dark)

    def test_no_crumbs_of_ink(self) -> None:
        """A dot or a small ring where a fold just covers itself is no line; as short a one that parts two things is."""
        from agent.hand._picture import _crumbs
        lined = np.zeros((400, 400), dtype=bool)
        lined[50, 50:54] = lined[100, 50:54] = lined[150, 50:90] = True
        lined[200:204, 200:204] = np.eye(4, dtype=bool)
        lined[210 + np.arange(20), 300 - np.arange(20)] = True  # aslant it is one line all the same
        lined[300:306, 300:306] = True
        lined[301:305, 301:305] = False  # twenty dots, but they reach no farther than six
        apart = np.zeros_like(lined)
        apart[100, 52] = True
        gone = lined & _crumbs(lined, apart)
        self.assertEqual(sorted(set(np.nonzero(gone)[0].tolist())), [50, *range(200, 204), *range(300, 306)])
        self.assertTrue(_crumbs(lined)[100, 50:54].all())  # where nothing is said to be parted, it is one as well
        np.testing.assert_array_equal(_crumbs(np.zeros_like(lined), apart), False)

    def test_no_dots_of_ink_on_hair(self) -> None:
        """Where another lock of the hair comes through for a moment there is no dot; a bead that is worn there has its outline."""
        dark = {}
        for kind in ("HAIR", "GEM"):
            empty()
            view = self.canvas()
            _ = self.do({"do": "draw", "section": "LOCK", "path": [[200, 60], [200, 340]], "width": 160, "name": "Hair", "colour": "#c0b0e0"},
                        {"do": "draw", "section": "LOCK", "path": [[200, 198], [200, 203]], "width": 5, "nearer": 40, "name": "Bit", "colour": "#c0b0e0"}, view=view)
            if kind == "GEM":
                del bpy.data.objects["Bit"]["agent_hand_lock"]
            rows = []
            for width in ({"width": 0}, {"width": 0.02}):  # without a line, and with it
                _ = self.do({"do": "finish", "on": "Hair", "kind": "HAIR", "corners": 0, "edges": 0, **width},
                            {"do": "finish", "on": "Bit", "kind": kind, "corners": 0, "edges": 0, **width}, view=view)
                rows.append(self.seen(view)[190:212, 188:212].mean(axis=2))
            dark[kind] = float((rows[0] - rows[1]).max())
        self.assertLess(dark["HAIR"], 0.02, dark)
        self.assertGreater(dark["GEM"], 0.1, dark)

    def test_the_shade_in_a_corner_fades(self) -> None:
        """The farther a thing stands before a wall, the less it darkens it: at no distance does the shade end at once, which would be a blotch."""
        from agent._eye import see
        from agent.hand._picture import hollows
        _ = plane("Wall", size=6.0, cuts=4)
        bpy.context.object.rotation_euler.x = math.radians(90.0)
        post = plane("Post", size=1.0, cuts=4)
        post.rotation_euler.x = math.radians(90.0)
        dark = []
        for gap in np.linspace(0.02, 1.0, 50):
            post.location.y = -gap
            bpy.context.view_layer.update()
            sight = see(hand._eyes.held(self.canvas()).view)
            covered = sight.part >= 0
            dark.append(float(hollows(sight, covered, sight.at(*np.nonzero(covered))[3])[180:220, 130:149].max()))
        self.assertGreater(max(dark), 0.08)
        self.assertLess(dark[-1], 0.01)
        self.assertLess(float(-np.diff(dark).min()), 0.4 * max(dark))

    def test_no_dark_line_runs_through_a_bent_face(self) -> None:
        """A face with four corners that do not lie in a plane is drawn as two; the kink between them is not in the smooth surface that is
        seen. The kink where two walls meet is one."""
        from agent._eye import see
        from agent.hand._picture import hollows

        def dark() -> float:
            bpy.context.view_layer.update()
            sight = see(hand._eyes.held(self.canvas()).view)
            covered = sight.part >= 0
            return float(hollows(sight, covered, sight.at(*np.nonzero(covered))[3])[120:280, 120:280].max())

        sheet = plane("Sheet", size=3.0, cuts=2)
        sheet.rotation_euler.x = math.radians(90.0)
        for vertex in sheet.data.vertices:
            vertex.co.z = 0.35 * vertex.co.x * vertex.co.y
        for face in sheet.data.polygons:
            face.use_smooth = True
        self.assertLess(dark(), 0.02)
        for vertex in sheet.data.vertices:
            vertex.co.z = 0.9 * abs(vertex.co.x)
        for face in sheet.data.polygons:
            face.use_smooth = False
        self.assertGreater(dark(), 0.2)

    def test_bands_on_metal_are_not_torn_by_uneven_faces(self) -> None:
        """What turns a little more or less than its neighbours is evened out, and nothing is across a sharp edge."""
        from agent.hand._finish import _corners_of
        noise = np.random.default_rng(2)
        round_ = ball("Round")
        for vertex in round_.data.vertices:
            vertex.co *= 1.0 + 0.006 * float(noise.normal())
        round_.data.shade_smooth()
        off = []
        for calm in (0, 6):
            spots, normals = _corners_of(round_, round_.data, calm=calm)
            true = spots / np.linalg.norm(spots, axis=1)[:, None]
            belt = np.abs(true[:, 2]) < 0.8
            off.append(float(np.degrees(np.arccos(np.clip((normals * true).sum(axis=1) / np.linalg.norm(normals, axis=1), -1.0, 1.0)))[belt].mean()))
        self.assertGreater(off[0], 1.5)
        self.assertLess(off[1], 0.5 * off[0])
        bpy.ops.mesh.primitive_cube_add()
        cube: Any = bpy.context.object
        np.testing.assert_allclose(_corners_of(cube, cube.data, calm=6)[1], _corners_of(cube, cube.data)[1], atol=1e-5)

    def test_a_flat_metal_face_has_dark_and_light(self) -> None:
        """Each piece has its own run from dark to light, however far off the others of the same mesh are."""
        view = self.canvas()
        plates: list[dict[str, Any]] = [{"do": "form", "profile": "FLAT", "outline": [[x, 140], [x + 90, 140], [x + 90, 260], [x, 260]], "thick": 14, "name": name,
                                         "colour": "#d8a040"} for name, x in (("Left", 40), ("Right", 270))]
        _ = self.do(*plates, {"do": "merge", "op": "JOIN", "on": "Left", "with": ["Right"]}, {"do": "finish", "on": "Left", "kind": "METAL"}, view=view)
        seen = self.seen(view, mode="FLAT").mean(axis=-1)
        for x in (40, 270):
            face = seen[160:240, x + 20:x + 70]
            self.assertGreater(float(np.median(face[:15]) - np.median(face[-15:])), 0.12)

    def test_a_thin_metal_rim_keeps_its_colour(self) -> None:
        """The light on its two edges does not meet in its middle."""
        view = self.canvas(across=0.2)  # a rim of 4 millimetres
        _ = self.do({"do": "draw", "section": "FLAT", "path": [[60, 200], [340, 200]], "width": 9, "thick": 6, "name": "Rim", "colour": "#e0a030"},
                    {"do": "finish", "on": "Rim", "kind": "METAL"}, view=view)
        rim = self.seen(view, mode="FLAT")[198:203, 80:320]
        self.assertLess(float(np.median(rim[..., 2])), 0.65)

    def test_the_shade_of_cloth_has_one_clean_border(self) -> None:
        """Small folds do not break it up; `even` 0 leaves the light as it falls."""
        view = self.canvas()
        found: dict[str, float] = {}
        for name, options in (("Folded", {"even": 0}), ("Even", {})):
            obj = ball(name)
            rng = np.random.default_rng(1)
            for vertex in obj.data.vertices:
                vertex.co *= 1.0 + 0.012 * float(rng.random())
            _ = self.do({"do": "surface", "op": "SMOOTH", "on": name, "times": 1}, {"do": "finish", "on": name, "kind": "CLOTH", **options}, view=view)
            normals = np.empty(3 * len(obj.data.loops), dtype=np.float32)
            obj.data.corner_normals.foreach_get("vector", normals)
            verts = np.empty(len(obj.data.loops), dtype=np.int32)
            obj.data.loops.foreach_get("vertex_index", verts)
            out = places(obj)[verts]
            out /= np.linalg.norm(out, axis=1, keepdims=True)
            found[name] = float(np.degrees(np.arccos(np.clip(np.einsum("nk,nk->n", normals.reshape(-1, 3), out), -1.0, 1.0))).mean())
            _ = self.do({"do": "remove", "on": name}, view=view)
        self.assertLess(found["Even"], 0.6 * found["Folded"], found)

    def test_hair_has_strands_along_it(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "draw", "section": "LOCK", "path": [[200, 60], [200, 200], [200, 340]], "width": [90, 110, 60], "name": "Lock", "colour": "#8890d0"},
                    {"do": "finish", "on": "Lock", "kind": "HAIR", "shine": 0}, view=view)
        lock = self.seen(view, mode="FLAT")[190:280, 170:230].mean(axis=-1)
        lock = lock - lock.mean(axis=0, keepdims=True).mean() - (lock.mean(axis=1, keepdims=True) - lock.mean())
        self.assertGreater(float(np.abs(np.diff(lock, axis=1)).mean()), 2.0 * float(np.abs(np.diff(lock, axis=0)).mean()))

    def test_hair_is_drawn_with_few_long_lines(self) -> None:
        """Lines as a brush leaves them, wide apart, and not a comb's: most of a lock is one calm tone, and its side a deeper one."""
        view = self.canvas()
        _ = self.do({"do": "draw", "section": "LOCK", "path": [[200, 40], [200, 200], [200, 360]], "width": [200, 240, 200], "name": "Lock", "colour": "#8890d0"},
                    {"do": "finish", "on": "Lock", "kind": "HAIR", "shine": 0, "corners": 0.75, "ring": -1}, view=view)
        lock = self.seen(view, mode="FLAT")[150:300, 100:300].mean(axis=-1)
        middle = lock[:, 60:140]
        self.assertLess(float((np.abs(middle - np.median(middle)) > 0.05).mean()), 0.2)
        side = min(float(np.median(self.seen(view, mode="FLAT")[150:300, x:x + 10].mean(axis=-1))) for x in (90, 300))
        self.assertGreater(float(np.median(middle)), 1.08 * side)

    def test_the_light_on_hair_has_teeth(self) -> None:
        """A band with crisp points along the strands, no two alike, as it is drawn: not a soft wave."""
        _ = ball("Cap")
        view = self.canvas()
        _ = self.do({"do": "paint", "all": True, "on": "Cap", "colour": "#8890d0"},
                    {"do": "finish", "on": "Cap", "kind": "HAIR", "corners": 0, "edges": 0, "ring": 0.3}, view=view)
        seen = self.seen(view, mode="FLAT")[100:200, 150:250].mean(axis=-1)
        light = seen > np.median(seen) + 0.12
        self.assertTrue(light.any(axis=0).mean() > 0.95, light.any(axis=0).mean())
        foot = light.shape[0] - np.argmax(light[::-1], axis=0)
        self.assertGreater(float(np.abs(np.diff(foot)).mean()), 1.0)  # steep all along; a wave of the same height has 0.4

    def test_corners_leave_the_edge_of_a_faces_picture_alone(self) -> None:
        """A face's picture is laid out from the front: a shade on what turns away from there would be a streak over ear and neck."""
        obj = ball("Face", radius=1.0)
        mesh = obj.data
        layer = mesh.uv_layers.new(name="FaceSDF")
        verts = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", verts)
        layer.uv.foreach_set("vector", (0.5 + 0.45 * places(obj)[verts][:, [0, 2]]).astype(np.float32).ravel())
        obj.vertex_groups.new(name="skin").add(np.flatnonzero(places(obj)[:, 1] < 0.01).tolist(), 1.0, 'REPLACE')
        first = face_sdf.bake(obj, uv_map="FaceSDF", size=64, face_group="skin", image_name="Shadows")
        _ = toon.setup(obj, base_color=(0.9, 0.7, 0.6, 1.0), sdf=first.name, face_group="skin", uv_map="FaceSDF")
        for name, at in (("Ear", (1.12, -0.25, 0.0)), ("Nose", (0.0, -1.12, 0.0))):
            _ = ball(name, at=at, radius=0.16)
        view = self.canvas()
        _ = self.do({"do": "finish", "on": "Face", "kind": "SKIN", "corners": 1, "edges": 0}, view=view)
        settings = toon.settings_of(obj)
        assert settings is not None
        image = bpy.data.images[str(settings.base_color)]
        size = image.size[0]
        drawn = np.array(image.pixels[:]).reshape(size, size, 4)[..., :3].mean(axis=-1)

        def tone(x: float) -> float:
            across, up = round((0.5 + 0.45 * x) * size), size // 2
            return float(drawn[up - 3:up + 3, across - 3:across + 3].mean())

        self.assertGreater(tone(-0.6) - tone(0.0), 0.05)  # beside the nose
        self.assertAlmostEqual(tone(-0.985), tone(0.985), delta=0.005)  # beside the ear, and where there is none

    def test_the_shadows_of_a_face_are_of_the_form_it_has(self) -> None:
        """A face that was given another form since its shadow map was made gets a new one with ``finish``; and has the old one again after ``undo``."""
        from agent.hero.character import FACE_NORMALS_GROUP

        obj = ball("Face", radius=1.0)
        mesh = obj.data
        layer = mesh.uv_layers.new(name="FaceSDF")
        verts = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", verts)
        layer.uv.foreach_set("vector", (0.5 + 0.45 * places(obj)[verts][:, [0, 2]]).astype(np.float32).ravel())
        front = np.flatnonzero(places(obj)[:, 1] < 0.01).tolist()
        for name in ("skin", FACE_NORMALS_GROUP):
            obj.vertex_groups.new(name=name).add(front, 1.0, 'REPLACE')
        first = face_sdf.bake(obj, uv_map="FaceSDF", size=64, face_group="skin", image_name="Shadows")
        _ = toon.setup(obj, sdf=first.name, face_group="skin", uv_map="FaceSDF")

        def drawn() -> Any:
            return np.array(bpy.data.images[str(toon.settings_of(obj).sdf)].pixels[:]).reshape(64, 64, 4)[..., 0]

        was = drawn()
        view = self.canvas()
        _ = self.do({"do": "finish", "on": "Face", "kind": "SKIN"}, view=view)
        np.testing.assert_allclose(drawn(), was, atol=0.06)  # nothing was changed
        _ = hand.undo()
        for vert in obj.data.vertices:
            vert.co.y *= 0.3
        obj.data.update()
        _ = self.do({"do": "finish", "on": "Face", "kind": "SKIN"}, view=view)
        now = drawn()
        self.assertEqual(toon.settings_of(obj).uv_map, "FaceSDF")
        # The sides of a flat face turn dark and light later and sooner than those of a round one: both nearer to the middle.
        self.assertGreater(float(now[32, 8]), float(was[32, 8]) + 0.05)
        self.assertLess(float(now[32, 56]), float(was[32, 56]) - 0.05)
        _ = hand.undo()
        np.testing.assert_allclose(drawn(), was, atol=1e-4)

    def test_only_the_part_of_a_colour(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "add", "kind": "BALL", "at": [200, 200], "size": 300, "name": "Two", "colour": "#3040a0"},
                    {"do": "paint", "area": [[0, 0], [200, 0], [200, 400], [0, 400]], "colour": "#c8a040", "on": "Two", "through": True, "softness": 0.5}, view=view)
        before = self.seen(view, mode="FLAT")
        _ = self.do({"do": "finish", "on": "Two", "kind": "METAL", "part": "#c8a040", "corners": 1, "edges": 1}, view=view)
        after = self.seen(view, mode="FLAT")
        self.assertLess(float(np.abs(after - before)[100:300, 240:320].mean()), 0.01)

    def test_a_joined_mesh_is_not_changed_for_others(self) -> None:
        obj = ball()
        other = obj.copy()
        bpy.context.scene.collection.objects.link(other)
        bpy.context.view_layer.update()
        with self.assertRaisesRegex(ValueError, "shares"):
            _ = self.do({"do": "finish", "on": "Ball"}, view=self.canvas())

    def test_a_cloth_with_a_thickness_takes_paint(self) -> None:
        """What shows of it is off its own faces, on both sides."""
        lines = [[[120, 120], [200, 115], [280, 120]], [[120, 280], [200, 285], [280, 280]]]
        for side in ("front", "back"):
            with self.subTest(side=side):
                empty()
                front = self.canvas()
                _ = self.do({"do": "cloth", "lines": lines, "thick": 8, "name": "Cape", "colour": "#ffffff"}, view=front)
                view = self.canvas(view=side)
                _ = self.do({"do": "paint", "on": "Cape", "area": [[170, 170], [230, 170], [230, 230], [170, 230]], "colour": "#ff0000"}, view=view)
                seen = self.seen(view, mode="FLAT")
                self.assertGreater(float((seen[185:215, 185:215, 0] - seen[185:215, 185:215, 1]).min()), 0.5)
                self.assertLess(float((seen[140:160, 140:160, 0] - seen[140:160, 140:160, 1]).max()), 0.1)

    def test_a_cloth_falls_on_down_from_a_ledge(self) -> None:
        """It does not go back in under what it lies on, and it spans small dents."""
        _ = self.do({"do": "add", "kind": "BOX", "at": [200, 150], "metres": [2.0, 1.2, 1.0], "name": "Ledge"}, view=self.canvas())
        view = self.canvas()
        _ = self.do({"do": "cloth", "lines": [[[140, 105], [200, 105], [260, 105]], [[140, 340], [200, 340], [260, 340]]], "onto": "Ledge", "depth": "Ledge", "nearer": -40,
                     "lift": 4, "thick": 0, "name": "Cape"}, view=view)
        here = places(bpy.data.objects["Cape"])
        middle = np.abs(here[:, 0]) < 0.3
        on = here[middle & (here[:, 2] > 0.2) & (here[:, 2] < 0.7)][:, 1]
        under = here[middle & (here[:, 2] < -0.3)][:, 1]
        self.assertLess(float(on.max()), -0.6)
        self.assertLess(float(under.max()), -0.5)

    def test_brows_show_through_the_hair(self) -> None:
        """What is drawn dark on a face is seen through a lock that falls over it, and nothing else is."""
        head = ball("Head", radius=0.1)
        head.vertex_groups.new(name="face").add(list(range(len(head.data.vertices))), 1.0, 'REPLACE')
        view = self.canvas(across=0.4)
        _ = self.do({"do": "paint", "all": True, "on": "Head", "colour": "#f0d0c0"},
                    {"do": "paint", "path": [[150, 180], [250, 180]], "width": 16, "hardness": 1, "on": "Head", "colour": "#201010"},
                    {"do": "draw", "section": "LOCK", "path": [[200, 110], [200, 200], [200, 290]], "width": 50, "onto": "Head", "lift": 4, "name": "Lock", "colour": "#d0a0f0"},
                    view=view)

        def dip() -> float:
            seen = self.seen(view).mean(axis=-1)[:, 195:205].mean(axis=1)
            return float(0.5 * (seen[160:166].mean() + seen[194:200].mean()) - seen[177:183].mean())

        self.assertLess(abs(dip()), 0.03)
        _ = self.do({"do": "finish", "on": "Head", "kind": "SKIN"}, view=view)
        settings = toon.settings_of(head)
        assert settings is not None
        _ = toon.setup(head, settings, face_group="face")
        self.assertGreater(dip(), 0.1)

    def test_a_live_surface_lies_under_the_outline(self) -> None:
        obj = ball("A")
        view = self.canvas()
        _ = self.do({"do": "finish", "on": "A", "kind": "CLOTH"}, {"do": "surface", "op": "SUBSURF", "on": "A", "levels": 1}, view=view)
        kinds = [entry.type for entry in obj.modifiers]
        self.assertLess(kinds.index('SUBSURF'), [entry.name for entry in obj.modifiers].index("AgentOutline"))

    def test_a_forehead_is_as_clean_as_the_face_below_it(self) -> None:
        """Where hair lies close, a face is kept from the shade of corners: if that ends with the face, a gap in the fringe shows an edge."""
        head = ball("Head")
        head.vertex_groups.new(name="face").add(np.flatnonzero(places(head)[:, 2] < 0.05).tolist(), 1.0, 'REPLACE')
        mesh = head.data
        layer = mesh.uv_layers.new(name="FaceSDF")
        layer.uv.foreach_set("vector", np.full(2 * len(mesh.loops), 0.5, dtype=np.float32))
        shadows = bpy.data.images.new("Shadows", 16, 16, float_buffer=True)
        shadows.pixels.foreach_set(np.ones(16 * 16 * 4, dtype=np.float32))
        _ = toon.setup(head, base_color=(0.9, 0.8, 0.75, 1.0), sdf=shadows.name, uv_map="FaceSDF", face_group="face")
        head[CAST_ON] = 0.0
        view = self.canvas()
        _ = self.do(*({"do": "draw", "section": "ROUND", "path": [[x, 150], [x, 250]], "width": 16, "depth": [200, 200], "nearer": 8, "name": f"Lock{x}",
                       "colour": "#8890d0"} for x in (186, 214)), {"do": "light"}, view=view)
        gap = self.seen(view).mean(axis=-1)[:, 197:203].mean(axis=1)
        self.assertLess(abs(float(gap[180:192].mean() - gap[200:212].mean())), 0.02)

    def test_no_line_is_drawn_round_what_lies_in_a_face(self) -> None:
        """An eye has no outline of its own: else the lines of a small picture close round it, and it stares."""
        head = ball("Head", radius=0.1)
        head.vertex_groups.new(name="face").add(list(range(len(head.data.vertices))), 1.0, 'REPLACE')
        _ = ball("Eye", at=(0.0, -0.09, 0.0), radius=0.014)
        view = self.canvas(across=0.4)
        _ = self.do({"do": "paint", "all": True, "on": "Head", "colour": "#f0d0c0"}, {"do": "paint", "all": True, "on": "Eye", "colour": "#f0d0c0"},
                    {"do": "finish", "on": ["Head", "Eye"], "kind": "SKIN"}, view=view)

        def darkest(rows: slice, columns: slice) -> float:
            return float(self.seen(view).mean(axis=-1)[rows, columns].min())

        inside, border = (slice(180, 220), slice(180, 220)), (slice(195, 205), slice(292, 308))
        lined, outline = darkest(*inside), darkest(*border)
        settings = toon.settings_of(head)
        assert settings is not None
        _ = toon.setup(head, settings, face_group="face")
        self.assertGreater(darkest(*inside), lined + 0.1)
        self.assertLess(darkest(*border), outline + 0.05)  # the head keeps its own

    def test_a_trim_runs_along_the_edge_of_a_cloth(self) -> None:
        view = self.canvas()
        _ = self.do({"do": "revolve", "profile": [[200, 100], [260, 100], [320, 300]], "close": False, "name": "Skirt"}, view=view)
        told = self.do({"do": "trim", "path": [[200, 300]], "width": 10, "on": "Skirt", "name": "Hem"}, view=view)["steps"][0]
        self.assertEqual(told["along"], "Skirt")
        hem, skirt = places(bpy.data.objects["Hem"]), places(bpy.data.objects["Skirt"])
        self.assertAlmostEqual(hem[:, 2].min(), skirt[:, 2].min(), delta=0.06)
        self.assertLess(np.ptp(hem[:, 2]), 0.2)
        self.assertGreater(hem[:, 1].max(), 0.9 * skirt[:, 1].max())  # right round, behind too
        self.assertLess(hem[:, 1].min(), 0.9 * skirt[:, 1].min())
        _ = self.do({"do": "trim", "path": [[120, 300], [200, 300], [280, 300]], "width": 10, "on": "Skirt", "name": "Front"}, view=view)
        front = places(bpy.data.objects["Front"])
        self.assertLess(front[:, 1].max(), 0.0)  # only as far as the line runs
        self.assertAlmostEqual(np.ptp(front[:, 0]), 1.6, delta=0.15)

    def test_shade_is_as_wide_beside_a_cut_as_elsewhere(self) -> None:
        """Where a cut left places close together, the mean round each still has its middle there: else the border of the shade is ragged beside it."""
        line = np.linspace(-1.0, 1.0, 61)
        line = np.sort(np.concatenate([line, line[20:41:2] + 0.004]))
        count = len(line)
        spots = np.array([(x, 0.0, z) for z in line for x in line])
        mesh = bpy.data.meshes.new("Cut")
        mesh.from_pydata(spots.tolist(), [], [(row * count + k, row * count + k + 1, (row + 1) * count + k + 1, (row + 1) * count + k) for row in range(count - 1) for k in range(count - 1)])
        wide = _finish._Wide(mesh, spots).of(spots)
        middle = np.abs(spots).max(axis=1) < 0.5
        self.assertLess(float(np.linalg.norm(wide - spots, axis=1)[middle].max()), 0.02 / 30)  # each neighbour alike, 0.85 of a step

    def test_a_trim_turns_a_corner_with_a_mitre(self) -> None:
        """Along a pennant's point both sides of the strap come to a corner of their own, on one line with the cloth's, and it is as wide before it as behind."""
        view = self.canvas()
        corner = np.array([200.0, 300.0])
        _ = self.do({"do": "poly", "points": [[120, 100], [280, 100], [280, 220], corner.tolist(), [120, 220]], "name": "Pennant"},
                    {"do": "trim", "path": [[200, 298]], "width": 12, "on": "Pennant", "name": "Border"}, view=view)
        pixels = _eyes.held(view).view.project(places(bpy.data.objects["Border"]))[0]
        self.assertGreater(len(pixels), 400)
        legs = [(np.array([120.0, 220.0]), corner), (corner, np.array([280.0, 220.0]))]
        within: list[Any] = []
        for a, b in legs:
            way = (b - a) / np.linalg.norm(b - a)
            within.append((pixels - a) @ np.array([way[1], -way[0]]))  # how far in from the edge
        point = np.hypot(*(pixels - corner).T) < 30.0
        tip = pixels[point]
        self.assertLess(float(np.abs(tip[tip[:, 1].argmax()] - corner)[0]), 0.5)  # the outer corner is below the cloth's, not beside it
        for side, (own, sign) in enumerate(zip(within, (-1.0, 1.0), strict=True)):
            near = point & (sign * (pixels[:, 0] - corner[0]) > 0.0)
            with self.subTest(leg=side):
                self.assertAlmostEqual(float(own[near].min()), -0.96, delta=0.25)  # a twelfth of its width outside
                self.assertAlmostEqual(float(own[near].max()), 11.04, delta=0.25)

    def test_a_long_trim_follows_every_fold_of_its_hem(self) -> None:
        """A step too long cuts across a sharp fold, and the cloth comes through the trim there."""
        def pleat(x: Any) -> Any:
            return 0.1 * np.abs((x / 0.4) % 2.0 - 1.0)

        obj = plane("Cloth", 8.0, 320)
        for vertex in obj.data.vertices:
            vertex.co.z = float(pleat(vertex.co.x))
        _ = self.do({"do": "trim", "path": [[200, 380]], "width": 4, "on": "Cloth", "name": "Hem"}, view=self.canvas(across=9.0, view="top"))
        rings = places(bpy.data.objects["Hem"]).reshape(-1, 16, 3).mean(axis=1)
        front = rings[(rings[:, 1] < -3.9) & (np.abs(rings[:, 0]) < 3.5)]
        front = front[front[:, 0].argsort()]
        at = np.linspace(-3.4, 3.4, 681)
        off = np.interp(at, front[:, 0], front[:, 2]) - pleat(at)
        self.assertLess(float(np.ptp(off)), 0.025)  # of folds a tenth deep

    def test_a_line_laid_on_a_form_has_no_steps(self) -> None:
        """A pixel is large here; the line lies where it was drawn, between them too."""
        _ = ball(radius=1.5)
        view = self.canvas(across=16.0)
        _ = self.do({"do": "trim", "path": [[170, 208], [230, 191]], "rim": False, "section": "ROUND", "width": 1, "on": "Ball", "name": "Piping"}, view=view)
        here = places(bpy.data.objects["Piping"])
        rings = here[:len(here) // 10 * 10].reshape(-1, 10, 3).mean(axis=1)[6:-6]
        wanted = (200.0 - np.interp(200.0 + rings[:, 0] / 0.04, [170, 230], [208, 191])) * 0.04
        np.testing.assert_allclose(rings[:, 2], wanted, atol=0.006)  # an eighth of a pixel
        self.assertLess(float(np.ptp(np.linalg.norm(rings, axis=1))), 0.03)

    def test_piping_is_taut_over_small_folds(self) -> None:
        obj = plane("Cloth", 4.0, 200)
        for vertex in obj.data.vertices:
            vertex.co.z = 0.03 * math.sin(40.0 * vertex.co.x) - 0.1 * vertex.co.x ** 2
        _ = self.do({"do": "trim", "path": [[60, 200], [340, 200]], "rim": False, "section": "ROUND", "width": 4, "on": "Cloth", "name": "Piping"}, view=self.canvas(view="top"))
        here = places(bpy.data.objects["Piping"])
        middle = np.array([here[np.abs(here[:, 0] - at) < 0.02].mean(axis=0) for at in np.linspace(-1.2, 1.2, 120)])
        folds = middle[:, 2] + 0.1 * middle[:, 0] ** 2
        self.assertLess(float(np.ptp(folds)), 0.02)  # of folds six hundredths deep
        self.assertGreater(float(folds.min()), 0.02)  # and it is on them, not in them
        self.assertLess(float(folds.max()), 0.09)

    def test_a_row_of_buttons(self) -> None:
        _ = ball()
        view = self.canvas()
        _ = self.do({"do": "add", "kind": "BALL", "at": [30, 30], "size": 10, "name": "Button", "colour": "#ffd700"}, view=view)
        told = self.do({"do": "trim", "rim": False, "path": [[200, 130], [200, 270]], "what": "Button", "count": 5, "on": "Ball", "name": "Row"}, view=view)["steps"][0]
        self.assertEqual(told["copies"], 5)
        away = np.linalg.norm(places(bpy.data.objects["Row"]), axis=1)
        self.assertTrue(0.9 < away.min() and away.max() < 1.15, (away.min(), away.max()))
        with self.assertRaisesRegex(ValueError, "what"):
            _ = self.do({"do": "trim", "rim": False, "path": [[200, 130], [200, 270]], "count": 5, "on": "Ball"}, view=view)

    def test_a_piece_cut_out_is_painted_sharp(self) -> None:
        """A meadow cut out of a great ground gets a picture of its own size, not its scrap of the great one."""
        top = self.canvas(across=200.0, view="top")
        _ = self.do({"do": "add", "kind": "PLANE", "at": [200, 200], "metres": 200, "cells": 200, "name": "Ground"}, view=top)
        square = [[190, 190], [210, 190], [210, 210], [190, 210]]
        _ = self.do({"do": "paint", "all": True, "on": "Ground", "colour": "#306030"}, {"do": "faces", "op": "SEPARATE", "area": square, "name": "Meadow", "on": "Ground"},
                    {"do": "detail", "how": "SUBDIVIDE", "times": 2, "on": "Meadow"}, view=top)
        near = str(hand.look(view="top", objects=["Meadow"], size=800)["view"])
        _ = self.do({"do": "paint", "path": [[400, 100], [400, 700]], "width": 12, "hardness": 1, "colour": "#ffffff", "on": "Meadow"}, view=near)
        mesh = bpy.data.objects["Meadow"].data
        self.assertNotEqual(mesh.get(LAID_OUT, 0), -1)
        row = self.seen(near, mode="FLAT")[400, 360:440].min(axis=-1)
        self.assertAlmostEqual(int((row > 0.7).sum()), 12, delta=4)


class Pictured(Case):
    def test_a_picture_with_room_for_a_face_alone_says_so(self) -> None:
        """The toon look of a face looks all its pictures up by the face's own UV map, where the rest of the body has no room."""
        from agent import toon

        obj = ball("Head")
        mesh = obj.data
        layer = mesh.uv_layers.new(name="Face", do_init=False)
        spots = np.array([mesh.vertices[loop.vertex_index].co[:] for loop in mesh.loops])
        face = np.array([mesh.polygons[k].center.z > 0.2 and mesh.polygons[k].center.y < 0.0 for k in range(len(mesh.polygons))])
        mine = np.repeat(face, [polygon.loop_total for polygon in mesh.polygons])
        layer.uv.foreach_set("vector", np.where(mine[:, None], 0.5 + 0.45 * spots[:, [0, 2]], 0.0).astype(np.float32).ravel())
        group = obj.vertex_groups.new(name="face")
        group.add([vertex.index for vertex in mesh.vertices if vertex.co.z > 0.2], 1.0, 'REPLACE')
        shadows = bpy.data.images.new("Shadows", 16, 16, float_buffer=True)
        _ = toon.setup(obj, base_color=(0.9, 0.7, 0.6, 1.0), sdf=shadows.name, uv_map="Face", face_group="face")
        view = self.canvas()
        told = self.do({"do": "paint", "on": "Head", "path": [[190, 150], [210, 150]], "width": 20, "colour": "#ff0000"}, view=view)
        self.assertGreater(told["steps"][0]["texels"], 0)
        with self.assertRaisesRegex(ValueError, "'Face', which has room for a part of it alone.*COVER"):
            _ = self.do({"do": "paint", "on": "Head", "path": [[190, 250], [210, 250]], "width": 20, "colour": "#ff0000"}, view=view)


class Shaped(Case):
    """Lines that are moved, cloth drawn taut, thin locks."""

    def test_a_line_is_moved_to_a_line(self) -> None:
        obj = ball()
        view = self.canvas()
        before = places(obj)
        line = [[160, 200], [200, 200], [240, 200]]
        _ = self.do({"do": "move", "from": line, "to": [[x, y - 14] for x, y in line], "width": 60, "on": "Ball"}, view=view)
        step = places(obj) - before
        front = before[:, 1] < -0.5
        on_line = front & (np.abs(before[:, 2]) < 0.03) & (np.abs(before[:, 0]) < 0.35)
        np.testing.assert_allclose(step[on_line, 2], 0.14, atol=0.025)
        self.assertLess(float(np.abs(step[np.abs(before[:, 2]) > 0.6]).max()), 0.01)
        with self.assertRaisesRegex(ValueError, "line"):
            _ = self.do({"do": "move", "from": [200, 200], "to": line, "on": "Ball"}, view=view)

    def test_a_cloth_drawn_taut_spans_what_is_under_it(self) -> None:
        body = ball()
        here = places(body)
        dent = np.exp(-((here[:, 0] ** 2 + here[:, 2] ** 2) / 0.02))
        flat = here - here * (0.15 * dent * (here[:, 1] < 0))[:, None]
        body.data.vertices.foreach_set("co", flat.astype(np.float32).ravel())
        body.data.update()
        view = self.canvas()
        area = [[140, 140], [260, 140], [260, 260], [140, 260]]
        deep = []
        for name, taut in (("Loose", 0.0), ("Taut", 1.0)):
            _ = self.do({"do": "faces", "op": "COVER", "area": area, "by": 3, "taut": taut, "name": name, "on": "Ball"}, view=view)
            cloth = places(bpy.data.objects[name])
            middle = np.hypot(cloth[:, 0], cloth[:, 2]) < 0.06
            deep.append(float(np.linalg.norm(cloth[middle], axis=1).mean()))
        self.assertGreater(deep[1], deep[0] + 0.03, deep)

    def test_a_width_runs_softly_through_its_numbers(self) -> None:
        """Through all of them, with no corner there, and over none of them."""
        from agent.hand._work import through
        known, values = np.array([0.0, 1.0, 3.0, 4.0, 6.0]), np.array([[1.0, 5.0], [4.0, 5.0], [9.0, 5.0], [9.0, 2.0], [0.0, 1.0]])
        np.testing.assert_allclose(through(known, known, values), values, atol=1e-12)
        at = np.linspace(0.0, 6.0, 601)
        found = through(at, known, values)
        np.testing.assert_allclose(found[at <= 3.0, 1], 5.0, atol=1e-12)
        self.assertGreaterEqual(float(np.diff(found[at <= 3.0, 0]).min()), 0.0)
        self.assertLessEqual(float(np.diff(found[at >= 4.0], axis=0).max()), 0.0)
        self.assertLessEqual(float(found[:, 0].max()), 9.0 + 1e-12)
        bend = np.abs(np.diff(found[:, 0], 2)).max()
        self.assertLess(float(bend), 0.1 * float(np.abs(np.diff(np.interp(at, known, values[:, 0]), 2)).max()))
        np.testing.assert_allclose(through(np.array([0.5]), known[:2], values[:2]), [[2.5, 5.0]])

    def test_a_blunt_lock_is_told_of(self) -> None:
        """One that is wide to its last pixels ends like a knife; one that grows slender as a brush leaves it is as it should be."""
        view = self.canvas()
        path = [[200, 60], [204, 120], [196, 200], [200, 260], [206, 320]]
        for width, blunt in (([20, 60, 64, 60, 1], True), ([20, 60, 38, 15, 1], False)):
            with self.subTest(width=width):
                told = self.do({"do": "draw", "section": "LOCK", "ends": ["ROUND", "POINT"], "path": path, "width": width}, view=view)
                self.assertEqual("knife" in str(told), blunt, told)

    def test_thin_locks_beside_one(self) -> None:
        _ = ball("Cap")
        view = self.canvas()
        step = {"do": "draw", "section": "LOCK", "path": [[200, 90], [205, 150], [200, 260]], "width": [20, 40, 4], "ends": ["ROUND", "POINT"], "onto": "Cap"}
        _ = self.do({**step, "name": "Plain"}, {**step, "strands": 2, "name": "Rich"}, view=view)
        plain, rich = (len(bpy.data.objects[name].data.vertices) for name in ("Plain", "Rich"))
        self.assertGreater(rich, 1.5 * plain)
        with self.assertRaisesRegex(ValueError, "LOCK"):
            _ = self.do({**step, "section": "ROUND", "strands": 2}, view=view)


class Hair(Case):
    """Locks that share their borders, so that the head does not show between them."""

    TIPS: ClassVar[list[list[int]]] = [[130, 220], [165, 250], [200, 235], [235, 250], [270, 220]]

    view: str = ""

    def fringe(self, **options: Any) -> dict[str, Any]:
        _ = ball("Head")
        self.view = self.canvas()
        return self.do({"do": "hair", "from": [[180, 104], [220, 104]], "tips": self.TIPS, "onto": "Head", "name": "Fringe", "colour": "#ff0000", **options},
                       view=self.view)["steps"][0]

    def test_a_lock_right_beside_the_head_hangs_from_its_edge(self) -> None:
        """No reason to refuse all of the hair."""
        head = bpy.data.objects["Head"] if "Head" in bpy.data.objects else ball("Head")
        width = SIZE / 4.0
        x = 200 + width * 1.06
        _ = self.do({"do": "draw", "section": "LOCK", "path": [[x, 150], [x + 4, 220], [x, 300]], "width": [10, 20, 2], "onto": head.name, "name": "Beside"}, view=self.canvas())
        here = places(bpy.data.objects["Beside"])
        self.assertLess(float(np.abs(here[:, 1]).max()), 0.6)  # as far off as the head's edge
        with self.assertRaisesRegex(ValueError, "onto"):
            _ = self.do({"do": "draw", "section": "LOCK", "path": [[380, 20], [385, 60], [380, 90]], "width": 10, "onto": head.name}, view=self.canvas())

    def test_broad_leaves_are_told_of(self) -> None:
        """Tips far apart at the end of a layer make one wide, short petal there; closer together they do not."""
        _ = ball("Head")
        view = self.canvas()
        for tips, leaves in (([[90, 200], [165, 330], [200, 320], [235, 330]], True), ([[125, 280], [150, 310], [175, 330], [200, 320], [225, 330]], False)):
            with self.subTest(tips=tips):
                told = self.do({"do": "hair", "from": [[180, 104], [220, 104]], "tips": tips, "part": 0.75 if leaves else 0.6, "onto": "Head"}, view=view)
                self.assertEqual("leaves" in str(told["notes"]), leaves, told["notes"])
                self.assertNotIn("knife", str(told["notes"]))

    def test_a_lock_to_each_tip_in_one_piece(self) -> None:
        told = self.fringe(under=False)
        self.assertEqual((told["made"], told["locks"]), ("Fringe", 5))
        self.assertEqual(sorted(obj.name for obj in bpy.context.view_layer.objects), ["Fringe", "Head"])
        spots = hand._eyes.held(self.view).view.project(places(bpy.data.objects["Fringe"]))[0]
        for tip in self.TIPS:
            self.assertLess(float(np.linalg.norm(spots - tip, axis=1).min()), 6.0, tip)
        self.assertEqual(self.do({"do": "hair", "from": [200, 104], "tips": self.TIPS[:3], "onto": "Head"}, view=self.view)["steps"][0]["locks"], 5)  # and two under them

    def test_left_to_itself_it_falls_in_waves(self) -> None:
        """Not straight, and yet each lock ends at its tip."""
        from agent.hand._hair import _fallen
        roots, tips = np.array([[200.0, 100.0]] * 3), np.array([[150.0, 300.0], [200.0, 320.0], [250.0, 300.0]])
        plain = _fallen(roots, tips, np.zeros(3), np.zeros(3))
        waved = _fallen(roots, tips, np.array([-0.5, 0.1, 0.5]), np.array([-0.8, 0.8, 0.8]))
        np.testing.assert_allclose(waved[:, -1], tips, atol=1e-9)
        np.testing.assert_allclose(waved[:, 0], roots, atol=1e-9)
        off = (waved - plain)[:, :, 0]
        for lock in off:
            self.assertGreater(float(np.ptp(lock)), 6.0)
        self.assertTrue(((off > 0.5).any(axis=1) & (off < -0.5).any(axis=1)).any())  # out one way and back the other

    def test_nothing_shows_between_them_to_where_they_part(self) -> None:
        _ = self.fringe(part=0.7)
        seen = self.seen(self.view, mode="FLAT")
        for y in (125, 145, 165):  # the tips are at 220 and below, so they part at some 185
            half = 0.8 * (18 + 0.55 * (y - 104))
            row = seen[y, round(200 - half):round(200 + half)]
            self.assertGreater(float((row[:, 0] - row[:, 1] > 0.5).mean()), 0.97, y)
        below = seen[215, 130:270]
        self.assertLess(float((below[:, 0] - below[:, 1] > 0.5).mean()), 0.9)  # and further down there are gaps

    def test_it_lies_on_the_head(self) -> None:
        _ = self.fringe()
        away = np.linalg.norm(places(bpy.data.objects["Fringe"]), axis=1)
        self.assertLess(away.max(), 1.35)
        self.assertGreater(away.min(), 0.85)

    def test_light_falls_on_it_as_on_the_head(self) -> None:
        """Its shading is nearer to the head's roundness than its own form is."""
        _ = self.fringe()
        mesh = bpy.data.objects["Fringe"].data
        spots = places(bpy.data.objects["Fringe"])
        out = spots / np.linalg.norm(spots, axis=1, keepdims=True)
        corners = np.array([loop.vertex_index for loop in mesh.loops])
        shaded = np.array([entry.vector[:] for entry in mesh.corner_normals])
        mesh.attributes.remove(mesh.attributes["custom_normal"])
        plain = np.array([entry.vector[:] for entry in mesh.corner_normals])
        front = ((plain * out[corners]).sum(axis=1) > 0.2) & (out[corners, 2] > 0.1)  # below its middle they look aside, away from the neck
        self.assertGreater(float((shaded * out[corners]).sum(axis=1)[front].mean()), float((plain * out[corners]).sum(axis=1)[front].mean()) + 0.02)

    def test_wrong_words(self) -> None:
        for options, words in (({"tips": [[200, 200]] * 61}, "tips"), ({"part": 2}, "part"), ({"bend": 9}, "bend"), ({"vary": 4}, "vary"), ({"name": 3}, "name")):
            with self.subTest(words=words), self.assertRaisesRegex((ValueError, TypeError), words):
                _ = self.fringe(**options)


class Clear(Case):
    """Taking one thing out of another that it passes through."""

    def lock(self, y: float, name: str = "Lock") -> bpy.types.Object:
        """A thin rod straight down at some distance before or behind the middle."""
        turns = np.linspace(0.0, 2.0 * math.pi, 9)[:-1]
        spots = [(0.05 + 0.06 * math.cos(a), y + 0.06 * math.sin(a), z) for z in np.linspace(1.7, -1.7, 60) for a in turns]
        faces = [(8 * k + j, 8 * k + (j + 1) % 8, 8 * k + 8 + (j + 1) % 8, 8 * k + 8 + j) for k in range(59) for j in range(8)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(spots, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.update()
        return obj

    def test_a_lock_comes_out_on_its_own_side(self) -> None:
        _ = ball("Puff")
        for y in (-0.85, 0.85):
            with self.subTest(y=y):
                lock = self.lock(y)
                before = places(lock)
                self.assertLess(float(np.linalg.norm(before, axis=1).min()), 0.9)
                told = self.do({"do": "clear", "on": "Lock", "of": "Puff"}, view=self.canvas())["steps"][0]
                after = places(lock)
                self.assertEqual(told["pieces"], 1)
                self.assertGreater(float(np.linalg.norm(after, axis=1).min()), 1.0)
                moved = after - before
                self.assertGreater(float((moved[:, 1] * np.sign(y)).max()), 0.1)
                np.testing.assert_allclose(moved[[0, -1]], 0.0, atol=0.02)  # its ends hang where they did
                rings = moved.reshape(60, 8, 3)
                self.assertLess(float(np.linalg.norm(np.ptp(rings, axis=1), axis=1).max()), 0.03)  # and it is as thick as it was
                _ = hand.undo()
                np.testing.assert_allclose(places(lock), before, atol=1e-6)
                bpy.data.objects.remove(lock)

    def test_a_skirt_comes_off_a_thigh_and_stays_at_the_waist(self) -> None:
        """It is out of what it is in, and no farther: not past a hand in front of it as well."""
        _ = ball("Body", at=(0.0, 0.0, 1.2), radius=0.75)
        thigh = ball("Thigh", at=(0.0, -0.7, -0.6), radius=0.5)
        _ = ball("Hand", at=(0.0, -1.6, -0.5), radius=0.15)
        _ = self.do({"do": "revolve", "profile": [[260 + 2 * k, 150 + 6 * k] for k in range(26)], "axis": [[200, 100], [200, 300]], "depth": "Body", "close": False, "sides": 96, "name": "Skirt"}, view=self.canvas())
        skirt = bpy.data.objects["Skirt"]
        before = places(skirt)
        self.assertLess(float(np.linalg.norm(before - np.array(thigh.location), axis=1).min()), 0.45)
        _ = self.do({"do": "clear", "on": "Skirt", "of": ["Body", "Thigh", "Hand"]}, view=self.canvas())
        after = places(skirt)
        self.assertGreater(float(np.linalg.norm(after - np.array(thigh.location), axis=1).min()), 0.49)
        self.assertLess(float(np.linalg.norm(after - before, axis=1).max()), 0.35)
        np.testing.assert_allclose(after[before[:, 1] > 0.5], before[before[:, 1] > 0.5], atol=1e-6)  # behind it hangs as it did

    def test_a_waist_comes_out_on_every_side(self) -> None:
        """All round the ways out face away from each other: each place goes its own, and none goes up the middle."""
        _ = self.do({"do": "revolve", "profile": [[260, 40], [256, 100], [235, 160], [250, 220], [265, 280], [255, 360]], "axis": [[200, 40], [200, 360]], "sides": 64,
                     "name": "Body"}, view=self.canvas())
        _ = self.do({"do": "revolve", "profile": [[225 + 3 * k, 160 + 6 * k] for k in range(26)], "axis": [[200, 100], [200, 300]], "depth": "Body",
                     "close": False, "sides": 96, "name": "Skirt"}, view=self.canvas())
        skirt = bpy.data.objects["Skirt"]
        before = places(skirt)
        _ = self.do({"do": "clear", "on": "Skirt", "of": "Body"}, view=self.canvas())
        moved = places(skirt) - before
        self.assertGreater(float(np.linalg.norm(moved, axis=1).max()), 0.03)
        self.assertLess(float(np.linalg.norm(moved, axis=1).max()), 0.3)
        waist = before[:, 2] > before[:, 2].max() - 0.05
        out = np.einsum("nk,nk->n", moved[waist, :2], before[waist, :2]) / np.linalg.norm(before[waist, :2], axis=1)
        self.assertGreater(float(out.min()), 0.0)

    def test_a_lining_goes_with_its_cloth(self) -> None:
        """Each by itself, both would come to lie on the thigh, and into each other."""
        _ = ball("Body", at=(0.0, 0.0, 1.2), radius=0.75)
        _ = ball("Thigh", at=(0.0, -0.7, -0.6), radius=0.5)
        view = self.canvas()
        _ = self.do({"do": "revolve", "profile": [[260 + 2 * k, 150 + 6 * k] for k in range(26)], "axis": [[200, 100], [200, 300]], "depth": "Body", "close": False, "sides": 96, "name": "Skirt"},
                    {"do": "faces", "op": "COVER", "on": "Skirt", "all": True, "by": -1, "name": "Lining"}, view=view)
        names = ("Skirt", "Lining")
        before = [places(bpy.data.objects[name]) for name in names]
        apart = np.linalg.norm(before[0] - before[1], axis=1)
        _ = self.do({"do": "clear", "on": list(names), "of": "Thigh"}, view=view)
        after = [places(bpy.data.objects[name]) for name in names]
        self.assertGreater(float(np.linalg.norm(after[0] - before[0], axis=1).max()), 0.05)
        np.testing.assert_allclose(np.linalg.norm(after[0] - after[1], axis=1), apart, atol=0.012)
        self.assertGreater(float(np.linalg.norm(after[1] - np.array((0.0, -0.7, -0.6)), axis=1).min()), 0.49)

    def test_the_far_rim_of_a_cuff_does_not_go_through_the_sleeve(self) -> None:
        """A cuff runs into its sleeve on one side alone. Its rim over the open end of the sleeve is clear, though its way out leads into it."""
        _ = self.do({"do": "revolve", "profile": [[240, 300], [270, 200]], "axis": [[200, 300], [200, 200]], "sides": 64, "close": False, "name": "Sleeve"}, view=self.canvas())
        _ = self.do({"do": "revolve", "profile": [[260, 260], [272, 235], [285, 200], [297, 170], [305, 150]], "axis": [[205, 260], [205, 150]], "sides": 64, "close": False,
                     "depth": "Sleeve", "name": "Cuff"}, view=self.canvas())
        cuff = bpy.data.objects["Cuff"]
        before = places(cuff)
        told = self.do({"do": "clear", "on": "Cuff", "of": "Sleeve", "lift": 1, "deep": 200}, view=self.canvas())["steps"][0]
        moved = np.linalg.norm(places(cuff) - before, axis=1)
        self.assertEqual(told["pieces"], 1)
        self.assertGreater(float(moved.max()), 0.01)
        self.assertLess(float(moved.max()), 0.15)

    def test_what_does_not_meet_stays(self) -> None:
        _ = ball("Puff")
        lock = self.lock(-1.5)
        before = places(lock)
        told = self.do({"do": "clear", "on": "Lock", "of": "Puff"}, view=self.canvas())
        self.assertEqual(told["steps"][0]["pieces"], 0)
        self.assertIn("passes through", " ".join(told["notes"]))
        np.testing.assert_allclose(places(lock), before, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "of"):
            _ = self.do({"do": "clear", "on": ["Lock", "Puff"], "of": "Puff"}, view=self.canvas())


class Bordered(Case):
    """Painting along the open edge of a cloth, and on the back of one."""

    def cloth(self) -> bpy.types.Object:
        """A curtain 2 wide and 2 long, in folds as deep as they are wide."""
        across = np.linspace(-1.0, 1.0, 161)
        spots = [(x, 0.1 * math.sin(8.0 * math.pi * x), z) for z in np.linspace(1.0, -1.0, 81) for x in across]
        faces = [(161 * r + c, 161 * r + 161 + c, 161 * r + 162 + c, 161 * r + 1 + c) for r in range(80) for c in range(160)]
        mesh = bpy.data.meshes.new("Curtain")
        mesh.from_pydata(spots, [], faces)
        obj = bpy.data.objects.new("Curtain", mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.update()
        _ = self.do({"do": "paint", "on": "Curtain", "all": True, "colour": "#ffffff"}, view=self.canvas())
        return obj

    def red(self, view: str) -> Any:
        seen = self.seen(view, "FLAT")
        return (seen[..., 0] > 0.8) & (seen[..., 1] < 0.4)

    def test_a_border_is_as_wide_on_a_fold_as_beside_it(self) -> None:
        _ = self.cloth()
        view = self.canvas()  # a pixel is a hundredth
        _ = self.do({"do": "paint", "on": "Curtain", "path": [[200, 300]], "rim": True, "width": 20, "colour": "#ff0000", "hardness": 1}, view=view)
        red = self.red(view)
        np.testing.assert_allclose(red[200:300, 130:270].sum(axis=0), 20.0, atol=2.5)  # up from the hem, all along
        self.assertFalse(red[140:260, 130:270].any())
        self.assertTrue(red[105:115, 110:290].all())  # it goes right round
        side = red[200, 100:200].sum()  # along the folds it is measured on them: they are more than twice as long as the picture shows
        self.assertGreater(int(side), 3)
        self.assertLess(int(side), 16)

    def test_a_fine_line_inside_a_stretch_of_it(self) -> None:
        _ = self.cloth()
        view = self.canvas()
        _ = self.do({"do": "paint", "on": "Curtain", "path": [[101, 299], [200, 299], [299, 299]], "rim": True, "width": 6, "inset": 20, "colour": "#ff0000", "hardness": 1}, view=view)
        red = self.red(view)
        rows = np.flatnonzero(red[:, 200])
        self.assertAlmostEqual(float(rows.min()), 274.0, delta=2.5)
        self.assertAlmostEqual(float(rows.max()), 280.0, delta=2.5)
        self.assertFalse(red[:200].any())

    def lies(self, obj: bpy.types.Object) -> Any:
        """Where the cloth is, by rows from the top."""
        return np.array([vertex.co[:] for vertex in obj.data.vertices]).reshape(81, 161, 3)

    def test_an_edge_drawn_even_lies_flat_and_the_folds_run_out_before_it(self) -> None:
        cloth = self.cloth()
        before = self.lies(cloth)
        told = self.do({"do": "edges", "op": "EVEN", "on": "Curtain", "path": [[200, 300]], "by": 50}, view=self.canvas())["steps"][0]
        after = self.lies(cloth)
        self.assertGreater(told["moved"], 400)
        self.assertAlmostEqual(told["moved_px"], 10.0, delta=2.0)  # the waves are a tenth deep, and a pixel is a hundredth
        self.assertLess(float(np.abs(after[-1, 30:-30, 1]).max()), 0.01)
        np.testing.assert_allclose(after[-1, 30:-30, 2], -1.0, atol=0.01)
        deep = np.abs(after[:, 60:101, 1]).max(axis=1)
        self.assertTrue((np.diff(deep[-20:]) < 0.004).all(), deep[-20:])  # shallower and shallower on the way down
        self.assertGreater(float(deep[-20]), 0.05)
        np.testing.assert_array_equal(after[40, 60:101], before[40, 60:101])

    def test_a_stretch_drawn_even_leaves_its_ends_and_the_rest(self) -> None:
        cloth = self.cloth()
        before = self.lies(cloth)
        _ = self.do({"do": "edges", "op": "EVEN", "on": "Curtain", "path": [[101, 299], [200, 299]], "by": 60}, view=self.canvas())
        after = self.lies(cloth)
        self.assertLess(float(np.abs(after[-1, 25:50, 1]).max()), 0.02)
        np.testing.assert_allclose(after[-1, [0, 80]], before[-1, [0, 80]], atol=0.02)
        np.testing.assert_allclose(after[-1, 81:], before[-1, 81:], atol=0.02)

    def test_drawing_even_needs_an_open_edge(self) -> None:
        _ = ball()
        view = self.canvas()
        for step, said in (({"path": [[200, 200]]}, "no open edge"), ({"all": True}, "path"), ({"path": [[200, 200]], "by": 0}, "by")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, said):
                _ = self.do({"do": "edges", "op": "EVEN", "on": "Ball", **step}, view=view)

    def test_a_border_needs_an_edge(self) -> None:
        _ = ball()
        view = self.canvas()
        for step, said in (({"path": [[200, 200]], "rim": True}, "no open edge"), ({"all": True, "rim": True}, "rim|one of"), ({"path": [[200, 200]], "inset": 4}, "inset"),
                           ({"path": [[200, 200]], "rim": True, "facing": 60}, "facing")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, said):
                _ = self.do({"do": "paint", "on": "Ball", "colour": "#ff0000", **step}, view=view)

    def test_the_inside_of_a_cloth_is_painted_where_it_shows(self) -> None:
        """A lining looks at the wearer: from the front one sees its back."""
        for around in (False, True):
            with self.subTest(turned=around):
                empty()
                cloth = self.cloth()
                if around:
                    cloth.data.flip_normals()
                view = self.canvas()
                _ = self.do({"do": "paint", "on": "Curtain", "area": [[180, 180], [220, 180], [220, 220], [180, 220]], "smooth": False, "colour": "#ff0000", "facing": 85}, view=view)
                red = self.red(view)
                self.assertGreater(float(red[184:216, 184:216].mean()), 0.85)
                self.assertFalse(red[:170].any())


if __name__ == "__main__":
    import sys
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()
