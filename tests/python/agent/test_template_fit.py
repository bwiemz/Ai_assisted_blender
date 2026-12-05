# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# unittest builds fixtures in setUp(), not __init__, so instance attributes set there are expected:
# pyright: reportUninitializedInstanceVariable=false

"""The anime head template (topology, loops, symmetry, landmarks), landmark guessing and fitting."""

import math
import unittest
from collections.abc import Callable
from typing import override

import _agent
import agent
import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector, bvhtree, kdtree

Positions = npt.NDArray[np.float64]
Warp = Callable[[Positions], Positions]

#: Template head height (chin to crown), metres.
HEAD = 0.25


def mesh_of(obj: bpy.types.Object) -> bpy.types.Mesh:
    assert isinstance(obj.data, bpy.types.Mesh)
    return obj.data


def positions(mesh: bpy.types.Mesh) -> Positions:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def world_positions(obj: bpy.types.Object) -> Positions:
    co = positions(mesh_of(obj))
    m = np.array(obj.matrix_world)
    return co @ m[:3, :3].T + m[:3, 3]


def edge_vertices(mesh: bpy.types.Mesh) -> npt.NDArray[np.int32]:
    verts = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", verts)
    return verts.reshape(-1, 2)


def neighbours(mesh: bpy.types.Mesh) -> list[set[int]]:
    adjacency: list[set[int]] = [set() for _ in mesh.vertices]
    for a, b in edge_vertices(mesh).tolist():
        adjacency[a].add(b)
        adjacency[b].add(a)
    return adjacency


def boundary_loops(mesh: bpy.types.Mesh) -> list[list[int]]:
    """The open boundaries, each as a cycle of vertex indices."""
    corner_edges = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", corner_edges)
    uses = np.bincount(corner_edges, minlength=len(mesh.edges))
    edges = edge_vertices(mesh)[uses == 1]
    nxt: dict[int, list[int]] = {}
    for a, b in edges.tolist():
        nxt.setdefault(a, []).append(b)
        nxt.setdefault(b, []).append(a)
    loops: list[list[int]] = []
    seen: set[int] = set()
    for start in nxt:
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        prev, cur = -1, start
        while True:
            step = next((v for v in nxt[cur] if v != prev), None)
            if step is None or step == start:
                break
            assert step not in seen, "boundary vertices with more than two boundary edges"
            loop.append(step)
            seen.add(step)
            prev, cur = cur, step
        loops.append(loop)
    return loops


def is_closed_loop(adjacency: list[set[int]], ring: set[int]) -> bool:
    """Whether ``ring`` is one cycle: each vertex has two neighbours in it, all connected."""
    if len(ring) < 3 or any(len(adjacency[v] & ring) != 2 for v in ring):
        return False
    start = next(iter(ring))
    seen = {start}
    stack = [start]
    while stack:
        for w in adjacency[stack.pop()] & ring:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return seen == ring


def mirror_map(co: Positions, tolerance: float) -> list[int]:
    tree = kdtree.KDTree(len(co))
    for i, p in enumerate(co.tolist()):
        tree.insert((p[0], p[1], p[2]), i)
    tree.balance()
    result: list[int] = []
    for p in co.tolist():
        _co, index, distance = tree.find((-p[0], p[1], p[2]))
        result.append(index if index is not None and distance is not None and distance <= tolerance else -1)
    return result


def smooth_warp(seed: int, symmetric: bool) -> Warp:
    """A random smooth (fold-free) deformation of the template's space: six Gaussian bumps of
    up to 1.5 cm, either mirrored in pairs (symmetric about x = 0) or independent."""
    rng = np.random.default_rng(seed)
    base = np.array([(0.06, -0.06, 0.10), (0.07, 0.02, 0.17), (0.05, -0.04, 0.01)])
    if symmetric:
        half = base + rng.uniform(-0.01, 0.01, base.shape)
        moves = rng.uniform(-0.015, 0.015, base.shape)
        flip = np.array([-1.0, 1.0, 1.0])
        centres = np.concatenate([half, half * flip])
        displacements = np.concatenate([moves, moves * flip])
    else:
        centres = np.concatenate([base, base * np.array([-1.0, 1.0, 1.0])]) + rng.uniform(-0.01, 0.01, (6, 3))
        displacements = rng.uniform(-0.015, 0.015, (6, 3))
    sigma = 0.06

    def warp(p: Positions) -> Positions:
        d2 = ((p[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        return p + np.exp(-d2 / sigma**2) @ displacements

    return warp


def landmark_positions(obj: bpy.types.Object) -> dict[str, Vector]:
    """World-space positions of a template object's landmarks."""
    mesh = mesh_of(obj)
    return {name: obj.matrix_world @ mesh.vertices[index].co for name, index in obj["agent_landmarks"].items()}


def make_sculpt(warp: Warp) -> bpy.types.Object:
    """A finely subdivided template head, warped and placed (rotated, scaled 1.3) like a sculpt."""
    sculpt = agent.retopo.anime_head(name="Sculpt", subdivisions=3)
    mesh = mesh_of(sculpt)
    mesh.vertices.foreach_set("co", warp(positions(mesh)).reshape(-1))
    mesh.update()
    sculpt.location = (0.4, -0.3, 1.2)
    sculpt.rotation_euler = (0.0, 0.0, math.radians(25.0))
    sculpt.scale = (1.3, 1.3, 1.3)
    bpy.context.view_layer.update()
    return sculpt


def surface_tree(obj: bpy.types.Object) -> bvhtree.BVHTree:
    """BVH of an object's mesh in world space."""
    mesh = mesh_of(obj)
    corners = np.zeros(len(mesh.loops), dtype=np.int32)
    starts = np.zeros(len(mesh.polygons), dtype=np.int32)
    sizes = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", sizes)
    faces = [corners[start:start + size].tolist() for start, size in zip(starts.tolist(), sizes.tolist(), strict=True)]
    return bvhtree.BVHTree.FromPolygons(world_positions(obj).tolist(), faces)


def key_positions(block: bpy.types.ShapeKey) -> Positions:
    co = np.zeros(len(block.data) * 3, dtype=np.float64)
    block.data.foreach_get("co", co)
    return co.reshape(-1, 3)


class TemplateTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_cage_topology(self) -> None:
        head = agent.retopo.anime_head(subdivisions=0)
        report = _agent.mesh_health(mesh_of(head))
        self.assertEqual(report["faces"], report["quads"])
        self.assertEqual(report["non_manifold_edges"], 0)
        self.assertEqual(report["inconsistent_winding_edges"], 0)
        self.assertEqual(report["islands"], 1)
        self.assertEqual(agent.health.report(head, self_intersections=True)["self_intersections"]["pairs"], 0)

    def test_subdivided_topology_and_uvs(self) -> None:
        head = agent.retopo.anime_head(subdivisions=1)
        report = agent.health.report(head, check_uv=True, self_intersections=False)
        self.assertEqual(report["faces"], report["quads"])
        self.assertEqual(report["non_manifold_edges"], 0)
        uv = report["uv"]
        self.assertEqual(uv["map"], "UVMap")
        self.assertEqual(uv["flipped_faces"], 0)
        self.assertEqual(uv["overlapping_faces"], 0)
        self.assertEqual(uv["out_of_bounds_faces"], 0)
        # Outward normals: faces point away from the head's vertical axis.
        mesh = mesh_of(head)
        centres = np.zeros(len(mesh.polygons) * 3)
        normals = np.zeros(len(mesh.polygons) * 3)
        mesh.polygons.foreach_get("center", centres)
        mesh.polygons.foreach_get("normal", normals)
        centres, normals = centres.reshape(-1, 3), normals.reshape(-1, 3)
        axis = np.array([0.0, 0.0, 0.12])
        outward = (centres - axis) * np.array([1.0, 1.0, 0.3])
        self.assertGreater(float(np.mean((outward * normals).sum(axis=1) > 0.0)), 0.97)

    def test_boundaries_are_eyes_mouth_and_neck(self) -> None:
        for level in (0, 1):
            with self.subTest(subdivisions=level):
                head = agent.retopo.anime_head(subdivisions=level)
                mesh = mesh_of(head)
                co = positions(mesh)
                loops = boundary_loops(mesh)
                self.assertEqual(len(loops), 4)
                centres = {name: co[loop].mean(axis=0) for name, loop in self.classify(co, loops).items()}
                self.assertEqual(sorted(centres), ["eye_L", "eye_R", "mouth", "neck"])
                self.assertGreater(centres["eye_L"][0], 0.02)  # the character's left is +X
                self.assertLess(centres["eye_R"][0], -0.02)
                self.assertLess(abs(centres["mouth"][0]), 1e-6)
                self.assertLess(centres["neck"][2], -0.05)

    @staticmethod
    def classify(co: Positions, loops: list[list[int]]) -> dict[str, list[int]]:
        named: dict[str, list[int]] = {}
        for loop in loops:
            x, _y, z = co[loop].mean(axis=0)
            if z < -0.05:
                named["neck"] = loop
            elif abs(x) < 1e-6:
                named["mouth"] = loop
            else:
                named["eye_L" if x > 0.0 else "eye_R"] = loop
        return named

    def test_concentric_loops_around_eyes_and_mouth(self) -> None:
        for level in (0, 1):
            with self.subTest(subdivisions=level):
                head = agent.retopo.anime_head(subdivisions=level)
                mesh = mesh_of(head)
                adjacency = neighbours(mesh)
                co = positions(mesh)
                for name, loop in self.classify(co, boundary_loops(mesh)).items():
                    if name == "neck":
                        continue
                    seen = set(loop)
                    ring = set(loop)
                    for depth in range(1, 4):
                        ring = {w for v in ring for w in adjacency[v]} - seen
                        seen |= ring
                        self.assertEqual(len(ring), len(loop), f"{name}: loop {depth} size")
                        self.assertTrue(is_closed_loop(adjacency, ring), f"{name}: loop {depth} is not closed")

    def test_no_poles_inside_the_eye_and_mouth_rings(self) -> None:
        for level in (0, 1):
            with self.subTest(subdivisions=level):
                head = agent.retopo.anime_head(subdivisions=level)
                mesh = mesh_of(head)
                adjacency = neighbours(mesh)
                boundary = {v for loop in boundary_loops(mesh) for v in loop}
                groups = [head.vertex_groups[n].index for n in ("eye_ring_L", "eye_ring_R", "mouth_ring")]
                inside = [v.index for v in mesh.vertices
                          if any(g.group in groups and g.weight >= 0.99 for g in v.groups)
                          and v.index not in boundary]
                self.assertGreater(len(inside), 50)
                poles = [v for v in inside if len(adjacency[v]) != 4]
                self.assertEqual(poles, [])

    def test_mirror_symmetric(self) -> None:
        for level in (0, 2):
            with self.subTest(subdivisions=level):
                co = positions(mesh_of(agent.retopo.anime_head(subdivisions=level)))
                self.assertNotIn(-1, mirror_map(co, 1e-6))

    def test_landmarks_groups_and_properties(self) -> None:
        head = agent.retopo.anime_head(subdivisions=1)
        self.assertEqual(head["agent_template"], "anime_head_v1")
        landmarks = landmark_positions(head)
        self.assertEqual(sorted(landmarks), sorted(agent.retopo.templates.LANDMARKS))
        for name, p in landmarks.items():
            if name.endswith("_L"):
                q = landmarks[name[:-2] + "_R"]
                self.assertGreater(p.x, 0.0, name)
                self.assertLess((p - Vector((-q.x, q.y, q.z))).length, 1e-6, name)
        self.assertLess(landmarks["crown"].z - landmarks["chin"].z - HEAD, 0.01)
        self.assertLess(landmarks["nose_tip"].y, landmarks["lip_top"].y)  # the nose sticks out
        self.assertGreater(landmarks["eye_top_L"].z, landmarks["eye_bottom_L"].z)
        self.assertGreater(landmarks["eye_outer_L"].x, landmarks["eye_inner_L"].x)
        own = [g.name for g in head.vertex_groups if not g.name.startswith(agent.parts.GROUP_PREFIX)]
        self.assertEqual(sorted(own), sorted(agent.retopo.templates.VERTEX_GROUPS))  # beside its parts' groups
        mesh = mesh_of(head)
        counts = {g.name: 0 for g in head.vertex_groups}
        names = [g.name for g in head.vertex_groups]
        for v in mesh.vertices:
            for g in v.groups:
                if g.weight > 0.0:
                    counts[names[g.group]] += 1
        self.assertEqual([n for n, c in counts.items() if c == 0], [])

    def test_subdivision_levels(self) -> None:
        heads = [agent.retopo.anime_head(name=f"H{n}", subdivisions=n) for n in (0, 1, 2)]
        faces = [len(mesh_of(h).polygons) for h in heads]
        self.assertEqual(faces, [faces[0], 4 * faces[0], 16 * faces[0]])
        self.assertEqual([mesh_of(h).name for h in heads], ["H0", "H1", "H2"])
        self.assertEqual(len(bpy.data.meshes), 3)
        with self.assertRaises(ValueError):
            _ = agent.retopo.anime_head(subdivisions=5)


class FitTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def fit_and_measure(self, warp: Warp, keep_symmetry: bool, names: tuple[str, ...] = (),
                        mean_offset: float = 0.01) -> tuple[bpy.types.Object, bpy.types.Object, Positions]:
        """Fit the template onto a warped sculpt (with the landmarks ``names``, or all of them)
        and check the fit against where the warp takes each template vertex."""
        template = agent.retopo.anime_head(name="Template", subdivisions=1)
        template_co = positions(mesh_of(template))
        sculpt = make_sculpt(warp)
        landmarks = landmark_positions(sculpt)
        if names:
            landmarks = {name: landmarks[name] for name in names}
        del sculpt["agent_template"], sculpt["agent_landmarks"]
        sculpt_co = positions(mesh_of(sculpt))

        fitted = agent.retopo.fit_template(template, sculpt, landmarks, keep_symmetry=keep_symmetry)

        self.assertEqual(fitted.name, "Sculpt_fit")
        self.assertEqual(len(mesh_of(fitted).vertices), len(template_co))
        self.assertEqual(len(mesh_of(fitted).polygons), len(mesh_of(template).polygons))
        # Neither input changed.
        np.testing.assert_array_equal(positions(mesh_of(template)), template_co)
        np.testing.assert_array_equal(positions(mesh_of(sculpt)), sculpt_co)

        height = HEAD * 1.3
        got = world_positions(fitted)
        # Pinned landmarks.
        index = template["agent_landmarks"]
        errors = [(got[index[name]] - np.array(p)) for name, p in landmarks.items()]
        self.assertLess(float(np.linalg.norm(errors, axis=1).max()), 0.01 * height)
        # On the surface.
        tree = surface_tree(sculpt)
        distances = [tree.find_nearest(p)[3] for p in got.tolist()]
        self.assertLess(float(np.mean([d for d in distances if d is not None])), 0.005 * height)
        # In the right place on the surface: each vertex lands where the warp takes it.
        expected = warp(template_co) @ (np.array(sculpt.matrix_world)[:3, :3].T) + np.array(sculpt.matrix_world)[:3, 3]
        offset = np.linalg.norm(got - expected, axis=1)
        self.assertLess(float(offset.mean()), mean_offset * height, f"mean {offset.mean() / height:.4f} of the height")
        self.assertLess(float(np.percentile(offset, 99)), 5.0 * mean_offset * height)
        # Evenly spread: no edge squashed or stretched much against the warped template's.
        edges = edge_vertices(mesh_of(fitted))
        ratio = (np.linalg.norm(got[edges[:, 0]] - got[edges[:, 1]], axis=1)
                 / np.linalg.norm(expected[edges[:, 0]] - expected[edges[:, 1]], axis=1))
        self.assertGreater(float(ratio.min()), 0.5)
        self.assertLess(float(ratio.max()), 1.6)
        # The eye and mouth borders are not projected, but follow the surface closely.
        holes = TemplateTest.classify(template_co, boundary_loops(mesh_of(fitted)))
        border = [v for name, loop in holes.items() if name != "neck" for v in loop]
        border_distance = [d for d in (distances[v] for v in border) if d is not None]
        self.assertLess(float(np.mean(border_distance)), 0.004 * height)
        # No folds: faces keep facing the way the matching sculpt surface faces.
        mesh = mesh_of(fitted)
        normal_matrix = sculpt.matrix_world.to_3x3().inverted().transposed()
        folded = 0
        for polygon in mesh.polygons:
            centre = fitted.matrix_world @ polygon.center
            _location, normal, _index, _distance = tree.find_nearest(centre)
            assert normal is not None
            if (normal_matrix @ polygon.normal).dot(normal) <= 0.0:
                folded += 1
        self.assertLessEqual(folded, len(mesh.polygons) // 500)
        return template, fitted, got

    def test_fit_onto_a_symmetric_warp(self) -> None:
        _template, fitted, _got = self.fit_and_measure(smooth_warp(1, symmetric=True), keep_symmetry=True)
        # The sculpt is symmetric about its own x = 0 plane, and so is the fit.
        co = positions(mesh_of(fitted))
        pairs = mirror_map(positions(mesh_of(agent.retopo.anime_head(name="Ref", subdivisions=1))), 1e-6)
        mirrored = co[pairs] * np.array([-1.0, 1.0, 1.0])
        self.assertLess(float(np.abs(co - mirrored).max()), 0.002 * HEAD)

    def test_fit_onto_an_asymmetric_warp(self) -> None:
        _ = self.fit_and_measure(smooth_warp(2, symmetric=False), keep_symmetry=False)

    def test_fit_with_few_landmarks(self) -> None:
        # The landmark warp leaves the mesh off the surface between the landmarks; the ICP steps
        # must bring it on without bunching (projection alone stretches edges up to 5 times).
        sparse = ("crown", "chin", "nose_tip", "eye_outer_L", "eye_outer_R", "ear_top_L", "ear_top_R", "neck_back")
        _ = self.fit_and_measure(smooth_warp(2, symmetric=False), keep_symmetry=False, names=sparse,
                                 mean_offset=0.02)

    def test_result_carries_the_template_data(self) -> None:
        template, fitted, _got = self.fit_and_measure(smooth_warp(3, symmetric=True), keep_symmetry=True)
        self.assertEqual(fitted["agent_template"], "anime_head_v1")
        self.assertEqual(dict(fitted["agent_landmarks"]), dict(template["agent_landmarks"]))
        self.assertEqual([g.name for g in fitted.vertex_groups], [g.name for g in template.vertex_groups])
        self.assertIsNotNone(mesh_of(fitted).uv_layers.get("UVMap"))
        sculpt = bpy.data.objects["Sculpt"]
        self.assertEqual(fitted.matrix_world, sculpt.matrix_world)

    def test_shape_keys_follow_the_fit(self) -> None:
        template = agent.retopo.anime_head(name="Template", subdivisions=0)
        _ = template.shape_key_add(name="Basis")
        smile = template.shape_key_add(name="smile", from_mix=False)
        corner = int(template["agent_landmarks"]["mouth_corner_L"])
        smile_co = key_positions(smile)
        smile_co[corner, 2] += 0.005
        smile.data.foreach_set("co", smile_co.reshape(-1))
        sculpt = make_sculpt(smooth_warp(4, symmetric=True))
        fitted = agent.retopo.fit_template(template, sculpt, landmark_positions(sculpt), iterations=3)
        mesh = mesh_of(fitted)
        keys = mesh.shape_keys
        assert keys is not None
        basis_co = key_positions(keys.key_blocks["Basis"])
        np.testing.assert_allclose(basis_co, positions(mesh), atol=1e-6)
        delta = key_positions(keys.key_blocks["smile"]) - basis_co
        # The sculpt's object space is the template's, warped: about the same size and turn.
        self.assertLess(float(np.linalg.norm(delta[corner] - (0.0, 0.0, 0.005))), 0.001)
        delta[corner] = 0.0
        self.assertLess(float(np.abs(delta).max()), 1e-6)
        # The template keeps its own keys.
        template_keys = mesh_of(template).shape_keys
        assert template_keys is not None
        template_delta = key_positions(template_keys.key_blocks["smile"]) - key_positions(template_keys.key_blocks["Basis"])
        self.assertAlmostEqual(float(template_delta[corner, 2]), 0.005, places=6)

    def test_rerun_replaces_the_previous_fit(self) -> None:
        template = agent.retopo.anime_head(name="Template", subdivisions=0)
        sculpt = make_sculpt(smooth_warp(4, symmetric=True))
        landmarks = landmark_positions(sculpt)
        first = agent.retopo.fit_template(template, sculpt, landmarks, iterations=3)
        second = agent.retopo.fit_template(template, sculpt, landmarks, iterations=3)
        self.assertEqual(first, second)
        self.assertEqual([o.name for o in bpy.data.objects if o.name.startswith("Sculpt_fit")], ["Sculpt_fit"])
        self.assertEqual([m.name for m in bpy.data.meshes if m.name.startswith("Sculpt_fit")], ["Sculpt_fit"])

    def test_bad_input_is_refused(self) -> None:
        template = agent.retopo.anime_head(name="Template", subdivisions=0)
        sculpt = make_sculpt(smooth_warp(5, symmetric=True))
        landmarks = landmark_positions(sculpt)
        with self.assertRaises(ValueError):  # unknown landmark name
            _ = agent.retopo.fit_template(template, sculpt, {**landmarks, "nose": Vector()})
        with self.assertRaises(ValueError):  # too few landmarks
            _ = agent.retopo.fit_template(template, sculpt, {k: landmarks[k] for k in ("chin", "crown", "nose_tip")})
        with self.assertRaises(ValueError):  # all in one plane
            flat = {k: landmarks[k] for k in ("chin", "crown", "nose_tip", "forehead", "neck_front")}
            _ = agent.retopo.fit_template(template, sculpt, {k: Vector((0.0, v.y, v.z)) for k, v in flat.items()})
        with self.assertRaises(ValueError):
            _ = agent.retopo.fit_template(template, sculpt, landmarks, iterations=-1)
        bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.active_object
        assert cube is not None
        with self.assertRaises(ValueError):  # not a template
            _ = agent.retopo.fit_template(cube, sculpt, landmarks)
        with self.assertRaises(TypeError):
            _ = agent.retopo.fit_template(template, bpy.data.objects.new("Empty", None), landmarks)
        self.assertNotIn("Sculpt_fit", bpy.data.objects)
        meshes = len(bpy.data.meshes)
        _ = bpy.data.objects.new("Sculpt_fit", None)  # the result's name, taken by an empty
        with self.assertRaises(ValueError):
            _ = agent.retopo.fit_template(template, sculpt, landmarks, iterations=1)
        self.assertEqual(len(bpy.data.meshes), meshes)


class GuessLandmarksTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def placed_head(self) -> tuple[bpy.types.Object, Matrix]:
        head = agent.retopo.anime_head(name="Head", subdivisions=2)
        head.location = (1.0, 2.0, 0.5)
        head.rotation_euler = (0.0, 0.0, math.radians(30.0))
        head.scale = (1.4, 1.4, 1.4)
        bpy.context.view_layer.update()
        return head, head.matrix_world.to_3x3().normalized()

    def test_guesses_on_the_template_itself(self) -> None:
        head, rotation = self.placed_head()
        truth = landmark_positions(head)
        del head["agent_landmarks"]
        guessed = agent.retopo.guess_landmarks(head, forward=rotation @ Vector((0.0, -1.0, 0.0)),
                                               up=rotation @ Vector((0.0, 0.0, 1.0)))
        self.assertEqual(sorted(guessed), sorted(truth))
        height = HEAD * 1.4
        errors = {name: (guessed[name] - truth[name]).length / height for name in truth}
        for name in ("crown", "nose_tip", "chin"):
            self.assertLess(errors[name], 0.03, f"{name}: {errors[name]:.3f} of the height")
        worst = max(errors, key=lambda n: errors[n])
        self.assertLess(errors[worst], 0.12, f"{worst}: {errors[worst]:.3f} of the height")
        confidence = head["agent_landmark_confidence"]
        self.assertEqual(sorted(confidence.keys()), sorted(truth))
        self.assertTrue(all(0.0 < confidence[n] <= 1.0 for n in truth))
        self.assertGreater(confidence["crown"], confidence["ear_top_L"])

    def test_guessed_landmarks_fit_a_warped_sculpt(self) -> None:
        template = agent.retopo.anime_head(name="Template", subdivisions=1)
        warp = smooth_warp(6, symmetric=True)
        sculpt = make_sculpt(warp)
        truth = landmark_positions(sculpt)
        del sculpt["agent_template"], sculpt["agent_landmarks"]
        rotation = sculpt.matrix_world.to_3x3().normalized()
        guessed = agent.retopo.guess_landmarks(sculpt, forward=rotation @ Vector((0.0, -1.0, 0.0)),
                                               up=rotation @ Vector((0.0, 0.0, 1.0)))
        # The sculpt's eye and mouth holes place those landmarks (the warp moved them).
        for name in ("eye_inner_L", "eye_outer_R", "eye_top_L", "eye_bottom_R", "mouth_corner_L", "lip_top"):
            self.assertLess((guessed[name] - truth[name]).length, 0.01 * HEAD * 1.3, name)
            self.assertGreater(sculpt["agent_landmark_confidence"][name], 0.8)
        fitted = agent.retopo.fit_template(template, sculpt, guessed)
        m = np.array(sculpt.matrix_world)
        expected = warp(positions(mesh_of(template))) @ m[:3, :3].T + m[:3, 3]
        offset = np.linalg.norm(world_positions(fitted) - expected, axis=1)
        self.assertLess(float(offset.mean()), 0.02 * HEAD * 1.3, f"mean {offset.mean() / (HEAD * 1.3):.4f}")

    def test_guesses_on_a_closed_head(self) -> None:
        # No holes to read the eyes and mouth off: the lined-up reference head places them.
        head, rotation = self.placed_head()
        truth = landmark_positions(head)
        bm = bmesh.new()
        bm.from_mesh(mesh_of(head))
        _ = bmesh.ops.holes_fill(bm, edges=list(bm.edges), sides=0)
        bm.to_mesh(mesh_of(head))
        bm.free()
        guessed = agent.retopo.guess_landmarks(head, forward=rotation @ Vector((0.0, -1.0, 0.0)),
                                               up=rotation @ Vector((0.0, 0.0, 1.0)))
        self.assertEqual(sorted(guessed), sorted(truth))
        height = HEAD * 1.4
        for name in ("crown", "nose_tip", "chin", "eye_outer_L", "mouth_corner_R"):
            self.assertLess((guessed[name] - truth[name]).length, 0.03 * height, name)
        self.assertLess(head["agent_landmark_confidence"]["eye_outer_L"], 0.8)

    def test_bad_input_is_refused(self) -> None:
        head, _rotation = self.placed_head()
        with self.assertRaises(ValueError):
            _ = agent.retopo.guess_landmarks(head, forward=(0.0, 0.0, 1.0), up=(0.0, 0.0, 2.0))
        with self.assertRaises(TypeError):
            _ = agent.retopo.guess_landmarks(bpy.data.objects.new("Empty", None))


if __name__ == "__main__":
    unittest.main()
