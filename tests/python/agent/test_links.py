# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

"""The native searches over linked pairs (``agent._links``) and the side-by-side unwraps, against plain ones."""

import heapq
import math
import unittest
from typing import override

import _agent
import agent
import agent._seams
import bmesh
import bpy
import numpy as np
from agent import _links


def reference_paths(count: int, pairs: np.ndarray, lengths: np.ndarray, sources: list[int]) -> tuple[list[float], list[int]]:
    """Dijkstra as Python writes it: the oracle for ``shortest``."""
    links: list[list[tuple[int, int]]] = [[] for _ in range(count)]
    for k, (a, b) in enumerate(pairs.tolist()):
        links[a].append((b, k))
        links[b].append((a, k))
    distance, parent = [math.inf] * count, [-1] * count
    heap = [(0.0, source) for source in sources]
    for source in sources:
        distance[source] = 0.0
    heapq.heapify(heap)
    while heap:
        reached, here = heapq.heappop(heap)
        if reached > distance[here]:
            continue
        for there, k in links[here]:
            candidate = reached + float(lengths[k])
            if candidate < distance[there]:
                distance[there], parent[there] = candidate, k
                heapq.heappush(heap, (candidate, there))
    return distance, parent


class LinksTest(unittest.TestCase):
    def test_shortest_matches_the_reference(self) -> None:
        rng = np.random.default_rng(3)
        for trial in range(40):
            count = int(rng.integers(2, 120))
            pairs = rng.integers(0, count, (int(rng.integers(1, 4 * count)), 2))
            # Whole lengths make ties, which must break the same way too.
            lengths = rng.integers(0, 4, len(pairs)).astype(np.float64) if trial % 2 else rng.random(len(pairs))
            sources = np.unique(rng.integers(0, count, int(rng.integers(1, 4)))).tolist()
            distance, parent = _links.shortest(count, pairs, lengths, sources)
            expected = reference_paths(count, pairs, lengths, sources)
            self.assertEqual(distance.tolist(), expected[0])
            self.assertEqual(parent.tolist(), expected[1])
            allowed = rng.random(len(pairs)) < 0.6
            chosen = np.flatnonzero(allowed)
            distance, parent = _links.shortest(count, pairs, lengths, sources, allowed=allowed)
            expected = reference_paths(count, pairs[chosen], lengths[chosen], sources)
            self.assertEqual(distance.tolist(), expected[0])
            self.assertEqual(parent.tolist(), [int(chosen[k]) if k >= 0 else -1 for k in expected[1]])
            goal = int(rng.integers(0, count))
            self.assertEqual(_links.shortest(count, pairs, lengths, sources, goal=goal)[0][goal],
                             reference_paths(count, pairs, lengths, sources)[0][goal])

    def test_components(self) -> None:
        rng = np.random.default_rng(5)
        for _trial in range(40):
            count = int(rng.integers(1, 200))
            pairs = rng.integers(0, count, (int(rng.integers(0, count)), 2))
            labels, joined = _links.joined(count, pairs)
            expected = list(range(count))
            for k, (a, b) in enumerate(pairs.tolist()):
                self.assertEqual(bool(joined[k]), expected[a] != expected[b])
                low, high = sorted((expected[a], expected[b]))
                expected = [low if label == high else label for label in expected]
            self.assertEqual(labels.tolist(), expected, "labelled by the lowest item")
            parts = _links.by_label(labels)
            self.assertEqual([part.tolist() for part in parts],
                             [np.flatnonzero(labels == label).tolist() for label in np.unique(labels)])
        self.assertEqual(_links.by_label(np.zeros(0, dtype=np.int64)), [])

    def test_bad_buffers_are_refused(self) -> None:
        pairs, one = np.array([0, 1], dtype=np.int32), np.ones(1)
        source = np.zeros(1, dtype=np.int32)
        for call, word in (
                (lambda: _agent.edge_paths(1, pairs, one, source), "edges"),
                (lambda: _agent.edge_paths(2, pairs[:1], one, source), "edges"),
                (lambda: _agent.edge_paths(2, pairs, -one, source), "weights"),
                (lambda: _agent.edge_paths(2, pairs, one * math.nan, source), "weights"),
                (lambda: _agent.edge_paths(2, pairs, one, source + 7), "sources"),
                (lambda: _agent.edge_components(1, pairs), "pairs"),
                (lambda: _agent.edge_components(-1, pairs), "count")):
            with self.subTest(word=word), self.assertRaises(ValueError) as caught:
                _ = call()
            self.assertIn(word, str(caught.exception))
        with self.assertRaises(TypeError):
            _ = _agent.edge_paths(2, pairs.astype(np.int64), one, source)


class UnwrapTrialsTest(unittest.TestCase):
    @override
    def setUp(self) -> None:
        _ = bpy.ops.wm.read_factory_settings(use_empty=True)

    @staticmethod
    def shape(uvs: np.ndarray, graph: agent._seams.Graph) -> np.ndarray:
        """Each edge's UV length over its chart's size: the same for UVs moved, turned or scaled."""
        following = np.arange(len(uvs)) + 1
        following[graph.starts + graph.counts - 1] = graph.starts
        lengths = np.linalg.norm(uvs[following] - uvs, axis=1)
        return lengths / lengths.max()

    def test_the_same_as_the_operator(self) -> None:
        _ = bpy.ops.mesh.primitive_monkey_add()
        obj = bpy.context.active_object
        assert obj is not None
        whole = agent._seams.graph(obj)
        head = np.flatnonzero(agent._seams.charts(whole, np.zeros(len(whole.edges), dtype=np.bool_)) == 0)
        piece = agent._seams.part(whole, head)
        none = np.zeros(len(piece.graph.edges), dtype=np.bool_)
        cuts = [agent._seams.cut_to_discs(piece.graph, none, piece.graph.lengths)]
        for path in agent._seams.split_candidates(piece.graph, cuts[0], np.arange(len(head)), piece.graph.lengths)[:2]:
            cuts.append(cuts[0].copy())
            cuts[-1][path] = True
        self.assertGreater(len(cuts), 1)
        everything = agent._seams.part(whole, np.arange(len(whole.starts)))
        outside = np.ones(len(whole.edges), dtype=np.bool_)
        outside[piece.edges] = False
        cuts_of_whole = [outside.copy() for _ in cuts]
        for seams, cut in zip(cuts_of_whole, cuts, strict=True):
            seams[piece.edges] = cut
        # Conformal unwraps hold two vertices still, which Blender picks in an order that hangs on the
        # vertices' numbers: only the whole mesh, numbered the same, gives the same.
        for method, piece, cuts in (("MINIMUM_STRETCH", piece, cuts), ("ANGLE_BASED", piece, cuts),
                                    ("CONFORMAL", everything, cuts_of_whole)):
            solved = agent._seams.unwrap_trials(piece.graph, cuts, method, 50)
            self.assertEqual(len(solved), len(cuts))
            for cut, uvs in zip(cuts, solved, strict=True):
                seams = np.ones(len(whole.edges), dtype=np.bool_)
                seams[piece.edges] = cut
                with agent._seams.Unwrapper(obj, "UVMap", method) as unwrapper:
                    expected = unwrapper.unwrap(seams, iterations=50)[0][piece.corners]
                labels = agent._seams.charts(piece.graph, cut)
                for label in range(int(labels.max()) + 1):
                    corners = labels[piece.graph.face_of] == label
                    ours, theirs = self.shape(uvs, piece.graph)[corners], self.shape(expected, piece.graph)[corners]
                    np.testing.assert_allclose(ours / ours.mean(), theirs / theirs.mean(), atol=0.03, err_msg=method)

    def test_part_keeps_what_the_whole_says(self) -> None:
        _ = bpy.ops.mesh.primitive_monkey_add()
        obj = bpy.context.active_object
        assert obj is not None
        whole = agent._seams.graph(obj)
        labels = agent._seams.charts(whole, whole.dihedral() > 25.0)
        for label in range(min(12, int(labels.max()) + 1)):
            faces = np.flatnonzero(labels == label)
            piece = agent._seams.part(whole, faces)
            graph = piece.graph
            self.assertEqual(len(graph.starts), len(faces))
            np.testing.assert_array_equal(graph.positions[graph.corner_verts],
                                          whole.positions[whole.corner_verts[piece.corners]])
            np.testing.assert_array_equal(piece.edges[graph.corner_edges], whole.corner_edges[piece.corners])
            np.testing.assert_array_equal(graph.areas, whole.areas[faces])
            inside = np.isin(whole.edge_faces[piece.edges], faces).sum(axis=1)
            np.testing.assert_array_equal(graph.face_count, inside)
            both = graph.face_count == 2
            np.testing.assert_array_equal(np.sort(piece.faces[graph.edge_faces[both]], axis=1),
                                          np.sort(whole.edge_faces[piece.edges[both]], axis=1))
            self.assertTrue((graph.edge_faces[~both][:, 0] >= 0).all() and (graph.edge_faces[~both][:, 1] == -1).all())

    def test_a_border_of_three_faces_stays_one(self) -> None:
        mesh = bpy.data.meshes.new("Fin")
        built = bmesh.new()
        verts = [built.verts.new(p) for p in ((0, 0, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1))]
        for k in (2, 3, 4):
            _ = built.faces.new((verts[0], verts[1], verts[k]))
        built.to_mesh(mesh)
        built.free()
        obj = bpy.data.objects.new("Fin", mesh)
        bpy.context.scene.collection.objects.link(obj)
        whole = agent._seams.graph(obj)
        piece = agent._seams.part(whole, np.array([0, 1]))
        self.assertEqual(sorted(piece.graph.face_count.tolist()), [1, 1, 1, 1, 3])
