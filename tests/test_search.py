"""Invariants and regression checks for the synthetic TSP experiments."""
import contextlib
import io
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tsp_neighborhoods as tsp
import tsp_verify


class MoveTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(720)
        self.points = [(rng.random(), rng.random()) for _ in range(15)]
        self.d = tsp.geometry(self.points)
        self.route = list(range(15))

    def test_closed_tour_and_invalid_permutations(self):
        d = tsp.geometry([(0, 0), (3, 0), (3, 4)])
        self.assertEqual(tsp.measured([0, 1, 2], d), 12.0)
        for bad in ([0, 1], [0, 1, 1], [0, 1, 3]):
            with self.assertRaises(ValueError):
                tsp.measured(bad, d)

    def test_crossing_edges(self):
        d = tsp.geometry([(0, 0), (1, 1), (0, 1), (1, 0)])
        after, used, gain = tsp.two_opt([0, 1, 2, 3], d, 4)
        self.assertEqual(used, 1)
        self.assertAlmostEqual(tsp.measured(after, d), 4.0)
        self.assertAlmostEqual(gain, 2 * (math.sqrt(2) - 1))

    def test_relocation_updates_are_exact(self):
        old = tsp.measured(self.route, self.d)
        for width in (1, 2, 3):
            for neighbors in (None, tsp.nearby(self.d)):
                with self.subTest(width=width, filtered=neighbors is not None):
                    after, used, gain = tsp.relocate(self.route, self.d, 1000, width, neighbors)
                    self.assertIsNotNone(after)
                    self.assertGreater(gain, 0)
                    self.assertLessEqual(used, 1000)
                    self.assertAlmostEqual(old - tsp.measured(after, self.d), gain)

    def test_empty_neighborhood_skips_without_spending_budget(self):
        empty = [set() for _ in self.route]
        self.assertEqual(tsp.relocate(self.route, self.d, 7, 2, empty), (None, 0, 0.0))

    def test_nearest_neighbors_exclude_self(self):
        for i, ns in enumerate(tsp.nearby(self.d)):
            expected = sorted(range(len(self.d)), key=self.d[i].__getitem__)[1:9]
            self.assertEqual(ns, set(expected))

    def test_bridge_is_a_permutation(self):
        for seed in range(10):
            shuffled = tsp.bridge(self.route, random.Random(seed))
            self.assertEqual(sorted(shuffled), self.route)

    def test_local_optimum_obeys_budget(self):
        pts = [(math.cos(i * math.pi / 6), math.sin(i * math.pi / 6)) for i in range(12)]
        d = tsp.geometry(pts)
        route = list(range(len(pts)))
        self.assertEqual(tsp.two_opt(route, d, 5), (None, 5, 0.0))
        self.assertEqual(tsp.relocate(route, d, 6, 2), (None, 6, 0.0))

    def test_repeatability_and_best_so_far(self):
        start = tsp.nearest(self.d, 0)
        for limit in (1, 200, 3000):
            a = tsp.search(self.d, start, 30, limit, 3, tsp.nearby(self.d))
            b = tsp.search(self.d, start, 30, limit, 3, tsp.nearby(self.d))
            self.assertEqual(a, b)
            self.assertLessEqual(tsp.measured(a, self.d), tsp.measured(start, self.d))


class FileTests(unittest.TestCase):
    def test_end_to_end_and_corruption_detection(self):
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            path = Path(root) / "tiny"
            args = ["tsp_neighborhoods.py", "--nodes", "12", "--seeds", "1",
                    "--budget", "50", "--out", str(path)]
            with patch("sys.argv", args):
                tsp.main()
            tsp_verify.verify(path)
            raw = path / "tours.jsonl"
            rows = raw.read_text(encoding="utf8").splitlines()
            case = json.loads(rows[0])
            case["tours"]["2opt"][0] = case["tours"]["2opt"][1]
            rows[0] = json.dumps(case)
            raw.write_text("\n".join(rows) + "\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "invalid tour"):
                tsp_verify.verify(path)


if __name__ == "__main__":
    unittest.main()
