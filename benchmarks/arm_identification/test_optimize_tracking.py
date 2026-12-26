"""Check finite-grid pruning against exhaustive, nonmonotone test cases."""

import itertools
import unittest

import numpy as np

from optimize_tracking import search


class SearchTest(unittest.TestCase):

    def check(self, values, clipped):
        starts, pickups, releases = map(range, values.shape)
        pairs = list(itertools.product(pickups, releases))
        seen = set()

        def simulate(start, combinations):
            for a, b in combinations:
                self.assertNotIn((start, a, b), seen)
                seen.add((start, a, b))
                yield dict(peak_point_error_mm=values[start, a, b],
                           saturated_steps=clipped[start, a, b])

        rows = []
        candidates, best = search(
            starts, pickups, releases, simulate,
            lambda start, pair, row: rows.append((start, *pair)))
        self.assertEqual(len(rows), len(seen))
        self.assertEqual(sum(c.tested for c in candidates), len(seen))
        valid = [(values[i].max(), i) for i in starts if not clipped[i].any()]
        if not valid:
            self.assertIsNone(best)
            self.assertTrue(all(c.saturated for c in candidates))
            return
        self.assertEqual(best.rank, min(valid))
        self.assertEqual(best.tested, len(pairs))
        self.assertEqual(
            best.pair,
            next(p for p in pairs if values[best.start][p] == best.peak))
        for c in candidates:
            if not c.saturated:
                self.assertGreaterEqual(c.rank, best.rank)
            if c.tested == len(pairs):
                self.assertEqual(c.peak, values[c.start].max())

    def test_rectangular_grids(self):
        rng = np.random.default_rng(74)
        for a, b in [(1, 1), (1, 6), (5, 1), (3, 4), (6, 5)]:
            values = rng.integers(0, 9, size=(28, a, b))
            for rate in (0., .03, 1.):
                self.check(values, rng.random(values.shape) < rate)

    def test_interior_worst_and_late_tie(self):
        # The start with the best corners loses on an interior point. The
        # earlier of two tied optima must win even if it is evaluated later.
        values = np.zeros((3, 3, 3))
        values[0, 1, 1] = 8.
        values[1, 2, 0] = 4.
        values[2, 1, 1] = 4.
        self.check(values, np.zeros_like(values))
        clipped = np.zeros_like(values)
        clipped[1, 0, 0] = 1
        self.check(values, clipped)


if __name__ == "__main__":
    unittest.main()
