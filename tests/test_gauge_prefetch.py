"""Unit tests for Deterministic Bidirectional Markovian Gauge Prefetcher & Half-Open DMA Scheduler."""

import itertools
import unittest

from collabosm.gauge_prefetch import (
    DualInt,
    HalfOpenDmaRing,
    Sector,
    apply_cuntz_defect,
    birkhoff_contract_4,
    conflicts_half_open,
    count_sectors,
    cuntz_defect_matrix,
    nested_period_compatible,
    pack_trits4,
    project_lookahead_logits,
    top_k_experts,
    walsh4,
)


class TestSectorAndWalsh(unittest.TestCase):
    def test_38_23_20_partition(self) -> None:
        all_trits = list(itertools.product((-1, 0, 1), repeat=4))
        self.assertEqual(len(all_trits), 81)
        counts = count_sectors(all_trits)
        self.assertEqual(counts[Sector.ELLIPTIC], 38)
        self.assertEqual(counts[Sector.PARABOLIC], 23)
        self.assertEqual(counts[Sector.HYPERBOLIC], 20)

    def test_pack_trits4(self) -> None:
        packed = pack_trits4((0, 1, -1, 1))
        self.assertEqual(packed, 0b01_10_01_00)

    def test_walsh4_involution(self) -> None:
        v = (3, -5, 7, 11)
        w = walsh4(walsh4(v))
        self.assertEqual(w, tuple(4 * x for x in v))


class TestDualTangentLookahead(unittest.TestCase):
    def test_dual_mul_nilpotent(self) -> None:
        a = DualInt(3, 2)
        b = DualInt(5, -1)
        c = a * b
        self.assertEqual(c.val, 15)
        self.assertEqual(c.der, 2 * 5 + 3 * (-1))

        # epsilon * epsilon = 0
        eps = DualInt(0, 1)
        self.assertEqual(eps * eps, DualInt(0, 0))

    def test_project_lookahead_and_topk(self) -> None:
        h_dual = [DualInt(2, 1), DualInt(-1, 3)]
        w_router = [
            [1, 0],  # logit: 2 + 1*eps
            [0, 1],  # logit: -1 + 3*eps
            [1, 1],  # logit: 1 + 4*eps
        ]
        logits = project_lookahead_logits(h_dual, w_router)
        self.assertEqual(logits, [DualInt(2, 1), DualInt(-1, 3), DualInt(1, 4)])
        self.assertEqual(top_k_experts(logits, k=2, lookahead_weight=1), [2, 0])


class TestCuntzBirkhoff(unittest.TestCase):
    def test_birkhoff_contraction(self) -> None:
        # Fixes uniform (c, c, c, c)
        self.assertEqual(birkhoff_contract_4((16, 16, 16, 16)), (16, 16, 16, 16))
        # Contracts zero-sum hyperplane by exact 3/4
        self.assertEqual(birkhoff_contract_4((16, -16, 16, -16)), (12, -12, 12, -12))

    def test_cuntz_defect_kills_koopman(self) -> None:
        # d = 2, U_T = [[1, 0], [0, 1]], L_T = [[1, 0], [0, 1]] -> Delta_T = I
        u_t = [[1, 0], [0, 1]]
        l_t = [[1, 0], [0, 1]]
        delta = cuntz_defect_matrix(u_t, l_t, d=2)
        self.assertEqual(delta, [[1, 0], [0, 1]])
        self.assertEqual(apply_cuntz_defect(u_t, l_t, d=2, vec=[3, -4]), [3, -4])


class TestHalfOpenDmaScheduler(unittest.TestCase):
    def test_nested_period_compatible(self) -> None:
        self.assertTrue(nested_period_compatible(4, 6, 2))
        self.assertFalse(nested_period_compatible(4, 6, 3))

    def test_conflicts_half_open(self) -> None:
        # Existing [10, 15)
        self.assertFalse(conflicts_half_open(t=5, delta=0, duration=5, start=10, stop=15))  # [5, 10)
        self.assertTrue(conflicts_half_open(t=6, delta=0, duration=5, start=10, stop=15))  # [6, 11)
        self.assertTrue(conflicts_half_open(t=14, delta=0, duration=2, start=10, stop=15))  # [14, 16)
        self.assertFalse(conflicts_half_open(t=15, delta=0, duration=2, start=10, stop=15))  # [15, 17)

    def test_ring_schedule_and_retire(self) -> None:
        ring = HalfOpenDmaRing(capacity=2)
        self.assertIsNotNone(ring.try_schedule(expert_id=1, t=10, delta=0, duration=5))
        # Overlaps [10, 15)
        self.assertIsNone(ring.try_schedule(expert_id=2, t=12, delta=0, duration=3))
        # Adjacent [15, 20) succeeds
        self.assertIsNotNone(ring.try_schedule(expert_id=2, t=15, delta=0, duration=5))
        # Capacity full
        self.assertIsNone(ring.try_schedule(expert_id=3, t=20, delta=0, duration=5))
        # Retire [10, 15) at tick=15
        self.assertEqual(ring.retire_before(15), 1)
        self.assertIsNotNone(ring.try_schedule(expert_id=3, t=20, delta=0, duration=5))


if __name__ == "__main__":
    unittest.main()
