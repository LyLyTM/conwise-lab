import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from conwise_lab import (  # noqa: E402
    abstract_arithmetic, alpha_assignment_census, alpha_grid_regret,
    alpha_selection_census, alpha_star_shots, allocation_census,
    blend_error, cached_cost, effective_alpha, effective_k, ensemble_var,
    grad_census, grid_size, optimal_alpha, selection_census, subset_census,
    subset_error,
)


class TestBlend(unittest.TestCase):
    def test_optimal_alpha(self):
        self.assertEqual(optimal_alpha(F(1, 4), F(1, 4)), F(1, 2))
        self.assertEqual(optimal_alpha(F(1, 4), F(1)), F(1, 5))
        self.assertEqual(optimal_alpha(F(0), F(1)), F(0))
        self.assertEqual(optimal_alpha(F(1), F(0)), F(1))

    def test_error_at_optimum_is_harmonic(self):
        for b, v in [(F(1, 4), F(1)), (F(1, 16), F(1, 2)), (F(3), F(7))]:
            a = optimal_alpha(b, v)
            self.assertEqual(blend_error(b, v, a), b * v / (b + v))
            self.assertLess(blend_error(b, v, a), min(b, v))

    def test_grid_regret(self):
        self.assertEqual(alpha_grid_regret(F(1, 4), F(1, 4)), F(0))
        self.assertEqual(alpha_grid_regret(F(1, 4), F(1)), F(1, 320))
        self.assertEqual(alpha_grid_regret(F(1, 16), F(1, 2)), F(1, 9216))


class TestEnsemble(unittest.TestCase):
    def test_variance_floor(self):
        self.assertEqual(ensemble_var(F(1), F(1, 2), 1), F(1))
        self.assertEqual(ensemble_var(F(1), F(1, 2), 16), F(17, 32))
        self.assertEqual(effective_k(F(0), 8), F(8))
        self.assertEqual(effective_k(F(9, 10), 32), F(320, 289))
        # correlated floor: k -> infinity tends to rho, never below
        self.assertGreater(ensemble_var(F(1), F(1, 2), 10 ** 6), F(1, 2))

    def test_alpha_star_grows_with_shots_and_ensemble(self):
        singles = [alpha_star_shots(F(1, 4), F(1), s) for s in (1, 2, 4, 8, 16)]
        self.assertEqual(singles, [F(1, 5), F(1, 3), F(1, 2), F(2, 3), F(4, 5)])
        ens = alpha_star_shots(F(1, 4), F(1), 1, rho=F(1, 2), k=16)
        self.assertEqual(ens, F(8, 25))
        self.assertGreater(ens, singles[0])


class TestGridCost(unittest.TestCase):
    def test_grid_and_cache(self):
        self.assertEqual(grid_size([4, 3, 3, 3, 2]), 216)
        cached, naive = cached_cost(216, F(10), F(1))
        self.assertEqual((cached, naive), (F(226), F(2376)))
        self.assertEqual(naive / cached, F(1188, 113))


class TestSelection(unittest.TestCase):
    def test_winners_curse_small_val(self):
        accs = [F(3, 5), F(13, 20), F(7, 10), F(3, 4)]
        e_true, e_val = selection_census(accs, 4)
        # picking argmax on 4 val trials is worse than the plain mean
        self.assertLess(e_true, sum(accs) / len(accs))
        self.assertGreater(e_val, max(accs))  # val estimate inflated
        e_true8, e_val8 = selection_census(accs, 8)
        self.assertGreater(e_true8, e_true)
        self.assertLess(e_true8, max(accs))
        self.assertGreater(e_val8, e_true8)

    def test_identical_configs_no_curse_on_true(self):
        e_true, e_val = selection_census([F(1, 2)] * 3, 4)
        self.assertEqual(e_true, F(1, 2))
        self.assertGreater(e_val, F(1, 2))


class TestAlphaSelection(unittest.TestCase):
    def test_noise_degrades_pick(self):
        alphas = [F(i, 4) for i in range(5)]
        e1, p1 = alpha_selection_census(F(1, 4), F(1, 4), alphas, F(1, 64))
        e2, p2 = alpha_selection_census(F(1, 4), F(1, 4), alphas, F(1, 8))
        self.assertEqual(p1, F(15, 16))
        self.assertEqual(e2, F(1267, 8192))
        self.assertLess(p2, p1)
        self.assertGreater(e1, F(1, 8))  # oracle error


class TestSubset(unittest.TestCase):
    def test_subset_census(self):
        errors = [F(10 + i, 100) for i in range(8)]
        best, by_size, greedy, all_err = subset_census(errors, F(1, 20))
        self.assertEqual(best, (F(23, 300), (0, 1, 2)))
        self.assertEqual(greedy[0], best[0])       # greedy optimal here
        self.assertEqual(all_err, F(73, 800))
        self.assertLess(best[0], all_err)          # averaging all is worse
        best0, _, _, _ = subset_census(errors, F(0))
        self.assertEqual(best0, (F(1, 10), (0,)))  # no bonus -> single best

    def test_subset_error_formula(self):
        self.assertEqual(subset_error([F(1, 10), F(1, 5)], [0, 1], F(1, 10)),
                         F(3, 20) - F(1, 20))


class TestAlphaAssignments(unittest.TestCase):
    def test_distribution(self):
        dist = alpha_assignment_census(4, [F(1, 4), F(1, 2), F(3, 4)])
        self.assertEqual(sum(dist.values()), 81)
        self.assertEqual(dist[F(1, 2)], 19)
        self.assertEqual(dist[F(1, 4)], 1)
        self.assertEqual(effective_alpha([F(1, 4), F(3, 4)]), F(1, 2))


class TestGrad(unittest.TestCase):
    def test_alignment(self):
        rows = grad_census((F(1), F(0)), (F(-1, 2), F(1)),
                           [F(0), F(1, 2), F(2)])
        self.assertEqual(rows[0], (F(0), F(1), F(1)))
        self.assertEqual(rows[1][2], F(3, 4))
        self.assertEqual(rows[2][2], F(0))  # lam=2 cancels CE descent


class TestAllocation(unittest.TestCase):
    def test_allocation(self):
        n, p0, e_min = allocation_census(8, 4, 0)
        self.assertEqual(n, 165)
        self.assertEqual(p0, F(26, 33))
        self.assertEqual(e_min, F(12, 55))
        n2, p0_2, _ = allocation_census(16, 8, 0)
        self.assertEqual(n2, 245157)
        self.assertEqual(p0_2, F(7234, 7429))


class TestAbstract(unittest.TestCase):
    def test_arithmetic(self):
        out = abstract_arithmetic()
        self.assertEqual(out["gap_pp"], F(353, 100))
        self.assertEqual(out["error_ratio"], F(3230, 3583))


if __name__ == "__main__":
    unittest.main()
