import unittest

import numpy as np

from visual_planning.candidate_diagnostics import compare_candidate_costs


class CandidateDiagnosticsTests(unittest.TestCase):
    def test_predictor_error_is_distinct_from_representation_scoring(self):
        result = compare_candidate_costs([0, 1, 2], [2, 1, 0], [20, 10, 0])
        self.assertAlmostEqual(result['predicted_vs_realized_spearman'], -1)
        self.assertAlmostEqual(result['realized_vs_physical_spearman'], 1)
        self.assertEqual(result['predicted_selection']['physical_regret_mean'], 20)
        self.assertEqual(result['realized_selection']['physical_regret_mean'], 0)

    def test_constant_scores_do_not_get_optimistic_tie_break(self):
        result = compare_candidate_costs([1, 1, 1], [2, 1, 0], [20, 10, 0])
        self.assertIsNone(result['predicted_vs_realized_spearman'])
        self.assertEqual(result['predicted_selection']['physical_regret_mean'], 10)
        self.assertEqual(result['predicted_selection']['physical_regret_worst'], 20)

    def test_average_tie_ranks_and_joint_permutation(self):
        vectors = [np.array(x) for x in ([1, 1, 3, 4], [4, 3, 2, 1], [0, 2, 4, 6])]
        a = compare_candidate_costs(*vectors)
        b = compare_candidate_costs(*(x[[2, 0, 3, 1]] for x in vectors))
        self.assertAlmostEqual(a['predicted_vs_physical_spearman'], 0.9486832980505138)
        self.assertAlmostEqual(a['predicted_vs_physical_spearman'], b['predicted_vs_physical_spearman'])
        self.assertEqual(a['predicted_selection']['physical_regret_mean'], b['predicted_selection']['physical_regret_mean'])

    def test_reject_invalid_vectors(self):
        for bad in ([np.nan, 1], [np.inf, 1], [1], [[1, 2]], [1, 2, 3]):
            with self.assertRaises(ValueError):
                compare_candidate_costs(bad, [1, 2], [1, 2])


if __name__ == '__main__':
    unittest.main()
