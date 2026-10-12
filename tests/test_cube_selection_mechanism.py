import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('mechanism', Path(__file__).resolve().parents[1]/'scripts/analyze_cube_selection_mechanism.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


class MechanismTests(unittest.TestCase):
    def rows(self, p=(1,2), a=(5,1)):
        return [dict(scene=1,candidate=n,step=h,predicted_goal_cost=p[i],actual_goal_cost=a[i],
                     actual_distance_m=d,endpoint_success=d<=.04,prediction_error=10)
                for i,(n,d) in enumerate([('bad',.1),('good',.02)]) for h in m.HORIZONS]

    def test_optimism_only_correction_and_pair_identity(self):
        s=m.scene_analysis(self.rows())
        self.assertEqual(s['group'],'prediction_failure_realized_success')
        self.assertEqual(s['pairs'][0]['pattern'],'bad_optimistic_good_pessimistic')
        choices=s['horizons']['25']['selections']
        self.assertEqual(choices['correct_optimism']['success'],1)
        self.assertEqual(choices['correct_pessimism']['success'],.5)
        self.assertEqual(s['pairs'][0]['first_observed_reversal'],5)

    def test_good_pessimism_can_cause_failure_without_bad_optimism(self):
        s=m.scene_analysis(self.rows(p=(6,9),a=(5,1)))
        choices=s['horizons']['25']['selections']
        self.assertEqual(choices['correct_optimism']['success'],0)
        self.assertEqual(choices['correct_pessimism']['success'],1)
        self.assertEqual(s['pairs'][0]['pattern'],'both_pessimistic')

    def test_true_score_residual_is_not_prediction_rescue(self):
        s=m.scene_analysis(self.rows(p=(1,2),a=(1,3)))
        self.assertEqual(s['group'],'both_fail_covered')
        self.assertIsNone(s['pairs'][0]['first_observed_reversal'])

    def test_ties_are_not_broken_by_physical_success(self):
        s=m.scene_analysis(self.rows(p=(1,1)))
        self.assertEqual(s['group'],'mixed_tie')
        self.assertEqual(s['horizons']['25']['selections']['predicted']['success'],.5)

    def test_duplicate_and_missing_rejected(self):
        rows=self.rows()
        with self.assertRaises(ValueError):m.scene_analysis(rows+[rows[0]])
        with self.assertRaises(ValueError):m.scene_analysis(rows[:-1])

    def test_oracle_corrections_do_not_need_outcome_labels(self):
        s=m.oracle_scores([1,9],[5,1])
        np.testing.assert_array_equal(s['correct_optimism'],[5,9])
        np.testing.assert_array_equal(s['correct_pessimism'],[1,1])


if __name__=='__main__':unittest.main()
