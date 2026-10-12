import importlib.util
from pathlib import Path
import unittest

base=Path(__file__).resolve()
source=base.parents[1]/'scripts/eval_cube_cpu.py'
spec=importlib.util.spec_from_file_location('eval_cube_cpu',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class GoalEndpointTests(unittest.TestCase):
    def test_inclusive_matches_swm_010_goal_row(self):
        # SWM 0.1.1 world.py loads start..start+goal_offset+1, last row is the goal.
        start,offset=7,25
        rows=list(range(start,start+offset+1))
        self.assertEqual(rows[-1]-start,m.goal_step_offset('inclusive'))

    def test_native_matches_swm_006_half_open_slice(self):
        # SWM 0.0.6 world.py loads [start, start+goal_offset), last row is the goal.
        start,offset=7,25
        rows=list(range(start,start+offset))
        self.assertEqual(rows[-1]-start,m.goal_step_offset('native'))

    def test_unknown_endpoint_rejected(self):
        with self.assertRaises(ValueError):
            m.goal_step_offset('final')


if __name__=='__main__':
    unittest.main()
