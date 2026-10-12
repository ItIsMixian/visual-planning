import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec=importlib.util.spec_from_file_location('bank',Path(__file__).resolve().parents[1]/'scripts/prepare_cube_attribution.py')
bank=importlib.util.module_from_spec(spec);spec.loader.exec_module(bank)


class BankTests(unittest.TestCase):
    def test_scene_rng_independent_of_partition_and_order(self):
        replays=np.linspace(-1,1,2*6*25*5,dtype=np.float32).reshape(2,6,25,5)
        expert=np.ones((2,25,5),dtype=np.float32)
        together=bank.make_bank(replays,expert,[17,29])
        separately=np.concatenate([bank.make_bank(replays[i:i+1],expert[i:i+1],[s]) for i,s in enumerate([17,29])])
        np.testing.assert_array_equal(together,separately)
        np.testing.assert_array_equal(together[:, :6],replays)
        np.testing.assert_array_equal(together[:,-1],expert)
        self.assertTrue((abs(together)<=1).all())
        self.assertEqual(together.shape,(2,16,25,5))


if __name__=='__main__':unittest.main()
