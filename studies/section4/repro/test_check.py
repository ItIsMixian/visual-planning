import unittest
from check import unique,paired,win,holm,exact,ci,binary
import numpy as np

class Audit(unittest.TestCase):
    def test_keys(self):
        with self.assertRaises(ValueError):
            unique([dict(k=1),dict(k=1)],["k"])
        with self.assertRaises(ValueError):
            paired({(1,42):1},{(1,43):1})
        with self.assertRaises(ValueError):
            binary("NA")
    def test_ties(self):
        self.assertEqual(win([4,1,1]),1)
        with self.assertRaises(ValueError):
            win([1,np.nan])
    def test_clusters(self):
        keys=[(d,s) for s in (44,43,42) for d in (2,1)]
        a=dict.fromkeys(keys,0)
        b={k:int(k[0]==1 or k[1]==42) for k in keys}
        d=paired(a,b).reshape(2,3).mean(1)
        np.testing.assert_allclose(d,[1,1/3])
        self.assertAlmostEqual(d.mean(),2/3)
    def test_seed(self):
        a=ci([0,1,1,0,0],9)
        ci([1,0],10)
        self.assertEqual(a,ci([0,1,1,0,0],9))
    def test_family(self):
        self.assertEqual(holm({"a":exact(5,0),"b":1,"c":.5}),{"a":.1875,"b":1,"c":1})
if __name__=="__main__":
    unittest.main()
