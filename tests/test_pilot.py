import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research'))
import pilot
class PilotTests(unittest.TestCase):
    def test_seed(self):
        np.testing.assert_array_equal(pilot.synthetic()['y'],pilot.synthetic()['y'])
    def test_leakage_guard(self):
        d=pilot.synthetic()
        with self.assertRaises(AssertionError):pilot.predict(d,np.arange(10),np.array([10]),'calendar_poisson')
    def test_prediction(self):
        d=pilot.synthetic();p=pilot.predict(d,np.arange(100),np.arange(108,112),'signal_poisson');self.assertEqual(len(p),4);self.assertTrue(np.all(p>0))
    def test_lock_gap(self):
        self.assertLessEqual(pilot.DEV_END-1+pilot.DELAY,pilot.TEST_START)
    def test_metrics(self):
        m=pilot.metrics(np.array([2,3]),np.array([2.,3.]));self.assertEqual(m['mae'],0);self.assertTrue(np.isfinite(m['nll']))
if __name__=='__main__':unittest.main()
