import unittest
import numpy as np
from src.features import frame_features,sequence_features,names
from src.training_data import split

class PipelineTest(unittest.TestCase):
    def raw(self):
        rng=np.random.default_rng(10)
        return np.r_[rng.uniform(.2,.8,126),1,1].astype(np.float32)

    def test_shapes(self):
        raw=self.raw()
        self.assertEqual(frame_features(raw,"coordinates").shape,(128,))
        advanced=frame_features(raw)
        self.assertEqual(len(advanced),len(names()))
        self.assertEqual(len(advanced),217)
        seq=np.stack([raw]*30)
        self.assertEqual(sequence_features(seq).shape,(30,442))
        self.assertEqual(sequence_features(seq,"coordinates").shape,(30,128))
        self.assertTrue(np.isfinite(sequence_features(seq)).all())

    def test_absent_hands(self):
        self.assertTrue(np.all(frame_features(np.zeros(128))==0))
        self.assertTrue(np.isfinite(sequence_features(np.zeros((30,128)))).all())

    def test_motion_preserved(self):
        a=self.raw(); b=a.copy()
        b[:126].reshape(2,21,3)[:,:,0]+=.10
        np.testing.assert_allclose(frame_features(a),frame_features(b),atol=2e-6)
        seq=sequence_features(np.stack([a,b]))
        self.assertGreater(float(np.abs(seq[1,-8:]).sum()),.1)

    def test_participant_split(self):
        y=np.tile(["A","B"],5*4)
        g=np.repeat(["P001","P002","P003","P004"],10)
        a,v,t,policy=split(y,g)
        self.assertEqual(policy,"participant-disjoint")
        for x,z in ((a,v),(a,t),(v,t)):
            self.assertFalse(set(g[x])&set(g[z]))
        for x in (a,v,t): self.assertEqual(set(y[x]),{"A","B"})

    def test_demo_warning(self):
        y=np.tile(["A","B"],30); g=np.repeat(["P001"],len(y))
        with self.assertRaises(ValueError): split(y,g)
        self.assertIn("DEMO",split(y,g,True)[3])

if __name__=="__main__": unittest.main()
