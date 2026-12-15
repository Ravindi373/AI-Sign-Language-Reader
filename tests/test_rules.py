import unittest
import numpy as np
from src import config as c
from src.features import frame_features,sequence_features,names
from src.gesture_rules import HINTS
from src.rule_based_recognition import geometry_vector,geometry_names,rule_scores,fuse,choose_weight

def hands(contact=4):
    """Synthetic landmarks, not an image or real validated sign."""
    p=np.zeros((2,21,3),np.float32)
    p[0,0]=[.3,.6,0]
    for base,x in zip((1,5,9,13,17),(.18,.25,.31,.37,.43)):
        for i in range(4):
            p[0,base+i]=[x,.52-i*.065,0]
    p[1,0]=[.7,.7,0]
    for base,x in zip((1,5,9,13,17),(.64,.68,.72,.76,.80)):
        for i in range(4):
            p[1,base+i]=[x,.65-i*.025,0]
    p[1,5:9]=np.linspace([.67,.60,0],p[0,contact],4)
    return np.r_[p.ravel(),1.,1.].astype(np.float32)

class RuleTest(unittest.TestCase):
    def test_features(self):
        raw=hands()
        self.assertEqual(len(geometry_names()),72)
        self.assertEqual(len(set(names("sign"))),289)
        self.assertEqual(frame_features(raw,"sign").shape,(289,))
        np.testing.assert_array_equal(frame_features(raw,"sign")[:217],frame_features(raw,"advanced"))
        self.assertEqual(sequence_features(np.stack([raw]*30),"sign").shape,(30,586))
        self.assertTrue(np.isfinite(geometry_vector(raw)).all())
        self.assertTrue(np.all(frame_features(np.zeros(128),"sign")==0))
    def test_rules_all_letters_mirrored(self):
        classes=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        self.assertEqual(set(HINTS),set(classes))
        raw=hands()
        evidence=rule_scores(raw,classes)
        self.assertTrue(np.all((0<=evidence)&(evidence<=1)))
        swapped=np.r_[raw[:126].reshape(2,63)[::-1].ravel(),1,1]
        np.testing.assert_allclose(rule_scores(swapped,classes),evidence,atol=1e-6)
        np.testing.assert_allclose(rule_scores(np.stack([raw]*3),classes,"dynamic"),evidence,atol=1e-6)
    def test_contact_distinguishes_vowels(self):
        classes=list("AEIOU")
        for letter,tip in zip(classes,(4,8,12,16,20)):
            evidence=rule_scores(hands(tip),classes)
            self.assertEqual(classes[int(np.argmax(evidence))],letter)
    def test_fusion(self):
        classes=["A","E","I","UNKNOWN"]
        prob=np.array([.44,.39,.07,.10])
        evidence=np.array([0.,1.,1.,.5])
        r=fuse(prob,evidence,classes,1.)
        self.assertEqual(classes[r.argmax()],"E")
        self.assertAlmostEqual(r.sum(),1.)
        self.assertAlmostEqual(r[-1],prob[-1])
        self.assertAlmostEqual(r[2],prob[2])
        np.testing.assert_array_equal(fuse(prob,evidence,classes,0.),prob)
        unknown=np.array([.2,.2,.1,.5])
        np.testing.assert_array_equal(fuse(unknown,evidence,classes,1.5),unknown)
    def test_weight_calibrates_and_ties_prefer_zero(self):
        p=np.array([[.52,.48],[.48,.52]])
        e=np.array([[0,1],[1,0]])
        w,score=choose_weight(p,e,["A","E"],["E","A"])
        self.assertGreater(w,0.)
        self.assertEqual(score,1.)
        self.assertEqual(choose_weight(p,e,["A","E"],["A","E"])[0],0.)

if __name__=="__main__": unittest.main()
