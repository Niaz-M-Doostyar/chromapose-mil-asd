"""Data-free checks of the menu, measurement unit and spatial simulation."""
import unittest
import numpy as np
import pandas as pd
from measure_scanpaths import shifted_centres,CT
from image_choices import TOOLS,cases,prompts
from score_images import score,summarise
from cohort_recheck import metrics


class VisualTest(unittest.TestCase):
    def setUp(self):
        self.items=pd.DataFrame(cases())
        self.values={name:i for i,name in enumerate(TOOLS)}

    def test_orders(self):
        self.assertEqual(len(set(prompts())),120)
        self.assertEqual(len(set(self.items.question)),57)
        s=self.items.groupby(['contrast','frame'])
        self.assertTrue((s.size()==4).all())
        self.assertTrue((s.gold.nunique()==2).all())
        for _,q in self.items.groupby(['contrast','question']):
            self.assertListEqual(list(q.A),list(q.B)[::-1])
            self.assertEqual(q.gold.nunique(),1)

    def test_constant_letter(self):
        r=summarise(score(self.items,'dummy','A'*120,self.values),'all')
        self.assertEqual((r['exact'],r['both'],r['switch'],r['complete']),(60,0,60,0))

    def test_perfect_and_invalid(self):
        labels=''.join('A' if a==b else 'B' for a,b in zip(self.items.A,self.items.gold))
        r=summarise(score(self.items,'dummy',labels,self.values),'all')
        self.assertEqual((r['exact'],r['both'],r['switch'],r['complete']),(120,60,0,30))
        r=summarise(score(self.items,'dummy','?'+labels[1:],self.values),'all')
        self.assertEqual((r['exact'],r['both'],r['invalid'],r['complete']),(119,59,1,29))

    def test_shifts(self):
        m=np.random.default_rng(814).random((60,80))
        m/=m.sum()
        v=shifted_centres(m)
        self.assertAlmostEqual(v.mean(),.25)
        for i,j in [(0,0),(15,20),(9,53),(59,79),(32,38)]:
            self.assertAlmostEqual(v[i,j],np.roll(m,(15-i,20-j),axis=(0,1))[CT].sum())

    def test_paired_units(self):
        x=('dummy','all','test',[0,0,1,2],[-1,-1,2,0],[1,1,3,0])
        a=metrics(*x)
        b=metrics(*x,weight='record')
        self.assertAlmostEqual(a['bias'],1)
        self.assertAlmostEqual(b['bias'],1.25)
        self.assertEqual((a['different_sign'],a['zero_in_either'],a['people']),(1,1,3))


if __name__=='__main__':
    unittest.main()
