"""Artificial checks for matched field selection. No benchmark or study files needed."""
import unittest
import pandas as pd
from external_operators import select,cases,task
from external_scores import analyse


class Roles(unittest.TestCase):
    def setUp(self):
        tiny=[(0,'first','a',0),(1,'first','b',3),(2,'second','c',4),(3,'second','d',1),
              (4,'third','e',4),(5,'third','f',4),(6,'fourth','g',2),(7,'fourth','G',5)]
        pairs,n=select(tiny)
        self.assertEqual(n,2)
        self.assertEqual(select(tiny[::-1])[0],pairs)
        self.d=pd.DataFrame(cases(pairs))

    def test_blind(self):
        for row in self.d.to_dict('records'):
            self.assertEqual(task(row),task(dict(presented=row['presented'])))
            self.assertEqual('Background:' in row['presented'],row['frame']!='alone')

    def test_first_text(self):
        v=self.d
        v['z']=v.gold.where(v.frame!='last',v.other)
        r=analyse(v,'test','z')
        self.assertEqual((r['exact'],r['foil'],r['complete'],r['flips']),(4,4,0,4))
        self.assertEqual((r['lower'],r['difference'],r['upper']),(-50,-50,-50))

    def test_unchanged(self):
        v=self.d
        v['z']=v.gold
        r=analyse(v,'perfect','z')
        self.assertEqual((r['both_alone'],r['kept'],r['complete'],r['difference']),(2,2,2,0))
        v['z']=v.other
        r=analyse(v,'inverted','z')
        self.assertEqual((r['exact'],r['foil'],r['kept'],r['flips']),(0,8,0,0))

    def test_paired(self):
        v=self.d
        v['z']=v.gold.where(v.block.eq(1)|v.frame.eq('alone'),5)
        r=analyse(v,'partial','z')
        self.assertEqual((r['kept'],r['neither'],r['lost'],r['acquired']),(1,4,1,0))
        self.assertEqual((r['lower'],r['difference'],r['upper']),(-100,-50,0))



class DecisionBound(unittest.TestCase):
    def test_controller_reads_text(self):
        from decision_bound import bound
        r,_=bound(['a','a'],['P','Q'],[{'X'},{'X'}])
        self.assertEqual((r['direct'],r['independent'],r['joint']),(1,2,2))
        r,_=bound(['a','a'],['P','Q'],[{'X'},{'Y'}])
        self.assertEqual((r['direct'],r['independent'],r['joint']),(1,2,1))
        r,_=bound(['a','a'],['P','Q'],[set(),set()])
        self.assertEqual((r['direct'],r['independent'],r['joint']),(1,0,0))

    def test_enumerated_maps(self):
        from itertools import product
        from decision_bound import bound
        reps=['a','a','b','a','c']
        for sizes in product(range(4),repeat=len(reps)):
            success=[set(k for k in range(2) if v&(1<<k)) for v in sizes]
            r,_=bound(reps,['X','Y','Y','X','X'],success)
            mappings=[dict(zip('abc',p)) for p in product(range(2),repeat=3)]
            exhaustive=max(sum(f[t] in s for t,s in zip(reps,success)) for f in mappings)
            self.assertEqual(r['joint'],exhaustive)


if __name__=='__main__':
    unittest.main()
