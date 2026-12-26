"""Checks on synthetic inputs only. No weights, network, results or study files."""
from collections import Counter
import itertools
import unittest
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from contrast import make
from context_order import cases
from audit_tables import evaluate
from influence import choices
from model_first import check


class PairedAudit(unittest.TestCase):
    def test_symmetric_questions(self):
        rows = make()
        for start in range(0,len(rows),4):
            a,x,b,y = rows[start:start+4]
            self.assertEqual((a['gold'],b['gold']),(y['foil'],x['foil']))
            self.assertEqual((a['gold'],b['gold']),(x['gold'],y['gold']))
            self.assertNotEqual(a['gold'],b['gold'])
            self.assertEqual(x['study'],y['study'])
            self.assertEqual(x['gold'][1],y['gold'][1])
            for mode,limits in [('word',(1,2)),('char_wb',(3,5))]:
                encode = TfidfVectorizer(analyzer=mode,ngram_range=limits).build_analyzer()
                self.assertEqual(Counter(encode(x['question'])),Counter(encode(y['question'])))

    def test_coverage_of_cells(self):
        rows = cases()
        self.assertEqual(4,len(set((r['position'],r['cue']) for r in rows)))
        self.assertEqual(Counter({k:4 for k in {r['parent'] for r in rows}}),
                         Counter(r['parent'] for r in rows))
        for i in range(0,len(rows),2):
            a,b = rows[i:i+2]
            self.assertEqual(a['gold'],b['foil'])
            self.assertEqual(a['foil'],b['gold'])

    def test_repeated_outcome_bound(self):
        # Exhaust all constant calls, distinct calls, wrong answers and non-releases.
        reg = {('asd',k):dict(unit='count',value=v)
               for k,v in [('A0',3),('B0',3),('E0',0)]}
        for a,b in itertools.product(['A0','B0','E0','X0','--'],repeat=2):
            rows = pd.DataFrame(dict(block=[0,0],study=['asd','asd'],gold=['A0','B0'],call=[a,b]))
            score = evaluate(rows,'call',reg)
            self.assertEqual(score['correct'],int(a=='A0')+int(b=='B0'))
            self.assertEqual(score['numeric'],sum(k in ('A0','B0') for k in (a,b)))
            self.assertLessEqual(score['correct'],score['pair_bound'])
            self.assertEqual(score['correct']+score['wrong']+score['withheld'],2)

    def test_unreachable_counts(self):
        for r in cases():
            if r['gold'][0]!='B':
                continue
            q = {k:r[k] for k in ('study','question')}
            self.assertEqual({check(q,k)[0] for k in choices(q)}, {r['foil']})


if __name__=='__main__':
    unittest.main()
