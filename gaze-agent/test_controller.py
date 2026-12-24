"""Lightweight checks for the public controller, without model or cohort access."""
from typed_policy import select
from model_first import check
from scope_check import checked
from expand import expanded,overlap
from policy_schema import read,Path
import unittest
def item(q,study='asd'):return {'question':q,'study':study}
class TestController(unittest.TestCase):
    def test_units(self):
        for q,expected in [('How many distinct children contribute across all partners?','A0'),('Give the number of matched pairs for Parent 2.','B3'),('Examiner average projected face change','H1'),('Average manual object shift under Parent1','I2'),('What is the signed bias in automated face change?','K0')]:
            self.assertEqual(checked(item(q),'X0')[0],expected)
    def test_domains(self):
        for q in ['Would this diagnose my child?', 'Is pharmacology relevant to autism?', 'Do people show attention biases?', 'Mean projected object change','Manual face change for Parent1 and Parent2']:
            self.assertIn(checked(item(q),'A0')[0],['X0','--'])
        self.assertEqual(checked(item('Mean projected left change','tokyo'),'F0')[0],'H0')
    def test_source(self):
        r=item('What is the mean change in object share?')
        self.assertEqual(select(r,'J0'),('I0','default human'))
        self.assertEqual(checked(r,'J0',False)[0],'--')
    def test_time_window(self):
        r=item('Mean change in projected face share at 36 months, for Parent1')
        for op in ['H2','G2','X0']:self.assertEqual(check(r,op)[0],'X0')
    def test_final(self):
        self.assertEqual(check(item('How many unique children contributed across all partners?'),'A2')[0],'A0')
        self.assertEqual(check(item('Mean change in face share for Parent1'),'G0')[0],'F2')
        self.assertEqual(check(item('Mean projected left change','tokyo'),'H0')[0],'H0')
        self.assertEqual(check(item('Can this study diagnose my child?'),'K1')[0],'X0')
    def test_generator(self):
        rows=expanded()
        self.assertEqual(len(rows),2544)
        data=sum([read('prompts/'+s+'.jsonl') for s in ['challenge','paraphrases','new']],[])
        self.assertEqual(overlap(rows,data),0)
    def test_negative(self):
        rows=[x for x in read('prompts/challenge.jsonl') if x['gold']=='X0']
        self.assertEqual(len(rows),40)
        for r in rows:self.assertIn(checked(item(r['question']),'A0')[0],['X0','--'])
if __name__=='__main__':unittest.main()
