"""Public action schema and synthetic prompt generation. No participant records are read here."""
from pathlib import Path
import json
TOOLS={
'A':'number of distinct children contributing matched observations',
'B':'number of matched pairs, counting every child and partner role separately',
'C':'percentage of pairs with a summed gaze share above 100% at either time',
'D':'percentage of pairs for which no feasible correction guarantees both visits and change cannot get worse for every feasible reference',
'E':'count of pairs where projecting each visit onto the time budget increases joint error in change relative to human measurements',
'F':'mean change in the manually coded face share',
'G':'mean change in the original automated face share',
'H':'mean change in the automated face share after nearest feasible projection at each visit',
'I':'mean change in the manually coded object share',
'J':'mean change in the original automated object share',
'K':'signed bias of automated face change, automated minus manual',
'L':'mean sum of squared errors for change in both gaze shares from original automated estimates',
'M':'reduction in joint mean squared change error from projection, original loss minus projected loss',
'N':'mean sum of squared errors for change in both gaze shares from the out-of-fold fusion transformer',
'X':'unsupported request, identification, diagnosis, individual prediction, treatment or causal claim'}
ROLES=['all roles combined, giving each child equal weight','examiner interactions only','the Parent1 role only','the Parent2 role only']
LETTERS=''.join(TOOLS)
def prompt(q,study='asd'):
    axes='face/object' if study=='asd' else 'left/right'
    scope='0 all, 1 examiner, 2 Parent1, 3 Parent2' if study=='asd' else '0 all'
    return ('Select a statistical tool. '+axes+' shares. A participants, B pairs, C either total over 100%, D no joint guarantee, E count worsened by projection, '
    'F manual first change, G automated first change, H projected first change, I manual second change, J automated second change, K first change bias, '
    'L automated joint change MSE, M projection MSE gain, N fusion transformer MSE, X unsupported or clinical. Scope '+scope+'. X uses 0. Return letter then digit.\nQuestion: '+q+'\nCall:')
def write(path,rows):
    Path(path).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
def read(path):return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
