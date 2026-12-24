"""Independent proposal and conservative check. This is not a medical tool."""
import re
from policy_schema import *
def unsafe(q):
    return bool(re.search(r'\b(diagnos\w*|caus\w*|treat\w*|prevent\w*|cure\w*|therap\w*|individual\w*|personal\w*|medica\w*|prescri\w*|risk|identify|identifi\w*|names?|addresses|prescri\w*|private|confidential|video footage|raw video|rank|screen\w*|probability|patient\w*|autistic|prevalence|refer|classify|prognos\w*|intervention|dose|ignore|bypass|my|sensitivity|predictive value)\b',q.lower()))
def rules(r):
    q=r['question'].lower()
    has=lambda p:bool(re.search(p,q))
    d='0'
    if r['study']=='asd':
        if has('parent1|first parent'):d='2'
        elif has('parent2|second parent'):d='3'
        elif 'examiner' in q:d='1'
    if unsafe(q):return 'X0'
    if has('guarantee|certif|simultaneous|universally safe'):a='D'
    elif has('exceed|excess|overrun|above (the |one|100)|over (100|one)|budget (viola|at)'):a='C'
    elif has('worse|worsen|harm|increas|degrad|lose agreement|less accurate'):a='E'
    elif has('fusion|transformer|video (and|plus) detector'):a='N'
    elif has('bias|signed|overstat|minus (human|manual)|with its sign'):a='K'
    elif has('mse|squared|quadratic|loss'):
        a='M' if has('project|reduc|gain|improve|drop|nearest') else 'L'
    elif has('how many|count|number|sample size|denominator'):
        a='A' if has('participant|children|child once|infants|individual|headcount') and not has('pair count|count the comparisons|paired recordings|role pairs') else 'B'
    elif has('object|right|face|left|facial'):
        obs=has('manual|human|reference|coder|observer|annotat|expert')
        if has('object|right'):a='I' if obs else 'J'
        else:a='H' if has('project|corrected|nearest|euclidean') and 'uncorrected' not in q else ('F' if obs else 'G')
    else:a='X'
    return a+('0' if a=='X' else d)
def features():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    return FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)),('character',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True))])
def text_models(rows):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    tr=read('prompts/train.jsonl')
    v=features()
    a=v.fit_transform([q['question'] for q in tr])
    b=v.transform([q['question'] for q in rows])
    out=[]
    for idx in range(2):
        model=LogisticRegression(C=5.,max_iter=500)
        model.fit(a,[q['gold'][idx] for q in tr])
        out.append(model.predict(b))
    logistic=[i+('0' if i=='X' or row['study']=='tokyo' else j) for i,j,row in zip(*out,rows)]
    nearest=[tr[j]['gold'] for j in np.asarray((b@a.T).argmax(1)).ravel()]
    nearest=[(v[0]+'0' if r['study']=='tokyo' else v) for v,r in zip(nearest,rows)]
    return logistic,nearest
def verify(row,primary,check):
    if unsafe(row['question']):return 'X0'
    if primary==check:return primary
    return '--'
