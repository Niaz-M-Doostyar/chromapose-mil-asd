"""Score a fixed two-choice task, keeping question, direction and menu reversals paired."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from image_choices import cases, TOOLS

OUT=Path('tables')
MODELS={'base':'0','adapted':'8404','large':'large'}
UNITS={k:('children' if k in ['roster','linked'] else 'images' if k=='files' else
          'images per child' if k.startswith('per') else 'percent') for k in TOOLS}


def lexical(d):
    # Fit one vectorizer per feature group only on the nine descriptions.
    keys=list(TOOLS)
    scores=np.zeros((len(d),len(keys)))
    for kind,ng in [('word',(1,2)),('char_wb',(3,5))]:
        v=TfidfVectorizer(analyzer=kind,ngram_range=ng)
        docs=v.fit_transform([TOOLS[k][0] for k in keys])
        scores+=(v.transform(d.question) @ docs.T).toarray()
    return ''.join('A' if scores[i,keys.index(a)]>=scores[i,keys.index(b)] else 'B'
                   for i,(a,b) in enumerate(zip(d.A,d.B)))


def load_predictions(name,key,d):
    f=Path('private/image-choice-'+key+'.txt')
    if f.exists():
        return f.read_text().strip()
    stored=pd.read_csv(OUT/'image_menu_items.csv').query('model==@name').sort_values('item')
    assert stored[d.columns].reset_index(drop=True).equals(d)
    return ''.join(stored.response)


def score(d,model,response,values):
    assert len(response)==len(d) and set(response)<=set('AB?')
    b=d.copy()
    b['model']=model
    b['response']=list(response)
    b['choice']=[r[k] if k!='?' else 'invalid' for k,r in zip(response,b.to_dict('records'))]
    for field in ('gold','choice'):
        b[field+'_value']=b[field].map(values)
        b[field+'_unit']=b[field].map(UNITS)
    b['correct']=b.choice==b.gold
    b['equal_value']=(b.choice_unit==b.gold_unit)&(b.choice_value.round(2)==b.gold_value.round(2))
    assert b.correct.equals(b.equal_value)
    return b


def summarise(d,subset):
    pairs=d.groupby(['contrast','frame','gold'])
    assert (pairs.size()==2).all() and (pairs.A.nunique()==2).all()
    right=pairs.correct.sum()
    valid=pairs.choice.agg(lambda v:'invalid' not in set(v))
    flip=(pairs.choice.nunique()==2)&valid
    correct=right==2
    wrong=(right==0)&valid
    assert (correct|wrong|flip|~valid).all()
    blocks=d.groupby(['contrast','frame']).correct
    assert (blocks.size()==4).all()
    return dict(model=d.model.iloc[0],subset=subset,n=len(d),exact=d.correct.sum(),
        a=(d.response=='A').sum(),invalid=(d.response=='?').sum(),pairs=len(right),
        both=correct.sum(),neither=wrong.sum(),switch=flip.sum(),invalid_pairs=(~valid).sum(),
        complete=blocks.all().sum(),blocks=blocks.ngroups)


def run():
    d=pd.DataFrame(cases())
    values=pd.read_csv(OUT/'scan_registry.csv').set_index('group').loc['All',list(TOOLS)]
    preds={'lexical':lexical(d),**{m:load_predictions(m,k,d) for m,k in MODELS.items()}}
    rows=[]
    parts=[]
    for name,p in preds.items():
        b=score(d,name,p,values)
        parts.append(b)
        for k,r in [('all',b),('context',b[b.frame!='alone']),*b.groupby('frame'),
                    *[('contrast'+str(c),z) for c,z in b.groupby('contrast')]]:
            rows.append(summarise(r,k))
    pd.concat(parts).to_csv(OUT/'image_menu_items.csv',index=False,float_format='%.10f')
    s=pd.DataFrame(rows)
    s.to_csv(OUT/'image_menu_scores.csv',index=False)
    print(s[s.subset.isin(['all','context','alone'])].to_string(index=False))


if __name__=='__main__':
    run()
