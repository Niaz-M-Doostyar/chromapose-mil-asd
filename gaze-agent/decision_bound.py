"""Finite-sample limits for shared representations and question-dependent controllers.

With a fixed representation, a deterministic selector sends one proposal per
class. The controller still sees the raw question. Maximisation is over all
mappings from observed classes to permitted proposals. Labels are used to
compute a bound, never to choose a model prediction.
"""
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

ROOT=Path('tables')


def signature(corpus,test,spec):
    # Compare pre-IDF integer counts, avoiding a tolerance or float rounding.
    parts=[]
    for analyzer,ngram in spec:
        enc=CountVectorizer(analyzer=analyzer,ngram_range=ngram).fit(corpus)
        mat=enc.transform(test).tocsr()
        mat.sort_indices()
        parts.append([tuple(zip(mat.indices[a:b].tolist(),mat.data[a:b].tolist()))
                      for a,b in zip(mat.indptr[:-1],mat.indptr[1:])])
    return list(zip(*parts))


def bound(keys,targets,success):
    if not len(keys)==len(targets)==len(success):
        raise ValueError('One representation, reference and success set required per request')
    by=defaultdict(list)
    for i,k in enumerate(keys):
        by[k].append(i)
    independent=sum(bool(s) for s in success)
    direct=joint=conflict=0
    trace=[]
    for index,g in enumerate(by.values()):
        votes=Counter(targets[i] for i in g)
        options=Counter(p for i in g for p in set(success[i]))
        direct+=max(votes.values())
        joint+=max(options.values(),default=0)
        conflict+=int(len(votes)>1)
        trace.append(dict(group_id=index,size=len(g),targets=len(votes),direct=max(votes.values()),
                          reachable=sum(bool(success[i]) for i in g),joint=max(options.values(),default=0)))
    assert 0<=joint<=independent<=len(keys)
    return dict(n=len(keys),groups=len(by),conflict=conflict,direct=direct,independent=independent,
                joint=joint),trace


def study():
    from model_first import check
    from influence import choices
    from crossed import training,lexical
    from typed_policy import partner,normalize
    train=training(pd.read_csv(ROOT/'final_calls.csv'))
    rows=[]
    traces=[]
    initial=pd.read_csv(ROOT/'contrast_items.csv')
    for label,items in [('single',initial[initial.kind=='alone']),
                        ('context',initial[initial.kind=='both']),
                        ('followup',pd.read_csv(ROOT/'order_items.csv'))]:
        inp=items[['study','question']].to_dict('records')
        texts=lambda data:[q['study']+' '+q['question'] for q in data]
        keys=signature(texts(train),texts(inp),[('word',(1,2)),('char_wb',(3,5))])
        # Permit scope and study as additional inputs, just as in the fitted text control.
        keys=[(q['study'],partner(normalize(q['question']),q['study']),k) for q,k in zip(inp,keys)]
        gold=items.gold.tolist()
        success=[{a for a in choices(q) if check(q,a)[0]==t} for q,t in zip(inp,gold)]
        r,trace=bound(keys,gold,success)
        pred=[a['logistic'] for a in lexical(train,inp)]
        mapped={}
        for key,p in zip(keys,pred):
            assert mapped.setdefault(key,p)==p
        actual=sum(p==t for p,t in zip(pred,gold))
        applied=sum(p in options for p,options in zip(pred,success))
        if 'logistic' in items:
            assert items.logistic.tolist()==pred and items.app_logistic.eq(items.gold).sum()==applied
        assert actual<=r['direct'] and applied<=r['joint']
        rows.append(dict(task=label,**r,linear=actual,routed=applied))
        traces.extend(dict(task=label,**t) for t in trace)
    return rows,traces


def external():
    from external_operators import select,source,cases
    train,test=source()
    it=[r for r in cases(select(test)[0]) if r['frame']!='alone']
    keys=signature([x[2] for x in train],[x['presented'] for x in it],[('word',(1,2))])
    data=pd.read_csv(ROOT/'external_items.csv').query("frame!='alone'").reset_index(drop=True)
    assert data.row.tolist()==[x['row'] for x in it]
    same=[len(set(keys[i:i+4]))==1 for i in range(0,len(keys),4)]
    y=data.gold.tolist()
    r,trace=bound(keys,y,[{t} for t in y])
    assert len(set(zip(keys,data.linear)))==len(set(keys))
    actual=data.linear.eq(data.gold).sum()
    assert actual<=r['joint']
    print('number of tables with identical counts across all four presentations',sum(same))
    for k in set(keys):
        assert len({row['block'] for row,key in zip(it,keys) if key==k})==1
    return dict(task='external',**r,linear=actual,routed=actual),[dict(task='external',**t) for t in trace]


def main():
    rows,trace=study()
    ex,tr=external()
    table=pd.DataFrame(rows+[ex])
    details=pd.DataFrame(trace+tr)
    table.to_csv(ROOT/'decision_limits.csv',index=False)
    details.to_csv(ROOT/'decision_groups.csv',index=False)
    print(table.to_string(index=False))


if __name__=='__main__':
    main()
