"""Fit the held-table aggregation benchmark, or rescore its anonymous archived codes."""
from pathlib import Path
import collections,json,sys
import numpy as np
import pandas as pd
from external_operators import select,source,cases,LABELS,CACHE,ROOT,task

METHODS=['majority','linear','field','base','base_field']
SEED=29114


def predict():
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    from threadpoolctl import threadpool_limits
    train,test=source()
    trids,teids=({r[1] for r in rr} for rr in (train,test))
    assert not trids&teids
    chosen,total=select(test)
    raw=cases(chosen)
    assert json.loads((CACHE/'prompts.json').read_text())==[task(k) for k in raw]
    labels=[r[3] for r in train]
    top=collections.Counter(labels).most_common(1)[0][0]
    with threadpool_limits(limits=1):
        enc=TfidfVectorizer(ngram_range=(1,2))
        matrix=enc.fit_transform([r[2] for r in train])
        model=LogisticRegression(C=1,solver='lbfgs',max_iter=600,tol=1e-5)
        model.fit(matrix,labels)
        assert np.all(model.n_iter_<600)
        infer=lambda qs:model.predict(enc.transform(qs))
        full=infer([r[2] for r in test])
        fold=infer([r['presented'] if r['frame']!='alone' else r['question'] for r in raw])
    d=pd.DataFrame(raw)
    d['majority']=top
    d['linear']=fold
    d['field']=full[d.row]
    raw_train={' '.join(r[2].casefold().split()) for r in train}
    d['seen']=[int(' '.join(t.casefold().split()) in raw_train) for t in d.question]
    d['base']=json.loads((CACHE/'calls.json').read_text())
    d['base_field']=d.groupby(['block','direction']).base.transform('first')
    assert all(d[d.frame=='alone'].linear==d[d.frame=='alone'].field)
    d=d.drop(columns=['question','context','presented'])
    d.to_csv(ROOT/'external_items.csv',index=False)
    y=np.array([r[3] for r in test])
    counts=[]
    for i,k in enumerate(LABELS):
        mask=(y==i)
        counts.append(dict(code=i,op=k,train=labels.count(i),test=int(mask.sum()),
              correct=int((full[mask]==i).sum()),majority=int(mask.sum() if top==i else 0),
              tables_train=len(trids),tables_test=len(teids),common_tables=len(trids&teids),eligible=total,
              sampled=len(chosen)))
    pd.DataFrame(counts).to_csv(ROOT/'external_inventory.csv',index=False)


def analyse(d,subset,method):
    pair=d.sort_values(['block','direction'])
    alone=pair[pair.frame=='alone']
    first=pair[pair.frame=='first']
    last=pair[pair.frame=='last']
    def ordered(f,k):
        return f[k].to_numpy().reshape(-1,2)
    y=ordered(alone,'gold')
    for f in (first,last):
        np.testing.assert_array_equal(y,ordered(f,'gold'))
        np.testing.assert_array_equal(y[:,::-1],ordered(f,'other'))
    a=ordered(alone,method)
    b=ordered(first,method)
    c=ordered(last,method)
    n=len(y)
    assert n>0 and (y[:,0]!=y[:,1]).all()
    all_calls=np.stack((b,c),axis=2)
    correct=all_calls==y[:,:,None]
    opp=all_calls==y[:,::-1,None]
    own=a==y
    initially=own.all(axis=1)
    complete=correct.all(axis=(1,2))
    changes=(correct.mean(axis=(1,2))-own.mean(axis=1))*100
    inds=np.random.default_rng(SEED).integers(0,n,(20000,n))
    lo,hi=np.percentile(changes[inds].mean(axis=1),[2.5,97.5])
    return dict(subset=subset,method=method,tables=n,n_alone=2*n,alone=own.sum(),
        n_context=4*n,exact=correct.sum(),foil=opp.sum(),neither=(~(opp|correct)).sum(),
        both_alone=initially.sum(),complete=complete.sum(),kept=(initially&complete).sum(),
        lost=(initially&~complete).sum(),acquired=(~initially&complete).sum(),
        first=(b==y).sum(),last=(c==y).sum(),flips=(b!=c).sum(),
        difference=changes.mean(),lower=lo,upper=hi)


def run():
    d=pd.read_csv(ROOT/'external_items.csv')
    assert d.groupby('block').size().eq(6).all()
    assert d.groupby(['block','direction','frame']).size().eq(1).all()
    assert d.groupby('block').row.nunique().eq(2).all()
    assert d.row.nunique()==2*d.block.nunique()
    assert d[METHODS+['gold','other']].isin(range(6)).all().all()
    assert (d.groupby(['block','direction']).field.nunique()==1).all()
    assert (d.groupby(['block','direction']).base_field.nunique()==1).all()
    df=[]
    for key,q in [('all',d),('aggregate_only',d[d.groupby('block').gold.transform('min')>0]),
                  ('unseen',d[d.groupby('block').seen.transform('max')==0])]:
        if not len(q):
            continue
        for model in METHODS:
            df.append(analyse(q,key,model))
    out=pd.DataFrame(df)
    out.to_csv(ROOT/'external_scores.csv',index=False,float_format='%.8f')
    print(out[out.subset!='unseen'].round(2).to_string(index=False))
    dd=pd.read_csv(ROOT/'external_inventory.csv')
    print(dd.to_string(index=False))
    print('full evaluation',dd.test.sum(),dd.correct.sum(),dd.majority.sum())
    print('selected texts matching train',d.seen.sum()//3)


if __name__=='__main__':
    if sys.argv[1:]==['fit']:
        predict()
    run()
