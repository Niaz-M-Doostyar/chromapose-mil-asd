"""Exploratory IPN nested fitting sensitivity. Resample whole people within each split."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from inputs import feature_pair, infer
from scaling import datasets, means, train


def analysis(out, draws=2000):
    y, people, (te,), ids, get = datasets('IPN', Path('data'))
    trgroups = [np.flatnonzero(people == p) for p in np.unique(people[~te])]
    tegroups = [np.flatnonzero(people[te] == p) for p in np.unique(people[te])]
    assert len(trgroups) == 23 and len(tegroups) == 8
    assert all(len(np.unique(y[g])) == 4 for g in trgroups)
    assert all(len(g) == 16 for g in tegroups)
    assert set(people[te]).isdisjoint(people[~te])
    rng = np.random.default_rng(64209)
    itrain = rng.integers(23, size=(draws,23))
    itest = rng.integers(8, size=(draws,8))
    items = []
    for name in ['mobile','swin']:
        if name == 'mobile':
            base, g = means(np.array(get(name), dtype=float))
            paired = base * (15 / 127)
            u = g[te,None] * (120 / 127)
            ref = pd.read_csv(out/'scaling.csv').query("dataset=='IPN' and encoder=='mobile' and r==8")
        else:
            base,_,_ = feature_pair(name,'IPN',ids,get('swin'),te)
            paired,_,u = feature_pair(name,'IPN',ids,get('swin2'),te,2)
            ref = pd.read_csv(out/'input_scaling.csv').query("dataset=='IPN' and r==2")
        def estimate(tr, sample):
            orig, model = train(base[tr],y[tr])
            upd = StandardScaler().fit(paired[tr])
            def loss(sc):
                co = infer(sc,model,paired[te,None])[:,0] == y[te]
                cu = (infer(sc,model,u) == y[te,None]).mean(1)
                return np.array([(co-cu)[g].mean() for g in tegroups])[sample].mean()
            a,b = loss(upd),loss(orig)
            return a,b,a-b
        result = estimate(np.flatnonzero(~te),np.arange(8))
        np.testing.assert_allclose(result,ref[['updated_loss','frozen_loss','delta_loss']].to_numpy()[0],atol=1e-10)
        values = []
        for j,(tr,ts) in enumerate(zip(itrain,itest)):
            train_indices = np.concatenate([trgroups[i] for i in tr])
            assert not te[train_indices].any()
            values.append(estimate(train_indices,ts))
            if (j+1)%200==0:print(name,j+1,flush=True)
        a = np.array(values)
        row = dict(encoder=name, draws=draws, seed=64209,
                   reversal=int(((a[:,0]>0)&(a[:,1]<0)).sum()),
                   positive=int((a[:,2]>0).sum()))
        for i,k in enumerate(['updated','frozen','contrast']):
            row[k] = result[i]
            row[k+'_lo'], row[k+'_median'], row[k+'_hi'] = np.quantile(a[:,i],[.025,.5,.975])
        items.append(row)
        print(row,flush=True)
    pd.DataFrame(items).to_csv(out/'refit_bootstrap.csv',index=False)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        analysis(Path('tables'))
