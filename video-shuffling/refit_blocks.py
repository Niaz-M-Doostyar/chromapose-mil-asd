"""Exploratory resampling of the RGB interaction in the two fixed held-out splits."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from scaling import datasets, train
from selection import subset, DENSE
from ipn import metadata


def run(ds,seed):
    labels, people, (te,), ids, get = datasets(ds,Path('data'))
    test = te.copy()
    if ds == 'IPN':
        test &= np.isin(ids,subset(metadata(Path('data')),DENSE).number)
    indices = np.flatnonzero(test)
    tr = [np.flatnonzero(people == p) for p in np.unique(people[~te])]
    tst = [np.flatnonzero(people[test] == p) for p in np.unique(people[test])]
    assert (len(tr),len(tst)) == {'IPN':(23,7),'KTH':(16,9)}[ds]
    assert set(people[test]).isdisjoint(people[~te])
    assert len(set(map(len,tst)))==1
    original = np.stack([e[0] for e in get('swin')]).astype(float)
    reps = get('swin2')
    paired = np.stack([e[0] for e in reps]).astype(float)
    # The IPN test cache has no shuffled training order. KTH stores it first.
    free = np.stack([reps[i][-4:] for i in indices]).astype(float)
    together = []
    for index in ids[test]:
        with np.load(Path('private/blocks')/f'{index}.npz') as c:
            together.append(c['values'])
    a = np.stack((together,free)).astype(float)
    yy = labels[test]
    def estimate(mask):
        frozen, head = train(original[mask],labels[mask])
        updated = StandardScaler().fit(paired[mask])
        def score(sc):
            # Direct raw-coordinate logits. No ordered test observation enters this calculation.
            w = head.coef_ / sc.scale_
            b = head.intercept_ - w @ sc.mean_
            correct = ((a @ w.T + b).argmax(-1)==yy[None,:,None]).mean(-1)
            return correct[0]-correct[1]
        effect = score(updated)-score(frozen)
        return effect[np.stack(tst)].mean(1)
    point = estimate(np.flatnonzero(~te))
    saved = pd.read_csv('tables/rgb_blocks.csv').set_index('dataset').loc[ds]
    np.testing.assert_allclose(point.mean(),saved.interaction,atol=1e-10)
    r = np.random.default_rng(seed)
    values=[]
    for j in range(2000):
        m=np.concatenate([tr[k] for k in r.integers(len(tr),size=len(tr))])
        assert not te[m].any()
        v=estimate(m)
        values.append(v[r.integers(len(tst),size=len(tst))].mean())
        if (j+1)%500==0:print(ds,j+1,flush=True)
    lo,median,hi=np.quantile(values,[.025,.5,.975])
    return dict(dataset=ds,seed=seed,draws=len(values),training=len(tr),test=len(tst),
                estimate=point.mean(),positive_people=int((point>0).sum()),
                lo=lo,median=median,hi=hi,positive_draws=int((np.array(values)>0).sum()))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        output = pd.DataFrame([run('KTH',64210),run('IPN',64211)])
        print(output.to_string(index=False))
        output.to_csv('tables/refit_blocks.csv',index=False)
