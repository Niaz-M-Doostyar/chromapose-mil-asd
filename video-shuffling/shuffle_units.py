"""Permute original positions in blocks or permute expanded positions individually.

Comparisons use identical held-out clips, existing folds, fixed trained heads and four
orders per clip. No individual predictions are exported. See BLOCKS.md.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from scaling import datasets, train, summarise
from inputs import infer, feature_pair
from ipn import schedule, metadata
from selection import subset, DENSE


def unit(x):
    norm = np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>0)


def absolute(x):
    return np.abs(np.diff(x,axis=-2)).mean(-2)


def patch_indices(index,r,n):
    if n == 16:
        return schedule(index,r)[1:]
    rng = np.random.default_rng([955331, int(index), r, n])
    return np.stack([rng.permutation(n*r)//r for _ in range(5)])[1:]


def draw_features(x, ids, r):
    src, block, free = [],[],[]
    for i, t in zip(ids,x):
        p = patch_indices(i,1,len(t))
        q = patch_indices(i,r,len(t))
        src.append(absolute(t[p]))
        block.append(absolute(t[np.repeat(p,r,axis=1)]))
        free.append(absolute(t[q]))
    return tuple(np.stack(t) for t in (src,block,free))


def results(models, te, person, y, one, repeated, paths, exact):
    z, b, u = paths
    s, t, h = models
    def score(sc,x):
        return infer(sc,h,x)
    def acc(p):
        return (p==y[te,None]).mean(1)
    original = score(s,one[te,None])
    initial = score(s,z)
    row = {'person':person[te],'one_o':acc(original),'one_u':acc(initial)}
    row['one_loss'] = row['one_o']-row['one_u']
    for name,sc in [('updated',t),('frozen',s)]:
        o = score(sc,repeated[te,None])
        q = score(sc,b)
        w = score(sc,u)
        if exact and name == 'updated':
            np.testing.assert_array_equal(original,o)
            np.testing.assert_array_equal(initial,q)
        row[name+'_o'] = acc(o)
        row[name+'_block'] = acc(q)
        row[name+'_free'] = acc(w)
        row[name+'_block_loss'] = acc(o)-acc(q)
        row[name+'_free_loss'] = acc(o)-acc(w)
        row[name+'_block_change'] = acc(o)-acc(q)-row['one_loss']
        row[name+'_shuffle_effect'] = acc(q)-acc(w)
        row[name+'_disagree'] = (q!=initial).mean(1)
    for k in ['block','free']:
        row[k+'_contrast'] = row['updated_'+k+'_loss']-row['frozen_'+k+'_loss']
    row['interaction'] = row['free_contrast']-row['block_contrast']
    return pd.DataFrame(row)


def combine(ds,enc,r,rows):
    clips = pd.concat(rows,ignore_index=True)
    g = clips.groupby('person').mean()
    return dict(dataset=ds,encoder=enc,r=r,people=len(g),clips=len(clips),**summarise(g))


def features(out):
    data=[]
    for ds in ['Weizmann','KTH','IPN']:
        y,people,folds,ids,get = datasets(ds,Path('data'))
        for enc in ['mobile','resnet','token']:
            x = np.asarray(get(enc),dtype=float)
            n,r = x.shape[1],8
            f = (n-1)/(n*r-1)
            one = absolute(x)
            twice = np.concatenate([absolute(np.repeat(a,r,axis=1)) for a in np.array_split(x,20)])
            np.testing.assert_allclose(twice,one*f,atol=1e-10)
            rows = {key:[] for key in ['original','unit']}
            zeros=0
            for te in folds:
                z,b,u = draw_features(x[te],ids[te],r)
                np.testing.assert_allclose(b,z*f,atol=1e-10)
                zeros += sum((np.linalg.norm(t,axis=-1)==0).sum() for t in (one[te],z,b,u))
                for kind,pre in [('original',lambda v:v),('unit',unit)]:
                    a,c = pre(one),pre(twice)
                    s,h = train(a[~te],y[~te])
                    t = StandardScaler().fit(c[~te])
                    paths = tuple(map(pre,(z,b,u)))
                    tab = results((s,t,h),te,people,y,a,c,paths,True)
                    if kind=='unit':
                        np.testing.assert_allclose(unit(one),unit(twice),atol=1e-10)
                        np.testing.assert_allclose(tab.free_contrast,0)
                        np.testing.assert_allclose(tab.block_contrast,0)
                    rows[kind].append(tab)
            for k, each in rows.items():
                a = combine(ds,enc,r,each)
                data.append(dict(transform=k,zeros=zeros,**a))
                print(ds,enc,k,*[round(100*a[z],2) for z in ['one_loss','updated_block_loss','frozen_block_loss','updated_free_loss','frozen_free_loss']],flush=True)
    pd.DataFrame(data).to_csv(out/'feature_blocks.csv',index=False)


def rgb(out):
    data=[]
    for ds in ['Weizmann','KTH','IPN']:
        y,people,folds,ids,get = datasets(ds,Path('data'))
        inputs, repeated = get('swin'),get('swin2')
        use = np.ones(len(ids),bool)
        if ds=='IPN':
            src = subset(metadata(Path('data')),DENSE)
            use = np.isin(ids,src.number)
        rows=[]
        for te in folds:
            evalmask = te & use
            a,_,z = feature_pair('swin',ds,ids,inputs,te)
            c,_,u = feature_pair('swin',ds,ids,repeated,te,2)
            s,h = train(a[~te],y[~te])
            t = StandardScaler().fit(c[~te])
            b = []
            for index in ids[evalmask]:
                with np.load(Path('private/blocks')/f'{index}.npz') as cache:
                    np.testing.assert_array_equal(cache['order'],np.repeat(schedule(index,1)[1:],2,axis=1))
                    b.append(cache['values'])
            paths=(z[use[te]],np.array(b,dtype=float),u[use[te]])
            rows.append(results((s,t,h),evalmask,people,y,a,c,paths,False))
        v = combine(ds,'swin',2,rows)
        assert v['clips']==dict(Weizmann=93,KTH=216,IPN=112)[ds]
        print(ds,*(round(100*v[z],2) for z in ['one_loss','updated_block_loss','frozen_block_loss','updated_free_loss','frozen_free_loss','interaction']),flush=True)
        data.append(v)
    pd.DataFrame(data).to_csv(out/'rgb_blocks.csv',index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode',choices=['features','rgb','both'],default='both')
    p.add_argument('--out',type=Path,default=Path('tables'))
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1):
        if args.mode!='rgb':
            features(args.out)
        if args.mode!='features':
            rgb(args.out)
