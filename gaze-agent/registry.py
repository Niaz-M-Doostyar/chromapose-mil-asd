"""Compile a minimal aggregate registry with audited targets. Never releases rows or model inputs."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from geometry import matched,excess,project,delta,loss
from certificate import certificate
from analyse import mean_by,boot
from policy_schema import TOOLS
from threadpoolctl import threadpool_limits
SCOPES=['All','Examiner','Parent1','Parent2']
def asd():
    d=dict(np.load('private/base.npz'))
    p=matched(d)
    p=p[(d['age'][p]==[12,24]).all(1)]
    a=d['x'][p]; y=d['y'][p]; role=d['role'][p[:,0]];g=d['ids'][p[:,0]]
    v=np.load('private/cv.npz')['Fusion'][p]
    return g,role,a,y,v

def tokyo():
    path=Path('private/tokyo/all_concat_2026Jan15_forSharing.csv')
    digest='4b23c2c06a70d51fab5013f8059f11f4a7271b784aa2475407140a4717b31a40'
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest
    methods=['human_annotation','icatcher_annotation','owlet_annotation','ar_annotation']
    cols=methods+['duration_time','child_hashed_id','trial','phase']
    d=pd.read_csv(path,usecols=cols)
    df=d[(d.phase=='trial') & d.trial.between(1,12) & (d.duration_time>0) & d.child_hashed_id.notna()].copy()
    df=df[df.human_annotation.isin(['left','right','away','center'])].copy()
    print('Tokyo',len(d),len(df),df.child_hashed_id.nunique(),flush=True)
    print([list(df[c].dropna().unique()) for c in methods])
    df['block']=(df.trial>6).astype(int)
    n=len(df)
    summary=[]; result=None
    for m in methods[1:]:
        dd=df[df[m].isin(['left','right','away','center'])].copy()
        keys=['child_hashed_id','block']
        for a in ['human_annotation',m]:
            for direction in ['left','right']:
                dd[a+direction]=dd.duration_time*(dd[a]==direction)
        sums=dd.groupby(keys)[['duration_time']+[a+c for a in ['human_annotation',m] for c in ['left','right']]].sum()
        counts=sums.groupby(level=0).size()
        complete=counts.index[counts==2]
        sums=sums.loc[complete].sort_index()
        arrays=(sums.iloc[:,1:].to_numpy()/sums.iloc[:,0].to_numpy()[:,None]).reshape(-1,2,4)
        y,x=arrays[:,:,:2],arrays[:,:,2:]
        assert x.min()>=0 and y.min()>=0 and max(x.sum(-1).max(),y.sum(-1).max())<=1+1e-10
        valid=dd.child_hashed_id.isin(complete)
        summary.append([m,len(d),n,valid.sum(),len(x),2*len(x),(excess(x)>1e-10).sum(),*delta(x).mean(0)*100,*delta(y).mean(0)*100,loss(delta(x),delta(y)).mean()*1e4])
        if m==methods[1]:
            result=np.arange(len(x)),np.repeat('All',len(x)),x,y,None
    pd.DataFrame(summary,columns='method rows usable_human shared_frames people blocks over left right reference_left reference_right raw_mse'.split()).to_csv('tables/tokyo.csv',index=False)
    return result

def stats(g,x,y,v):
    q=project(x);ok,z=certificate(x)
    gain=1e4*(loss(delta(x),delta(y))-loss(delta(q),delta(y)))
    info={'C':100.*(excess(x).max(1)>1e-10),'D':100.*(~ok),
          'F':100*delta(y)[:,0],'G':100*delta(x)[:,0],'H':100*delta(q)[:,0],
          'I':100*delta(y)[:,1],'J':100*delta(x)[:,1],
          'K':100*(delta(x)-delta(y))[:,0],
          'L':1e4*loss(delta(x),delta(y)),'M':gain}
    if v is not None:info['N']=1e4*loss(delta(v),delta(y))
    out={k:mean_by(t,g) for k,t in info.items()}
    return {'A':len(np.unique(g)),'B':len(x),'E':int((gain< -1e-8).sum())},out
def fixture(seed,study):
    # Finite aggregate-only software tests. Distinct child counts and repeated roles.
    rng=np.random.default_rng(seed)
    g=np.repeat(np.arange(18),3)
    r=np.tile(SCOPES[1:],18)
    keep=(rng.random(len(g))>.17)
    g=g[keep];r=r[keep]
    s=(len(g),2,2)
    def feasible():
        v=rng.uniform(.02,1,s)
        return v/np.maximum(v.sum(-1,keepdims=True),1)
    x=rng.uniform(.03,.98,s)
    if study=='tokyo':
        # The single-label format permits only feasible outputs.
        g=np.arange(len(g)); x=feasible()
    return g,r,x,feasible(),None if study=='tokyo' else feasible()
def registry(data,study,intervals=True):
    g,r,x,y,v=data
    result=[]
    for i,scope in enumerate(SCOPES[:1 if v is None else 4]):
        m=(r==scope) if i else np.ones(len(g),bool)
        counts,info=stats(g[m],x[m],y[m],v[m] if v is not None else None)
        n=counts['A']
        if intervals:b=boot(n)
        for k in sorted([*counts,*info]):
            name=TOOLS[k]
            if v is None:name=name.replace('face','left').replace('object','right').replace('visits','blocks').replace('visit','block').replace('counting every child and partner role separately','one block comparison per child')
            if k in counts:val=counts[k];lo=hi=None
            else:
                a=info[k]
                val=a.mean()
                if intervals:lo,hi=np.percentile(b@a,[2.5,97.5])
                else:lo=hi=None
            unit='count' if k in counts else '%' if k in 'CD' else 'pp' if k in 'FGHIJK' else 'pp²'
            result.append([study,k+str(i),name,scope,n,counts['B'],unit,val,lo,hi])
    return pd.DataFrame(result,columns='study call statistic scope children pairs unit value lo hi'.split())
def check(source):
    from itertools import combinations
    # Black-box comparisons under the native schema. Numeric keys normalise negative zero.
    summary=[]
    for study,by in source.groupby('study'):
        def signatures(d):
            return {r.call:(r.unit,round(float(r.value),2)) for r in d.itertuples()}
        sig=signatures(by)
        fixtures=[signatures(registry(fixture(i,study),study,False)) for i in range(17,29)]
        for k,l in combinations(sorted(sig),2):
            if sig[k][0]!=sig[l][0]:continue
            summary.append([study,k,l,int(sig[k]==sig[l]),sum(f[k]!=f[l] for f in fixtures)])
    pd.DataFrame(summary,columns='study call1 call2 equal_value different_fixtures'.split()).to_csv('tables/collisions.csv',index=False)
if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):
        frames=[registry(asd(),'asd')]
        if '--asd-only' not in sys.argv:frames.append(registry(tokyo(),'tokyo'))
        source=pd.concat(frames)
        source.to_csv('tables/registry.csv',index=False)
        check(source)
