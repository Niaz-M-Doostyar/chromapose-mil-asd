"""Secondary comparison only. The main controller uses adapter 4401 throughout."""
from policy_schema import *
from expand import overlap,normal
from intent import choose
from adapt import replay
from agent import registry
def evaluate():
    import pandas as pd
    import numpy as np
    base=read('private/replicate-4401.jsonl')
    replayed=read('private/replicate-8404.jsonl')
    test=read('prompts/replicate.jsonl')
    train=replay()
    used=set(normal(x['question']) for x in train)
    reg=registry()
    assert len(base)==len(test)==len(replayed)==220
    print('Normalised upstream overlap',overlap(test,train))
    rows=[]
    for i,(q,x,y) in enumerate(zip(test,base,replayed)):
        r={k:q[k] for k in ('study','question')}
        k=q['gold'];s=q['study']
        a=x['call'];b=y['call']
        c=choose(r,a)[0];d=choose(r,b)[0]
        rows.append(dict(item=i,study=s,op=k[0],gold=k,seen=int(normal(q['question']) in used),expanded=a,replayed=b,controller=c,alternative=d,adapter_match=int(a==k),replay_match=int(b==k),controlled_match=int(c==k),alternative_match=int(d==k),alternative_release=int((s,d) in reg)))
    df=pd.DataFrame(rows)
    df.to_csv('tables/replay.csv',index=False)
    rng=np.random.default_rng(8404)
    out=[]
    for split in ['all','asd','tokyo','unseen']:
        g=df if split=='all' else df[df['seen']==0] if split=='unseen' else df[df.study==split]
        for mode,p,q in [('alone','adapter_match','replay_match'),('controller','controlled_match','alternative_match')]:
            groups=g.groupby('op').agg(a=(p,'sum'),b=(q,'sum'),n=('item','size')).to_numpy()
            m=groups[rng.integers(len(groups),size=(20000,len(groups)))].sum(axis=1)
            lo,hi=np.quantile((m[:,1]-m[:,0])/m[:,2],[.025,.975])
            out.append(dict(split=split,mode=mode,n=len(g),before=int(g[p].sum()),after=int(g[q].sum()),gained=int((g[q]>g[p]).sum()),lost=int((g[q]<g[p]).sum()),low=round(lo,6),high=round(hi,6)))
    tab=pd.DataFrame(out)
    tab.to_csv('tables/replay_summary.csv',index=False)
    print(tab.to_string(index=False))
if __name__=='__main__':evaluate()
