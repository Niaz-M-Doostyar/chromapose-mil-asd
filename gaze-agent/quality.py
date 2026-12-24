"""Matched-coverage and unit-of-analysis checks, with no protected data in outputs."""
from policy_schema import read
from analyse import mean_by,boot,interval
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
def run():
    tab=pd.read_csv('tables/extension_trace.csv')
    src=tab[tab.model=='LoRA'].copy()
    src['set']=src.set.replace({'unseen combination':'primary','unseen wording':'primary'})
    src['prob']=[v['confidence'] for v in read('private/results-615.jsonl')+read('private/new-615.jsonl')]
    committee=pd.read_csv('tables/committee_trace.csv')
    r=[]
    for group,g in src.groupby('set'):
        if group=='unsupported':continue
        sizes=committee[(committee.set==group)&(committee.method=='Unanimity')].set_index('item').sort_index()
        assert np.array_equal(sizes.index.values,g.item.to_numpy())
        count=int(sizes.released.sum())
        for m in ['LoRA','LoRA2','Frozen','Rules','ScopeOnly','Logistic','Large']:
            sig=tab[tab.model.eq(m)].set_index('item')
            if len(sig)<g.item.max()+1:continue
            sub=sig.loc[g.item]
            mask=sizes.released.to_numpy()>0
            y=sub.correct.to_numpy()
            hidden=(sub.correct==0)&(sub.numeric==1)
            r.append([group,m,len(g),int(y.sum()),int(hidden.sum()),count,int(y[mask].sum()),y[mask].mean(),y[~mask].mean() if not mask.all() else None])
        rank=g[g.released==1].sort_values(['prob','item'],ascending=[False,True])
        rank=rank.iloc[:count]
        r.append([group,'Confidence',len(g),int(g.correct.sum()),int(((g.numeric==1)&(g.correct==0)).sum()),len(rank),int(rank.correct.sum()),rank.correct.mean(),None])
        r.append([group,'Unanimity',len(g),int(sizes.right.sum()),int(sizes.hidden.sum()),count,int(sizes.right.sum()),sizes.right.mean()*len(sizes)/count,None])
    pd.DataFrame(r,columns='set model n total_correct hidden accepted correct_on_accept fraction other_fraction'.split()).to_csv('tables/coverage.csv',index=False)
    # Independent cross-check of clinical contrasts and risks from tabular records.
    f=pd.read_csv('tables/registry.csv')
    a=f[f.study=='asd'].set_index('call').value
    for j,n in enumerate([81,70,77,55]):
        assert a['A'+str(j)]==n
        assert abs(a['G'+str(j)]-a['F'+str(j)]-a['K'+str(j)])<1e-8
    d=pd.read_csv('tables/scores.csv')
    b=d[(d.split=='cv')&(d.endpoint=='12-24')].set_index('model')
    assert abs(a['L0']-b.loc['Raw','mse'])<1e-7
    assert abs(a['N0']-b.loc['Fusion','mse'])<1e-7
    assert abs(a['M0']-b.loc['Raw','mse']+b.loc['Projection','mse'])<1e-7
    assert np.all(f.groupby(['study','call']).size()==1)
    # Compare ranking by the strongest versus weakest partner, equal-weighted over stems.
    g=tab[tab.set=='new writer']
    rows=[]
    for m,z in g.groupby('model'):
        y=z.correct.to_numpy().reshape(70,4)
        all_four=(y.sum(1)==4)
        varies=np.array([len(set(k))>1 for k in z.call.str[0].to_numpy().reshape(70,4)])
        rows.append([m,70,all_four.sum(),varies.sum(),*y.sum(0)])
    pd.DataFrame(rows,columns='model stems complete varies pooled examiner parent1 parent2'.split()).to_csv('tables/variation.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
