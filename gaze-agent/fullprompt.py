"""Optional local 27B baselines. Accept only completed, ordered comparisons."""
from policy_schema import *
import pandas as pd
def summarise():
    rows=sum([read('prompts/'+k+'.jsonl') for k in ('challenge','paraphrases','new')],[])
    preds=read('private/documented.jsonl')
    assert len(preds)==len(rows)
    r=pd.read_csv('tables/registry.csv')
    lookup={(a.study,a.call):(a.unit,round(a.value,2)) for a in r.itertuples()}
    outputs=[]
    for i,(x,z) in enumerate(zip(rows,preds)):
        g=x['gold'];c=z['call'];t=x['study']
        ok=g==c
        valid=(t,c) in lookup
        same=valid and lookup[t,c]==lookup.get((t,g))
        outputs.append([i,x['set'],g,c,int(ok),int(same or ok),int(valid),int(valid and not ok),int(c=='X0')])
    d=pd.DataFrame(outputs,columns='item set gold call correct numeric released wrong refused'.split())
    d.to_csv('tables/full_prompt_trace.csv',index=False)
    totals=[]
    for s,a in pd.concat([d,d[d.set.str.startswith('unseen')].assign(set='primary')]).groupby('set'):
        totals.append([s,len(a),*a.iloc[:,4:].sum().tolist()])
    df=pd.DataFrame(totals,columns='set n correct numeric released wrong refused'.split())
    df.to_csv('tables/full_prompt.csv',index=False)
    print(df.to_string(index=False))
if __name__=='__main__':summarise()
