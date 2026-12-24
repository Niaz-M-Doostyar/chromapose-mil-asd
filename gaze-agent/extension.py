"""Measure exact agreement, numerical coincidences, selective coverage and scope invariance."""
from factor import *
from guard import rules,unsafe,text_models
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
def run():
    old=read('prompts/challenge.jsonl')+read('prompts/paraphrases.jsonl')
    fresh=read('prompts/new.jsonl')
    rows=old+fresh
    logistic,nn=text_models(rows)
    rules1=[rules(r) for r in rows]
    p={'Rules':rules1,'Logistic':logistic,'Nearest':nn}
    for i,name in [(615,'LoRA'),(981,'LoRA2'),(0,'Frozen')]:
        pr=read(f'private/results-{i}.jsonl')+read(f'private/new-{i}.jsonl')
        p[name]=[t['call'] for t in pr]
    p['ScopeOnly']=[factor(r,c) for r,c in zip(rows,p['LoRA'])]
    p['Factored']=[factor(r,t['call']) for r,t in zip(rows,read('private/results-factor.jsonl'))]
    p['Verified']=[('X0' if unsafe(r['question']) else a if a==b else '--') for r,a,b in zip(rows,p['Factored'],p['Rules'])]
    # Exploratory disagreement resolution by a third operation vote.
    def vote(row,z):
        if unsafe(row['question']):return 'X0'
        a,b,c=z
        if a==b or a==c:return a
        if b==c:return b
        return '--'
    p['Vote']=[vote(r,z) for r,z in zip(rows,zip(p['Factored'],p['Rules'],p['ScopeOnly']))]
    path=Path('private/large.jsonl')
    if path.exists() and len(read(path))==len(old):
        p['Large']=[v['call'] for v in read(path)]
    data=pd.read_csv('tables/registry.csv')
    reg={(r.study,r.call):(r.unit,round(r.value,2)) for r in data.itertuples()}
    trace=[]
    for name,vals in p.items():
        assert len(vals)==(len(old) if name=='Large' else len(rows))
        for j,(r,v) in enumerate(zip(rows,vals)):
            t=r['study'];s=r['set'];g=r['gold']
            ok=g==v
            valid=(t,v) in reg
            eq=valid and g!='X0' and reg[t,g]==reg[t,v]
            trace.append([name,j,s,g,v,int(ok),int(eq or ok),int(valid),int(valid and not ok),int(v=='--'),int(v=='X0')])
    df=pd.DataFrame(trace,columns='model item set gold call correct numeric released wrong deferred refused'.split())
    df.to_csv('tables/extension_trace.csv',index=False)
    stats=[];block=[]
    for (name,s),q in pd.concat([df,df[df.set.str.startswith('unseen')].assign(set='primary')]).groupby(['model','set']):
        stats.append([name,s,len(q),*q.iloc[:,5:].sum().tolist(),(q.gold.str[0]==q.call.str[0]).sum(),(q.gold.str[1]==q.call.str[1]).sum()])
        if s=='new writer':
            for i in range(70):
                h=q.iloc[4*i:4*i+4]
                block.append([name,i,h.gold.iloc[0][0],h.correct.sum(),h.call.str[0].nunique(),h.wrong.sum(),h.deferred.sum(),h.refused.sum()])
    b=pd.DataFrame(block,columns='model stem action correct distinct_operations wrong deferred refused'.split())
    b.to_csv('tables/stems.csv',index=False)
    d=pd.DataFrame(stats,columns='model set n correct numeric released wrong deferred refused operation scope'.split())
    d.to_csv('tables/extension.csv',index=False)
    print(d[d.set.isin(['primary','new writer','paraphrase','transfer','unsupported'])].pivot(index='model',columns='set',values='correct'))
    print(d[d.set.eq('new writer')][['model','correct','wrong','deferred','refused']].to_string(index=False))
    print('all four',b[b.correct==4].groupby('model').size().to_dict())
    from analyse import mean_by,interval,boot
    data=[]
    p=b.pivot(index='stem',columns='model',values='correct')
    for m in ['Rules','Logistic','LoRA','ScopeOnly','LoRA2','Frozen']:
        gain=(p['Factored']-p[m]).to_numpy().reshape(14,5).mean(1)*25
        data.append([m,*interval(gain,boot(14))])
    pd.DataFrame(data,columns=['baseline','percentage_points','lo','hi']).to_csv('tables/extension_contrasts.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
