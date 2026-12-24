"""End-to-end scoring for the last frozen model-first pipeline."""
from policy_schema import *
from model_first import check
from intent import choose
from agent import registry,interpret
from adapt import replay
from expand import normal
import sys
def infer(test):
    from llm import policy,route
    if test:
        rows=read('prompts/confirm.jsonl')
        assert len(rows)==220
        inputs=[dict(question=q['question'],study=q['study']) for q in rows]
        for seed in [8404,4401]:
            m,t=policy(seed)
            write(f'private/confirm-{seed}.jsonl',route(m,t,inputs))
            del m,t
    else:
        m,t=policy(8404)
        old=sum((read('prompts/'+name+'.jsonl') for name in ['challenge','paraphrases','new','fresh']),[])
        write('private/seen-8404.jsonl',route(m,t,[dict(question=q['question'],study=q['study']) for q in old]))

def score():
    import pandas as pd
    import numpy as np
    from influence import choices
    from guard import rules
    reg=registry()
    trained={normal(x['question']) for x in replay()}
    emit=[]
    originals=sum((read('prompts/'+name+'.jsonl') for name in ['challenge','paraphrases','new','fresh']),[])
    prev=read('prompts/replicate.jsonl')
    earlier={normal(q['question']) for q in originals+prev}
    later=read('prompts/confirm.jsonl')
    print('Unique final items',len(set(normal(q['question']) for q in later)))
    originalp=read('private/expanded.jsonl')+read('private/fresh-4401.jsonl')
    parts=[('earlier',originals,read('private/seen-8404.jsonl'),originalp),('draw2',prev,read('private/replicate-8404.jsonl'),read('private/replicate-4401.jsonl')),('draw3',later,read('private/confirm-8404.jsonl'),read('private/confirm-4401.jsonl'))]
    for name,items,pp,cc in parts:
        assert len(items)==len(pp)==len(cc)
        for i,(q,p,c) in enumerate(zip(items,pp,cc)):
            r=dict(study=q['study'],question=q['question'])
            study=r['study'];k=q['gold'];prop=p['call']
            label=('unsupported' if k=='X0' else 'draw1' if i>=639 else 'earlier') if name=='earlier' else name
            key,why=check(r,prop)
            response=interpret(r,prop,reg,model_first=True)
            assert response.get('call')==(key if (study,key) in reg else None)
            if response.get('call'):assert response['estimate']==round(float(reg[study,key]['value']),4)
            calls={'initial rules':rules(r),'expanded':c['call'],'intermediate':choose(r,c['call'])[0],'replay':prop,'strict':check(r,prop,False)[0],'app':key}
            options={check(r,s)[0] for s in choices(r)}
            assert key in options
            for model,a in calls.items():
                valid=(study,a) in reg
                emit.append(dict(sample=label,item=i,study=study,op=k[0],gold=k,method=model,call=a,correct=int(a==k),wrong=int(valid and a!=k),withheld=int(not valid),seen=int(normal(r['question']) in trained),previous=int(normal(r['question']) in earlier),reason=why if model=='app' else '',invariant=int(len(options)==1),reachable=int(k in options)))
    data=pd.DataFrame(emit)
    data.to_csv('tables/final_calls.csv',index=False)
    rng=np.random.default_rng(73553)
    info=[]
    for group in ['earlier','unsupported','draw1','draw2','draw3','draw3 unseen','draw3 distinct','draw3 asd','draw3 tokyo']:
        df=data[data['sample']==group.split()[0]]
        if group.endswith('unseen'):df=df[df.seen==0]
        if group.endswith('distinct'):df=df[(df.seen==0)&(df.previous==0)]
        if group.endswith(('asd','tokyo')):df=df[df.study==group.split()[-1]]
        for method,g in df.groupby('method'):
            x=g.groupby('op').correct.agg(['sum','count']).to_numpy()
            sums=x[rng.integers(len(x),size=(20000,len(x)))].sum(axis=1)
            lo,hi=np.quantile(sums[:,0]/sums[:,1],[.025,.975])
            info.append(dict(sample=group,method=method,n=len(g),correct=int(g.correct.sum()),wrong=int(g.wrong.sum()),withheld=int(g.withheld.sum()),accuracy=round(g.correct.mean(),6),lo=round(lo,6),hi=round(hi,6),fixed=int(g.invariant.sum()) if method=='app' else '',reachable=int(g.reachable.sum()) if method=='app' else ''))
    x=pd.DataFrame(info);x.to_csv('tables/final_summary.csv',index=False)
    print(x[(x.method=='app')|(x['sample']=='draw3')].to_string(index=False))
if __name__=='__main__':
    if sys.argv[1]=='score':score()
    else:infer(sys.argv[1]=='test')
