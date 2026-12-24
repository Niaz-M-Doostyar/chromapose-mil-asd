"""All-request audit of the frozen policy and explicit alternatives. No dataset labels enter select()."""
from policy_schema import *
from typed_policy import mask,select,normalize,partner
from expand import expanded,overlap
from guard import rules
from agent import interpret,registry
from committee import decide
from scope_check import checked
from veto import release
from intent import choose
import sys,csv
def datasets():
    older=sum([read('prompts/'+s+'.jsonl') for s in ['challenge','paraphrases','new']],[])
    fresh=read('prompts/fresh.jsonl')
    assert len(older)==639 and len(fresh)==220
    return older,fresh
def infer():
    from llm import policy,route
    older,fresh=datasets()
    m,t=policy(4401)
    p=route(m,t,older)
    assert [r['call'] for r in p]==[r['call'] for r in read('private/expanded.jsonl')]
    write('private/fresh-4401.jsonl',route(m,t,fresh))
    del m,t
    for seed in [615,981]:
        m,t=policy(seed)
        write(f'private/fresh-{seed}.jsonl',route(m,t,fresh))
        del m,t
    print('Replayed',len(p),'calls and evaluated',len(fresh),'questions with three adapters')
def export(name,rows):
    with open('tables/'+name+'.csv','w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def evaluate():
    import numpy as np
    import pandas as pd
    reg=registry()
    older,fresh=datasets()
    print('fresh duplicate texts',len(fresh)-len(set(normalize(q['question']) for q in fresh)),'overlap train, old',overlap(expanded(),fresh),overlap(older,fresh))
    p=read('private/expanded.jsonl')+read('private/fresh-4401.jsonl')
    a,b=[sum([read('private/'+s+str(seed)+'.jsonl') for s in ['results-','new-','fresh-']],[]) for seed in [615,981]]
    assert len(p)==len(a)==len(b)==len(older+fresh)
    rows=[]
    for i,(q,u,v,raw) in enumerate(zip(older+fresh,a,b,p)):
        text={k:q[k] for k in ('question','study')}
        gold=q['gold'];s=q['study']
        if gold!='X0':assert (s,gold) in reg
        group='primary' if q['set'].startswith('unseen') else q['set']
        adapter=raw['call']
        key,why=select(text,adapter)
        result=interpret(text,adapter,reg,frozen=True)
        deployed=interpret(text,adapter,reg)
        final=choose(text,adapter)[0]
        assert deployed.get("call")==(final if (s,final) in reg else None)
        assert result.get('call')==(key if (s,key) in reg else None)
        if result.get('call'):assert result['estimate']==round(float(reg[s,key]['value']),4)
        scope=partner(normalize(q['question']),s)
        # Deterministic, non-learned fallback for the same parser when the unit is unresolved.
        heuristic='B0' if 'pair' in normalize(q['question']) else 'A0'
        calls={'baseline':u['call'],'committee':decide(text,u['call'],v['call']),'initial rules':rules(text),'expanded':adapter,
               'scope':adapter[0]+scope if scope and adapter!='X0' else ('X0' if adapter=='X0' else '--'),
               'parser':select(text,heuristic if why=='unspecified count unit' else 'X0')[0],
               'strict':select(text,adapter,default=False)[0],'controller':key,'guard':checked(text,adapter)[0],'veto':release(text,adapter)[0],'deployed':final}
        for name,k in calls.items():
            valid=(s,k) in reg
            rows.append(dict(item=i,split=group,study=s,gold=gold,op=gold[0],method=name,call=k,correct=int(k==gold),released=int(valid),wrong_value_released=int(valid and k!=gold),deferred=int(not valid and k!='X0'),refused=int(k=='X0'),reason=why if name in ['controller','strict','parser'] else ''))
    export('controller_calls',rows)
    df=pd.DataFrame(rows)
    res=[]
    rng=np.random.default_rng(4401)
    for g,groups in dict(development=['primary','paraphrase','new writer','transfer'],fresh=['fresh asd','fresh tokyo'],**{n:[n] for n in df.split.unique()}).items():
        x=df[df.split.isin(groups)]
        for name,y in x.groupby('method'):
            freq=y.groupby('op').correct.agg(['sum','count']).to_numpy()
            sam=rng.integers(len(freq),size=(20000,len(freq)))
            simul=freq[sam].sum(axis=1)
            lo,hi=np.quantile(simul[:,0]/simul[:,1],[.025,.975])
            res.append(dict(split=g,method=name,n=len(y),correct=int(y.correct.sum()),rate=round(y.correct.mean(),6),released=int(y.released.sum()),wrong=int(y.wrong_value_released.sum()),deferred=int(y.deferred.sum()),refused=int(y.refused.sum()),mix_low=round(lo,6),mix_high=round(hi,6)))
            if name in ('controller','deployed') or (g in ['development','fresh'] and name in ('parser','expanded','strict','committee')):print(g,name,int(y.correct.sum()),len(y),round(y.correct.mean()*100,1),round(lo*100,1),round(hi*100,1))
    export('controller_summary',res)
    df[df.method=='controller'].groupby(['split','op']).agg(n=('item','size'),correct=('correct','sum'),released=('released','sum'),wrong=('wrong_value_released','sum')).reset_index().to_csv('tables/controller_operations.csv',index=False)
if __name__=='__main__':
    if sys.argv[1]=='infer':infer()
    elif sys.argv[1]=='score':evaluate()
