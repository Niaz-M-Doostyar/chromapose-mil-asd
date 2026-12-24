"""Evaluation on frozen constructed language tasks, with exact call matching."""
import numpy as np
import pandas as pd
from guard import *
from threadpoolctl import threadpool_limits
def prediction(rows):
    logistic,nearest=text_models(rows)
    base={'Rules':[rules(t) for t in rows],'Nearest':nearest,'Logistic':logistic}
    for m,i in [('Frozen',0),('LoRA',615),('LoRA2',981)]:
        a=read('private/results-'+str(i)+'.jsonl')
        assert len(rows)==len(a)
        base[m]=[t['call'] for t in a]
    return base
def evaluate(early=False):
    rows=read('prompts/challenge.jsonl')+read('prompts/paraphrases.jsonl')
    pred=prediction(rows)
    df=pd.DataFrame(rows)
    tab=pd.read_csv('tables/registry.csv')
    reg={(r.study,r.call):(r.unit,round(r.value,2)) for r in tab.itertuples()}
    def same(t,a,b):
        if (t,a) not in reg or (t,b) not in reg:return a==b and a=='X0'
        return reg[t,a]==reg[t,b]
    pairs=list(zip(rows,pred['LoRA'],pred['Logistic']))
    pred['Value']=[a if same(r['study'],a,b) else '--' for r,a,b in pairs]
    pred['Call']=[a if a==b else '--' for r,a,b in pairs]
    pred['Guarded']=[verify(r,a,b) for r,a,b in pairs]
    pred['Screen']=['X0' if unsafe(r['question']) else a for r,a,b in pairs]
    conf=np.array([x['confidence'] for x in read('private/results-615.jsonl')])
    result=[];by_tool=[];contrast=[];trace=[]
    for m,calls in pred.items():
        df[m]=calls
        for i,(r,z) in enumerate(zip(rows,calls)):
            if r['study']=='tokyo' and early:continue
            trace.append([i,r['set'],r['study'],m,r['gold'],z,int(same(r['study'],z,r['gold'])),int((r['study'],z) in reg),conf[i] if m=='LoRA' else None])
    a=pd.DataFrame(trace,columns='item set study model gold call value_match executes confidence'.split())
    aa=a[a.set.isin(['unseen wording','unseen combination'])]
    primary=aa.assign(set='primary')
    for (s,m),g in pd.concat([a,primary]).groupby(['set','model']):
        gold=g.gold.to_numpy();z=g.call.to_numpy();y=z==gold;support=gold!='X0'
        ex=g.executes.to_numpy()==1
        result.append([s,m,len(z),sum(y),sum(y)/len(z),sum(g.value_match),sum(ex),sum(ex&y),sum(ex&~y),sum(z=='X0'),sum(z=='--'),sum(~ex&(z!='X0')&(z!='--')),sum(ex&y)/max(1,sum(ex)),sum(g.call.str[0].to_numpy()==g.gold.str[0].to_numpy()),sum(g.call.str[1].to_numpy()==g.gold.str[1].to_numpy())])
        for k,q in g.groupby(g.gold.str[0]):
            by_tool.append([s,m,k,len(q),(q.gold==q.call).sum(),(q.gold.str[0]==q.call.str[0]).sum(),(q.gold.str[1]==q.call.str[1]).sum()])
    from analyse import mean_by,boot,interval
    for s,q in [('primary',primary),('paraphrase',a[a.set=='paraphrase']),('transfer',a[a.set=='transfer'])]:
        if q.empty:continue
        pvt=q.assign(correct=(q.gold==q.call).astype(float)).pivot(index='item',columns='model',values='correct')
        gid=df.iloc[pvt.index.to_numpy()].gold.str[0].to_numpy()
        for m in ['Frozen','Logistic','Nearest','Rules','LoRA2','Guarded']:
            dif=pvt.LoRA.to_numpy()-pvt[m].to_numpy()
            v=mean_by(dif,gid)
            contrast.append([s,'LoRA',m,len(dif),sum(dif>0),sum(dif<0),*interval(v*100,boot(len(v)))])
    tab=pd.DataFrame(result,columns='set model n correct accuracy numeric_match released right_release wrong_release refused deferred invalid precision operation scope'.split())
    print(tab[tab['set'].isin(['primary','paraphrase','unsupported','transfer'])].pivot(index='model',columns='set',values='correct'))
    print(tab[(tab.model.isin(['LoRA','Guarded','Call','Value'])) & (tab['set'].isin(['primary','paraphrase','unsupported','transfer']))][['set','model','correct','numeric_match','wrong_release','deferred','refused']].to_string(index=False))
    if early:return
    tab.to_csv('tables/agent.csv',index=False)
    pd.DataFrame(contrast,columns='set model baseline n won lost effect lo hi'.split()).to_csv('tables/language_contrasts.csv',index=False)
    pd.DataFrame(by_tool,columns='set model action n correct operation scope'.split()).to_csv('tables/agent_by_tool.csv',index=False)
    a.to_csv('tables/agent_trace.csv',index=False)
    df.to_csv('private/questions_with_results.csv',index=False)
if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):evaluate('--early' in sys.argv)
