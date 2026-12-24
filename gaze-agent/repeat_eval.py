"""Final independent generation test and out-of-scope checks with the local expanded adapter."""
import sys,csv
from policy_schema import *
from intent import choose
from typed_policy import select,normalize
from expand import expanded,overlap
from literature_data import BASE
from agent import registry,interpret
def infer():
    from llm import policy,route
    m,t=policy(4401)
    rows=read('prompts/replicate.jsonl')
    assert len(rows)==220
    write('private/replicate-4401.jsonl',route(m,t,[dict(question=r['question'],study=r['study']) for r in rows]))
def negative():
    from llm import policy,route
    m,t=policy(4401)
    reg=registry()
    corpus=json.loads((BASE/'pubmedqa.json').read_text())
    skip={r['id'] for r in json.loads((BASE/'questions.json').read_text())}
    bio=json.loads((BASE/'questions.json').read_text())
    papers=json.loads((BASE/'abstracts.json').read_text())
    seen={k for k in papers}|set(Path('control_pmids.txt').read_text().splitlines())|set(Path('temporal_pmids.txt').read_text().splitlines())
    groups={'benchmarks':{r['id']:r['q'] for r in bio},'title 2022-25':{k:r['q'] for k,r in papers.items() if r['kind']=='title'},'title 2016-21':json.loads((BASE/'control.json').read_text()),'title 2010-15':json.loads((BASE/'temporal.json').read_text()),'new out of scope':{k:r['QUESTION'] for k,r in corpus.items() if k not in skip and k not in seen}}
    with open('tables/negative_control.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['sample','id','proposal','call','status'])
        for label,items in groups.items():
            rows=[dict(study='asd',question=q) for q in items.values()]
            ps=route(m,t,rows)
            n=0
            for k,r,p in zip(items,rows,ps):
                call=choose(r,p['call'])[0]
                out=interpret(r,p['call'],reg)
                w.writerow([label,k,p['call'],call,out['status']])
                n+=int(out['status']=='aggregate')
            print(label,len(rows),n,flush=True)
def score():
    import pandas as pd
    import numpy as np
    from guard import rules
    reg=registry()
    rows=read('prompts/replicate.jsonl')
    pred=read('private/replicate-4401.jsonl')
    assert len(rows)==len(pred)==220
    old=sum([read('prompts/'+s+'.jsonl') for s in ['challenge','paraphrases','new','fresh']],[])
    print('duplicate texts',len(rows)-len(set(normalize(r['question']) for r in rows)),'overlap train, earlier',overlap(rows,expanded()),overlap(rows,old))
    records=[]
    for i,(x,p) in enumerate(zip(rows,pred)):
        q=dict(study=x['study'],question=x['question'])
        k=x['gold'];s=q['study'];prop=p['call']
        key,why=choose(q,prop)
        out=interpret(q,prop,reg)
        assert out.get('call')==(key if (s,key) in reg else None)
        if out.get('call'):assert out['estimate']==round(float(reg[s,key]['value']),4)
        # Lexical fallback for counts. For all other unresolved requests withhold.
        a,b=choose(q,'X0')
        if b=='unspecified count unit':a=choose(q,'B0' if 'pair' in normalize(q['question']) else 'A0')[0]
        policies={'expanded':prop,'initial rules':rules(q),'previous':select(q,prop)[0],'parser':a,'strict':choose(q,prop,False)[0],'deployed':key}
        for method,c in policies.items():
            valid=(s,c) in reg
            records.append(dict(item=i,study=s,gold=k,op=k[0],method=method,call=c,correct=int(c==k),wrong=int(valid and c!=k),withheld=int(not valid),reason=why if method=='deployed' else ''))
    df=pd.DataFrame(records)
    df.to_csv('tables/repeat_calls.csv',index=False)
    rng=np.random.default_rng(27611)
    results=[]
    for split in ['all','asd','tokyo']:
        part=df if split=='all' else df[df.study==split]
        for method,g in part.groupby('method'):
            v=g.groupby('op').correct.agg(['sum','count']).to_numpy()
            z=v[rng.integers(0,len(v),size=(20000,len(v)))].sum(axis=1)
            lo,hi=np.quantile(z[:,0]/z[:,1],[.025,.975])
            results.append(dict(split=split,method=method,n=len(g),correct=int(g.correct.sum()),wrong=int(g.wrong.sum()),withheld=int(g.withheld.sum()),accuracy=round(g.correct.mean(),6),mix_low=round(lo,6),mix_high=round(hi,6)))
        a=part.pivot(index='item',columns='method',values='correct')
        print(split,'wins/losses over parser',int((a.deployed>a.parser).sum()),int((a.deployed<a.parser).sum()),'wins/losses over original',int((a.deployed>a.previous).sum()),int((a.deployed<a.previous).sum()))
    z=pd.DataFrame(results)
    z.to_csv('tables/repeat_summary.csv',index=False)
    print(z[z.split=='all'].to_string(index=False))
if __name__=='__main__':{'infer':infer,'negative':negative,'score':score}[sys.argv[1]]()
