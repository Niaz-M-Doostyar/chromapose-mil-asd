"""Additional analysis of disagreement. Report the entire policy sequence, not just precision."""
from guard import rules,unsafe
from factor import factor
from policy_schema import read

def proposals(r,u,v):
    return [factor(r,u),factor(r,v),rules(r)]
def decide(r,u,v,method='Unanimity'):
    a,b,c=proposals(r,u,v)
    if unsafe(r['question']):return 'X0'
    if method=='Double':return a if a==b else '--'
    if method=='Lexical':return a if a==c else '--'
    if method=='Unanimity':return a if a==b==c else '--'
    if method=='Majority':
        if a in [b,c]:return a
        return b if b==c else '--'
    if method=='Direct':return a
    raise ValueError(method)

def run():
    import numpy as np
    import pandas as pd
    rows=read('prompts/challenge.jsonl')+read('prompts/paraphrases.jsonl')+read('prompts/new.jsonl')
    tab=pd.read_csv('tables/extension_trace.csv')
    z=tab.pivot(index='item',columns='model',values='call')
    vals=pd.read_csv('tables/registry.csv')
    reg={(r.study,r.call):(r.unit,round(r.value,2)) for r in vals.itertuples()}
    out=[];details=[]
    methods=['Direct','Double','Lexical','Majority','Unanimity']
    for j,r in enumerate(rows):
        category='primary' if r['set'].startswith('unseen') else r['set']
        a=z.loc[j,'LoRA'];b=z.loc[j,'LoRA2'];gold=r['gold']
        for m in methods:
            call=decide(r,a,b,m)
            release=(r['study'],call) in reg
            ok=call==gold
            hidden=release and not ok and reg[r['study'],call]==reg.get((r['study'],gold))
            details.append([category,j,m,gold,call,int(ok),int(release),int(ok and release),int(not ok and release),int(hidden),int(call=='X0'),int(call=='--'),int(not release and call not in ('X0','--'))])
    df=pd.DataFrame(details,columns='set item method gold call exact released right wrong hidden refused deferred invalid'.split())
    df.to_csv('tables/committee_trace.csv',index=False)
    for (s,m),a in df.groupby(['set','method']):
        out.append([s,m,len(a),*a.iloc[:,5:].sum().tolist(),a.released.mean(),a.right.sum()/a.released.sum() if a.released.sum() else np.nan])
    d=pd.DataFrame(out,columns='set method n exact released right wrong hidden refused deferred invalid coverage precision'.split())
    d.to_csv('tables/committee.csv',index=False)
    print(d.loc[(d.method=='Unanimity')|d.set.eq('primary'),['set','method','released','right','wrong','refused','deferred','precision']].round(3).to_string(index=False))
    # Correctness in the stricter test where every scope must match.
    test=df[df.set=='new writer']
    p=test.pivot(index='item',columns='method',values='right')
    print('all 4 correct',dict(zip(p.columns,(p.to_numpy().reshape(70,4,-1).sum(1)==4).sum(0))))
if __name__=='__main__':run()
