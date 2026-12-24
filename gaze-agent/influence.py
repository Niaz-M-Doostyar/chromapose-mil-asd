"""Enumerate possible model-to-controller messages while holding each request and registry fixed."""
from policy_schema import *
from intent import choose
from agent import registry
import csv,sys
from collections import Counter
def choices(q):
    # These include the unreachable Tokyo fusion operation because it can be proposed by the LM.
    return [op+d for op in LETTERS for d in ('0' if q['study']=='tokyo' or op=='X' else '0123')]
def observed():
    combined=sum((read('prompts/'+s+'.jsonl') for s in ['challenge','paraphrases','new']),[])
    yield 'earlier',combined,read('private/expanded.jsonl')
    yield 'draw1',read('prompts/fresh.jsonl'),read('private/fresh-4401.jsonl')
    if Path('private/replicate-4401.jsonl').exists():
        yield 'draw2',read('prompts/replicate.jsonl'),read('private/replicate-4401.jsonl')
def analyse():
    import pandas as pd
    reg=registry()
    tests=[]
    for label,data,props in observed():
        assert len(data)==len(props)
        for j,(row,pr) in enumerate(zip(data,props)):
            text={k:row[k] for k in ('question','study')}
            study=text['study'];gold=row['gold']
            vocab=choices(text)
            z=pr['call']
            assert z in vocab
            result={k:choose(text,k)[0] for k in vocab}
            msg=set(result.values())
            calls=sorted(c for c in msg if (study,c) in reg)
            numeric={(reg[study,c]['unit'],round(float(reg[study,c]['value']),2)) for c in calls}
            # Include no-release as a separate display state, combining refusals and clarifications.
            count=len(numeric)+int(len(msg)>len(calls))
            actual=result[z];correct=actual==gold
            invariant=len(msg)==1
            assert all(result[k]==result[k[0]+'0'] for k in vocab)
            tests.append(dict(sample=label if gold!='X0' else 'unsupported',item=j,study=study,goal=gold,proposed=z,chosen=actual,n_inputs=len(vocab),distinct_calls=len(msg),distinct_displays=count,exact=int(correct),invariant=int(invariant),display_invariant=int(count==1),fixed_correct=int(correct and invariant),fixed_miss=int(not correct and invariant),reachable=int(gold in msg),rescuable=int(gold in msg and not correct),substitution_risk=int(correct and not invariant),always_refuse_correct=int(result['X0']==gold),possible=' '.join(sorted(msg))))
    df=pd.DataFrame(tests)
    df.to_csv('tables/proposal_effects.csv',index=False)
    z=df.groupby('sample',sort=False).agg(n=('goal','size'),messages=('n_inputs','sum'),correct=('exact','sum'),constant=('invariant','sum'),constant_display=('display_invariant','sum'),floor=('fixed_correct','sum'),ceiling=('reachable','sum'),unfixable=('fixed_miss','sum'),rescuable=('rescuable','sum'),vulnerable=('substitution_risk','sum'),constant_X=('always_refuse_correct','sum')).reset_index()
    assert (z['ceiling']-z['correct']==z['rescuable']).all()
    assert (z['correct']-z.floor==z.vulnerable).all()
    z.to_csv('tables/proposal_summary.csv',index=False)
    print(z.to_string(index=False))
if __name__=='__main__':analyse()
