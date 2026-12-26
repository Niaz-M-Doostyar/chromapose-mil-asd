"""Follow-up to contrast.py. Cross the same request with context cue and sentence order."""
import sys
from pathlib import Path
from policy_schema import read,write
from contrast import make


def cases():
    seeds = make()
    out = []
    for i in range(0,len(seeds),4):
        row = seeds[i+1]
        if row['position']!='first':
            continue
        for cue in ('omit','have'):
            for pos in ('first','last'):
                for direction in (0,2):
                    q = seeds[i+direction+1]
                    intro,ask,other = q['question'][:-1].split('. ')
                    assert other.startswith('Ignore the ') and other.endswith(' for now')
                    term = other[len('Ignore the '):-len(' for now')]
                    clause = ('Omit the '+term+' for now' if cue=='omit' else
                              'I already have the '+term+' for this sample')
                    text = [intro,ask,clause] if pos=='first' else [intro,clause,ask]
                    out.append(dict(q,question='. '.join(text)+'.',cue=cue,position=pos,
                                    parent=i+direction+1))
    assert len(out)==len({r['question'] for r in out})==200
    assert {r['question'] for r in out}.isdisjoint(r['question'] for r in seeds)
    return out


def infer():
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from mlx_lm.utils import dequantize_model
    from llm import policy,route
    m,t = policy(8404)
    m = dequantize_model(m)
    m.set_dtype(mx.float32)
    m.eval()
    mx.eval(m.parameters())
    test = [dict(study=r['study'],question=r['question']) for r in cases()]
    predictions = []
    for start in range(0,len(test),4):
        predictions.extend(route(m,t,test[start:start+4]))
        print('CPU predictions',len(predictions),flush=True)
    write('private/order-8404.jsonl',predictions)


def score():
    import pandas as pd
    from model_first import check
    from influence import choices
    from agent import registry
    from collections import Counter
    from expand import normal
    from crossed import training
    reg = registry()
    old = pd.read_csv('tables/contrast_items.csv')
    data = cases()
    used = {normal(r['question']) for r in training(pd.read_csv('tables/final_calls.csv'))}
    assert used.isdisjoint(normal(r['question']) for r in data)
    if Path('private/order-8404.jsonl').is_file():
        calls = [r['call'] for r in read('private/order-8404.jsonl')]
    else:
        prior = pd.read_csv('tables/order_items.csv')
        assert prior.question.tolist()==[q['question'] for q in data]
        calls = prior.replay.tolist()
    assert len(calls)==len(data)
    rows = []
    for j,(r,c) in enumerate(zip(data,calls)):
        q = dict(study=r['study'],question=r['question'])
        before = old.loc[r['parent']]
        assert before.gold==r['gold']
        opts = choices(q)
        choices_now = {k:check(q,k)[0] for k in opts}
        if r['cue']=='omit' and r['position']=='first':
            prev = dict(study=before.study,question=before.question)
            assert before.question.replace('Ignore the ', 'Omit the ') == q['question']
            assert {check(prev,k)[0] for k in opts}=={'X0'}
        out = choices_now[c]
        def disp(z):
            key = q['study'],z
            return None if key not in reg else (reg[key]['unit'], round(float(reg[key]['value']),2))
        rows.append(dict(item=j,block=j//2,**r,replay=c,app=out,
            fixed_proposal=choices_now[before.replay],reachable=int(r['gold'] in choices_now.values()),
            n_outputs=len(set(choices_now.values())),withheld=int(disp(out) is None),
            numeric=int(disp(out)==disp(r['gold']))))
    df = pd.DataFrame(rows)
    df.to_csv('tables/order_items.csv',index=False)
    summary = []
    for (cue,pos),g in df.groupby(['cue','position']):
        for k in ('replay','app','fixed_proposal'):
            correct = g[k]==g.gold
            summary.append(dict(cue=cue,position=pos,method=k,n=len(g),correct=int(correct.sum()),
                wrong=int(sum((s,c) in reg and c!=y for s,c,y in zip(g.study,g[k],g.gold))),
                withheld=sum((s,c) not in reg for s,c in zip(g.study,g[k])),
                foil=int((g[k]==g.foil).sum()),pairs=g.block.nunique(),
                both_correct=int(correct.groupby(g.block).all().sum()),
                same_call=int((g.groupby('block')[k].nunique()==1).sum()),
                reachable=int(g.reachable.sum()) if k!='replay' else ''))
    a = pd.DataFrame(summary)
    a.to_csv('tables/order_totals.csv',index=False)
    print(a.to_string(index=False))


if __name__=='__main__':
    {'infer':infer,'score':score}[sys.argv[1]]()
