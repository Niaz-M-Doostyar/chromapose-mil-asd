"""Exploratory model substitution on the existing 200 follow-up requests.

Use the same user message and legal proposals. JSON decoding and model families
differ. No new instructions, fallback, controller changes or output selection.
"""
from pathlib import Path
import json,sys,urllib.request
from policy_schema import LETTERS,prompt
from context_order import cases

CACHE=Path('private/transfer-27b.txt')
OUT=Path('tables')


def infer():
    CACHE.parent.mkdir(exist_ok=True)
    records=cases()
    saved=CACHE.read_text().splitlines() if CACHE.exists() else []
    for r in records[len(saved):]:
        options=[a+str(j) for a in LETTERS for j in range(1 if a=='X' or r['study']=='tokyo' else 4)]
        body=dict(model='batiai/qwen3.6-27b:q4',messages=[dict(role='user',content=prompt(r['question'],r['study']))],
                  format={'type':'object','properties':{'call':{'type':'string','enum':options}},
                          'required':['call']}, options=dict(temperature=0,seed=6194,num_ctx=4096,num_predict=32),
                  stream=False,think=False)
        request=urllib.request.Request('http://127.0.0.1:11434/api/chat',json.dumps(body).encode(),
                                      {'Content-Type':'application/json'})
        result=json.load(urllib.request.urlopen(request,timeout=180))
        try:
            code=json.loads(result['message']['content'])['call']
        except (json.JSONDecodeError, KeyError):
            code='?'
        saved.append(code if code in options else '?')
        CACHE.write_text('\n'.join(saved)+'\n')
        if len(saved)%10==0:
            print('evaluated',len(saved),flush=True)


def analyse():
    import pandas as pd
    from model_first import check
    from audit_tables import evaluate,registry
    d=pd.read_csv(OUT/'order_items.csv')
    rows=cases()
    assert d.question.tolist()==[q['question'] for q in rows]
    if CACHE.exists():
        codes=CACHE.read_text().splitlines()
    else:
        stored=pd.read_csv(OUT/'transfer_items.csv')
        assert d.item.equals(stored.item) and d.gold.equals(stored.gold)
        codes=stored.large.tolist()
    assert len(codes)==len(d)
    d['large']=codes
    d['routed']=[check(q,k)[0] if k!='?' else '--' for q,k in zip(rows,codes)]
    outputs=['replay','app','large','routed']
    d[['item','block','pair','study','gold','reachable']+outputs].to_csv(OUT/'transfer_items.csv',index=False)
    totals=[]
    reg=registry()
    for method in outputs:
        for label,g in [('all',d),*d.groupby('pair'),*d.groupby('study')]:
            scores=evaluate(g,method,reg)
            ok=g[method]==g.gold
            totals.append(dict(method=method,subset=label,**scores,
                 gain=(ok&(g.app!=g.gold)).sum(),loss=((~ok)&(g.app==g.gold)).sum(),
                 invalid=(g.large=='?').sum() if method in ['large','routed'] else 0))
    df=pd.DataFrame(totals)
    df.to_csv(OUT/'transfer_summary.csv',index=False)
    print(df[df.subset.eq('all')|df.method.eq('routed')].to_string(index=False))


if __name__=='__main__':
    if sys.argv[1:] == ['infer']:
        infer()
    else:
        analyse()
