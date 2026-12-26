"""Diagnostic 27B comparison on a fixed prefix of the previously selected tables."""
import json,sys,hashlib,urllib.request
from external_operators import CACHE,ROOT,OPTIONS

CALLS=CACHE/'followup.json'
N=50
PROMPTS='e87317bae773f03a3227de08c8c7f16aed66a7a8487ac747c01f16c847e2f0ab'


def infer():
    path=CACHE/'prompts.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==PROMPTS
    strings=json.loads(path.read_text())[:6*N]
    ans=json.loads(CALLS.read_text()) if CALLS.exists() else []
    assert len(ans)<=len(strings) and set(ans)<=set(range(-1,6))
    for prompt in strings[len(ans):]:
        body=dict(model='batiai/qwen3.6-27b:q4',messages=[dict(role='user',content=prompt)],
                  format={'type':'object','properties':{'choice':{'type':'string','enum':list(OPTIONS)}},
                          'required':['choice']}, options=dict(temperature=0,seed=6194,num_ctx=4096,num_predict=32),
                  stream=False,think=False)
        request=urllib.request.Request('http://127.0.0.1:11434/api/chat',json.dumps(body).encode(),
                                      {'Content-Type':'application/json'})
        result=json.load(urllib.request.urlopen(request,timeout=180))
        try:
            code=json.loads(result['message']['content'])['choice']
        except (json.JSONDecodeError, KeyError):
            code='?'
        ans.append(OPTIONS.index(code) if code in list(OPTIONS) else -1)
        CALLS.write_text(json.dumps(ans))
        if len(ans)%20==0:
            print('evaluated',len(ans),flush=True)


def report():
    import pandas as pd
    from external_scores import analyse
    d=pd.read_csv(ROOT/'external_items.csv').query('block<@N').copy()
    f=ROOT/'external_followup_items.csv'
    if CALLS.exists():
        d['large']=json.loads(CALLS.read_text())
    else:
        stored=pd.read_csv(f)
        assert d.equals(stored[d.columns])
        d['large']=stored.large
    assert len(d)==6*N and d.large.isin(range(-1,6)).all()
    d['large_field']=d.groupby(['block','direction']).large.transform('first')
    d.to_csv(f,index=False)
    rows=[]
    for k in ('majority','linear','field','base','large','large_field'):
        r=analyse(d,'prefix',k)
        rows.append(dict(**r,invalid=(d[k]==-1).sum()))
    result=pd.DataFrame(rows)
    result.to_csv(ROOT/'external_followup_scores.csv',index=False,float_format='%.8f')
    print(result.round(3).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1:]==['infer']:
        infer()
    else:
        report()
