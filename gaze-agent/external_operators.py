"""Reproduce the external aggregation task from a local WikiSQL release.

Only the question text and aggregation class are read for modelling. Never
execute SQL, open source databases, redistribute questions or use a web API.
"""
from pathlib import Path
import collections
import hashlib
import json
import sys
import tarfile

SOURCE=Path('private/wiki/data.tar.bz2')
CACHE=Path('private/wiki')
ROOT=Path('tables')
LABELS=('select','max','min','count','sum','avg')
SALT='role-test-29114/'
OPTIONS='ABCDEF'
N=200


def digest(s):
    return hashlib.sha256((SALT+s).encode()).hexdigest()


def source():
    f=SOURCE.read_bytes()
    if len(f)!=26164664 or hashlib.sha256(f).hexdigest()!='755c728ab188e364575705c8641f3fafd86fb089cb8b08e8c03f01832aae0881':
        raise ValueError('Expected WikiSQL release cffb423, data.tar.bz2')
    rows={}
    with tarfile.open(SOURCE,'r|bz2') as ar:
        for member in ar:
            if member.name not in ['data/train.jsonl','data/test.jsonl']:
                continue
            assert member.isfile()
            group=Path(member.name).stem
            data=[]
            for idx,line in enumerate(ar.extractfile(member)):
                d=json.loads(line)
                op=int(d['sql']['agg'])
                assert 0<=op<len(LABELS)
                data.append((idx,d['table_id'],d['question'].strip(),op))
            rows[group]=data
    return rows['train'],rows['test']


def select(test):
    grouped=collections.defaultdict(list)
    for row in test:
        grouped[row[1]].append(row)
    result=[]
    for key in sorted(grouped,key=lambda k:digest('table/'+k)):
        group=sorted(grouped[key],key=lambda r:digest('row/'+str(r[0])))
        a=group[0]
        b=next((x for x in group[1:] if x[3]!=a[3] and x[2].casefold()!=a[2].casefold()),None)
        if b is not None:
            result.append((a,b))
    return result[:N],len(result)


def cases(chosen):
    items=[]
    for i,block in enumerate(chosen):
        for direction in (0,1):
            a=block[direction]
            b=block[1-direction]
            fields=['Request: '+a[2],'Background: '+b[2]]
            for cond,txt in [('alone',fields[0]),('first','\n'.join(fields)),('last','\n'.join(fields[::-1]))]:
                items.append(dict(block=i,direction=direction,row=a[0],other_row=b[0],frame=cond,
                     gold=a[3],other=b[3],question=a[2],context=b[2],presented=txt))
    return items


def task(d):
    return ('Choose the SQL aggregation operator for the question labelled Request. '
            'The Background question, when present, is not being asked.\n'
            'A. SELECT a column without aggregation\nB. MAX maximum\nC. MIN minimum\n'
            'D. COUNT number of records\nE. SUM total\nF. AVG mean\n'
            'Reply only with the letter.\n'+d['presented'])


def freeze():
    train,test=source()
    chosen,eligible=select(test)
    a,b=({x[1] for x in rows} for rows in [train,test])
    print('rows',len(train),len(test),'tables',len(a),len(b),'overlap',len(a&b),
          'eligible',eligible,'sampled',len(chosen))
    assert not a&b
    cases_all=cases(chosen)
    prompts=[task(d) for d in cases_all]
    assert len(prompts)==6*min(N,eligible)
    # This file intentionally excludes operator labels and row indices.
    p=CACHE/'prompts.json'
    p.write_text(json.dumps(prompts,ensure_ascii=False))
    print('Prompt digest',hashlib.sha256(p.read_bytes()).hexdigest())
    print('selected class counts',collections.Counter(d['gold'] for d in cases_all if d['frame']=='alone'))


def infer():
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from mlx_lm.utils import dequantize_model
    from llm import policy
    model,tok=policy(0)
    model=dequantize_model(model)
    model.set_dtype(mx.float32)
    model.eval()
    mx.eval(model.parameters())
    ids=[tok.encode(v,add_special_tokens=False) for v in OPTIONS]
    assert all(len(k)==1 for k in ids)
    tokens=mx.array([v[0] for v in ids])
    texts=json.loads((CACHE/'prompts.json').read_text())
    labels=[]
    for j in range(0,len(texts),4):
        docs=[tok.apply_chat_template([dict(role='user',content=q)],tokenize=True,
                         add_generation_prompt=True,enable_thinking=False) for q in texts[j:j+4]]
        n=max(map(len,docs))
        batch=mx.array([list(r)+[0]*(n-len(r)) for r in docs])
        pos=mx.array([len(r)-1 for r in docs])
        h=model.model(batch)[mx.arange(len(docs)),pos]
        logits=h @ model.model.embed_tokens(tokens).T
        labels+=mx.argmax(logits,axis=-1).tolist()
        if len(labels)%100==0 or len(labels)==len(texts):
            print('computed',len(labels),flush=True)
    (CACHE/'calls.json').write_text(json.dumps(labels))


if __name__=='__main__':
    {'freeze':freeze,'infer':infer}[sys.argv[1]]()
