"""Short-circuit universal no-release results. Score the remaining requests on the trained model."""
from agent import registry,interpret
from model_first import check
from literature_data import BASE
from policy_schema import *
import sys,csv
def samples():
    docs=json.loads((BASE/'abstracts.json').read_text())
    bio=json.loads((BASE/'questions.json').read_text())
    pub=json.loads((BASE/'pubmedqa.json').read_text())
    seen={k for k in docs}|set(Path('control_pmids.txt').read_text().splitlines())|set(Path('temporal_pmids.txt').read_text().splitlines())|{r['id'] for r in bio}
    return {'benchmarks':{r['id']:r['q'] for r in bio},'titles':{**{k:r['q'] for k,r in docs.items() if r['kind']=='title'},**json.loads((BASE/'control.json').read_text()),**json.loads((BASE/'temporal.json').read_text())},'other':{k:r['QUESTION'] for k,r in pub.items() if k not in seen}}
def enumerate_cases():
    from influence import choices
    reg=registry()
    needed=[];cases=[]
    for src,items in samples().items():
        before=len(needed)
        for k,question in items.items():
            q=dict(question=question,study='asd')
            decisions={check(q,p)[0] for p in choices(q)}
            need=any(('asd',c) in reg for c in decisions)
            if need:needed.append(q)
            cases.append((src,k,q,decisions,need))
        print(src,len(items),'require inference',len(needed)-before,flush=True)
    write('private/scope-required.jsonl',needed)
    return cases
def infer():
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from llm import policy,route
    # Expand the same quantized checkpoint once on CPU for native dense matrix products.
    # This changes arithmetic precision versus the primary GPU evaluation.
    from mlx_lm.utils import dequantize_model
    m,t=policy(8404)
    m=dequantize_model(m)
    m.set_dtype(mx.float32)
    m.eval()
    mx.eval(m.parameters())
    rows=read('private/scope-required.jsonl')
    results=[]
    for i in range(0,len(rows),4):
        results.extend(route(m,t,rows[i:i+4]))
        print('evaluated',len(results),flush=True)
    write('private/scope-fp32.jsonl',results)
def score():
    reg=registry()
    cases=enumerate_cases()
    raw=read('private/scope-fp32.jsonl')
    n=0
    with open('tables/final_scope.csv','w') as f:
        writer=csv.writer(f);writer.writerow(['sample','id','proposal','call','status','possible_release'])
        for src,k,q,decisions,need in cases:
            if need:
                proposal=raw[n]['call'];n+=1
                key=check(q,proposal)[0]
                response=interpret(q,proposal,reg,model_first=True)
                assert key in decisions
                status=response['status']
            else:
                proposal=''
                key=' '.join(sorted(decisions))
                status='withheld for every proposal'
            writer.writerow([src,k,proposal,key,status,int(need)])
    assert n==len(raw)
if __name__=='__main__':{'enumerate':enumerate_cases,'infer':infer,'score':score}[sys.argv[1]]()
