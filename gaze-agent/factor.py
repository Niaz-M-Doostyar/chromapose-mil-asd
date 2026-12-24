"""Operation-only low-rank policy with a consistency penalty across three partner edits."""
import re
from policy_schema import *
def scope(q):
    if q['study']=='tokyo':return '0'
    s=q['question'].lower()
    tags=[bool(re.search(p,s)) for p in [r'\bexaminer\b',r'\b(parent ?1|first parent)\b',r'\b(parent ?2|second parent)\b']]
    return str(tags.index(True)+1) if sum(tags)==1 else ('0' if not any(tags) else '-')
def factor(r,c):
    if c[0]=='X':return 'X0'
    s=scope(r)
    return c[0]+s if s!='-' else '--'
def groups():
    rows=read('prompts/train.jsonl')
    idx=[]
    for k in range(14):
        for j in range(24):idx.append([k*72+j+24*n for n in range(3)])
    for j in range(1008,len(rows),3):idx.append([j,j+1,j+2])
    for a in idx:assert len({rows[i]['gold'][0] for i in a})==1
    return idx
def make_extra():
    rows=[]
    suffix=['all partner roles, averaged within child','Examiner','Parent1','Parent2']
    for k in LETTERS[:-1]:
        z=Path(f'private/extra/{k}.txt').read_text().strip()
        stems=[re.sub(r'^\s*\d+[.)]\s*','',s).strip() for s in z.splitlines() if s.strip()]
        assert len(stems)==5,(k,len(stems))
        for i,s in enumerate(stems):
            for j,v in enumerate(suffix):
                text=[s+' Limit the analysis to '+v+'.','Use '+v+'. '+s,s+' ['+v+']',v+' — '+s,'Select '+v+' for this calculation. '+s][i]
                rows.append({'study':'asd','set':'new writer','gold':k+str(j),'question':text})
    assert len(rows)==280
    write('prompts/new.jsonl',rows)
def train():
    from llm import getmodel,choices,batch,low,high,scores,attach,policy,route,mx,optimizers,nn,tree_flatten,np
    m,t=getmodel()
    letters,_=choices(t)
    data=read('prompts/train.jsonl')
    target=mx.array([LETTERS.index(q['gold'][0]) for q in data])
    tokens,pos=batch(t,data)
    h=[]
    for i in range(0,len(data),24):
        z=low(m,tokens[i:i+24]);mx.eval(z);h.append(z)
    h=mx.concatenate(h,0);mx.eval(h)
    attach(m,615)
    def loss(model,v,p,y,is_supported):
        a=high(model,v)
        z=scores(model,a[mx.arange(v.shape[0]),p],letters)
        cls=nn.losses.cross_entropy(z,y)
        lp=z-mx.logsumexp(z,axis=-1,keepdims=True)
        pr=mx.exp(lp).reshape(-1,3,len(LETTERS))
        centre=mx.mean(pr,axis=1,keepdims=True)
        js=mx.sum(pr*(lp.reshape(pr.shape)-mx.log(centre+1e-15)),axis=-1).reshape(-1)
        return mx.mean(cls+.75*js*is_supported)
    vg=nn.value_and_grad(m,loss)
    rng=np.random.default_rng(615)
    ids=np.array(groups(),dtype=np.int32)
    opt=optimizers.AdamW(learning_rate=optimizers.cosine_decay(.00035,184,end=.00004),weight_decay=.01)
    for ep in range(2):
        chunks=ids[rng.permutation(len(ids))].reshape(-1,12)
        for j,g in enumerate(chunks):
            i=mx.array(g);val,grad=vg(m,h[i],pos[i],target[i],i<1008)
            grad,_=optimizers.clip_grad_norm(grad,1.)
            opt.update(m,grad);mx.eval(val,opt.state,m.trainable_parameters())
            assert np.isfinite(val.item())
            if j%30==0:print('epoch',ep+1,j,round(val.item(),4),flush=True)
    mx.save_safetensors('private/adapter-factor.safetensors',dict(tree_flatten(m.trainable_parameters())))
def predict():
    from llm import route,policy
    new=read('prompts/new.jsonl')
    m,t=policy('factor')
    write('private/results-factor.jsonl',route(m,t,read('prompts/challenge.jsonl')+read('prompts/paraphrases.jsonl')+new))
    del m,t
    for k in [615,981,0]:
        m,t=policy(k)
        write(f'private/new-{k}.jsonl',route(m,t,new))
        del m,t
if __name__=='__main__':
    import sys
    for act in sys.argv[1:]:{'train':train,'new':make_extra,'predict':predict}[act]()
