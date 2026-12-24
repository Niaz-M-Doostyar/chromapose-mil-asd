"""Secondary error-replay experiment. Train only on development material and first-draw questions."""
from policy_schema import *
from expand import expanded
def replay():
    import random
    rng=random.Random(8404)
    old=sum((read('prompts/'+x+'.jsonl') for x in ['challenge','paraphrases','new','fresh']),[])
    proposals=read('private/expanded.jsonl')+read('private/fresh-4401.jsonl')
    assert len(old)==len(proposals)==859
    hard=[r for r,p in zip(old,proposals) if r['gold']!=p['call']]
    data=old+hard+hard+rng.sample(expanded(),1008)
    # Counterbalance the directional vocabulary and source markers in the two-block study.
    for k,v in TOOLS.items():
        if k in 'XN':continue
        stat=v.replace('face','left').replace('object','right').replace('visits','blocks').replace('visit','block').replace('and partner role','and two trial blocks')
        for source in ['','In the iCatcher+ study, ','For left and right looking, ','Comparing the two infant trial blocks, ']:
            for question in ['please give the ','find the ','what is the ','report the ']:
                data.append(dict(study='tokyo',question=source+question+stat+'?',gold=k+'0'))
    rng.shuffle(data)
    print('development, hard, assembled',len(old),len(hard),len(data),flush=True)
    return data
def train():
    from llm import policy,choices,batch,low,high,scores,mx,np,nn,optimizers,tree_flatten
    import time
    start=time.time()
    m,t=policy(4401)
    m.train()
    mx.random.seed(8404)
    rows=replay()
    ops,roles=choices(t)
    targets=mx.array([LETTERS.index(r['gold'][0]) for r in rows])
    partner=mx.array([int(r['gold'][1]) for r in rows])
    tokens,pos=batch(t,rows,ops[targets].tolist())
    chunks=[]
    for i in range(0,len(rows),24):
        v=low(m,tokens[i:i+24]);mx.eval(v);chunks.append(v)
    h=mx.concatenate(chunks,0);mx.eval(h)
    print('cache',h.shape,round(time.time()-start),flush=True)
    def objective(model,v,p,y,d):
        z=high(model,v)
        ar=mx.arange(v.shape[0])
        a=nn.losses.cross_entropy(scores(model,z[ar,p],ops),y)
        b=nn.losses.cross_entropy(scores(model,z[ar,p+1],roles),d)
        return (a+b*(y!=len(LETTERS)-1)).mean()
    loss=nn.value_and_grad(m,objective)
    optim=optimizers.AdamW(learning_rate=optimizers.cosine_decay(.00016,2*((len(rows)+11)//12),end=.000015),weight_decay=.01)
    rng=np.random.default_rng(8404)
    for epoch in range(2):
        order=rng.permutation(len(rows))
        for i in range(0,len(rows),12):
            j=mx.array(order[i:i+12].astype(np.int32))
            v,g=loss(m,h[j],pos[j],targets[j],partner[j])
            g,_=optimizers.clip_grad_norm(g,1.)
            optim.update(m,g)
            mx.eval(v,optim.state,m.trainable_parameters())
            assert np.isfinite(v.item())
            if i%480==0:print(epoch,i,round(v.item(),4),round(time.time()-start),flush=True)
    pars=dict(tree_flatten(m.trainable_parameters()))
    assert sum(x.size for x in pars.values())==327680
    mx.save_safetensors('private/adapter-8404.safetensors',pars)
    print('complete',time.time()-start)
def test():
    from llm import policy,route
    rows=read('prompts/replicate.jsonl')
    assert len(rows)==220
    m,t=policy(8404)
    p=route(m,t,[dict(question=r['question'],study=r['study']) for r in rows])
    write('private/replicate-8404.jsonl',p)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='train':train()
    else:test()
