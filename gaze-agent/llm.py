"""Train a constrained two-token research policy using local Qwen3 on Apple silicon."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
from policy_schema import *
import time,math,sys
import numpy as np
import mlx.core as mx
from mlx import nn,optimizers
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.models.base import create_attention_mask

def texts(tok,q):
    return tok.apply_chat_template([{'role':'user','content':prompt(q['question'],q['study'])}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
def getmodel():
    m,tokenizer=load('private/qwen')
    m.freeze()
    assert m.args.tie_word_embeddings and len(m.layers)==28
    return m,tokenizer
def attach(model,seed):
    mx.random.seed(seed)
    for block in model.layers[-8:]:
        for name in ('q_proj','v_proj'):
            obj=block.self_attn
            setattr(obj,name,LoRALinear.from_base(getattr(obj,name),r=8,scale=4.,dropout=0.))
    pars=tree_flatten(model.trainable_parameters())
    assert len(pars)==32 and all('lora_' in name for name,t in pars)
    print('Trainable',sum(x.size for _,x in pars),file=sys.stderr,flush=True)
def choices(tok):
    out=[]
    for seq in [LETTERS,'0123']:
        ids=[tok.encode(k,add_special_tokens=False) for k in seq]
        assert all(len(a)==1 for a in ids)
        out.append(mx.array([a[0] for a in ids]))
    return out
def batch(tok,questions,append=None):
    inp=[list(texts(tok,q)) for q in questions]
    pos=np.array([len(v)-1 for v in inp],dtype=np.int32)
    if append is not None:inp=[v+[j] for v,j in zip(inp,append)]
    w=max(map(len,inp))
    return mx.array([z+[0]*(w-len(z)) for z in inp]),mx.array(pos)
def scores(m,h,idx):
    return (h.astype(mx.float32)@m.model.embed_tokens(idx).astype(mx.float32).T)
def low(m,x):
    h=m.model.embed_tokens(x)
    mask=create_attention_mask(h)
    for l in m.layers[:-8]:h=l(h,mask,None)
    return h
def high(m,h):
    mask=create_attention_mask(h)
    for l in m.layers[-8:]:h=l(h,mask,None)
    return m.model.norm(h)
def route(m,t,rows):
    letters,nums=choices(t)
    pred=[]
    for a in range(0,len(rows),24):
        chunk=rows[a:a+24]
        x,p=batch(t,chunk)
        ar=mx.arange(len(chunk))
        logits=scores(m,m.model(x)[ar,p],letters)
        top=mx.argmax(logits,-1)
        tl=(letters[top]).tolist()
        x2,p2=batch(t,chunk,tl)
        assert (p==p2).all().item()
        s=scores(m,m.model(x2)[ar,p2+1],nums)
        j=mx.argmax(s,-1).tolist()
        L=top.tolist()
        conf=mx.max(mx.softmax(logits,axis=-1),axis=-1).tolist()
        sc=mx.max(mx.softmax(s,axis=-1),axis=-1).tolist()
        for q,ai,bi,v,w in zip(chunk,L,j,conf,sc):
            f=LETTERS[ai]
            single=f=='X' or q['study']=='tokyo'
            pred.append({'call':f+str(0 if single else bi),'confidence':v*(1 if single else w)})
    return pred
def train(m,t,seed,data=None):
    letters,nums=choices(t)
    if data is None:data=read("prompts/train.jsonl")
    assert len(data) in (1104,2544)
    il=np.array([LETTERS.index(r['gold'][0]) for r in data],dtype=np.int32)
    js=mx.array([int(r['gold'][1]) for r in data])
    ks=mx.array(il)
    x,p=batch(t,data,letters[ks].tolist())
    print('Training tensor',x.shape,flush=True)
    arrays=[]
    for a in range(0,len(data),24):
        h=low(m,x[a:a+24])
        mx.eval(h)
        arrays.append(h)
    h=mx.concatenate(arrays,0)
    mx.eval(h)
    # Check the unadapted layer split and tied output head before optimisation.
    tiny=x[:2];ix=mx.arange(2)
    ref=m.model(tiny)[ix,p[:2]]
    candidate=high(m,h[:2])[ix,p[:2]]
    eq=mx.max(mx.abs(scores(m,ref,letters)-m.model.embed_tokens.as_linear(ref)[:,letters])).item()
    err=mx.max(mx.abs(ref-candidate)).item()
    print('Split verification',eq,err,flush=True)
    assert eq<.55 and err<.65
    attach(m,seed)
    def cost(model,features,pos,actions,scopes):
        o=high(model,features)
        i=mx.arange(features.shape[0])
        logits=scores(model,o[i,pos],letters)
        s=scores(model,o[i,pos+1],nums)
        a=nn.losses.cross_entropy(logits,actions)
        b=nn.losses.cross_entropy(s,scopes)
        return (a+b*(actions!=len(LETTERS)-1)).mean()
    fn=nn.value_and_grad(m,cost)
    bsz=12;epochs=2;steps=epochs*(len(data)//bsz)
    opt=optimizers.AdamW(learning_rate=optimizers.cosine_decay(.00035,steps,end=.00004),weight_decay=.01)
    rng=np.random.default_rng(seed)
    for ep in range(epochs):
        order=rng.permutation(len(data))
        for k in range(0,len(data),bsz):
            idx=mx.array(order[k:k+bsz].astype(np.int32))
            val,grads=fn(m,h[idx],p[idx],ks[idx],js[idx])
            grads,_=optimizers.clip_grad_norm(grads,1.)
            opt.update(m,grads)
            mx.eval(val,opt.state,m.trainable_parameters())
            if k%240==0:print('epoch',ep+1,k,round(val.item(),4),round(time.time()-start,1),flush=True)
            assert np.isfinite(val.item())
    mx.save_safetensors(f'private/adapter-{seed}.safetensors',dict(tree_flatten(m.trainable_parameters())))
    m.eval()
def policy(seed=615):
    m,t=getmodel()
    if seed:
        attach(m,615 if seed=="factor" else seed)
        pars=mx.load(f'private/adapter-{seed}.safetensors')
        assert set(pars)==set(dict(tree_flatten(m.trainable_parameters())))
        m.load_weights(list(pars.items()),strict=False)
    m.eval()
    return m,t
if __name__=='__main__':
    start=time.time()
    rows=read('prompts/challenge.jsonl')+read('prompts/paraphrases.jsonl')
    assert len(rows)==359
    for seed in [int(a) for a in sys.argv[1:]] or [615,981,0]:
        m,t=getmodel()
        if seed:train(m,t,seed)
        else:m.eval()
        pred=route(m,t,rows)
        write(f'private/results-{seed}.jsonl',pred)
        print('Completed',seed,len(rows),round(time.time()-start,1),flush=True)
        del m,t
        mx.clear_cache()
