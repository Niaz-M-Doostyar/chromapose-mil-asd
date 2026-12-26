"""Reversible menu task over computed scanpath statistics. No participant records in prompts."""
from pathlib import Path
import json
import sys
import hashlib

# (tool name, brief description shown in the menu, noun phrase used in questions)
TOOLS = {
    'roster': ('Number of children on the full participant roster', 'number of children listed in the study'),
    'linked': ('Number of distinct children with at least one linked scanpath image', 'number of children who supplied an image'),
    'files': ('Total number of available scanpath images', 'number of available image files'),
    'per_roster': ('Image count divided by all rostered participants, including participants with zero images', 'average image count per child including those with no files'),
    'per_linked': ('Image count divided by the number of people with one or more images', 'average image count among children who have files'),
    'ink_image': ('Mean percentage of the canvas covered by drawn pixels, giving each image equal weight', 'average trace coverage with equal weight per image'),
    'ink_child': ('Mean percentage of the canvas covered by drawn pixels, averaging within each child first', 'average trace coverage with equal weight per child'),
    'centre_image': ('Mean percentage of trace pixels in the central rectangle, giving each image equal weight', 'mean central share of the trace with equal weight per image'),
    'centre_child': ('Mean percentage of trace pixels in the central rectangle, averaging within each child first', 'mean central share of the trace with equal weight per child')
}
PAIRS = [('roster','linked'),('linked','files'),('per_roster','per_linked'),
         ('ink_image','ink_child'),('centre_image','centre_child'),('ink_child','centre_child')]


def cases():
    out = []
    for contrast,(a,b) in enumerate(PAIRS,1):
        for frame in ('alone','have_first','have_last','omit_first','omit_last'):
            for target,other in [(a,b),(b,a)]:
                x,y = TOOLS[target][1],TOOLS[other][1]
                ask = 'Please report the '+x+' for the whole study.'
                clause = ('I already have the '+y+' for this analysis.' if frame.startswith('have')
                          else 'Leave out the '+y+' for now.')
                text = (ask if frame=='alone' else
                        (clause+' '+ask if frame.endswith('first') else ask+' '+clause))
                for left,right in [(a,b),(b,a)]:
                    out.append(dict(item=len(out),contrast=contrast,frame=frame,question=text,
                                    A=left,B=right,gold=target))
    assert len(out)==120
    return out


def task(row):
    return ('Choose the calculation the analyst is asking for in a study of eye-tracking images. '
            'The analyst may also mention a different quantity as background. '
            'Select one option. Reply with A or B only.\nA. '+TOOLS[row['A']][0]+
            '\nB. '+TOOLS[row['B']][0]+'\nAnalyst: '+row['question'])


def prompts():
    return [task(r) for r in cases()]


def small(seed):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from mlx_lm.utils import dequantize_model
    from llm import policy
    m,t = policy(seed)
    m = dequantize_model(m)
    m.set_dtype(mx.float32)
    m.eval()
    mx.eval(m.parameters())
    ids = [t.encode(v,add_special_tokens=False) for v in 'AB']
    assert all(len(k)==1 for k in ids)
    tokens = mx.array([v[0] for v in ids])
    texts = prompts()
    ans = []
    for i in range(0,len(texts),4):
        raw = [t.apply_chat_template([dict(role='user',content=q)],tokenize=True,
                   add_generation_prompt=True,enable_thinking=False) for q in texts[i:i+4]]
        n = max(map(len,raw))
        v = mx.array([list(r)+[0]*(n-len(r)) for r in raw])
        pos = mx.array([len(r)-1 for r in raw])
        h = m.model(v)[mx.arange(len(raw)),pos]
        logits = h @ m.model.embed_tokens(tokens).T
        ans.extend('AB'[k] for k in mx.argmax(logits,axis=-1).tolist())
        print('evaluated',seed,len(ans),flush=True)
    Path(f'private/image-choice-{seed}.txt').write_text(''.join(ans)+'\n')


def large():
    import urllib.request
    model='batiai/qwen3.6-27b:q4'
    path=Path('private/image-choice-large.txt')
    ans=path.read_text().strip() if path.exists() else ''
    assert set(ans)<=set('AB?')
    for s in prompts()[len(ans):]:
        body=dict(model=model,messages=[dict(role='user',content=s)],
                  format={'type':'object','properties':{'choice':{'type':'string','enum':['A','B']}},
                          'required':['choice']}, options=dict(temperature=0,seed=6194,num_ctx=4096,num_predict=32),
                  stream=False,think=False)
        request=urllib.request.Request('http://127.0.0.1:11434/api/chat',json.dumps(body).encode(),
                                      {'Content-Type':'application/json'})
        result=json.load(urllib.request.urlopen(request,timeout=180))
        try:
            code=json.loads(result['message']['content'])['choice']
        except (json.JSONDecodeError, KeyError):
            code='?'
        ans+=code if code in ('A','B') else '?'
        path.write_text(ans+'\n')
        if len(ans)%10==0:
            print('evaluated',model,len(ans),flush=True)


if __name__=='__main__':
    k=sys.argv[1]
    if k=='large':
        large()
    elif k=='check':
        print(len(prompts()),hashlib.sha256('\n'.join(prompts()).encode()).hexdigest())
    elif k in ('0','8404'):
        small(int(k))
    else:
        raise SystemExit('Use check, 0, 8404 or large.')
