"""Independent text generator for an extension. This reads tool descriptions only."""
import os,re
os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
from policy_schema import TOOLS,write
from mlx_lm import load,generate
from mlx_lm.sample_utils import make_sampler
import mlx.core as mx
def make(p):
    m,t=load(p)
    mx.random.seed(147)
    out=Path('private/extra')
    out.mkdir(exist_ok=True)
    for k,stat in TOOLS.items():
        if k=='X':continue
        f=out/(k+'.txt')
        if f.exists():continue
        msg=('A lab studying autism measures how gaze toward faces and objects changes from 12 to 24 months. For this requested statistic, write five short standalone questions a researcher could ask a data analyst. Use a different wording for each question. Keep the meaning, whether a count, percentage, signed change or loss. Leave the choice of interaction partner to the analyst. Do not provide any answer, data, people or partner type. Only give a numbered list of five questions, one per line, in English. Statistic to ask for: '+stat+'.')
        prompt='<|start|>system<|message|>You are a scientific questionnaire writer.<|end|><|start|>user<|message|>'+msg+'<|end|><|start|>assistant<|channel|>final<|message|>'
        z=generate(m,t,prompt=prompt,max_tokens=350,sampler=make_sampler(temp=.55),verbose=False)
        z=z.split('<|return|>')[0].strip()
        if '<|' in z:raise ValueError('Expected final text only')
        f.write_text(z)
        print(k,len(z.split('?'))-1,flush=True)
if __name__=='__main__':
    import sys
    make(sys.argv[1])
