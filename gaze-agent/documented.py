"""Post hoc stronger prompting baseline using exact tool definitions. No results or identifiers."""
from policy_schema import *
from paraphrase import MODEL
import urllib.request as req
def documented(study):
    a=['You route group-level questions in a research dataset to the correct calculation. Select exactly one function letter and one partner scope digit. Names of measures in each question determine the operation, not the desired result. Never make individual or clinical inferences. Use X0 if unsupported. A question about aggregate statistics is allowed.']
    if study=='asd':
        a+=['Dataset ASD-FEAT. Paired measurements at months 12 and 24. Each participant may have more than one role pair. If asked about gaze change, use 24 minus 12. Use 0 for all roles, 1 for examiner, 2 for Parent1, 3 for Parent2.']
    else:a+=['Dataset Tokyo. Use scope 0 for all. Pairs refer to two blocks of trials per infant. iCatcher is the automated system.']
    for k,v in TOOLS.items():
        if study=='tokyo':
            if k=='N':continue
            v=v.replace('face','left').replace('object','right').replace('visits','blocks').replace('visit','block').replace('counting every child and partner role separately','one block comparison per child')
        a.append(k+' '+v)
    a+=['Use the JSON field call. Return the two-character code only in this field.']
    return '\n'.join(a)
def run():
    rows=sum([read('prompts/'+k+'.jsonl') for k in ('challenge','paraphrases','new')],[])
    path=Path('private/documented.jsonl')
    n=len(read(path)) if path.exists() else 0
    for i,r in enumerate(rows):
        if i<n:continue
        study=r['study']
        actions=[k+j for k in LETTERS for j in ('0' if study=='tokyo' else '0123') if (k!='X' or j=='0') and (k!='N' or study!='tokyo')]
        spec={'type':'object','properties':{'call':{'type':'string','enum':actions}},'required':['call']}
        body={'model':MODEL,'messages':[{'role':'system','content':documented(study)},{'role':'user','content':r['question']}],'think':False,'format':spec,'stream':False,'keep_alive':'60s','options':{'temperature':0.,'seed':17,'num_ctx':2048,'num_predict':30}}
        res=json.load(req.urlopen(req.Request('http://127.0.0.1:11434/api/chat',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=120))
        pred=json.loads(res['message']['content'])['call']
        assert pred in actions
        with path.open('a') as f:f.write(json.dumps({'call':pred})+'\n')
        if i%40==0:print(i+1,flush=True)
if __name__=='__main__':run()
