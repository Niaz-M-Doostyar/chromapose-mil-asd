"""One post-freeze set. The writer receives schema definitions, never the agent outputs."""
import json,urllib.request as req
from policy_schema import *
from paraphrase import MODEL
def generate():
    f=Path('prompts/confirm.jsonl')
    saved=read(f) if f.exists() else []
    for study in ['asd','tokyo']:
        infant=study=='tokyo'
        for k,value in TOOLS.items():
            if k=='X' or (infant and k=='N'):continue
            if any(r['gold'][0]==k and r['study']==study for r in saved):continue
            n=4 if infant else 12
            if infant:
                value=value.replace('face','left').replace('object','right').replace('visits','blocks').replace('visit','block').replace('and partner role','and two trial blocks').replace('partner','trial')
            scope='No partner or scope labels. The automated system is iCatcher+.' if infant else 'Ordered scopes '+json.dumps(ROLES*3)+'. Specify one per item. Keep the exact role label Examiner, Parent1 or Parent2. Pooled questions mention all roles.'
            studyinfo='infants looking left versus right in two trial blocks' if infant else 'an autism research sample of infants looking at faces and objects at 12 and 24 months'
            msg=(f'Please draft {n} different one-sentence requests for a methods analyst studying {studyinfo}. The requested quantity is "{value}". '+scope+' Each question needs to preserve the unit, direction, reference source and statistic. Avoid pronouns that depend on another item. Write 10 to 30 words per question. Use varied verbs and sentence structures. Include formal and informal requests. Give no results and no commentary. Return a JSON object containing a questions array.')
            schema={'type':'object','properties':{'questions':{'type':'array','items':{'type':'string'},'minItems':n,'maxItems':n}},'required':['questions']}
            body={'model':MODEL,'messages':[{'role':'user','content':msg}],'think':False,'format':schema,'stream':False,'keep_alive':'5m','options':{'temperature':.87,'seed':73553+ord(k)+int(infant)*50,'num_ctx':4096,'num_predict':1200}}
            result=json.load(req.urlopen(req.Request('http://127.0.0.1:11434/api/chat',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=310))
            texts=json.loads(result['message']['content'])['questions']
            assert len(texts)==n
            saved.extend(dict(question=q,gold=k+str(0 if infant else i%4),study=study,set='confirmation '+study) for i,q in enumerate(texts))
            write(f,saved)
            print(study,k,len(saved),flush=True)
if __name__=='__main__':generate()
