"""Optional local generation of test paraphrases. Send only abstract task specifications to loopback."""
import json,urllib.request as req
from policy_schema import *
MODEL='batiai/qwen3.6-27b:q4'
def run():
    path=Path('private/paraphrases.jsonl')
    existing=read(path) if path.exists() else []
    for k,value in TOOLS.items():
        if k=='X':continue
        if any(t['gold'][0]==k for t in existing):continue
        sys='Write realistic questions for a research assistant. Use English. No answers, no enumerated lists and no patient details.'
        msg=('Study of infant face and object looking between 12 and 24 months in autism research. You are given a statistic to request. Generate eight concise, distinct questions, one per scope below, verbatim preserving Parent1 or Parent2 where given. Mention all roles explicitly for the pooled condition. Use different styles such as email, a peer reviewer, a lab note or a request for a table. Include only the requested statistic and scope. Keep each to 12 to 28 words. The two times are implicit. Do not invent findings, children, or numbers. Statistic: '+value+'. Ordered scopes: '+json.dumps(ROLES*2)+'. Return JSON with a questions array.')
        schema={'type':'object','properties':{'questions':{'type':'array','items':{'type':'string'},'minItems':8,'maxItems':8}},'required':['questions']}
        body={'model':MODEL,'messages':[{'role':'system','content':sys},{'role':'user','content':msg}],'think':False,'format':schema,'stream':False,'keep_alive':'3m','options':{'temperature':.65,'seed':411+ord(k),'num_ctx':2048,'num_predict':650}}
        result=json.load(req.urlopen(req.Request('http://127.0.0.1:11434/api/chat',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=360))
        questions=json.loads(result['message']['content'])['questions']
        assert len(questions)==8
        existing.extend({'gold':k+str(i%4),'question':q,'study':'asd','set':'paraphrase'} for i,q in enumerate(questions))
        write(path,existing)
        print(k,len(questions),result['eval_count'],flush=True)
if __name__=='__main__':run()
