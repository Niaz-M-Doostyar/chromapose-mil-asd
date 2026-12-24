"""Supplementary offline prompt-only local comparison. One user question per request, no outcome data."""
from paraphrase import MODEL
from policy_schema import *
import urllib.request as req
def run():
    path=Path('private/large.jsonl')
    rows=read('prompts/challenge.jsonl')+read('prompts/paraphrases.jsonl')
    existing=read(path) if path.exists() else []
    for i,r in enumerate(rows):
        if i<len(existing):continue
        scope='0' if r['study']=='tokyo' else '0123'
        actions=[k+j for k in LETTERS for j in scope if k!='X' or j=='0']
        spec={'type':'string','enum':actions}
        body={'model':MODEL,'messages':[{'role':'user','content':prompt(r['question'],r['study'])}],'think':False,'format':spec,'stream':False,'keep_alive':'90s','options':{'temperature':0.,'seed':17,'num_ctx':1024,'num_predict':10}}
        result=json.load(req.urlopen(req.Request('http://127.0.0.1:11434/api/chat',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=150))
        z=json.loads(result['message']['content'])
        assert z in actions
        with path.open('a') as h:h.write(json.dumps({'call':z})+'\n')
        if i%30==0:print('done',i+1,flush=True)
if __name__=='__main__':run()
