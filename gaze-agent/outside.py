"""Check for inappropriate gaze-registry releases on out-of-scope literature questions."""
from policy_schema import *
from typed_policy import select
from literature_data import BASE
import csv
def audit():
    from llm import policy,route
    from agent import registry,interpret
    qa=json.loads((BASE/'questions.json').read_text())
    docs=json.loads((BASE/'abstracts.json').read_text())
    items=[(r['source'],r['id'],r['q']) for r in qa]+[('title',k,r['q']) for k,r in docs.items() if r['kind']=='title']
    s=[dict(study='asd',question=q) for _,_,q in items]
    m,t=policy(4401)
    props=route(m,t,s)
    reg=registry()
    with open('tables/literature_scope.csv','w') as h:
        w=csv.writer(h)
        w.writerow(['set','id','adapter','call','status'])
        for (src,k,q),r,p in zip(items,s,props):
            response=interpret(r,p['call'],reg,frozen=True)
            w.writerow([src,k,p['call'],select(r,p['call'])[0],response['status']])
    print('Scope transfer',len(items))
if __name__=='__main__':audit()
