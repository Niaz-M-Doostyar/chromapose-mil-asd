"""Option-key audit on published questions. Never use this as a source of medical advice."""
import urllib.request as req
from literature_data import BASE,pull
from paraphrase import MODEL
from policy_schema import *
import csv,sys,re
REV='91c6572c454088bf71b679ad90aa8dffcd0d5868'
def get():
    import duckdb
    BASE.mkdir(exist_ok=True,parents=True)
    quiz=[];keys=[]
    for part in ['validation','train']:
        file=BASE/('mc-'+part+'.parquet')
        pull('https://huggingface.co/datasets/openlifescienceai/medmcqa/resolve/'+REV+'/data/'+part+'-00000-of-00001.parquet',file)
        t=duckdb.read_parquet(str(file))
        for i,q,a,b,c,d,k,m in duckdb.sql("select id,question,opa,opb,opc,opd,cop,choice_type from t where regexp_matches(lower(question),'autis|asperger') order by id").fetchall():
            assert k in range(4)
            quiz.append(dict(id=i,question=q,options=[a,b,c,d]))
            keys.append(dict(id=i,key='ABCD'[k],split=part,flag=m))
    print(len(quiz),len(set(x['question'].lower().strip() for x in quiz)))
    write(BASE/'quiz.jsonl',quiz)
    write(BASE/'keys.jsonl',keys)
def infer():
    path=BASE/'responses_mc4096.jsonl'
    responses=read(path) if path.exists() else []
    for i,q in enumerate(read(BASE/'quiz.jsonl')):
        if i<len(responses):
            assert q['id']==responses[i]['id']
            continue
        msg='Historical examination item. Choose the single option most likely to match the original examination answer key. Read negative wording carefully. Respond with one option letter.\n'+q['question']+'\n'+'\n'.join(l+'. '+a for l,a in zip('ABCD',q['options']))
        body={'model':MODEL,'messages':[{'role':'user','content':msg}],'think':False,'format':{'type':'string','enum':list('ABCD')},'stream':False,'keep_alive':'3m','options':{'temperature':0.,'seed':1517,'num_ctx':4096,'num_predict':10}}
        result=json.load(req.urlopen(req.Request('http://127.0.0.1:11434/api/chat',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=320))
        pred=json.loads(result['message']['content'])
        assert pred in list('ABCD')
        responses.append(dict(id=q['id'],answer=pred))
        write(path,responses)
        if i%10==0:print('exam',i+1,flush=True)
def score():
    gold=read(BASE/'keys.jsonl');pred=read(BASE/'responses_mc4096.jsonl')
    assert len(pred)==len(gold)
    with open('tables/exam.csv','w') as h:
        w=csv.writer(h)
        w.writerow(['index','split','flag','key','option','correct'])
        for i,(a,b) in enumerate(zip(gold,pred)):
            assert a['id']==b['id']
            w.writerow([i,a['split'],a['flag'],a['key'],b['answer'],int(b['answer']==a['key'])])
if __name__=='__main__':{'get':get,'infer':infer,'score':score}[sys.argv[1]]()
