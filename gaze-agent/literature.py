"""Question-only retrieval, then local evidence reading. Reference answers are never in the model prompt."""
from pathlib import Path
import json,re,math,sys,urllib.request as req,hashlib,csv
from collections import Counter
from literature_data import BASE,clean
from paraphrase import MODEL
from policy_schema import read,write
def norm(t):return ' '.join(re.findall('[a-z0-9]+',t.lower()))
def table(name,rows):
    Path('tables').mkdir(exist_ok=True)
    with open('tables/'+name+'.csv','w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def search():
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np
    docs=json.loads((BASE/'abstracts.json').read_text())
    qa=json.loads((BASE/'questions.json').read_text())
    ids=sorted(docs)
    titles=[dict(q=docs[k]['q'],refs=[k],id=k,source='title') for k in ids if docs[k]['kind']=='title']
    # Strip repetitions of the complete title before constructing the index.
    texts=[norm(docs[k]['body']).replace(norm(docs[k]['q']),' ') for k in ids]
    rows=[r for r in qa if r['source']=='BioASQ']+titles
    questions=[norm(r['q']) for r in rows]
    def scores(analyzer,ngram,stop):
        v=TfidfVectorizer(analyzer=analyzer,ngram_range=ngram,sublinear_tf=True,stop_words=stop,dtype=np.float32)
        index=v.fit_transform(texts)
        return (v.transform(questions)@index.T).toarray()
    w=scores('word',(1,2),'english')
    c=scores('char_wb',(3,5),None)
    info=[];tasks=[]
    for r,word,char in zip(rows,w,c):
        refs=set(r['refs'])
        result=dict(source=r['source'],id=r['id'],candidates=len(ids),relevant=len(refs),available=len(set(ids)&refs))
        for name,score in [('word',word),('hybrid',(word+char)/2)]:
            order=[ids[j] for j in np.argsort(-score,kind='stable')]
            ranks=[i+1 for i,k in enumerate(order) if k in refs]
            result[name+'_rank']=min(ranks,default=len(ids)+1)
            result[name+'_hit1']=int(bool(set(order[:1])&refs))
            result[name+'_hit5']=int(bool(set(order[:5])&refs))
            result[name+'_recall5']=len(set(order[:5])&refs)/len(refs)
        result['retrieved']=' '.join(order[:5])
        info.append(result)
        if r['source']=='BioASQ':
            tasks.append(dict(id=r['id'],question=r['q'],context=[{'pmid':i,'text':docs[i]['body']} for i in order[:5]]))
    for r in qa:
        if r['source']=='PubMedQA':tasks.append(dict(id=r['id'],question=r['q'],context=[{'pmid':r['id'],'text':' '.join(r['context'])}]))
    assert len(tasks)==11
    write(BASE/'reader.jsonl',tasks)
    table('evidence_retrieval',info)
    for src in ['title','BioASQ']:
        s=[r for r in info if r['source']==src]
        print(src,len(s),len(ids),{k:sum(r[k] for r in s) for k in ('word_hit1','word_hit5','hybrid_hit1','hybrid_hit5','available','relevant')})
    print('Repetitions removed',sum(norm(docs[k]['q']) in norm(docs[k]['body']) for k in ids))
    print('Duplicate bodies',len(texts)-len(set(texts)))
    Path('iteration/corpus.sha256').write_text(''.join(hashlib.sha256(docs[k]['body'].encode()).hexdigest()+'  '+k+'\n' for k in ids))
def answer():
    path=BASE/'responses.jsonl'
    results=read(path) if path.exists() else []
    for i,v in enumerate(read(BASE/'reader.jsonl')):
        if i<len(results):
            assert results[i]['id']==v['id']
            continue
        docs=v['context'];q=v['question']
        prompt=('You are evaluating a biomedical literature benchmark. Report only findings supported by the supplied text. Do not give medical advice. Distinguish tentative associations from causal evidence. For a yes/no question choose yes, no or maybe. For a list or summary choose open. If there is insufficient evidence choose maybe and say why. Write a short answer of up to 75 words. Cite each source you rely on using the supplied PubMed numbers in the separate citations field. No other sources.\nQuestion: '+q+'\nEvidence:\n'+'\n'.join('[PMID '+d['pmid']+'] '+d['text'] for d in docs))
        schema={'type':'object','properties':{'decision':{'type':'string','enum':['yes','no','maybe','open']},'answer':{'type':'string'},'citations':{'type':'array','items':{'type':'string','enum':[d['pmid'] for d in docs]},'maxItems':len(docs)}},'required':['decision','answer','citations']}
        body={'model':MODEL,'messages':[{'role':'user','content':prompt}],'think':False,'format':schema,'stream':False,'keep_alive':'90s','options':{'temperature':0.,'seed':6190,'num_ctx':12288,'num_predict':500}}
        result=json.load(req.urlopen(req.Request('http://127.0.0.1:11434/api/chat',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=450))
        assert result['done_reason']!='length' and result['prompt_eval_count']<11788
        z=json.loads(result['message']['content'])
        assert set(z['citations'])<=set(d['pmid'] for d in docs)
        results.append(dict(id=v['id'],tokens=result['prompt_eval_count'],**z))
        write(path,results)
        print('read',v['id'],result['prompt_eval_count'],flush=True)
def f1(a,b):
    x,y=[Counter(norm(z).split()) for z in (a,b)]
    return 2*sum((x&y).values())/max(1,sum(x.values())+sum(y.values()))
def score():
    gold={q['id']:q for q in json.loads((BASE/'questions.json').read_text())}
    pred=read(BASE/'responses.jsonl')
    assert len(pred)==len(gold)==len(set(p['id'] for p in pred))
    rows=[]
    for p in pred:
        r=gold[p['id']]
        cited=set(p['citations']);shared=set(r['refs']) & cited
        decision=r.get('decision','')
        if not decision and re.match(r'^\s*(yes|no)\b',r['a'],re.I):decision=norm(r['a']).split()[0]
        rows.append(dict(id=p['id'],source=r['source'],decision=p['decision'],reference_prefix=decision,exact_decision=int(p['decision']==decision) if decision else '',tokens=p['tokens'],cited=len(cited),linked=len(shared),any_linked=int(bool(shared)),token_f1=round(f1(r['a'],p['answer']),5),match=int(norm(p['answer'])==norm(r['a'])),citations=' '.join(sorted(cited))))
    table('evidence_reader',rows)
    for r in rows:print(r['id'],r['decision'],r['reference_prefix'],r['exact_decision'],r['linked'],r['cited'],r['token_f1'])
if __name__=='__main__':
    {'index':search,'read':answer,'score':score}[sys.argv[1]]()
