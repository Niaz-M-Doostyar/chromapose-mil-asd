"""Rebuild the private evidence index from public bibliographic identifiers. No participant records."""
import json,re,urllib.request as req,time,html,subprocess
from urllib.parse import urlencode
from pathlib import Path
BASE=Path('iteration/private')
SPEC=Path('literature_pmids.txt')
URL='https://www.ebi.ac.uk/europepmc/webservices/rest/search?'
REV='d197a40e378bca542b342e6a9fd8b58f3311e72c'
def pull(url,out):
    if not out.exists():
        part=out.with_suffix('.gzpart')
        subprocess.run(['curl','--compressed','--retry','3','--max-time','360','-fsSL',url,'-o',str(part)],check=True)
        part.replace(out)
def questions():
    import duckdb
    BASE.mkdir(exist_ok=True,parents=True)
    pull('https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json',BASE/'pubmedqa.json')
    out=[]
    for split in ['train','test']:
        path=BASE/(split+'.parquet')
        pull('https://huggingface.co/datasets/enelpol/rag-mini-bioasq-with-metadata/resolve/'+REV+'/question-answer-passages/'+split+'-00000-of-00001.parquet',path)
        for q,a,i,ids in duckdb.read_parquet(str(path)).fetchall():
            if re.search('autis|asperger|\\basd\\b',q,re.I):out.append(dict(source='BioASQ',split=split,id=str(i),q=q,a=a,refs=[str(j) for j in ids]))
    for k,v in json.loads((BASE/'pubmedqa.json').read_text()).items():
        if re.search('autis|asperger|\\basd\\b',v['QUESTION'],re.I):
            out.append(dict(source='PubMedQA',id=k,q=v['QUESTION'],a=v['LONG_ANSWER'],refs=[k],decision=v['final_decision'],context=v['CONTEXTS']))
    return sorted(out,key=lambda x:int(x['id']))
def clean(x):return re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]*>',' ',x))).strip()
def ask(query,tag,n=40,core=False,cursor='*'):
    p=BASE/(tag+'.json')
    pull(URL+urlencode(dict(query=query,format='json',pageSize=n,resultType='core' if core else 'lite',cursorMark=cursor)),p)
    return json.loads(p.read_text())
def build():
    qa=questions()
    print('Expert sets',len(qa),flush=True)
    (BASE/'questions.json').write_text(json.dumps(qa,indent=1))
    if not SPEC.exists():
        ids={i:'pool' for item in qa for i in item['refs'] if item['source']=='BioASQ'}
        cur='*';num=0;other=0
        for i in range(15):
            d=ask('TITLE:autis* AND HAS_ABSTRACT:y AND SRC:MED AND LANG:eng AND FIRST_PDATE:[2022-01-01 TO 2025-12-31] sort_date:y','autismtitles'+str(i),1000,False,cur)
            for r in d['resultList']['result']:
                k=r['id'];q=clean(r.get('title',''))
                if k in ids or len(q)<24 or not re.search('autis',q,re.I) or k==qa[-1]['id']:continue
                if q.rstrip('.').endswith('?') and num<120:
                    ids[k]='title';num+=1
                elif other<300 and '?' not in q:
                    ids[k]='pool';other+=1
            print('indexed',num,other,flush=True)
            if num>=120 and other>=300:break
            cur=d['nextCursorMark']
        SPEC.write_text(''.join(k+' '+v+'\n' for k,v in sorted(ids.items())))
    ids=dict(s.split() for s in SPEC.read_text().splitlines())
    docs={}
    keys=list(ids)
    from concurrent.futures import ThreadPoolExecutor
    def chunk(j):
        batch=keys[j:j+30]
        d=ask('SRC:MED AND ('+' OR '.join('EXT_ID:'+x for x in batch)+')','core'+str(j),len(batch),True)
        for r in d['resultList']['result']:
            k=r['id'];q=clean(r.get('title',''))
            text=clean(r.get('abstractText',''))
            if len(text)>=150 and k in batch:docs[k]=dict(q=q,body=text,kind=ids[k])
        print(j,len(docs),flush=True)
        time.sleep(.3)
    with ThreadPoolExecutor(max_workers=3) as t:list(t.map(chunk,range(0,len(keys),30)))
    docs=dict(sorted(docs.items()))
    print('abstracts',len(docs),'questions',sum(x['kind']=='title' for x in docs.values()))
    (BASE/'abstracts.json').write_text(json.dumps(docs,indent=1))
if __name__=='__main__':build()
