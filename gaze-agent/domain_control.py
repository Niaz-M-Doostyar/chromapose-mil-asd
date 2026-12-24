"""Older, non-overlapping publication years for a second test of inappropriate numerical release."""
from pathlib import Path
from literature_data import BASE,ask,clean
import csv,sys,json,re
def get():
    path=Path('control_pmids.txt')
    if path.exists():
        selected=path.read_text().splitlines()
        titles={}
        for i in range(0,len(selected),30):
            b=selected[i:i+30]
            d=ask('SRC:MED AND ('+' OR '.join('EXT_ID:'+k for k in b)+')','controlbatch'+str(i),len(b))
            for v in d['resultList']['result']:titles[v['id']]=clean(v['title'])
        assert set(selected)==set(titles)
    else:
        cur='*';titles={}
        for i in range(12):
            d=ask('TITLE:autis* AND HAS_ABSTRACT:y AND SRC:MED AND LANG:eng AND FIRST_PDATE:[2016-01-01 TO 2021-12-31] sort_date:y','controlpage'+str(i),1000,False,cur)
            for v in d['resultList']['result']:
                q=clean(v.get('title',''))
                if len(q)>=24 and re.search('autis',q,re.I) and q.rstrip('.').endswith('?') and len(titles)<100:titles[v['id']]=q
            print(len(titles),flush=True)
            if len(titles)==100:break
            cur=d['nextCursorMark']
        path.write_text(''.join(k+'\n' for k in sorted(titles)))
    assert not set(titles)&set(x.split()[0] for x in Path('literature_pmids.txt').read_text().splitlines())
    (BASE/'control.json').write_text(json.dumps(titles,sort_keys=True))
def evaluate():
    from llm import policy,route
    from typed_policy import select
    from scope_check import checked
    from agent import registry
    old=json.loads((BASE/'abstracts.json').read_text())
    first={k:r['q'] for k,r in old.items() if r['kind']=='title'}
    new=json.loads((BASE/'control.json').read_text())
    assert not set(first.values())&set(new.values())
    m,t=policy(4401);reg=registry()
    with open('tables/domain_control.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['split','pmid','proposal','before','after','before_release','after_release'])
        for name,items in [('2022-25',first),('2016-21',new)]:
            rows=[dict(question=q,study='asd') for q in items.values()]
            pred=route(m,t,rows)
            for k,r,p in zip(items,rows,pred):
                a=select(r,p['call'])[0];b=checked(r,p['call'])[0]
                w.writerow([name,k,p['call'],a,b,int(('asd',a) in reg),int(('asd',b) in reg)])
if __name__=='__main__':
    if sys.argv[1]=='get':get()
    else:evaluate()
