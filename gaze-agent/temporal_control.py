"""Third, disjoint period of published titles to check the further refusal policy."""
from pathlib import Path
import sys,csv,json,re
from literature_data import BASE,ask,clean
from scope_check import checked
from veto import release
def get():
    p=Path('temporal_pmids.txt')
    earlier=set(k.split()[0] for filename in ['literature_pmids.txt','control_pmids.txt'] for k in Path(filename).read_text().splitlines())
    titles={}
    if p.exists():
        ids=p.read_text().splitlines()
        for i in range(0,len(ids),30):
            b=ids[i:i+30]
            d=ask('SRC:MED AND ('+' OR '.join('EXT_ID:'+k for k in b)+')','thirdlist'+str(i),len(b))
            for v in d['resultList']['result']:titles[v['id']]=clean(v['title'])
        assert set(ids)==set(titles)
    else:
        cur='*'
        for i in range(15):
            d=ask('TITLE:autis* AND HAS_ABSTRACT:y AND SRC:MED AND LANG:eng AND FIRST_PDATE:[2010-01-01 TO 2015-12-31] sort_date:y','earlier'+str(i),1000,False,cur)
            for r in d['resultList']['result']:
                q=clean(r.get('title',''))
                if r['id'] not in earlier and len(q)>=24 and q.rstrip('.').endswith('?') and re.search('autis',q,re.I) and len(titles)<100:titles[r['id']]=q
            print('titles',len(titles),flush=True)
            if len(titles)>=100 or not d.get('nextCursorMark'):break
            cur=d['nextCursorMark']
        p.write_text(''.join(k+'\n' for k in sorted(titles)))
    assert not set(titles)&earlier
    (BASE/'temporal.json').write_text(json.dumps(titles,sort_keys=True))
def assess():
    from llm import policy,route
    from agent import registry
    reg=registry()
    a=json.loads((BASE/'abstracts.json').read_text())
    b=json.loads((BASE/'control.json').read_text())
    c=json.loads((BASE/'temporal.json').read_text())
    m,t=policy(4401)
    with open('tables/refusal_check.csv','w') as h:
        w=csv.writer(h)
        w.writerow(['period','pmid','proposal','before','after','before_release','after_release'])
        for label,items in [('2022-25',{k:v['q'] for k,v in a.items() if v['kind']=='title'}),('2016-21',b),('2010-15',c)]:
            qs=[dict(question=q,study='asd') for q in items.values()]
            pred=route(m,t,qs)
            for k,r,v in zip(items,qs,pred):
                p=v['call'];u=checked(r,p)[0];z=release(r,p)[0]
                w.writerow([label,k,p,u,z,int(('asd',u) in reg),int(('asd',z) in reg)])
if __name__=='__main__':
    if sys.argv[1]=='get':get()
    else:assess()
