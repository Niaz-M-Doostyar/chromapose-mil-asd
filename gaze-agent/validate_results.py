"""Check denominators, exhaustive bounds and final call receipts independently of the saved summaries."""
from pathlib import Path
import csv
from policy_schema import read
from model_first import check
from agent import interpret,registry
from adapt import replay
from expand import normal
def table(n):
    with open('tables/'+n+'.csv') as f:return list(csv.DictReader(f))
def audit():
    runs=['challenge','paraphrases','new','fresh','replicate','confirm']
    files=[read('prompts/'+r+'.jsonl') for r in runs]
    assert [len(r) for r in files]==[247,112,280,220,220,220]
    sources=sum(files[:3],[])
    assert sum(r['gold']=='X0' for r in sources)==40
    assert sum(r['gold']!='X0' for r in sources)==599
    train={normal(x['question']) for x in replay()}
    prior={normal(x['question']) for x in sum(files[:-1],[])}
    timepoint=files[-1]
    assert sum(q['study']=='asd' for q in timepoint)==168
    assert sum(q['study']=='tokyo' for q in timepoint)==52
    registry_data=registry()
    history=table('final_calls')
    data={(r['sample'],r['method']):r for r in table('final_summary')}
    raw=read('private/confirm-8404.jsonl')
    assert len(raw)==220
    out=[p for p in history if p['sample']=='draw3' and p['method']=='app']
    assert len(out)==220
    for i,(q,r,p) in enumerate(zip(timepoint,out,raw)):
        assert int(r['item'])==i and q['gold']==r['gold']
        text={'question':q['question'],'study':q['study']}
        answer=interpret(text,p['call'],registry_data,model_first=True)
        key=check(text,p['call'])[0]
        assert key==r['call'] and (q['gold']==key)==bool(int(r['correct']))
        if answer['status']=='aggregate':
            ref=registry_data[q['study'],key]
            assert key==answer['call'] and round(float(ref['value']),4)==answer['estimate']
            assert answer['unit']==ref['unit'] and int(ref['children'])==answer['children']
            assert answer['pairs']==int(ref['pairs']) and ref['scope']==answer['scope']
        else:assert int(r['withheld'])==1
        assert int(r['seen'])==(normal(q['question']) in train)
        assert int(r['previous'])==(normal(q['question']) in prior)
    for label,n in [('earlier',599),('draw1',220),('draw2',220),('draw3',220),('draw3 asd',168),('draw3 tokyo',52),('unsupported',40),('draw3 unseen',None),('draw3 distinct',None)]:
        for model in ['app','replay','expanded','initial rules','intermediate','strict']:
            z=data[label,model]
            g=[r for r in history if r['sample']==label.split()[0] and r['method']==model]
            if label.endswith(('asd','tokyo')):g=[r for r in g if r['study']==label.split()[1]]
            if label.endswith(('unseen','distinct')):g=[r for r in g if int(r['seen'])==0]
            if label.endswith('distinct'):g=[r for r in g if int(r['previous'])==0]
            assert len(g)==int(z['n']) and (n is None or len(g)==n)
            for k in ['correct','wrong','withheld']:assert sum(int(r[k]) for r in g)==int(z[k])
            if label!='unsupported':assert sum(int(z[k]) for k in ('correct','wrong','withheld'))==len(g)
    bounds={r['sample']:r for r in table('proposal_summary')}['draw2']
    assert int(bounds['floor'])<=int(bounds['correct'])<=int(bounds['ceiling'])<=220
    assert int(bounds['messages'])==168*57+52*15
    pairs=table('replay')
    assert len(pairs)==220
    for a,b in [('adapter_match','replay_match'),('controlled_match','alternative_match')]:
        gained=sum(x[a]=='0' and x[b]=='1' for x in pairs)
        lost=sum(x[a]=='1' and x[b]=='0' for x in pairs)
        assert sum(int(x[b])-int(x[a]) for x in pairs)==gained-lost
        print('Draw 2',a,'gained',gained,'lost',lost)
    scope=table('final_scope')
    assert len(scope)==1328 and len({(r['sample'],r['id']) for r in scope})==1328
    assert len(table('exam'))==56 and len(table('evidence_reader'))==11
    assert len(table('evidence_retrieval'))==128
    print('Final calls validated',len(out),'right',data['draw3','app']['correct'],'wrong',data['draw3','app']['wrong'],'withheld',data['draw3','app']['withheld'])
    print('Unrelated questions',len(scope),'releases',sum(r['status']=='aggregate' for r in scope))
if __name__=='__main__':audit()
