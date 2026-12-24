"""Offline prototype. Use constructed study questions only. No interactive diagnosis or raw data."""
import csv,json,sys
from pathlib import Path
from committee import decide,proposals
from guard import unsafe
from policy_schema import TOOLS
from factor import scope

def registry():
    with open('tables/registry.csv') as f:records=list(csv.DictReader(f))
    assert len(records)==69
    return {(a['study'],a['call']):a for a in records}
def outcome(row,u,v,reg,chosen=None):
    study=row['study']
    key=decide(row,u,v) if chosen is None else chosen
    if key=='X0':
        return {'status':'unsupported','message':'Only aggregate research measurements are available. No individual or clinical inference is supported.'}
    if (study,key) not in reg:
        options=sorted(set(proposals(row,u,v))) if chosen is None else []
        alternatives=[reg[study,k]['statistic']+' ('+reg[study,k]['scope']+')' for k in options if (study,k) in reg]
        return {'status':'clarify','message':'Please specify the statistic, measurement source and partner scope. No value was released.','interpretations':alternatives}
    z=reg[study,key]
    x=float(z['value']);unit=z['unit']
    receipt={'status':'aggregate','study':('ASD-FEAT, months 24 minus 12, matching the same role code' if study=='asd' else 'Tokyo, trials 7–12 minus trials 1–6, automated source iCatcher+'),
             'call':key,'statistic':z['statistic'],'scope':z['scope'],'children':int(z['children']),'pairs':int(z['pairs']),
             'estimate':round(x,4),'unit':unit,
             'weighting':'enumeration' if unit=='count' else 'average within child, then across children',
             'warning':'Research summary only. Verify the selected operation and scope. No individual diagnosis.'}
    if z['lo']:
        a,b=float(z['lo']),float(z['hi'])
        receipt['child_bootstrap_95_percent']=[round(a,4),round(b,4)]
        if key[0] in 'FGHIJK':
            receipt['interval_position']='spans zero' if a<=0<=b else ('above zero' if a>0 else 'below zero')
    if key[0] in 'GHJ':
        ref=reg[study,('I' if key[0]=='J' else 'F')+key[1]]
        receipt['human_reference_pp']=round(float(ref['value']),4)
    if key[0] in 'CDHEM':
        receipt['pairs_needing_projection_percent_child_weighted']=round(float(reg[study,'C'+key[1]]['value']),4)
    return receipt
def interpret(row,proposal,reg,default=True,frozen=False,model_first=False):
    from typed_policy import select
    from intent import choose
    from model_first import check
    key,reason=(check if model_first else select if frozen else choose)(row,proposal,default)
    z=outcome(row,proposal,proposal,reg,chosen=key)
    if z['status']=='aggregate':
        z['selection']=reason
        z['adapter_proposed']=proposal
        if reason=='default human':
            z['source_note']='No source was given. The displayed result uses the human-coded reference. Specify automated or projected for a different source where available.'
            alt=reg[row['study'],('G' if key[0]=='F' else 'J')+key[1]]
            z['alternate_automated_pp']=round(float(alt['value']),4)
    return z
def answer(rows):
    from llm import policy,route
    reg=registry()
    m,t=policy(8404)
    return [interpret(r,u['call'],reg,model_first=True) for r,u in zip(rows,route(m,t,rows))]
if __name__=='__main__':
    if len(sys.argv)<3 or sys.argv[1] not in ['tokyo','asd']:
        raise SystemExit('Usage: python agent.py asd "How many distinct children contribute across all roles?"')
    if any(len(q)>320 or not q.strip() for q in sys.argv[2:]):raise SystemExit('Enter a short study-level research query.')
    for result in answer([{'question':q,'study':sys.argv[1]} for q in sys.argv[2:]]):
        print(json.dumps(result,ensure_ascii=False,indent=2))
