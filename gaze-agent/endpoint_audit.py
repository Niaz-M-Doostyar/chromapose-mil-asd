"""Score exact operation and numeric agreement separately, including withheld outputs in each denominator."""
import csv
from collections import defaultdict
from agent import registry
def audit():
    with open('tables/final_calls.csv') as h:rows=list(csv.DictReader(h))
    reg=registry()
    counts=defaultdict(lambda:dict(n=0,exact=0,numerical=0,hidden=0,wrong_number=0,withheld=0))
    errors=[]
    for r in rows:
        if r['sample']=='unsupported':continue
        s=r['study']
        target=reg[s,r['gold']]
        pred=reg.get((s,r['call']))
        for k in [r['sample'],r['sample']+' '+s]:
            grp=counts[k,r['method']]
            grp['n']+=1
            grp['exact']+=int(r['gold']==r['call'])
            if pred is None:grp['withheld']+=1
            elif target['unit']==pred['unit'] and round(float(target['value']),2)==round(float(pred['value']),2):
                grp['numerical']+=1
                if r['gold']!=r['call']:grp['hidden']+=1
            else:grp['wrong_number']+=1
        if r['method']=='app' and r['gold']!=r['call']:
            errors.append({k:r[k] for k in ('sample','item','study','gold','call','reason')})
    with open('tables/numeric_final.csv','w') as h:
        w=csv.DictWriter(h,fieldnames=['sample','method',*next(iter(counts.values())).keys()])
        w.writeheader()
        for (k,v),x in counts.items():
            assert x['exact']+x['hidden']==x['numerical']
            assert x['numerical']+x['wrong_number']+x['withheld']==x['n']
            w.writerow(dict(sample=k,method=v,**x))
    with open('tables/final_misses.csv','w') as h:
        w=csv.DictWriter(h,fieldnames=['sample','item','study','gold','call','reason'])
        w.writeheader();w.writerows(errors)
    print('Final draw',counts['draw3','app'])
    for m in ['app','replay']:
        print(m,{k:sum(counts[s,m][k] for s in ['earlier','draw1','draw2','draw3']) for k in ['n','exact','numerical','withheld','hidden']})
if __name__=='__main__':audit()
