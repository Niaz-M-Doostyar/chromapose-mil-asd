"""Companion checks and paired display. Run after external_scores.py."""
import numpy as np
import pandas as pd
from external_scores import analyse,ROOT
from audit_figures import save,table,plt,navy,warm,teal,ink,gray,quiet


def controls():
    d=table('external_items')
    d['leading']=np.where(d.frame.eq('last'),d.other,d.gold)
    d['trailing']=np.where(d.frame.eq('first'),d.other,d.gold)
    # First/last refer to source questions. Actual operators are provided by the benchmark.
    results=[analyse(d,'all',j) for j in ('leading','trailing')]
    for r in results:
        assert r['exact']*2==r['n_context'] and r['complete']==0
    pd.DataFrame(results).to_csv(ROOT/'external_position.csv',index=False,float_format='%.8f')
    t=table('external_scores')
    for r in t.itertuples():
        assert r.exact+r.foil+r.neither==r.n_context
        assert r.kept+r.lost==r.both_alone
        assert r.kept+r.acquired==r.complete
        assert r.first+r.last==r.exact
        if r.method in ('field','base_field'):
            assert r.exact==2*r.alone and r.flips==r.lost==r.acquired==0


def figure():
    t=table('external_followup_scores').set_index('method')
    f,(a,b)=plt.subplots(1,2,figsize=(6.15,2.25),gridspec_kw={'wspace':.31,'width_ratios':[1.27,1]})
    a.set_title('a   Correct operator (%)',pad=10)
    b.set_title('b   Retained tables',pad=10)
    methods=['linear','base','large']
    labs=['Linear','0.6B','27B']
    y=np.arange(3)
    for j,k in enumerate(methods):
        v=t.loc[k]
        x,z=100*v.alone/v.n_alone,100*v.exact/v.n_context
        a.plot([x,z],[y[j]-.10,y[j]+.10],color=quiet,lw=1.1,zorder=2)
        a.scatter(x,y[j]-.10,s=31,color=navy,marker='o',label='Alone' if not j else None,zorder=3)
        a.scatter(z,y[j]+.10,s=25,color=warm,marker='s',label='With context' if not j else None,zorder=3)
        b.barh(y[j],v.both_alone,height=.53,color=gray,label='Both alone' if not j else None)
        b.barh(y[j],v.kept,height=.53,color=teal,label='Retained' if not j else None)
        label=f'{int(v.kept)} of {int(v.both_alone)}' if v.both_alone else 'No eligible tables'
        b.text(v.both_alone+1.6,y[j],label,va='center',fontsize=8)
    for ax in (a,b):
        ax.set_yticks(y,labels=labs if ax==a else ['']*3)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.set_ylim(2.55,-.56)
        ax.grid(axis='x',lw=.5,color='#E4EBEF')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False,
                  handlelength=1,handletextpad=.4,columnspacing=1.1,fontsize=7.6)
    a.set(xlim=(0,102),xticks=[0,25,50,75,100])
    b.set(xlim=(0,60),xticks=[0,10,20,30,40,50])
    save(f,8)


if __name__=='__main__':
    controls()
    figure()
