"""Reproduce the four revised figures. Requires the source tables, no raw data."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

folder = Path('figures')
folder.mkdir(exist_ok=True)
ink='#16324A'
teal='#00786C'
navy='#285C92'
warm='#B24624'
quiet='#536A7B'
gray='#D8E3EA'
line='#DDE6EB'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'text.color':ink,
    'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'pdf.fonttype':42,'svg.fonttype':'none','axes.titleweight':'bold',
    'axes.titlesize':9.2,'axes.titlelocation':'left','axes.titlepad':11})


def table(name):
    return pd.read_csv('tables/'+name+'.csv')


def save(f,i):
    for suffix in ('png','svg','pdf'):
        f.savefig(folder/f'figure{i}.{suffix}',bbox_inches='tight',pad_inches=.08,dpi=350,
                  facecolor='white',metadata={'Creator':'Matplotlib'})
    plt.close(f)


def context():
    t = table('contrast_totals')
    t = t[t.subset=='all'].set_index(['kind','method'])
    f,(u,v) = plt.subplots(1,2,figsize=(5.65,2.77),gridspec_kw={'wspace':.23,
                            'width_ratios':[1.4,1]})
    u.set_title('a   Individual requests')
    v.set_title('b   Both directions')
    names = [('alone','app','Agent, alone'),('both','logistic','Logistic'),
             ('both','replay','Model'),('both','rules','Earlier agent'),('both','app','Final agent')]
    heights = [4.6,3,2,1,0]
    for ax,lim in [(u,100),(v,50)]:
        ax.set_ylim(-.54,5.1)
        ax.set_xlim(0,lim)
        ax.tick_params(length=0,pad=4)
        ax.axhline(3.84,color=line,lw=1)
        ax.set_xticks([0,lim/2,lim])
        ax.set_yticks(heights,[p[-1] for p in names] if ax is u else [])
        ax.set_axisbelow(True)
        ax.grid(axis='x',color=line,lw=.6)
    for (state,k,_),y in zip(names,heights):
        row = t.loc[state,k]
        off = 0
        for c,h in [('correct',teal),('wrong',warm),('withheld',gray)]:
            n = int(row[c])
            u.barh(y,n,left=off,height=.62,color=h)
            if n:
                u.text(off+n/2,y,str(n),color=ink if h==gray else 'white',va='center',
                       ha='center',weight='bold',size=8.5)
            off += n
        n = int(row.both_correct)
        v.barh(y,n,height=.62,color=teal)
        v.text(n-2 if n>46 else n+1.4,y,str(n),va='center',ha='right' if n>46 else 'left',
               color='white' if n>46 else teal,weight='bold',size=8.6)
    u.set_xlabel('Requests (100)')
    v.set_xlabel('Pairs (50)')
    f.legend(handles=[Patch(color=c,label=l) for c,l in
         [(teal,'Correct'),(warm,'Wrong answer'),(gray,'Withheld')]],loc='upper center',
         bbox_to_anchor=(.43,-.045),ncol=3,frameon=False,handlelength=1.3,handleheight=.85)
    save(f,1)


def interaction():
    d=table('crossed_totals')
    d=d[(d['draw']=='draw3')&(d.subset=='all')].set_index(['policy','proposal'])
    f,(u,v)=plt.subplots(1,2,figsize=(6.15,3.0),gridspec_kw={'wspace':.36,'width_ratios':[1,1.05]})
    u.set_title('a   Exact calls out of 220')
    u.set_ylim(158,225)
    u.set_xlim(-.36,1.38)
    u.set_xticks([0,1],['Before replay','After replay'])
    u.set_yticks([160,180,200,220])
    u.grid(axis='y',color=line,lw=.7)
    u.tick_params(length=0)
    for k,c,m,name,delta in [('rules',navy,'s','Earlier agent',[0,-1]),
                              ('model',teal,'o','Final policy',[-1.4,0]),
                              ('raw',quiet,'^','Model alone',[2,1.3])]:
        y = [int(d.loc[k,a]['correct']) for a in ('early','replay')]
        u.plot([0,1],y,marker=m,color=c,ms=5,lw=1.65,ls='--' if k=='raw' else '-',label=name)
        for i in [0,1]:
            u.text(i+(.065 if i else -.065),y[i]+delta[i],str(y[i]),fontsize=8,
                   va='center',ha='left' if i else 'right',color=c,weight='bold')
    u.legend(loc='lower center',bbox_to_anchor=(1.03,-.39),frameon=False,ncol=3,columnspacing=1.45)
    v.set_title('b   Gain from changing policy')
    e=table('crossed_effects')
    e=e[(e['draw']=='draw3')].set_index(['subset','contrast'])
    for j,k in enumerate(['all','novel','asd','tokyo']):
        y=3-j
        for z,ofs,c,mark in [('early',.14,quiet,'^'),('replay',-.14,teal,'o')]:
            row=e.loc[k,'policy at '+z]
            v.errorbar(row.points,y+ofs,xerr=[[row.points-row.low],[row.high-row.points]],
                       marker=mark,color=c,ms=4.4,capsize=2,lw=1.25)
    v.set_yticks([3,2,1,0],['All','Distinct','ASD-FEAT','Tokyo'],fontsize=7.6)
    v.set_xticks([-90,-60,-30,0,15])
    v.axvline(0,color=ink,lw=.9,ls=':')
    v.set_xlim(-94,20)
    v.set_ylim(-.42,3.52)
    v.tick_params(length=0,pad=3)
    v.set_axisbelow(True)
    v.grid(axis='x',color=line,lw=.6)
    v.set_xlabel('Difference (percentage points)')
    # Panel-specific keys distinguish the policy change at two stages from policy names in a.
    u.get_legend().remove()
    u.legend(loc='upper center',bbox_to_anchor=(.49,-.13),frameon=False,ncol=1,
             fontsize=7.4,labelspacing=.3,handlelength=1.7)
    from matplotlib.lines import Line2D
    v.legend(handles=[Line2D([0],[0],color=c,marker=m,label=n,ms=4) for c,m,n in
             [(quiet,'^','Before replay'),(teal,'o','After replay')]],
             loc='upper center',bbox_to_anchor=(.44,-.21),frameon=False,ncol=1,fontsize=7.4,
             labelspacing=.3,handlelength=1.7)
    save(f,2)


def counts():
    r=table('registry')
    r=r[r.study=='asd'].set_index('call')
    f,ax=plt.subplots(figsize=(5.7,2.35))
    for j,(op,col,label) in enumerate([('A',teal,'Distinct children'),('B',navy,'Matched comparisons')]):
        for i in range(4):
            y=3-i+.16-.32*j
            n=int(r.loc[op+str(i),'value'])
            ax.barh(y,n,height=.26,color=col,label=label if not i else None)
            ax.text(n+3,y,str(n),color=col,va='center',weight='bold')
    ax.set_yticks([3,2,1,0],['All roles','Examiner','Parent1','Parent2'])
    ax.set_xlim(0,226)
    ax.set_xticks([0,50,100,150,200])
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=line,lw=.65)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False)
    save(f,3)


if __name__=='__main__':
    # The original measurement plot uses the same machine-readable source tables.
    import plots
    context()
    interaction()
    counts()
