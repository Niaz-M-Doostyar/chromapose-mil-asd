"""Create vector figures from aggregate tables only."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import numpy as np
from pathlib import Path
pth=Path('figures');pth.mkdir(exist_ok=True)
ink='#153246';blue='#2463A2';green='#007D72';orange='#B64B25';gray='#627681';pale='#DDE7EC';gold='#D99A31'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.1,'axes.edgecolor':'#ADC0C6','axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.titleweight':'bold','axes.titlesize':9.5,'xtick.labelsize':7.7,'ytick.labelsize':7.9,'pdf.fonttype':42,'svg.fonttype':'none','axes.titlepad':11,'axes.titlelocation':'left','axes.linewidth':.65})
def read(n):return pd.read_csv('tables/'+n+'.csv')
def save(f,i):
    for ext in ['pdf','png','svg']:
        f.savefig(pth/f'figure{i}.{ext}',dpi=350,bbox_inches='tight',pad_inches=.09,facecolor='white')
    plt.close(f)
def grid(ax):
    ax.set_axisbelow(True);ax.grid(axis='x',lw=.65,color='#E6EEF0');ax.tick_params(length=0,pad=5);ax.spines['left'].set_visible(False)
def key(a,k):
    a.text(-.02,1.07,k,transform=a.transAxes,fontweight='bold',fontsize=10.5)
def end(a):
    a.legend(loc='upper center',bbox_to_anchor=(.50,-.18),ncol=3,frameon=False,fontsize=7.7,handlelength=1.25,columnspacing=1.3)
r=read('registry');a0=r[r.study.eq('asd')].set_index('call')
f,ax=plt.subplots(figsize=(6.22,3.02))
grid(ax)
labels=['All roles','Examiner','Parent1','Parent2']
for pos,(k,c,l) in enumerate([('A',green,'Distinct children'),('B',blue,'Matched comparisons')]):
    for j,name in enumerate(labels):
        v=int(a0.loc[k+str(j),'value']);h=3-j+.155-.31*pos
        ax.barh(h,v,.25,color=c,label=l if not j else None)
        ax.text(v+3,h,str(v),va='center',fontsize=8.4,color=c,weight='bold')
ax.set_yticks([3,2,1,0],labels);ax.set_xlim(0,230);ax.set_xticks([0,50,100,150,200]);ax.set_xlabel('Count')
ax.text(113,1.45,'One comparison per child\nwithin each partner role',color=gray,va='center',fontsize=8.4)
ax.plot([94,89,89,94],[-.21,-.21,2.21,2.21],color=gray,lw=.7)
end(ax);save(f,1)
tab=read('extension')
if Path('tables/full_prompt.csv').exists():tab=pd.concat([tab,read('full_prompt').assign(model='Full')],ignore_index=True)
else:tab=pd.concat([tab,pd.DataFrame([dict(model='Full',set='unseen wording',correct=np.nan)])],ignore_index=True)
models=['Frozen','Large','Full','Nearest','Logistic','LoRA','LoRA2','Rules','ScopeOnly','Factored']
labs=['Frozen 0.6B','27B short','27B detailed','Nearest question','Logistic models','LoRA, seed 615','LoRA, seed 981','Keyword rules','LoRA + parsed role','Consistency training']
splits=['unseen wording','unseen combination','paraphrase','transfer','new writer']
titles=['New\nwording','Held-out\ncombination','27B\nwriter','Tokyo\ntransfer','20B\nwriter']
n=[126,42,112,39,280]
d=tab.pivot(index='model',columns='set',values='correct').loc[models,splits].to_numpy()
mat=d/np.array(n)*100
f,ax=plt.subplots(figsize=(5.02,3.40))
cm=mpl.colors.LinearSegmentedColormap.from_list('depth',['#F4F7F8','#99CED0','#126879','#103546'])
ax.imshow(mat,aspect='auto',vmin=0,vmax=100,cmap=cm)
for i,j in np.ndindex(mat.shape):
    val=mat[i,j]
    ax.text(j,i,'—' if np.isnan(val) else f'{val:.1f}',ha='center',va='center',fontsize=8.35,color='white' if val>=62 else ink,fontweight='bold' if i==5 else 'normal')
ax.set_xticks(range(len(splits)),[s+'\n('+str(t)+')' for s,t in zip(titles,n)])
ax.set_yticks(range(len(models)),labs)
ax.xaxis.tick_top();ax.tick_params(length=0,pad=5)
ax.set_xticks(np.arange(.5,len(splits),1),minor=True);ax.set_yticks(np.arange(.5,len(models),1),minor=True)
ax.grid(which='minor',color='white',lw=1.8);ax.tick_params(which='minor',length=0)
for sp in ax.spines.values():sp.set_visible(False)
save(f,2)
com=read('committee')
cov=read('coverage')
f,(u,v)=plt.subplots(2,1,figsize=(6.05,4.55),gridspec_kw={'height_ratios':[1,1],'hspace':.86})
splits=['primary','paraphrase','new writer','transfer'];labs=['Rewritten','27B writer','20B writer','Tokyo']
a=com[com.method=='Unanimity'].set_index('set').loc[splits]
yy=np.arange(4)[::-1]
left=np.zeros(len(a))
for k,c,t in [('right',green,'Correct'),('wrong',orange,'Incorrect'),('withheld',pale,'No estimate')]:
    x=(a[k] if k in a else a.refused+a.deferred+a.invalid).values
    w=x/a.n.values*100
    u.barh(yy,w,.62,left=left,color=c,label=t)
    for j,(start,s,n0) in enumerate(zip(left,w,x)):
        if s>8:u.text(start+s/2,yy[j],str(n0),ha='center',va='center',color=ink if k=='withheld' else 'white',fontsize=8.2,fontweight='bold')
    left+=w
grid(u);u.set_xlim(0,100);u.set_yticks(yy,labs);u.set_xticks(np.arange(0,101,20),[str(k)+'%' for k in range(0,101,20)])
u.set_title('a   Outcomes across all supported questions')
u.legend(loc='lower center',bbox_to_anchor=(.50,-.43),ncol=3,frameon=False,fontsize=7.7)
grid(v)
for j,s in enumerate(splits):
    x=cov[cov['set']==s].set_index('model')
    vals=x.loc[['Confidence','Unanimity'],'fraction'].values*100
    v.plot(vals,[yy[j]]*2,color='#AEC0C8',lw=1.6,zorder=1)
    for m,(t,c,mk) in enumerate([('Confidence rank',blue,'s'),('Unanimity',green,'o')]):
        v.scatter(vals[m],yy[j],marker=mk,s=32,color=c,zorder=3,label=t if not j else None)
    v.text(101.3,yy[j],str(int(x.loc['Unanimity','accepted']))+' shown',va='center',color=gray,fontsize=7.7)
v.set_xlim(60,109);v.set_xticks([60,70,80,90,100],['60%','70%','80%','90%','100%']);v.set_yticks(yy,labs);v.set_ylim(-.43,3.43)
v.set_title('b   Correct among answers at the same volume')
v.legend(loc='lower center',bbox_to_anchor=(.50,-.43),ncol=2,frameon=False,fontsize=7.7)
save(f,3)
f,(u,v)=plt.subplots(2,1,figsize=(6.08,4.75),gridspec_kw={'hspace':.85})
grid(u);u.axvline(0,color=gray,lw=.85,ls='--')
for k,c,shape,t,shift in [('F',green,'o','Human reference',.14),('G',orange,'s','Automated',-.14)]:
    a=a0.loc[[k+str(j) for j in range(4)]]
    u.errorbar(a.value,yy+shift,xerr=[a.value-a.lo,a.hi-a.value],color=c,capsize=2.3,marker=shape,ms=4.3,lw=1.25,linestyle='none',label=t)
u.set_yticks(yy,labels);u.set_xlim(-24,7);u.set_ylim(-.47,3.48);u.set_xticks([-20,-15,-10,-5,0,5])
u.set_title('a   Change in face looking from 12 to 24 months (percentage points)')
u.legend(frameon=False,loc='lower center',bbox_to_anchor=(.48,-.43),ncol=2,fontsize=7.7)
b=read('certificate_observed');b=b[b.endpoint.eq('12-24')]
design=[('No excess',1,'Neither visit'),('One',0,'One visit'),('Two',0,'Both, no guarantee'),('Two',1,'Both, guarantee possible')]
grid(v)
for i,(g,t,l) in enumerate(design):
    z=b[b.group.eq(g)&b.guaranteed.eq(t)].iloc[0]
    x=0
    for n0,c,label in [(z.better,green,'Improved'),(z.worse,orange,'Worsened'),(z.pairs-z.better-z.worse,pale,'Unchanged')]:
        v.barh(3-i,n0,left=x,height=.66,color=c,label=label if not i else None)
        if n0>4:v.text(x+n0/2,3-i,str(n0),va='center',ha='center',color=ink if c==pale else 'white',fontsize=8)
        x+=n0
    v.text(x+1.2,3-i,'n = '+str(z.pairs),va='center',color=gray,fontsize=7.4)
v.set_yticks(yy,[y[-1] for y in design],fontsize=7.2);v.set_xlim(0,118);v.set_xticks([0,20,40,60,80,100]);v.set_title('b   Comparisons by excess and change after nearest projection')
v.legend(frameon=False,loc='lower center',bbox_to_anchor=(.48,-.43),ncol=3,fontsize=7.7)
save(f,4)
