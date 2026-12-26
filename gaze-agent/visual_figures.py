"""Empirical aggregate maps, translation controls and a synthetic trace counterexample."""
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.colors import PowerNorm,ListedColormap
from audit_figures import table,save,plt,navy,ink,teal,warm,quiet,line,gray


def maps():
    r=table('scan_maps').sort_values(['bin_y','bin_x'])
    v=table('scan_translation').iloc[0]
    f=plt.figure(figsize=(6.1,3.98))
    g=f.add_gridspec(2,3,width_ratios=[1,1,.05],height_ratios=[1.58,1],wspace=.18,hspace=.6)
    norm=PowerNorm(.5,vmin=0,vmax=100*r[['mean_mass','simulated_mass']].to_numpy().max())
    for i,(k,title,z) in enumerate([('mean_mass','a   Recorded traces',v.observed),
                                       ('simulated_mass','b   Shifted traces',v.first_replicate)]):
        ax=f.add_subplot(g[0,i])
        m=r[k].to_numpy().reshape(60,80)
        assert np.isclose(m.sum(),1) and np.isclose(100*m[15:45,20:60].sum(),z)
        im=ax.imshow(100*m,interpolation='nearest',cmap='magma',norm=norm)
        ax.add_patch(Rectangle((19.5,14.5),40,30,edgecolor='white',linewidth=.9,fill=False))
        ax.set_title(title,pad=6)
        ax.text(.04,.04,f'{z:.2f}% inside',color='white',weight='bold',transform=ax.transAxes,
                bbox=dict(fc='#0A1322',ec='none',alpha=.8,pad=2))
        ax.set_axis_off()
    bar=f.colorbar(im,cax=f.add_subplot(g[0,2]),ticks=[0,.01,.05,.1,.2,.4,.6,1])
    bar.outline.set_visible(False)
    bar.ax.set_ylabel('Trace mass per tile (%)',fontsize=8)
    ax=f.add_subplot(g[1,:])
    a=table('scan_null').centre_percent
    ax.set_title('c   Central share after 10,000 random translations',pad=6)
    counts,_,_=ax.hist(a,bins=np.arange(0,91,1),color=navy)
    ax.set(xlim=(0,85),xticks=np.arange(0,81,10),ylim=(0,counts.max()*1.14),
           xlabel='Share of trace pixels in the central rectangle (%)',ylabel='Replicates')
    ax.axvline(v.expected,color=teal,ls='--',lw=1.2)
    ax.axvline(v.observed,color=warm,lw=1.4)
    ax.text(38,counts.max()*.64,f'Simulated 95% range\n{v.p025:.2f}% to {v.p975:.2f}%',color=navy,va='center')
    ax.text(76,counts.max()*.65,f'Observed\n{v.observed:.2f}%',color=warm,ha='right',va='center',weight='bold')
    ax.tick_params(length=0)
    ax.axhline(0,color=gray)
    save(f,3)


def menu():
    d=table('image_menu_items')
    f,axs=plt.subplots(2,2,figsize=(6.1,3.66),gridspec_kw={'hspace':.68,'wspace':.28})
    for i,(ax,name,label) in enumerate(zip(axs.ravel(),['lexical','base','adapted','large'],
                ['Text similarity','Base 0.6B','Adapted 0.6B','Prompted 27B'])):
        z=d[d.model==name].groupby(['contrast','frame'],sort=False).correct.sum().to_numpy().reshape(6,5)
        ax.imshow(z,cmap=ListedColormap(['#943719','#D58B5B','#E7EDF2','#73B3A7','#006754']),
                  aspect='auto',vmin=-.5,vmax=4.5)
        for (r,c),k in np.ndenumerate(z):
            ax.text(c,r,k,ha='center',va='center',fontsize=8,color='white' if k in [0,4] else ink)
        ax.set_xticks(range(5),['Alone','Have 1','Have 2','Omit 1','Omit 2'],fontsize=7.6)
        ax.set_yticks(range(6),['Roster','Files','Mean count','Coverage','Centre','Metric'] if i%2==0 else list('123456'),fontsize=7.6)
        ax.tick_params(length=0)
        ax.set_title('abcd'[i]+'   '+label+f'    {z.sum()}/120',pad=6)
    save(f,4)


def synthetic():
    # Deliberately specified nodes and dwell, without a model of human eye movements.
    nodes=np.array([[74,220],[192,167],[280,291],[393,189],[508,86],[543,292],[390,340],[144,394]])
    centre=((nodes>=[160,120])&(nodes<[480,360])).all(axis=1)
    weights=np.where(centre,4,1)
    inside=100*weights[centre].sum()/weights.sum()
    outside=100*(5-weights)[centre].sum()/(5-weights).sum()
    assert inside==80 and outside==20
    # Uniform non-antialiased line raster on a 640 x 480 grid. No dwell channel.
    canvas=np.zeros((480,640),bool)
    for start,end in zip(nodes[:-1],nodes[1:]):
        x,y=np.rint(np.linspace(start,end,1+max(abs(end-start)))).astype(int).T
        canvas[y,x]=True
    share=100*canvas[120:360,160:480].sum()/canvas.sum()
    pd.DataFrame(dict(node=np.arange(1,9),x=nodes[:,0],y=nodes[:,1],inside=centre,
         duration_A=weights,duration_B=5-weights,foreground_pixels=canvas.sum(),
         central_pixels=canvas[120:360,160:480].sum(),central_share=share)).to_csv(
         'tables/synthetic_trace.csv',index=False)
    f,axs=plt.subplots(1,3,figsize=(6.2,1.98),gridspec_kw={'wspace':.2})
    for i,(ax,title) in enumerate(zip(axs,['a   Longer inside','b   Longer outside','c   Binary trace'])):
        ax.set(xlim=(0,640),ylim=(480,0),aspect='equal',xticks=[],yticks=[])
        ax.set_facecolor('#EFF4F7')
        ax.add_patch(Rectangle((160,120),320,240,fc='none',ec=quiet,linestyle='--',lw=.8))
        ax.set_title(title,pad=8,fontsize=8.7)
        if i<2:
            ax.plot(*nodes.T,color=ink,lw=.8)
            ax.scatter(*nodes.T,s=47*(weights if not i else 5-weights),c=np.where(centre,teal,warm),
                       linewidth=.65,edgecolors='white',zorder=3)
        else:
            y,x=np.where(canvas)
            ax.scatter(x,y,c=navy,marker='s',s=1,lw=0)
        ax.set_xlabel(['80% of time inside','20% of time inside',f'{share:.2f}% of trace inside'][i])
    save(f,6)


def sensitivity():
    t=table('paired_sensitivity')
    f,axs=plt.subplots(1,2,figsize=(6.2,3.44),sharey=True,gridspec_kw={'wspace':.1})
    for j,(ax,title) in enumerate(zip(axs,['a   Face or left','b   Object or right'])):
        r=t.iloc[j::2]
        y=np.r_[np.arange(6),np.arange(7,10)]
        for row,k in zip(r.itertuples(),y):
            col=navy if k<6 else teal
            ax.plot([row.bias_low,row.bias_high],[k,k],lw=1.5,color=col)
            ax.scatter([row.bias],[k],color=col,s=25,zorder=3)
        ax.axvline(0,ls='--',color=quiet,lw=.8)
        ax.axhline(6,color=gray,lw=.8)
        ax.set_xlim(-14,15)
        ax.set_xticks([-10,-5,0,5,10])
        ax.set_ylim(9.7,-.7)
        ax.tick_params(length=0)
        ax.set_yticks(y,['By child (81)','By pair (202)','All roles present (49)','Examiner (70)',
               'Parent1 (77)','Parent2 (55)','iCatcher+ (24)','OWLET (24)','Rekognition (24)'])
        ax.set_title(title,pad=7)
        ax.set_xlabel('Difference in change (points)')
    save(f,7)


if __name__=='__main__':
    maps()
    menu()
    synthetic()
    sensitivity()
