"""Regenerate both figures with matplotlib."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import ROOT, CASES, analyze

ink='#142744'
grey='#435873'
colors=['#00786B','#A25005','#B52A50']
def page(title, subtitle):
    fig=plt.figure(figsize=(12,5.6),facecolor='#F8FAFC')
    fig.text(.05,.91,'AXIOM    /    RESEARCH NOTE 01                                   VALUE AT RISK     •     500 SYNTHETIC DAYS',size=11,color=grey,weight='bold')
    fig.text(.05,.80,title,size=23,weight='bold',color=ink)
    fig.text(.05,.73,subtitle,size=13,color=grey)
    return fig
fig=page('Five breaches in every path. Only the timing changes.',
         'Each mark is a breach. The enlarged window separates consecutive trading days.')
for i,(label,days) in enumerate(CASES.items()):
    y=.585-i*.185
    fig.text(.05,y,label,va='center',size=14,weight='bold',color=colors[i])
    for x,w,lo,hi in [(.2,.46,1,500),(.72,.23,246,254)]:
        ax=fig.add_axes([x,y-.05,w,.1],facecolor='none')
        ax.set(xlim=(lo-1,hi+1),ylim=(-1,1))
        ax.axhline(0,color='#B7C5D4',lw=1.5)
        if lo==1:
            ax.axvspan(246,254,color='#D6DFEB')
        ax.scatter(days,[0]*5,color=colors[i],s=95 if lo>1 else 280,
                   marker='o' if lo>1 else '|',linewidths=2,zorder=4)
        ax.axis('off')
        if i==2:
            for t in ([1,125,250,375,500] if lo==1 else [246,248,250,252,254]):
                ax.text(t,-.94,str(t),ha='center',size=11,color=grey)
fig.text(.2,.65,'FULL WINDOW',size=10,weight='bold',color=grey)
fig.text(.72,.65,'DAYS 246–254',size=10,weight='bold',color=grey)
fig.text(.05,.05,'Trading day, starting at 1.   •   All three paths have a 1% breach rate.',color=grey,size=11)
fig.savefig(ROOT/'timing.png',dpi=180)
fig=page('One adjacent pair changes the independence verdict.',
         'At the 5% threshold, the joint test still does not reject the one-pair path.')
ax=fig.add_axes([.21,.20,.71,.44],facecolor='none')
for i,(label,days) in enumerate(CASES.items()):
    val=analyze(days)['LR_ind']
    ax.barh(2-i,val,color=colors[i],height=.38)
    ax.text(val+.35,2-i,f'{val:.2f}',va='center',color=ink,weight='bold',size=12)
ax.set_yticks([2,1,0],CASES.keys(),size=13,color=ink)
ax.set_xlim(0,41)
ax.set_xticks([0,10,20,30,40])
ax.tick_params(length=0,pad=9,colors=grey)
for sp in ax.spines.values():sp.set_visible(False)
for val,style in [(3.841,'--'),(5.991,':')]:
    ax.axvline(val,ls=style,lw=1.6,color=ink)
fig.text(.05,.055,'Likelihood ratio statistic     /     Dashed line  3.84  ·  Independence        Dotted line  5.99  ·  Joint coverage',size=11,color=grey)
fig.savefig(ROOT/'tests.png',dpi=180)
