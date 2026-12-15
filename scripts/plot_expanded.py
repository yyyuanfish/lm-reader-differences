"""Make standalone PNG/SVG figures for the expanded exploratory analysis."""
from pathlib import Path
import csv, hashlib, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures'
DATA=ROOT/'results/expanded'
def read(name):
    with (DATA/name).open() as f:
        return list(csv.DictReader(f))
ink,green,orange,blue,slate='#142F42','#007B73','#BB4929','#3852AC','#576D7C'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
 'axes.spines.right':False,'axes.edgecolor':'#B6CAD0','axes.labelcolor':ink,'axes.titlecolor':ink,
 'text.color':ink,'xtick.color':slate,'ytick.color':slate,'axes.titleweight':'bold','axes.titlepad':16,
 'svg.hashsalt':'reader-differences-871','axes.axisbelow':True})
saved=[]
def save(fig,name):
    for ext in ['png','svg']:
        dst=OUT/(name+'.'+ext)
        fig.savefig(dst,dpi=450,bbox_inches='tight',metadata={'Date':None} if ext=='svg' else {})
        if ext=='svg':
            dst.write_text('\n'.join(line.rstrip() for line in dst.read_text().splitlines())+'\n')
        saved.append({'path':str(dst.relative_to(ROOT)),'sha256':hashlib.sha256(dst.read_bytes()).hexdigest()})
    plt.close(fig)
rows=read('stability_comparison.csv')
fig,ax=plt.subplots(figsize=(8.8,4.2),layout='constrained')
ax.grid(axis='x',color='#DCE6E9')
ax.axvline(0,color=slate,ls='--',lw=1)
for j,n in enumerate(['GPT2','XGLM','Average','Contrast']):
    for i,d in enumerate(r for r in rows if r['predictor']==n):
        r,l,h=[float(d[k]) for k in ('r','ci_low','ci_high')]
        y=3-j+(.14 if i==0 else -.14)
        color=slate if i==0 else green
        ax.errorbar(r,y,xerr=[[r-l],[h-r]],fmt='o',mfc='white' if i==0 else color,
                    capsize=3,ms=6,color=color,label=['Original 120','Expanded 871'][i] if j==0 else None)
        ax.text(.54,y,f'{r:.3f}   [{l:.3f}, {h:.3f}]',va='center',color=color,fontsize=9)
ax.set(yticks=range(4),yticklabels=['Contrast D','Average','XGLM','GPT-2'],xlim=(-.21,.91),ylim=(-.5,3.85),
       xticks=np.arange(-.2,.51,.1),xlabel='Pearson r across text sets',title='How consistently do the same readers respond across texts?')
ax.legend(loc='upper left',ncol=2,frameon=False,fontsize=9)
fig.supxlabel('95% reader-bootstrap intervals for a fixed text split. The expanded sample includes the original readers.',fontsize=9)
save(fig,'expanded_stability')
xy=np.array([[float(r['D_set_A']),float(r['D_set_B'])] for r in read('contrast_coordinates.csv')])
fig,ax=plt.subplots(figsize=(6.8,5.35),layout='constrained')
ax.grid(color='#DBE6EB',lw=.8)
ax.scatter(*xy.T,s=10,c=green,alpha=.75,lw=0)
ax.set(xlim=(-.4,.4),ylim=(-.4,.4),xlabel='D slope in text set A',ylabel='D slope in text set B',title='Reader responses to model disagreement')
fig.supxlabel('One point per reader (n = 871).  r = 0.090, 95% reader-bootstrap interval [0.020, 0.162].',fontsize=9)
save(fig,'expanded_contrast')
r=np.array([float(row['Contrast']) for row in read('all_partitions.csv')])
bins=np.arange(1,10)/50
n,edges=np.histogram(r,bins=bins)
assert n.sum()==len(r)==462
with (DATA/'partition_bins.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['left_inclusive','right_exclusive','midpoint','partitions'])
    for a,b,k in zip(edges[:-1],edges[1:],n):
        w.writerow([f'{a:.2f}',f'{b:.2f}',f'{(a+b)/2:.2f}',int(k)])
fig,ax=plt.subplots(figsize=(7.2,4.3),layout='constrained')
x=np.arange(len(n))
bars=ax.bar(x,n,width=.945,color=green)
ax.bar_label(bars,padding=3,color=ink)
ax.set(xticks=x,xticklabels=[f'{m:.2f}' for m in (edges[:-1]+edges[1:])/2],ylim=(0,175),
 xlabel='D-slope correlation (bin midpoint, width 0.02)',ylabel='Number of partitions',
 title='All 462 ways to split 12 texts into two sets of six')
ax.grid(axis='y',color='#DBE6EB')
fig.supxlabel('Median r = 0.101, range 0.027 to 0.163. Partitions share texts and readers (842 to 871 per split).',fontsize=9)
save(fig,'expanded_splits')
p={q['predictor']:q for q in read('population_prediction.csv')}
order=['GPT2','XGLM','Average']
labels=['GPT-2','XGLM','Average']
fix={q['predictor']:q for q in rows if q['n_readers']=='871'}
fig,(a,b)=plt.subplots(1,2,figsize=(9,4.3),layout='constrained')
for ax,vals,title,limit,digits in [(a,[1000*float(p[k]['delta_mean_log_density_vs_controls']) for k in order],'Held-out gain per 1,000 observations',6,2),
                                  (b,[float(fix[k]['r']) for k in order],'Reader slope correlation',.4,3)]:
    bars=ax.bar(labels,vals,width=.62,color=[blue,slate,green])
    ax.bar_label(bars,fmt='%.'+str(digits)+'f',padding=3)
    ax.set_ylim(0,limit)
    ax.set_title(title,fontsize=12)
    ax.grid(axis='y',color='#DBE6EB')
a.set_ylabel('Log predictive density gain (nats)')
b.set_ylabel('Cross-text Pearson r')
fig.supxlabel('871 readers. The prediction model shares slopes across readers. The stability analysis fits each reader separately.',fontsize=9)
save(fig,'population_prediction')
(OUT/'expanded_manifest.json').write_text(json.dumps(saved,indent=2)+'\n')
print('Saved',len(saved),'figure files. Counts by bin:',n)
