"""Build standalone publication figures from the small aggregate tables."""
from pathlib import Path
import csv,json,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import blended_transform_factory
import numpy as np

root=Path(__file__).resolve().parents[2]
data=root/'results/alignment'
dest=root/'figures/alignment'
dest.mkdir(exist_ok=True,parents=True)
def read(name):
    with (data/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def index(name,k='method'):
    return {(r['analysis'],r[k]):r for r in read(name)}
blue='#304CA5';green='#00766F';rust='#B54525';ink='#172F40';gray='#50697C'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.2,'axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#AFC4CB','axes.labelcolor':ink,
 'text.color':ink,'xtick.color':gray,'ytick.color':ink,'svg.hashsalt':'MECO-alignment-2026',
 'axes.axisbelow':True,'axes.unicode_minus':True})
manifest=[]
def save(fig,name):
    for ext in ['svg','png']:
        dst=dest/(name+'.'+ext)
        fig.savefig(dst,dpi=375,bbox_inches='tight',pad_inches=.16,metadata={'Date':None} if ext=='svg' else {})
        if ext=='svg':dst.write_text('\n'.join(l.rstrip() for l in dst.read_text().splitlines())+'\n')
        manifest.append({'path':str(dst.relative_to(root)),'sha256':hashlib.sha256(dst.read_bytes()).hexdigest()})
    plt.close(fig)
def dots(ax,y,v,lo,hi,c):
    ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',ms=6,capsize=3,lw=1.8,color=c)
def axes(ax):
    ax.grid(axis='x',color='#DFE8EB')
    ax.axvline(0,color=gray,ls='--',lw=1)
    ax.tick_params(axis='y',length=0,pad=8)
    return blended_transform_factory(ax.transAxes,ax.transData)
def desc(fig,title,subtitle,foot):
    fig.text(.015,.97,title,fontsize=15,fontweight='bold',va='top')
    fig.text(.015,.89,subtitle,color=gray,fontsize=10.2,va='top')
    fig.text(.015,.017,foot,color=gray,fontsize=9,va='bottom')
def paired(r,title,subtitle,foot,name,xlab):
    fig=plt.figure(figsize=(10.7,5.35))
    ax=fig.add_axes([.313,.204,.485,.57])
    trans=axes(ax)
    labels=[];ys=[]
    for i,(label,q,c) in enumerate(r):
        y=(len(r)-1-i)//2*2.5+(1-i%2)*.85
        ys.append(y);labels.append(label)
        v,lo,hi=[float(q[k]) for k in ['r','lo','hi']]
        dots(ax,y,v,lo,hi,c)
        ax.text(1.035,y,f'{v:.3f}   [{lo:.3f}, {hi:.3f}]'.replace('-','−'),transform=trans,color=c,va='center',fontsize=9.5)
    ax.set(yticks=ys,yticklabels=labels,xticks=np.arange(0,.51,.1),xlabel=xlab,xlim=(-.09,.51),ylim=(-.55,max(ys)+.55))
    desc(fig,title,subtitle,foot)
    save(fig,name)
s=index('stability','measure')
paired([('GPT-2 / XGLM     Mean M',s['released','M'],green),('Signed contrast D',s['released','D'],rust),
        ('Qwen / SmolLM     Mean M',s['compact','M'],green),('Signed contrast D',s['compact','D'],rust),
        ('GPT-2     Surprisal',s['gpt','surprisal'],blue),('Attention entropy',s['gpt','entropy'],rust)],
    'Which reader effects carry over to new passages?',
    'Each pair of predictors enters the same regression. Higher correlations indicate more consistent reader slopes.',
    '871 L2 readers  •  12 passages  •  Intervals resample readers 2,000 times with the passage split fixed.\nQwen2.5-0.5B and SmolLM-135M use 4-bit base weights. Attention entropy averages across layers, heads and subtokens.',
    'stability','Cross-passage Pearson correlation  (95% interval)')
p=index('prediction');pl=index('prediction_lopo')
methods=[('released','selected_personal','GPT-2 / XGLM     Select one LM'),('released','mix_personal','Fit individual mixture weights'),
    ('released','mix_partial','Shrink weights toward shared mix'),('released','personal_M','Adapt sensitivity to mean M'),
    ('released','personal_MD','Then adapt contrast D'),
    ('compact','selected_personal','Qwen / SmolLM     Select one LM'),('compact','mix_personal','Fit individual mixture weights'),
    ('compact','mix_partial','Shrink weights toward shared mix'),('compact','personal_M','Adapt sensitivity to mean M'),
    ('compact','personal_MD','Then adapt contrast D'),
    ('gpt','personal_S_alone','GPT-2     Adapt surprisal sensitivity'),('gpt','both','Add shared attention entropy'),
    ('gpt','SH_vs_personal_S_alone','Add individualized attention entropy')]
fig=plt.figure(figsize=(11.6,8.5))
ax=fig.add_axes([.315,.202,.555,.585]);tr=axes(ax)
ax.set_xlabel('Decrease in log-time RMSE × 1,000   (positive values improve prediction)',labelpad=10)
yy=[14.5,13.5,12.5,11.5,10.5,8.5,7.5,6.5,5.5,4.5,2.5,1.5,.5]
for y,(g,k,l) in zip(yy,methods):
    r=p[g,k]
    v,lo,hi=[1000*float(r[key]) for key in ['rmse_gain','lo','hi']]
    dots(ax,y+.10,v,lo,hi,green)
    ax.plot(1000*float(pl[g,k]['rmse_gain']),y-.15,marker='D',mfc='white',mec=blue,ms=5.2,mew=1.4)
    ax.text(1.025,y,f'{v:+.3f}'.replace('-','−'),va='center',transform=tr,fontsize=10.2,color=green)
ax.set(yticks=yy,yticklabels=[l for g,k,l in methods],ylim=(0,15.25))
ax.text(1.025,15.48,'6 vs. 6',transform=tr,color=gray,fontsize=9.2)
ax.legend(handles=[Line2D([],[],marker='o',color=green,label='Six training texts, six test texts'),Line2D([],[],marker='D',mfc='white',ls='none',color=blue,label='Leave one passage out')],loc='upper left',bbox_to_anchor=(-.55,1.11),ncol=2,frameon=False,fontsize=9.5)
desc(fig,'What helps when predicting the same readers on new texts?',
     'Each strategy uses earlier passages to predict a reader’s log fixation times. All models learn each reader’s baseline speed.',
     'References for each pair, in order, are the globally selected LM, the common mixture (twice), the joint model and personalized M.\nThe GPT-2 rows use shared surprisal (twice) and personalized surprisal. Intervals resample readers for fixed texts and fits.\nThe RMSE is about 0.50 in log milliseconds. A plotted gain of 0.40 represents an absolute reduction of 0.00040.')
save(fig,'prediction')
paired([(l,s[g,k],blue if k=='surprisal' else rust) for g,tag in [('gpt','All layers'),('top_sum','Top layer'),('top_sum_adjusted','Top layer with controls')] for l,k in [(tag+'     Surprisal','surprisal'),('Attention entropy','entropy')]],
    'Does the entropy calculation change the result?',
    'Each row reports consistency across two sets of six whole texts. All three specifications use the same readers and observations.',
    'All layers uses the mean over subtokens. Top layer sums token entropies within each word. Both average over attention heads.\nThe final pair also controls for the number of subtokens and the previous word’s surprisal. The last two pairs are exploratory.',
    'attention','Cross-passage Pearson correlation  (95% interval)')
# Comparable within-specification personalization choices on the same visual scale.
fig=plt.figure(figsize=(12.3,5.85))
a=fig.add_axes([.29,.218,.252,.545]);b=fig.add_axes([.657,.218,.255,.545])
ax1=axes(a);ax2=axes(b)
labels=[];ys=[];joint=[]
for j,(group,label,key,method,col) in enumerate([
    ('released','GPT-2 / XGLM     Mean surprise','M','personal_M',green),
    ('released','Model contrast','D','personal_D',rust),
    ('compact','Qwen / SmolLM     Mean surprise','M','personal_M',green),
    ('compact','Model contrast','D','personal_D',rust),
    ('gpt','GPT-2     Surprisal','surprisal','personal_S',green),
    ('gpt','Attention entropy','entropy','personal_H',rust)]):
    y=[6.0,5.0,3.5,2.5,1.,0.][j]
    q=s[group,key];r=p[group,method]
    assert r['ref']=='both'
    labels.append(label);ys.append(y)
    y0,lo,hi=[float(q[k]) for k in ('r','lo','hi')]
    val,l,h=[float(r[k]) for k in ('rmse_gain','lo','hi')]
    dots(a,y,y0,lo,hi,col)
    dots(b,y,val*1000,l*1000,h*1000,col)
    a.text(1.02,y,f'{y0:.3f}'.replace('-','−'),transform=ax1,va='center',color=col,fontsize=11,fontweight='bold')
    b.text(1.02,y,f'{val*1000:.3f}'.replace('-','−'),transform=ax2,va='center',color=col,fontsize=11,fontweight='bold')
    joint.append(dict(analysis=group,variable=key,method=method,r=y0,r_lo=lo,r_hi=hi,
        gain_x1000=val*1000,gain_lo_x1000=l*1000,gain_hi_x1000=h*1000,
        rmse_reduction_pct=r['relative_gain_pct'],lopo_rmse_reduction_pct=pl[group,method]['relative_gain_pct']))
a.set(yticks=ys,yticklabels=labels,xlim=(-.105,.46),ylim=(-.55,6.55),xticks=[-.1,0,.1,.2,.3,.4],xlabel='Pearson r across text sets')
b.set(yticks=[],xlim=(-.04,.55),ylim=(-.55,6.55),xticks=[0,.1,.2,.3,.4,.5],xlabel='Reduction in log-time RMSE × 1,000')
a.set_title('Consistency of reader slopes',fontsize=11.8,loc='left',fontweight='bold',color=ink,pad=10)
b.set_title('Gain from personalizing one slope',fontsize=11.8,loc='left',fontweight='bold',color=ink,pad=10)
desc(fig,'What should we personalize when predicting reading times?',
    'Both predictors in each pair enter the same model. Each test adjusts one reader slope and keeps the other slope shared.',
    '871 readers  •  12 passages  •  Lines show 95% reader resampling intervals with the split fixed. Larger values on the right mean lower error.\nA value of 0.368 represents an RMSE drop of 0.000368 on a baseline near 0.50. The compact pair selected zero contrast adaptation in both folds.')
save(fig,'main')
with (data/'matched_effects.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=joint[0],lineterminator='\n');writer.writeheader();writer.writerows(joint)
(dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
