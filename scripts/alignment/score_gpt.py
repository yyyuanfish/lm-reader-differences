"""Score the released cleaned MECO passages with GPT-2 Small. Exclude self in NAE."""
from pathlib import Path
import csv, json, math, argparse
import torch
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel

root=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser()
p.add_argument('--data-dir',type=Path,default=root/'data')
p.add_argument('--out',type=Path,default=root/'analysis_outputs/alignment')
p.add_argument('--model',type=Path,required=True,help='Local openai-community/gpt2 snapshot')
args=p.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
torch.set_num_threads(3)
tok=Tokenizer.from_file(str(args.model/'tokenizer.json'))
model=GPT2LMHeadModel.from_pretrained(str(args.model),attn_implementation='eager',local_files_only=True).eval()
rows=list(csv.DictReader((args.data_dir/'surprisal_mecol2.csv').open()))
results=[]
with torch.inference_mode():
 for passage in 'ABCDEFGHIJKL':
    wr=sorted((r for r in rows if r['unique_id'].startswith(passage)),key=lambda r:int(r['wordnum']))
    words=[r['word_clean'] for r in wr]
    ids=[tok.encode((' ' if j else '')+w,add_special_tokens=False).ids for j,w in enumerate(words)]
    flat=sum(ids,[])
    assert flat==tok.encode(' '.join(words),add_special_tokens=False).ids
    x=torch.tensor([flat])
    out=model(x,output_attentions=True,use_cache=False)
    # Use the preceding token's distribution. The first word of a passage has no prefix.
    lp=out.logits[0,:-1].float().log_softmax(dim=-1)
    surp=torch.cat([torch.tensor([float('nan')]),-lp.gather(1,x[0,1:,None])[:,0]/math.log(2)])
    att=torch.stack(out.attentions)[:,0].double()
    assert att.shape[:2]==(12,12) and att.triu(1).abs().max().item()<1e-8
    a=att.tril(-1)
    assert a[:,:,2:,:].sum(-1).min()>0
    a=a/a.sum(-1,keepdim=True).clamp_min(1e-100)
    entropy=-(a*a.clamp_min(1e-100).log()).sum(-1)
    n=torch.arange(len(flat),dtype=torch.float64)
    nae=entropy.mean((0,1))/n.clamp_min(2).log()
    nae[:2]=float('nan')
    top=entropy[-1].mean(0)/n.clamp_min(2).log()
    top[:2]=float('nan')
    assert 0<=nae[2:].min()<=nae[2:].max()<=1+1e-9
    j=0
    for w,ii in zip(wr,ids):
        end=j+len(ii)
        assert end>j
        results.append(dict(unique_id=w['unique_id'],gpt_local=float(surp[j:end].sum()),gpt_nae=float(nae[j:end].mean()),gpt_tokens=len(ii),top_sum=float(top[j:end].sum())))
        j=end
    print(passage,len(wr),len(flat),flush=True)
    del out,lp,att,a
with (args.out/'gpt.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=results[0],lineterminator='\n')
 w.writeheader()
 w.writerows(results)
d={a['unique_id']:a for a in rows}
use=[a for a in results if int(d[a['unique_id']]['wordnum'])>=3 and d[a['unique_id']]['GPT2']!='NA']
v=torch.tensor([[a['gpt_local'],float(d[a['unique_id']]['GPT2'])] for a in use],dtype=torch.float64)
print(len(v),float(torch.corrcoef(v.T)[0,1]),(v[:,0]-v[:,1]).abs().quantile(torch.tensor([0.5,0.95,1.],dtype=torch.float64)))
