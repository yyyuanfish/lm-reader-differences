"""Score base LMs on the released words. Use unmodified 4-bit MLX base checkpoints.
Use a verified local snapshot or retrieve only config, tokenizer and safetensors (--fetch).
"""
import argparse,csv,hashlib,json,math
from pathlib import Path
from tokenizers import Tokenizer

root=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser()
p.add_argument('--data-dir',type=Path,default=root/'data')
p.add_argument('--out',type=Path,default=root/'analysis_outputs/alignment')
p.add_argument('--models',type=Path,required=True)
p.add_argument('--name',choices=['qwen25','smol1'],required=True)
p.add_argument('--fetch',action='store_true')
p.add_argument('--test-format',action='store_true',help='Check text alignment only, before loading weights')
a=p.parse_args()
meta=json.loads(Path(__file__).with_name('compact_models.json').read_text())[a.name]
path=a.models/a.name
path.mkdir(parents=True,exist_ok=True)
for name,spec in meta['files'].items():
    if a.test_format and name=='model.safetensors':continue
    f=path/name
    if not f.exists() and a.fetch:
        from huggingface_hub import hf_hub_download
        hf_hub_download(meta['repo'],filename=name,revision=meta['revision'],local_dir=path)
    if a.test_format and not f.exists():f=path/(name+'.part')
    assert f.stat().st_size==spec['bytes'],f
    if 'sha256' in spec:
        with f.open('rb') as src:assert hashlib.file_digest(src,'sha256').hexdigest()==spec['sha256']
    else:
        raw=f.read_bytes()
        assert hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()==spec['git_blob']
    if name=='tokenizer.json':tok=Tokenizer.from_file(str(f))
if not hasattr(tok,'encode'):tok=tok.compile()
rows=list(csv.DictReader((a.data_dir/'surprisal_mecol2.csv').open()))
parts=[]
for passage in 'ABCDEFGHIJKL':
    wr=sorted((r for r in rows if r['unique_id'].startswith(passage)),key=lambda r:int(r['wordnum']))
    words=[r['word_clean'] for r in wr]
    ids=[list(tok.encode((' ' if j else '')+w,add_special_tokens=False).ids) for j,w in enumerate(words)]
    assert all(ids) and sum(ids,[])==list(tok.encode(' '.join(words),add_special_tokens=False).ids)
    parts.append((wr,ids))
print(a.name,'tokens',sum(len(sum(k,[])) for _,k in parts),flush=True)
if a.test_format:raise SystemExit(0)
import mlx.core as mx
from mlx_lm.utils import load_model
mx.set_cache_limit(64*1024**2)
model,cfg=load_model(path,strict=True,lazy=True,trust_remote_code=False)
assert cfg['model_type'] in ['qwen2','llama'] and cfg['tie_word_embeddings']
assert cfg['quantization']['bits']==4 and cfg['quantization']['group_size']==64
model.eval()
results=[]
for wr,ids in parts:
    flat=sum(ids,[])
    x=mx.array([flat],dtype=mx.int32)
    # Drop last logit vector. Observe flat[t] under the causal distribution from t-1.
    scores=model(x)[0,:-1]
    mx.eval(scores)
    assert scores.shape==(len(flat)-1,cfg['vocab_size'])
    pieces=[float('nan')]
    for j in range(0,len(flat)-1,24):
        logits=scores[j:j+24].astype(mx.float32)
        ll=mx.take_along_axis(logits,x[0,j+1:j+1+len(logits),None],axis=-1)[:,0]
        bits=(mx.logsumexp(logits,axis=-1)-ll)/math.log(2)
        pieces.extend(bits.tolist())
    assert len(pieces)==len(flat) and all(math.isfinite(z) and z>=0 for z in pieces[1:])
    if wr[0]['unique_id']=='A1':
        # Test causal masking by repeating the same prefix with no future words in the input.
        z=model(x[:,:12])[0,-1].astype(mx.float32)
        check=(mx.logsumexp(z)-z[flat[12]]).item()/math.log(2)
        assert abs(check-pieces[12])<.25,(check,pieces[12])
        print('prefix check, absolute difference in bits',abs(check-pieces[12]),flush=True)
    jj=0
    for w,tokens in zip(wr,ids):
        end=jj+len(tokens)
        results.append({'unique_id':w['unique_id'],a.name:sum(pieces[jj:end]),a.name+'_tokens':len(tokens)})
        jj=end
    del scores
    print(wr[0]['unique_id'],len(flat),flush=True)
a.out.mkdir(parents=True,exist_ok=True)
with (a.out/(a.name+'.csv')).open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=results[0],lineterminator='\n')
 w.writeheader()
 w.writerows(results)
