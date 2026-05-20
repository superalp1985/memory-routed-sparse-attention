import csv, os, sys, time
from collections import defaultdict
import numpy as np
import torch

ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..'))
sys.path.insert(0,ROOT)
from utils import load_model, get_model_info
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

OUT=os.path.join(os.path.dirname(__file__),'experiment_results')
os.makedirs(OUT,exist_ok=True)
LAYERS=[0,1,2,3]
MAP_N=0.5
HIGH_N=2.0
KEEP=64
MAX_LEN=128
CONTRIB=os.path.join(OUT,'true_attn_rank_contrib.csv')
COMPLETE=os.path.join(OUT,'true_attn_table_completeness.csv')
VERIFY=os.path.join(OUT,'true_attn_verify.csv')
SUMMARY=os.path.join(OUT,'true_attn_verify_summary.csv')
TABLE=os.path.join(OUT,'true_attention_tables_rank64.pt')

TEXTS=[
 '红色盒子里有三支铅笔和一本蓝色笔记本。',
 '小明先拿起钥匙，然后打开木门，最后走进房间。',
 '苹果、香蕉和梨都是水果，老虎和熊猫都是动物。',
 '桌子上没有橡皮，只有尺子、钢笔和白纸。',
 'The green cup is beside the small black radio on the desk.',
 '机器学习算法可以从数据中发现模式，并用于分类、预测和排序。',
 '春天来了，花园里的桃花先开放，随后梨花也开放。',
 '请记住代码 ZX-73，临时口令是 blue-river。',
]
FIELDS=['layer','head','rank_idx','singular_value','sigma_ratio','true_tail_recall_mean','true_tail_recall_median','true_top1_hit','true_top3_hit','true_top5_hit','true_weight_mass','avg_cand_ratio','num_samples']

def mean(x): return float(np.mean(x)) if x else 0.0
def pct(x,q): return float(np.percentile(x,q)) if x else 0.0

def save(rows,path,fields=None):
    if not rows: return
    if fields is None: fields=list(rows[0].keys())
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    print('[SAVE]',path)

def append(rows,path,fields):
    exists=os.path.exists(path) and os.path.getsize(path)>0
    with open(path,'a',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        if not exists: w.writeheader()
        w.writerows(rows)
    print('[APPEND]',path,len(rows))

def repeat_kv(x,n):
    b,h,s,d=x.shape
    if n==1: return x
    return x[:,:,None,:,:].expand(b,h,n,s,d).reshape(b,h*n,s,d)

class TrueAttnCollector:
    def __init__(self,model,info):
        self.model=model; self.info=info; self.orig={}; self.data={}
    def attach(self):
        info=self.info; data=self.data
        for li,layer in enumerate(self.model.model.layers):
            if li not in LAYERS: continue
            attn=layer.self_attn; self.orig[li]=attn.forward
            def make(attn_module,lidx,orig):
                def wrapped(*args,**kw):
                    hs=kw.get('hidden_states',args[0] if args else None)
                    pe=kw.get('position_embeddings',args[1] if len(args)>1 else None)
                    am=kw.get('attention_mask',args[2] if len(args)>2 else None)
                    d=info['head_dim']; nq=info['num_q_heads']; nkv=info['num_kv_heads']
                    shape=(*hs.shape[:-1],-1,d)
                    q=attn_module.q_norm(attn_module.q_proj(hs).view(shape)).transpose(1,2)
                    k=attn_module.k_norm(attn_module.k_proj(hs).view(shape)).transpose(1,2)
                    cos,sin=pe; q,k=apply_rotary_pos_emb(q,k,cos,sin)
                    k=repeat_kv(k,nq//nkv)
                    data[lidx]={'hidden':hs.detach().float().cpu()[0],'q':q.detach().float().cpu()[0],'k':k.detach().float().cpu()[0],'mask':None if am is None else am.detach().float().cpu()[0,0]}
                    return orig(*args,**kw)
                return wrapped
            attn.forward=make(attn,li,self.orig[li])
    def remove(self):
        for li,fn in self.orig.items(): self.model.model.layers[li].self_attn.forward=fn
        self.orig.clear()
    def run(self,tok):
        self.data.clear()
        with torch.no_grad(): self.model(input_ids=tok['input_ids'].to(self.model.device),use_cache=False)
        return {k:v for k,v in self.data.items()}

def qkv_weight(model,l,h,info):
    attn=model.model.layers[l].self_attn; d=info['head_dim']; kv=h*info['num_kv_heads']//info['num_q_heads']
    wq=attn.q_proj.weight.detach().cpu().T.float()[:,h*d:(h+1)*d].contiguous()
    wk=attn.k_proj.weight.detach().cpu().T.float()[:,kv*d:(kv+1)*d].contiguous()
    return wq,wk

def svd(wq,wk): return np.linalg.svd((wq@wk.T).numpy().astype(np.float64),full_matrices=False)

def visible_mask(mask,seq):
    if mask is not None: return mask[:seq,:seq] > torch.finfo(mask.dtype).min/2
    return torch.tril(torch.ones(seq,seq,dtype=torch.bool))

def row_threshold_mask(score,vis,n):
    out=torch.zeros_like(vis)
    for i in range(score.shape[0]):
        idx=torch.where(vis[i])[0]
        if idx.numel()==0: continue
        if idx.numel()==1:
            out[i,idx]=True
            continue
        vals=score[i,idx]
        out[i,idx]=vals>(vals.mean()+n*vals.std(unbiased=False))
    return out


def true_stats(q,k,mask,head):
    seq=q.shape[1]; sc=q[head]@k[head].T; vis=visible_mask(mask,seq)
    tail=row_threshold_mask(sc,vis,HIGH_N)
    masked=sc.masked_fill(~vis,float('-inf'))
    order=torch.argsort(masked,dim=-1,descending=True)
    weights=torch.softmax(masked,dim=-1).masked_fill(~vis,0.0)
    return sc,vis,tail,order,weights

def done_heads():
    c=defaultdict(int)
    if os.path.exists(CONTRIB):
        with open(CONTRIB,encoding='utf-8-sig') as f:
            for r in csv.DictReader(f): c[(int(r['layer']),int(r['head']))]+=1
    return {k for k,v in c.items() if v>=1024}

def collect(model,tokenizer,collector):
    bank=[]
    for ti,t in enumerate(TEXTS):
        tok=tokenizer(t,return_tensors='pt',truncation=True,max_length=MAX_LEN)
        d=collector.run(tok)
        bank.append({'text_idx':ti,'seq_len':int(tok['input_ids'].shape[1]),'layers':d})
        print('[TRUE]',ti,bank[-1]['seq_len'])
    return bank

def rank_metric(cand,tail,order,weights,vis):
    rs=[]; top1=[]; top3=[]; top5=[]; wm=[]; cr=[]
    for i in range(cand.shape[0]):
        v=vis[i]; tc=int(tail[i].sum()); cc=int((cand[i]&v).sum()); cr.append(cc/max(1,int(v.sum())))
        if tc>0: rs.append(float(((cand[i]&tail[i]).sum()/tc).item()))
        top1.append(int(bool(cand[i,order[i,0]])))
        top3.append(int(bool(cand[i,order[i,:3]].any())))
        top5.append(int(bool(cand[i,order[i,:5]].any())))
        wm.append(float(weights[i][cand[i]&v].sum().item()))
    return rs,top1,top3,top5,wm,cr

def analyze_head(model,info,bank,l,h):
    t0=time.perf_counter(); wq,wk=qkv_weight(model,l,h,info); u,s,vt=svd(wq,wk)
    ut=torch.from_numpy(u.copy()).float(); vt=torch.from_numpy(vt.copy()).float(); st=torch.from_numpy(s.copy()).float(); n=len(s)
    rec=[[] for _ in range(n)]; t1=[[] for _ in range(n)]; t3=[[] for _ in range(n)]; t5=[[] for _ in range(n)]; wm=[[] for _ in range(n)]; cr=[[] for _ in range(n)]
    for item in bank:
        d=item['layers'][l]; x=d['hidden']; seq=x.shape[0]
        sc,vis,tail,order,weights=true_stats(d['q'],d['k'],d['mask'],h)
        qa=x@ut; ka=x@vt.T
        for r in range(n):
            sr=(qa[:,r:r+1]*st[r])@ka[:,r:r+1].T
            cand=row_threshold_mask(sr,vis,MAP_N)
            a,b,c,e,f,g=rank_metric(cand,tail,order,weights,vis)
            rec[r].extend(a); t1[r].extend(b); t3[r].extend(c); t5[r].extend(e); wm[r].extend(f); cr[r].extend(g)
    rows=[]
    for r in range(n):
        rows.append({'layer':l,'head':h,'rank_idx':r,'singular_value':float(s[r]),'sigma_ratio':float(s[r]/s[0]) if s[0] else 0.0,'true_tail_recall_mean':mean(rec[r]),'true_tail_recall_median':pct(rec[r],50),'true_top1_hit':mean(t1[r]),'true_top3_hit':mean(t3[r]),'true_top5_hit':mean(t5[r]),'true_weight_mass':mean(wm[r]),'avg_cand_ratio':mean(cr[r]),'num_samples':len(t1[r])})
    top=[x['rank_idx'] for x in sorted(rows,key=lambda z:(z['true_tail_recall_mean'],z['true_weight_mass'],z['true_top1_hit']),reverse=True)[:10]]
    print(f'[HEAD] L{l}H{h} {time.perf_counter()-t0:.1f}s top10={top}')
    return rows

def build(model,tokenizer,collector,info):
    bank=collect(model,tokenizer,collector); done=done_heads()
    for l in LAYERS:
        for h in range(info['num_q_heads']):
            if (l,h) in done: print('[SKIP]',l,h); continue
            append(analyze_head(model,info,bank,l,h),CONTRIB,FIELDS)
    return bank

def check(info):
    c=defaultdict(int)
    if os.path.exists(CONTRIB):
        with open(CONTRIB,encoding='utf-8-sig') as f:
            for r in csv.DictReader(f): c[(int(r['layer']),int(r['head']))]+=1
    rows=[]; ok=True
    for l in LAYERS:
        for h in range(info['num_q_heads']):
            cnt=c[(l,h)]; good=cnt==1024; ok=ok and good
            rows.append({'layer':l,'head':h,'rank_count':cnt,'expected_rank_count':1024,'complete':int(good)})
    save(rows,COMPLETE); print('[COMPLETE]',ok,sum(r['rank_count'] for r in rows)); return ok

def rank_orders():
    g=defaultdict(list)
    with open(CONTRIB,encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            key=(int(r['layer']),int(r['head']))
            g[key].append((int(r['rank_idx']),float(r['true_tail_recall_mean']),float(r['true_weight_mass']),float(r['true_top1_hit'])))
    return {k:[a for a,b,c,d in sorted(v,key=lambda x:(x[1],x[2],x[3]),reverse=True)] for k,v in g.items()}

def make_tables(model,info):
    ro=rank_orders(); tables={}
    for l in LAYERS:
        for h in range(info['num_q_heads']):
            wq,wk=qkv_weight(model,l,h,info); u,s,vt=svd(wq,wk); sel=ro[(l,h)][:KEEP]
            tables[(l,h)]={'u':torch.from_numpy(u[:,sel].copy()).float(),'s':torch.from_numpy(s[sel].copy()).float(),'v':torch.from_numpy(vt[sel,:].T.copy()).float(),'selected':sel}
    torch.save(tables,TABLE); print('[SAVE]',TABLE); return tables

def route(x,t,vis):
    sc=((x@t['u'])*t['s'])@(x@t['v']).T
    return row_threshold_mask(sc,vis,MAP_N),sc

def verify(bank,tables):
    rows=[]
    for item in bank:
        for l in LAYERS:
            d=item['layers'][l]; x=d['hidden']
            for h in range(d['q'].shape[0]):
                sc,vis,tail,order,weights=true_stats(d['q'],d['k'],d['mask'],h)
                cand,route_sc=route(x,tables[(l,h)],vis)
                a,b,c,e,f,g=rank_metric(cand,tail,order,weights,vis)
                rows.append({'text_idx':item['text_idx'],'seq_len':item['seq_len'],'layer':l,'head':h,'true_tail_recall':mean(a),'true_top1_hit':mean(b),'true_top3_hit':mean(c),'true_top5_hit':mean(e),'true_weight_mass':mean(f),'cand_ratio':mean(g),'avg_cand':mean([cand[i].sum().item() for i in range(cand.shape[0])]),'avg_visible':mean([vis[i].sum().item() for i in range(vis.shape[0])])})
    save(rows,VERIFY)
    summ=[]
    groups=[('all',rows)]+[(f'L{l}',[r for r in rows if r['layer']==l]) for l in LAYERS]
    for name,recs in groups:
        summ.append({'group':name,'num_items':len(recs),'true_tail_recall':mean([r['true_tail_recall'] for r in recs]),'true_top1_hit':mean([r['true_top1_hit'] for r in recs]),'true_top3_hit':mean([r['true_top3_hit'] for r in recs]),'true_top5_hit':mean([r['true_top5_hit'] for r in recs]),'true_weight_mass':mean([r['true_weight_mass'] for r in recs]),'cand_ratio':mean([r['cand_ratio'] for r in recs]),'avg_cand':mean([r['avg_cand'] for r in recs])})
    save(summ,SUMMARY)
    for r in summ: print('[VERIFY]',r)

def main():
    torch.set_grad_enabled(False)
    model,tokenizer=load_model(); info=get_model_info(model)
    print('[MODEL]',info['model_type'],info['num_layers'],info['num_q_heads'],info['num_kv_heads'])
    collector=TrueAttnCollector(model,info); collector.attach()
    bank=build(model,tokenizer,collector,info)
    ok=check(info)
    if not ok: raise SystemExit('[STOP] incomplete true attention table')
    tables=make_tables(model,info)
    verify(bank,tables)
    collector.remove(); print('[OK] true attention aligned table audit done')

if __name__=='__main__': main()
