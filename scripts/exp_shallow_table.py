import csv, os, sys, time
from collections import defaultdict
import numpy as np
import torch

ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..'))
sys.path.insert(0,ROOT)
from utils import load_model, AttentionHook, get_model_info

OUT=os.path.join(os.path.dirname(__file__),'experiment_results')
os.makedirs(OUT,exist_ok=True)
LAYERS=[0,1,2,3]
MAP_N=0.5
HIGH_N=2.0
KEEP=64
MAX_LEN=128
CONTRIB=os.path.join(OUT,'shallow_tail_rank_contrib.csv')
COMPLETE=os.path.join(OUT,'shallow_table_completeness.csv')
EVAL=os.path.join(OUT,'shallow_table_eval.csv')
SUMMARY=os.path.join(OUT,'shallow_table_summary.csv')
TABLE=os.path.join(OUT,'shallow_tables_rank64.pt')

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
FIELDS=['layer','head','rank_idx','singular_value','sigma_ratio','tail_recall_mean','tail_recall_median','avg_cand_ratio','num_samples']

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

def split_w(hook,layer,head,info):
    d=info['head_dim']; kv=head*info['num_kv_heads']//info['num_q_heads']
    wq=hook.q_weights[layer].T.float()[:,head*d:(head+1)*d].contiguous()
    wk=hook.k_weights[layer].T.float()[:,kv*d:(kv+1)*d].contiguous()
    return wq,wk

def svd(wq,wk):
    return np.linalg.svd((wq@wk.T).numpy().astype(np.float64),full_matrices=False)

def done_heads():
    c=defaultdict(int)
    if os.path.exists(CONTRIB):
        with open(CONTRIB,encoding='utf-8-sig') as f:
            for r in csv.DictReader(f): c[(int(r['layer']),int(r['head']))]+=1
    return {k for k,v in c.items() if v>=1024}

def collect_hidden(tokenizer,hook):
    bank=[]
    for ti,t in enumerate(TEXTS):
        tok=tokenizer(t,return_tensors='pt',truncation=True,max_length=MAX_LEN)
        hook.run_and_collect(tok)
        item={'text_idx':ti,'seq_len':int(tok['input_ids'].shape[1]),'layers':{}}
        for l in LAYERS: item['layers'][l]=hook.h_data[l][0].float().cpu()
        bank.append(item); print('[HIDDEN]',ti,item['seq_len'])
    return bank

def analyze_head(hook,info,bank,l,h):
    t0=time.perf_counter(); wq,wk=split_w(hook,l,h,info); u,s,vt=svd(wq,wk)
    ut=torch.from_numpy(u.copy()).float(); vt=torch.from_numpy(vt.copy()).float(); st=torch.from_numpy(s.copy()).float()
    n=len(s); rec=[[] for _ in range(n)]; cand=[[] for _ in range(n)]
    for item in bank:
        x=item['layers'][l]; seq=x.shape[0]
        if seq<4: continue
        sgt=(x@wq)@(x@wk).T
        tail=sgt>(sgt.mean(-1,keepdim=True)+HIGH_N*sgt.std(-1,keepdim=True))
        tc=tail.sum(-1).float(); valid=torch.where(tc>0)[0]
        if valid.numel()==0: continue
        qa=x@ut; ka=x@vt.T
        for r in range(n):
            sr=(qa[:,r:r+1]*st[r])@ka[:,r:r+1].T
            m=sr>(sr.mean(-1,keepdim=True)+MAP_N*sr.std(-1,keepdim=True))
            rr=((m&tail).sum(-1).float()[valid]/tc[valid]).tolist()
            rec[r].extend(rr); cand[r].append(float(m.sum(-1).float().mean().item()/seq))
    rows=[]
    for r in range(n):
        rows.append({'layer':l,'head':h,'rank_idx':r,'singular_value':float(s[r]),'sigma_ratio':float(s[r]/s[0]) if s[0] else 0.0,'tail_recall_mean':mean(rec[r]),'tail_recall_median':pct(rec[r],50),'avg_cand_ratio':mean(cand[r]),'num_samples':len(rec[r])})
    top=[x['rank_idx'] for x in sorted(rows,key=lambda z:z['tail_recall_mean'],reverse=True)[:10]]
    print(f'[HEAD] L{l}H{h} {time.perf_counter()-t0:.1f}s top10={top}')
    return rows

def build_contrib(model,tokenizer,hook,info):
    bank=collect_hidden(tokenizer,hook); done=done_heads()
    for l in LAYERS:
        for h in range(info['num_q_heads']):
            if (l,h) in done:
                print('[SKIP]',l,h); continue
            append(analyze_head(hook,info,bank,l,h),CONTRIB,FIELDS)

def check(info):
    c=defaultdict(int)
    if os.path.exists(CONTRIB):
        with open(CONTRIB,encoding='utf-8-sig') as f:
            for r in csv.DictReader(f): c[(int(r['layer']),int(r['head']))]+=1
    rows=[]; ok=True
    for l in LAYERS:
        for h in range(info['num_q_heads']):
            cnt=c[(l,h)]; good=(cnt==1024); ok=ok and good
            rows.append({'layer':l,'head':h,'rank_count':cnt,'expected_rank_count':1024,'complete':int(good)})
    save(rows,COMPLETE); print('[COMPLETE]',ok,'rows',sum(r['rank_count'] for r in rows)); return ok

def rank_orders():
    g=defaultdict(list)
    with open(CONTRIB,encoding='utf-8-sig') as f:
        for r in csv.DictReader(f): g[(int(r['layer']),int(r['head']))].append((int(r['rank_idx']),float(r['tail_recall_mean'])))
    return {k:[a for a,b in sorted(v,key=lambda x:x[1],reverse=True)] for k,v in g.items()}

def make_tables(hook,info):
    if os.path.exists(TABLE):
        print('[LOAD]',TABLE); return torch.load(TABLE,map_location='cpu')
    ro=rank_orders(); tables={}
    for l in LAYERS:
        for h in range(info['num_q_heads']):
            if len(ro.get((l,h),[]))<1024: raise RuntimeError(f'missing L{l}H{h}')
            wq,wk=split_w(hook,l,h,info); u,s,vt=svd(wq,wk); sel=ro[(l,h)][:KEEP]
            tables[(l,h)]={'u':torch.from_numpy(u[:,sel].copy()).float(),'s':torch.from_numpy(s[sel].copy()).float(),'v':torch.from_numpy(vt[sel,:].T.copy()).float(),'selected':sel}
        print('[TABLE] layer',l)
    torch.save(tables,TABLE); print('[SAVE]',TABLE); return tables

def route(x,t):
    q=x@t['u']; k=x@t['v']; sc=(q*t['s'])@k.T
    return sc>(sc.mean(-1,keepdim=True)+MAP_N*sc.std(-1,keepdim=True))

def cover(mask,sgt):
    seq=sgt.shape[0]; tail=sgt>(sgt.mean(-1,keepdim=True)+HIGH_N*sgt.std(-1,keepdim=True))
    recalls=[]; precs=[]; cands=[]
    for i in range(seq):
        tc=int(tail[i].sum()); sc=int(mask[i].sum()); cands.append(sc)
        if tc==0: continue
        tp=int((mask[i]&tail[i]).sum()); recalls.append(tp/tc); precs.append(tp/sc if sc else 1.0)
    return {'tail_recall':mean(recalls),'tail_precision':mean(precs),'avg_cand':mean(cands),'cand_ratio':mean(cands)/seq if seq else 0.0}

def eval_tables(tokenizer,hook,info,tables):
    bank=collect_hidden(tokenizer,hook); rows=[]
    for item in bank:
        for l in LAYERS:
            x=item['layers'][l]
            for h in range(info['num_q_heads']):
                wq,wk=split_w(hook,l,h,info); sgt=(x@wq)@(x@wk).T; m=route(x,tables[(l,h)])
                rows.append({'text_idx':item['text_idx'],'seq_len':item['seq_len'],'layer':l,'head':h,'map_n':MAP_N,'high_n':HIGH_N,**cover(m,sgt)})
    save(rows,EVAL)
    summ=[]
    for name,recs in [('all',rows)]+[(f'L{l}',[r for r in rows if r['layer']==l]) for l in LAYERS]:
        summ.append({'group':name,'num_items':len(recs),'tail_recall':mean([r['tail_recall'] for r in recs]),'tail_precision':mean([r['tail_precision'] for r in recs]),'cand_ratio':mean([r['cand_ratio'] for r in recs]),'avg_cand':mean([r['avg_cand'] for r in recs])})
    save(summ,SUMMARY)
    for r in summ: print('[SUMMARY]',r)

def main():
    torch.set_grad_enabled(False)
    model,tokenizer=load_model(); info=get_model_info(model)
    print('[MODEL]',info['model_type'],info['num_layers'],info['num_q_heads'],info['num_kv_heads'])
    hook=AttentionHook(model); hook.attach()
    build_contrib(model,tokenizer,hook,info)
    ok=check(info)
    if not ok: raise SystemExit('[STOP] table incomplete')
    tables=make_tables(hook,info)
    eval_tables(tokenizer,hook,info,tables)
    hook.remove(); print('[OK] shallow complete table experiment done')

if __name__=='__main__': main()
