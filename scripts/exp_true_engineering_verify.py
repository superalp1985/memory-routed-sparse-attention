import csv, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..'))
sys.path.insert(0,ROOT)
from utils import load_model, get_model_info
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

OUT=os.path.join(os.path.dirname(__file__),'experiment_results')
CONTRIB=os.path.join(OUT,'true_attn_rank_contrib.csv')
DETAIL=os.path.join(OUT,'true_engineering_answer_detail.csv')
SUMMARY=os.path.join(OUT,'true_engineering_answer_summary.csv')
COST=os.path.join(OUT,'true_engineering_cost_summary.csv')

LAYERS=[0,1,2,3]
BEST_KEEP=96
BEST_MAP_N=-0.3
MAX_LEN=128
MAX_NEW=8

CASES=[
    {'case_id':'color_box','type':'literal','context':'红色盒子里有三支铅笔和一本蓝色笔记本。','question':'盒子是什么颜色？','answer':'红色','aliases':['红色']},
    {'case_id':'count_pencil','type':'literal','context':'红色盒子里有三支铅笔和一本蓝色笔记本。','question':'盒子里有几支铅笔？','answer':'三支','aliases':['三支','3支','3']},
    {'case_id':'negation','type':'negation','context':'桌子上没有橡皮，只有尺子、钢笔和白纸。','question':'桌子上有橡皮吗？只回答有或没有。','answer':'没有','aliases':['没有']},
    {'case_id':'order','type':'order','context':'小明先拿起钥匙，然后打开木门，最后走进房间。','question':'小明打开木门之前先拿起了什么？','answer':'钥匙','aliases':['钥匙']},
    {'case_id':'copy_code','type':'copy','context':'请记住代码 ZX-73，临时口令是 blue-river。','question':'代码是什么？请原样回答。','answer':'ZX-73','aliases':['ZX-73','zx-73']},
    {'case_id':'copy_pwd','type':'copy','context':'请记住代码 ZX-73，临时口令是 blue-river。','question':'临时口令是什么？请原样回答。','answer':'blue-river','aliases':['blue-river']},
    {'case_id':'class','type':'class','context':'苹果、香蕉和梨都是水果，老虎和熊猫都是动物。','question':'熊猫属于水果还是动物？','answer':'动物','aliases':['动物']},
    {'case_id':'en_color','type':'literal','context':'The green cup is beside the small black radio on the desk.','question':'What color is the cup? Answer with one word.','answer':'green','aliases':['green']},
]


def prompt(c): return f"只回答答案，不要解释。\n文本：{c['context']}\n问题：{c['question']}\n答案："
def mean(xs): return float(sum(xs)/len(xs)) if xs else 0.0
def save(rows,path):
    if not rows: return
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print('[SAVE]',path)

def repeat_kv(x,n):
    b,h,s,d=x.shape
    if n==1: return x
    return x[:,:,None,:,:].expand(b,h,n,s,d).reshape(b,h*n,s,d)

def row_mask(score,vis,map_n):
    out=torch.zeros_like(vis)
    for i in range(score.shape[0]):
        idx=torch.where(vis[i])[0]
        if idx.numel()==0: continue
        if idx.numel()==1:
            out[i,idx]=True; continue
        vals=score[i,idx]
        out[i,idx]=vals>(vals.mean()+map_n*vals.std(unbiased=False))
    return out

def rank_orders():
    g={}
    with open(CONTRIB,encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            k=(int(r['layer']),int(r['head']))
            g.setdefault(k,[]).append((int(r['rank_idx']),float(r['true_tail_recall_mean']),float(r['true_weight_mass']),float(r['true_top1_hit'])))
    return {k:[a for a,b,c,d in sorted(v,key=lambda x:(x[1],x[2],x[3]),reverse=True)] for k,v in g.items()}

def qkv_weight(model,l,h,info):
    attn=model.model.layers[l].self_attn; d=info['head_dim']; kv=h*info['num_kv_heads']//info['num_q_heads']
    return attn.q_proj.weight.detach().cpu().T.float()[:,h*d:(h+1)*d].contiguous(), attn.k_proj.weight.detach().cpu().T.float()[:,kv*d:(kv+1)*d].contiguous()

def build_tables(model,info,keep):
    ro=rank_orders(); tables={}
    for l in LAYERS:
        for h in range(info['num_q_heads']):
            wq,wk=qkv_weight(model,l,h,info)
            u,s,vt=np.linalg.svd((wq@wk.T).numpy().astype('float64'),full_matrices=False)
            sel=ro[(l,h)][:keep]
            tables[(l,h)]={'u':torch.from_numpy(u[:,sel].copy()).float(),'s':torch.from_numpy(s[sel].copy()).float(),'v':torch.from_numpy(vt[sel,:].T.copy()).float()}
    return tables

class SparseHook:
    def __init__(self,model,tables,info,layers,map_n):
        self.model=model; self.tables=tables; self.info=info; self.layers=set(layers); self.map_n=map_n; self.orig={}; self.stats=[]
    def attach(self):
        info=self.info; tables=self.tables; layers=self.layers; map_n=self.map_n; stats=self.stats
        for li,layer in enumerate(self.model.model.layers):
            if li not in layers: continue
            attn=layer.self_attn; self.orig[li]=attn.forward
            def make(attn_module,lidx):
                def wrapped(hidden_states,position_embeddings,attention_mask,past_key_values=None,**kw):
                    b,seq,_=hidden_states.shape; dtype=hidden_states.dtype; dev=hidden_states.device; d=info['head_dim']; nq=info['num_q_heads']; nkv=info['num_kv_heads']; shape=(*hidden_states.shape[:-1],-1,d)
                    q=attn_module.q_norm(attn_module.q_proj(hidden_states).view(shape)).transpose(1,2)
                    k=attn_module.k_norm(attn_module.k_proj(hidden_states).view(shape)).transpose(1,2)
                    v=attn_module.v_proj(hidden_states).view(shape).transpose(1,2)
                    cos,sin=position_embeddings; q,k=apply_rotary_pos_emb(q,k,cos,sin); k=repeat_kv(k,nq//nkv); v=repeat_kv(v,nq//nkv); key_len=k.shape[-2]
                    scaling=getattr(attn_module,'scaling',d**-0.5); all_idx=torch.arange(key_len,device=dev); outs=[]
                    st={'layer':lidx,'seq':seq,'heads':nq,'visible_pairs':0,'candidate_pairs':0,'fallback_rows':0,'route_ms':0.0,'refine_ms':0.0}
                    for h in range(nq):
                        t=tables[(lidx,h)]; u=t['u'].to(dev); sl=t['s'].to(dev); vv=t['v'].to(dev)
                        vis=torch.tril(torch.ones(seq,key_len,device=dev,dtype=torch.bool)) if attention_mask is None else attention_mask[0,0,:seq,:key_len]>torch.finfo(attention_mask.dtype).min/2
                        t0=time.perf_counter()
                        rs=((hidden_states[0].float()@u)*sl)@(hidden_states[0].float()@vv).T
                        rm=row_mask(rs.cpu(),vis.cpu(),map_n).to(dev)
                        st['route_ms']+=(time.perf_counter()-t0)*1000
                        oh=torch.zeros(seq,d,device=dev,dtype=torch.float32); qh=q[0,h]; kh=k[0,h]; vh=v[0,h]
                        t1=time.perf_counter()
                        for qi in range(seq):
                            visible_idx=all_idx[vis[qi]]
                            idx=torch.where(rm[qi])[0]
                            if idx.numel()==0:
                                idx=visible_idx; st['fallback_rows']+=1
                            st['visible_pairs']+=int(visible_idx.numel())
                            st['candidate_pairs']+=int(idx.numel())
                            score=(qh[qi].float()@kh[idx].float().T)*scaling
                            if attention_mask is not None: score=score+attention_mask[0,0,qi,idx].float()
                            oh[qi]=torch.softmax(score,dim=-1)@vh[idx].float()
                        st['refine_ms']+=(time.perf_counter()-t1)*1000
                        outs.append(oh.to(dtype))
                    stats.append(st)
                    out=torch.stack(outs,0).unsqueeze(0).transpose(1,2).contiguous().view(b,seq,nq*d)
                    return attn_module.o_proj(out), None
                return wrapped
            attn.forward=make(attn,li)
    def remove(self):
        for li,fn in self.orig.items(): self.model.model.layers[li].self_attn.forward=fn
        self.orig.clear()

def decode_token(tokenizer,idx):
    try: return tokenizer.decode([int(idx)])
    except Exception: return str(int(idx))

def answer_token_metrics(tokenizer,logits,aliases):
    p=torch.softmax(logits.float(),dim=-1)
    order=torch.argsort(p,descending=True)
    out=[]
    for alias in aliases:
        ids=tokenizer(alias,add_special_tokens=False).input_ids
        if not ids: continue
        tid=ids[0]
        rank=int((order==tid).nonzero(as_tuple=False)[0,0].item()+1)
        out.append((float(p[tid].item()),rank,alias,tid))
    if not out: return 0.0,999999,'',-1
    return max(out,key=lambda x:(x[0],-x[1]))

def gold_sequence_nll(model,tokenizer,c,layers,tables,info):
    text=prompt(c)+c['answer']
    tok=tokenizer(text,return_tensors='pt').to(model.device)
    pids=tokenizer(prompt(c),return_tensors='pt').input_ids[0]
    plen=int(pids.shape[0])
    hook=None
    if layers:
        hook=SparseHook(model,tables,info,layers,BEST_MAP_N); hook.attach()
    with torch.no_grad(): out=model(input_ids=tok['input_ids'],use_cache=False)
    if hook: hook.remove()
    ids=tok['input_ids'][0]
    logp=F.log_softmax(out.logits[0,plen-1:-1].float(),dim=-1)
    tgt=ids[plen:]
    vals=logp[torch.arange(tgt.numel(),device=tgt.device),tgt]
    return float((-vals.mean()).item()), float(vals.sum().exp().item())

def run_condition(model,tokenizer,info,tables,name,layers,c):
    text=prompt(c); tok=tokenizer(text,return_tensors='pt').to(model.device); plen=tok['input_ids'].shape[1]
    hook=None
    if layers:
        hook=SparseHook(model,tables,info,layers,BEST_MAP_N); hook.attach()
    t0=time.perf_counter()
    with torch.no_grad():
        pre=model(input_ids=tok['input_ids'],use_cache=False)
        ids=model.generate(**tok,max_new_tokens=MAX_NEW,do_sample=False,use_cache=False,pad_token_id=tokenizer.eos_token_id)
    elapsed=(time.perf_counter()-t0)*1000
    stats=hook.stats if hook else []
    if hook: hook.remove()
    ans=tokenizer.decode(ids[0,plen:],skip_special_tokens=True).strip()
    logits=pre.logits[0,-1]
    p=torch.softmax(logits.float(),dim=-1); top=torch.topk(p,2)
    gold_prob,gold_rank,best_alias,gold_tid=answer_token_metrics(tokenizer,logits,c['aliases'])
    nll,seq_prob=gold_sequence_nll(model,tokenizer,c,layers,tables,info)
    norm=ans.replace(' ','').lower()
    contains=int(any(a.replace(' ','').lower() in norm for a in c['aliases']))
    visible=sum(s['visible_pairs'] for s in stats); cand=sum(s['candidate_pairs'] for s in stats)
    route_ms=sum(s['route_ms'] for s in stats); refine_ms=sum(s['refine_ms'] for s in stats)
    fallback=sum(s['fallback_rows'] for s in stats)
    return {
        'case_id':c['case_id'],'type':c['type'],'condition':name,'layers':','.join(map(str,layers)) if layers else 'full','answer':ans,'expected':c['answer'],'contains_answer':contains,
        'top1_token':decode_token(tokenizer,int(top.indices[0])),'top1_prob':float(top.values[0]),'top1_margin':float(top.values[0]-top.values[1]),'logit_entropy':float(-(p*torch.log(p.clamp_min(1e-12))).sum().item()),
        'gold_first_alias':best_alias,'gold_first_token_id':gold_tid,'gold_first_prob':gold_prob,'gold_first_rank':gold_rank,'gold_answer_nll':nll,'gold_answer_seq_prob':seq_prob,
        'elapsed_ms':elapsed,'visible_pairs':visible,'candidate_pairs':cand,'candidate_ratio':cand/max(1,visible),'highdim_reduction':1.0-cand/max(1,visible),'route_ms':route_ms,'refine_ms':refine_ms,'fallback_rows':fallback,
    }

def summarize(rows):
    out=[]
    for cond in ['full','sparse_true_L0','sparse_true_L0_L1','sparse_true_L0_L3']:
        rec=[r for r in rows if r['condition']==cond]
        out.append({
            'condition':cond,'num_cases':len(rec),'contains_answer':mean([r['contains_answer'] for r in rec]),'gold_first_prob':mean([r['gold_first_prob'] for r in rec]),'gold_first_rank':mean([r['gold_first_rank'] for r in rec]),'gold_answer_nll':mean([r['gold_answer_nll'] for r in rec]),'gold_answer_seq_prob':mean([r['gold_answer_seq_prob'] for r in rec]),'top1_prob':mean([r['top1_prob'] for r in rec]),'top1_margin':mean([r['top1_margin'] for r in rec]),'logit_entropy':mean([r['logit_entropy'] for r in rec]),'elapsed_ms':mean([r['elapsed_ms'] for r in rec])
        })
    return out

def cost_summary(rows,info):
    out=[]
    d=info['head_dim']; hidden=info['hidden_size']
    for cond in ['sparse_true_L0','sparse_true_L0_L1','sparse_true_L0_L3']:
        rec=[r for r in rows if r['condition']==cond]
        visible=sum(r['visible_pairs'] for r in rec); cand=sum(r['candidate_pairs'] for r in rec)
        seq_avg=mean([len(prompt(next(c for c in CASES if c['case_id']==r['case_id']))) for r in rec])
        out.append({
            'condition':cond,'visible_pairs':visible,'candidate_pairs':cand,'candidate_ratio':cand/max(1,visible),'highdim_qk_v_reduction':1.0-cand/max(1,visible),
            'avg_route_ms_python':mean([r['route_ms'] for r in rec]),'avg_refine_ms_python':mean([r['refine_ms'] for r in rec]),'avg_elapsed_ms':mean([r['elapsed_ms'] for r in rec]),'fallback_rows':sum(r['fallback_rows'] for r in rec),
            'note':f'high-dim attention score/value work scales by candidate_ratio; current Python route uses keep={BEST_KEEP}, hidden={hidden}, head_dim={d} and is not optimized.'
        })
    return out

def main():
    torch.set_grad_enabled(False)
    if not os.path.exists(CONTRIB): raise SystemExit('missing true_attn_rank_contrib.csv')
    model,tokenizer=load_model(); info=get_model_info(model)
    tables=build_tables(model,info,BEST_KEEP)
    cond={'full':[],'sparse_true_L0':[0],'sparse_true_L0_L1':[0,1],'sparse_true_L0_L3':[0,1,2,3]}
    rows=[]
    for c in CASES:
        for name,layers in cond.items():
            row=run_condition(model,tokenizer,info,tables,name,layers,c)
            rows.append(row)
            print('[ROW]',c['case_id'],name,'contains',row['contains_answer'],'gold_prob',row['gold_first_prob'],'rank',row['gold_first_rank'],'cand_ratio',row['candidate_ratio'])
    save(rows,DETAIL)
    summ=summarize(rows); save(summ,SUMMARY)
    costs=cost_summary(rows,info); save(costs,COST)
    for s in summ: print('[SUMMARY]',s)
    for s in costs: print('[COST]',s)

if __name__=='__main__': main()
