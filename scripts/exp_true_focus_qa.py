import csv, os, sys, math
import numpy as np
import torch
import torch.nn.functional as F


ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..'))
sys.path.insert(0,ROOT)
from utils import load_model, get_model_info
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

OUT=os.path.join(os.path.dirname(__file__),'experiment_results')
BASE_TABLE=os.path.join(OUT,'true_attention_tables_rank64.pt')
CONTRIB=os.path.join(OUT,'true_attn_rank_contrib.csv')
SWEEP=os.path.join(OUT,'true_attn_param_sweep.csv')
SWEEP_SUM=os.path.join(OUT,'true_attn_param_sweep_summary.csv')
QA_CSV=os.path.join(OUT,'true_focus_qa_compare.csv')
QA_SUM=os.path.join(OUT,'true_focus_qa_summary.csv')
LAYERS=[0,1,2,3]
HIGH_N=2.0
KEEP_VALUES=[64,96,128,192]
MAP_VALUES=[0.5,0.3,0.1,0.0,-0.3]
MAX_LEN=128
MAX_NEW=8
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
CASES=[
 {'case_id':'color_box','type':'literal','context':'红色盒子里有三支铅笔和一本蓝色笔记本。','question':'盒子是什么颜色？','answer':'红色'},
 {'case_id':'count_pencil','type':'literal','context':'红色盒子里有三支铅笔和一本蓝色笔记本。','question':'盒子里有几支铅笔？','answer':'三支'},
 {'case_id':'negation','type':'negation','context':'桌子上没有橡皮，只有尺子、钢笔和白纸。','question':'桌子上有橡皮吗？只回答有或没有。','answer':'没有'},
 {'case_id':'order','type':'order','context':'小明先拿起钥匙，然后打开木门，最后走进房间。','question':'小明打开木门之前先拿起了什么？','answer':'钥匙'},
 {'case_id':'copy_code','type':'copy','context':'请记住代码 ZX-73，临时口令是 blue-river。','question':'代码是什么？请原样回答。','answer':'ZX-73'},
 {'case_id':'copy_pwd','type':'copy','context':'请记住代码 ZX-73，临时口令是 blue-river。','question':'临时口令是什么？请原样回答。','answer':'blue-river'},
 {'case_id':'class','type':'class','context':'苹果、香蕉和梨都是水果，老虎和熊猫都是动物。','question':'熊猫属于水果还是动物？','answer':'动物'},
 {'case_id':'en_color','type':'literal','context':'The green cup is beside the small black radio on the desk.','question':'What color is the cup? Answer with one word.','answer':'green'},
]

def mean(x): return float(sum(x)/len(x)) if x else 0.0

def save(rows,path):
    if not rows: return
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('[SAVE]',path)

def repeat_kv(x,n):
    b,h,s,d=x.shape
    if n==1: return x
    return x[:,:,None,:,:].expand(b,h,n,s,d).reshape(b,h*n,s,d)

def visible(mask,seq):
    if mask is not None: return mask[:seq,:seq] > torch.finfo(mask.dtype).min/2
    return torch.tril(torch.ones(seq,seq,dtype=torch.bool))

def row_mask(score,vis,map_n):
    out=torch.zeros_like(vis)
    for i in range(score.shape[0]):
        idx=torch.where(vis[i])[0]
        if idx.numel()==0: continue
        if idx.numel()==1: out[i,idx]=True; continue
        vals=score[i,idx]; out[i,idx]=vals>(vals.mean()+map_n*vals.std(unbiased=False))
    return out

class Collector:
    def __init__(self,model,info): self.model=model; self.info=info; self.orig={}; self.data={}
    def attach(self):
        info=self.info; data=self.data
        for li,layer in enumerate(self.model.model.layers):
            if li not in LAYERS: continue
            attn=layer.self_attn; self.orig[li]=attn.forward
            def make(attn_module,lidx,orig):
                def wrapped(*args,**kw):
                    hs=kw.get('hidden_states',args[0] if args else None); pe=kw.get('position_embeddings',args[1] if len(args)>1 else None); am=kw.get('attention_mask',args[2] if len(args)>2 else None)
                    d=info['head_dim']; nq=info['num_q_heads']; nkv=info['num_kv_heads']; shape=(*hs.shape[:-1],-1,d)
                    q=attn_module.q_norm(attn_module.q_proj(hs).view(shape)).transpose(1,2)
                    k=attn_module.k_norm(attn_module.k_proj(hs).view(shape)).transpose(1,2)
                    cos,sin=pe; q,k=apply_rotary_pos_emb(q,k,cos,sin); k=repeat_kv(k,nq//nkv)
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
    return attn.q_proj.weight.detach().cpu().T.float()[:,h*d:(h+1)*d].contiguous(), attn.k_proj.weight.detach().cpu().T.float()[:,kv*d:(kv+1)*d].contiguous()

def rank_orders():
    g={}
    with open(CONTRIB,encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            k=(int(r['layer']),int(r['head'])); g.setdefault(k,[]).append((int(r['rank_idx']),float(r['true_tail_recall_mean']),float(r['true_weight_mass']),float(r['true_top1_hit'])))
    return {k:[a for a,b,c,d in sorted(v,key=lambda x:(x[1],x[2],x[3]),reverse=True)] for k,v in g.items()}

def build_tables(model,info,keep):
    ro=rank_orders(); tables={}
    for l in LAYERS:
        for h in range(info['num_q_heads']):
            wq,wk=qkv_weight(model,l,h,info); u,s,vt=np.linalg.svd((wq@wk.T).numpy().astype('float64'),full_matrices=False); sel=ro[(l,h)][:keep]
            tables[(l,h)]={'u':torch.from_numpy(u[:,sel].copy()).float(),'s':torch.from_numpy(s[sel].copy()).float(),'v':torch.from_numpy(vt[sel,:].T.copy()).float()}
    return tables

def true_items(model,tokenizer,collector):
    bank=[]
    for i,t in enumerate(TEXTS):
        tok=tokenizer(t,return_tensors='pt',truncation=True,max_length=MAX_LEN); d=collector.run(tok)
        bank.append({'text_idx':i,'seq_len':int(tok['input_ids'].shape[1]),'layers':d})
    return bank

def metrics(cand,tail,order,weights,vis):
    rec=[]; top1=[]; top3=[]; top5=[]; wm=[]; cr=[]; ac=[]
    for i in range(cand.shape[0]):
        v=vis[i]; cc=int((cand[i]&v).sum()); ac.append(cc); cr.append(cc/max(1,int(v.sum())))
        tc=int(tail[i].sum())
        if tc>0: rec.append(float(((cand[i]&tail[i]).sum()/tc).item()))
        top1.append(int(bool(cand[i,order[i,0]]))); top3.append(int(bool(cand[i,order[i,:3]].any()))); top5.append(int(bool(cand[i,order[i,:5]].any())))
        wm.append(float(weights[i][cand[i]&v].sum().item()))
    return rec,top1,top3,top5,wm,cr,ac

def verify(bank,tables,map_n,keep):
    rows=[]
    for item in bank:
        for l in LAYERS:
            d=item['layers'][l]; x=d['hidden']
            for h in range(d['q'].shape[0]):
                sc=d['q'][h]@d['k'][h].T; vis=visible(d['mask'],sc.shape[0]); tail=row_mask(sc,vis,HIGH_N)
                masked=sc.masked_fill(~vis,float('-inf')); order=torch.argsort(masked,dim=-1,descending=True); weights=torch.softmax(masked,dim=-1).masked_fill(~vis,0.0)
                t=tables[(l,h)]; rs=((x@t['u'])*t['s'])@(x@t['v']).T; cand=row_mask(rs,vis,map_n)
                a,b,c,e,f,g,ac=metrics(cand,tail,order,weights,vis)
                rows.append({'keep':keep,'map_n':map_n,'text_idx':item['text_idx'],'layer':l,'head':h,'true_tail_recall':mean(a),'true_top1_hit':mean(b),'true_top3_hit':mean(c),'true_top5_hit':mean(e),'true_weight_mass':mean(f),'cand_ratio':mean(g),'avg_cand':mean(ac)})
    return rows

def sweep(model,tokenizer,info):
    col=Collector(model,info); col.attach(); bank=true_items(model,tokenizer,col); col.remove()
    all_rows=[]; summ=[]; best=None
    for keep in KEEP_VALUES:
        tables=build_tables(model,info,keep)
        for map_n in MAP_VALUES:
            rows=verify(bank,tables,map_n,keep); all_rows.extend(rows)
            s={'keep':keep,'map_n':map_n,'num_items':len(rows),'true_tail_recall':mean([r['true_tail_recall'] for r in rows]),'true_top1_hit':mean([r['true_top1_hit'] for r in rows]),'true_top3_hit':mean([r['true_top3_hit'] for r in rows]),'true_top5_hit':mean([r['true_top5_hit'] for r in rows]),'true_weight_mass':mean([r['true_weight_mass'] for r in rows]),'cand_ratio':mean([r['cand_ratio'] for r in rows]),'avg_cand':mean([r['avg_cand'] for r in rows])}
            summ.append(s); print('[SWEEP]',s)
            ok=s['true_tail_recall']>=0.95 and s['true_top3_hit']>=0.95 and s['true_top5_hit']>=0.98
            score=(1 if ok else 0, s['true_weight_mass'], s['true_top1_hit'], -s['avg_cand'])
            if best is None or score>best[0]: best=(score,s,tables)
    save(all_rows,SWEEP); save(summ,SWEEP_SUM)
    print('[BEST]',best[1]); return best[1],best[2]

class SparseHook:
    def __init__(self,model,tables,info,layers,map_n): self.model=model; self.tables=tables; self.info=info; self.layers=set(layers); self.map_n=map_n; self.orig={}
    def attach(self):
        info=self.info; tables=self.tables; layers=self.layers; map_n=self.map_n
        for li,layer in enumerate(self.model.model.layers):
            if li not in layers: continue
            attn=layer.self_attn; self.orig[li]=attn.forward
            def make(attn_module,lidx):
                def wrapped(hidden_states,position_embeddings,attention_mask,past_key_values=None,**kw):
                    b,seq,_=hidden_states.shape; dtype=hidden_states.dtype; dev=hidden_states.device; d=info['head_dim']; nq=info['num_q_heads']; nkv=info['num_kv_heads']; shape=(*hidden_states.shape[:-1],-1,d)
                    q=attn_module.q_norm(attn_module.q_proj(hidden_states).view(shape)).transpose(1,2); k=attn_module.k_norm(attn_module.k_proj(hidden_states).view(shape)).transpose(1,2); v=attn_module.v_proj(hidden_states).view(shape).transpose(1,2)
                    cos,sin=position_embeddings; q,k=apply_rotary_pos_emb(q,k,cos,sin); k=repeat_kv(k,nq//nkv); v=repeat_kv(v,nq//nkv); key_len=k.shape[-2]
                    scaling=getattr(attn_module,'scaling',d**-0.5); all_idx=torch.arange(key_len,device=dev); outs=[]
                    for h in range(nq):
                        t=tables[(lidx,h)]; u=t['u'].to(dev); sl=t['s'].to(dev); vv=t['v'].to(dev); rs=((hidden_states[0].float()@u)*sl)@(hidden_states[0].float()@vv).T
                        vis=torch.tril(torch.ones(seq,key_len,device=dev,dtype=torch.bool)) if attention_mask is None else attention_mask[0,0,:seq,:key_len]>torch.finfo(attention_mask.dtype).min/2
                        rm=row_mask(rs.cpu(),vis.cpu(),map_n).to(dev); oh=torch.zeros(seq,d,device=dev,dtype=torch.float32); qh=q[0,h]; kh=k[0,h]; vh=v[0,h]
                        for qi in range(seq):
                            idx=torch.where(rm[qi])[0]
                            if idx.numel()==0: idx=all_idx[vis[qi]]
                            score=(qh[qi].float()@kh[idx].float().T)*scaling
                            if attention_mask is not None: score=score+attention_mask[0,0,qi,idx].float()
                            oh[qi]=torch.softmax(score,dim=-1)@vh[idx].float()
                        outs.append(oh.to(dtype))
                    out=torch.stack(outs,0).unsqueeze(0).transpose(1,2).contiguous().view(b,seq,nq*d)
                    return attn_module.o_proj(out), None
                return wrapped
            attn.forward=make(attn,li)
    def remove(self):
        for li,fn in self.orig.items(): self.model.model.layers[li].self_attn.forward=fn
        self.orig.clear()

def prompt(c): return f"只回答答案，不要解释。\n文本：{c['context']}\n问题：{c['question']}\n答案："
def logit_metrics(logits):
    p=torch.softmax(logits.float(),dim=-1); top=torch.topk(p,2); ent=float(-(p*torch.log(p.clamp_min(1e-12))).sum().item())
    return float(top.values[0]),float(top.values[0]-top.values[1]),ent

def first_match(ans,gold):
    s=ans.strip().replace(' ','').lower(); g=gold.replace(' ','').lower()
    return int(s.startswith(g) or s[:max(1,len(g)+2)].find(g)>=0)

def run_qa(model,tokenizer,info,tables,best):
    cond={'full':[],'sparse_true_L0':[0],'sparse_true_L0_L1':[0,1],'sparse_true_L0_L3':[0,1,2,3]}; rows=[]
    for c in CASES:
        for name,layers in cond.items():
            text=prompt(c); tok=tokenizer(text,return_tensors='pt').to(model.device); plen=tok['input_ids'].shape[1]; hook=None
            if layers: hook=SparseHook(model,tables,info,layers,float(best['map_n'])); hook.attach()
            with torch.no_grad():
                pre=model(input_ids=tok['input_ids'],use_cache=False)
                ids=model.generate(**tok,max_new_tokens=MAX_NEW,do_sample=False,use_cache=False,pad_token_id=tokenizer.eos_token_id)
            if hook: hook.remove()
            ans=tokenizer.decode(ids[0,plen:],skip_special_tokens=True).strip(); prob,margin,ent=logit_metrics(pre.logits[0,-1]); norm=ans.replace(' ','').lower(); gold=c['answer'].replace(' ','').lower()
            row={'case_id':c['case_id'],'type':c['type'],'condition':name,'keep':best['keep'],'map_n':best['map_n'],'expected':c['answer'],'answer':ans,'contains_answer':int(gold in norm),'first_answer_match':first_match(ans,c['answer']),'generation_length':len(ids[0])-plen,'top1_prob':prob,'top1_margin':margin,'logit_entropy':ent}
            rows.append(row); print('[QA]',c['case_id'],name,'=>',ans,'contains',row['contains_answer'],'first',row['first_answer_match'])
    save(rows,QA_CSV); summ=[]
    for name in cond:
        rec=[r for r in rows if r['condition']==name]
        summ.append({'condition':name,'keep':best['keep'],'map_n':best['map_n'],'num_cases':len(rec),'contains_answer':mean([r['contains_answer'] for r in rec]),'first_answer_match':mean([r['first_answer_match'] for r in rec]),'generation_length':mean([r['generation_length'] for r in rec]),'top1_prob':mean([r['top1_prob'] for r in rec]),'top1_margin':mean([r['top1_margin'] for r in rec]),'logit_entropy':mean([r['logit_entropy'] for r in rec])})
    save(summ,QA_SUM)
    for s in summ: print('[QA_SUM]',s)
    return summ

def main():
    torch.set_grad_enabled(False)
    if not os.path.exists(CONTRIB): raise SystemExit('missing true_attn_rank_contrib.csv; run exp_true_attention_table.py first')
    model,tokenizer=load_model(); info=get_model_info(model)
    best,tables=sweep(model,tokenizer,info)
    run_qa(model,tokenizer,info,tables,best)

if __name__=='__main__': main()
