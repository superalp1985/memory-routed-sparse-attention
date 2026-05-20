import csv, os, sys, math
import torch
import torch.nn.functional as F

ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..'))
sys.path.insert(0,ROOT)
from utils import load_model, get_model_info
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

OUT=os.path.join(os.path.dirname(__file__),'experiment_results')
TABLE=os.path.join(OUT,'shallow_tables_rank64.pt')
QA_CSV=os.path.join(OUT,'shallow_qa_compare.csv')
SUM_CSV=os.path.join(OUT,'shallow_qa_summary.csv')
MAP_N=0.5
MAX_NEW=12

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
CONDITIONS={'full':[],'sparse_L0':[0],'sparse_L0_L1':[0,1],'sparse_L0_L3':[0,1,2,3]}

def mean(x): return sum(x)/len(x) if x else 0.0

def save(rows,path):
    if not rows: return
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('[SAVE]',path)

def repeat_kv(x,n):
    b,h,s,d=x.shape
    if n==1: return x
    return x[:,:,None,:,:].expand(b,h,n,s,d).reshape(b,h*n,s,d)

class SparseHook:
    def __init__(self,model,tables,info,layers):
        self.model=model; self.tables=tables; self.info=info; self.layers=set(layers); self.orig={}
    def attach(self):
        info=self.info; tables=self.tables; layers=self.layers
        for li,layer in enumerate(self.model.model.layers):
            if li not in layers: continue
            attn=layer.self_attn; self.orig[li]=attn.forward
            def make(attn_module,lidx):
                def wrapped(hidden_states,position_embeddings,attention_mask,past_key_values=None,**kw):
                    b,seq,_=hidden_states.shape
                    if b!=1: raise ValueError('batch_size must be 1')
                    dtype=hidden_states.dtype; dev=hidden_states.device; d=info['head_dim']; nq=info['num_q_heads']; nkv=info['num_kv_heads']
                    shape=(*hidden_states.shape[:-1],-1,d)
                    q=attn_module.q_norm(attn_module.q_proj(hidden_states).view(shape)).transpose(1,2)
                    k=attn_module.k_norm(attn_module.k_proj(hidden_states).view(shape)).transpose(1,2)
                    v=attn_module.v_proj(hidden_states).view(shape).transpose(1,2)
                    cos,sin=position_embeddings; q,k=apply_rotary_pos_emb(q,k,cos,sin)
                    if past_key_values is not None: k,v=past_key_values.update(k,v,lidx)
                    k=repeat_kv(k,nq//nkv); v=repeat_kv(v,nq//nkv); key_len=k.shape[-2]
                    scaling=getattr(attn_module,'scaling',d**-0.5); all_idx=torch.arange(key_len,device=dev); outs=[]
                    for h in range(nq):
                        t=tables[(lidx,h)]; u=t['u'].to(dev); s_low=t['s'].to(dev); vv=t['v'].to(dev)
                        ql=hidden_states[0].float()@u; kl=hidden_states[0].float()@vv; rs=(ql*s_low)@kl.T
                        rm=rs>(rs.mean(-1,keepdim=True)+MAP_N*rs.std(-1,keepdim=True))
                        oh=torch.zeros(seq,d,device=dev,dtype=torch.float32)
                        qh=q[0,h]; kh=k[0,h]; vh=v[0,h]
                        for qi in range(seq):
                            idx=torch.where(rm[qi,:key_len])[0]
                            if attention_mask is not None:
                                if idx.numel()>0:
                                    mv=attention_mask[0,0,qi,idx]; idx=idx[mv>torch.finfo(mv.dtype).min/2]
                                if idx.numel()==0:
                                    mv=attention_mask[0,0,qi,:key_len]; idx=all_idx[mv>torch.finfo(mv.dtype).min/2]
                            else:
                                idx=idx[idx<=qi]
                                if idx.numel()==0: idx=all_idx[all_idx<=qi]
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

def prompt(c):
    return f"只回答答案，不要解释。\n文本：{c['context']}\n问题：{c['question']}\n答案："

def metrics(logits):
    p=torch.softmax(logits.float(),dim=-1); top=torch.topk(p,2)
    ent=float(-(p*torch.log(p.clamp_min(1e-12))).sum().item())
    return float(top.values[0].item()), float((top.values[0]-top.values[1]).item()), ent

def run_one(model,tokenizer,tables,info,c,layers):
    text=prompt(c); tok=tokenizer(text,return_tensors='pt').to(model.device); plen=tok['input_ids'].shape[1]
    hook=None
    if layers:
        hook=SparseHook(model,tables,info,layers); hook.attach()
    with torch.no_grad():
        pre=model(input_ids=tok['input_ids'],use_cache=False)
        ids=model.generate(**tok,max_new_tokens=MAX_NEW,do_sample=False,use_cache=False,pad_token_id=tokenizer.eos_token_id)
    if hook: hook.remove()
    ans=tokenizer.decode(ids[0,plen:],skip_special_tokens=True).strip()
    prob,margin,ent=metrics(pre.logits[0,-1])
    norm=ans.replace(' ','').lower(); gold=c['answer'].replace(' ','').lower()
    return ans, int(norm==gold), int(gold in norm), len(ids[0])-plen, prob, margin, ent

def main():
    torch.set_grad_enabled(False)
    if not os.path.exists(TABLE): raise SystemExit('missing table: run exp_shallow_table.py first')
    model,tokenizer=load_model(); info=get_model_info(model); tables=torch.load(TABLE,map_location='cpu')
    rows=[]
    for c in CASES:
        for name,layers in CONDITIONS.items():
            ans,em,ca,gl,prob,margin,ent=run_one(model,tokenizer,tables,info,c,layers)
            row={'case_id':c['case_id'],'type':c['type'],'condition':name,'expected':c['answer'],'answer':ans,'exact_match':em,'contains_answer':ca,'generation_length':gl,'top1_prob':prob,'top1_margin':margin,'logit_entropy':ent}
            rows.append(row); print('[QA]',c['case_id'],name,'=>',ans,'em',em,'contains',ca,'entropy',round(ent,3))
    save(rows,QA_CSV)
    summ=[]
    for name in CONDITIONS:
        rec=[r for r in rows if r['condition']==name]
        summ.append({'condition':name,'num_cases':len(rec),'exact_match':mean([r['exact_match'] for r in rec]),'contains_answer':mean([r['contains_answer'] for r in rec]),'generation_length':mean([r['generation_length'] for r in rec]),'top1_prob':mean([r['top1_prob'] for r in rec]),'top1_margin':mean([r['top1_margin'] for r in rec]),'logit_entropy':mean([r['logit_entropy'] for r in rec])})
    save(summ,SUM_CSV)
    for r in summ: print('[SUMMARY]',r)

if __name__=='__main__': main()
