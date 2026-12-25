"""同一套前向代码比较不同权重精度的答题质量。用法: eval.py ARM TASK OUT [LIMIT] [SHARD/NSHARD]
ARM: pow (Pearl FP8 挖矿流水线跑 Gate/Up/Down, 其余原生 FP8) | bf16 | fp8 (全部逐行 FP8) | w7all (Gate/Up/Down 7 位) | w7gu (仅 Gate/Up 7 位) | pearl (官方 8B 权重)
W7 用 z*(sa*sb) 公式, 已证与带 PoW 的 R37 内核逐位相同。"""
import sys,os,json,re,time,math
ARM,TASK,OUT=sys.argv[1:4];LIM=int(sys.argv[4]) if len(sys.argv)>4 else 0;SH,NS=map(int,(sys.argv[5] if len(sys.argv)>5 else '0/1').split('/'))
import torch as t
from pathlib import Path
from safetensors import safe_open
from tokenizers import Tokenizer
D=Path('/workspace/hetu-poci/data');BASE=Path('/tmp/hetu-segments.TPAZa9Tz/weights')
if ARM=='pow':import pp;MINE=pp.Mine()
t.set_grad_enabled(False);bf=t.bfloat16;fp8=t.float8_e4m3fn;L,H,R,K,DH=32,4096,32,8,128
tok=Tokenizer.from_file(str(BASE/'tokenizer.json'))
W={}
for p in sorted((D/'pearl8b' if ARM=='pearl' else BASE).glob('*.safetensors')):
    with safe_open(p,framework='pt',device='cuda') as f:
        for k in f.keys():W[k]=f.get_tensor(k)
def rowq(u,m,ty):
    if ty=='fp8':
        s=u.abs().amax(-1,keepdim=True).float().clamp_min(1e-12)/448;return (u.float()/s).clamp(-448,448).to(fp8),s
    s=u.abs().amax(-1,keepdim=True).float().clamp_min(1e-12)/63;return (u.float()/s).round().clamp(-63,63).to(t.int8),s
class Lin:
    def __init__(s,l,n):
        k=f'model.layers.{l}.'+('self_attn' if n in 'qkvo' else 'mlp')+'.'+dict(q='q_proj',k='k_proj',v='v_proj',o='o_proj',g='gate_proj',u='up_proj',d='down_proj')[n]
        w=W.pop(k+'.weight');s.sm=None
        if ARM=='pearl':
            sc=W.pop(k+'.weight_scale').float();sm=W.pop(k+'.smooth_quant_scale',None)
            if w.dtype==t.int8:s.kind,s.w,s.s=('w7',w,sc.view(-1,1));s.sm=sm;assert int(w.abs().max())<=64
            else:
                assert w.dtype==fp8 and sc.shape==(w.shape[0]//128,w.shape[1]//128),(k,sc.shape,w.shape)
                s.kind='block';s.w=w.float()*sc.repeat_interleave(128,0).repeat_interleave(128,1)   # float32 参考实现
        else:
            s.kind='bf16' if ARM=='bf16' else 'w7' if (ARM=='w7all' and n in 'gud') or (ARM=='w7gu' and n in 'gu') else 'fp8'
            s.w,s.s=(w,None) if s.kind=='bf16' else rowq(w,None,s.kind)
    def __call__(s,x):
        sh=x.shape;x=x.reshape(-1,sh[-1])
        if s.kind=='bf16':y=x@s.w.T
        elif s.kind=='fp8':
            a,c=rowq(x,None,'fp8');y=t._scaled_mm(a,s.w.T,scale_a=c,scale_b=s.s.T,out_dtype=bf,use_fast_accum=False)
        elif s.kind=='w7':
            if s.sm is not None:x=x.float()*s.sm.float()
            a,c=rowq(x,None,'w7');n=len(a);a=t.nn.functional.pad(a,(0,0,0,max(0,32-n)))
            y=(t._int_mm(a,s.w.T)[:n].float()*(c*s.s.T)).to(bf)
        else:
            g=x.float().view(len(x),-1,128);a,c=rowq(g,None,'fp8');y=((a.float()*c).view(len(x),-1)@s.w.T).to(bf)
        return y.view(*sh[:-1],-1)
# GSM8K 批量评测用左侧补位, 每个补位 token 都像首 token 一样是尖峰行, 故兜底行数放开到整批 (补位行不参与注意力, 真实服务没有补位)
OV=t.zeros((),dtype=t.long,device='cuda');NT=0
class PowMLP:
    def __init__(s,l):
        w=lambda n:W.pop(f'model.layers.{l}.mlp.{n}_proj.weight');g=t.cat((w('gate'),w('up')));d=w('down');s.gu,s.d=pp.ctx_of(g),pp.ctx_of(d);s.nat={len(g):rowq(g,None,'fp8'),len(d):rowq(d,None,'fp8')};s.p={}
    def run(s,ctx,x,m):
        k=(ctx.n,m)
        if k not in s.p:s.p[k]=MINE.pipe(ctx,m)
        w,u=s.nat[ctx.n]
        def nat(r):a,c=rowq(r,None,'fp8');return t._scaled_mm(a,w.T,scale_a=c,scale_b=u.T,out_dtype=bf,use_fast_accum=False)
        y=pp.guarded(s.p[k],x,nat,256 if TASK=='mmlu' else m);global OV,NT;OV=max(OV,pp.over.pop());NT+=m;return y
    def __call__(s,z):
        sh=z.shape;x=z.reshape(-1,sh[-1]);out=[]
        for b in x.split(16384):
            n=len(b);m=next(q for q in (256,512,1024,2048,4096,8192,16384) if q>=n);b=t.cat([b]*(-(-m//n)))[:m].contiguous()
            y=s.run(s.gu,b,m);y=(t.nn.functional.silu(y[:,:14336])*y[:,14336:]).contiguous();out.append(s.run(s.d,y,m)[:n].clone())
        return t.cat(out).view(sh)
layers=[dict({n:Lin(l,n) for n in ('qkvo' if ARM=='pow' else 'qkvogud')}|({'m':PowMLP(l)} if ARM=='pow' else {}),n1=W.pop(f'model.layers.{l}.input_layernorm.weight'),n2=W.pop(f'model.layers.{l}.post_attention_layernorm.weight')) for l in range(L)]
emb,last=W['model.embed_tokens.weight'].to(bf),W['model.norm.weight'].to(bf);head=W.get('lm_head.weight',emb).to(bf)
inv=1/(500000.**(t.arange(0,DH,2).float()/DH));bl=((8192*inv/(2*math.pi)-1)/3).clamp(0,1);ph=(t.arange(4096)[:,None]*inv*(bl+(1-bl)/8)).cuda();COS,SIN=ph.cos(),ph.sin()
rms=lambda x,w:t.nn.functional.rms_norm(x,(H,),w.to(x.dtype),eps=1e-5)
def rot(x,pos):
    c,s=COS[pos][:,None],SIN[pos][:,None];a,b=x.float().chunk(2,-1);return t.cat((a*c-b*s,b*c+a*s),-1).to(bf)
def forward(ids,pos,kv=None,start=0,mask=None):
    b,n=ids.shape;x=emb[ids]
    for l,y in enumerate(layers):
        z=rms(x,y['n1']);q=rot(y['q'](z).view(b,n,R,DH).transpose(1,2),pos);k=rot(y['k'](z).view(b,n,K,DH).transpose(1,2),pos);v=y['v'](z).view(b,n,K,DH).transpose(1,2)
        if kv is not None:
            kv[l,0,:,:,start:start+n]=k;kv[l,1,:,:,start:start+n]=v;k,v=kv[l,0,:,:,:start+n],kv[l,1,:,:,:start+n]
        a=t.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(4,1),v.repeat_interleave(4,1),attn_mask=mask,is_causal=mask is None)
        x=x+y['o'](a.transpose(1,2).reshape(b,n,H));z=rms(x,y['n2']);x=x+(y['m'](z) if ARM=='pow' else y['d'](t.nn.functional.silu(y['g'](z))*y['u'](z)))
    return x
enc=lambda s:tok.encode(s,add_special_tokens=False).ids
rows=json.load(open(D/(TASK+'.json')));idx=list(range(len(rows)))
if LIM:idx=idx[::max(1,len(idx)//LIM)][:LIM]
idx=idx[SH::NS];res={};T0=time.time()
if TASK=='mmlu':                                        # 标准 5-shot, 比较 ABCD 的 logit
    dev=json.load(open(D/'mmlu_dev.json'));fmt=lambda r:r['question'].strip()+''.join(f'\n{c}. {x}' for c,x in zip('ABCD',r['choices']))+'\nAnswer:'
    shots={};opt=[enc(' '+c)[0] for c in 'ABCD']
    for r in dev:shots.setdefault(r['subject'],[]).append(r)
    def prompt(r):
        h=f"The following are multiple choice questions (with answers) about {r['subject'].replace('_',' ')}.\n\n"
        ex=[fmt(e)+' '+'ABCD'[e['answer']]+'\n\n' for e in shots[r['subject']][:5]]
        for n in range(5,-1,-1):
            z=[128000]+enc(h+''.join(ex[:n])+fmt(r))
            if len(z)<=3000:return z
    qs=sorted(((i,prompt(rows[i])) for i in idx),key=lambda a:len(a[1]))
    while qs:
        m=max(1,min(64,60000//len(qs[-1][1])));b,qs=qs[-m:],qs[:-m];n=max(len(z) for _,z in b)
        x=t.tensor([z+[128001]*(n-len(z)) for _,z in b],device='cuda');h=forward(x,t.arange(n,device='cuda')[None].expand(len(b),n))
        e=h[t.arange(len(b)),t.tensor([len(z)-1 for _,z in b],device='cuda')];s=(rms(e,last)@head.T)[:,opt].float().argmax(-1).tolist()
        for (i,_),a in zip(b,s):res[i]=int(a==rows[i]['answer'])
else:                                                   # GSM8K 0-shot 思维链, 贪心, 最多 512 token
    def prompt(r):
        u=r['question'].strip()+"\nSolve step by step. End with a line in the form '#### <number>'."
        return [128000,128006]+enc('user')+[128007]+enc('\n\n'+u)+[128009,128006]+enc('assistant')+[128007]+enc('\n\n')
    qs=sorted(((i,prompt(rows[i])) for i in idx),key=lambda a:len(a[1]));num=lambda s:float(s.replace(',','').rstrip('.'));cut=0;samples=[]
    G=512
    while qs:
        b,qs=qs[-96:],qs[:-96];n=max(len(z) for _,z in b);B=len(b);pad=t.tensor([n-len(z) for _,z in b],device='cuda')
        x=t.tensor([[128001]*(n-len(z))+z for _,z in b],device='cuda');kv=t.zeros(L,2,B,K,n+G,DH,device='cuda',dtype=bf)
        ok=t.arange(n+G,device='cuda')[None]>=pad[:,None];m=ok[:,None,None,:n]&t.ones(n,n,dtype=t.bool,device='cuda').tril()|t.eye(n,dtype=t.bool,device='cuda')
        h=forward(x,(t.arange(n,device='cuda')[None]-pad[:,None]).clamp_min(0),kv,0,m)[:,-1];out=[];done=t.zeros(B,dtype=t.bool,device='cuda')
        for g in range(G):
            y=(rms(h,last)@head.T).argmax(-1);y=t.where(done,128009,y);out.append(y);done|=(y==128009)|(y==128001)
            if g==G-1 or (g%16==15 and done.all()):break
            h=forward(y[:,None],(n+g-pad)[:,None],kv,n+g,ok[:,None,None,:n+g+1])[:,-1]
        cut+=int((~done).sum())
        for (i,_),z in zip(b,t.stack(out,1).tolist()):
            s=tok.decode(z,skip_special_tokens=True);f=re.findall(r'####\s*\$?\s*(-?[\d,]*\.?\d+)',s) or re.findall(r'-?\d[\d,]*\.?\d*',s)
            try:res[i]=int(abs(num(f[-1])-num(rows[i]['answer'].split('####')[-1].strip()))<1e-6)
            except Exception:res[i]=0
            if len(samples)<2:samples.append(s[-300:])
        del kv
info=dict(max_spike_rows=int(OV) if ARM=='pow' else 0,arm=ARM,task=TASK,n=len(res),acc=sum(res.values())/len(res),seconds=time.time()-T0)
if TASK!='mmlu':info.update(truncated=cut,samples=samples)
json.dump(dict(info,res=res),open(OUT,'w'));print(json.dumps(info),flush=True)
