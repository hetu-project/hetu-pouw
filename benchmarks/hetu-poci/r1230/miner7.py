"""矿工的显卡进程 (B 路线): 真实推理 / 真实挖矿 / 按位重放。一行一个 JSON。用法: miner.py step7/win.py 权重链接来源(step8/data7) 题库.json"""
import sys,os,json,hashlib,time
SEED=int(os.environ['SEED'])
WIN,SRC,QF=[os.path.abspath(p) for p in sys.argv[1:4]];QA=json.load(open(QF));src=open(WIN).read()
sys.argv=['win','/tmp/hetu-win-unused','/dev/null'];exec(src[:src.index("z=np.fromfile(REC")])      # 载入模型 / Pearl 内核 / 一批用来挖矿的真实推理 (第 L 层 Gate)
for l in range(32):
    for j,k in ((6,'g'),(7,'u')):M.blocks[l][j]=(w7[l,k][0],w7[l,k][1].view(-1,1))
N,P,B=2048,1984,4
inv=1./(500000.**(t.arange(0,128,2,dtype=t.float32)/128));bl=((8192*inv/(2*E.math.pi)-1.)/3.).clamp_(0.,1.);ph=(t.arange(N+64)[:,None]*(inv*(bl+(1-bl)/8.))).cuda()[:,None,:];old=M.cs;M.cs=(ph.cos(),ph.sin());assert all(t.equal(a[:512],b[:512]) for a,b in zip(old,M.cs))
enc=lambda s:tok.encode(s,add_special_tokens=False).ids;raw8=lambda x:x.contiguous().view(t.uint8 if x.dtype in (t.float8_e4m3fn,t.int8) else t.uint16).cpu().numpy()
hd=enc('<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n');tl=enc('\n\nSolve the last problem step by step.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')
def imm(a,b):n=len(a);return t._int_mm(a if n>=32 else t.cat((a,a.new_zeros(32-n,a.shape[1]))),b)[:n]
def run(pre,base,mode,rec):
    """一批 4 条: 448 词输入 (含 16 个前缀词) + 逐字生成 64 词。mode=half: Down 只算一半输入。rec=要导出中间结果的序号"""
    ids=t.tensor([hd[:1]+pre[b]+hd[1:]+enc('\n\n'.join(r['question'] for r in (QA*2)[(40*(base+b)+SEED*173)%len(QA):][:130]))[:P-len(hd)-len(tl)-16]+tl for b in range(B)],device='cuda');assert ids.shape==(B,P)
    KV=t.empty((32,2,B,N,8,128),dtype=t.bfloat16,device='cuda');rows={b:[[] for _ in range(32)] for b in rec};rots={b:[[] for _ in range(32)] for b in rec};zs={b:[[] for _ in range(32)] for b in rec};lg=[];dg=hashlib.sha256()
    def step(x,s):
        n=x.shape[1];e=s+n;cs=(M.cs[0][s:e],M.cs[1][s:e])
        for l in range(32):
            nw,qw,kw,vw,ow,pw,gw,uw,dw=M.blocks[l];a=E.quant(E.rms(x,nw));q,k,v=E.mm(a,qw),E.mm(a,kw),E.mm(a,vw)
            qr,kr=E.rotate(q.view(B,n,32,128),cs),E.rotate(k.view(B,n,8,128),cs);KV[l,0,:,s:e]=kr;KV[l,1,:,s:e]=v.view(B,n,8,128)
            y=E.attn(qr,KV[l,0,:,:e],KV[l,1,:,:e]).reshape(-1,H);o=E.mm(E.quant(y),ow);mid=x+o.view(B,n,H)
            z=ops.q7(E.rms(mid,pw).reshape(-1,H));z=(z[0],z[1].view(-1,1));g,u=[(imm(z[0],w[0].T).float()*(z[1]*w[1].view(1,-1))).to(t.bfloat16) for w in (gw,uw)]
            p=E.nn.functional.silu(g)*u
            if mode=='half':S=p.float().square().sum(0).topk(7168)[1];d=E.mm(E.quant(p[:,S].contiguous()),(dw[0].view(t.uint8)[:,S].view(dw[0].dtype),dw[1]))
            else:d=E.mm(E.quant(p),dw)
            x=mid+d.view(B,n,H)
            for b in rec:
                c=slice(b*n,b*n+n);rows[b][l].append(np.concatenate([raw8(i.reshape(B,n,-1)[b]) for i in (x,mid,g,u,d,o,y,q,k,v)],1));rots[b][l].append(np.concatenate([raw8(qr[b].reshape(n,-1)),raw8(kr[b].reshape(n,-1))],1))
                zs[b][l].append(np.concatenate([raw8(z[0][c]),z[1][c].float().cpu().numpy().view('u1')],1))
        dg.update(raw8(x).tobytes());return x
    x=step(M.embed[ids],0)
    for s in range(P,N+1):
        c=E.rms(x[:,-1],M.last)@M.head.T;dg.update(raw8(c).tobytes())
        if rec:lg.append(raw8(c))
        ids=t.cat((ids,c.argmax(-1,keepdim=True)),1)
        if s<N:x=step(M.embed[ids[:,-1:]],s)
    return ids,rows,rots,zs,lg,dg.hexdigest()
def seqdir(d,ids):
    os.makedirs(d,exist_ok=True)
    for f in os.listdir(SRC):
        if f not in('trace.bin','rot.bin','z7.bin','embed.bin','ids.bin','logits.bin','calib.gen.json','rope.bin') and not os.path.lexists(f'{d}/{f}'):os.symlink(os.path.realpath(f'{SRC}/{f}'),f'{d}/{f}')
    ids.cpu().numpy().astype('<u4').tofile(d+'/ids.bin')
    t.cat((M.cs[0][:N,0],M.cs[1][:N,0]),1).float().cpu().numpy().tofile(d+'/rope.bin')
def infer(j):
    c=time.perf_counter();ids,*_,dg=run(j['pre'],j['base'],j.get('mode',''),[]);t.cuda.synchronize();ms=(time.perf_counter()-c)*1e3
    for b in range(B):seqdir(f"{j['dir']}/{b}",ids[b])
    return dict(digest=dg,infer_ms=ms,text=[tok.decode(i[P:].tolist())[:80] for i in ids])
def replay(j):
    ids,rows,rots,zs,lg,dg=run(j['pre'],j['base'],j.get('mode',''),j['rec'])
    for b in j['rec']:
        d=f"{j['dir']}/{b}"
        for n,q in (('trace',rows[b]),('rot',rots[b]),('z7',zs[b])):
            with open(f'{d}/{n}.bin','wb') as f:[np.concatenate(r).tofile(f) for r in q]
        raw8(M.embed[ids[b,:N]]).tofile(d+'/embed.bin');np.concatenate([i[b] for i in lg]).tofile(d+'/logits.bin')
    return dict(digest=dg)
def mine(j):
    """换时间戳直到中奖; 区块头绑定上一个随机数和 VRF 证明"""
    for i in range(3000):
        h=pm.IncompleteBlockHeader(version=1,prev_block=bytes.fromhex(j['prev']),merkle_root=bytes.fromhex(j['root']),timestamp=j['ts']+i,nbits=nbits);mgr._mining_job=dataclasses.replace(job,incomplete_header_bytes=bytes(h.to_bytes()),target=TR);draw(A,S)
        if hit:p,ok,_=proof(A,h);return dict(header=bytes(h.to_bytes()).hex(),ticket=p.to_base64(),draws=i+1,nbits=nbits)
    raise RuntimeError('没有中奖')
print('@@'+json.dumps(dict(ready=True)),flush=True)
for s in sys.stdin:
    c=time.perf_counter()
    try:j=json.loads(s);r=globals()[j['op']](j) if j['op'] in('infer','replay','mine') else dict(err='op')
    except Exception as e:r=dict(err=repr(e)[:300])
    r['ms']=round((time.perf_counter()-c)*1e3);print('@@'+json.dumps(r,ensure_ascii=False),flush=True)
