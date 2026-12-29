"""按原 1,536 条 Go API 查询题的模板重新生成一组公开任务 (原输入文件未公开、已找不到)。数据: Go 1.26.10 自带 api/go1*.txt。固定种子, 每条正好 2,000 词。"""
import re,json,random,glob,os,sys,hashlib,numpy as np
from tokenizers import Tokenizer
S='/tmp/hetu-segments.TPAZa9Tz/';t=Tokenizer.from_file(S+'weights/tokenizer.json');enc=lambda s:t.encode(s,add_special_tokens=False).ids
old=json.load(open(S+'cases.json'))[0]['inputs'][0];txt=t.decode(old,skip_special_tokens=False)
head=txt[:txt.index('ID | Import path')]+'ID | Import path | Release | Declaration and platform\n'
rows=[]
for f in sorted(glob.glob(S+'go/api/go1*.txt')):
    rel=os.path.basename(f)[:-4]
    for l in open(f):
        m=re.match(r'pkg ([\w/.]+)(?:,)? (.+)$',l.strip())
        if m and m[1]!='syscall':rows.append((m[1],rel,m[2]))          # 原 50 条样例里没有 syscall
rows=sorted(set(rows));print(len(rows),'行接口',rows[0],rows[len(rows)//2])
from collections import Counter
def pk(q):return [l.split(' | ')[1] for l in q.split('\n') if re.match(r'\d{4} \| ',l)]
O=[t.decode(i,skip_special_tokens=False) for c in json.load(open(S+'cases.json')) for i in c['inputs']]
oc=Counter(p for q in O for p in pk(q));N=sum(oc.values());print('原题包分布',[(k,round(v/N,3)) for k,v in oc.most_common(8)],'syscall',oc['syscall'],'每题行数',N/len(O))
g=lambda q:[dict((l.split(' | ')[0],l.split(' | ')[1]) for l in q.split('\n') if re.match(r'\d{4} \| ',l))[x] for x in re.search(r'For IDs (\d+) and (\d+)',q).groups()]
print('原题答案两项相同比例',sum(a==b for a,b in map(g,O))/len(O))
rows=[r for r in rows if r[0] in oc];print('只留原样例出现过的',len(oc),'个包, 行数',len(rows))
R=random.Random(20261229);H=enc(head);X=[];Y=[]
while len(X)<1536:
    ids=R.sample(range(10000),200);pick=R.sample(rows,200);L=[enc('%04d | %s | %s | %s\n'%(i,*r)) for i,r in zip(ids,pick)]
    a,b=None,None;tail=lambda x,y:enc(f'For IDs {x:04d} and {y:04d}, in that order, extract the exact two values in the Import path column. Return only a JSON array of those two strings. Never add a code block or any other text.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')
    n=len(tail(ids[0],ids[1]));left=2000-len(H)-n;use=[]
    for j in range(200):
        if len(L[j])<=left-60:use.append(j);left-=len(L[j])
        else:break
    rest=[(j,k) for j in range(len(use),200) for k in range(j+1,200) if len(L[j])+len(L[k])==left]
    if not rest:continue
    use+=list(rest[0]);R.shuffle(use);x,y=R.sample(use,2)
    if pick[x][0]==pick[y][0]:continue                              # 原题两项都不相同
    q=H+[z for j in use for z in L[j]]+tail(ids[x],ids[y])
    if len(q)!=2000 or enc(t.decode(q,skip_special_tokens=False))!=q:continue
    X.append(q);Y.append([pick[x][0],pick[y][0]])
np.array(X,'<u4').tofile('prompts.u32');json.dump(Y,open('expected.json','w'))
print(hashlib.sha256(open('prompts.u32','rb').read()).hexdigest(),hashlib.sha256(open('expected.json','rb').read()).hexdigest());print(t.decode(X[0],skip_special_tokens=False)[-600:],Y[0])

nc=Counter(p for q in X[:300] for p in pk(t.decode(q,skip_special_tokens=False)));n=sum(nc.values());print('新题包分布',[(k,round(v/n,3)) for k,v in nc.most_common(8)],'每题行数',n/300,'两项相同',sum(a==b for a,b in Y)/len(Y))
