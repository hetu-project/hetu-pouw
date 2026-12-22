"""Deterministic, no-padding business prompts. The last supplied question determines the gold choice."""
import csv,json
from pathlib import Path
F=Path(__file__).resolve().parent
def make(tokenizer,batch,length,seq=0):
    text=[json.loads(a) for a in (F/'prompts.jsonl').read_text().splitlines()]
    with (F/'labels.csv').open() as handle: gold={a['id']:a['target'] for a in csv.DictReader(handle)}
    assert len(text)==len(gold)==32
    def encode(t):return tokenizer.encode(t,add_special_tokens=False)
    staff=[encode(r['text']) for r in text]
    br=encode('\n\n------\n\n')
    examples=[a+encode(' '+gold[t['id']])+br for a,t in zip(staff,text)]
    rows=[];refs=[];names=[]
    for n in range(batch):
        i=(n*5+seq*13)%32
        tail=staff[i]
        if len(tail)>length:raise ValueError((length,len(tail)))
        lead=[]
        for j in range(1,30):
            h=(i+1+((j*3+seq*7+n//32*11)%31))%32
            lead=examples[h]+lead
            if len(lead)+len(tail)>=length:break
        inp=(lead+tail)[-length:];assert len(inp)==length
        rows.append(inp);refs.append(gold[text[i]['id']]);names.append(text[i]['id'])
    assert len(set(map(tuple,rows)))==batch
    return rows,refs,names
def opts(tok):
    labels=[tok.encode(s,add_special_tokens=False) for s in 'ABCD']
    assert all(len(t)==1 for t in labels)
    return [t[0] for t in labels]
