from transformers import AutoTokenizer
from collections import Counter
import json,task,os
from pathlib import Path
for model in 'qd':
    t=AutoTokenizer.from_pretrained('models/'+model,local_files_only=True)
    seen=set()
    for tag,off,slots,batch in [('Z1',0,1,32),('S1',100,1,32),('S4',500,4,32),('Z2',5100,1,64)]:
        rows=[tuple(ids) for i in range(slots) for j in range(2) for ids in task.make(t,batch,512,off+i*113+j)[0]]
        print(tag,model,'supplied',len(rows),'unique',len(set(rows)),'seen_earlier',len(set(rows)&seen))
        seen|=set(rows)
