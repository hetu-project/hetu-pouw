"""Count distinct final token sequences; do not write any model data."""
import task
from transformers import AutoTokenizer
for a in 'qd':
    tok=AutoTokenizer.from_pretrained('models/'+a,local_files_only=True)
    seen=set()
    for name,offset,batch,world in [('Z',7321,96,1),('B',6048,96,1),('L',14909,96,4),('Y',11883,32,2)]:
        rows=[tuple(t)for rank in range(world) for t in task.make(tok,batch,512,offset+rank*113)[0]]
        print(a,name,len(rows),len(set(rows)),len(set(rows)&seen))
        seen.update(rows)
