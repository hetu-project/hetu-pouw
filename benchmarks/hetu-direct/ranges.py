from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fetch import URL
import hashlib,subprocess,json
name='model-00001-of-00004.safetensors'
def part(i):
    end=min(i+67108864,4976698672)-1
    p=Path('chunk'+str(i))
    if not p.exists() or p.stat().st_size!=end-i+1:
        subprocess.run(['curl','-fsSL','--range',f'{i}-{end}','--max-time','180','--retry','2',URL+name,'-o',str(p)],check=True)
    assert p.stat().st_size==end-i+1
    return p
h=hashlib.sha256()
with ThreadPoolExecutor(8) as pool,open('checked','wb') as f:
    for p in pool.map(part,range(0,4976698672,67108864)):
        b=p.read_bytes()
        h.update(b)
        f.write(b)
        p.unlink()
assert h.hexdigest()==json.load(open('weights.json'))[name]
Path('checked').rename('shard.safetensors')
