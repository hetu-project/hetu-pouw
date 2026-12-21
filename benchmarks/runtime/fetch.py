from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import subprocess,time
URL='https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct/resolve/a2856192dd7c25b842431f39c179a6c2c2f627d1/'
def get(kv):
    name,h=kv
    p=Path('weights')/name
    if not p.exists():
        q=p.with_suffix('.part')
        subprocess.run(['curl','-q','-fsSL','--proto','=https','--proto-redir','=https','--max-time','840','--retry','3','--max-filesize','5500000000',URL+name,'-o',q],check=True)
        q.rename(p)
    dig=sha256()
    with p.open('rb') as f:
        while x:=f.read(8<<20):dig.update(x)
    assert h==dig.hexdigest(),name
    print(name,p.stat().st_size,h,flush=True)
if __name__=='__main__':
    import json
    Path('weights').mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:list(pool.map(get,json.load(open('weights.json')).items()))
