"""Create a private instrumented copy. Leave the archived engine intact."""
from pathlib import Path
src=Path('engine.py').read_text()
line='            y=attn(q,a,u)'
if src.count(line)!=1:
    raise ValueError('engine changed')
Path('observed.py').write_text(src.replace(line,
    '            if observer is not None: observer(l,offset,start,end,k,v,a,u)\n'+line)+'\nobserver=None\n')
