from v4env import pm
def compact(x):
    e=(x.bit_length()+7)//8;m=x>>(8*(e-3))
    if m&0x800000:m>>=8;e+=1
    return e<<24|m
par=pm.BlockHeader(pm.IncompleteBlockHeader(version=1,prev_block=b'\x11'*32,merkle_root=b'\x33'*32,timestamp=1_699_999_000,nbits=0x207fffff),b'\x44'*32);PB=bytes(par.to_bytes())
head=lambda ts,nb:pm.IncompleteBlockHeader(version=1,prev_block=bytes(par.block_hash()),merkle_root=b'\x22'*32,timestamp=1_700_000_000+ts,nbits=nb)
