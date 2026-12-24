"""Oracle plan and independent post-hoc check based on observed slot ownership."""
import struct
from pathlib import Path
from collections import Counter
GROUP = [0,0,1,1,0,1,1,0,1,1,0,1,1,0,0,0]
SIZES = [4079616,3538944]

def reconstruct(folder):
    ids=list(struct.iter_unpack('<8i',(folder/'ids.bin').read_bytes()))
    slots=list(struct.iter_unpack('8B',(folder/'slots.bin').read_bytes()))
    assert len(ids)==len(slots)==2560
    banks=[[None]*139 for _ in range(2)]
    before=bytearray(160*16*8)
    protected=bytearray(len(before))
    stat=Counter()
    for i,(row,indices) in enumerate(zip(ids,slots)):
        step,l=divmod(i,16)
        assert len(set(row))==len(set(indices))==8 and max(indices)<139
        bank=banks[GROUP[l]]
        if i==512:assert all(None not in v for v in banks),folder
        if step>=32:
            misses=[(v,u) for v,u in zip(row,indices) if bank[u]!=(l,v)]
            stat['miss']+=len(misses)
            stat['bytes']+=len(misses)*SIZES[GROUP[l]]
            if l:
                if misses:
                    v,u=misses[0]
                    struct.pack_into('<ii',before,8*(i-1),v+1,u+1)
                    if GROUP[l-1]==GROUP[l] and u in slots[i-1]:
                        stat['unsafe']+=1
                    else:
                        struct.pack_into('<ii',protected,8*(i-1),v+1,u+1)
                        stat['attempt']+=1
                        stat['early']+=SIZES[GROUP[l]]
                else:stat['no_miss']+=1
        for v,u in zip(row,indices):bank[u]=(l,v)
    assert stat['attempt']+stat['unsafe']+stat['no_miss']==1920
    assert (folder/'decisions.bin').read_bytes()==protected
    return before,stat
