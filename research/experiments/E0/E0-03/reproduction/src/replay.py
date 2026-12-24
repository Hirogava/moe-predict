"""Independent replay using observed slots, without the eviction implementation."""
from pathlib import Path
import numpy as np
from collections import Counter

GROUP = [0,0,1,1,0,1,1,0,1,1,0,1,1,0,0,0]
SIZES = [4079616,3538944]

def read_device(path, ids, slots, decisions=None):
    raw = np.fromfile(path,'<i4')
    assert raw.nbytes == 450632
    ref = raw[:20480].reshape(160,16,8)
    if decisions is None:
        assert not ref.any()
    else:
        assert np.array_equal(ref,ids)
    table = raw[20480:-18].reshape(160,16,36)
    assert (raw[-18:-2] == 160).all() and raw[-2] == 0
    assert np.array_equal(table[:,:,:8],ids)
    assert np.array_equal(table[:,:,8:16],slots)
    assert not table[:,:,22:].any()  # no timestamp probes in the timed series
    if decisions is None:
        assert not table[:,:,17:22].any()
    else:
        assert np.array_equal(table[:,:,17:19],decisions)
    return table

def check(folder_g, folder_h):
    ids=np.fromfile(folder_h/'ids.bin','<i4').reshape(160,16,8)
    slots=np.fromfile(folder_h/'slots.bin','u1').reshape(160,16,8)
    dec=np.fromfile(folder_h/'decisions.bin','<i4').reshape(160,16,2)
    g=read_device(folder_g/'device.bin',ids,slots)
    h=read_device(folder_h/'device.bin',ids,slots,dec)
    assert np.array_equal(g[:,:,16],h[:,:,16])
    assert not h[:32,:,17:22].any()
    assert not h[:,15,17:20].any()
    assert not h[:,0,20].any()
    resident=[[None]*139 for _ in range(2)]
    stat=Counter()
    for i in range(160):
        if i==32:
            # Unknown initial contents are reconstructed during warmup.
            assert all(None not in bank for bank in resident)
        for l in range(16):
            bank=resident[GROUP[l]]
            items=list(zip(ids[i,l].tolist(),slots[i,l].tolist()))
            if i>=32:
                misses=[(v,u) for v,u in items if bank[u]!=(l,v)]
                assert len(misses)==h[i,l,16]
                stat['miss']+=len(misses)
                stat['bytes_host']+=len(misses)*SIZES[GROUP[l]]
                if l>0:
                    expert=slot=reason=amount=0
                    if not misses:
                        stat['no_miss']+=1
                        reason=1
                    elif GROUP[l]==GROUP[l-1] and misses[0][1] in slots[i,l-1]:
                        stat['unsafe']+=1
                        reason=2
                    else:
                        expert,slot=(v+1 for v in misses[0])
                        amount=SIZES[GROUP[l]]
                        stat['attempt']+=1
                        stat['early']+=amount
                    assert (expert,slot,reason,amount)==tuple(h[i,l-1,[17,18,19,21]])
                    assert h[i,l,20]==int(expert>0)
            for v,u in items:
                bank[u]=(l,v)
    assert stat['attempt']+stat['unsafe']+stat['no_miss']==1920
    return dict(stat)

if __name__=='__main__':
    import csv,sys
    byblock={}
    for row in csv.DictReader(open('inputs/schedule.csv')):
        byblock.setdefault(row['block'],{})[row['arm']]=Path('runs')/row['run_id']
    for i,b in list(byblock.items())[:int(sys.argv[1])]:
        print(i,check(b['G'],b['H']))
