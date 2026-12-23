"""Small evidence file for cache configuration. Full engine logs remain in the lab."""
from pathlib import Path
import collections,json,hashlib
for tag in ['pilot1','cold1']:
    log=Path('logs',tag+'.log')
    lines=log.read_text(errors='replace').splitlines()
    keep=[l for l in lines if l.startswith(('E0 E0-01-','warmup:','impl:  8 layers,','init_dev: 8 layers:','E0 layer=')) or 'CUDA0 MoE cache size' in l]
    seen=collections.Counter()
    for line in keep:
        for mark in ['E0 E0-01-','disabled by LLAMA_MOE_CACHE_WARMUP=0','populated 278/278','look up and fill the cache within the graph','pinned=1','139 slots (','1017.19 MiB','1017.29 MiB']:
            if mark in line:seen[mark]+=1
    assert seen['E0 E0-01-']==192
    assert seen['139 slots (']==384 and seen['pinned=1']==144*48
    assert seen['1017.19 MiB']==144 and seen['1017.29 MiB']==48
    assert seen['look up and fill the cache within the graph']==96
    assert seen['populated 278/278']==(192 if tag=='pilot1' else 0)
    assert seen['disabled by LLAMA_MOE_CACHE_WARMUP=0']==(192 if tag=='cold1' else 0)
    a=Path('analysis')/('cold' if tag=='cold1' else '.')
    (a/'engine-check.json').write_text(json.dumps(dict(log=log.name,sha256=hashlib.sha256(log.read_bytes()).hexdigest(),counts=seen),indent=2))
    (a/'engine-excerpt.txt').write_text('\n'.join(keep)+'\n',encoding='utf8')
    print(tag,seen)
