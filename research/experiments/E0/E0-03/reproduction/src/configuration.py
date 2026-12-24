"""Check cache setup from the engine logs and fingerprint the local build."""
from pathlib import Path
import csv,hashlib,json
from collections import Counter
import sys
a=Path('analysis');a.mkdir(exist_ok=True)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
files=[*Path('build/bin').glob('*'),*Path('src').glob('*')]
(a/'build.sha256').write_text(''.join(f'{digest(f)}  {f.as_posix()}\n' for f in sorted(map(Path,files)) if f.is_file()),encoding='utf8')
result={}
for tag in sys.argv[1:]:
    path=Path('logs',tag+'.log')
    lines=path.read_text(encoding='utf8',errors='replace').splitlines()
    marks=['E0 E0-03-','disabled by LLAMA_MOE_CACHE_WARMUP=0','populated 278/278','look up and fill the cache within the graph','pinned=1','139 slots (','1017.19 MiB','1017.29 MiB']
    counters={k:sum(k in l for l in lines) for k in marks}
    n=counters[marks[0]]
    records=[l for l in lines if l.startswith('E0 E0-03-')]
    graph=sum(' graph=1 ' in line for line in records)
    assert graph>0 and n==len(records)
    assert counters[marks[1]]==n and counters[marks[2]]==0 and counters[marks[3]]==2*graph
    assert counters[marks[4]]==48*(n-graph) and counters[marks[5]]==2*n
    assert counters[marks[6]]==n-graph and counters[marks[7]]==graph
    counters['sha256']=digest(path)
    result[tag]=counters
    print(tag,counters)
(a/'configuration.json').write_text(json.dumps(result,indent=2))
