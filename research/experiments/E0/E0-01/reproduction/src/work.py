"""E0 controller. Run from lab root. No network. No directory re-use for trials."""
from pathlib import Path
import sys,os,subprocess as sp,struct,json,csv,hashlib,time,datetime as dt,ctypes as ct,statistics as st,contextlib
from collections import defaultdict
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='6',MKL_NUM_THREADS='1')
lab=Path.cwd()
src=Path(__file__).parent
config=json.loads(Path('inputs/stand.json').read_text())
model=Path('models')/config['model']['file']
sched=list(csv.DictReader(open('inputs/schedule.csv')))
for line in Path('inputs/inputs.sha256').read_text().splitlines():
    h,n=line.split()
    assert hashlib.sha256((Path('inputs')/n).read_bytes()).hexdigest()==h
for line in Path('inputs/prompts.jsonl').read_text(encoding='utf8').splitlines():
    p=json.loads(line);f=Path('inputs')/(p['id']+'.txt')
    if f.exists():assert f.read_bytes()==p['prompt'].encode()
    else:f.write_bytes(p['prompt'].encode())
assert model.stat().st_size==config['model']['expected_bytes']
assert Path('logs/model.sha256').read_text(encoding='utf-8-sig').strip().lower()==config['model']['expected_sha256']
log=Path('logs/protocol.jsonl')
def record(action,**fields):
    d=dict(time=dt.datetime.now().astimezone().isoformat(timespec='milliseconds'),event=action,**fields)
    with log.open('a') as f:print(json.dumps(d),file=f)
    print(d['time'][11:19],action,*fields.values(),flush=True)
def ram():
    buf=ct.create_string_buffer(64);struct.pack_into('I',buf,0,64)
    assert ct.windll.kernel32.GlobalMemoryStatusEx(buf)
    return struct.unpack_from('Q',buf,16)[0]/2**30
def gpu():
    return int(sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
def parse_trace(key,p):
    buf=(Path('runs')/key/'route.mct').read_bytes()
    assert buf[:4]==b'MCT1'
    off=4
    def read(fmt):
        nonlocal off
        v=struct.unpack_from('<'+fmt,buf,off);off+=struct.calcsize('<'+fmt);return v
    n,k,g=read('3I')
    assert (n,k)==(16,8)
    groups=[]
    for _ in range(g):
        device,ne,nl=read('3I');assert ne==64
        ls=read(f'{nl}I');split,ss,nb,db,align,nt=read('2d3QI')
        sizes=read(f'{nt}Q')
        groups.append(dict(layers=ls,sizes=sizes,bytes=nb,alignment=align))
    assert sorted(i for gr in groups for i in gr['layers'])==list(range(16))
    assert sum(gr['bytes'] for gr in groups)==3900702720
    rec=[]
    while off<len(buf):
        l,k,count=read('3i');assert k==8 and count%8==0
        rec.append((l,read(f'{count}i')))
    ids=bytearray()
    for i,(l,v) in enumerate(rec[-2560:]):
        assert l==i%16 and len(v)==len(set(v))==8 and max(v)<64 and min(v)>=0
        ids.extend(struct.pack('<8i',*v))
    assert len(ids)==81920
    f=Path('routes')/(p+'.ids')
    if f.exists():assert f.read_bytes()==ids
    else:f.write_bytes(ids)
    assert (Path('runs')/key/'ids.bin').read_bytes()==ids
    Path('runs',key,'groups.json').write_text(json.dumps(groups))
    record('trace',key=key,n=len(rec),digest=hashlib.sha256(ids).hexdigest())
def row(key):
    return next(csv.DictReader((Path('runs')/key/'metrics.csv').open()))
def compare(key,ref):
    import numpy as np
    d=Path('runs')/key
    r=Path('runs')/ref
    result={}
    for name in ['logits','weights','greedy','checkids']:
        if not (d/(name+'.bin')).exists():continue
        typ='float32' if name in ['logits','weights'] else 'int32'
        a=np.memmap(d/(name+'.bin'),dtype=typ,mode='r');b=np.memmap(r/(name+'.bin'),dtype=typ,mode='r')
        assert len(a)==len(b)
        changed=0;mx=0;rel=0
        for pos in range(0,len(a),65536):
            sub=slice(pos,pos+65536)
            assert np.isfinite(a[sub]).all() and np.isfinite(b[sub]).all()
            delta=abs(a[sub]-b[sub]);changed+=int(np.count_nonzero(delta))
            mx=max(mx,float(delta.max()));rel=max(rel,float((delta/(abs(b[sub])+1e-6)).max()))
        result[name]=[changed,mx,rel]
    (d/('vs-'+ref+'.json')).write_text(json.dumps(result))
    record('comparison',key=key,ref=ref,counts_max_rel=result)
    return result
@contextlib.contextmanager
def worker(tag,full=False,stock=False):
    mode='full' if full else 'cache'
    before=ram();v=gpu()
    record('admission',tag=tag,avail=round(before,3),vram=v,mode=mode)
    if not full and (before<5.5 or v<4096):raise RuntimeError('admission')
    if full and v<6200:raise RuntimeError('full VRAM')
    bindir=lab/('stock' if stock else 'measured' if os.getenv('E0_MEASURED')=='1' else 'build/bin')
    record('configuration',tag=tag,bin=bindir.name,warmup=os.getenv('LLAMA_MOE_CACHE_WARMUP','default'))
    env=dict(os.environ);env['PATH']=str(lab/'tools/cuda/bin')+';'+env['PATH']
    with open('logs/'+tag+'.log','x',encoding='utf8') as err:
        proc=sp.Popen([str(bindir/'e0.exe'),str(model),mode],stdin=sp.PIPE,stdout=sp.PIPE,stderr=err,text=True,env=env)
        def read(prefix):
            while True:
                out=proc.stdout.readline()
                if not out:raise RuntimeError((tag,'engine exited',proc.wait()))
                if out.startswith(prefix):return out.strip()
        try:
            ok=read('READY');record('ready',status=ok,pid=proc.pid,ram=round(ram(),3))
            assert ok==('READY 0' if stock else 'READY 1')
            def run(key,p,a='B',share=0,graph=0,kind='time'):
                cmd=f'{key} {p} {a} {share} {graph} {kind}'
                dest=Path('runs')/key
                assert not dest.exists(),key
                record('start',cmd=cmd,pid=proc.pid)
                proc.stdin.write(cmd+'\n');proc.stdin.flush()
                msg=read('DONE')
                m=row(key)
                res=list(csv.DictReader((dest/'resources.csv').open()))
                last=res[-1];begin=res[-2]
                avail=round(min(int(i['ram_available']) for i in res[-2:])/2**30,3)
                rss=max(int(i['working_set']) for i in res)
                vd=v-min(int(i['device_free'])/2**20 for i in res)
                io=int(last['io_read'])-int(begin['io_read'])
                faults=int(last['page_faults'])-int(begin['page_faults'])
                summary=dict(cmd=cmd,tag=tag,ram_min=avail,rss=rss,global_gpu_delta_mib=round(vd,1),read_bytes=io,page_faults=faults)
                (dest/'manifest.json').write_text(json.dumps(summary))
                record('end',msg=msg,avail=avail,rss=round(rss/2**30,3),delta=round(vd),io=io,pf=faults)
                if kind=='trace':parse_trace(key,p)
                if a in 'BCD':
                    assert int(m['miss'])>0 and int(m['miss'])+int(m['hit'])==128*16*8
                    fp=Path('routes')/(p+('.checkids' if kind=='check' else '.ids'))
                    if kind=='check':
                        assert m['cbids']==m['cbweights']=='2560' and (dest/'ids.bin').read_bytes()==(dest/'checkids.bin').read_bytes()
                        if a=='B' and not fp.exists():fp.write_bytes((dest/'ids.bin').read_bytes())
                    if kind not in ['generate','trace'] and (dest/'ids.bin').read_bytes()!=fp.read_bytes():
                        raise RuntimeError('route divergence '+key)
                if kind=='check':record('callback',ids=m['cbids'],weights=m['cbweights'])
                if kind=='time' and not full:
                    if avail<1 or rss>5*2**30:raise RuntimeError('host budget '+key)
                    if vd>3072:raise RuntimeError('device budget check '+key)
                return float(m['elapsed_ns'])/128e6
            yield run
        finally:
            if proc.poll() is None:
                proc.stdin.write('quit\n');proc.stdin.flush()
            rc=proc.wait()
            record('exit',tag=tag,rc=rc)
def prepare(run,p,tag):
    if not Path('routes',p+'.bin').exists():run(tag+p+'gen',p,kind='generate')
    if not Path('routes',p+'.ids').exists():run(tag+p+'trace',p,kind='trace')
def smoke(tag):
    with worker(tag) as run:
        prepare(run,'S01',tag)
        for a in 'ABCD':
            run(tag+a,'S01',a)
        for kind in ['audit','check']:
            for a in ['B','B2','C','D']:
                key=tag+a+kind
                run(key,'S01',a[0],kind=kind)
                if a!='B':assert all(v[0]==0 for v in compare(key,tag+'B'+kind).values())
        for a in 'CD':run(tag+a+'diag','S01',a,kind='diag')
        for a in 'ACD':compare(tag+a,tag+'B')
def tune(tag):
    settings=Path('analysis/settings.json')
    assert not settings.exists()
    with worker(tag) as run:
        for i in range(1,5):prepare(run,'T%02d'%i,tag)
        candidates={}
        for i in range(1,5):
            p='T%02d'%i
            for j in range(2):
                specs=[(g,f) for g in (0,1) for f in (0,.5,.95)]
                k=i-1
                specs=specs[k:]+specs[:k]
                if j:specs.reverse()
                for g,f in specs:
                    key=f'{tag}{p}r{j}g{g}s{int(100*f)}'
                    val=run(key,p,'A',f,g)
                    candidates.setdefault((f,g),defaultdict(list))[p].append(val)
        rank=sorted((st.mean([st.median(times) for times in byp.values()]),f,-g) for (f,g),byp in candidates.items())
        _,f,g=rank[0]
        record('ranking',rank=rank)
        run(tag+'verify','S01','A',f,-g,'check')
        run(tag+'base','S01','B',kind='check')
        compare(tag+'verify',tag+'base')
        settings.write_text(json.dumps(dict(share=f,graph=-g,rank=rank,tag=tag)))
def stockcheck(tag):
    with worker(tag,stock=True) as run:
        run(tag+'A','S01','A')
        run(tag+'AC','S01','A',kind='check')
        run(tag+'AA','S01','A',kind='audit')
        if len(sys.argv)>3:
            for name,other in [('A','A'),('AC','Bcheck'),('AA','Baudit')]:
                assert all(v[0]==0 for v in compare(tag+name,sys.argv[3]+other).values())
def prepare_all(tag):
    with worker(tag) as run:
        settings=json.loads(Path('analysis/settings.json').read_text())
        run(tag+'verify','S01','A',settings['share'],settings['graph'],'audit')
        compare(tag+'verify','s2Baudit')
        for i in range(1,13):prepare(run,'P%02d'%i,tag)
def reference(tag):
    with worker(tag,full=True) as run:
        run(tag+'S','S01','R',kind='check')
        compare(tag+'S','s2Bcheck')
        run(tag+'audit','S01','R',kind='audit')
        compare(tag+'audit','s2Baudit')
        for i in range(1,13):
            p='P%02d'%i
            run(tag+p,p,'R')
def eligible(tag):
    dest=Path('analysis/settings.json')
    opts=json.loads(dest.read_text())
    valid=[]
    (Path('analysis')/(tag+'-initial.json')).write_text(json.dumps(opts))
    with worker(tag,stock=True) as run:
        for i,(ms,f,ng) in enumerate(opts['rank']):
            k=tag+str(i)
            run(k+'a','S01','A',f,-ng,'audit')
            audit=compare(k+'a','s2Baudit')
            run(k+'c','S01','A',f,-ng,'check')
            check=compare(k+'c','s2Bcheck')
            if all(v[0]==0 for v in [*audit.values(),*check.values()]):
                valid.append(i)
    if not valid:raise RuntimeError('no equivalent baseline')
    _,f,ng=opts['rank'][valid[0]]
    with worker(tag+'x') as run:
        for kind in ['audit','check']:
            k=tag+'x'+kind
            run(k,'S01','A',f,-ng,kind)
            assert all(v[0]==0 for v in compare(k,'s2B'+kind).values())
    opts.update(share=f,graph=-ng,eligible=valid,check_tag=tag)
    dest.write_text(json.dumps(opts));record('eligible',valid=valid,share=f,graph=-ng)
def timeline(tag):
    with worker(tag) as run:
        for arm in 'CD':
            run(tag+arm,'S01',arm,kind='diag')
            assert compare(tag+arm,'s2B')['logits'][0]==0
def pilot(tag):
    opts=json.loads(Path('analysis/settings.json').read_text())
    with worker(tag) as run:
        for row0 in sched:
            if not (int(sys.argv[3])<=int(row0['block'])<=int(sys.argv[4])):continue
            a=row0['arm'];k=row0['run_id']
            if len(sys.argv)>5:k+=sys.argv[5]
            run(k,row0['prompt_id'],a,opts['share'] if a=='A' else 0,opts['graph'] if a=='A' else 0)
if __name__=='__main__':
    commands=dict(smoke=smoke,tune=tune,stock=stockcheck,prep=prepare_all,reference=reference,pilot=pilot,eligible=eligible,timeline=timeline)
    commands[sys.argv[1]](sys.argv[2])
