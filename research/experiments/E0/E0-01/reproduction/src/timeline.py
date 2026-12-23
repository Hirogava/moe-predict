"""Separate diagnostic. Build after the entire main run. Back up the measured libraries."""
from pathlib import Path
import shutil,sys,hashlib
base=Path('engine/src/llama-moe-cache.cpp')
saved=Path('logs/measured-cache.cpp')
if not saved.exists():
    shutil.copyfile(base,saved)
    shutil.copytree(Path('build/bin'),Path('measured'),dirs_exist_ok=False)
s=saved.read_text(encoding='utf8')
def once(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
once('extern "C" __declspec(dllexport) void e0_set(E0State* p){ e0=p; }',r'''
struct DiagnosticWindow { cudaEvent_t request[16],scheduled[16],early0[16],early1[16],d0[16][3],d1[16][3];bool used[16]{}; };
static DiagnosticWindow *window=nullptr;
extern "C" __declspec(dllexport) void e0_set(E0State* p){
    if(!p && window){
        auto t=[](cudaEvent_t event)->float{
            float ms=0; CU_E0(cudaEventElapsedTime(&ms,window->request[0],event));return 1000*ms;
        };
        auto fp=fopen(e0->enable?"analysis/timelineD.csv":"analysis/timelineC.csv","w");
        GGML_ASSERT(fp);
        fprintf(fp,"layer,request,slot_map_ready,candidate,early_start,early_end,copy0_start,copy0_end,copy1_start,copy1_end,copy2_start,copy2_end\n");
        for(int l=0;l<16;l++){
            auto &e=e0->rec[32][l];
            fprintf(fp,"%d,%.4f,%.4f,%d,%.4f,%.4f",l,t(window->request[l]),t(window->scheduled[l]),e.id,
              e.id>=0?t(window->early0[l]):-1.0,e.id>=0?t(window->early1[l]):-1.0);
            for(int j=0;j<3;j++){
                if(window->used[l])fprintf(fp,",%.4f,%.4f",t(window->d0[l][j]),t(window->d1[l][j]));
                else fprintf(fp,",-1,-1");
            }
            fprintf(fp,"\n");
        }
        fclose(fp);
        for(int l=0;l<16;l++){
            CU_E0(cudaEventDestroy(window->request[l]));CU_E0(cudaEventDestroy(window->scheduled[l]));
            CU_E0(cudaEventDestroy(window->early0[l]));CU_E0(cudaEventDestroy(window->early1[l]));
            for(int j=0;j<3;j++){CU_E0(cudaEventDestroy(window->d0[l][j])); CU_E0(cudaEventDestroy(window->d1[l][j]));}
        }
        delete window;window=nullptr;
    }
    if(p && p->diag){
        window=new DiagnosticWindow();
        for(int l=0;l<16;l++){
            CU_E0(cudaEventCreate(&window->request[l]));CU_E0(cudaEventCreate(&window->scheduled[l]));
            CU_E0(cudaEventCreate(&window->early0[l]));CU_E0(cudaEventCreate(&window->early1[l]));
            for(int j=0;j<3;j++){CU_E0(cudaEventCreate(&window->d0[l][j]));CU_E0(cudaEventCreate(&window->d1[l][j]));}
        }
    }
    e0=p;
}''')
once('        int target = active ? q->pending : -1;',r'''        bool capture=window && row==32;
        if(capture){
            primary=e0_active_stream(backend);
            CU_E0(cudaEventRecord(window->request[il],primary));
            if(active && il==0)CU_E0(cudaStreamWaitEvent(q->extra,window->request[0],0));
        }
        int target = active ? q->pending : -1;''')
once('                    CU_E0(cudaMemcpyAsync((char*)bank->data',r'''                    if(capture){
                        window->used[il]=true;
                        CU_E0(cudaEventRecord(window->d0[il][ip],primary));
                    }
                    CU_E0(cudaMemcpyAsync((char*)bank->data''')
once('                    q->d2d+=expert_size;',r'''                    if(capture)CU_E0(cudaEventRecord(window->d1[il][ip],primary));
                    q->d2d+=expert_size;''')
once('        if(timed) q->h2d+=bytes;',r'''        if(capture)CU_E0(cudaEventRecord(window->scheduled[il],primary));
        if(timed) q->h2d+=bytes;''')
for name,index in [('start',0),('finish',1)]:
    record='CU_E0(cudaEventRecord(ev->'+name+',q->extra));'
    once(record,record+' if(capture)CU_E0(cudaEventRecord(window->early'+str(index)+'[il],q->extra));')
if '--cold' in sys.argv:
    Path('analysis/cold').mkdir(exist_ok=True)
    s=s.replace('analysis/timeline','analysis/cold/timeline')
cur=base.read_text(encoding='utf8')
assert cur in (s,saved.read_text(encoding='utf8'))
base.write_text(s if '--restore' not in sys.argv else saved.read_text(encoding='utf8'),encoding='utf8',newline='\n')
print(hashlib.sha256(base.read_bytes()).hexdigest())
