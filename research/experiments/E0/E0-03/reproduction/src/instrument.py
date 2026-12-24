"""Apply the E0 hooks only to the clean pinned checkout in the lab."""
from pathlib import Path
import subprocess as sp, sys
base=Path('engine')
here=Path(__file__).parent
def readrel(path):
    assert sp.check_output(['git','-C','engine','rev-parse','HEAD'],text=True).strip()=='50f577f42b3af918376c551880d189300f94dacb'
    return sp.check_output(['git','-C','engine','show','HEAD:'+path]).decode()
def write(path,body):
    if '--syntax' in sys.argv:
        if path.endswith('cache.cpp'):Path('logs/try.cpp').write_text(body,encoding='utf8')
        return
    p=base/path
    assert p.read_text(encoding='utf8') in (readrel(path),body),path
    p.write_text(body,encoding='utf8',newline='\n')
def once(body,find,rep):
    assert body.count(find)==1,find
    return body.replace(find,rep)
p='ggml/src/ggml-cuda/ggml-cuda.cu'
write(p,readrel(p)+r'''
extern "C" __declspec(dllexport) cudaStream_t e0_active_stream(ggml_backend_t b) {
    return static_cast<ggml_backend_cuda_context *>(b->context)->stream();
}
''')
p='src/llama-moe-cache.cpp'
s=once(readrel(p),'namespace {',r'''
#include "shared.h"
#include <chrono>
extern "C" __declspec(dllimport) cudaStream_t e0_active_stream(ggml_backend_t);
static E0State *e0=nullptr;
extern "C" __declspec(dllexport) void e0_set(E0State* p){ e0=p; }
static long long e0time(){ return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count(); }
namespace {''')
s=once(s,'        // upload the missing experts, consecutive experts',r'''
        E0State *q=(e0 && e0->step>0 && n_tokens==1) ? e0 : nullptr;
        const int row = q ? q->step-1 : 0;
        bool timed = q && row>=32;
        bool active = timed && q->enable;
        E0Event *ev = q && q->diag && timed ? &q->rec[row][il] : nullptr;
        cudaStream_t primary = active ? e0_active_stream(backend) : nullptr;
        if(q) {
            GGML_ASSERT(il>=0 && il<16 && n_used==8 && row<160);
            if(row==0){
                for(auto *w:l.experts){
                    cudaPointerAttributes a{};
                    CU_E0(cudaPointerGetAttributes(&a,w->data));
                    fprintf(stderr,"E0 layer=%d tensor=%s nb2=%zu pinned=%d\n",il,w->name,w->nb[2],a.type==cudaMemoryTypeHost);
                    GGML_ASSERT(a.type==cudaMemoryTypeHost);
                }
            }
            ++q->counts[row][il];
            memcpy(q->actual[row][il],ids.data(),8*sizeof(int32_t));
            if(timed){ q->hit+=n_hit; q->miss+=fills.size(); }
        }
        int target = active ? q->pending : -1;
        if(ev) {
            ev->step=row+1; ev->layer=il; ev->hit=(int)n_hit; ev->miss=(int)fills.size();
            ev->id=-1; ev->hostStart=e0time();
        }
        if(target>=0) {
            GGML_ASSERT(q->pLayer==il);
            const auto rs=cudaEventQuery(q->done);
            GGML_ASSERT(rs==cudaSuccess || rs==cudaErrorNotReady);
            q->ready+=(rs==cudaSuccess);
            if(ev){
                ev->ready=rs==cudaSuccess;
                CU_E0(cudaEventRecord(ev->requested,primary));
            }
        }
        // upload the missing experts, consecutive experts''')
s=once(s,'                size_t n = 1;\n                while (i + n < fills.size() && fills[i + n].expert',r'''                if(target>=0 && fills[i].expert==target) {
                    GGML_ASSERT(g.host && ip<4 && !reader);
                    if(ip==0) {
                        CU_E0(cudaStreamWaitEvent(primary,q->done,0));
                        if(ev)CU_E0(cudaEventRecord(ev->copyStart,primary));
                    }
                    CU_E0(cudaMemcpyAsync((char*)bank->data+fills[i].slot*expert_size,
                        q->staging+q->offsets[ip],expert_size,cudaMemcpyDeviceToDevice,primary));
                    q->d2d+=expert_size;
                    if(ip+1==l.experts.size()){
                        if(ev)CU_E0(cudaEventRecord(ev->copyEnd,primary));
                        CU_E0(cudaEventRecord(q->reuse,primary));
                        ++q->consumed; q->pending=-1;
                    }
                    i++;
                    continue;
                }
                size_t n = 1;
                while (i + n < fills.size() && fills[i+n].expert!=target && fills[i + n].expert''')
s=once(s,'        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));',r'''        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));
        if(timed) q->h2d+=bytes;
        if(active) {
            GGML_ASSERT(q->pending==-1);
            if (il<15) {
                layer &next=layers[il+1];
                auto &ng=groups[next.ig];
                GGML_ASSERT(ng.host && next.phys_il==il+1 && next.experts.size()==3);
                const auto *map=ng.lru.slot_map[il+1];
                int pick=-1;
                for(int id:q->reference[row][il+1]){
                    GGML_ASSERT(id>=0 && id<64);
                    if(map[id]>=ng.n_slots){ pick=id; break; }
                }
                if(pick>=0) {
                    q->pending=pick; q->pLayer=il+1; ++q->attempt;
                    // Queue reuse only after D2D has vacated the single staging buffer.
                    CU_E0(cudaStreamWaitEvent(q->extra,q->reuse,0));
                    if(ev){ev->id=pick;CU_E0(cudaEventRecord(ev->start,q->extra));}
                    size_t off=0;
                    for(size_t ip=0;ip<next.experts.size();ip++){
                        auto *w=next.experts[ip];
                        const size_t n=w->nb[2];q->offsets[ip]=off;
                        GGML_ASSERT(off+n<=4194304);
                        CU_E0(cudaMemcpyAsync(q->staging+off,(char*)w->data+n*pick,n,cudaMemcpyHostToDevice,q->extra));
                        off+=n;
                    }
                    if(ev){ev->bytes=(int)off; CU_E0(cudaEventRecord(ev->finish,q->extra));}
                    CU_E0(cudaEventRecord(q->done,q->extra));q->early+=off;
                }else{ ++q->noMiss;if(ev)ev->skip=1; }
            }
        }
        if(ev)ev->hostEnd=e0time();
''')
def edit(a,b):
    global s
    s=once(s,a,b)

edit('            ++q->counts[row][il];', '''            GGML_ASSERT(g.n_slots==139 && cpu.empty() && share_q==0 && pil==il);
            for (int j=0;j<8;j++){
                int k=g.lru.slot_map[pil][ids[j]];
                GGML_ASSERT(k>=0 && k<g.n_slots);
                q->slots[row][il][j]=(uint8_t)k;
            }
            ++q->counts[row][il];''')
edit('GGML_ASSERT(g.host && ip<4 && !reader);','''GGML_ASSERT(g.host && ip<3 && !reader);
                    GGML_ASSERT(!q->protect || fills[i].slot==q->slot);
                    q->decisions[row][il-1][1]=fills[i].slot+1;''')
edit('                    CU_E0(cudaMemcpyAsync((char*)bank->data+fills[i].slot*expert_size,', '''                    if(!q->direct) {
                    if(ev && row==32)CU_E0(cudaEventRecord(q->copyBeg[il][ip],primary));
                    CU_E0(cudaMemcpyAsync((char*)bank->data+fills[i].slot*expert_size,''')
edit('                    q->d2d+=expert_size;', '''                    if(ev && row==32)CU_E0(cudaEventRecord(q->copyEnd[il][ip],primary));
                    q->d2d+=expert_size;
                    }''')
edit('                if(pick>=0) {', '''                if(pick>=0 && q->protect) {
                    // Previous readers have completed at the existing backend sync.
                    // Copy the policy including all writable slot maps. The live policy
                    // is still advanced only by the actual router at the next layer.
                    const auto t0=ev?e0time():0;
                    auto shadow=ng.lru;
                    int32_t maps[16][64];
                    GGML_ASSERT(shadow.slot_map.size()==16 && shadow.n_expert==64);
                    for(int i=0;i<16;i++)if(shadow.slot_map[i]){
                        memcpy(maps[i],shadow.slot_map[i],sizeof(maps[i]));
                        shadow.slot_map[i]=maps[i];
                    }
                    decltype(fills) future, unused;
                    size_t hit=0;
                    auto none=[](size_t)->size_t{return 0;};
                    GGML_ASSERT(shadow.plan(il+1,q->reference[row][il+1],8,1,8,0,none,future,unused,hit));
                    q->slot=shadow.slot_map[il+1][pick];
                    GGML_ASSERT(q->slot>=0 && q->slot<ng.n_slots);
                    bool conflict=false;
                    if(&ng==&g)for(int j=0;j<8;j++)if(q->slots[row][il][j]==q->slot)conflict=true;
                    if(conflict){
                        ++q->skips;
                        if(ev)ev->skip=2;
                        if(ev)ev->planNs=e0time()-t0;
                        if(ev)ev->hostEnd=e0time();
                        return true;
                    }
                    if(ev)ev->planNs=e0time()-t0;
                }
                if(pick>=0) {
                    q->decisions[row][il][0]=pick+1;''')
edit('CU_E0(cudaMemcpyAsync(q->staging+off,', '''char* to=q->direct?(char*)ng.banks[ip]->data+q->slot*n:q->staging+off;
                        CU_E0(cudaMemcpyAsync(to,''')
write(p,s)
p='CMakeLists.txt'
write(p,readrel(p)+'''
find_package(CUDAToolkit REQUIRED)
set_property(SOURCE src/llama-moe-cache.cpp TARGET_DIRECTORY llama APPEND PROPERTY INCLUDE_DIRECTORIES "$ENV{E0_SRC}" "${CUDAToolkit_INCLUDE_DIRS}")
target_link_libraries(llama PRIVATE "$<TARGET_LINKER_FILE:ggml-cuda>" "${CUDA_CUDART}")
add_dependencies(llama ggml-cuda)
add_executable(e0 "$ENV{E0_SRC}/runner.cpp")
target_compile_features(e0 PRIVATE cxx_std_17)
target_compile_options(e0 PRIVATE /utf-8)
target_link_libraries(e0 PRIVATE llama ggml ggml-base ggml-cpu CUDA::cudart psapi)
''')
