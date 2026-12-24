from pathlib import Path
import hashlib
src=Path(__file__).resolve().parent
old=Path.cwd()
cuda=old/'engine/ggml/src/ggml-cuda'
from instrument import readrel,write
s=readrel('ggml/src/ggml-cuda/internal-ops.cu')
def edit(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
def save(name):
    write('ggml/src/ggml-cuda/'+name,s)
# Run the pinned assignment algorithm unchanged on a private GPU copy.
body=s[s.index('static __global__ void cache_assign('):s.index('static __global__ void cache_book(')]
clone='''static __global__ void predict3(Plan*p,int l){
    int i=p->log.calls[l]-1;
    if(i<32||i>=160||p->log.error)return;
    const int il=l+1,n_ids=8,n_tokens=1,n_zero=0;
    const uint32_t share_q=0;
    const cache_state st=p->shadow;
    int32_t *carry=nullptr;
    auto ids_ptr=p->log.ref[i][il];
    auto dst_ptr=p->result;
'''+body[body.index('    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;'):]
needle='static void ggml_cuda_internal_cache_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {'
edit(needle,'''#include "early.cuh"
static void cache_stream_wait(ggml_cuda_internal_async &, cudaStream_t, cudaStream_t);
'''+clone+needle)
a='    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), ggml_cuda_internal_cache_assign_smem(dst), ctx.stream());'
edit(a,'''    bool e3=dev3 && ggml_nelements(ids)==8;
    if(e3){
        GGML_ASSERT(!carry && st.n_expert==64 && st.n_slots==139 && st.n_layer==16 && il>=0 && il<16);
        nb3=0;
        if(diag3)stamp3<<<1,1,0,ctx.stream()>>>(dev3,il,0);
        if(on3 && il>0)cache_stream_wait(*ctx.internal_async, ctx.stream(), extra3);
        if(diag3)stamp3<<<1,1,0,ctx.stream()>>>(dev3,il,1);
    }
'''+a)
a='// few blocks: the source is read over the bus'
i=s.index(a);j=s.rindex('}',0,i)
s=s[:j]+'''    if(e3)observe3<<<1,1,0,ctx.stream()>>>(dev3,st,(const int*)ids->data,(int*)dst->data,il,on3,diag3);
'''+s[j:]
a='    // a copy to the rows of an open copy runs after it'
edit(a,'''    if(dev3 && dst->ne[0]==8){
        GGML_ASSERT(nb3<3 && rows->nb[dim]%16==0);
        banks3.w[nb3++]={host,(char*)rows->data,(int)rows->nb[dim]};
    }
'''+a)
a='    ggml_cuda_kernel_launch(cache_book, launch_params, st, il);'
edit(a,a+'''
    if(dev3 && dst->src[1]->ne[0]==8){
        GGML_ASSERT(nb3==3);
        if(on3){
            shadow3<<<1,256,0,side>>>(dev3,il,banks3,diag3);
            if(il<15){
                cache_stream_wait(as,extra3,side);
                predict3<<<1,256,640,extra3>>>(dev3,il);
                guard3<<<1,1,0,extra3>>>(dev3,il,diag3);
                preload3<<<dim3(2,3),256,0,extra3>>>(dev3,il);
                if(diag3)finish3<<<1,1,0,extra3>>>(dev3,il);
            }
        }
    }
''')
save('internal-ops.cu')

# CUDA headers live next to the generated translation unit in this scratch checkout.
for header in ['early.cuh','device.h']:
    path=cuda/header
    body=(src/header).read_bytes()
    assert not path.exists() or path.read_bytes()==body
    path.write_bytes(body)
