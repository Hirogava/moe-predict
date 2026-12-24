// Hooks for a single context and one in-flight request. Record persistent bank
// addresses during warmup, never cache a temporary activation between steps.
#include "device.h"
struct E3Bank { const char *from; char *to; int stride; };
struct E3Banks { E3Bank w[3]; };
struct Plan {
 DLog log;
 cache_state state[16];
 E3Banks banks[16];
 int32_t shadowMap[1024], shadowLists[4096], result[32];
 float crf[1024]; int64_t last[1024], ticks[18];
 cache_state shadow;
};
static_assert(sizeof(Plan)<4194304);
static Plan* dev3=nullptr;
static cudaStream_t extra3;
static bool on3=false,diag3=false;
static E3Banks banks3;
static int nb3=0;
static char which;
static Packet* mailbox;
static E3Banks hostBanks[16];
extern "C" __declspec(dllexport) void e3_setup(void* buf,cudaStream_t stream,bool enable,bool diag,char arm,Packet*box){
 which=arm;mailbox=box;
 dev3=(Plan*)buf;extra3=stream;on3=enable;diag3=diag;nb3=0;
}
static __device__ unsigned long long tick3(){
 unsigned long long t;
 asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));return t;
}
static __global__ void stamp3(Plan*p,int l,int stage){
 int i=p->log.calls[l]-(stage==2);
 if(i>=160||i<0)return;
 DRow &r=p->log.rows[i][l];auto t=tick3();
 if(stage==0)r.demand=t;
 else if(stage==1)r.before=t;
 else r.copied=t;
}
static __global__ void observe3(Plan*p,cache_state st,const int* ids,int* dst,int l,bool active,bool diag,bool planOnly){
 auto &q=p->log;
 int i=q.calls[l]++;
 if(i>=160){q.error=1;return;}
 auto &r=q.rows[i][l];
 if(diag)r.assigned=tick3();
 if(i && (p->state[l].map!=st.map||p->state[l].key_of!=st.key_of||p->state[l].crf!=st.crf||
           p->state[l].last_use!=st.last_use||p->state[l].clock!=st.clock))q.error=2;
 p->state[l]=st;
 for(int k=0;k<8;k++){
  r.ids[k]=ids[k];r.slots[k]=dst[k];r.miss+=dst[k+8]>=0;
  if(dst[k]<0||dst[k]>=139)q.error=3;
  if(active && i>=32 && ids[k]!=q.ref[i][l][k])q.error=4;
 }
 if(active && !planOnly && i>=32 && l>0){
  auto &prior=q.rows[i][l-1];
  if(prior.expert1){
   for(int k=0;k<8;k++)if(dst[k+8]==prior.expert1-1 && dst[k]==prior.slot1-1){
    dst[k+8]=-1; r.used++;
   }
   if(r.used!=1)q.error=5;
  }
 }
}
static __device__ __forceinline__ void shadowBody(Plan*p,int l,E3Banks banks,bool diag,bool prepared){
 int i=p->log.calls[l]-1;
 if(i<0||i>=160)return;
 if(threadIdx.x==0){
  if(diag)p->log.rows[i][l].start=tick3();
  if(i)for(int j=0;j<3;j++){
   E3Bank a=p->banks[l].w[j],b=banks.w[j];
   if(a.from!=b.from||a.to!=b.to||a.stride!=b.stride)p->log.error=6;
  }
  p->banks[l]=banks;
 }
 if(i<32||l==15||prepared)return;
 cache_state s=p->state[l+1];
 int n=4*s.n_slots+2*s.n_class+4+2*s.n_log;
 if(n>4096||s.n_expert!=64||s.n_layer!=16||s.n_slots!=139){if(!threadIdx.x)p->log.error=7;return;}
 for(int j=threadIdx.x;j<1024;j+=blockDim.x){
  p->shadowMap[j]=s.map[j];p->crf[j]=s.crf[j];p->last[j]=s.last_use[j];
 }
 for(int j=threadIdx.x;j<n;j+=blockDim.x)p->shadowLists[j]=s.key_of[j];
 if(threadIdx.x<18)p->ticks[threadIdx.x]=s.clock[threadIdx.x];
 if(threadIdx.x==0){
  s.map=p->shadowMap;s.crf=p->crf;s.last_use=p->last;s.clock=p->ticks;
  s.prev=p->shadowLists+(s.prev-s.key_of);s.next=p->shadowLists+(s.next-s.key_of);
  s.list_of=p->shadowLists+(s.list_of-s.key_of);s.head=p->shadowLists+(s.head-s.key_of);
  s.tail=p->shadowLists+(s.tail-s.key_of);s.n_filled=p->shadowLists+(s.n_filled-s.key_of);
  s.log=p->shadowLists+(s.log-s.key_of);s.key_of=p->shadowLists;p->shadow=s;
 }
}
static __global__ void shadow3(Plan*p,int l,E3Banks banks,bool diag,bool prepared){
 shadowBody(p,l,banks,diag,prepared);
}
static __device__ __forceinline__ void guardBody(Plan*p,int l,bool diag){
 int i=p->log.calls[l]-1;
 if(i<32||i>=160||p->log.error)return;
 auto &r=p->log.rows[i][l];
 if(diag)r.planned=tick3();
 for(int k=0;k<8;k++)if(p->result[8+k]>=0){
  int slot=p->result[k];
  if(slot<0||slot>=139){p->log.error=8;return;}
  if(p->state[l+1].map==p->state[l].map)
   for(int j=0;j<8;j++)if(r.slots[j]==slot){r.skip=2;return;}
  r.expert1=1+p->result[8+k];r.slot1=1+slot;
  for(int j=0;j<3;j++)r.bytes+=p->banks[l+1].w[j].stride;
  return;
 }
 r.skip=1;
}
static __global__ void guard3(Plan*p,int l,bool diag){
 guardBody(p,l,diag);
}
static __global__ void known3(Plan*p,int l,bool diag){
 int i=p->log.calls[l]-1;
 if(i<32||i>=160||p->log.error)return;
 int expert=p->log.pre[i][l][0],slot=p->log.pre[i][l][1];
 if(expert<0||expert>64||slot<0||slot>139||(!expert)!=(!slot)){p->log.error=9;return;}
 for(int j=0;j<8;j++)p->result[8+j]=-1;
 p->result[0]=slot-1;
 p->result[8]=expert-1;
 guardBody(p,l,diag);
}
static __global__ void command3(Plan*p,int l){
 int i=p->log.calls[l]-1;
 p->log.command={i,0,0,0};
 if(i<32||i>=160||p->log.error)return;
 DRow &r=p->log.rows[i][l];
 p->log.command={i,r.expert1,r.slot1,r.bytes};
}
static void dispatch3(Plan*p,int l,cudaStream_t stream){
 GGML_ASSERT(mailbox!=nullptr && getenv("GGML_CUDA_DISABLE_GRAPHS"));
 command3<<<1,1,0,stream>>>(p,l);
 CUDA_CHECK(cudaMemcpyAsync(mailbox,&p->log.command,sizeof(Packet),cudaMemcpyDeviceToHost,stream));
 CUDA_CHECK(cudaStreamSynchronize(stream));
 const Packet cmd=*mailbox;
 if(!cmd.expert)return;
 GGML_ASSERT(cmd.step>=32 && cmd.step<160 && cmd.slot>=1 && cmd.slot<=139 && cmd.expert>=1 && cmd.expert<=64);
 int total=0;
 for(E3Bank b:hostBanks[l+1].w){
  GGML_ASSERT(b.from && b.to && b.stride>0);
  CUDA_CHECK(cudaMemcpyAsync(b.to+(cmd.slot-1)*b.stride,b.from+(cmd.expert-1)*b.stride,b.stride,cudaMemcpyHostToDevice,stream));
  total+=b.stride;
 }
 GGML_ASSERT(total==cmd.bytes);
}
static __global__ void preload3(Plan*p,int l){
 int i=p->log.calls[l]-1;
 if(i<32||i>=160||p->log.error)return;
 auto &r=p->log.rows[i][l];
 if(!r.expert1)return;
 E3Bank b=p->banks[l+1].w[blockIdx.y];
 int n=b.stride/16;
 const int4* s=(const int4*)b.from+(r.expert1-1)*n;
 int4* d=(int4*)b.to+(r.slot1-1)*n;
 int step=gridDim.x*blockDim.x,j=blockIdx.x*blockDim.x+threadIdx.x;
 for(;j+3*step<n;j+=step*4){
  int4 v0=s[j],v1=s[j+step],v2=s[j+2*step],v3=s[j+3*step];
  d[j]=v0;d[j+step]=v1;d[j+2*step]=v2;d[j+3*step]=v3;
 }
 for(;j<n;j+=step)d[j]=s[j];
}
static __global__ void finish3(Plan*p,int l){
 int i=p->log.calls[l]-1;
 if(i>=32&&i<160)p->log.rows[i][l].done=tick3();
}
