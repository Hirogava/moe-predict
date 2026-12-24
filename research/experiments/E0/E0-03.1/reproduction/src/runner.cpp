#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include "llama.h"
#include "ggml-cpu.h"
#include "shared.h"
#include "device.h"
#include <algorithm>
#include <filesystem>
#include <chrono>
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <memory>
#include <cmath>
using namespace std;
namespace fs=std::filesystem;
static long long now(){return chrono::duration_cast<chrono::nanoseconds>(chrono::steady_clock::now().time_since_epoch()).count();}
static void check(bool b,const string& m){if(!b)throw runtime_error(m);}
static string contents(fs::path p){ifstream f(p,ios::binary);check(bool(f),p.string());return string(istreambuf_iterator<char>(f),{});}
static void bytes(fs::path p,const void* ptr,size_t n){ofstream f(p,ios::binary);f.write((const char*)ptr,n);check(bool(f),p.string());}
static int32_t best(const float* x,int n){return (int32_t)(max_element(x,x+n)-x);}
struct Capture {
 int step=0;
 int32_t ids[160][16][8]{};
 float coef[160][16][8]{};
 int ni=0,nw=0;
};
static bool cb(ggml_tensor* t,bool ask,void* arg){
 auto& c=*(Capture*)arg;
 int il=-1; char extra;
 bool id=sscanf(t->name,"ffn_moe_topk-%d%c",&il,&extra)==1;
 bool wt=sscanf(t->name,"ffn_moe_weights-%d%c",&il,&extra)==1;
 if(ask)return id||wt;
 if(c.step>0&&(id||wt)){
  check(il>=0&&il<16&&ggml_nelements(t)==8,"diagnostic tensor size");
  if(id){check(t->type==GGML_TYPE_I32,"id type"); ggml_backend_tensor_get(t,c.ids[c.step-1][il],0,32);c.ni++;}
  if(wt){check(t->type==GGML_TYPE_F32,"weight type"); ggml_backend_tensor_get(t,c.coef[c.step-1][il],0,32);c.nw++;}
 }
 return true;
}
struct Sample{
 long long ns;
 unsigned long long avail,working,private_mem,gpu_free,io,read_ops,faults;
 void sample(){
  ns=now();
  MEMORYSTATUSEX m{};m.dwLength=sizeof(m);GlobalMemoryStatusEx(&m);avail=m.ullAvailPhys;
  PROCESS_MEMORY_COUNTERS_EX p{};GetProcessMemoryInfo(GetCurrentProcess(),(PROCESS_MEMORY_COUNTERS*)&p,sizeof(p));
  working=p.WorkingSetSize;private_mem=p.PrivateUsage;faults=p.PageFaultCount;
  size_t total;CU_E0(cudaMemGetInfo(&gpu_free,&total));
  IO_COUNTERS i{};GetProcessIoCounters(GetCurrentProcess(),&i);io=i.ReadTransferCount;read_ops=i.ReadOperationCount;
 }
 void write(ostream&o,const string& stage){o<<stage<<','<<ns<<','<<avail<<','<<working<<','<<private_mem<<','<<gpu_free<<','<<io<<','<<read_ops<<','<<faults<<"\n";}
};
static vector<int32_t> input(llama_model* m,string prompt){
 auto v=llama_model_get_vocab(m);
 auto tpl=llama_model_chat_template(m,nullptr);
 check(tpl&&strstr(tpl,"<|user|>")&&strstr(tpl,"<|assistant|>"),"OLMoE template missing");
 string s="<|user|>\n"+prompt+"\n<|assistant|>\n";
 vector<int32_t> t(2048);int b=strstr(tpl,"bos_token")!=nullptr;
 if(b){t[0]=llama_vocab_bos(v);check(t[0]>=0,"BOS missing");}
 int n=llama_tokenize(v,s.c_str(),(int)s.size(),t.data()+b,2048-b,false,true);
 check(n>0&&n+b+160<=2048,"input too long");
 t.resize(n+b);return t;
}
static float delta(cudaEvent_t a,cudaEvent_t b){float ms;CU_E0(cudaEventElapsedTime(&ms,a,b));return ms*1000;}
static void run(llama_model *m,E0Set hook,const string& key,const string& prompt,char arm,float share,int graph,string kind){
 const bool stock=arm=='A',full=arm=='R',generate=kind=="generate",trace=kind=="trace",diag=kind=="diag",validate=kind=="check"||kind=="audit",reserve=!stock&&!full,device=strchr("GHQPKLY",arm)!=nullptr;
 auto dest=fs::path("runs")/key;
 check(fs::create_directory(dest),"duplicate id "+key);
 auto base=fs::path("routes")/prompt;
 auto tokens=input(m,contents(fs::path("inputs")/(prompt+".txt")));
 auto vocab=llama_model_get_vocab(m);
 int nv=llama_vocab_n_tokens(vocab);
 int32_t forced[160]{}, greedy[160]{};
 if(!generate){auto data=contents(base.string()+".bin");check(data.size()==sizeof(forced),"tokens");memcpy(forced,data.data(),data.size());}
 _putenv_s("LLAMA_MOE_CACHE_TRACE",trace?(dest/"route.mct").string().c_str():"");
 _putenv_s("LLAMA_MOE_CACHE_IN_GRAPH",graph?"1":"0");
 Sample before,loaded,start,finish;before.sample();
 auto q=make_unique<E0State>();q->enable=strchr("FHQPKLY",arm)!=nullptr;q->protect=arm=='E'||arm=='F';q->direct=q->enable;q->diag=diag;
 auto cap=make_unique<Capture>();
 if(q->enable){
  auto data=contents(base.string()+(kind=="check"?".checkids":".ids"));
  check(data.size()==sizeof(q->reference),"trace size"); memcpy(q->reference,data.data(),data.size());
 }
 if(reserve){CU_E0(cudaMalloc((void**)&q->staging,4194304));CU_E0(cudaMemset(q->staging,0,4194304));}
 if(q->enable){
  CU_E0(cudaStreamCreateWithFlags(&q->extra,cudaStreamNonBlocking));
  CU_E0(cudaEventCreateWithFlags(&q->done,cudaEventDisableTiming));CU_E0(cudaEventCreateWithFlags(&q->reuse,cudaEventDisableTiming));
 }
 if(diag&&!device)for(auto& row:q->rec)for(auto& e:row){
  for(auto p:{&e.start,&e.finish,&e.requested,&e.copyStart,&e.copyEnd})CU_E0(cudaEventCreate(p));
 }
 if(diag&&!device)for(int l=0;l<16;l++)for(int j=0;j<3;j++){
  CU_E0(cudaEventCreate(&q->copyBeg[l][j])); CU_E0(cudaEventCreate(&q->copyEnd[l][j]));
 }
 auto setup=(SetupGPU)GetProcAddress(GetModuleHandleA("ggml-cuda.dll"),"e3_setup");
 check(setup!=nullptr,"missing graph hooks");
 auto d=make_unique<DLog>();
 Packet*box=nullptr;
 if(arm=='Y'){check(getenv("GGML_CUDA_DISABLE_GRAPHS")!=nullptr,"Y requires uncaptured streams");CU_E0(cudaMallocHost((void**)&box,sizeof(Packet)));}
 if(arm=='Q'){
  auto known=contents(base.string()+".plan");
  check(known.size()==sizeof(d->pre),"slot table");
  memcpy(d->pre,known.data(),known.size());
 }
 if(device){
  memcpy(d->ref,q->reference,sizeof(d->ref));
  setup(q->staging,q->extra,q->enable,diag,arm,box);
 }
 if(hook)hook(stock||full||device?nullptr:q.get());
 check(stock||full||hook,"E0 hooks missing");
 auto cp=llama_context_default_params();
 cp.n_ctx=2048;cp.n_batch=32;cp.n_ubatch=32;cp.n_seq_max=1;cp.n_threads=6;cp.n_threads_batch=6;
 cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
 cp.type_k=cp.type_v=GGML_TYPE_F16;
 cp.moe_cache_size=full?0:(reserve?1020u:1024u)*1024*1024;
 cp.moe_cache_cpu_share=share;
 if(kind=="check"){cp.cb_eval=cb;cp.cb_eval_user_data=cap.get();}
 auto ctx=llama_init_from_model(m,cp);check(ctx!=nullptr,"llama context");
 loaded.sample();
 vector<float> logits(validate?size_t(nv)*160:nv);
 auto eval=[&](int32_t* p,int n){
  check(llama_decode(ctx,llama_batch_get_one(p,n))==0,"decode failed");auto x=llama_get_logits_ith(ctx,-1);check(x,"missing logits");return x;
 };
 auto pre=now();float* x=nullptr;
 for(int k=0;k<(int)tokens.size();k+=32)x=eval(tokens.data()+k,min(32,(int)tokens.size()-k));
 if(device){
  llama_synchronize(ctx);
  CU_E0(cudaMemset(q->staging,0,4194304));
  CU_E0(cudaMemcpy(q->staging,d.get(),sizeof(DLog),cudaMemcpyHostToDevice));
  CU_E0(cudaDeviceSynchronize());
 }
 auto preend=now();long long steps[161]={};int eos=0;
 if(generate)forced[0]=best(x,nv);
 fprintf(stderr,"E0 %s %s %c graph=%d share=%f prompt=%d vocab=%d\n",key.c_str(),kind.c_str(),arm,graph,share,(int)tokens.size(),nv);
 for(int i=0;i<160;i++){
  q->step=cap->step=i+1;
  if(i==32){start.sample();steps[32]=now();}
  x=eval(&forced[i],1);
  steps[i+1]=now();
  if(validate){copy_n(x,nv,logits.data()+size_t(i)*nv);greedy[i]=best(x,nv);}
  if(generate&&i+1<160)forced[i+1]=best(x,nv);
  if(!eos&&llama_vocab_is_eog(vocab,forced[i]))eos=i+1;
 }
 llama_synchronize(ctx);if(q->extra)CU_E0(cudaStreamSynchronize(q->extra));steps[160]=now();
 finish.sample();
 if(device){
  CU_E0(cudaMemcpy(d.get(),q->staging,sizeof(DLog),cudaMemcpyDeviceToHost));
  setup(nullptr,nullptr,false,false,0,nullptr);
  if(box)CU_E0(cudaFreeHost(box));
  bytes(dest/"device.bin",d.get(),sizeof(DLog));
  check(!d->error,"GPU validation error "+to_string(d->error));
  ofstream stamps;
  if(diag){
   stamps.open(dest/"gpu.csv");
   stamps<<"step,layer,miss,next_expert,bytes,skip,demand_ns,before_ns,assigned_ns,start_ns,planned_ns,done_ns\n";
  }
  for(int l=0;l<16;l++){
   check(d->calls[l]==160,"GPU assign count "+to_string(d->calls[l]));
   for(int i=0;i<160;i++){
    auto&r=d->rows[i][l];q->counts[i][l]=1;
    for(int k=0;k<8;k++){q->actual[i][l][k]=r.ids[k];q->slots[i][l][k]=(uint8_t)r.slots[k];}
    q->decisions[i][l][0]=r.expert1;q->decisions[i][l][1]=r.slot1;
    if(i<32)continue;
    int amount=(l==0||l==1||l==4||l==7||l==10||l==13||l==14||l==15)?4079616:3538944;
    q->h2d+=amount*(r.miss-r.used);q->hit+=8-r.miss;q->miss+=r.miss;
    q->consumed+=r.used;if(arm!='P')q->early+=r.bytes;q->attempt+=(r.expert1>0);
    q->noMiss+=(r.skip==1);q->skips+=(r.skip==2);
    if(diag){
     if(l&&r.used)q->ready+=d->rows[i][l-1].done<=r.demand;
     stamps<<i+1<<','<<l<<','<<r.miss<<','<<r.expert1-1<<','<<r.bytes<<','<<r.skip<<','<<r.demand<<','<<r.before<<','<<r.assigned<<','<<r.start<<','<<r.planned<<','<<r.done<<"\n";
    }
   }
  }
 }
 if(!validate)copy_n(x,nv,logits.data());
 if(generate){bytes(base.string()+".bin",forced,sizeof(forced));bytes(base.string()+".input",tokens.data(),4*tokens.size());}
 bytes(dest/"logits.bin",logits.data(),logits.size()*4);
 if(kind=="check"){bytes(dest/"weights.bin",cap->coef,sizeof(cap->coef));bytes(dest/"checkids.bin",cap->ids,sizeof(cap->ids));}
 if(validate)bytes(dest/"greedy.bin",greedy,sizeof(greedy));
 int count=0,diff=0;
 if(!stock&&!full)for(int i=0;i<160;i++)for(int l=0;l<16;l++){
  count+=q->counts[i][l]==1;
  if(q->enable)diff+=memcmp(q->reference[i][l],q->actual[i][l],32)!=0;
 }
 if(!stock&&!full) bytes(dest/"ids.bin",q->actual,sizeof(q->actual));
 if(!stock){
  bytes(dest/"slots.bin",q->slots,sizeof(q->slots));
  if(q->enable)bytes(dest/"decisions.bin",q->decisions,sizeof(q->decisions));
 }
 ofstream t(dest/"steps.csv");t<<"step,ns\n"; for(int i=32;i<=160;i++)t<<i<<','<<steps[i]<<"\n";
 ofstream r(dest/"resources.csv");r<<"stage,ns,ram_available,working_set,private_bytes,device_free,io_read,read_ops,page_faults\n";
 before.write(r,"before");loaded.write(r,"loaded");start.write(r,"start");finish.write(r,"finish");
 ofstream s(dest/"metrics.csv");s<<"run_id,prompt_id,arm,kind,share,graph,nin,nv,eos,prefill_ns,elapsed_ns,hit,miss,h2d,attempt,ready,consumed,early,d2d,no_miss,counts,diff,cbids,cbweights,unsafe\n";
 s<<key<<','<<prompt<<','<<arm<<','<<kind<<','<<share<<','<<graph<<','<<tokens.size()<<','<<nv<<','<<eos<<','<<preend-pre<<','<<steps[160]-steps[32]<<','<<q->hit<<','<<q->miss<<','<<q->h2d<<','<<q->attempt<<','<<(device&&!diag?-1LL:(long long)q->ready)<<','<<q->consumed<<','<<q->early<<','<<q->d2d<<','<<q->noMiss<<','<<count<<','<<diff<<','<<cap->ni<<','<<cap->nw<<','<<q->skips<<"\n";s.close();
 if(diag&&!device){
  ofstream o(dest/"events.csv");o<<"step,layer,hit,miss,next_expert,bytes,skip,ready,host_start_ns,host_end_ns,h2d_us,wait_us,d2d_window_us,plan_ns\n";
  for(int i=32;i<160;i++)for(int l=0;l<16;l++){
   auto&e=q->rec[i][l];bool use=l>0&&q->rec[i][l-1].id>=0;
   o<<e.step<<','<<e.layer<<','<<e.hit<<','<<e.miss<<','<<e.id<<','<<e.bytes<<','<<e.skip<<','<<e.ready<<','<<e.hostStart<<','<<e.hostEnd<<','<<(e.id>=0?delta(e.start,e.finish):0)<<','<<(use?delta(e.requested,e.copyStart):0)<<','<<(use?delta(e.copyStart,e.copyEnd):0)<<','<<e.planNs<<"\n";
  }
  ofstream u(dest/"step33.csv");
  u<<"layer,slot,copy0_us,copy1_us,copy2_us\n";
  for(int l=0;l<16;l++){
   u<<l<<','<<(l?q->decisions[32][l-1][1]-1:-1);
   for(int j=0;j<3;j++){
    bool moved=l>0 && q->rec[32][l-1].id>=0 && !q->direct;
    u<<','<<(moved?delta(q->copyBeg[l][j],q->copyEnd[l][j]):0);
    CU_E0(cudaEventDestroy(q->copyBeg[l][j])); CU_E0(cudaEventDestroy(q->copyEnd[l][j]));
   }
   u<<"\n";
  }
  for(auto& row:q->rec)for(auto& e:row)for(auto p:{e.start,e.finish,e.requested,e.copyStart,e.copyEnd})CU_E0(cudaEventDestroy(p));
 }
 if(hook)hook(nullptr);
 llama_free(ctx);
 if(q->extra){CU_E0(cudaStreamDestroy(q->extra));CU_E0(cudaEventDestroy(q->done));CU_E0(cudaEventDestroy(q->reuse));}
 if(q->staging)CU_E0(cudaFree(q->staging));
 check(!diff,"route mismatch");
 check(stock||full||count==2560,"missing host route");
 check(!q->enable||((arm=='P'?q->consumed==0:q->attempt==q->consumed)&&(q->direct?q->d2d==0:q->early==q->d2d)&&q->attempt+q->noMiss+q->skips==1920),"unpaired copies");
 cout<<"DONE "<<key<<" "<<(steps[160]-steps[32])/128e6<<" ms "<<count<<" "<<q->attempt<<endl;
}
int main(int argc,char** argv){
 try{
  check(argc==3,"usage e0 model.gguf cache|full");
  SetErrorMode(SEM_NOGPFAULTERRORBOX|SEM_FAILCRITICALERRORS);
  bool full=string(argv[2])=="full";llama_backend_init();
  auto mp=llama_model_default_params();mp.n_gpu_layers=99;mp.load_mode=LLAMA_LOAD_MODE_NONE;
  llama_model_tensor_buft_override overrides[]={{"\\.ffn_(up|down|gate|gate_up)_(ch|)exps",ggml_backend_cpu_buffer_type()},{nullptr,nullptr}};
  if(!full)mp.tensor_buft_overrides=overrides;
  auto t=now();
  fprintf(stderr,"E31 capture_disabled=%d\n",getenv("GGML_CUDA_DISABLE_GRAPHS")!=nullptr);
  auto model=llama_model_load_from_file(argv[1],mp);check(model!=nullptr,"load failed");
  auto tpl=llama_model_chat_template(model,nullptr);
  fprintf(stderr,"E0 model load ns=%lld, bos=%d, template=%s\n",now()-t,llama_vocab_bos(llama_model_get_vocab(model)),tpl?tpl:"N/A");
  auto hook=(E0Set)GetProcAddress(GetModuleHandleA("llama.dll"),"e0_set");
  cout<<"READY "<<(hook!=nullptr)<<endl;
  string line;
  while(getline(cin,line)){
    if(line=="quit")break;
    istringstream in(line);string key,prompt,kind;char arm;int graph;float share;
    check(bool(in>>key>>prompt>>arm>>share>>graph>>kind),"invalid run");
    check((arm=='R')==full,"wrong placement");
    run(model,hook,key,prompt,arm,share,graph,kind);
  }
  llama_model_free(model);llama_backend_free();
  return 0;
 }catch(const exception&ex){cerr<<"ERROR "<<ex.what()<<endl;return 1;}
}
