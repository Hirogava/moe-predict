#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#define CU_E0(x) do {cudaError_t ec=(x); if(ec!=cudaSuccess){fprintf(stderr,"E0 CUDA %s: %s\n",#x,cudaGetErrorString(ec));abort();}}while(0)
struct Probe {
 uint8_t expert,slot,status,ready; // 1=queued, 2=active veto, 3=intermediate veto
};
struct Timing {cudaEvent_t start,finish,demand;};
struct E0State {
 int step=0,depth=0,width=0,capacity[16]{},queued=0,peak=0,intermediate=0,skips=0;
 bool enable=false,diag=false;
 uint8_t slots[160][16][8]{};
 Probe decisions[160][16][2]{}; // indexed by target
 Timing timing[160][16][2]{};
 cudaEvent_t done[16][2]{};
 int32_t reference[160][16][8]{}, actual[160][16][8]{};
 int counts[160][16]{};
 uint64_t hit=0,miss=0,attempt=0,ready=0,consumed=0,h2d=0,early=0,d2d=0,noMiss=0;
 char* staging=nullptr;
 cudaStream_t extra=nullptr;
 cudaEvent_t reuse=nullptr;
};
using E0Set=void(*)(E0State*);
