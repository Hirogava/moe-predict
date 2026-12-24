#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#define CU_E0(x) do {cudaError_t ec=(x); if(ec!=cudaSuccess){fprintf(stderr,"E0 CUDA %s: %s\n",#x,cudaGetErrorString(ec));abort();}}while(0)
struct E0Event {
 int step,layer,hit,miss,id,ready,bytes,skip;
 long long planNs=0;
 long long hostStart,hostEnd;
 cudaEvent_t start,finish,requested,copyStart,copyEnd;
};
struct E0State {
 int step=0;
 bool enable=false,diag=false,protect=false,direct=false;
 int slot=-1, skips=0;
 uint8_t slots[160][16][8]{};
 int32_t decisions[160][16][2]{};
 cudaEvent_t copyBeg[16][3]{},copyEnd[16][3]{};
 int32_t reference[160][16][8]{}, actual[160][16][8]{};
 int counts[160][16]{};
 int pending=-1,pLayer=-1;
 size_t offsets[4]{};
 uint64_t hit=0,miss=0,attempt=0,ready=0,consumed=0,h2d=0,early=0,d2d=0,noMiss=0;
 char* staging=nullptr;
 cudaStream_t extra=nullptr;
 cudaEvent_t done=nullptr,reuse=nullptr;
 E0Event rec[160][16]{};
};
using E0Set=void(*)(E0State*);
