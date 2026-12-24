#pragma once
#include <stdint.h>
struct DRow {
 int ids[8], slots[8], miss, expert1, slot1, skip, used, bytes;
 unsigned long long demand, assigned, planned, done, start, before, copied;
};
struct Packet { int step,expert,slot,bytes; };
struct DLog {
 int ref[160][16][8];
 DRow rows[160][16];
 int calls[16], error;
 int pre[160][16][2]; Packet command;
};
using SetupGPU=void(*)(void*,cudaStream_t,bool,bool,char,Packet*);
