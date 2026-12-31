#pragma once
// mma_chains.cuh for an fp16 accumulator: a thread's share of the m16n8 tile is
// 4 fp16, which is two registers a chain.
//
//   MMA_8_ACCUMULATORS_F16;
//   for (...)
//       asm(MMA_8_CHAINS_F16("mma.sync...", "{%20,%21}", "")
//           : MMA_8_OUTPUTS_F16
//           : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1));
//   MMA_FOLD_AND_STORE_F16(out);

#include <cuda_fp16.h>
#include "mma_chains.cuh"

#define MMA_8_ACCUMULATORS_F16                                        \
    unsigned int c00=0,c01=0, c10=0,c11=0, c20=0,c21=0, c30=0,c31=0,  \
                 c40=0,c41=0, c50=0,c51=0, c60=0,c61=0, c70=0,c71=0

// The asm block's outputs, %0..%15.
#define MMA_8_OUTPUTS_F16                      \
    "+r"(c00),"+r"(c01), "+r"(c10),"+r"(c11),  \
    "+r"(c20),"+r"(c21), "+r"(c30),"+r"(c31),  \
    "+r"(c40),"+r"(c41), "+r"(c50),"+r"(c51),  \
    "+r"(c60),"+r"(c61), "+r"(c70),"+r"(c71)

// Its text.  A is %16..%19, and B and TAIL number from %20.
#define MMA_8_CHAINS_F16(INSTR, B, TAIL)                         \
    MMA_CHAIN(INSTR, "{%0,%1}",   "{%16,%17,%18,%19}", B, TAIL)  \
    MMA_CHAIN(INSTR, "{%2,%3}",   "{%16,%17,%18,%19}", B, TAIL)  \
    MMA_CHAIN(INSTR, "{%4,%5}",   "{%16,%17,%18,%19}", B, TAIL)  \
    MMA_CHAIN(INSTR, "{%6,%7}",   "{%16,%17,%18,%19}", B, TAIL)  \
    MMA_CHAIN(INSTR, "{%8,%9}",   "{%16,%17,%18,%19}", B, TAIL)  \
    MMA_CHAIN(INSTR, "{%10,%11}", "{%16,%17,%18,%19}", B, TAIL)  \
    MMA_CHAIN(INSTR, "{%12,%13}", "{%16,%17,%18,%19}", B, TAIL)  \
    MMA_CHAIN(INSTR, "{%14,%15}", "{%16,%17,%18,%19}", B, TAIL)

// Every chain live, as MMA_FOLD_AND_STORE has it: the sum of all 32 fp16 values
// a thread holds, in fp32.
#define MMA_FOLD_AND_STORE_F16(out)                                             \
    do                                                                          \
    {                                                                           \
        unsigned int regs[16] = { c00,c01, c10,c11, c20,c21, c30,c31,           \
                                  c40,c41, c50,c51, c60,c61, c70,c71 };         \
        float s = 0.0f;                                                         \
        _Pragma("unroll")                                                       \
        for (int j = 0; j < 16; j++)                                            \
        {                                                                       \
            __half lo = __ushort_as_half((unsigned short)(regs[j] & 0xffffu));  \
            __half hi = __ushort_as_half((unsigned short)(regs[j] >> 16));      \
            s += __half2float(lo) + __half2float(hi);                           \
        }                                                                       \
        out[blockIdx.x * blockDim.x + threadIdx.x] = s;                         \
    } while (0)
