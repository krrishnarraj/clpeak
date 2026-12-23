// Bandwidth of the memory a block shares (__shared__; AMD's LDS): 64 times over
// (LMEM_REPS), each thread writes its own slot and reads its neighbour's, with a
// barrier after each, which is two accesses of the vector's width.

#include "gpu.h"

extern "C" __global__ void local_bandwidth_v1(float *out)
{
    __shared__ float scratch[256];
    unsigned int lid   = threadIdx.x;
    unsigned int lsize = blockDim.x;
    unsigned int gid   = blockIdx.x * lsize + lid;
    unsigned int next  = (lid + 1u) % lsize;

    float sum = (float)gid;
    #pragma unroll 1
    for (int i = 0; i < 64; i++)
    {
        scratch[lid] = sum;
        __syncthreads();
        sum = scratch[next];
        __syncthreads();
    }
    out[gid] = sum;
}

extern "C" __global__ void local_bandwidth_v2(float *out)
{
    __shared__ float2 scratch[256];
    unsigned int lid   = threadIdx.x;
    unsigned int lsize = blockDim.x;
    unsigned int gid   = blockIdx.x * lsize + lid;
    unsigned int next  = (lid + 1u) % lsize;

    float2 sum = make_float2((float)gid, (float)(gid + 1u));
    #pragma unroll 1
    for (int i = 0; i < 64; i++)
    {
        scratch[lid] = sum;
        __syncthreads();
        sum = scratch[next];
        __syncthreads();
    }
    out[gid] = sum.x + sum.y;
}

extern "C" __global__ void local_bandwidth_v4(float *out)
{
    __shared__ float4 scratch[256];
    unsigned int lid   = threadIdx.x;
    unsigned int lsize = blockDim.x;
    unsigned int gid   = blockIdx.x * lsize + lid;
    unsigned int next  = (lid + 1u) % lsize;

    float4 sum = make_float4((float)gid,     (float)(gid + 1u),
                             (float)(gid + 2u), (float)(gid + 3u));
    #pragma unroll 1
    for (int i = 0; i < 64; i++)
    {
        scratch[lid] = sum;
        __syncthreads();
        sum = scratch[next];
        __syncthreads();
    }
    out[gid] = sum.x + sum.y + sum.z + sum.w;
}
