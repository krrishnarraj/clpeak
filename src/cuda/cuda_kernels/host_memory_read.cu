// A coalesced, single-pass block checksum shared by the three memory paths.
#include <stdint.h>

extern "C" __global__ void host_memory_block_sums(const uint32_t *input, uint32_t *sums, unsigned wordsPerBlock)
{
  __shared__ uint32_t warpSums[32];
  const unsigned lane = threadIdx.x % 32;
  const unsigned start = blockIdx.x * wordsPerBlock + threadIdx.x;
  uint32_t sum = 0;

  for (unsigned offset = 0; offset < wordsPerBlock; offset += blockDim.x)
    sum += input[start + offset];
  for (int shift = 16; shift > 0; shift /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, shift);
  if (lane == 0)
    warpSums[threadIdx.x / 32] = sum;
  __syncthreads();

  if (threadIdx.x < 32)
  {
    sum = lane < blockDim.x / 32 ? warpSums[lane] : 0;
    for (int shift = 16; shift > 0; shift /= 2)
      sum += __shfl_down_sync(0xffffffff, sum, shift);
    if (lane == 0)
      sums[blockIdx.x] = sum;
  }
}
