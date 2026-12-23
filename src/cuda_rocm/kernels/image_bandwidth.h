// Image bandwidth: each thread reads 16 RGBA fp32 pixels (IMAGE_FETCH_PER_WI),
// unfiltered, so that the whole image is read once, through the texture units
// and their cache.
//
// Walk 0 gives consecutive threads texels consecutive along x, and walk 1 along
// y.  The second is the first transposed, so each reads every pixel once and
// their rates compare.  The host races them and reports the faster: *Image
// walks* in include/common/kernel-rules.md.

#include "gpu.h"

extern "C" __global__ void image_bandwidth(texture_object_t tex, float *out,
                                           int width, int height, int walk)
{
    int gid   = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int gsize = (int)(gridDim.x * blockDim.x);
    int total = width * height;

    // Two loops rather than one that picks its coordinates, so that neither walk
    // pays for the choice.
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (walk == 0)
    {
        #pragma unroll
        for (int i = 0; i < 16; i++)
        {
            int pixel = (gid + i * gsize) % total;
            float4 v = tex2D<float4>(tex, (float)(pixel % width), (float)(pixel / width));
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
    }
    else
    {
        #pragma unroll
        for (int i = 0; i < 16; i++)
        {
            int pixel = (gid + i * gsize) % total;
            float4 v = tex2D<float4>(tex, (float)(pixel / height), (float)(pixel % height));
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
    }
    out[gid] = sum.x + sum.y + sum.z + sum.w;
}
