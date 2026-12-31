MSTRINGIFY(

// Image (texture) bandwidth: each work-item reads 16 float4 pixels of a 2D
// RGBA-float image, by integer coordinates and nearest-neighbour sampling.
// The accumulated sum is written out so that no read is dead code.
//
// The host races the Vulkan backend's walks (*Image walks* in
// include/common/kernel-rules.md).  walk == 0 hands consecutive work-items
// texels consecutive along x, walk == 1 along y, and walk == 2 covers the
// image in TW x TH blocks, row-major within a block.  Every walk covers each
// pixel exactly once, so their rates compare.
//
// The extent and the block are powers of two, passed as log2, so every
// coordinate is a shift and a mask.  The row-major sweep is not spelled as a W
// x 1 block: with the shifts unknown until run time, the block arithmetic left
// over cost Intel's CPU runtime 3.5% there.  No wrap on the pixel index
// either: the host sizes the dispatch so that global size * 16 <= W * H.
__kernel void image_bandwidth_v1(__read_only image2d_t img, __global float* output, int walk,
                                 int logW, int logH, int logTW, int logTH)
{
    int gid   = (int)get_global_id(0);
    int gsize = (int)get_global_size(0);

    sampler_t sampler = CLK_NORMALIZED_COORDS_FALSE |
                        CLK_ADDRESS_CLAMP_TO_EDGE   |
                        CLK_FILTER_NEAREST;

    // Separate loops rather than a select on the coordinate, so no walk
    // carries a branch another's shape would have to pay for.
    float4 sum = (float4)(0.0f);
    if (walk == 0) {
        for (int i = 0; i < 16; i++) {
            int pixel = gid + i * gsize;
            sum += read_imagef(img, sampler, (int2)(pixel & ((1 << logW) - 1), pixel >> logW));
        }
    } else if (walk == 2) {
        int logTile   = logTW + logTH;
        int logTilesX = logW - logTW;
        for (int i = 0; i < 16; i++) {
            int pixel = gid + i * gsize;
            int t  = pixel >> logTile;
            int it = pixel & ((1 << logTile) - 1);
            int x  = ((t & ((1 << logTilesX) - 1)) << logTW) + (it & ((1 << logTW) - 1));
            int y  = ((t >> logTilesX) << logTH) + (it >> logTW);
            sum += read_imagef(img, sampler, (int2)(x, y));
        }
    } else {
        for (int i = 0; i < 16; i++) {
            int pixel = gid + i * gsize;
            sum += read_imagef(img, sampler, (int2)(pixel >> logH, pixel & ((1 << logH) - 1)));
        }
    }
    output[gid] = sum.x + sum.y + sum.z + sum.w;
}

)
