#include <hip/hip_runtime.h>

// The vector ALUs' int8 dot product, which differs by arch.  GCN, CDNA and
// RDNA1-2 have the signed v_dot4_i32_i8 (sdot4, by the dot1-insts feature), and
// RDNA3-4 only the mixed-sign v_dot4_i32_iu8 (sudot4, by dot8-insts), which is
// the signed one with both sign flags set.  Neither builtin compiles for a part
// of the other kind.
//
// gfx11 is selected by clang's family macro, so an RDNA3.5 part is covered as it
// appears, and gfx12 by name, since gfx1250 is __GFX12__ too and is no RDNA4
// part.  The parts with neither instruction are left out of this kernel's arch
// group in CMakeLists.txt, and the host reports them Unsupported.
#if defined(__GFX11__) || defined(__gfx1200__) || defined(__gfx1201__)
#define DOT4_I8(x, y, a) __builtin_amdgcn_sudot4(true, (x), true, (y), (a), false)
#else
#define DOT4_I8(x, y, a) __builtin_amdgcn_sdot4((x), (y), (a), false)
#endif
#include "../../cuda_rocm/kernels/compute_int8_dp.h"
