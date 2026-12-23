// On Rubin (sm_107) nvcc 13.4 compiles each fetch into a call of the driver's
// __cuda_syscall_bw_do_2d_tex_level rather than a TEX instruction, so a reading
// there measures that routine.

#include "../../cuda_rocm/kernels/image_bandwidth.h"
