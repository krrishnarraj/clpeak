// Packed fp16 is twice the fp32 rate on Volta and Turing.  GeForce from Ampere
// on doubled fp32 and left packed fp16 where it was, so there compute_hp2 reads
// what compute_sp does: 21.2 against 21.1 TFLOPS on an RTX 5060.  The fp16 rates
// above fp32 on those cards are the tensor cores' (wmma.cpp).
//
// compute_hp needs its two chains to get there: on that card one reads 10.6
// TFLOPS and two read 21.1.

#include <cuda_fp16.h>
#include "../../cuda_rocm/kernels/compute_hp.h"
