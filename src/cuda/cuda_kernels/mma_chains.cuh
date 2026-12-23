#pragma once
// The loop shared by the tensor-core kernels that accumulate in fp32 over an
// m16n8 tile: eight chains of one instruction, and the fold that keeps them
// live.  A kernel brings the instruction, its operands and their bits:
//
//   MMA_8_ACCUMULATORS;
//   for (...)
//       asm(MMA_8_CHAINS("mma.sync...", "{%36,%37}", "")
//           : MMA_8_OUTPUTS
//           : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1));
//   MMA_FOLD_AND_STORE(out);
//
// Eight independent chains, so that the issue rate sets the pace and not one
// chain's latency.  They are one asm block, and not a volatile one, so that
// ptxas may interleave them: volatile blocks are emitted in order, which would
// undo the independence.

// Chain i's accumulators, ci0..ci3: a thread's share of the tile, 128 fp32
// over 32 threads.  Named scalars, since an array in their place changes the
// registers the loop is given.
#define MMA_8_ACCUMULATORS          \
    float c00=0,c01=0,c02=0,c03=0,  \
          c10=0,c11=0,c12=0,c13=0,  \
          c20=0,c21=0,c22=0,c23=0,  \
          c30=0,c31=0,c32=0,c33=0,  \
          c40=0,c41=0,c42=0,c43=0,  \
          c50=0,c51=0,c52=0,c53=0,  \
          c60=0,c61=0,c62=0,c63=0,  \
          c70=0,c71=0,c72=0,c73=0

// The asm block's outputs, %0..%31.
#define MMA_8_OUTPUTS                         \
    "+f"(c00),"+f"(c01),"+f"(c02),"+f"(c03),  \
    "+f"(c10),"+f"(c11),"+f"(c12),"+f"(c13),  \
    "+f"(c20),"+f"(c21),"+f"(c22),"+f"(c23),  \
    "+f"(c30),"+f"(c31),"+f"(c32),"+f"(c33),  \
    "+f"(c40),"+f"(c41),"+f"(c42),"+f"(c43),  \
    "+f"(c50),"+f"(c51),"+f"(c52),"+f"(c53),  \
    "+f"(c60),"+f"(c61),"+f"(c62),"+f"(c63),  \
    "+f"(c70),"+f"(c71),"+f"(c72),"+f"(c73)

// Its text, one INSTR per chain.  A is %32..%35 for all of them.  B, and TAIL,
// what follows the accumulator (a sparse A's metadata, block scales; "" for
// neither), are the kernel's own and number from %36.
#define MMA_CHAIN(INSTR, C, B, TAIL) \
    INSTR " " C ", {%32,%33,%34,%35}, " B ", " C TAIL ";\n"

#define MMA_8_CHAINS(INSTR, B, TAIL)                 \
    MMA_CHAIN(INSTR, "{%0,%1,%2,%3}",     B, TAIL)   \
    MMA_CHAIN(INSTR, "{%4,%5,%6,%7}",     B, TAIL)   \
    MMA_CHAIN(INSTR, "{%8,%9,%10,%11}",   B, TAIL)   \
    MMA_CHAIN(INSTR, "{%12,%13,%14,%15}", B, TAIL)   \
    MMA_CHAIN(INSTR, "{%16,%17,%18,%19}", B, TAIL)   \
    MMA_CHAIN(INSTR, "{%20,%21,%22,%23}", B, TAIL)   \
    MMA_CHAIN(INSTR, "{%24,%25,%26,%27}", B, TAIL)   \
    MMA_CHAIN(INSTR, "{%28,%29,%30,%31}", B, TAIL)

// Fold every chain into the first and store it, so that all eight are live: the
// compiler drops one that is not, and the host still counts it.
#define MMA_FOLD_AND_STORE(out)                                         \
    do                                                                  \
    {                                                                   \
        c00 += c10+c20+c30+c40+c50+c60+c70;                             \
        c01 += c11+c21+c31+c41+c51+c61+c71;                             \
        c02 += c12+c22+c32+c42+c52+c62+c72;                             \
        c03 += c13+c23+c33+c43+c53+c63+c73;                             \
        unsigned int base = blockIdx.x * 16u * 8u + threadIdx.x * 4u;   \
        out[base + 0] = c00;                                            \
        out[base + 1] = c01;                                            \
        out[base + 2] = c02;                                            \
        out[base + 3] = c03;                                            \
    } while (0)
