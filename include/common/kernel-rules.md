# The shape of XpuPeak's own kernels

The rules every GPU backend's kernels follow, whatever language they are
written in.  Break one and the row still runs, and reads a wrong number.  Each
rule carries the one measurement that shows it matters.  What a single kernel
does beyond them is in that kernel's own comment, and the budgets kernels
hard-code are constants in `kernel_constants.h`.

| Writing or changing | Read |
|---|---|
| A floating-point compute kernel | *The MAD chain*, *The second float shape* |
| An int32, int24, int16 or int8 compute kernel | *The MAD chain*, *The second integer shape* |
| A bf16 or mixed-precision kernel | the same as fp32: the chain is fp32 between roundings |
| An int8 dot product or a matrix-unit kernel | *Dot products and matrix units* |
| An image bandwidth kernel | *Image walks* |
| A global bandwidth kernel | *Global bandwidth* |
| Racing two shapes, in any kernel | *Which backend races what* |

## The MAD chain

    MAD_4(x, c):  x = x*x + c;  four times over

- **One live value per lane.**  `c` is a per-thread loop invariant, so vector
  width W keeps W+1 values live.  A ping-pong form (`x = c*x + c;
  c = x*c + x`) keeps 2W, and Apple GPUs then issue the same fp32 MADs at half
  rate at widths 5 to 8.
- **One MAD per statement.**  `MAD_16` is 16 MADs, 32 ops: the unit the
  per-work-item budgets count in.
- **128 chain instructions per loop trip** (`MAD_128`).  The trip's own add,
  compare and branch are not counted, and Apple's compilers keep the loop as
  written: an M1 Pro reads 4.45 TFLOPS at 16 a trip and 5.13 at 128.  Three
  kernels stay at 16:
  - 16-wide vectors, already 256 lane-FMAs a trip.  In one longer
    straight-line trip Intel's CPU OpenCL runtime stops vectorising float16
    across work-items, 1962 -> 829 GFLOPS on a Threadripper 3955WX.
  - fp64, whose budget of 512 ops in Vulkan and oneAPI cannot fill a trip of
    128 at width 4.
  - The affine shape below, which gains nothing from depth and costs
    llvmpipe's emulated fp16 26-43%.
- **Squaring, never affine, as the first shape.**  `x = c*x + c` composes:
  two steps are `c*c*x + c*c + c`, so a compiler may halve the loop.  Squaring
  raises the degree, so folding always costs more than it saves.
- **Store `x`, never `c`.**  `c` is loop-invariant, and storing it lets the
  whole chain be removed as dead code.  char and short reach a fixed point
  within a few squarings, which is harmless as long as `x` is what is stored.
- **No two scalar chains start on the same value.**  Equal chains stay equal,
  and a compiler that scalarises vectors drops one, which inflates the reading
  by chains/(chains-1).  A width-W seed already spans A to A+W-1, so chain k
  starts at least W past chain k-1.  Started 1 apart, Vulkan's double2 read
  4/3 high on an RTX 5060.  The rotating integer shape is exempt: it rewrites
  each value from another.

## The second float shape

No one recurrence reaches peak on every GPU, so the float families race two:

| shape | reads | halved by |
|---|---|---|
| `x = x*x + c` | `{x, x, c}` | Intel Alchemist (Xe-HPG), whose mad needs three distinct registers |
| `x = a*x + b`, `a` per lane, four independent chains | three distinct registers | NVIDIA, at one chain; four restore it |

- **`b` is per lane too** (`a + 2`).  A uniform `b` looks free of register
  conflicts in Intel's own listing, and an Arc A380 still reads 4.12 TFLOPS
  with it against 4.81.  Time a shape: a listing does not settle it.
- **The affine shape runs at two sub-group widths** in Vulkan, OpenCL and
  oneAPI.  On Alchemist fp32 wants SIMD16, where each value sits in one
  register bank (4.93-4.98 against 3.92-3.95 TFLOPS in OpenCL on an A380), and
  fp16 wants SIMD32 in Vulkan and OpenCL (9.5 against 4.9).  Vulkan takes its
  pipelines' pinned width and half of it; OpenCL and oneAPI take the
  compiler's choice and 16.
- **The widths race as an `xpupeak::FormRace`** (`form_race.h`), which drops
  only a clear loser: a tie at one vector width does not predict the next.
- **The affine reading is guarded**: more than `MAX_ALT_CHAIN_RATIO` times the
  squaring one is a compiler that folded the chain, and is refused.

## The second integer shape

An integer affine chain may legally be folded, and Apple's OpenCL compiler
does fold it: int16, char16 and short16 came back 15.5x high.  So the integer
families' second shape rotates the multiplier through the other accumulators:

    x_k = x_k * x_(k+1) + c

It reads three distinct registers and stays quadratic, so there is no closed
form to fold to.  The same ratio guard applies.

## Which backend races what

| backend | races |
|---|---|
| Vulkan, OpenCL | squaring, and the second shape at two sub-group widths |
| oneAPI | the same, and a uniform-`b` affine chain at 128 a trip: its loops are pinned rolled, where depth pays |
| WebGPU | both shapes, and for floats two spellings of the mad, `fma()` and `a*b + c`, one of which Dawn over D3D12 runs at half rate.  It cannot pin a sub-group width |
| Metal | both shapes; it never runs on Alchemist |
| CUDA, ROCm | squaring alone.  Each has one vendor, and a race doubles the test's time.  NVIDIA is at peak with it.  AMD's second shape has not been measured: measure it before adding a race |

Every race reports the fastest.

## Dot products and matrix units

- **An int8 dot product step is two dots into a pair of accumulators that feed
  each other**, 512 steps a work-item whatever the chain count.  Another shape
  silently reports a wrong number.  The comment at the top of
  `src/vulkan/shaders/dp4a_chain.glsl` says why; Vulkan and WebGPU also race
  four accumulators in a cycle.
- **A matrix-unit chain keeps every tile live and distinct.**  Why, and how,
  is beside each: `src/vulkan/shaders/coopmat_chain.glsl` for cooperative
  matrix, the WMMA, MFMA and joint_matrix kernels for theirs.

## Image walks

- **Never read through a sampler the shader compiler cannot see.**  Vulkan
  binds a `VkSampler` at dispatch, so the texture unit resolves filter and
  address mode on every request: a Mali G615 reads 6.25 GBPS so, and 14.4
  through OpenCL.  Use `texelFetch`.  Metal's `constexpr sampler`, OpenCL's
  inline `sampler_t`, CUDA's point-filter descriptor and SYCL's unsampled
  `read()` are known when compiled, and cost nothing.  The filtered rate is
  another quantity, with its own row: Metal's `texture-sample`.
- **Race the walk's order.**  The image's memory layout is the driver's choice
  and no API shows it.
  - Two 1D runs, along x and along y.  A block-linear surface wants the second
    where a linear one wants the first: 270 against 419 GBPS on an RTX 5060
    through CUDA.
  - Two blocked walks, 2x2 and 16x16, where consecutive lanes cover a 2D
    block.  A 1D run of either direction wastes half of every line of a
    swizzled surface: 7.29 against 14.9 GBPS on the Mali.  Both sizes run,
    because Mali peaks at 16x16 and Apple at 2x2.
- **Every coordinate is a shift and a mask.**  Extent and block are powers of
  two.  A divide by a run-time value is a long sequence on a GPU without an
  integer divider, Intel's among them.
- **No ratio guard.**  Every walk reads every pixel once, so none can flatter.
- Vulkan, OpenCL, oneAPI and WebGPU race all four walks.  CUDA, ROCm and Metal
  race the two 1D ones, which leaves Metal at 160 GBPS on an M1 Pro where
  Vulkan's blocked walk reaches 176.

## Global bandwidth

One walk, not raced: each work-group reads its own contiguous block of
`FETCH_PER_WI * local_size` elements (`_local_offset`).  The other, a sweep
that strides the whole grid (`_global_offset`), never won by more than 0.6% on
any device measured, and lost up to 9.5% on CPU runtimes.

OpenCL alone times both, as the canary: `--verbose` prints the two rates.  If
a device shows the grid stride ahead by a real margin, port it to the others.

The buffer's size is the working-set rule's: `src/common/AGENTS.md`.
