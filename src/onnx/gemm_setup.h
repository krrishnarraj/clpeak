#ifndef XPUPEAK_ONNX_GEMM_SETUP_H
#define XPUPEAK_ONNX_GEMM_SETUP_H

// Everything the MatMul ladder (gemm.cpp) and the per-provider shape probe
// (onnx_probe.cpp) share: the variant table, the operand generator, and how
// a resident-operand session is built, bound and driven.  One definition,
// so the probe cannot drift from the graph it is choosing a shape for.  The
// convolution ladder (conv.cpp) builds and drives its session the same way,
// and the other tests take their operands from the same generator.

#include "onnx_model.h"
#include "onnx_session.h"

#include <common/ml/ml_gemm.h>

#include <cstdint>
#include <string>
#include <vector>

struct onnx_ep_info_t;

namespace onnxgemm
{

// Tiny probe dimension: large enough to exercise the same kernels, small
// enough that AOT compilation stays cheap (QNN HTP: 32^3 ~0.3 s against
// 1024^3 tens of seconds, TensorRT 32^3 ~0.8 s vs 64^3 3.6 s).
constexpr int64_t kProbeDim = 32;

// NVFP4's second scale.  A power of two so factoring it out of the block
// scales is exact and the row measures the format rather than an arithmetic
// accident.
constexpr float kNvfp4GlobalScale = 0.125f;

// Width of the seed a chain's live pass runs over (OnnxLiveSeed).
using xpupeak::ml_gemm::kSeedWidth;

struct Variant
{
  int dtype;         // element type of the graph's input/output
  bool qdq;          // build the quantized (DequantizeLinear/MatMul/Q) form
  const char *label;
  // What the row measures, in the vocabulary's words (docs/format-v4.md):
  // the activations' type, the stored weights' where narrower, how they are
  // scaled, and the spelling where a format has two rows.  The numeric-error
  // row of the same label carries the same dims (numeric_error.cpp).
  Dims dims;
  const char *note;  // the row's description; gemm.cpp appends what the run found
  int64_t blockSize; // >0: blocked, one scale per this many elements
  bool nvfp4;        // blocked on *both* operands, with a second scale
  bool conv1x1 = false; // every layer a 1x1 Conv rather than a MatMul
};

// The formats the probe tries, in the order gemm measures and reports them.
// The int8 QDQ rows carry their own unit (ops); everything else is flops.
// The weight-only formats (isWeightOnly) are tried and have no gemm row:
// where the kernel widens the weights, a compute-bound chain spends its time
// on the 16-bit multiply and reads within a few percent of fp16, and where it
// quantizes the activations (the CPU provider's MatMulNBits) it is an int8
// rate, which gemm's int8_qdq row already measures.  The transformer block
// takes their verdict, and with it the fences the probe applies, and
// numeric_error.cpp checks them for the block's rows, whose answer also says
// which of the two the kernel did (OnnxPeak::weightOnlyKernel).
extern const Variant kFpVariants[];
extern const size_t  kFpVariantCount;
extern const Variant kIntVariants[];
extern const size_t  kIntVariantCount;

inline bool isIntVariant(const Variant &v)
{
  return v.dtype == ONNX_DT_INT8 && v.qdq;
}

// Narrow weights against 16-bit activations: blocked, and not NVFP4, whose
// activations are blocked four-bit values too.
inline bool isWeightOnly(const Variant &v)
{
  return v.blockSize > 0 && !v.nvfp4;
}

// The variant of `label`, or null.
const Variant *findVariant(const std::string &label);

// The spelling a format's gemm race picked on a provider -- the int8 chain
// as MatMuls against 1x1 convolutions -- as the winning variant's label,
// recorded by gemm.cpp for numeric_error.cpp, whose one row of the format
// reads that spelling's answer.  Empty where this run's gemm raced nothing
// for the format on that provider.  `peak` is the run's OnnxPeak, so a
// record an earlier run in the same process left is never read.
void noteRaceWinner(const void *peak, const onnx_ep_info_t &ep, const std::string &format,
                    const std::string &label);
std::string raceWinner(const void *peak, const onnx_ep_info_t &ep, const std::string &format);

// Quantization schemes, tried in order until one fuses.  There is no single
// choice that works everywhere: TensorRT rejects unsigned activations and
// demands a zero point of zero, while x86 MLAS without VNNI implements only
// the unsigned form and quietly declines to fuse the signed one.  Trying is
// the only way to know, and the fusion check is what decides.
struct QuantScheme
{
  int actDtype;
  int wDtype;
  const char *name;
};

// int8 has two spellings and no provider takes both.
extern const QuantScheme kInt8Schemes[2];

// Fills `out` (room for two) and returns how many apply to `v`.
size_t schemesFor(const Variant &v, QuantScheme out[2]);

// Which live shapes a variant can be built in, most preferred first.  The
// probe walks this list and keeps the first that builds, runs in the width
// it was given and -- for the quantized rows -- fuses.
std::vector<OnnxLiveShape> liveShapesFor(const Variant &v);

// The shapes the probe kept (OnnxProbeResult::shapes) in the order the row's
// ladder takes them.  A single multiply (NVFP4) takes them as they are:
// result-scaled is the fastest shape wherever it does not fold.  A chain
// takes its live shapes first: result-scaled would be sixteen constant
// multiplies for a folding compiler to work through before the ladder's check
// could catch it -- minutes on QNN -- while the live pass is spread across the
// sixteen.  Result-scaled stays in the list as the last resort, for the rows
// no live shape builds.
std::vector<OnnxLiveShape> ladderShapes(const Variant &v, std::vector<OnnxLiveShape> kept);

// Bytes of operands the model for (variant, D, shape) embeds: what the size
// ladder checks against the memory budget and the protobuf ceiling.  A chain
// of `layers` embeds one more weight matrix per layer after the first, and on
// a live shape a seed and its widening weights in place of the activations.
// `rows` (0: D) is how many rows of activations each layer multiplies, which
// the tall rungs set above D (makeSetup).
uint64_t operandBytes(const Variant &v, int64_t D, OnnxLiveShape shape,
                      int layers = 1, int64_t rows = 0);

// One rows-by-D product (rows 0: D) as the graph holds it between layers:
// codes for the QDQ rows that fuse, fp32 for the ones that cannot and for
// NVFP4's single product, fp16 for the weight-only formats, the row's own
// type otherwise.
uint64_t layerOutputBytes(const Variant &v, int64_t D, int64_t rows = 0);

// Whether a (shape, layers) build enters through a seed (OnnxLiveSeed): chains
// on the live shapes do; a single multiply and a result-scaled chain hold the
// activations whole.
inline bool usesSeed(OnnxLiveShape shape, int layers)
{
  return layers > 1 && shape != OnnxLiveShape::ResultScaled;
}

// Bytes an element, of the types a graph's inputs and outputs have.  The types
// under a byte need onnxElemBytes(), which can express a half.
size_t dtypeSize(int dtype);

// Deterministic values, generated once and reused for inputs and weights.
// Floats land in [-0.5, 0.5) and int8 in [-127, 127]: small magnitudes keep
// fp16 accumulation over a 4096-deep dot product far from overflow, and
// avoid the NaN/denormal slow paths raw random bit patterns would hit.
// `floatScale` multiplies the floating-point values only; the quantized types
// always spend their whole code range.
void fillTensor(std::string &raw, int dtype, int64_t count, uint32_t seed,
                float floatScale = 1.0f);

// Output scale for the QDQ form: four sigma of a K-deep dot product mapped
// onto the widest code the output type has.
float qdqOutputScale(int64_t K, int outDtype);

// One built session with its bound scalar input(s) and reduced output.
struct GemmSetup
{
  OrtSession *session = nullptr;
  bool offDevice = false;     // refused for where it would run, not for what it is
  OrtValue *inVal = nullptr;  // the runtime scalar S
  OrtValue *zaVal = nullptr;  // Add forms only: the runtime zero ZA
  OrtValue *outVal = nullptr; // reduced row, or a probe's whole product
  const char *outName = "Y";  // the graph's output
  std::vector<uint8_t> inBuf, zaBuf, outBuf;
  int outDtype = 0;           // outBuf's element type: fp32, fp16 or bf16
  int64_t outCount = 0;       // its elements: the row's D, or 1 (TwoStep)
  std::string error;

  // Not copyable, and the compiler has to enforce it: inVal and outVal are
  // OrtValues built over inBuf and outBuf, so a copy leaves them pointing at
  // the original's buffers.  Moving is fine -- a moved vector keeps its
  // allocation -- which is why returning one of these by value works and
  // handing back a reference to one does not.
  GemmSetup() = default;
  GemmSetup(const GemmSetup &) = delete;
  GemmSetup &operator=(const GemmSetup &) = delete;
  GemmSetup(GemmSetup &&) = default;
  GemmSetup &operator=(GemmSetup &&) = default;
};

void destroySetup(const OrtRuntime &rt, GemmSetup &g);

// Build model + session + bound tensors for one (variant, D) in `shape`.
// `actDtype`/`wgtDtype` apply to the QDQ form; `reduceInFloat` to the plain
// one.  On failure `error` is set and `session` is null.  `verifyPlacement`
// is onnxCreateSession's: off for the 32-cube probes, on for every rung a
// ladder times.  `view` is how the product is reduced to what leaves
// (OnnxReduceView); `layers` chains that many D x D multiplies in one graph
// (every row but NVFP4, which ignores it).  `rows` (0: D) gives every layer
// that many rows of activations against its D x D weights -- the ladder's
// tall rungs (gemm.cpp); NVFP4's single cube ignores it.
GemmSetup makeSetup(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                    const Variant &v, int64_t D, bool profile,
                    int actDtype, bool reduceInFloat, int wgtDtype,
                    OnnxLiveShape shape, bool verifyPlacement = true,
                    OnnxReduceView view = OnnxReduceView::Rows, int layers = 1,
                    int64_t rows = 0);

// Operands a probe writes for a variant's multiply, [M, K] by [K, N]: raw
// element data in the variant's types, laid out as its graph holds them -- a
// 1x1 convolution's channel-major (onnxActivationDims).
struct ProductOperands
{
  int64_t M = 0, K = 0, N = 0;
  std::string a, b;
  // A scale per block: NVFP4's are E4M3, and a weight-only format's weights
  // have fp16 ones.
  std::string aScales, bScales;
  // QDQ: the graph's three scales.  NVFP4: aScale is the global one.
  float aScale = 1.0f, bScale = 1.0f, cScale = 1.0f;
};

// A variant's multiply as its rate row runs it -- the graph makeSetup() builds
// for one layer in `shape`, with the same session options -- over a probe's
// operands, the whole product handed back (proof.cpp).
GemmSetup makeProductSetup(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                           const Variant &v, const ProductOperands &ops,
                           int actDtype, bool reduceInFloat, int wgtDtype,
                           OnnxLiveShape shape);

// A convolution rate row's graph (onnxResidentConvModel): `channels` in and
// out over a `side`-square map, reduced to one value a channel.
GemmSetup makeConvSetup(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                        int dtype, int64_t channels, int64_t side,
                        int64_t kernel, int64_t stride, bool profile);

// makeProductSetup() for that operator: `x` is
// [1, channels, side, side] and `w` [channels, channels, kernel, kernel].
GemmSetup makeConvProductSetup(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                               int dtype, int64_t channels, int64_t side,
                               int64_t kernel, int64_t stride,
                               const std::string &x, const std::string &w);

// Mean microseconds per Run() over n runs; negative on failure.
double timeRuns(const OrtRuntime &rt, GemmSetup &g, unsigned int n);

// A ladder's size is timed in two steps, each in microseconds and <= 0 where a
// run failed.  First one run, after `warmup` that are not timed (warmAndProbe).
double probeRuns(const OrtRuntime &rt, GemmSetup &g, unsigned int warmup);
// Then the mean of as many as fit a size's time (kLadderSizeBudgetUs) at
// `probeUs` each, or of `forced` where that is not 0.
double batchRuns(const OrtRuntime &rt, const onnx_ep_info_t &ep, GemmSetup &g, double probeUs,
                 unsigned int forced);

} // namespace onnxgemm

#endif // XPUPEAK_ONNX_GEMM_SETUP_H
