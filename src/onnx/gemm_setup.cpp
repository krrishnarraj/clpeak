#ifdef ENABLE_ONNX

#include "gemm_setup.h"

#include "onnx_peak.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>

namespace onnxgemm
{

using xpupeak::Dim;
using xpupeak::DType;
namespace dim = xpupeak::dim;

const Variant kFpVariants[] = {
    {ONNX_DT_FLOAT, false, "fp32", {{Dim::Dtype, DType::Fp32}},
     "Full 32-bit precision, unless the numeric-error row says otherwise.",
     0, false},
    {ONNX_DT_FLOAT16, false, "fp16", {{Dim::Dtype, DType::Fp16}},
     "fp16 operands.", 0, false},
    {ONNX_DT_BFLOAT16, false, "bf16", {{Dim::Dtype, DType::Bf16}},
     "bf16 operands.", 0, false},
    {ONNX_DT_FLOAT8E4M3FN, true, "fp8_e4m3",
     {{Dim::Dtype, DType::Fp8E4m3}, {Dim::Quant, dim::Quant::Qdq}},
     "fp8 e4m3 activations and weights, quantized in and out.",
     0, false},
    {ONNX_DT_FLOAT8E5M2, true, "fp8_e5m2",
     {{Dim::Dtype, DType::Fp8E5m2}, {Dim::Quant, dim::Quant::Qdq}},
     "fp8 e5m2 activations and weights, quantized in and out.",
     0, false},
    {ONNX_DT_FLOAT4E2M1, true, "fp4_e2m1",
     {{Dim::Dtype, DType::Fp4E2m1}, {Dim::Quant, dim::Quant::Qdq}},
     "fp4 e2m1 activations and weights, one scale per tensor, quantized in "
     "and out.",
     0, false},
    // An E4M3 scale for every 16 values along the reduction axis and one for
    // the tensor; the one row with four-bit values in blocks on both sides of
    // the multiply.  gemm.cpp says why it is not chained.
    {ONNX_DT_FLOAT4E2M1, false, "nvfp4", {{Dim::Dtype, DType::Nvfp4}},
     "NVFP4 on both operands, 4-bit values with an fp8 scale per 16; one "
     "multiply per dispatch, not a chain.",
     /*blockSize=*/16, /*nvfp4=*/true},
    // The weight-only formats: probed, with no gemm row (gemm_setup.h says
    // why).  They are the transformer block's stored widths.
    {ONNX_DT_INT4, false, "int4_weight",
     {{Dim::Dtype, DType::Fp16}, {Dim::Weights, DType::Int4}, {Dim::Quant, dim::Quant::Block}},
     "4-bit integer weights in blocks of 32 against 16-bit "
     "activations.",
     /*blockSize=*/32, false},
    {ONNX_DT_INT8, false, "int8_weight",
     {{Dim::Dtype, DType::Fp16}, {Dim::Weights, DType::Int8}, {Dim::Quant, dim::Quant::Block}},
     "8-bit integer weights in blocks of 32 against 16-bit "
     "activations.",
     /*blockSize=*/32, false},
};
const size_t kFpVariantCount = sizeof(kFpVariants) / sizeof(kFpVariants[0]);

// The int8 chain twice, its layers as MatMuls and again as 1x1
// convolutions -- the same multiply-accumulates in the operator NPU
// compilers were first tuned for, and not a detail on most providers -- and
// one reading of the faster (gemm.cpp), whose form says which.  QNN's HTP ran it at 38 TOPS against
// 35 for the MatMul spelling, and through ONNX Runtime 1.24.4's built-in QNN
// at 36 against 5 -- its FullyConnected int8 path is the slow one.
// TensorRT on an RTX 5060 read 142 against 135, and ONNX Runtime's CPU
// provider 4-6% more on an M1 Pro.  On a Zen 2 Threadripper the two read
// the same, 1.84 and 1.85 TOPS, with the calling thread on a core of its
// own (onnx_threads.h).  Sharing a core with a pool thread costs the MatMul
// spelling half its rate there (0.95) and the convolution a seventh (1.59).
// The fp16 chain was measured the same way and lost or tied on every
// provider tried (QNN's HTP and Adreno, the Neural Engine, the CPU), so it
// has no row.  Neither do activations four times taller than the layers: on
// those providers they gained fp16 nothing and cost the HTP's int8 seven
// eighths of its rate.  Every chain's ladder tries taller activations
// against narrower layers instead, and only where its wider square layers
// fell off (gemm.cpp, kTallCliffShare) -- which is where they paid, 27% on
// an Arc A380's fp16.
const Variant kIntVariants[] = {
    {ONNX_DT_INT8, true, "int8_qdq",
     {{Dim::Dtype, DType::Int8}, {Dim::Quant, dim::Quant::Qdq}, {Dim::Form, "matmul"}},
     "int8 activations and weights, the layers MatMuls.",
     0, false},
    {ONNX_DT_INT8, true, "int8_qdq_conv1x1",
     {{Dim::Dtype, DType::Int8}, {Dim::Quant, dim::Quant::Qdq}, {Dim::Form, "conv1x1"}},
     "int8 activations and weights, the layers 1x1 convolutions.",
     0, false, /*conv1x1=*/true},
};
const size_t kIntVariantCount = sizeof(kIntVariants) / sizeof(kIntVariants[0]);

const Variant *findVariant(const std::string &label)
{
  for (size_t i = 0; i < kFpVariantCount; i++)
    if (label == kFpVariants[i].label)
      return &kFpVariants[i];
  for (size_t i = 0; i < kIntVariantCount; i++)
    if (label == kIntVariants[i].label)
      return &kIntVariants[i];
  return nullptr;
}

// int8 has two spellings and no provider takes both.  The float8 formats have
// one: activations and weights share the type, and there is no signed/unsigned
// question because they are signed floats.
static const QuantScheme kInt8Schemes[] = {
    {ONNX_DT_INT8, ONNX_DT_INT8, "signed activations"},    // TensorRT, ARM
    {ONNX_DT_UINT8, ONNX_DT_INT8, "unsigned activations"}, // x86 without VNNI
};

size_t schemesFor(const Variant &v, QuantScheme out[2])
{
  if (v.nvfp4)
  {
    out[0] = {v.dtype, v.dtype, "both operands blocked, with a global scale"};
    return 1;
  }
  if (v.blockSize > 0)
  {
    // Weight-only has no activation type to choose: the activations are fp16
    // and only the weights are narrow.
    out[0] = {ONNX_DT_FLOAT16, v.dtype, "16-bit activations against blocked weights"};
    return 1;
  }
  if (v.dtype == ONNX_DT_INT8)
  {
    out[0] = kInt8Schemes[0];
    out[1] = kInt8Schemes[1];
    return 2;
  }
  out[0] = {v.dtype, v.dtype, "matching activations and weights"};
  return 1;
}

// (run, provider's device, format) -> the winning variant's label.
static std::mutex g_winnerMutex;
static std::map<std::string, std::string> g_winners;

static std::string winnerKey(const void *peak, const onnx_ep_info_t &ep, const std::string &format)
{
  return std::to_string((uintptr_t)peak) + '\x1f' + onnxDeviceKey(ep) + '\x1f' + format;
}

void noteRaceWinner(const void *peak, const onnx_ep_info_t &ep, const std::string &format,
                    const std::string &label)
{
  std::lock_guard<std::mutex> lk(g_winnerMutex);
  g_winners[winnerKey(peak, ep, format)] = label;
}

std::string raceWinner(const void *peak, const onnx_ep_info_t &ep, const std::string &format)
{
  std::lock_guard<std::mutex> lk(g_winnerMutex);
  auto it = g_winners.find(winnerKey(peak, ep, format));
  return it == g_winners.end() ? std::string() : it->second;
}

std::vector<OnnxLiveShape> liveShapesFor(const Variant &v)
{
  // Result-scaled first everywhere: it is the fastest shape on a provider
  // that does not fold (a live operand costs a pass, and on the ANE compiles
  // to a ~20% slower program), so it is what most devices should measure.
  // The live forms follow as fallbacks the ladder drops to only when the
  // result-scaled ladder is caught folding -- which happens on the vendor
  // compilers (QNN, OpenVINO GPU/NPU) and nowhere else observed.
  //
  // NVFP4 and the float8/float4 QDQ rows have no live fallback: their
  // activations are quantized codes whose dequantize must sit directly
  // against the matmul to fuse, Add has no float8/float4 type constraint,
  // and the one provider that runs them (TensorRT) does not fold, so the
  // timing guard is their only backstop.
  if (v.nvfp4 || (v.qdq && !onnxQdqFusionIsLegal(v.dtype)))
    return {OnnxLiveShape::ResultScaled};

  // int8 QDQ fallbacks: the quantized add (a quantized node unit, which a
  // QDQ-only backend accepts where it refuses a bare int8 Add), then the
  // bare add, then the block's float-scale-and-quantize shape.
  if (v.qdq)
    return {OnnxLiveShape::ResultScaled, OnnxLiveShape::QdqAdd0,
            OnnxLiveShape::Add0, OnnxLiveShape::OperandScaled};

  // Plain floats and the weight-only formats: scale the fp operand as the
  // fallback.
  return {OnnxLiveShape::ResultScaled, OnnxLiveShape::OperandScaled};
}

std::vector<OnnxLiveShape> ladderShapes(const Variant &v, std::vector<OnnxLiveShape> kept)
{
  if (!v.nvfp4)
    std::stable_partition(kept.begin(), kept.end(),
                          [](OnnxLiveShape s) { return s != OnnxLiveShape::ResultScaled; });
  return kept;
}

uint64_t operandBytes(const Variant &v, int64_t D, OnnxLiveShape shape,
                      int layers, int64_t rows)
{
  if (v.nvfp4)
  {
    const uint64_t elems = (uint64_t)D * (uint64_t)D;
    return 2ull * (onnxElemBytes(ONNX_DT_FLOAT4E2M1, (int64_t)elems) +
                   elems / (uint64_t)v.blockSize);
  }
  // One weight matrix of `rows` x D in the row's weight encoding, scales
  // included.
  auto weights = [&](int64_t rows) {
    const uint64_t elems = (uint64_t)rows * (uint64_t)D;
    uint64_t bytes = onnxElemBytes(v.dtype, (int64_t)elems);
    if (v.blockSize > 0)
      bytes += elems / (uint64_t)v.blockSize * 2ull;
    return bytes;
  };
  // The activations the graph holds: the first layer's whole, or a seed plus
  // the weights that widen it.  Weight-only formats hold them in fp16, and the
  // float-scaled QDQ form as fp32 values rather than codes.
  const bool seeded = usesSeed(shape, layers);
  const int64_t cols = seeded ? std::min(kSeedWidth, D) : D;
  const int64_t actElems = (rows > 0 ? rows : D) * cols;
  uint64_t act = onnxElemBytes(v.dtype, actElems);
  if (v.blockSize > 0)
    act = (uint64_t)actElems * 2ull;
  else if (v.qdq && shape == OnnxLiveShape::OperandScaled)
    act = (uint64_t)actElems * 4ull;
  if (seeded)
    act += weights(cols);
  return act + (uint64_t)layers * weights(D);
}

uint64_t layerOutputBytes(const Variant &v, int64_t D, int64_t rows)
{
  const uint64_t elems = (uint64_t)(rows > 0 ? rows : D) * (uint64_t)D;
  // A QDQ type QLinearMatMul cannot carry keeps its products as the fp32 a
  // DequantizeLinear hands the multiply.
  if (v.nvfp4 || (v.qdq && !onnxQdqFusionIsLegal(v.dtype)))
    return elems * 4;
  if (v.blockSize > 0)
    return elems * 2;
  return onnxElemBytes(v.dtype, (int64_t)elems);
}

size_t dtypeSize(int dtype)
{
  switch (dtype)
  {
  case ONNX_DT_FLOAT:
    return 4;
  case ONNX_DT_FLOAT16:
  case ONNX_DT_BFLOAT16:
    return 2;
  default:
    return 1; // int8 / uint8 / float8
  }
}

void fillTensor(std::string &raw, int dtype, int64_t count, uint32_t seed,
                float floatScale)
{
  uint32_t s = seed;
  // assign, not resize: the sub-byte types write one nibble at a time over
  // whatever is already there, so the buffer has to start at zero.
  raw.assign((size_t)onnxElemBytes(dtype, count), '\0');
  float *f = reinterpret_cast<float *>(&raw[0]);
  uint16_t *h = reinterpret_cast<uint16_t *>(&raw[0]);
  for (int64_t i = 0; i < count; i++)
  {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    float v = (float)(s >> 8) / 16777216.0f - 0.5f; // [-0.5, 0.5)
    switch (dtype)
    {
    case ONNX_DT_FLOAT:
      f[i] = v * floatScale;
      break;
    case ONNX_DT_FLOAT16:
      h[i] = xpupeak::floatToHalf(v * floatScale);
      break;
    case ONNX_DT_BFLOAT16:
      h[i] = xpupeak::floatToBf16(v * floatScale);
      break;
    // Quantized types all store a value already spread over [-1, 1], so the
    // dequantized operands match whatever the format's rounding leaves of
    // them and nothing else differs between the rows.
    default:
      onnxStoreQuantElem(&raw[0], i, dtype, v * 2.0f);
      break;
    }
  }
}

float qdqOutputScale(int64_t K, int outDtype)
{
  // Each dequantized product is a pair of values in [-1, 1], so a K-deep dot
  // product has standard deviation sqrt(K)/3; four sigma keeps nearly every
  // output inside the widest code without compressing the useful range into
  // a handful of codes.  For the 8-bit types that code is 127 -- float8
  // reaches further but its precision is scale-invariant, so the choice does
  // not matter and the established figures stay comparable.  Float4 tops out
  // at 6, and using 127 there would saturate almost every value it was
  // handed.
  const double top = (outDtype == ONNX_DT_FLOAT4E2M1) ? 6.0 : 127.0;
  return (float)(4.0 * std::sqrt((double)K) / 3.0 / top);
}

void destroySetup(const OrtRuntime &rt, GemmSetup &g)
{
  if (g.inVal)
    rt.api->ReleaseValue(g.inVal);
  if (g.zaVal)
    rt.api->ReleaseValue(g.zaVal);
  if (g.outVal)
    rt.api->ReleaseValue(g.outVal);
  if (g.session)
    rt.api->ReleaseSession(g.session);
  g.inVal = nullptr;
  g.zaVal = nullptr;
  g.outVal = nullptr;
  g.session = nullptr;
  g.inBuf.clear();
  g.inBuf.shrink_to_fit();
  g.zaBuf.clear();
  g.zaBuf.shrink_to_fit();
  g.outBuf.clear();
  g.outBuf.shrink_to_fit();
  // `error` is deliberately left intact: callers tear a failed setup down
  // and then report its message.
}

// How a model is driven once built.  Shared by every model shape here: they
// differ in what they compute and agree entirely on this.
struct Drive
{
  int sDtype = ONNX_DT_FLOAT;   // the runtime scalar's element type
  int outDtype = ONNX_DT_FLOAT; // the output's
  // Nonzero only for the Add forms, whose activations take a second runtime
  // input: the type of that zero, and the code it is (onnxLiveZero).
  int zaDtype = 0;
  uint8_t zero = 0;
  bool keepQdqUnfused = false; // onnxCreateSession's
};

// The plain and QDQ models' (onnxResidentMatMulModel,
// onnxResidentQdqMatMulModel).
static Drive driveFor(const Variant &v, int actDtype, bool reduceInFloat,
                      int wgtDtype, OnnxLiveShape shape)
{
  Drive d;
  // Anything QLinearMatMul cannot carry must not be fused into it.
  d.keepQdqUnfused = v.qdq && (!onnxQdqFusionIsLegal(actDtype) ||
                               !onnxQdqFusionIsLegal(wgtDtype));
  // The QDQ graph reduces in float, and so does a plain one whose reduction
  // had to be cast; otherwise the tail keeps the matmul's dtype.  The scalar
  // follows the operand it scales: the matmul's own dtype when it scales
  // the operand, the tail's when it scales the result.
  d.outDtype = (v.qdq || reduceInFloat) ? ONNX_DT_FLOAT : v.dtype;
  d.sDtype = v.qdq ? ONNX_DT_FLOAT
             : (shape == OnnxLiveShape::OperandScaled) ? v.dtype
                                                       : d.outDtype;
  // Second input exists exactly when the QDQ model builds an Add form.
  if (v.qdq && (shape == OnnxLiveShape::Add0 || shape == OnnxLiveShape::QdqAdd0))
  {
    d.zaDtype = actDtype;
    d.zero = onnxLiveZero(actDtype, shape);
  }
  return d;
}

// Create the session and bind the runtime scalar(s) and the output, of
// `outDims` (a rate graph's reduced row: onnxReducedDims).
static void finishSetup(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                        GemmSetup &g, const std::string &modelBytes,
                        const Drive &d, const OnnxDims &outDims, bool profile,
                        bool verifyPlacement)
{
  int64_t outCount = 1;
  for (int64_t n : outDims)
    outCount *= n;
  // Every model here holds its operands as constants and needs ORT's own
  // folding held off: the result-scaled form is otherwise evaluated once at
  // load time, and the live forms still carry a constant weight dequantize
  // that would be baked into full-width weights.
  auto ses = onnxCreateSession(rt, ep, modelBytes,
                               /*keepConstantsUnfolded=*/true, profile,
                               d.keepQdqUnfused, verifyPlacement);
  if (!ses.session)
  {
    g.error = ses.error;
    g.offDevice = ses.offDevice;
    return;
  }
  g.session = ses.session;

  {
    // Exactly one, in the scalar's own width.  Where S scales the operand
    // this keeps every value the multiply sees identical to the constant
    // form's; where it scales the result it exists only so the graph
    // depends on something supplied at run time.  A compiler cannot know
    // the value, so it cannot fold on it.
    std::string one = onnxFloatScalar(1.0f, d.sDtype);
    g.inBuf.assign(one.begin(), one.end());
  }
  g.outBuf.assign((size_t)outCount * dtypeSize(d.outDtype), 0);
  g.outDtype = d.outDtype;
  g.outCount = outCount;

  OrtMemoryInfo *mi = nullptr;
  OrtStatus *st = rt.api->CreateCpuMemoryInfo(OrtDeviceAllocator,
                                              OrtMemTypeDefault, &mi);
  if (st)
  {
    g.error = onnxStatusText(rt, st);
    destroySetup(rt, g);
    return;
  }

  if (d.zaDtype)
  {
    // The code that adds nothing: the activations come back bit-identical,
    // so the values -- and the fusion pattern -- are unchanged, and only the
    // load-time folding becomes impossible.
    g.zaBuf.assign(1, d.zero);
    st = rt.api->CreateTensorWithDataAsOrtValue(
        mi, g.zaBuf.data(), g.zaBuf.size(), nullptr, 0,
        (ONNXTensorElementDataType)d.zaDtype, &g.zaVal);
  }
  if (!st)
    st = rt.api->CreateTensorWithDataAsOrtValue(
        mi, g.inBuf.data(), g.inBuf.size(), nullptr, 0,
        (ONNXTensorElementDataType)d.sDtype, &g.inVal);
  if (!st)
    st = rt.api->CreateTensorWithDataAsOrtValue(
        mi, g.outBuf.data(), g.outBuf.size(), outDims.data(), outDims.size(),
        (ONNXTensorElementDataType)d.outDtype, &g.outVal);
  rt.api->ReleaseMemoryInfo(mi);
  if (st)
  {
    g.error = onnxStatusText(rt, st);
    destroySetup(rt, g);
  }
}

// NVFP4's (onnxResidentNvfp4MatMulModel): fp32 at both ends, and a Q/DQ
// pattern no integer operator carries.
static const Drive kNvfp4Drive = {ONNX_DT_FLOAT, ONNX_DT_FLOAT, 0, 0, /*keepQdqUnfused=*/true};

// The weight-only formats' (onnxResidentWeightOnlyMatMulModel): fp16 at both
// ends.
static const Drive kWeightOnlyDrive = {ONNX_DT_FLOAT16, ONNX_DT_FLOAT16};

GemmSetup makeSetup(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                    const Variant &v, int64_t D, bool profile,
                    int actDtype, bool reduceInFloat, int wgtDtype,
                    OnnxLiveShape shape, bool verifyPlacement,
                    OnnxReduceView view, int layers, int64_t rows)
{
  GemmSetup g;
  std::string modelBytes;
  // What leaves: one value per output column, or TwoStep's one in all.  A
  // convolution reduces its 4-D product in no view.
  const OnnxDims outDims = v.conv1x1 ? OnnxDims{D} : onnxReducedDims(view, D);

  if (v.nvfp4)
  {
    std::string aPacked, aScales, bPacked, bScales;
    onnxFillNvfp4(aPacked, aScales, D, D, /*blockAxis=*/1, v.blockSize,
                  kNvfp4GlobalScale, 0x9e3779b9u);
    onnxFillNvfp4(bPacked, bScales, D, D, /*blockAxis=*/0, v.blockSize,
                  kNvfp4GlobalScale, 0x243f6a88u);
    modelBytes = onnxResidentNvfp4MatMulModel(D, D, D, v.blockSize, aPacked,
                                              aScales, bPacked, bScales,
                                              kNvfp4GlobalScale, view);
    // Free the raw operands before the session copies the model.
    std::string().swap(aPacked);
    std::string().swap(aScales);
    std::string().swap(bPacked);
    std::string().swap(bScales);
    finishSetup(rt, ep, g, modelBytes, kNvfp4Drive, outDims, profile, verifyPlacement);
    return g;
  }

  // Rows of activations every layer multiplies: D, except on a tall rung.
  const int64_t M = rows > 0 ? rows : D;

  // The activations: on a live chain the seed's `sw` columns in place of the
  // layer's D (OnnxLiveSeed).  Its widening weights keep the magnitude the
  // whole activations would have had, as every chain layer keeps its
  // input's -- uniform over +/-sqrt(3/sw) for sw-deep products.
  const bool seeded = usesSeed(shape, layers);
  const int64_t sw = std::min(kSeedWidth, D);
  const int64_t aCols = seeded ? sw : D;
  OnnxLiveSeed seed;
  seed.width = sw;
  const uint32_t kSeedProjSeed = 0x3c6ef372u;

  if (v.blockSize > 0)
  {
    // Weight-only: fp16 activations, blocked-quantized weights, no quantized
    // tensor anywhere near the graph boundary.
    std::string aRaw, wPacked, wScales;
    fillTensor(aRaw, ONNX_DT_FLOAT16, M * aCols, 0x9e3779b9u);
    onnxFillBlockedWeights(wPacked, wScales, D, D, v.blockSize, 0x243f6a88u,
                           v.dtype);
    // A chain's later layers: the same blocked format, each block's scale
    // grown by 2*sqrt(3/D) so the dequantized weights -- [-0.5, 0.5) before
    // it -- keep the activations' magnitude from layer to layer, as the float
    // chains below do.  The seed's weights likewise, for their depth.
    auto grow = [](std::string &scales, int64_t depth) {
      const float by = 2.0f * std::sqrt(3.0f / (float)depth);
      uint16_t *sc = reinterpret_cast<uint16_t *>(&scales[0]);
      const size_t n = scales.size() / 2;
      for (size_t i = 0; i < n; i++)
        sc[i] = xpupeak::floatToHalf(xpupeak::halfToFloat(sc[i]) * by);
    };
    std::vector<std::pair<std::string, std::string>> chain;
    for (int l = 1; l < layers; l++)
    {
      chain.emplace_back();
      onnxFillBlockedWeights(chain.back().first, chain.back().second, D, D,
                             v.blockSize, 0x243f6a88u + 0x9e3779b9u * (uint32_t)l,
                             v.dtype);
      grow(chain.back().second, D);
    }
    if (seeded)
    {
      onnxFillBlockedWeights(seed.proj, seed.projScales, sw, D, v.blockSize,
                             kSeedProjSeed, v.dtype);
      grow(seed.projScales, sw);
    }
    modelBytes = onnxResidentWeightOnlyMatMulModel(
        M, D, D, v.dtype, v.blockSize, aRaw, wPacked, wScales, shape, view,
        chain.empty() ? nullptr : &chain, seeded ? &seed : nullptr);
    std::string().swap(aRaw);
    std::string().swap(wPacked);
    std::string().swap(wScales);
    std::vector<std::pair<std::string, std::string>>().swap(chain);
    seed = OnnxLiveSeed();
    finishSetup(rt, ep, g, modelBytes, kWeightOnlyDrive, outDims, profile, verifyPlacement);
    return g;
  }

  std::string aRaw, bRaw;
  const int wDtype = v.qdq ? wgtDtype : v.dtype;
  fillTensor(aRaw, v.qdq ? actDtype : v.dtype, M * aCols, 0x9e3779b9u);
  fillTensor(bRaw, wDtype, D * D, 0x243f6a88u);

  // A chain's later layers keep the magnitude their input arrives with: a
  // D-deep product of values whose RMS is 1/sqrt(D) returns what it was
  // given.  In floats that is the weights themselves, uniform over
  // +/-sqrt(3/D); in QDQ it is the weights' dequantize scale, so the codes
  // still spend their whole range and one output scale serves every layer.
  std::vector<std::string> chain;
  for (int l = 1; l < layers; l++)
  {
    chain.emplace_back();
    fillTensor(chain.back(), wDtype, D * D, 0x243f6a88u + 0x9e3779b9u * (uint32_t)l,
               /*floatScale=*/2.0f * std::sqrt(3.0f / (float)D));
  }
  const std::vector<std::string> *chainPtr = chain.empty() ? nullptr : &chain;
  if (seeded)
  {
    fillTensor(seed.proj, wDtype, sw * D, kSeedProjSeed,
               /*floatScale=*/2.0f * std::sqrt(3.0f / (float)sw));
    // QDQ: the seed dequantizes to values uniform over [-1, 1], variance 1/3,
    // and widening keeps that variance, so the first layer's operands -- and
    // every output scale after them -- match what whole activations held as
    // codes would have given.  Four sigma of it on the widest code, as
    // qdqOutputScale() does for a product.
    seed.projScale = onnxQuantScaleFor(wDtype) * std::sqrt(3.0f / (float)sw);
    seed.outScale = (float)(4.0 / std::sqrt(3.0) / 127.0);
  }
  const OnnxLiveSeed *seedPtr = seeded ? &seed : nullptr;

  if (v.qdq)
  {
    modelBytes = onnxResidentQdqMatMulModel(
        M, D, D, aRaw, bRaw, onnxQuantScaleFor(actDtype),
        onnxQuantScaleFor(wDtype), qdqOutputScale(D, actDtype),
        actDtype, wDtype, shape, view, chainPtr,
        onnxQuantScaleFor(wDtype) * std::sqrt(3.0f / (float)D), seedPtr,
        v.conv1x1);
  }
  else
  {
    modelBytes = onnxResidentMatMulModel(M, D, D, v.dtype, aRaw, bRaw, shape,
                                         reduceInFloat, view, chainPtr,
                                         seedPtr);
  }
  std::string().swap(aRaw);
  std::string().swap(bRaw);
  std::vector<std::string>().swap(chain);
  seed = OnnxLiveSeed();

  finishSetup(rt, ep, g, modelBytes, driveFor(v, actDtype, reduceInFloat, wDtype, shape),
              outDims, profile, verifyPlacement);
  return g;
}

GemmSetup makeProductSetup(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                           const Variant &v, const ProductOperands &ops,
                           int actDtype, bool reduceInFloat, int wgtDtype,
                           OnnxLiveShape shape)
{
  std::string model;
  if (v.nvfp4)
    model = onnxResidentNvfp4MatMulModel(ops.M, ops.K, ops.N, v.blockSize, ops.a, ops.aScales,
                                         ops.b, ops.bScales, ops.aScale, OnnxReduceView::Rows,
                                         /*wholeProduct=*/true);
  else if (v.qdq)
    model = onnxResidentQdqMatMulModel(ops.M, ops.K, ops.N, ops.a, ops.b, ops.aScale, ops.bScale,
                                       ops.cScale, actDtype, wgtDtype, shape, OnnxReduceView::Rows,
                                       /*chain=*/nullptr, /*chainWScale=*/0.0f, /*seed=*/nullptr,
                                       v.conv1x1, /*wholeProduct=*/true);
  else if (isWeightOnly(v))
    model = onnxResidentWeightOnlyMatMulModel(ops.M, ops.K, ops.N, v.dtype, v.blockSize, ops.a, ops.b,
                                              ops.bScales, shape, OnnxReduceView::Rows, /*chain=*/nullptr,
                                              /*seed=*/nullptr, /*wholeProduct=*/true);
  else
    model = onnxResidentMatMulModel(ops.M, ops.K, ops.N, v.dtype, ops.a, ops.b, shape, reduceInFloat,
                                    OnnxReduceView::Rows, /*chain=*/nullptr, /*seed=*/nullptr,
                                    /*wholeProduct=*/true);
  GemmSetup g;
  finishSetup(rt, ep, g, model,
              v.nvfp4           ? kNvfp4Drive
              : isWeightOnly(v) ? kWeightOnlyDrive
                                : driveFor(v, actDtype, reduceInFloat, wgtDtype, shape),
              onnxActivationDims(ops.M, ops.N, v.conv1x1), /*profile=*/true, /*verifyPlacement=*/true);
  return g;
}

GemmSetup makeConvSetup(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                        int dtype, int64_t channels, int64_t side,
                        int64_t kernel, int64_t stride, bool profile)
{
  Drive d;
  d.sDtype = d.outDtype = dtype;
  std::string x, w;
  fillTensor(x, dtype, channels * side * side, 0x9e3779b9u);
  fillTensor(w, dtype, channels * channels * kernel * kernel, 0x243f6a88u);
  const std::string model = onnxResidentConvModel(channels, side, kernel, stride, dtype, x, w);
  // Free the raw operands before the session copies the model.
  std::string().swap(x);
  std::string().swap(w);
  GemmSetup g;
  g.outName = "R";
  finishSetup(rt, ep, g, model, d, {channels}, profile, /*verifyPlacement=*/true);
  return g;
}

GemmSetup makeConvProductSetup(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                               int dtype, int64_t channels, int64_t side,
                               int64_t kernel, int64_t stride,
                               const std::string &x, const std::string &w)
{
  Drive d;
  d.sDtype = d.outDtype = dtype;
  GemmSetup g;
  finishSetup(rt, ep, g, onnxResidentConvModel(channels, side, kernel, stride, dtype, x, w, /*wholeProduct=*/true),
              d, {1, channels, side / stride, side / stride}, /*profile=*/true, /*verifyPlacement=*/true);
  return g;
}

double timeRuns(const OrtRuntime &rt, GemmSetup &g, unsigned int n)
{
  static const char *inNames[] = {"S", "ZA"};
  const OrtValue *ins[] = {g.inVal, g.zaVal};
  return onnxTimeRuns(rt, g.session, inNames, ins, g.zaVal ? 2 : 1, g.outName, g.outVal, n, g.error);
}

double probeRuns(const OrtRuntime &rt, GemmSetup &g, unsigned int warmup)
{
  return warmAndProbe([&](unsigned n) { return timeRuns(rt, g, n); }, warmup);
}

double batchRuns(const OrtRuntime &rt, const onnx_ep_info_t &ep, GemmSetup &g, double probeUs,
                 unsigned int forced)
{
  const unsigned int iters = pickIters(probeUs, kLadderSizeBudgetUs, forced, xpupeak::kMlMaxIters);
  // The probe was one whole iteration, so when the budget affords only
  // one, it already is the measurement -- and at that end of the ladder
  // repeating it is the most expensive thing the sweep does.
  const double us = (iters > 1) ? timeRuns(rt, g, iters) : probeUs;
  // A run the device is lost under can still come back a success -- on
  // the S24 the run the reset cut short did, and only the next one failed
  // -- so a size timed across a loss is no reading, whatever it returned.
  if (us > 0.0 && ep.deviceType != DeviceType::Cpu && onnxDeviceLost())
  {
    g.error = "the device was lost while this size was timed";
    return -1.0;
  }
  return us;
}

} // namespace onnxgemm

#endif // ENABLE_ONNX
