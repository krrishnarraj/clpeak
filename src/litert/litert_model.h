#ifndef XPUPEAK_LITERT_MODEL_H
#define XPUPEAK_LITERT_MODEL_H

// The models the LiteRT tests run, as recipes over tflite_model.h, and the
// formats they come in.
//
// A format here is what a shipped model *is* -- the storage type of its
// weights and activations and the quantization scheme -- and each
// accelerator runs it as it can: XNNPACK executes a 4-bit-weight graph as
// int8 arithmetic on dynamically quantized activations (its QD8/QB4W
// kernel), the GPU accelerator unpacks the same weights to fp16 and
// multiplies in float, an NPU compiler does whatever its silicon has.  The
// rate row says how fast, the numeric-error row says how accurately, and an
// answer over operands made for it says which of those it was (proof.cpp):
// a full-integer format has a rate row only where that answer is integer
// arithmetic's.  That is the point of keeping one graph per format rather
// than one per accelerator.
//
// Every activation tensor carries a leading batch dimension of one
// ([1, M, K] rather than [M, K]).  The GPU accelerator maps a 2-D tensor's
// first dimension onto its batch axis and reduces over that axis wrongly
// (a REDUCE_MAX over axis 0 of a [D, D] tensor returned one row of the
// input on an M1 Pro); with the batch axis explicit every accelerator
// agrees with the CPU to the last bit.

#include "tflite_model.h"

#include <common/float_formats.h>
#include "litert_peak.h"
#include "litert/c/litert_common.h"   // LiteRtDelegatePrecision

#include <cstdint>
#include <string>
#include <vector>

// The formats.  Labels are the ONNX and Core ML backends' where the format
// is the same one, so a block reading here divides by a GEMM reading there.
enum class LitertFormat
{
  Fp32,        // fp32 operands
  Fp16,        // fp16 operands (the GPU: fp16 constants in an fp32 graph under its fp16 policy)
  Fp16Acc32,   // GPU only: the same under its policy of fp32 accumulation in the matmul-class operators
  Bf16,        // bfloat16 tensors: in the schema; whether any kernel takes them is the row
  Int8Qdq,     // full-integer: int8 activations, int8 per-channel weights, int8 result
  Int16x8,     // int16 activations over int8 per-channel weights, int16 result
  Int8Weight,  // int8 per-channel weights against float activations (dynamic-range quantization)
  Int4Weight,  // int4 blockwise weights (32 per scale) against float activations
};

const char *litertFormatLabel(LitertFormat f);

// How a format is expressed for one accelerator: the tensor types of the
// graph and the accelerator policy that goes with it.  `applies` is false
// for a format that is a policy of another accelerator (fp16_acc32 off the
// GPU), with `whyNot` saying so.
struct LitertPlan
{
  bool applies = true;
  std::string whyNot;
  xpupeak_tflite::TfType act = xpupeak_tflite::TfType::F32;    // activations and result
  xpupeak_tflite::TfType weight = xpupeak_tflite::TfType::F32; // stored weight type
  bool perChannel = false;        // one scale per output row
  int32_t weightBlock = 0;        // > 0: blockwise weight scales
  bool dynamicQuant = false;      // FULLY_CONNECTED.asymmetric_quantize_inputs
  bool integerOps = false;        // counts in ops rather than flops
  // GPU: the precision asked for.  The default is whatever the accelerator
  // chooses, so a format whose row names a float type asks for it.
  LiteRtDelegatePrecision gpuPrecision = kLiteRtDelegatePrecisionDefault;
  // The GPU accelerator has 8-bit FULLY_CONNECTED and convolution kernels
  // for this format, which it uses only when allowed
  // (LitertForm::gpuInt8Kernels): the rate rows race the two policies.
  bool gpuInt8KernelChoice = false;
  // Allowing them also turns on enable_constant_tensors_sharing, which
  // their documentation requires -- for a graph whose constants it takes.
  // It takes only int8, int4 and int2 weights: an int32 bias, which every
  // full-integer FULLY_CONNECTED and CONV_2D carries, fails the whole
  // delegate ("Only quantized int8, int4, and int2 weights are supported for
  // sharing", Metal, LiteRT 2.2.0), so int8_qdq allows the kernels alone.
  bool gpuShareConstants = false;
  // The GPU accelerator has two pipelines that turn a model into its GPU
  // graph, the GraphFloat32 one and, since LiteRT 2.3.0 (ABI 1.1.0), the
  // IrModel one (use_ir_model), with different kernel choices and different
  // refusals (LitertForm::gpuIrModel): the rate rows race the two.
  bool gpuPipelineChoice = false;
  // An integer plan's graph takes and returns float32 and quantizes inside
  // the graph -- QUANTIZE after each input, DEQUANTIZE before each output --
  // instead of exchanging int8 or int16 tensors (LitertForm::floatIo).
  bool floatIo = false;
  // The fp32 tensors hold values already rounded to fp16: the GPU's fp16
  // policies convert every fp32 operand to half at load, and an accuracy
  // reference built from the unrounded values would count that conversion
  // as the accelerator's error.  With the rounding done on the host first
  // the conversion is exact and cancels, as it does for a half-typed graph.
  bool halfRounded = false;
  // The graph's large float constants are stored as fp16 and dequantized
  // into the fp32 graph (DEQUANTIZE, the form the converter's own float16
  // quantization writes): the GPU's fp16 policies hold them as half anyway,
  // so an fp32 copy in the model is twice the host memory for nothing, and
  // on a phone that memory is the difference between a rung that runs and
  // one the budget refuses.  The accelerator folds the dequantize at load.
  bool halfConstants = false;
  // A float FULLY_CONNECTED carries a zero bias of its activation type
  // rather than none (fcHasBias in litert_model.cpp has why: an NPU
  // compiler that writes in the missing one can type it wrong).  Only where
  // it is needed: on XNNPACK a resident fp16 gemv read a few percent slower
  // with it.
  bool floatBias = false;
};
LitertPlan litertPlanFor(LitertFormat f, LitertAccel accel);

// The same format in the vocabulary's words, for a reading's dims
// (docs/format-v4.md), as `p` -- the format's plan on one accelerator --
// expresses it: the type the graph computes in -- a weight-only format's is
// fp16 on the GPU, whose fp16 policy it asks for -- the stored weights' where
// they are narrower, and how those are scaled (one scale per output column,
// per block of 32, or a full-integer graph's quantized activations).  The
// accumulator of the GPU's two fp16 policies is the one asked for, until the
// row's answer says which it got (litertNameTotal, litert_bench.h).
// Every test that walks formats takes its readings' dims from here, so a
// gemm row and its numeric-error row carry the same coordinates.
Dims litertFormatDims(LitertFormat f, const LitertPlan &p);

// The type a plan's activation-shaped constants are stored in: fp16 under
// `halfConstants`, otherwise the activation type.  What a resident tensor
// costs in host memory and, on the GPU, the bytes it streams.
xpupeak_tflite::TfType litertConstantType(const LitertPlan &p);

// The type a graph's inputs and outputs are in: the activation type, or
// float32 for an integer plan under `floatIo`.
xpupeak_tflite::TfType litertIoType(const LitertPlan &p);

// The plan one form's graph is written in (LitertForm::floatIo); the rest of
// a form is the session's (litertConfigFor).
LitertPlan litertFormPlan(const LitertPlan &p, const LitertForm &form);

// `form` with the choices the plan does not have taken out, so that one graph
// in one session is one form whichever way it was asked for.
LitertForm litertDistinctForm(const LitertPlan &p, LitertForm form);

// The version number a converted model would carry for FULLY_CONNECTED in
// this plan (tflite/converter/tools/versioning/op_version.cc), with or
// without the bias input.
int litertFcVersion(const LitertPlan &p, bool hasBias);

// ---- operand values -------------------------------------------------------
// Deterministic uniform values in [-0.5, 0.5) * magnitude: the same
// generator every backend uses, so operand statistics -- and therefore the
// accuracy rows -- mean the same thing across them.  Never raw random bits:
// NaN and denormal slow paths would understate the hardware.
float litertValueAt(int64_t i, int64_t j, uint32_t seed);

// The quantization scales the recipes use, shared with the accuracy test so
// the reference dequantizes with exactly the values the model stores.
float litertActScale(int bits);                       // activations in [-0.5, 0.5)
float litertOutScale(int64_t K, int bits);            // a K-deep dot product of two such
float litertWeightScale(int bits);                    // symmetric weights in [-0.5, 0.5)

// ---- recipes --------------------------------------------------------------

// The throughput matmul: A [1, M, K] constant scaled by the runtime scalar
// input `s` (so nothing is a constant expression), W [N, K] in the plan's
// weight format, and the [1, M, N] result reduced to one row with a maximum
// so nothing large leaves the device.  The reduction is a maximum rather
// than a sum on purpose: summing rows of A*W equals multiplying summed rows
// of A, a rewrite an optimiser is free to make.
xpupeak_tflite::TfliteBytes litertMatMulModel(const LitertPlan &p, int64_t M, int64_t K, int64_t N,
                                              uint32_t seedA = 0x243f6a88u, uint32_t seedW = 0x85a308d3u);

// The throughput chain, the ONNX backend's gemm graph (onnxResidentMatMulModel
// with its chain and OnnxLiveSeed): `layers` distinct D x D FULLY_CONNECTEDs
// in the plan's format, each one's product the next one's input, the last
// reduced to one row.  The runtime scalar `s` scales a [1, D, seedWidth]
// seed, and one more FULLY_CONNECTED in the same format, not counted, widens
// it into the first layer's input -- so every multiply has a live operand
// while the scaling pass stays a sliver of the work.  Layer 0's weights span
// [-0.5, 0.5); later layers' are shrunk by sqrt(12 / D), so a D-deep product
// returns the magnitude it was handed, an fp16 chain never grows toward
// overflow, and one output scale serves every integer layer.
//
// `conv1x1` writes every layer as a 1x1 CONV_2D over a [1, H, W, D] grid of
// D positions instead: the same multiply-accumulates in the operator NPU
// compilers were first built for (src/litert/gemm.cpp races the two).  For
// the float and full-integer int8 plans; a blockwise weight has no
// convolution form.
xpupeak_tflite::TfliteBytes litertMatMulChainModel(const LitertPlan &p, int64_t D, int layers,
                                                   int64_t seedWidth, bool conv1x1 = false);

// The accuracy matmul: x [1, M, K] is a model input and y [1, M, N] the
// whole result, so the host can hand over exact values and read back
// exactly what the accelerator computed.  `weights` receives what the model
// stores, dequantized -- the values a reference multiplies.  `conv1x1`
// computes the same product as a 1x1 CONV_2D over a grid of M positions,
// whose input and output hold the same bytes as the matmul's.
xpupeak_tflite::TfliteBytes litertPlainMatMulModel(const LitertPlan &p, int64_t M, int64_t K, int64_t N,
                                                   std::vector<float> *weights,
                                                   uint32_t seedW = 0x85a308d3u, bool conv1x1 = false);

// The graphs that show what an accelerator multiplied in (proof.cpp): the
// accuracy matmul's, and the convolution rows' operator, over an arithmetic
// probe's operands (include/common/arith_proof.h) instead of the fills, the
// whole result read back.  `bytes` are the weights as the plan stores them,
// [N, K] or [N, kernel, kernel, K], and must outlive the call; the scales are
// an integer plan's, one weight scale throughout.
struct LitertProofWeights
{
  std::string bytes;
  float actScale = 1.0f, weightScale = 1.0f, outScale = 1.0f;
};
xpupeak_tflite::TfliteBytes litertProofMatMulModel(const LitertPlan &p, int64_t M, int64_t K, int64_t N,
                                                   const LitertProofWeights &w, bool conv1x1);
// x [1, side, side, K], SAME padding.
xpupeak_tflite::TfliteBytes litertProofConvModel(const LitertPlan &p, int64_t side, int64_t K, int64_t N,
                                                 int64_t kernel, int64_t stride, const LitertProofWeights &w);

// y [1, 1, N] = x [1, 1, K] (input) * W [N, K]: the streaming shape.
xpupeak_tflite::TfliteBytes litertGemvModel(const LitertPlan &p, int64_t K, int64_t N, uint32_t seedW);

// The transfer graphs: X shaped as a 4-D BHWC tensor [1, H, W, C] holding
// `elems` elements as a model input.  ToDevice slices one element back;
// RoundTrip returns X squared in full.
enum class LitertTransfer { ToDevice, RoundTrip };
xpupeak_tflite::TfliteBytes litertTransferModel(const LitertPlan &p, LitertTransfer dir, int64_t elems);

// The smallest graph worth expressing: Y = X * K over [1, width].
xpupeak_tflite::TfliteBytes litertTrivialModel(const LitertPlan &p, int64_t width);

// 2-D convolution over a resident [1, spatial, spatial, channels] feature
// map scaled by `s`, with a dense [channels, k, k, channels] filter in the
// plan's weight format at `stride`, SAME padding, its spatial / stride
// output reduced to [1, 1, 1, channels].
xpupeak_tflite::TfliteBytes litertConvModel(const LitertPlan &p, int64_t channels, int64_t spatial,
                                            int64_t kernel, int64_t stride);

// One transformer decoder block: `seq` tokens in one pass (prefill) when
// kvLen is 0, else one token against a resident cache of kvLen entries
// (decode).  The seven projections are in the plan's weight format; the
// attention, softmax, SwiGLU and residuals stay in the plan's activation
// type, and so does the decode cache.
// The activations are a resident constant scaled by the runtime scalar `s`
// (a long prompt's, a seed widened by one more multiply).
struct LitertBlockShape
{
  int64_t dModel = 2048;
  int64_t heads = 16;
  int64_t headDim = 128;
  int64_t ffnHidden = 5504;
  int64_t seq = 512;
  int64_t kvLen = 0;
  // Attention as the odml.scaled_dot_product_attention composite (a
  // STABLEHLO_COMPOSITE whose decomposition subgraph is the explicit
  // matmul / scale / softmax / matmul), the spelling AI Edge Torch and
  // LiteRT-LM ship, which an accelerator may fuse into one kernel or hand
  // back to the interpreter.
  bool composite = false;
  // Prefill: >0 enters the prompt through a [1, seq, seedWidth] seed that
  // takes the runtime scalar, widened into the [1, seq, dModel] input by one
  // more multiply the rate does not count -- the ONNX block's way in
  // (OnnxBlockShape::seedWidth).  0 scales the whole input, which is all
  // decode's single row needs.
  int64_t seedWidth = 0;
};
xpupeak_tflite::TfliteBytes litertBlockModel(const LitertPlan &p, const LitertBlockShape &sh);

// Bytes of one [N, K] projection matrix in the plan's weight format,
// including blockwise scales.
uint64_t litertWeightBytes(const LitertPlan &p, int64_t N, int64_t K);

// Element bytes for a tensor type.
size_t litertElemBytes(xpupeak_tflite::TfType t, int64_t count);

// One value of the activation type from a float, for scalar inputs.
std::string litertScalarBytes(xpupeak_tflite::TfType t, float v);

#endif // XPUPEAK_LITERT_MODEL_H
