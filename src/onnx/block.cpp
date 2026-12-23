#ifdef ENABLE_ONNX

// transformer-block: one fixed transformer decoder block, run in the two regimes
// that bound all LLM inference, at each precision a language model actually
// ships in.  This is the rung above a raw GEMM peak and below tokens/second:
// an intermediate number that is meaningful, comparable across completely
// different hardware, and needs no model download.
//
//   prefill (a 512-token prompt at once)   compute-bound -> effective FLOPS
//   decode  (1 token, 2048 of context)     memory-bound  -> effective B/s
//
// Both numbers come out of the whole stack -- graph scheduling, layout
// conversions, softmax, the lot -- not just the matmuls, so they are what a
// real pipeline can actually reach rather than what the silicon could do in
// principle.
//
// Two timings per precision, one row each, and nothing restated: the prompt
// is transformer-block.prefill (flops, or ops where the projections multiply
// integers) and the token transformer-block.decode (bps of the bytes the
// model stores, which divides by the main-memory reading).  A pass is fixed
// work -- its description states the FLOPs and the bytes -- so a duration is
// a division, not a row of its own.  One point each: a prompt ladder and a
// context sweep cost a session per point, which on an ahead-of-time provider
// is a compile, and 512 and 2048 are the points anyone quotes.
//
// A prompt's row is published for the arithmetic its projections' answer
// shows (proof.cpp): int8_qdq and fp8 only where a check product proves
// theirs, fp16 and bf16 not where the provider multiplies wider, and those two
// and the weight-only formats named for the type their products are added up
// in.  A token's row counts the bytes the format stores and speaks of nothing
// else, so it stays whatever multiplied them.

#include "onnx_peak.h"
#include "onnx_model.h"
#include "onnx_probe.h"
#include "onnx_session.h"

#include <common/reading_id.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace
{

  using xpupeak::Dim;
  using xpupeak::DType;
  namespace dim = xpupeak::dim;

  // Fixed geometry: llama-style proportions (SwiGLU hidden = 2.6875x d_model,
  // 128-wide heads), sized so the weights -- 50.6M parameters, 101 MB at fp16
  // -- overflow every cache on every device while still compiling in seconds
  // on the NPU toolchains, which build graphs ahead of time.  A 7B block would
  // be 4x this and push AOT compile times into minutes for no extra insight.
  constexpr int64_t kDModel = 2048;
  constexpr int64_t kHeads = 16;
  constexpr int64_t kHeadDim = 128;
  constexpr int64_t kFfnHidden = 5504;
  // The two points: the prompt and the context every row is read at.  The
  // cache is baked into the decode graph, 16 MB at 2048.
  constexpr int64_t kPrefillSeq = 512;
  constexpr int64_t kDecodeKv = 2048;

  // The prompt the fusion probe runs at, and on a GPU the scout a variant's
  // 512-token pass may be predicted from (firstPromptRate): an eighth of that
  // pass's arithmetic, as the gemm ladders' scout is of their first size.
  // Never a row.
  constexpr int64_t kScoutSeq = 64;

  // The width of the seed a prompt longer than it enters through
  // (OnnxBlockShape::seedWidth), the GEMM chains' kSeedWidth.  A prompt no
  // longer than the seed, and decode's one row, gain nothing from one: the
  // seed's widening weights would be as large as the input they replace.  The
  // 64-token scout keeps the plain input for its magnitudes too -- seeded, its
  // largest value would grow from 1954 to 2962 (blockWeights).  The fusion
  // probes run there, without the seed, and the projections they judge are
  // the same nodes either way.  The seed's pass and its widening multiply
  // stay inside a prompt's figure, about a quarter of a percent of the
  // layer's arithmetic.
  constexpr int64_t kSeedWidth = 64;

  // Block size for the weight-only rows: one scale per 32 weights along the
  // reduction axis, the same grouping the gemm table's int4_weight and
  // int8_weight use (gemm_setup.cpp) and the one AWQ, GPTQ and MatMulNBits all
  // default to.  Sharing it is what lets the block take the gemm probe's
  // verdict on those formats.
  constexpr int64_t kWeightBlock = 32;

  // Budget for one point's timed phase.  It doubles as the affordability test:
  // a point whose single iteration costs more than the entire budget for
  // measuring it cannot be measured properly anyway, so it is skipped.
  constexpr unsigned int kBlockBudgetUs = 5000000;

  // On a GPU, a rate borrowed from another precision predicts a variant's
  // first prompt only with this much room under --max-time-ml-gpu.  Precisions
  // run several times apart: through WebGPU on a Mali-G615 the 512-token
  // pass took 4.57 s in fp32 against fp16's 0.87, and fp16's rate let it
  // past a 1 s cap.  Any closer, the variant's own 64-token scout
  // (kScoutSeq) is timed first and predicts it (firstPromptRate).
  constexpr double kBorrowedRateMargin = 8.0;

  // Why a point whose one pass is `flops` at `rate` -- flops per microsecond,
  // from the last point timed, 0 before any -- is not worth timing, or empty
  // when it is: past the whole budget for measuring it, or on a GPU past what
  // one run may keep the device busy (`runCapUs`, gpuRunCapUs).  `what` is
  // "one pass" or "one token".
  std::string tooSlow(double flops, double rate, double runCapUs, const char *what)
  {
    if (rate <= 0.0)
      return std::string();
    const double us = flops / rate;
    if (us > (double)kBlockBudgetUs)
      return std::string(what) + " would take about " +
             std::to_string((long long)(us / 1.0e6)) +
             " s on this provider, too slow to measure";
    if (runCapUs > 0.0 && us > runCapUs)
    {
      char buf[32];
      std::snprintf(buf, sizeof buf, "%.1f", us / 1.0e6);
      return std::string(what) + " would keep this GPU busy for about " + buf +
             " s, longer than --max-time-ml-gpu lets one run hold it -- a driver "
             "may reset a GPU held longer";
    }
    return std::string();
  }

  // The precisions the block is run in.
  //
  // A datatype is the wrong axis for a layer, and it is why the fp16-only
  // version of this test could not say what its TFLOPS figure was a figure
  // *of*.  A GEMM has one operand pair, so "dtype" is one word; a layer has
  // weights and an arithmetic width and real deployments vary them
  // independently.  What models ship as are pairs -- W16A16, W8A8, W4A16 -- and
  // those are the rows.
  //
  // Labels are the gemm table's (gemm_setup.cpp), deliberately: `int8_qdq`
  // there and `int8_qdq` here are the same format under the same name, so where
  // gemm has a row for the format the block reading divides by it, and the
  // quotient is how much of the raw matmul rate a complete layer retains.
  struct Variant
  {
    const char *label;
    // The format in the vocabulary's words, gemm's for the same label;
    // each reading adds its phase and context (pointDims).
    Dims dims;
    int actDtype;     // arithmetic width: attention, softmax, residuals
    int wDtype;       // how the seven projection weights are stored
    int64_t wBlock;   // >0: blocked weight-only, one scale per this many
    bool qdq;         // quantize the activations too
    const char *unit; // nullptr: the scope's own unit
    const char *note;   // the prompt's: the operands, as the graph gives them
    const char *stored; // the token's: what it reads, and no arithmetic
  };

  // fp16 first: it is the reference every other row is read against, and
  // running it first is also what lets the affordability gate size the rest of
  // the table from a provider that has already been timed once.
  //
  // A format is here when it adds a measurement: an arithmetic type (fp32,
  // fp16, bf16, int8 and fp8 QDQ), whose prompt times a whole layer in it,
  // or a stored width (int8 and int4 weights) that changes decode's bytes.  A
  // second weight type at a width already here (fp4 weights against int4's)
  // would move the same bytes and differ only by its dequantize kernel; an
  // 8-bit cache saves 7% of decode's bytes at 2048 of context.
  const Variant kVariants[] = {
      {"fp16", {{Dim::Dtype, DType::Fp16}},
       ONNX_DT_FLOAT16, ONNX_DT_FLOAT16, 0, false, nullptr,
       "16-bit weights and activations, the reference row.",
       "16-bit weights and cache, the reference row."},

      {"int4_weight",
       {{Dim::Dtype, DType::Fp16}, {Dim::Weights, DType::Int4}, {Dim::Quant, dim::Quant::Block}},
       ONNX_DT_FLOAT16, ONNX_DT_INT4, kWeightBlock, false, nullptr,
       "4-bit weights in blocks of 32 against 16-bit activations.",
       "4-bit weights in blocks of 32."},

      {"int8_weight",
       {{Dim::Dtype, DType::Fp16}, {Dim::Weights, DType::Int8}, {Dim::Quant, dim::Quant::Block}},
       ONNX_DT_FLOAT16, ONNX_DT_INT8, kWeightBlock, false, nullptr,
       "8-bit weights in blocks of 32 against 16-bit activations.",
       "8-bit weights in blocks of 32."},

      {"int8_qdq", {{Dim::Dtype, DType::Int8}, {Dim::Quant, dim::Quant::Qdq}},
       ONNX_DT_FLOAT16, ONNX_DT_INT8, 0, /*qdq=*/true, "ops",
       "8-bit activations and weights in the projections; attention stays in floating point.",
       "8-bit weights, in a graph that quantizes the projections' activations too."},

      // A control: an fp16 row that fails to beat it is not running
      // half-precision hardware.
      {"fp32", {{Dim::Dtype, DType::Fp32}},
       ONNX_DT_FLOAT, ONNX_DT_FLOAT, 0, false, nullptr,
       "Full 32-bit precision.", "32-bit weights and cache."},

      // A layer needs bf16 kernels for every operation in it, so a refusal
      // here beside a working gemm bf16 row is that gap.
      {"bf16", {{Dim::Dtype, DType::Bf16}},
       ONNX_DT_BFLOAT16, ONNX_DT_BFLOAT16, 0, false, nullptr,
       "bfloat16 weights and activations.", "bfloat16 weights and cache."},

      {"fp8_e4m3", {{Dim::Dtype, DType::Fp8E4m3}, {Dim::Quant, dim::Quant::Qdq}},
       ONNX_DT_FLOAT16, ONNX_DT_FLOAT8E4M3FN, 0, /*qdq=*/true, nullptr,
       "fp8 e4m3 activations and weights in the projections; attention stays in floating point.",
       "fp8 e4m3 weights, in a graph that quantizes the projections' activations too."},
  };

  // One reading's dims: its format's, its phase, and its context -- the
  // prompt's tokens, or the cache's.  Attention is spelled out (MatMul,
  // Softmax, MatMul) in every row: the opset this block is built at has no
  // fused operator for it, where Core ML's block has one.
  Dims pointDims(const Variant &v, dim::Phase phase, int64_t context)
  {
    Dims d = v.dims;
    d.set({Dim::Phase, phase});
    d.set({Dim::Context, context});
    d.set({Dim::Form, "explicit"});
    return d;
  }

  // One reading's id (reading_id.h): its format's word.  Each test holds one
  // point, which its title names, and every row spells attention the same
  // way, so neither the context nor the form tells two rows apart.
  std::string pointId(const Dims &d)
  {
    return xpupeak::readingId(d, {Dim::Dtype, Dim::Precision, Dim::Acc});
  }

  // Why a variant cannot be sent to this provider at all, or empty.
  //
  // Not a statement about the format -- `onnxProviderFenceReason` is where
  // those live, and it is consulted through the gemm probe by every test
  // here.  This is for a fault only this test's graph provokes, where
  // fencing the format everywhere would withhold rows that demonstrably
  // run.
  //
  // DirectML on this block's blocked int8 weights: session creation ends the
  // process with an integer divide by zero (exit 0xC0000094), after ORT's
  // own transformers have finished with the graph -- the last line logged is
  // the attention scale being folded away -- and before the allocation
  // planner speaks, which is where the DML provider compiles its fused
  // partitions.  Seven DequantizeLinear(int8, one fp16 scale per 32 rows:
  // opset 21, block_size=32, axis=0) feeding 2048-wide MatMuls.  ONNX
  // Runtime 1.24.4, an Intel Arc A380, 2026-09-21, after the same block's
  // fp16 and int4_weight forms had built and run; nothing after it ran.
  //
  // int4 escapes because ORT rewrites it first: DQMatMulToMatMulNBits takes
  // 4-bit weights only (Is4BitIntType, qdq_selectors.cc), so the int4 block
  // reaches DirectML as MatMulNBits and the int8 one as a raw opset-21
  // DequantizeLinear, which the DML provider registers with no support query
  // and hands to DML_DEQUANTIZE_OPERATOR_DESC (DmlOperatorQuantization21).
  //
  // The same format at matmul sizes is fine on the same card, and other
  // DirectML devices (an RTX 4060, a UHD 630, an Adreno X1-45, the DirectML
  // CPU) run this block, so the fault wants that provider *and* this graph
  // *and* -- as far as anyone has seen -- that GPU.  The GPU is known where
  // the device is pinned to its adapter or the runtime pairs it with one
  // (onnxSplitByAdapter, onnxAttachBuiltinHardware: ONNX Runtime 1.22+), and
  // there only the A380 is fenced -- vendor alone would not do, the UHD 630
  // is Intel and runs the graph.  A DirectML device with no hardware known
  // picks its adapter inside the runtime, and a guess that is wrong on a
  // two-GPU box takes the run down, so it is withheld there too.  The
  // accuracy row, which is where the format is otherwise measured, is
  // untouched.
  constexpr uint32_t kIntelVendorId = 0x8086;
  constexpr uint32_t kArcA380DeviceId = 0x56a5;
  std::string variantFence(const Variant &v, const onnx_ep_info_t &ep)
  {
    if (ep.providerKey != "DmlExecutionProvider" || v.wDtype != ONNX_DT_INT8 ||
        v.qdq || v.wBlock <= 0)
      return std::string();
    const std::string fault =
        "DirectML takes the process down (an integer divide by zero while "
        "the session is created, ONNX Runtime 1.24.4) on this block's "
        "blocked int8 weights, which ORT hands it unfused because only "
        "4-bit weights become MatMulNBits.  Seen on an Intel Arc A380 and "
        "not on other DirectML devices";
    const std::string still =
        "; the same format is still measured by the accuracy row, a single "
        "matmul, where it runs";
    if (ep.hwVendorId == kIntelVendorId && ep.hwDeviceId == kArcA380DeviceId)
      return fault + ", and this device is that A380" + still;
    if (ep.hwVendorId == 0)
      return fault + ", but this device's adapter is picked inside the "
                     "runtime, so it is not sent this graph" + still;
    return std::string();
  }

  int64_t weightParams()
  {
    return 4 * kDModel * kDModel      // Wq, Wk, Wv, Wo
           + 2 * kDModel * kFfnHidden // Wg, Wu
           + kFfnHidden * kDModel;    // Wd
  }

  // Bytes of projection weights this variant declares, blocked scales
  // included.  This is the model's own size: what has to be built, uploaded
  // and held, which is what the memory gate asks about.
  uint64_t weightBytes(const Variant &v)
  {
    const int64_t n = weightParams();
    uint64_t bytes = onnxElemBytes(v.wDtype, n);
    if (v.wBlock > 0)
      bytes += (uint64_t)(n / v.wBlock) * 2ull; // one fp16 scale per block
    return bytes;
  }

  uint64_t kvBytes(const Variant &v, int64_t kv)
  {
    // K and V, every head, at the arithmetic width the cache is stored in.
    return 2ull * (uint64_t)kHeads * (uint64_t)kv * (uint64_t)kHeadDim *
           onnxElemBytes(v.actDtype, 1);
  }

  // The opset the model for this variant will declare, mirroring onnxBlockModel.
  // Checking it here rather than letting the load fail turns "IR version 9 is
  // not supported" into a sentence naming the datatype that asked for it.
  int variantOpset(const Variant &v)
  {
    int opset = onnxOpsetForDtype(v.actDtype);
    const int w = onnxOpsetForDtype(v.wDtype);
    if (w > opset)
      opset = w;
    if (v.wBlock > 0 && opset < 21)
      opset = 21;
    return opset;
  }

  // Multiplies and adds of the seven projections, which are what a format
  // quantizes: an ops row counts these alone.
  double projectionFlops(int64_t seq)
  {
    const double S = (double)seq, d = (double)kDModel, ffn = (double)kFfnHidden;
    return 4.0 * 2.0 * S * d * d + 3.0 * 2.0 * S * d * ffn;
  }

  // And of every matmul in the block, the attention scores and context with
  // them, floating point in every format.
  double blockFlops(int64_t seq, int64_t ctx)
  {
    const double attn = 2.0 * 2.0 * (double)kHeads * (double)seq * (double)ctx * (double)kHeadDim;
    return projectionFlops(seq) + attn;
  }

  // The matmuls a quantized block quantizes: the query, key, value and output
  // projections and the feed-forward's gate, up and down.
  constexpr size_t kProjections = 7;

  // How many of the graph's `expected` quantized matmuls ran as quantized
  // kernels, rather than as floating-point multiplies over weights the
  // provider unpacked -- all of them when it compiled the graph into kernels
  // of its own, where there is nothing to count.
  //
  // onnx_session.cpp's onnxOpsRanQuantizedMatMul cannot answer this one.  It
  // reads a failed fusion as "a plain MatMul beside the dequantize nodes", and a
  // transformer block has two plain MatMuls that are *supposed* to be there --
  // attention is not quantized in any variant here -- so that test would reject
  // every block unconditionally.
  //
  // So this counts.  A provider that fused names a quantized kernel for every
  // quantized matmul (QLinearMatMul, MatMulNBits), or swallowed the subgraph
  // into one kernel of its own, in which case no DequantizeLinear kernel runs
  // at all.  A matmul it did not fuse has no choice but to execute its
  // DequantizeLinear as a real kernel -- a full pass over its weights on every
  // run -- and multiply in floating point, which is not a rate any quantized
  // deployment would ever see.  Counting is what catches the partial case: on
  // a Zen 2 without VNNI, signed int8 activations fused two of the seven
  // projections and multiplied the other five in floating point, and asking
  // only whether any quantized kernel ran passed that row as int8.
  size_t quantizedMatmulsFused(const std::vector<std::string> &ops,
                               size_t expected)
  {
    if (ops.empty())
      return expected; // no profile to judge by; do not reject on silence

    for (const auto &op : ops)
      if (op == "DequantizeLinear" || op == "QuantizeLinear")
        return std::min(expected, onnxCountQuantizedKernels(ops));
    return expected;
  }

  struct BlockRun
  {
    OrtSession *session = nullptr;
    OrtValue *inVal = nullptr;
    std::vector<OrtValue *> outVals;
    std::vector<const char *> outNames;
    std::vector<uint8_t> inBuf;
    std::string error;
  };

  void destroyRun(const OrtRuntime &rt, BlockRun &r)
  {
    if (r.inVal)
      rt.api->ReleaseValue(r.inVal);
    for (OrtValue *v : r.outVals)
      if (v)
        rt.api->ReleaseValue(v);
    if (r.session)
      rt.api->ReleaseSession(r.session);
    r.inVal = nullptr;
    r.outVals.clear();
    r.session = nullptr;
    r.inBuf.clear();
    r.inBuf.shrink_to_fit();
    // `error` survives: callers tear a failed run down and then report it.
  }

  BlockRun makeRun(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                   const Variant &v, bool decode, int64_t kvLen,
                   int64_t prefillSeq, int qActDtype, bool profile)
  {
    BlockRun r;

    OnnxBlockShape sh;
    sh.dModel = kDModel;
    sh.heads = kHeads;
    sh.headDim = kHeadDim;
    sh.ffnHidden = kFfnHidden;
    sh.seq = decode ? 1 : prefillSeq;
    sh.kvLen = decode ? kvLen : 0;
    sh.actDtype = v.actDtype;
    sh.wDtype = v.wDtype;
    sh.wBlock = v.wBlock;
    sh.qdq = v.qdq;
    sh.qActDtype = qActDtype;
    sh.seedWidth = sh.seq > kSeedWidth ? kSeedWidth : 0;
    // The view of the output the provider is known to take (OnnxReduceView).
    sh.reduceView = onnxPrefersRank4Reduce(rt, ep) ? OnnxReduceView::Rank4
                                                   : OnnxReduceView::Rows;

    auto create = [&]() -> OnnxSessionResult {
      std::string model = onnxBlockModel(sh);
      // Constant folding stays off for every variant, and it is the quantized
      // ones that need it: a weight DequantizeLinear has nothing but constants
      // on its inputs, so folding it would bake fp16 weights into the model at
      // load time and every timed run would measure the fp16 row under another
      // name.  The floating-point variants have nothing foldable -- the runtime
      // scalar makes everything downstream of it non-constant -- so disabling it
      // uniformly costs them nothing and keeps all the rows under one optimizer
      // setting, which is what makes them comparable.
      // Hold the QDQ selector off for a float8 graph, and only for one.  It
      // rewrites DequantizeLinear/MatMul/QuantizeLinear into QLinearMatMul,
      // which is an 8-bit *integer* operator with no float8 type constraint, so
      // on a float8 graph the rewrite turns a valid model into one that fails
      // its own type check.  Hardware with real float8 matmul consumes the QDQ
      // nodes itself and never wanted the rewrite; int8 does want it, and still
      // gets it.
      const bool keepQdqUnfused = v.qdq && (!onnxQdqFusionIsLegal(qActDtype) ||
                                            !onnxQdqFusionIsLegal(v.wDtype));
      // A profiled run is the fusion probe at the 64-token scout, which asks
      // what the provider fused and not where it ran: Core ML keeps the
      // 64-token layer on the CPU and sends the 512-token one to the Neural
      // Engine, and verifying the probe would refuse the point it vouches
      // for (onnx_session.h).  The timed points verify.
      // QDQ propagation stays off for every variant, and it is the int8 prompt
      // with fp32 float parts that needs it.  There, nothing but a Reshape and
      // a Transpose separates a projection's closing dequantize from
      // attention, the propagation copies it across both, and ONNX Runtime's
      // CPU provider then fused the scores matmul into MatMulIntegerToFloat --
      // int8 attention, in a row that says attention stays floating point.
      // The fp16 form's casts stop it on their own, and no other variant has a
      // quantize or dequantize beside a node it crosses.
      auto ses = onnxCreateSession(rt, ep, model, /*keepConstantsUnfolded=*/true,
                                   profile, keepQdqUnfused,
                                   /*verifyPlacement=*/!profile,
                                   /*keepQdqInPlace=*/true);
      // The model is the largest allocation in the process; drop it before
      // anything else is allocated on top of the session's own copy.
      model.clear();
      model.shrink_to_fit();
      return ses;
    };
    OnnxSessionResult ses = create();
    // A provider can refuse the reduction that brings the block's row back
    // while taking the block: the QNN Adreno backend took the one-token
    // decode and refused every prompt length.  The fp16 reference row -- the
    // first built -- tries the rank-4 view once; a provider that takes it
    // keeps it for every row after (onnxPrefersRank4Reduce), and a row that
    // fails for any other reason pays no second compile.
    if (!ses.session && !ses.offDevice && &v == &kVariants[0] &&
        sh.reduceView == OnnxReduceView::Rows &&
        onnxFailureStatus(ses.error) == ResultStatus::Unsupported &&
        !onnxReasonIsOutOfMemory(ses.error) && !xpupeak::cancelRequested())
    {
      XPUPEAK_VLOG("transformer-block[%s/%s]: refused (%s); retrying the reduction "
                   "through a rank-4 view\n",
                   ep.providerKey.c_str(), v.label, ses.error.c_str());
      sh.reduceView = OnnxReduceView::Rank4;
      OnnxSessionResult r4 = create();
      if (r4.session)
      {
        onnxNoteRank4Reduce(rt, ep);
        ses = r4;
      }
      else
        XPUPEAK_VLOG("transformer-block[%s/%s]: refused with the rank-4 view too (%s)\n",
                     ep.providerKey.c_str(), v.label, r4.error.c_str());
    }
    if (!ses.session)
    {
      r.error = ses.error;
      return r;
    }
    r.session = ses.session;

    // The only input is the scalar that scales the resident activations.
    const size_t es = (size_t)onnxElemBytes(v.actDtype, 1);
    r.inBuf.assign(es, 0);
    {
      const float one = 1.0009765625f;
      if (v.actDtype == ONNX_DT_FLOAT)
        std::memcpy(r.inBuf.data(), &one, 4);
      else
      {
        uint16_t h = (v.actDtype == ONNX_DT_BFLOAT16) ? xpupeak::floatToBf16(one)
                                                      : xpupeak::floatToHalf(one);
        std::memcpy(r.inBuf.data(), &h, 2);
      }
    }

    // Decode also returns the new K/V (the cache write); let ORT allocate
    // those, so only the input needs a bound buffer here.
    r.outNames.push_back("Yr");
    if (decode)
    {
      r.outNames.push_back("Knew");
      r.outNames.push_back("Vnew");
    }
    r.outVals.assign(r.outNames.size(), nullptr);

    OrtMemoryInfo *mi = nullptr;
    OrtStatus *st = rt.api->CreateCpuMemoryInfo(OrtDeviceAllocator,
                                                OrtMemTypeDefault, &mi);
    if (!st)
      st = rt.api->CreateTensorWithDataAsOrtValue(
          mi, r.inBuf.data(), r.inBuf.size(), nullptr, 0,
          (ONNXTensorElementDataType)v.actDtype, &r.inVal);
    if (mi)
      rt.api->ReleaseMemoryInfo(mi);
    if (st)
    {
      r.error = onnxStatusText(rt, st);
      destroyRun(rt, r);
    }
    return r;
  }

  // Mean microseconds per block; negative on failure.
  // (declared before measure(), which uses it)
  double timeRuns(const OrtRuntime &rt, BlockRun &r, unsigned int n)
  {
    static const char *inNames[] = {"S"};

    auto t0 = std::chrono::steady_clock::now();
    for (unsigned int i = 0; i < n; i++)
    {
      // ORT allocates the outputs each call; release the previous set first so
      // a long timed phase does not grow without bound.
      for (OrtValue *&v : r.outVals)
      {
        if (v)
          rt.api->ReleaseValue(v);
        v = nullptr;
      }
      OrtStatus *st = rt.api->Run(r.session, nullptr,
                                  inNames, (const OrtValue *const *)&r.inVal, 1,
                                  r.outNames.data(), r.outNames.size(),
                                  r.outVals.data());
      if (st)
      {
        r.error = onnxStatusText(rt, st);
        return -1.0;
      }
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / n;
  }

  // onnxNonFiniteReason over the row a run returned.  `yr` is ORT's own
  // allocation, in host memory, so its size is read from it rather than
  // assumed; empty when it cannot be read.
  std::string nonFiniteRow(const OrtRuntime &rt, OrtValue *yr, int dtype,
                           const std::string &where)
  {
    if (!yr)
      return std::string();
    OrtTensorTypeAndShapeInfo *info = nullptr;
    size_t count = 0;
    void *data = nullptr;
    OrtStatus *st = rt.api->GetTensorTypeAndShape(yr, &info);
    if (!st)
      st = rt.api->GetTensorShapeElementCount(info, &count);
    if (info)
      rt.api->ReleaseTensorTypeAndShapeInfo(info);
    if (!st)
      st = rt.api->GetTensorMutableData(yr, &data);
    if (st)
    {
      rt.api->ReleaseStatus(st);
      return std::string();
    }
    return onnxNonFiniteReason(data, (int64_t)count, dtype, where);
  }

  // A point's build key in the history (xpupeak::MlBuild): "prefill_s512",
  // "decode_kv2048".
  std::string pointKey(bool decode, int64_t kvLen, int64_t prefillSeq)
  {
    return decode ? "decode_kv" + std::to_string(kvLen) : "prefill_s" + std::to_string(prefillSeq);
  }

  // A point's graph, for the build guard's overrun rule (MlGraphSize): a
  // prompt attends to its own rows, the token to a resident cache.  A
  // quantized format's fp32 float parts are a raced form, an arithmetic of
  // their own (mlGraphArith).
  xpupeak::MlGraphSize pointSize(const Variant &v, bool decode, int64_t kvLen, int64_t prefillSeq)
  {
    const std::string arith =
        std::string(v.label) + (v.qdq && v.actDtype == ONNX_DT_FLOAT ? " fp32-float" : "");
    return decode ? xpupeak::mlBlockSize(arith, kDModel, kHeads, kFfnHidden, 1, (double)kvLen, (double)kvLen)
                  : xpupeak::mlBlockSize(arith, kDModel, kHeads, kFfnHidden, (double)prefillSeq,
                                         (double)prefillSeq, 0.0);
  }

  // A point's build plan.  The prompt is predicted from this format's
  // 64-token build, where the test made one -- the GPU's scout, the
  // quantized formats' fusion probe -- at eight times it: the same weights
  // over eight times the rows (mlPredictRowsCreateUs).  The token is one
  // row against the same weights, predicted at that build's own time.
  // Where the format has no 64-token build, nothing on this device predicts
  // the point, and it is a first build.
  xpupeak::MlBuildPlan pointPlan(const Variant &v, bool decode)
  {
    const std::string scout = pointKey(false, 0, kScoutSeq);
    return xpupeak::mlPlanFrom("transformer-block", v.label, scout,
                               decode ? 1.0 : xpupeak::mlPredictRowsCreateUs(1.0, (double)kPrefillSeq / kScoutSeq),
                               kOnnxMaxBlockCreateUs);
  }

  // A 64-token build -- the scout, a fusion probe -- recorded as the
  // format's (pointPlan).  Always a first build.
  BlockRun makeScoutRun(const OrtRuntime &rt, const onnx_ep_info_t &ep, const Variant &v,
                        int qActDtype, bool profile)
  {
    BlockRun r;
    xpupeak::MlBuild b({"transformer-block", v.label, pointKey(false, 0, kScoutSeq),
                        pointSize(v, false, kDecodeKv, kScoutSeq)},
                       xpupeak::MlBuildPlan::first(kOnnxMaxBlockCreateUs));
    if (b.refused())
    {
      r.error = b.reason();
      return r;
    }
    b.run([&] {
      r = makeRun(rt, ep, v, false, kDecodeKv, kScoutSeq, qActDtype, profile);
      return r.session != nullptr;
    });
    return r;
  }

  // Time one regime end to end.  Returns mean us/block, or negative with
  // `error` set.  `key` names the build in the history, `plan` predicts it.
  double measure(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                 const Variant &v, bool decode, int qActDtype,
                 unsigned int warmup, bool forceIters, unsigned int forced,
                 std::string &error, ResultStatus &status,
                 int64_t kvLen, int64_t prefillSeq,
                 const std::string &key, const xpupeak::MlBuildPlan &plan)
  {
    xpupeak::MlBuild build({"transformer-block", v.label, key, pointSize(v, decode, kvLen, prefillSeq)}, plan);
    if (build.refused())
    {
      error = build.reason();
      status = build.status();
      return -1.0;
    }
    BlockRun r;
    build.run([&] {
      r = makeRun(rt, ep, v, decode, kvLen, prefillSeq, qActDtype, /*profile=*/false);
      return r.session != nullptr;
    });
    // A fixed point built past its cap is refused, its build paid.
    if (r.session && build.overran())
    {
      error = build.reason();
      status = build.status();
      destroyRun(rt, r);
      return -1.0;
    }
    if (!r.session)
    {
      error = r.error;
      status = onnxFailureStatus(r.error);
      return -1.0;
    }

    const double per_iter_us = warmAndProbe([&](unsigned n) { return timeRuns(rt, r, n); }, warmup);
    if (per_iter_us <= 0.0)
    {
      error = r.error.empty() ? "run failed" : r.error;
      status = ResultStatus::Error;
      destroyRun(rt, r);
      return -1.0;
    }

    unsigned int iters = pickIters(per_iter_us, kBlockBudgetUs,
                                   forceIters ? forced : 0,
                                   xpupeak::kMlMaxIters);
    // The probe was one whole block; when the budget affords only one, it
    // already is the measurement.
    double mean_us = (iters > 1) ? timeRuns(rt, r, iters) : per_iter_us;
    // A point timed across a device loss is no reading, whatever its runs
    // returned (gemm.cpp says why).
    if (mean_us > 0.0 && ep.deviceType != DeviceType::Cpu && onnxDeviceLost())
    {
      mean_us = -1.0;
      r.error = "the device was lost while this point was timed";
    }
    if (mean_us <= 0.0)
    {
      error = r.error.empty() ? "run failed" : r.error;
      status = ResultStatus::Error;
    }
    else
    {
      // What the timed runs computed, read once they are over.  A wrong
      // answer withholds this point alone: each point is its own graph and
      // its own row.
      const std::string wrong = nonFiniteRow(
          rt, r.outVals[0], v.actDtype,
          decode ? "for one token against " + std::to_string(kvLen) +
                       " of context"
                 : "for a " + std::to_string(prefillSeq) + "-token prompt");
      if (!wrong.empty())
      {
        XPUPEAK_VLOG("transformer-block[%s/%s]: %s\n", ep.providerKey.c_str(),
                     v.label, wrong.c_str());
        error = wrong;
        status = ResultStatus::Error;
        mean_us = -1.0;
      }
    }
    destroyRun(rt, r);
    return mean_us;
  }

  struct Point
  {
    double us = -1.0;
    std::string error;
    ResultStatus status = ResultStatus::Ok;
  };

  // Everything measured for one precision, plus why it was not.
  struct VariantResult
  {
    bool usable = false;
    std::string skipReason;
    ResultStatus skipStatus = ResultStatus::Unsupported;

    int qActDtype = ONNX_DT_INT8;
    const char *schemeName = "";
    std::string ranAs; // the fused kernel, quantized rows only
    bool castedActs = false;
    // Why the format's prompt has no row where its token has one: its answer
    // is not the format's arithmetic (unprovenAnswer), or this provider
    // multiplies it wider (onnxWidenedReason).
    std::string promptWhy;

    // The 512-token prompt and the 2048-context token, each once timed or
    // skipped with its reason.
    Point prefill, decode;
    bool prefillDone = false, decodeDone = false;

    // int8 QDQ only: the prompt ran with the layer's floating-point parts in
    // fp32, which this provider took faster than fp16, and the fp32 form's
    // provenance (its fused kernel can differ).
    bool prefillFp32 = false;
    std::string prefillProv;
  };

  // Quantization schemes for the QDQ form, tried in order until one fuses.
  //
  // int8 has two spellings and no provider takes both: x86 MLAS without VNNI
  // implements unsigned activations against signed weights and fuses the
  // signed form only in part -- two of the seven projections on a Zen 2 --
  // while TensorRT rejects uint8 outright.  Trying is the only way to know,
  // exactly as in gemm.cpp -- the fusion check is the selector, and it asks
  // for every projection.
  // The float8 formats have one spelling: activations and weights share the
  // type, and there is no signed/unsigned question because they are signed
  // floats.
  struct Scheme
  {
    int actDtype;
    const char *name;
  };

  size_t qdqSchemesFor(const Variant &v, Scheme out[2])
  {
    if (v.wDtype == ONNX_DT_INT8)
    {
      out[0] = {ONNX_DT_INT8, "signed activations"};    // TensorRT, ARM
      out[1] = {ONNX_DT_UINT8, "unsigned activations"}; // x86 without VNNI
      return 2;
    }
    out[0] = {v.wDtype, "matching activations and weights"};
    return 1;
  }

} // namespace

int OnnxPeak::runBlock(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                       benchmark_config_t &cfg)
{
  // The longest one pass may be predicted to take: on a GPU, --max-time-ml-gpu
  // (gpuRunCapUs); elsewhere 0, unbounded.
  const double runCapUs = gpuRunCapUs(ep.deviceType, cfg);

  constexpr size_t kNVariants = sizeof(kVariants) / sizeof(kVariants[0]);
  std::vector<VariantResult> results(kNVariants);

  auto isIntVariant = [](const Variant &v) -> bool
  {
    return v.unit != nullptr;
  };

  // The fp16 variant is kVariants[0] and is measured first, which makes it
  // the reference every other decode row is compared against: same layer,
  // same context, differing only in the width each declares.
  constexpr size_t kRefVariant = 0;
  double refDecodeUs = 0.0, refDecodeBytes = 0.0;

  // What this provider demonstrably streams, measured (see onnxStreamBps).
  // The decode rows count the bytes the model *declares*, which is all XpuPeak
  // can know: a provider is free to store them narrower than asked, and no
  // vendor publishes which do.  A row implying more traffic than the device
  // has been seen to move is that happening, and it is caught by measurement
  // rather than by a list of provider names -- the point being that a
  // provider nobody here has run gets the same treatment.
  const double streamBps = onnxStreamBps(rt, ep);
  // The one narrowing the probe can prove rather than suspect: fp32 held at
  // half width (onnxFp32Narrowed).  Where it is proven the fp32 row is
  // credited the bytes that move, instead of carrying a note beside a figure
  // twice what the device streamed.
  const bool fp32Narrowed = onnxFp32Narrowed(rt, ep);

  // What only a run can say, as a clause for a row's second sentence: the
  // kernel the provider fused to, the scheme it settled on, and whether it
  // converted the activations first.
  auto provenance = [](const Variant &v, const VariantResult &vr)
  {
    if (vr.ranAs.empty())
      return std::string();
    std::string s = ", run as " + vr.ranAs;
    // Only int8 has a choice of scheme (qdqSchemesFor); the rest have one.
    if (v.wDtype == ONNX_DT_INT8 && vr.schemeName[0])
      s += " with " + std::string(vr.schemeName);
    if (vr.castedActs)
      s += ", activations cast first";
    return s;
  };

  // The affordability seed, carried across variants.  Each one's point has
  // no measurement of its own to predict from, and letting every variant pay
  // full price on a provider that has already proved itself slow is how this
  // test would come to take tens of minutes.  The most recent measured rate
  // is the estimate: precisions differ by a factor of a few, not orders --
  // close enough to judge the budget, not to hold a GPU to one run
  // (firstPromptRate).
  double refPrefillRate = 0.0, refDecodeRate = 0.0;

  // The rate a variant's prompt is predicted from.  Off a GPU, the last
  // variant's.  On a GPU it goes on another precision's rate only with
  // kBorrowedRateMargin of room under the cap; nearer, or with no rate yet,
  // the variant's own 64-token scout is timed first -- one run to compile
  // and warm, one timed -- and that predicts it.  A scout that cannot be
  // built or run leaves the borrowed rate.
  auto firstPromptRate = [&](const Variant &v, const VariantResult &vr) -> double
  {
    if (runCapUs <= 0.0 || xpupeak::cancelRequested())
      return refPrefillRate;
    const double flops = blockFlops(kPrefillSeq, kPrefillSeq);
    if (refPrefillRate > 0.0 && flops / refPrefillRate * kBorrowedRateMargin <= runCapUs)
      return refPrefillRate;
    BlockRun s = makeScoutRun(rt, ep, v, vr.qActDtype, /*profile=*/false);
    double us = 0.0;
    if (s.session && timeRuns(rt, s, 1) > 0.0) // compile + warmup
      us = timeRuns(rt, s, 1);
    destroyRun(rt, s);
    if (us <= 0.0)
    {
      XPUPEAK_VLOG("transformer-block[%s/%s]: prefill_s%lld scout failed, the "
                   "prompt predicted from the last variant's rate: %s\n",
                   ep.providerKey.c_str(), v.label,
                   (long long)kScoutSeq, s.error.c_str());
      return refPrefillRate;
    }
    const double rate = blockFlops(kScoutSeq, kScoutSeq) / us;
    XPUPEAK_VLOG("transformer-block[%s/%s]: prefill_s%lld scout %.1f ms, predicting "
                 "%.2f s for prefill_s%lld\n",
                 ep.providerKey.c_str(), v.label, (long long)kScoutSeq,
                 us / 1.0e3, flops / rate / 1.0e6, (long long)kPrefillSeq);
    return rate;
  };

  // What the projections' answer shows of the kernel, as the prompt row's last
  // sentence, with its `acc` into `dims`; true where they multiplied integers.
  auto nameKernel = [&](const Variant &v, int qActDtype, Dims &dims, std::string &says) -> bool
  {
    if (v.qdq)
    {
      says = xpupeak::provenKernel(v.wDtype == ONNX_DT_INT8 ? "int8" : "fp8_e4m3",
                                   proof(rt, ep, v.label, OnnxLiveShape::OperandScaled, qActDtype));
      return v.wDtype == ONNX_DT_INT8;
    }
    if (v.wBlock > 0)
    {
      const xpupeak::MultiplyShown shown = weightOnlyKernel(rt, ep, v.label);
      says = xpupeak::nameWeightOnly(shown, dims, DType::Fp16, "The projections'",
                                     [&]() -> const xpupeak::TotalProof & { return runningTotal(rt, ep, v.label); });
      return shown.integer();
    }
    if (v.actDtype != ONNX_DT_FLOAT)
    {
      const xpupeak::TotalProof &sum = runningTotal(rt, ep, v.label);
      dims.set({Dim::Acc, xpupeak::totalAcc(sum, v.actDtype == ONNX_DT_FLOAT16 ? DType::Fp16 : DType::Bf16)});
      says = xpupeak::floatKernel(sum, v.label);
    }
    return false;
  };

  // The prompt row's provenance: the fp16 form's, or -- where the layer's
  // floating-point parts ran in fp32 because that was faster -- the fp32
  // form's, naming that winner.
  auto prefillProvenance = [&](const Variant &v, const VariantResult &vr) -> std::string
  {
    if (!vr.prefillFp32)
      return provenance(v, vr);
    return vr.prefillProv + ", attention and other float work in fp32, faster here";
  };

  auto emitPrefillTo = [&](logger::TestScope &test, const Variant &v,
                           const VariantResult &vr)
  {
    logger::EmitOptions o;
    o.description = std::string(v.note) + "  A " + std::to_string(kPrefillSeq) +
                    "-token prompt" + prefillProvenance(v, vr) + ".";
    o.dims = pointDims(v, dim::Phase::Prefill, kPrefillSeq);
    const std::string metric = pointId(o.dims);
    if (v.unit)
      o.unit = v.unit;
    if (!vr.usable)
    {
      test.skip(metric, vr.skipStatus, vr.skipReason, o);
      return;
    }
    if (!vr.prefillDone)
      return; // cancelled before it was reached
    if (vr.prefill.us > 0.0)
    {
      // A weight-only format's graph is fp16 arithmetic over narrow weights,
      // counted in flops -- unless the provider's kernel quantizes the
      // activations and multiplies int8, as ONNX Runtime's CPU MatMulNBits
      // does at the accuracy level its DQ-MatMul fusion defaults to (4: 3760
      // ppm against fp16's 207, at twice the fp16 rate on an M1 Pro), and then
      // it counts ops.
      std::string says;
      const bool integer = nameKernel(v, vr.qActDtype, o.dims, says);
      if (!says.empty())
        o.description += "  " + says;
      if (integer)
        o.unit = "ops";
      xpupeak::markFp32Reduced(o.dims, o.description, v.note, answerCheck(rt, ep, v.label), "this provider's");
      const double count = integer ? projectionFlops(kPrefillSeq) : blockFlops(kPrefillSeq, kPrefillSeq);
      test.emit(pointId(o.dims), (float)(count * 1.0e6 / vr.prefill.us), o);
    }
    else
      test.skip(metric, vr.prefill.status, vr.prefill.error, o);
  };

  // Everything that has to be true before a variant is worth timing, in one
  // place: the tiny gemm probe's verdict for the datatype, the opset the
  // runtime can parse, the memory the fixed geometry needs, and -- for the
  // quantized forms -- one profiled session proving the provider fused
  // rather than dequantizing 101 MB of weights on every run.  Sets
  // vr.usable, or vr.skipReason saying which of them failed.  Three call
  // sites (both prefill units and decode) asked the same four questions.
  auto validateVariant = [&](const Variant &v, VariantResult &vr) -> bool
  {
    if (vr.usable || !vr.skipReason.empty())
      return vr.usable; // already decided by an earlier scope

    // A graph this provider crashes on rather than declines: asked first,
    // because the fusion probe below is the session that dies.
    if (std::string why = variantFence(v, ep); !why.empty())
    {
      XPUPEAK_VLOG("transformer-block[%s/%s]: not built: %s\n", ep.providerKey.c_str(),
                   v.label, why.c_str());
      vr.skipReason = why;
      return false;
    }

    // Gemm's 32^3 probe already knows if this dtype is unsupported here, and
    // answering from it costs nothing where the block's 50M-weight model
    // would cost a compile.  It knows too whether a 16-bit multiply ran wider.
    {
      const auto &probe = onnxProbeGemmCache(rt, ep);
      auto it = probe.find(v.label);
      if (it != probe.end() && !it->second.ok)
      {
        vr.skipReason = it->second.reason;
        return false;
      }
      if (!v.qdq && v.wBlock == 0)
        vr.promptWhy = onnxWidenedReason(ep, v.wDtype, it == probe.end() ? std::string() : it->second.ranWider);
    }

    // Naming the datatype that raised the opset turns "IR version 9 is not
    // supported" into a sentence about the row.
    {
      std::string why = onnxDtypeUnsupportedReason(rt, v.wDtype);
      if (why.empty())
        why = onnxDtypeUnsupportedReason(rt, v.actDtype);
      if (why.empty())
      {
        const int opset = variantOpset(v);
        const uint32_t needApi = onnxMinOrtApiForOpset(opset);
        if (needApi && rt.apiVersion < needApi)
          why = "needs opset " + std::to_string(opset) +
                ", which arrived in ONNX Runtime 1." + std::to_string(needApi) +
                "; this runtime is " + rt.versionString;
      }
      if (!why.empty())
      {
        vr.skipReason = why;
        return false;
      }
    }

    // The geometry is fixed, so this test cannot shrink to fit: a device too
    // small reports unsupported rather than measuring a smaller layer under
    // the same name.
    {
      const uint64_t needed = weightBytes(v) + kvBytes(v, kDecodeKv) +
                              (64ull << 20) * onnxElemBytes(v.actDtype, 1) / 2;
      const uint64_t budget = xpupeak::memoryBudget(~0ull, 8);
      const std::string onDevice = onnxDeviceMemoryShortfall(ep, needed, 0);
      if (!onDevice.empty())
        XPUPEAK_VLOG("transformer-block[%s/%s]: %s\n", ep.providerKey.c_str(), v.label,
                     onDevice.c_str());
      if ((budget && budget < needed) || !onDevice.empty())
      {
        XPUPEAK_VLOG("transformer-block[%s/%s]: needs %llu MB, budget %llu MB\n",
                     ep.providerKey.c_str(), v.label,
                     (unsigned long long)(needed >> 20),
                     (unsigned long long)(budget >> 20));
        vr.skipReason = "not enough memory for the canonical block; its "
                        "geometry is fixed so the numbers stay comparable, and "
                        "a smaller layer would not be the same test";
        return false;
      }
    }

    // A provider whose answer for the projections' format is wrong has no
    // rate worth publishing (wrongAnswer, numeric_error.cpp) -- the gemm
    // row's format, whose label the variant shares.
    if (const std::string wrong = wrongAnswer(rt, ep, v.label); !wrong.empty())
    {
      XPUPEAK_VLOG("transformer-block[%s/%s]: %s\n", ep.providerKey.c_str(), v.label,
                   wrong.c_str());
      vr.skipReason = wrong;
      vr.skipStatus = ResultStatus::Error;
      return false;
    }

    if (v.qdq || v.wBlock > 0)
    {
      std::string tried, firstErr;
      const size_t expected = kProjections;
      size_t triedFused = 0;
      Scheme schemes[2];
      const size_t nSchemes = v.qdq ? qdqSchemesFor(v, schemes) : 1;
      for (size_t si = 0; si < nSchemes; si++)
      {
        if (xpupeak::cancelRequested())
          break;
        const int qAct = v.qdq ? schemes[si].actDtype : ONNX_DT_INT8;
        const char *what = v.qdq ? schemes[si].name : "weight-only";
        BlockRun probe = makeScoutRun(rt, ep, v, qAct, /*profile=*/true);
        if (!probe.session)
        {
          if (firstErr.empty())
            firstErr = probe.error;
          XPUPEAK_VLOG("transformer-block[%s/%s]: %s rejected: %s\n",
                       ep.providerKey.c_str(), v.label, what, probe.error.c_str());
          continue;
        }
        timeRuns(rt, probe, 1);
        auto ops = onnxCollectExecutedOps(rt, probe.session);
        destroyRun(rt, probe);
        const std::string joined = onnxJoinOps(ops);
        XPUPEAK_VLOG("transformer-block[%s/%s]: %s executed %s\n",
                     ep.providerKey.c_str(), v.label, what, joined.c_str());
        const size_t fused = quantizedMatmulsFused(ops, expected);
        if (fused < expected)
          XPUPEAK_VLOG("transformer-block[%s/%s]: %s fused %zu of %zu quantized "
                       "matmuls\n", ep.providerKey.c_str(), v.label, what,
                       fused, expected);
        if (fused == expected)
        {
          // The projections' answer in the gemm probe's graph, which is theirs:
          // the runtime scalar ahead of the quantize, in this scheme.  A
          // scheme it proves is taken over one it does not; with none proven
          // the first that fused runs the token, and the prompt has no row.
          const std::string why =
              v.qdq ? unprovenAnswer(rt, ep, v.label, OnnxLiveShape::OperandScaled, qAct, kDModel)
                    : std::string();
          if (why.empty() || vr.ranAs.empty())
          {
            vr.qActDtype = qAct;
            vr.schemeName = v.qdq ? schemes[si].name : "";
            if (!v.qdq)
              vr.castedActs = onnxCountOp(ops, "Cast") > 0;
            const std::string named = onnxQuantizedKernelName(ops);
            vr.ranAs = named.empty() ? "a kernel it compiled itself" : named;
            vr.promptWhy = why;
          }
          if (why.empty())
            break;
        }
        if (!ops.empty())
        {
          tried = joined;
          triedFused = fused;
        }
      }
      if (vr.ranAs.empty())
      {
        const std::string how =
            triedFused == 0
                ? std::string("provider did not fuse a quantized matmul -- it "
                              "dequantized the weights")
                : "provider fused only " + std::to_string(triedFused) +
                      " of the " + std::to_string(expected) +
                      " quantized matmuls -- it dequantized the rest of the weights";
        vr.skipReason =
            tried.empty()
                ? (firstErr.empty()
                       ? std::string("this provider accepted no session for ") + v.label
                       : firstErr)
                : how + " to full width and multiplied in floating point, a "
                        "complete pass over them on every run, so this is not "
                        "a " + v.label + " rate (ran: " + tried + ")";
        return false;
      }
    }

    vr.usable = true;
    return true;
  };

  // The prompt, timed once per variant: predicted first (firstPromptRate),
  // and skipped with the prediction as its reason where one pass would take
  // longer than its budget or than a GPU may be held.
  auto measurePrefill = [&](const Variant &v, VariantResult &vr)
  {
    if (vr.prefillDone)
      return;
    vr.prefillDone = true;
    Point &pt = vr.prefill;
    if (!vr.promptWhy.empty())
    {
      // Only the prompt's row is withheld: the token still runs.
      pt.status = ResultStatus::Unsupported;
      pt.error = vr.promptWhy;
      return;
    }
    const double flops = blockFlops(kPrefillSeq, kPrefillSeq);
    if (std::string slow = tooSlow(flops, firstPromptRate(v, vr), runCapUs, "one pass");
        !slow.empty())
    {
      pt.status = ResultStatus::Error;
      pt.error = slow;
      XPUPEAK_VLOG("transformer-block[%s/%s]: skipping prefill %lld, %s\n",
                   ep.providerKey.c_str(), v.label, (long long)kPrefillSeq,
                   pt.error.c_str());
      return;
    }
    pt.us = measure(rt, ep, v, false, vr.qActDtype, warmupCount, forceIters,
                    specifiedIters, pt.error, pt.status, kDecodeKv, kPrefillSeq,
                    pointKey(false, kDecodeKv, kPrefillSeq), pointPlan(v, false));
    if (pt.us > 0.0)
      refPrefillRate = flops / pt.us;
  };

  // ---- Test specs (single header per test, streaming per variant) ----
  // Both prompt units are one test, so they say the same thing.  A pass is
  // fixed work, so the description states it: a duration is the count over
  // the rate.
  char passOps[32], projectionOps[32];
  std::snprintf(passOps, sizeof passOps, "%.1f",
                blockFlops(kPrefillSeq, kPrefillSeq) / 1.0e9);
  std::snprintf(projectionOps, sizeof projectionOps, "%.1f", projectionFlops(kPrefillSeq) / 1.0e9);
  const std::string prefillDescription =
      "Prompt processing through one 2048-wide, 16-head decoder block "
      "(SwiGLU feed-forward, 50.6M parameters) at each precision a model "
      "ships in -- what sets time to the first token.  One pass over a " +
      std::to_string(kPrefillSeq) + "-token prompt is " + passOps +
      " billion operations, every matmul's multiplies and adds; a row in OPS counts the " + projectionOps +
      " billion of its integer projections, as attention stays in floating point.";
  // Revision 2 (3.0.1) for both prompt units: a prompt longer than the seed
  // enters through a 64-wide seed widened by one uncounted multiply, where
  // 3.0.0 scaled the whole input.
  // Revision 2 (4.0.0) for the prompt and the token: on a CPU provider the
  // thread that calls the runtime takes the core its pool leaves it
  // (onnx_threads.h).  On a Threadripper PRO 3955WX, against that thread
  // left to the scheduler, the fp32 512-token prompt went from 0.67-0.69 to
  // 1.22 TFLOPS (its pass from 78-81 to 44 ms) and the int8 decode from 34
  // to 38 GB/s.
  // Revision 3 (4.0.0) for both prompt units: an ops row counts its integer
  // projections alone, 4% under the whole layer, whose attention is floating
  // point.
  logger::TestSpec prefillFlopsSpec = {"flops",
      prefillDescription,
      TestShape::Heterogeneous, "data type"};
  prefillFlopsSpec.revision = 3;
  prefillFlopsSpec.facet = xpupeak::TestFacet::Prefill;
  logger::TestSpec prefillOpsSpec = {"ops",
      prefillDescription,
      TestShape::Heterogeneous, "data type"};
  prefillOpsSpec.revision = 3;
  prefillOpsSpec.facet = xpupeak::TestFacet::Prefill;
  logger::TestSpec decodeSpec = {"bps",
      "Weight-streaming rate of the same block generating one token at 2048 context, counting "
      "the bytes each format's weights and cache are stored in.  A row is named for that storage "
      "and says nothing of what multiplied it.  A narrow-weight row far below fp16 means this "
      "provider unpacks the weights to full width first.",
      TestShape::Heterogeneous, "data type"};
  decodeSpec.revision = 2;
  decodeSpec.facet = xpupeak::TestFacet::Decode;

  // ---- Prefill: flops vs ops split, single header per unit, per-variant ----
  {
    auto testFlops = currentDeviceScope->beginTest(prefillFlopsSpec);
    for (size_t vi = 0; vi < kNVariants; vi++)
    {
      if (xpupeak::cancelRequested()) break;
      const Variant &v = kVariants[vi];
      if (isIntVariant(v)) continue;
      VariantResult &vr = results[vi];
      if (validateVariant(v, vr))
      {
        measurePrefill(v, vr);
        // Seed the decode affordability gate from the prefill rate, so the
        // first decode point of the run is not measured blind.  It has to be
        // a *rate* -- flops per microsecond -- and both regimes report one,
        // which is what makes the seed transferable.  Dividing decode's flops
        // by prefill's duration instead yields a "rate" that predicts every
        // decode token will take as long as a whole 512-token prompt, and a
        // provider whose prefill overran the budget then had its
        // millisecond-scale decode rows skipped as too slow to measure.
        if (vr.prefill.us > 0.0)
          refDecodeRate = blockFlops(kPrefillSeq, kPrefillSeq) / vr.prefill.us;
      }
      emitPrefillTo(testFlops, v, vr);
    }
    testFlops.end();
  }
  {
    auto testOps = currentDeviceScope->beginTest(prefillOpsSpec);
    for (size_t vi = 0; vi < kNVariants; vi++)
    {
      if (xpupeak::cancelRequested()) break;
      const Variant &v = kVariants[vi];
      if (!isIntVariant(v)) continue;
      VariantResult &vr = results[vi];
      if (!validateVariant(v, vr))
      {
        emitPrefillTo(testOps, v, vr);
        continue;
      }
      measurePrefill(v, vr);

      // The layer's floating-point parts again, in fp32.  On a GPU an int8
      // layer ships as int8 projections inside fp16 attention, and there that
      // is the faster form: TensorRT on an RTX 5060 read 93 TOPS against 79
      // with the float parts in fp32.  On a CPU, where W8A8 models ship with
      // fp32 float parts, it is the other way round: ONNX Runtime's CPU
      // provider read 0.73 TOPS against 0.33 on a Zen 2 Threadripper and 1.25
      // against 1.18 on an M1 Pro.  No single width is right, so the prompt
      // takes whichever this provider runs faster, and says which.  Both
      // forms keep attention in floating point, the fp32 one because
      // `create` holds QDQ propagation off.  Decode stays fp16: it is
      // memory-bound, and its row counts the bytes the cache declares.
      //
      // The fp32 form is proven fused on its own (validateVariant) before it
      // is timed: unfused it would be float arithmetic, which on the x86 CPU
      // provider runs faster than its fused int8 and would win the race
      // under the int8 label.
      if (v.qdq && v.wDtype == ONNX_DT_INT8 && v.actDtype != ONNX_DT_FLOAT &&
          vr.prefill.us > 0.0 && !xpupeak::cancelRequested())
      {
        // The fp32 form does the fp16 form's arithmetic, so the time just
        // measured is its prediction, and on a GPU it has to fit one run.
        if (runCapUs > 0.0 && vr.prefill.us > runCapUs)
          XPUPEAK_VLOG("transformer-block[%s/%s]: fp32 float parts not measured: the "
                       "fp16 form held the GPU %.2f s a run, past --max-time-ml-gpu "
                       "(%.2f s)\n",
                       ep.providerKey.c_str(), v.label, vr.prefill.us / 1.0e6,
                       runCapUs / 1.0e6);
        else
        {
          Variant v32 = v;
          v32.actDtype = ONNX_DT_FLOAT;
          VariantResult vr32;
          if (validateVariant(v32, vr32) && vr32.promptWhy.empty())
          {
            Point pt32;
            // Its build is predicted by the fp16 form's, as its run is.
            pt32.us = measure(rt, ep, v32, false, vr32.qActDtype, warmupCount,
                              forceIters, specifiedIters, pt32.error,
                              pt32.status, kDecodeKv, kPrefillSeq,
                              pointKey(false, kDecodeKv, kPrefillSeq) + " fp32-float",
                              xpupeak::mlPlanFrom("transformer-block", v.label,
                                                  pointKey(false, kDecodeKv, kPrefillSeq), 1.0,
                                                  kOnnxMaxBlockCreateUs));
            XPUPEAK_VLOG("transformer-block[%s/%s]: prefill_s%lld %.1f us with fp16 "
                         "float parts, %.1f us with fp32\n",
                         ep.providerKey.c_str(), v.label,
                         (long long)kPrefillSeq, vr.prefill.us, pt32.us);
            if (pt32.us > 0.0 && pt32.us < vr.prefill.us)
            {
              vr.prefillFp32 = true;
              vr.prefillProv = provenance(v32, vr32);
              vr.prefill = pt32;
            }
          }
          else
            XPUPEAK_VLOG("transformer-block[%s/%s]: fp32 float parts not measured: "
                         "%s\n",
                         ep.providerKey.c_str(), v.label,
                         (vr32.usable ? vr32.promptWhy : vr32.skipReason).c_str());
        }
      }
      emitPrefillTo(testOps, v, vr);
    }
    testOps.end();
  }

  // ---- Decode: single header, per-variant streaming ---------------------------
  {
    auto test = currentDeviceScope->beginTest(decodeSpec);
    for (size_t vi = 0; vi < kNVariants; vi++)
    {
      if (xpupeak::cancelRequested()) break;
      const Variant &v = kVariants[vi];
      VariantResult &vr = results[vi];
      const std::string metric = pointId(pointDims(v, dim::Phase::Decode, kDecodeKv));
      uint64_t wBytes = weightBytes(v);
      uint64_t kvB = kvBytes(v, kDecodeKv);
      // fp32 tensors on a provider proven to hold them at half width move
      // two bytes an element, and that is what the row is credited with.
      const bool halfWidth =
          fp32Narrowed && v.wBlock == 0 &&
          (v.wDtype == ONNX_DT_FLOAT || v.actDtype == ONNX_DT_FLOAT);
      if (halfWidth && v.wDtype == ONNX_DT_FLOAT)
        wBytes /= 2;
      if (halfWidth && v.actDtype == ONNX_DT_FLOAT)
        kvB /= 2;
      const double bytes = (double)(wBytes + kvB);
      // The row's second sentence, built up as clauses: what one token
      // reads, then what the run found.
      std::string desc = std::string(v.stored) + "  One token at 2048 context: " +
                         std::to_string((unsigned long long)(wBytes >> 20)) +
                         " MB of weights, " +
                         std::to_string((unsigned long long)(kvB >> 20)) +
                         " MB of cache";
      if (halfWidth)
        desc += ", fp32 counted at the 2 bytes this provider holds it in";
      logger::EmitOptions o;
      o.description = desc + ".";
      o.dims = pointDims(v, dim::Phase::Decode, kDecodeKv);

      // Prefill settled every variant already; validateVariant answers from
      // what it recorded.
      if (!validateVariant(v, vr))
      {
        test.skip(metric, vr.skipStatus, vr.skipReason, o);
        continue;
      }
      desc += provenance(v, vr);
      o.description = desc + ".";

      if (!vr.decodeDone)
      {
        vr.decodeDone = true;
        Point &pt = vr.decode;
        const double flops = blockFlops(1, kDecodeKv);
        if (std::string slow = tooSlow(flops, refDecodeRate, runCapUs, "one token");
            !slow.empty())
        {
          pt.status = ResultStatus::Error;
          pt.error = slow;
          XPUPEAK_VLOG("transformer-block[%s/%s]: skipping decode kv%lld, %s\n",
                       ep.providerKey.c_str(), v.label, (long long)kDecodeKv,
                       pt.error.c_str());
        }
        else
        {
          // Fusion is already validated, and vr.qActDtype set.
          pt.us = measure(rt, ep, v, true, vr.qActDtype, warmupCount, forceIters,
                          specifiedIters, pt.error, pt.status, kDecodeKv, kPrefillSeq,
                          pointKey(true, kDecodeKv, kPrefillSeq), pointPlan(v, true));
          if (pt.us > 0.0)
            refDecodeRate = flops / pt.us;
        }
      }
      const Point &pt = vr.decode;
      if (pt.us <= 0.0)
      {
        test.skip(metric, pt.status, pt.error, o);
        continue;
      }
      const double bps = bytes / (pt.us * 1.0e-6);
      // More traffic than this provider has been seen to move means it is
      // not moving what the format declares -- it stored the weights
      // narrower than asked, which several accelerators do to an fp32
      // graph by default.  Measured, so it holds for any provider.
      const bool aboveStream = streamBps > 0.0 && bps > streamBps;
      if (aboveStream)
        desc += "; above the " +
                std::to_string((long long)(streamBps / 1.0e9)) +
                " GB/s this provider streams, so stored narrower";

      // The cheaper and far more sensitive version of the same question,
      // and it needs no second measurement: this row and the fp16
      // reference ran the identical layer and differ only in the width
      // they declare.  If one declares half again as many bytes as the
      // other and takes the same time to move them, the byte count is not
      // describing the traffic -- and which of the two is wrong depends on
      // the provider, so the row says what was seen rather than guessing.
      //
      // OpenVINO's GPU serves an fp32 graph at 16 bits, so its fp32 row
      // declares 235 MB against fp16's 117 and reads 104 GB/s against
      // 52.6 -- off the same 2.2 ms.  ONNX Runtime's x86 CPU EP has the
      // opposite fault, converting fp16 up, and lands in exactly the same
      // place from the other side.  The absolute check above misses both:
      // 104 GB/s is comfortably under what that device streams.  A row
      // the absolute check already caught says only that.
      if (!aboveStream && refDecodeUs > 0.0 && refDecodeBytes > 0.0 &&
          vi != kRefVariant)
      {
        const double byteRatio = bytes / refDecodeBytes;
        const double timeRatio = pt.us / refDecodeUs;
        if (byteRatio >= 1.5 && timeRatio > 0.9 && timeRatio < 1.25)
          desc += "; the same time as fp16 for " +
                  std::to_string((long long)(byteRatio * 10) / 10) + "." +
                  std::to_string((long long)(byteRatio * 10) % 10) +
                  "x the bytes, so one of the two counts is off";
      }
      o.description = desc + ".";
      if (vi == kRefVariant)
      {
        refDecodeUs = pt.us;
        refDecodeBytes = bytes;
      }
      xpupeak::markFp32Reduced(o.dims, o.description, std::string(), answerCheck(rt, ep, v.label),
                               "this provider's");
      test.emit(pointId(o.dims), (float)bps, o);
    }
    test.end();
  }

  return 0;
}

#endif // ENABLE_ONNX
