#ifdef ENABLE_ONNX

#include "onnx_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

// ---------------------------------------------------------------------------
// Minimal protobuf wire-format writer.  Everything a GraphProto needs is
// varints (wire type 0) and length-delimited fields (wire type 2).
// ---------------------------------------------------------------------------

namespace
{

struct Pb
{
  std::string b;

  void varint(uint64_t v)
  {
    while (v >= 0x80)
    {
      b.push_back((char)(0x80 | (v & 0x7f)));
      v >>= 7;
    }
    b.push_back((char)v);
  }
  void tag(int field, int wire) { varint(((uint64_t)field << 3) | wire); }

  void vint(int field, uint64_t v)
  {
    tag(field, 0);
    varint(v);
  }
  void str(int field, const std::string &s)
  {
    tag(field, 2);
    varint(s.size());
    b += s;
  }
};

// TypeProto for a static-shape tensor.  A scalar (empty dims) still carries a
// TensorShapeProto, just an empty one -- that is how ONNX spells rank 0.
std::string tensorType(int dtype, const OnnxDims &dims)
{
  Pb shape;
  for (int64_t d : dims)
  {
    Pb dim;
    dim.vint(1, (uint64_t)d);       // Dimension.dim_value
    shape.str(1, dim.b);            // TensorShapeProto.dim
  }
  Pb tt;
  tt.vint(1, (uint64_t)dtype);      // Tensor.elem_type
  tt.str(2, shape.b);               // Tensor.shape
  Pb type;
  type.str(1, tt.b);                // TypeProto.tensor_type
  return type.b;
}

std::string valueInfo(const std::string &name, int dtype, const OnnxDims &dims)
{
  Pb vi;
  vi.str(1, name);                  // ValueInfoProto.name
  vi.str(2, tensorType(dtype, dims));
  return vi.b;
}

// AttributeProto.  `type` (field 20) must be set or ORT rejects the model:
// 2 = INT (field 3), 7 = INTS (field 8, written unpacked).
std::string attribute(const OnnxAttr &a)
{
  Pb at;
  at.str(1, a.name);                // name
  if (a.isList)
  {
    for (int64_t v : a.ints)
      at.vint(8, (uint64_t)v);      // ints
    at.vint(20, 7);                 // type = INTS
  }
  else
  {
    at.vint(3, (uint64_t)a.i);      // i
    at.vint(20, 2);                 // type = INT
  }
  return at.b;
}

} // namespace

// ---------------------------------------------------------------------------
// OnnxGraph
// ---------------------------------------------------------------------------

void OnnxGraph::input(const std::string &name, int dtype, const OnnxDims &dims)
{
  Pb g;
  g.str(11, valueInfo(name, dtype, dims));   // GraphProto.input
  m_inputs += g.b;
}

void OnnxGraph::output(const std::string &name, int dtype, const OnnxDims &dims)
{
  Pb g;
  g.str(12, valueInfo(name, dtype, dims));   // GraphProto.output
  m_outputs += g.b;
}

// The ModelProto header -- ir_version, producer_name and the graph field's
// tag and length, 21 bytes at most -- is written in front of the
// initializers by build(), so they never move to another buffer.
constexpr size_t kHeaderRoom = 32;

OnnxGraph::OnnxGraph() : m_inits(kHeaderRoom, '\0') {}

void OnnxGraph::initializer(const std::string &name, int dtype,
                            const OnnxDims &dims, const std::string &raw)
{
  // Written straight into the graph rather than built as a message of its
  // own and copied in, so raw_data is copied once.
  Pb t;                             // everything but raw_data's bytes
  for (int64_t d : dims)
    t.vint(1, (uint64_t)d);         // TensorProto.dims
  t.vint(2, (uint64_t)dtype);       // data_type
  t.str(8, name);                   // name
  t.tag(9, 2);                      // raw_data, length-delimited
  t.varint(raw.size());

  Pb g;
  g.tag(5, 2);                      // GraphProto.initializer
  g.varint(t.b.size() + raw.size());
  m_inits += g.b;
  m_inits += t.b;
  m_inits += raw;
}

void OnnxGraph::reserveInitializers(uint64_t bytes)
{
  // The slack covers each initializer's own fields and what build() appends
  // after them: the nodes, the inputs and outputs, the opset.
  m_inits.reserve(m_inits.size() + (size_t)bytes + (64u << 10));
}

void OnnxGraph::node(const std::string &opType,
                     const std::vector<std::string> &inputs,
                     const std::vector<std::string> &outputs,
                     const std::vector<OnnxAttr> &attrs)
{
  Pb n;
  for (const auto &i : inputs)
    n.str(1, i);                    // NodeProto.input
  for (const auto &o : outputs)
    n.str(2, o);                    // NodeProto.output
  n.str(3, "n" + std::to_string(m_nodeCount++));   // name
  n.str(4, opType);                 // op_type
  for (const auto &a : attrs)
    n.str(5, attribute(a));         // attribute

  Pb g;
  g.str(1, n.b);                    // GraphProto.node
  m_nodes += g.b;
}

void OnnxGraph::shapeInitializer(const std::string &name, const OnnxDims &shape)
{
  std::string raw(shape.size() * sizeof(int64_t), '\0');
  std::memcpy(&raw[0], shape.data(), raw.size());
  initializer(name, ONNX_DT_INT64, {(int64_t)shape.size()}, raw);
}

int onnxOpsetForDtype(int dtype)
{
  switch (dtype)
  {
  // Everything the backend measured before the low-precision work: expressible
  // in opset 17, which is where every recipe stays unless a type forces it up.
  case ONNX_DT_FLOAT:
  case ONNX_DT_FLOAT16:
  case ONNX_DT_BFLOAT16:
  case ONNX_DT_INT8:
  case ONNX_DT_UINT8:
  case ONNX_DT_INT32:
  case ONNX_DT_INT64:
  default:
    return 17;

  // Float8 arrived with ONNX 1.14, which is opset 19.  Anything older cannot
  // name the type at all, so the model will not load rather than run slowly.
  case ONNX_DT_FLOAT8E4M3FN:
  case ONNX_DT_FLOAT8E5M2:
    return 19;

  // Int4 arrived with ONNX 1.16, opset 21, which is also where
  // DequantizeLinear gained the block_size attribute the blocked scales need.
  case ONNX_DT_UINT4:
  case ONNX_DT_INT4:
    return 21;

  // Float4 arrived with ONNX 1.18, opset 23.
  case ONNX_DT_FLOAT4E2M1:
    return 23;
  }
}

uint32_t onnxMinOrtApiForOpset(int opset)
{
  // ORT numbers its API after its own minor version, so these are ORT minor
  // releases: 1.15 was the first to parse opset 19, 1.18 opset 21, 1.22
  // opset 23.  Anything at or below 17 predates the oldest runtime this
  // backend loads at all, so it never gates.
  if (opset >= 23) return 22;
  if (opset >= 21) return 18;
  if (opset >= 19) return 15;
  return 0;
}

void OnnxGraph::setOpset(int opset)
{
  m_opset = opset;
}

void OnnxGraph::reduceMax(const std::string &in, const std::string &out,
                          const OnnxDims &axes, bool keepDims)
{
  const int64_t keep = keepDims ? 1 : 0;
  // Opset 18 moved `axes` from an attribute to an optional input.  Both
  // spellings mean the same thing; which one is legal depends only on the
  // opset the model declares, so the choice belongs here rather than in every
  // recipe.  Without this, raising a recipe's opset to reach a new datatype
  // would break its reduction -- a node with nothing to do with the datatype.
  if (m_opset < 18)
  {
    node("ReduceMax", {in}, {out},
         {OnnxAttr::list("axes", axes), OnnxAttr::num("keepdims", keep)});
    return;
  }

  // The axes input is named after the output so several reductions can
  // coexist in one graph.
  const std::string axesName = out + "_axes";
  shapeInitializer(axesName, axes);
  node("ReduceMax", {in, axesName}, {out}, {OnnxAttr::num("keepdims", keep)});
}

void OnnxGraph::reduceRows(const std::string &in, const std::string &out,
                           int64_t rows, int64_t cols, OnnxReduceView view)
{
  if (view == OnnxReduceView::Rank4)
  {
    const std::string r4 = out + "_r4";
    shapeInitializer(r4 + "_shape", {1, rows, 1, cols});
    node("Reshape", {in, r4 + "_shape"}, {r4});
    reduceMax(r4, out, {0, 1, 2});
    return;
  }
  if (view == OnnxReduceView::TwoStep)
  {
    // The maximum of each row, then of those: a [1] that keeps its axis, so
    // every output here is a tensor of rank one and binds the same way.
    const std::string rowMax = out + "_rowmax";
    reduceMax(in, rowMax, {1});
    reduceMax(rowMax, out, {0}, /*keepDims=*/true);
    return;
  }
  reduceMax(in, out, {0});
}

std::string OnnxGraph::build()
{
  // A chain's initializers run to a gigabyte, so they are never copied: the
  // model is assembled in their own storage, the header written into the
  // room kept in front of them and the rest of the graph appended after.
  // Field order means nothing to protobuf, so the graph carries its
  // initializers first.  Copied out into a model of its own, the weights sat
  // in memory three times over -- the caller's operands, here, and the model
  // -- and on a Threadripper's CPU provider that, not ONNX Runtime, set a
  // gemm rung's peak.
  Pb gname;
  gname.str(2, "xpupeak");           // GraphProto.name

  const size_t graphSize = (m_inits.size() - kHeaderRoom) + m_nodes.size() +
                           gname.b.size() + m_inputs.size() + m_outputs.size();

  Pb opset;
  opset.vint(2, (uint64_t)m_opset); // OperatorSetIdProto.version (default domain)

  // The IR version gates which TensorProto datatypes may appear at all, and
  // it moves with the opset rather than independently: float8 needs IR 9,
  // int4 and the blocked quantization scales need 10, float4 needs 11.
  // Declaring a higher IR version than the types require costs nothing but
  // compatibility with older runtimes, so it tracks the opset exactly.
  const uint64_t irVersion = (m_opset >= 23) ? 11
                           : (m_opset >= 21) ? 10
                           : (m_opset >= 19) ? 9
                                             : 8;

  Pb head;
  head.vint(1, irVersion);          // ModelProto.ir_version
  head.str(2, "xpupeak");           // producer_name
  head.tag(7, 2);                   // ModelProto.graph, length-delimited
  head.varint(graphSize);
  Pb tail;
  tail.str(8, opset.b);             // opset_import

  // Right-aligned in the room, the unused front dropped -- a move of the
  // buffer's contents within itself, not a second buffer.
  const size_t unused = kHeaderRoom - head.b.size();
  std::memcpy(&m_inits[unused], head.b.data(), head.b.size());
  m_inits.reserve(m_inits.size() + m_nodes.size() + gname.b.size() + m_inputs.size() +
                  m_outputs.size() + tail.b.size());
  m_inits.erase(0, unused);
  m_inits += m_nodes;
  m_inits += gname.b;
  m_inits += m_inputs;
  m_inits += m_outputs;
  m_inits += tail.b;
  return std::move(m_inits);
}

// ---------------------------------------------------------------------------
// Model recipes
// ---------------------------------------------------------------------------

// How a recipe spells a layer: MatMul over [M, K] rows, or with `conv` a 1x1
// Conv over [1, K, H, W] with H * W = M -- the same multiply-accumulates,
// named as the operator NPU compilers were first tuned for
// (onnxResidentQdqMatMulModel's `conv1x1`).
namespace
{
struct LayerForm
{
  bool conv;
  int64_t M, H, W;

  LayerForm(int64_t m, bool c) : conv(c), M(m), H(1), W(m)
  {
    // As square a grid as the row count allows.
    while (conv && H * H < M && W % 2 == 0)
    {
      H *= 2;
      W /= 2;
    }
  }
  OnnxDims act(int64_t cols) const
  {
    return conv ? OnnxDims{1, cols, H, W} : OnnxDims{M, cols};
  }
  OnnxDims weight(int64_t in, int64_t out) const
  {
    return conv ? OnnxDims{out, in, 1, 1} : OnnxDims{in, out};
  }
  void layer(OnnxGraph &g, const std::string &x, const std::string &w,
             const std::string &y) const
  {
    // Every attribute spelled out, defaults included: Core ML's converter
    // refuses a Conv without explicit pads ("Required param 'pad' is
    // missing").
    if (conv)
      g.node("Conv", {x, w}, {y},
             {OnnxAttr::list("kernel_shape", {1, 1}),
              OnnxAttr::list("pads", {0, 0, 0, 0}),
              OnnxAttr::list("strides", {1, 1}),
              OnnxAttr::list("dilations", {1, 1}),
              OnnxAttr::num("group", 1)});
    else
      g.node("MatMul", {x, w}, {y});
  }
  // The maximum of each output column, as the [cols] row every form returns
  // -- or, for a MatMul in the TwoStep view, their one maximum.  A
  // convolution reduces its 4-D product directly, in no view.
  void reduce(OnnxGraph &g, const std::string &in, const std::string &out,
              int64_t cols, OnnxReduceView view) const
  {
    if (conv)
      g.reduceMax(in, out, {0, 2, 3});
    else
      g.reduceRows(in, out, M, cols, view);
  }
  OnnxDims reduced(int64_t cols, OnnxReduceView view) const
  {
    return conv ? OnnxDims{cols} : onnxReducedDims(view, cols);
  }
};
} // namespace

std::string onnxMatMulModel(int64_t M, int64_t K, int64_t N, int dtype,
                            const std::string &weightRaw, bool conv1x1)
{
  const LayerForm form(M, conv1x1);
  OnnxGraph g;
  g.reserveInitializers(weightRaw.size());
  g.setOpset(onnxOpsetForDtype(dtype));
  g.input("A", dtype, form.act(K));
  g.initializer("B", dtype, form.weight(K, N), weightRaw);
  form.layer(g, "A", "B", "C");
  g.output("C", dtype, form.act(N));
  return g.build();
}

std::string onnxWeightOnlyMatMulModel(int64_t M, int64_t K, int64_t N, int wDtype,
                                      int64_t blockSize, const std::string &wPacked,
                                      const std::string &wScalesRaw)
{
  OnnxGraph g;
  g.reserveInitializers(wPacked.size() + wScalesRaw.size());
  // The blocked DequantizeLinear is opset 21, as in the resident form.
  g.setOpset(std::max(onnxOpsetForDtype(wDtype), 21));
  g.input("A", ONNX_DT_FLOAT16, {M, K});
  g.initializer("B_q",     wDtype,          {K, N}, wPacked);
  g.initializer("b_scale", ONNX_DT_FLOAT16, {K / blockSize, N}, wScalesRaw);
  g.node("DequantizeLinear", {"B_q", "b_scale"}, {"B_f"},
         {OnnxAttr::num("axis", 0), OnnxAttr::num("block_size", blockSize)});
  g.node("MatMul", {"A", "B_f"}, {"C"});
  g.output("C", ONNX_DT_FLOAT16, {M, N});
  return g.build();
}

std::string onnxTrivialMulModel(int64_t width)
{
  OnnxGraph g;
  g.input("X", ONNX_DT_FLOAT16, {1, width});

  std::string k((size_t)width * 2, '\0');
  {
    uint16_t *h = reinterpret_cast<uint16_t *>(&k[0]);
    for (int64_t i = 0; i < width; i++)
      h[i] = floatToHalf(1.0009765625f);   // not 1.0: nothing to fold away
  }
  g.initializer("K", ONNX_DT_FLOAT16, {1, width}, k);

  g.node("Mul", {"X", "K"}, {"Y"});
  g.output("Y", ONNX_DT_FLOAT16, {1, width});
  return g.build();
}

// A [count] vector of one value in `dtype` (fp32 or fp16), as raw bytes.
static std::string constVector(int64_t count, float v, int dtype)
{
  std::string raw((size_t)onnxElemBytes(dtype, count), '\0');
  if (dtype == ONNX_DT_FLOAT)
  {
    float *f = reinterpret_cast<float *>(&raw[0]);
    for (int64_t i = 0; i < count; i++)
      f[i] = v;
  }
  else
  {
    uint16_t *h = reinterpret_cast<uint16_t *>(&raw[0]);
    const uint16_t hv = floatToHalf(v);
    for (int64_t i = 0; i < count; i++)
      h[i] = hv;
  }
  return raw;
}

// Zero point for a quantized element type, as its own one-byte encoding.
// int8 and the float8 types are symmetric so it is a literal zero; uint8
// centres on 128.  ONNX requires the float8 zero point to be zero, which 0x00
// is in both E4M3FN and E5M2.
static std::string quantZeroPoint(int dtype)
{
  if (dtype == ONNX_DT_UINT8)
    return std::string(1, (char)(unsigned char)128);
  return std::string(1, '\0');
}

std::string onnxQdqMatMulModel(int64_t M, int64_t K, int64_t N,
                               const std::string &weightRaw,
                               float aScale, float bScale, float cScale,
                               int actDtype, int wDtype, bool floatIo,
                               bool conv1x1)
{
  auto f32 = [](float v) {
    std::string s(4, '\0');
    std::memcpy(&s[0], &v, 4);
    return s;
  };
  const std::string actZp = quantZeroPoint(actDtype);
  const std::string wZp   = quantZeroPoint(wDtype);
  const LayerForm form(M, conv1x1);

  OnnxGraph g;
  // The opset follows whichever operand type is newer: float8 cannot be named
  // below 19, int8 needs nothing beyond 17.
  g.setOpset(std::max(onnxOpsetForDtype(actDtype), onnxOpsetForDtype(wDtype)));
  if (floatIo)
    g.input("A", ONNX_DT_FLOAT, form.act(K));
  else
    g.input("A_q", actDtype, form.act(K));

  g.initializer("a_scale", ONNX_DT_FLOAT, {}, f32(aScale));
  g.initializer("a_zp",    actDtype, {}, actZp);
  g.initializer("B_q",     wDtype,   form.weight(K, N), weightRaw);
  g.initializer("b_scale", ONNX_DT_FLOAT, {}, f32(bScale));
  g.initializer("b_zp",    wDtype,   {}, wZp);
  g.initializer("c_scale", ONNX_DT_FLOAT, {}, f32(cScale));
  g.initializer("c_zp",    actDtype, {}, actZp);

  // Quantize on device when the boundary must stay floating point.  Nothing
  // sits between the dequantize and the matmul either way, which is what ORT
  // needs to see to recognise a quantized matmul at all.
  if (floatIo)
    g.node("QuantizeLinear", {"A", "a_scale", "a_zp"}, {"A_q"});
  g.node("DequantizeLinear", {"A_q", "a_scale", "a_zp"}, {"A_f"});
  g.node("DequantizeLinear", {"B_q", "b_scale", "b_zp"}, {"B_f"});
  form.layer(g, "A_f", "B_f", "C_f");
  g.node("QuantizeLinear",   {"C_f", "c_scale", "c_zp"}, {"C_q"});

  if (floatIo)
  {
    g.node("DequantizeLinear", {"C_q", "c_scale", "c_zp"}, {"C"});
    g.output("C", ONNX_DT_FLOAT, form.act(N));
  }
  else
  {
    g.output("C_q", actDtype, form.act(N));
  }
  return g.build();
}

std::string onnxResidentNvfp4MatMulModel(int64_t M, int64_t K, int64_t N,
                                         int64_t blockSize,
                                         const std::string &aPacked,
                                         const std::string &aBlockScales,
                                         const std::string &bPacked,
                                         const std::string &bBlockScales,
                                         float globalScale,
                                         OnnxReduceView view,
                                         bool wholeProduct)
{
  auto f32 = [](float v) {
    std::string s(4, '\0');
    std::memcpy(&s[0], &v, 4);
    return s;
  };

  OnnxGraph g;
  g.reserveInitializers(aPacked.size() + aBlockScales.size() + bPacked.size() +
                        bBlockScales.size());
  g.setOpset(onnxOpsetForDtype(ONNX_DT_FLOAT4E2M1));
  g.input("S", ONNX_DT_FLOAT, {});

  // A blocks along K, which is its second axis; B blocks along K, which is its
  // first.  The reduction axis is the one a group-quantized tensor groups on,
  // and it is a different axis number for each operand.
  g.initializer("A_q",  ONNX_DT_FLOAT4E2M1,   {M, K}, aPacked);
  g.initializer("A_bs", ONNX_DT_FLOAT8E4M3FN, {M, K / blockSize}, aBlockScales);
  g.initializer("B_q",  ONNX_DT_FLOAT4E2M1,   {K, N}, bPacked);
  g.initializer("B_bs", ONNX_DT_FLOAT8E4M3FN, {K / blockSize, N}, bBlockScales);
  g.initializer("gs",   ONNX_DT_FLOAT, {}, f32(globalScale));

  // Level one: the block scales are themselves quantized, and the global scale
  // dequantizes them.  Per-tensor, so no axis and no block size here.
  g.node("DequantizeLinear", {"A_bs", "gs"}, {"A_s"});
  g.node("DequantizeLinear", {"B_bs", "gs"}, {"B_s"});

  // Level two: the data, against the scales just recovered.
  g.node("DequantizeLinear", {"A_q", "A_s"}, {"A_f"},
         {OnnxAttr::num("axis", 1), OnnxAttr::num("block_size", blockSize)});
  g.node("DequantizeLinear", {"B_q", "B_s"}, {"B_f"},
         {OnnxAttr::num("axis", 0), OnnxAttr::num("block_size", blockSize)});

  g.node("MatMul", {"A_f", "B_f"}, {"C"});
  if (wholeProduct)
  {
    g.node("Mul", {"C", "S"}, {"Y"});
    g.output("Y", ONNX_DT_FLOAT, {M, N});
    return g.build();
  }
  g.reduceRows("C", "R", M, N, view);
  g.node("Mul", {"R", "S"}, {"Y"});
  g.output("Y", ONNX_DT_FLOAT, onnxReducedDims(view, N));
  return g.build();
}

std::string onnxResidentWeightOnlyMatMulModel(
    int64_t M, int64_t K, int64_t N, int wDtype, int64_t blockSize,
    const std::string &aRaw, const std::string &wPacked,
    const std::string &wScalesRaw, OnnxLiveShape shape, OnnxReduceView view,
    const std::vector<std::pair<std::string, std::string>> *chain,
    const OnnxLiveSeed *seed)
{
  OnnxGraph g;
  uint64_t bytes = aRaw.size() + wPacked.size() + wScalesRaw.size();
  if (chain)
    for (const auto &l : *chain)
      bytes += l.first.size() + l.second.size();
  if (seed)
    bytes += seed->proj.size() + seed->projScales.size();
  g.reserveInitializers(bytes);
  // The blocked DequantizeLinear (block_size) is opset 21 whatever the
  // weight type: int4 and float4 arrive there anyway, int8 does not.
  g.setOpset(std::max(onnxOpsetForDtype(wDtype), 21));

  // Activations are fp16 and resident, exactly as in the plain throughput
  // model: only the weights are narrow, and only the weights are what a
  // quantized model actually shrinks.  The weight dequantize has nothing but
  // constants on its inputs and a provider is welcome to fold it into a
  // prepack -- that is what a deployment does -- so the runtime dependency
  // goes on the activations, where it keeps the multiply itself live.
  const bool live = (shape == OnnxLiveShape::OperandScaled);
  const bool seeded = live && seed;
  g.input("S", ONNX_DT_FLOAT16, {});
  g.initializer(live ? "A0" : "A", ONNX_DT_FLOAT16,
                {M, seeded ? seed->width : K}, aRaw);
  g.initializer("B_q",     wDtype,          {K, N}, wPacked);
  g.initializer("b_scale", ONNX_DT_FLOAT16, {K / blockSize, N}, wScalesRaw);
  if (seeded)
  {
    // Widened through blocked weights of its own, the node pair every layer
    // here is.
    g.initializer("P_q", wDtype, {seed->width, K}, seed->proj);
    g.initializer("p_scale", ONNX_DT_FLOAT16, {seed->width / blockSize, K},
                  seed->projScales);
    g.node("Mul", {"A0", "S"}, {"X"});
    g.node("DequantizeLinear", {"P_q", "p_scale"}, {"P_f"},
           {OnnxAttr::num("axis", 0), OnnxAttr::num("block_size", blockSize)});
    g.node("MatMul", {"X", "P_f"}, {"A"});
  }
  else if (live)
    g.node("Mul", {"A0", "S"}, {"A"});
  // Blocked dequantize: one scale per `blockSize` rows per column, which is
  // the axis the reduction runs along and therefore the axis a group-quantized
  // model groups on.  No zero point -- the quantization is symmetric.
  g.node("DequantizeLinear", {"B_q", "b_scale"}, {"B_f"},
         {OnnxAttr::num("axis", 0), OnnxAttr::num("block_size", blockSize)});
  g.node("MatMul", {"A", "B_f"}, {"C"});
  std::string product = "C";
  if (chain)
    for (size_t l = 0; l < chain->size(); l++)
    {
      const std::string n = std::to_string(l + 1);
      g.initializer("B_q" + n, wDtype, {N, N}, (*chain)[l].first);
      g.initializer("b_scale" + n, ONNX_DT_FLOAT16, {N / blockSize, N},
                    (*chain)[l].second);
      g.node("DequantizeLinear", {"B_q" + n, "b_scale" + n}, {"B_f" + n},
             {OnnxAttr::num("axis", 0), OnnxAttr::num("block_size", blockSize)});
      g.node("MatMul", {product, "B_f" + n}, {"C" + n});
      product = "C" + n;
    }
  // Output is always Y so every shape is driven identically; only the
  // result-scaled form has a tail multiply to feed it.
  g.reduceRows(product, live ? "Y" : "R", M, N, view);
  if (!live)
    g.node("Mul", {"R", "S"}, {"Y"});
  g.output("Y", ONNX_DT_FLOAT16, onnxReducedDims(view, N));
  return g.build();
}
std::string onnxResidentMatMulModel(int64_t M, int64_t K, int64_t N, int dtype,
                                     const std::string &aRaw,
                                     const std::string &bRaw,
                                     OnnxLiveShape shape,
                                     bool reduceInFloat,
                                     OnnxReduceView view,
                                     const std::vector<std::string> *chain,
                                     const OnnxLiveSeed *seed)
{
  OnnxGraph g;
  uint64_t bytes = aRaw.size() + bRaw.size() + (seed ? seed->proj.size() : 0);
  if (chain)
    for (const std::string &w : *chain)
      bytes += w.size();
  g.reserveInitializers(bytes);
  g.setOpset(onnxOpsetForDtype(dtype));
  const bool live = (shape == OnnxLiveShape::OperandScaled);
  const bool seeded = live && seed;
  // The scalar and the output follow the reduction, not the matmul: casting
  // the product to fp32 means everything downstream of it is fp32 too.
  const int tailDtype = reduceInFloat ? ONNX_DT_FLOAT : dtype;

  // OperandScaled: the runtime scalar multiplies A before the matmul, so
  // nothing downstream is constant and no compiler can evaluate the multiply
  // at build time.  It costs one elementwise pass over A per run -- and on a
  // provider without an elementwise kernel for the datatype it costs an
  // inserted Cast that runs the whole matmul in the wrong width (the CPU EP
  // on fp16 came back equal to its fp32 row, 0.41 against 0.40).  The probe
  // profiles for that and falls back to ResultScaled there.
  //
  // ResultScaled: the scalar multiplies the reduced result instead, which
  // leaves the matmul a product of two constants.  Correct only while
  // constant folding stays disabled, and only on providers whose compiler
  // does not fold on its own -- QNN and OpenVINO both did, leaving the timed
  // runs flat at ~170 us from 1024 to 2048 (98 "TFLOPS" fp32 against a 45
  // TOPS spec).  gemm.cpp guards this form by checking the timings scale
  // with the size.
  g.input("S", live ? dtype : tailDtype, {});
  g.initializer(live ? "A0" : "A", dtype, {M, seeded ? seed->width : K},
                aRaw);
  g.initializer("B", dtype, {K, N}, bRaw);
  if (seeded)
  {
    g.initializer("P", dtype, {seed->width, K}, seed->proj);
    g.node("Mul", {"A0", "S"}, {"X"});
    g.node("MatMul", {"X", "P"}, {"A"});
  }
  else if (live)
    g.node("Mul", {"A0", "S"}, {"A"});

  // ReduceMax, not ReduceSum: summing the rows of A*B equals multiplying the
  // summed rows of A, a rewrite an optimiser is free to make and which would
  // quietly turn this matrix multiply into a matrix-vector one.  Max does not
  // distribute over the product, so the full result has to be computed.
  g.node("MatMul", {"A", "B"}, {"C"});
  std::string product = "C";
  if (chain)
    for (size_t l = 0; l < chain->size(); l++)
    {
      const std::string n = std::to_string(l + 1);
      g.initializer("B" + n, dtype, {N, N}, (*chain)[l]);
      g.node("MatMul", {product, "B" + n}, {"C" + n});
      product = "C" + n;
    }
  // The cast sits after the multiply, so it cannot change the arithmetic being
  // measured -- and the numeric-error row is the independent check on that: a
  // matmul quietly promoted to fp32 would report fp32's rate as well as fp32's
  // error.
  std::string reduceIn = product;
  if (reduceInFloat)
  {
    g.node("Cast", {product}, {"Cf"}, {OnnxAttr::num("to", ONNX_DT_FLOAT)});
    reduceIn = "Cf";
  }
  g.reduceRows(reduceIn, live ? "Y" : "R", M, N, view);
  if (!live)
    g.node("Mul", {"R", "S"}, {"Y"});
  g.output("Y", tailDtype, onnxReducedDims(view, N));
  return g.build();
}
std::string onnxResidentQdqMatMulModel(int64_t M, int64_t K, int64_t N,
                                       const std::string &aRaw,
                                       const std::string &bRaw,
                                       float aScale, float bScale, float cScale,
                                       int actDtype, int wDtype,
                                       OnnxLiveShape shape,
                                       OnnxReduceView view,
                                       const std::vector<std::string> *chain,
                                       float chainWScale,
                                       const OnnxLiveSeed *seed, bool conv1x1)
{
  // Signed activations are symmetric (zero point 0); unsigned ones centre on
  // 128.  TensorRT accepts only the former, x86 MLAS only fuses the latter.
  const std::string actZp = quantZeroPoint(actDtype);
  const std::string wZp   = quantZeroPoint(wDtype);
  auto f32 = [](float v) {
    std::string s(4, '\0');
    std::memcpy(&s[0], &v, 4);
    return s;
  };

  OnnxGraph g;
  // The float-scaled form holds A as fp32 values rather than codes.
  uint64_t bytes = (shape == OnnxLiveShape::OperandScaled ? 4 : 1) * aRaw.size() + bRaw.size() +
                   (seed ? seed->proj.size() : 0);
  if (chain)
    for (const std::string &w : *chain)
      bytes += w.size();
  g.reserveInitializers(bytes);
  // Every quantization scale is a build-time constant, and the runtime
  // dependency enters elsewhere.  A runtime scale looks tidier, since it keeps
  // the dequantize out of constant folding's reach without disabling anything,
  // and ONNX Runtime is happy with it: QLinearMatMul takes its scales as
  // inputs.  TensorRT is not.  It bakes quantization into the engine at build
  // time, and a scale it cannot see until the run means it cannot commit to
  // integer arithmetic.  On an RTX 5060 that showed as 20 TOPS --
  // indistinguishable from the same card's fp32 and a third of its fp16.
  // With constant scales the same test reads 125 TOPS, 1.9x the fp16 rate,
  // which is what int8 tensor cores are supposed to do.
  g.setOpset(std::max(onnxOpsetForDtype(actDtype), onnxOpsetForDtype(wDtype)));
  const LayerForm form(M, conv1x1);
  const bool resultScaled = (shape == OnnxLiveShape::ResultScaled);
  const bool seeded = !resultScaled && seed;
  // The live pass writes the codes the first layer reads, or the seed's.
  const int64_t aCols = seeded ? seed->width : K;
  const std::string liveCodes = seeded ? "X_q" : "A_q";
  g.input("S", ONNX_DT_FLOAT, {});
  g.initializer("a_scale", ONNX_DT_FLOAT, {}, f32(aScale));
  g.initializer("a_zp",    actDtype, {}, actZp);
  g.initializer("B_q",     wDtype,   form.weight(K, N), bRaw);
  g.initializer("b_scale", ONNX_DT_FLOAT, {}, f32(bScale));
  g.initializer("b_zp",    wDtype,   {}, wZp);
  g.initializer("c_scale", ONNX_DT_FLOAT, {}, f32(cScale));
  g.initializer("c_zp",    actDtype, {}, actZp);

  // Where the runtime dependency enters, by shape.  Every form leaves the
  // DQ -> MatMul -> Q adjacency ORT matches on untouched and every scale a
  // build-time constant, which is what TensorRT needs to commit to integer
  // arithmetic; they differ in what sits in front of the activations'
  // dequantize and what that costs per run.  With a seed, each live form
  // runs over the seed's `width` columns instead of all K of A's.
  switch (shape)
  {
  case OnnxLiveShape::ResultScaled:
    // Nothing in front: the multiply is a product of constants and the
    // scalar scales the reduced result.  Foldable, guarded by timing.
    g.initializer("A_q", actDtype, form.act(K), aRaw);
    break;

  case OnnxLiveShape::Add0:
    // A runtime zero added to the codes (ZA holds literal zero): a+0 is a in
    // every dtype here, with no overflow, NaN or denormal risk, so every
    // value is bit-identical and only the load-time folding becomes
    // impossible.  One int8 pass over A.  Not a quantized node unit, so a
    // provider that takes int8 only inside QDQ patterns refuses it -- QNN
    // HTP fails the bare ElementWiseAdd at backend validation.
    g.initializer("A_q0", actDtype, form.act(aCols), aRaw);
    g.input("ZA", actDtype, {});
    g.node("Add", {"A_q0", "ZA"}, {liveCodes});
    break;

  case OnnxLiveShape::QdqAdd0:
    // The same zero, added as a quantized op: both operands dequantized by
    // the activation scale, the sum requantized by it.  Requantizing a+0
    // with the scale a was quantized by returns a's own code, so the values
    // are still bit-identical, and this is the shape a quantized model uses
    // for an elementwise op -- ORT fuses it to QLinearAdd on the CPU and a
    // QDQ-only backend compiles it as a quantized add.
    g.initializer("A_q0", actDtype, form.act(aCols), aRaw);
    g.input("ZA", actDtype, {});
    g.node("DequantizeLinear", {"A_q0", "a_scale", "a_zp"}, {"A_f0"});
    g.node("DequantizeLinear", {"ZA",   "a_scale", "a_zp"}, {"ZA_f"});
    g.node("Add",              {"A_f0", "ZA_f"},            {"A_fs"});
    g.node("QuantizeLinear",   {"A_fs", "a_scale", "a_zp"}, {liveCodes});
    break;

  case OnnxLiveShape::OperandScaled:
  {
    // The transformer block's projection shape: the activations are held as
    // the fp32 values their codes dequantize to, scaled by the runtime
    // scalar and quantized on device.  Every value is exactly a code times
    // the scale, so quantizing it back returns the same code and the
    // multiply sees the same operands as every other form.  Costs an fp32
    // pass and a quantize over A per run, and four bytes per element of
    // model -- the price of a form that any QDQ-capable provider accepts.
    const int64_t count = M * aCols;
    std::string af((size_t)count * 4, '\0');
    float *f = reinterpret_cast<float *>(&af[0]);
    const bool unsigned8 = (actDtype == ONNX_DT_UINT8);
    for (int64_t i = 0; i < count; i++)
    {
      const int code = unsigned8
          ? (int)(unsigned char)aRaw[(size_t)i] - 128
          : (int)(signed char)aRaw[(size_t)i];
      f[i] = (float)code * aScale;
    }
    g.initializer("A_f0", ONNX_DT_FLOAT, form.act(aCols), af);
    g.node("Mul",            {"A_f0", "S"},               {"A_fs"});
    g.node("QuantizeLinear", {"A_fs", "a_scale", "a_zp"}, {liveCodes});
    break;
  }
  }

  // The seed widened into the first layer's codes by one more quantized node
  // unit, its product quantized by a scale of its own.
  if (seeded)
  {
    g.initializer("P_q",     wDtype, form.weight(seed->width, K), seed->proj);
    g.initializer("p_scale", ONNX_DT_FLOAT, {}, f32(seed->projScale));
    g.initializer("h_scale", ONNX_DT_FLOAT, {}, f32(seed->outScale));
    g.node("DequantizeLinear", {"X_q", "a_scale", "a_zp"}, {"X_f"});
    g.node("DequantizeLinear", {"P_q", "p_scale", "b_zp"}, {"P_f"});
    form.layer(g, "X_f", "P_f", "H_f");
    g.node("QuantizeLinear",   {"H_f", "h_scale", "a_zp"}, {"A_q"});
  }

  // Untouched DQ -> MatMul -> Q; the reduction hangs off the far side.
  g.node("DequantizeLinear", {"A_q", seeded ? "h_scale" : "a_scale", "a_zp"},
         {"A_f"});
  g.node("DequantizeLinear", {"B_q", "b_scale", "b_zp"}, {"B_f"});
  form.layer(g, "A_f", "B_f", "C_f");
  g.node("QuantizeLinear",   {"C_f", "c_scale", "c_zp"}, {"C_q"});
  // Each chained layer is the same node unit fed the last one's codes, so the
  // DQ -> MatMul adjacency holds for every layer.
  std::string codes = "C_q";
  if (chain && !chain->empty())
  {
    g.initializer("cw_scale", ONNX_DT_FLOAT, {}, f32(chainWScale));
    for (size_t l = 0; l < chain->size(); l++)
    {
      const std::string n = std::to_string(l + 1);
      g.initializer("B_q" + n, wDtype, form.weight(N, N), (*chain)[l]);
      g.node("DequantizeLinear", {codes, "c_scale", "c_zp"}, {"X_f" + n});
      g.node("DequantizeLinear", {"B_q" + n, "cw_scale", "b_zp"}, {"B_f" + n});
      form.layer(g, "X_f" + n, "B_f" + n, "C_f" + n);
      g.node("QuantizeLinear",   {"C_f" + n, "c_scale", "c_zp"}, {"C_q" + n});
      codes = "C_q" + n;
    }
  }
  // Dequantize before reducing, not after.  Reducing the quantized result
  // directly saves a pass over it and ONNX Runtime accepts it, but it is not
  // the shape a quantized graph normally takes -- a QuantizeLinear is
  // followed by a DequantizeLinear -- and TensorRT rejects the short version
  // outright: "Node n4 cannot be quantized by n3.  You might want to add a DQ
  // node before n4."  The standard pattern costs one full-width pass, about a
  // fifth of the measured rate, and is what real quantized layers do anyway.
  g.node("DequantizeLinear", {codes, "c_scale", "c_zp"}, {"C_d"});
  // The result-scaled form needs the tail multiply to depend on S; the live
  // forms already do (through the operand, or through ZA) and reduce
  // straight into the output.  In the Add forms S is a graph input nothing
  // consumes, which is legal and free, so every form is driven identically.
  form.reduce(g, "C_d", resultScaled ? "R" : "Y", N, view);
  if (resultScaled)
    g.node("Mul", {"R", "S"}, {"Y"});
  g.output("Y", ONNX_DT_FLOAT, form.reduced(N, view));
  return g.build();
}

std::string onnxResidentConvModel(int64_t channels, int64_t spatial,
                                  int64_t kernel, int64_t stride, int64_t group,
                                  int dtype, const std::string &xRaw,
                                  const std::string &wRaw)
{
  const int64_t pad = (kernel - 1) / 2;   // an output side of spatial / stride
  const int64_t inPerGroup = channels / group;

  OnnxGraph g;
  g.reserveInitializers(xRaw.size() + wRaw.size());
  g.setOpset(onnxOpsetForDtype(dtype));
  g.input("S", dtype, {});
  g.initializer("X0", dtype, {1, channels, spatial, spatial}, xRaw);
  g.initializer("W",  dtype, {channels, inPerGroup, kernel, kernel}, wRaw);

  g.node("Mul", {"X0", "S"}, {"X"});
  g.node("Conv", {"X", "W"}, {"Y"},
         {OnnxAttr::list("kernel_shape", {kernel, kernel}),
          OnnxAttr::list("pads", {pad, pad, pad, pad}),
          OnnxAttr::list("strides", {stride, stride}),
          OnnxAttr::list("dilations", {1, 1}),
          OnnxAttr::num("group", group)});

  // Down to one value per output channel: the result is otherwise as large as
  // the input and would be measured crossing the host boundary rather than
  // being computed.
  g.reduceMax("Y", "R", {0, 2, 3});
  g.output("R", dtype, {channels});
  return g.build();
}

std::string onnxResidentActivationModel(int64_t rows, int64_t cols, int dtype,
                                        OnnxActivation act,
                                        const std::string &xRaw,
                                        OnnxReduceView view)
{
  OnnxGraph g;
  g.reserveInitializers(xRaw.size());
  // The runtime scalar scales the resident tensor *before* the operation.
  // Scaling the reduced result instead leaves everything up to the reduction
  // a constant expression, and a vendor compiler evaluates it at build time
  // -- OpenVINO did, and so did Core ML for the reference graph (a flat
  // 46 us at every size), which left the rows measuring dispatch against
  // dispatch.  The multiply is in the reference graph too, so it subtracts
  // out of every row along with the read and the reduction.
  g.input("S", dtype, {});
  g.initializer("X0", dtype, {rows, cols}, xRaw);
  g.node("Mul", {"X0", "S"}, {"X"});

  std::string out = "X";
  switch (act)
  {
  case OnnxActivation::None:
    break;

  case OnnxActivation::Silu:
    // x * sigmoid(x): the gate in a SwiGLU feed-forward.
    g.node("Sigmoid", {"X"}, {"Sg"});
    g.node("Mul", {"X", "Sg"}, {"A"});
    out = "A";
    break;

  case OnnxActivation::Softmax:
    g.node("Softmax", {"X"}, {"A"}, {OnnxAttr::num("axis", -1)});
    out = "A";
    break;

  case OnnxActivation::LayerNorm:
  {
    // Opset 17 has LayerNormalization as one node, scale and bias supplied.
    g.initializer("Ln_scale", dtype, {cols}, constVector(cols, 1.0f, dtype));
    g.initializer("Ln_bias",  dtype, {cols}, constVector(cols, 0.0f, dtype));
    g.node("LayerNormalization", {"X", "Ln_scale", "Ln_bias"}, {"A"},
           {OnnxAttr::num("axis", -1)});
    out = "A";
    break;
  }
  }

  g.reduceRows(out, "Y", rows, cols, view);
  g.output("Y", dtype, onnxReducedDims(view, cols));
  return g.build();
}

std::string onnxTransferModel(OnnxTransfer dir, int64_t elems)
{
  OnnxGraph g;
  const int64_t cols = kOnnxTransferCols;
  const int64_t rows = elems / cols;
  switch (dir)
  {
  case OnnxTransfer::ToDevice:
    // Everything arrives; one row goes back.  Gather rather than a
    // reduction: a reduction reads the whole tensor on the device, and on a
    // provider with no real host transfer that read *is* the measurement --
    // the CPU EP reported 4 GB/s for a "transfer" that never happens, which
    // was its fp16 reduction rate and nothing else.  Picking one row still
    // forces the whole input across, because a graph input is materialised
    // in full before any kernel sees it; 8 KB back against 16 MB and more
    // in cannot be seen.
    g.input("X", ONNX_DT_FLOAT16, {rows, cols});
    {
      std::string idx(sizeof(int64_t), '\0');
      g.initializer("idx", ONNX_DT_INT64, {1}, idx);   // row 0
    }
    g.node("Gather", {"X", "idx"}, {"Y"}, {OnnxAttr::num("axis", 0)});
    g.output("Y", ONNX_DT_FLOAT16, {1, cols});
    break;

  case OnnxTransfer::RoundTrip:
    // Squared rather than scaled: same shape on both operands avoids
    // broadcasting, which some providers decline, and needs no constant.
    g.input("X", ONNX_DT_FLOAT16, {rows, cols});
    g.node("Mul", {"X", "X"}, {"Y"});
    g.output("Y", ONNX_DT_FLOAT16, {rows, cols});
    break;

  case OnnxTransfer::ComputeOnly:
    // The round trip minus the return journey.  The result is picked from
    // with a Gather, not summarised with a reduction: a reduction would read
    // the whole result back on the device, and that extra pass would be
    // subtracted out of the return trip along with everything else, flattering
    // it.  Gathering one row leaves exactly the round trip's work minus the
    // journey home.
    g.input("X", ONNX_DT_FLOAT16, {rows, cols});
    {
      std::string idx(sizeof(int64_t), '\0');
      g.initializer("idx", ONNX_DT_INT64, {1}, idx);
    }
    g.node("Mul", {"X", "X"}, {"T"});
    g.node("Gather", {"T", "idx"}, {"Y"}, {OnnxAttr::num("axis", 0)});
    g.output("Y", ONNX_DT_FLOAT16, {1, cols});
    break;
  }
  return g.build();
}

// ---------------------------------------------------------------------------
// Transformer decoder block
// ---------------------------------------------------------------------------

namespace
{

// Deterministic weights in [-0.25, 0.25), halved from the GEMM recipe's
// [-0.5, 0.5).  A single projection is fine with the full range, but the
// block chains seven of them and downstream of attention the SwiGLU squares
// the magnitudes (`G * sigmoid(G) * U`): at [-0.5, 0.5) the 5504-deep down
// projection overflows fp16 at every prompt length, and every
// fp16-arithmetic variant (fp16, int4_weight, int8_weight, fp4_weight) would
// ReduceMax into inf.  The deterministic generator makes the absmax walk
// exhaustive rather than sampled: at the halved range the largest value
// anywhere in the block is 1954, at the 64-token prompt (1156 at 512 tokens
// and 1150 at 2048, whose input is a seed's rank-64 widening, and 22 while
// decoding), 33x under fp16's 65504.  Small magnitudes remain the point --
// accumulation over thousands of terms stays away from the NaN/denormal slow
// paths raw random bit patterns would hit.  What does land under fp16's
// smallest normal is the tail of three reads and what they feed: sigmoid(G),
// where the gate runs widest at 64 tokens (9%, and 5% and 3% of the SiLU and
// the SwiGLU product after it) and 2-3% of it at 512 and 2048, the softmax at
// 2048 tokens (3%), and the attention average over a long context (3% at
// 8192).  Nothing else reaches 1%.
//
// Position-hashed rather than a running sequence, because onnxFillBlockedWeights
// has to visit each block twice -- once for its maximum, once to quantize
// against it -- and drawing from the same generator is what makes every
// precision row multiply the *same* matrix, differing only in how it is stored.
// `spread` is the width of the range; only the prompt's seed widening asks for
// another.
std::string blockWeights(int64_t rows, int64_t cols, uint32_t seed, int dtype,
                         float spread = 0.5f)
{
  std::string raw((size_t)onnxElemBytes(dtype, rows * cols), '\0');
  float    *f = reinterpret_cast<float *>(&raw[0]);
  uint16_t *h = reinterpret_cast<uint16_t *>(&raw[0]);
  for (int64_t i = 0; i < rows; i++)
    for (int64_t j = 0; j < cols; j++)
    {
      const float   v = onnxMixedWeightAt(i, j, seed) * spread;
      const int64_t k = i * cols + j;
      switch (dtype)
      {
      case ONNX_DT_FLOAT:    f[k] = v; break;
      case ONNX_DT_BFLOAT16: h[k] = floatToBf16(v); break;
      default:               h[k] = floatToHalf(v); break;
      }
    }
  return raw;
}

// One scalar of `dtype` (fp32, fp16 or bf16), as raw bytes.
std::string floatScalar(float v, int dtype)
{
  if (dtype == ONNX_DT_FLOAT)
  {
    std::string s(4, '\0');
    std::memcpy(&s[0], &v, 4);
    return s;
  }
  std::string s(2, '\0');
  uint16_t h = (dtype == ONNX_DT_BFLOAT16) ? floatToBf16(v) : floatToHalf(v);
  std::memcpy(&s[0], &h, 2);
  return s;
}

// The KV cache, quantized per tensor.  Values are stored spending the whole
// range and the scale quarters them back, so the dequantized cache holds the
// same [-0.25, 0.25) the floating-point one does -- the row then differs from
// its fp16 sibling in how the cache was *stored* and in nothing else.
std::string quantBlockWeights(int64_t rows, int64_t cols, uint32_t seed,
                              int dtype)
{
  std::string raw((size_t)onnxElemBytes(dtype, rows * cols), '\0');
  for (int64_t i = 0; i < rows; i++)
    for (int64_t j = 0; j < cols; j++)
      onnxStoreQuantElem(&raw[0], i * cols + j, dtype,
                         onnxMixedWeightAt(i, j, seed) * 2.0f);
  return raw;
}

// Quantization scale for a K-deep dot product's result: four sigma of the sum
// mapped onto the widest 8-bit code, exactly as gemm.cpp's qdqOutputScale
// does.  Each projection has its own K, so each gets its own.  Like gemm's,
// it assumes operands in [-1, 1], which the block's are not.  Most of its
// products are far smaller, so their codes are coarse; the down projection's
// output is the exception.  At 512 tokens 60% of it lies beyond
// 127 * blockQdqScale(5504) on fp32 values (10% before the prompt entered
// through the seed, whose rank-64 input widens it), and in the int8 graph
// itself -- fake quantization at every QuantizeLinear/DequantizeLinear
// boundary, inputs at blockQdqScale(d), outputs at blockQdqScale(K) -- 8% of
// it saturates (0% before the seed).  The two methods differ and neither
// number is the other's.
float blockQdqScale(int64_t K)
{
  return (float)(4.0 * std::sqrt((double)K) / 3.0 / 127.0);
}

} // namespace

std::string onnxBlockModel(const OnnxBlockShape &sh)
{
  const int64_t d    = sh.dModel;
  const int64_t H    = sh.heads;
  const int64_t Dh   = sh.headDim;
  const int64_t ffn  = sh.ffnHidden;
  const int64_t S    = sh.seq;
  const bool    decode = sh.kvLen > 0;
  const int64_t ctx  = decode ? sh.kvLen : S;   // keys/values attended over
  const int     act  = sh.actDtype;

  OnnxGraph g;

  // The opset is the highest any part of this graph needs, and a narrow weight
  // type or DequantizeLinear's block_size attribute (opset 21) can raise it
  // independently of the arithmetic being measured.
  {
    int opset = std::max(onnxOpsetForDtype(act), onnxOpsetForDtype(sh.wDtype));
    if (sh.qdq)
      opset = std::max(opset, onnxOpsetForDtype(sh.qActDtype));
    // A quantized cache dequantized by a *half-precision* scale needs opset 19
    // on the strength of the scale alone.  int8 is expressible at 17 and
    // onnxOpsetForDtype says so, but DequantizeLinear did not accept anything
    // but an fp32 scale until 19, and a graph that declares 17 is refused with
    // "Type 'tensor(float16)' of input parameter (kv_scale) ... is invalid" --
    // a message about the scale, in a graph whose point is the cache.  The
    // weight-only path never hit this because its own block_size attribute
    // already forces 21.
    if (sh.kvDtype)
    {
      opset = std::max(opset, onnxOpsetForDtype(sh.kvDtype));
      if (act != ONNX_DT_FLOAT) opset = std::max(opset, 19);
    }
    if (sh.wBlock > 0) opset = std::max(opset, 21);
    g.setOpset(opset);
  }

  // The activations are a constant scaled by a runtime scalar, and the result
  // leaves as one reduced row.  Passing a [S, d] tensor in and out each run
  // costs a discrete GPU two host transfers it does not otherwise need -- 4 MB
  // against a 1.9 ms layer on an RTX 5060, about 15% -- while the weights, the
  // thing the layer is actually made of, are resident either way.  Scaling by
  // a runtime value also keeps every node downstream of it non-constant, which
  // is what the floating-point variants rely on.  The quantized ones need more
  // than that -- a weight dequantize has nothing but constants on its inputs --
  // so block.cpp disables constant folding for all of them alike.
  //
  // A long prompt scales a [S, seedWidth] seed rather than its whole input,
  // and one more multiply widens the seed into the [S, d] activations: the
  // GEMM chains' narrow way in (OnnxLiveSeed), for the same reason.  Over the
  // whole input the scaling was the largest single node in QNN's fp16 layer
  // at 512 tokens -- a quarter of its cycles, 6.4 an element on the vector
  // units -- and a real layer does not have it.  The widening is
  // seedWidth / d of one projection, a quarter of a percent of the layer, and
  // is not counted.  Its weights spread over [-a, a), a = sqrt(3 / seedWidth),
  // so seedWidth products of the seed's [-0.25, 0.25) values sum to the plain
  // input's rms of 0.144; the input is rank seedWidth all the same, which is
  // what moves the magnitudes quoted at blockWeights and blockQdqScale.
  g.input("S", act, {});
  if (sh.seedWidth > 0)
  {
    const int64_t w = sh.seedWidth;
    g.initializer("X0", act, {S, w}, blockWeights(S, w, 0xa5a5a5a5u, act));
    g.initializer("Xp", act, {w, d},
                  blockWeights(w, d, 0x5eed5eedu, act,
                               2.0f * std::sqrt(3.0f / (float)w)));
    g.node("Mul", {"X0", "S"}, {"Xs"});
    g.node("MatMul", {"Xs", "Xp"}, {"X"});
  }
  else
  {
    g.initializer("X0", act, {S, d}, blockWeights(S, d, 0xa5a5a5a5u, act));
    g.node("Mul", {"X0", "S"}, {"X"});
  }

  // ---- Quantization constants, shared by every projection ----------------
  //
  // Present only in the W8A8 form.  Every scale is a build-time constant: a
  // runtime one keeps the dequantize out of constant folding's reach without
  // disabling an optimizer, and ONNX Runtime accepts it, but TensorRT bakes
  // quantization into the engine when it builds and a scale it cannot see
  // until the run leaves it unable to commit to integer arithmetic.  See
  // onnxResidentQdqMatMulModel, where the same choice cost 6x.
  if (sh.qdq)
  {
    // One activation scale for all seven projections: blockQdqScale(d), which
    // is four sigma of a d-deep product of [-1, 1] operands.  No one scale
    // fits every input here -- their rms runs from 0.003 (the attention
    // average while decoding) to 18 (the SwiGLU product at 512 tokens) --
    // and this one takes the side where little saturates, 2% of that SwiGLU
    // product: most codes are zero instead, 90% of the layer input's and 95%
    // of the attention average's at 512 tokens.  Sized for the block's own
    // [-0.25, 0.25) operands, a sixteenth of this, it would saturate a third
    // of the SwiGLU product and still round the decoding attention average to
    // zero.
    // Neither costs a rate anything on integer units that do not skip zeros,
    // and this row measures rate, not accuracy; what a real deployment does
    // instead is calibrate per tensor.
    //
    // **The scales are fp32 and cannot be anything else.**  QuantizeLinear has
    // taken half-precision scales since opset 19, and spelling them that way
    // in a half-precision block is the obvious move -- it keeps the whole graph
    // at one width.  It produces a model that is valid right up until ORT
    // rewrites it: the QDQ selector fuses DequantizeLinear/MatMul/Quantize into
    // QLinearMatMul, which carries fp32 scales and nothing else, and the
    // rewritten graph then fails its own type check with "Type
    // 'tensor(float16)' of input parameter (U_cs) of operator (QLinearMatMul)
    // is invalid".  The message reads as though the emitted graph were broken
    // and it was not -- the same trap float8 hit from the other direction, and
    // the same lesson: check what ORT rewrote the graph into.
    //
    // Holding the fusion off with keepQdqUnfused is the wrong answer here.
    // Fusing is the entire point of an int8 row; a graph that stays unfused
    // dequantizes and multiplies in float, which the caller's fusion check
    // rejects anyway.  So the scales are fp32 and `projection` casts across
    // the boundary instead.
    g.initializer("qa_scale", ONNX_DT_FLOAT, {},
                  floatScalar(blockQdqScale(d), ONNX_DT_FLOAT));
    g.initializer("qa_zp", sh.qActDtype, {}, quantZeroPoint(sh.qActDtype));
    // Weights are packed to spend the type's full code range (see the `packed`
    // loop in `projection`), so the dequantize scale must fold in both the
    // format's native step (1/127, 1/6, ...) and the block's 0.25 magnitude
    // shrink so that every row -- fp16, QDQ, blocked-weight, fp32 -- multiplies
    // the same matrix of [-0.25, 0.25) weights.
    g.initializer("qw_scale", ONNX_DT_FLOAT, {},
                  floatScalar(onnxQuantScaleFor(sh.wDtype) * 0.25f,
                              ONNX_DT_FLOAT));
    g.initializer("qw_zp", sh.wDtype, {}, quantZeroPoint(sh.wDtype));
  }

  // ---- One projection, in whichever precision the shape asks for ---------
  //
  // The three forms differ here and nowhere else.  Attention, softmax, the
  // SwiGLU and the residuals stay in `actDtype` in all of them, which is both
  // what quantized inference does in practice and what keeps the rows
  // comparable: whatever separates two of them is the projection precision,
  // because nothing else moved.
  //
  // Distinct seeds so no two projections share a matrix; a repeated weight
  // would let a runtime cache or fold work that a real model cannot.
  auto projection = [&](const std::string &out, const std::string &in,
                        const std::string &w, int64_t K, int64_t N,
                        uint32_t seed)
  {
    if (sh.qdq)
    {
      // Canonical QDQ: quantize the activations, dequantize both operands
      // into the multiply, quantize the result and dequantize it back out.
      // Nothing may sit between a DequantizeLinear and the MatMul or ORT
      // stops recognising a quantized matmul, and the closing Q must be
      // followed by a DQ or TensorRT refuses to build the engine -- both
      // learned the hard way in onnxResidentQdqMatMulModel.
      std::string packed;
      packed.assign((size_t)K * (size_t)N, '\0');
      for (int64_t i = 0; i < K; i++)
        for (int64_t j = 0; j < N; j++)
          onnxStoreQuantElem(&packed[0], i * N + j, sh.wDtype,
                             onnxMixedWeightAt(i, j, seed) * 2.0f);
      g.initializer(w + "_q", sh.wDtype, {K, N}, packed);

      const std::string cs = out + "_cs";
      g.initializer(cs, ONNX_DT_FLOAT, {},
                    floatScalar(blockQdqScale(K), ONNX_DT_FLOAT));

      // The quantization boundary is fp32 because QLinearMatMul's scales are
      // (see above), so a half-precision block casts into it and back out.
      // The casts sit *outside* the Q/DQ pattern -- before the first
      // QuantizeLinear and after the last DequantizeLinear -- so the
      // DequantizeLinear-to-MatMul adjacency ORT matches on is untouched.
      //
      // They are two passes over an activation tensor per projection, which is
      // 2 MB at the 512-token prompt against 54 GFLOP of layer, and 4 KB while
      // decoding -- nothing to a GPU or a CPU, and the prompt's fp32 form in
      // block.cpp has none.  Casting the *weights* would cost everywhere, and
      // is why they are quantized offline into the initializer instead.
      const std::string src = (act == ONNX_DT_FLOAT) ? in : out + "_i32";
      if (act != ONNX_DT_FLOAT)
        g.node("Cast", {in}, {src}, {OnnxAttr::num("to", ONNX_DT_FLOAT)});

      const std::string dst = (act == ONNX_DT_FLOAT) ? out : out + "_o32";
      g.node("QuantizeLinear",   {src, "qa_scale", "qa_zp"},         {out + "_aq"});
      g.node("DequantizeLinear", {out + "_aq", "qa_scale", "qa_zp"}, {out + "_af"});
      g.node("DequantizeLinear", {w + "_q", "qw_scale", "qw_zp"},    {w + "_f"});
      g.node("MatMul",           {out + "_af", w + "_f"},            {out + "_mm"});
      g.node("QuantizeLinear",   {out + "_mm", cs, "qa_zp"},         {out + "_cq"});
      g.node("DequantizeLinear", {out + "_cq", cs, "qa_zp"},         {dst});
      if (act != ONNX_DT_FLOAT)
        g.node("Cast", {dst}, {out}, {OnnxAttr::num("to", act)});
      return;
    }

    if (sh.wBlock > 0)
    {
      // Blocked weight-only: one scale per `wBlock` rows per column, along the
      // reduction axis, which is the form AWQ, GPTQ and ORT's own MatMulNBits
      // all have.  The arithmetic stays `actDtype` -- the weights are unpacked
      // on the way into the multiply -- so what the narrow type buys is weight
      // traffic, which is why the decode rows are where it shows and the
      // compute-bound prefill rows mostly are not.
      std::string packed, scales;
      onnxFillBlockedWeights(packed, scales, K, N, sh.wBlock, seed, sh.wDtype);
      // onnxFillBlockedWeights quantizes against the raw onnxMixedWeightAt
      // values; fold the block's magnitude shrink into the per-block fp16
      // scales so this row also multiplies the same [-0.25, 0.25) matrix.
      // Halving is exact in fp16 (an exponent decrement), so the stored codes
      // are untouched.
      {
        uint16_t *sc = reinterpret_cast<uint16_t *>(&scales[0]);
        const size_t n = (size_t)(K / sh.wBlock) * (size_t)N;
        for (size_t i = 0; i < n; i++)
          sc[i] = floatToHalf(halfToFloat(sc[i]) * 0.5f);
      }
      g.initializer(w + "_q", sh.wDtype, {K, N}, packed);
      g.initializer(w + "_s", act, {K / sh.wBlock, N}, scales);
      g.node("DequantizeLinear", {w + "_q", w + "_s"}, {w + "_f"},
             {OnnxAttr::num("axis", 0), OnnxAttr::num("block_size", sh.wBlock)});
      g.node("MatMul", {in, w + "_f"}, {out});
      return;
    }

    g.initializer(w, act, {K, N}, blockWeights(K, N, seed, act));
    g.node("MatMul", {in, w}, {out});
  };

  // 1/sqrt(head_dim), the standard attention scale.
  g.initializer("scale", act, {},
                floatScalar(1.0f / std::sqrt((float)Dh), act));

  g.shapeInitializer("sh_heads", {S, H, Dh});
  g.shapeInitializer("sh_flat",  {S, d});

  // ---- QKV projection ----------------------------------------------------
  projection("Q",    "X", "Wq", d, d, 0x11111111u);
  projection("Knew", "X", "Wk", d, d, 0x22222222u);
  projection("Vnew", "X", "Wv", d, d, 0x33333333u);

  g.node("Reshape",   {"Q", "sh_heads"}, {"Qr"});
  g.node("Transpose", {"Qr"}, {"Qh"}, {OnnxAttr::list("perm", {1, 0, 2})});

  // ---- Attention ---------------------------------------------------------
  // Decode reads a constant cache; prefill builds K/V from this pass.  The
  // K side is stored/produced already transposed to [H, Dh, ctx] so the
  // score matmul needs no extra transpose at run time.
  //
  // The cache stays in `actDtype` in every variant.  Quantizing it is a third
  // axis and a different measurement -- an unfused dequantize would read the
  // whole cache back at full width on every token, which is the shape nobody
  // deploys.
  if (decode && sh.kvDtype && sh.kvDtype != act)
  {
    // A quantized cache, dequantized on the way into attention.  Nothing sits
    // between the DequantizeLinear and the MatMul, the arrangement ORT needs
    // to recognise a quantized matmul at all -- but there is no quantized
    // *batched* matmul for it to recognise, which is the question this row
    // exists to ask rather than an oversight.  Whether the provider folds the
    // dequantize into its attention kernel or reads the whole cache back at
    // full width every token is what the caller's fusion check reports.
    g.initializer("kv_scale", act, {},
                  floatScalar(onnxQuantScaleFor(sh.kvDtype) / 4.0f, act));
    g.initializer("kv_zp", sh.kvDtype, {}, quantZeroPoint(sh.kvDtype));
    g.initializer("Kc_q", sh.kvDtype, {H, Dh, ctx},
                  quantBlockWeights(H * Dh, ctx, 0x88888888u, sh.kvDtype));
    g.initializer("Vc_q", sh.kvDtype, {H, ctx, Dh},
                  quantBlockWeights(H * ctx, Dh, 0x99999999u, sh.kvDtype));
    g.node("DequantizeLinear", {"Kc_q", "kv_scale", "kv_zp"}, {"Kc"});
    g.node("DequantizeLinear", {"Vc_q", "kv_scale", "kv_zp"}, {"Vc"});
  }
  else if (decode)
  {
    g.initializer("Kc", act, {H, Dh, ctx},
                  blockWeights(H * Dh, ctx, 0x88888888u, act));
    g.initializer("Vc", act, {H, ctx, Dh},
                  blockWeights(H * ctx, Dh, 0x99999999u, act));
  }
  else
  {
    g.node("Reshape",   {"Knew", "sh_heads"}, {"Kr"});
    g.node("Transpose", {"Kr"}, {"Kc"}, {OnnxAttr::list("perm", {1, 2, 0})});
    g.node("Reshape",   {"Vnew", "sh_heads"}, {"Vr"});
    g.node("Transpose", {"Vr"}, {"Vc"}, {OnnxAttr::list("perm", {1, 0, 2})});
  }

  g.node("MatMul",  {"Qh", "Kc"},      {"Scores"});
  g.node("Mul",     {"Scores", "scale"}, {"ScoresS"});
  g.node("Softmax", {"ScoresS"}, {"P"}, {OnnxAttr::num("axis", -1)});
  g.node("MatMul",  {"P", "Vc"}, {"Ctx"});

  g.node("Transpose", {"Ctx"}, {"CtxT"}, {OnnxAttr::list("perm", {1, 0, 2})});
  g.node("Reshape",   {"CtxT", "sh_flat"}, {"CtxF"});
  projection("AttnOut", "CtxF", "Wo", d, d, 0x44444444u);
  g.node("Add",       {"X", "AttnOut"}, {"R1"});

  // ---- SwiGLU feed-forward ----------------------------------------------
  projection("G", "R1", "Wg", d, ffn, 0x55555555u);
  projection("U", "R1", "Wu", d, ffn, 0x66666666u);
  g.node("Sigmoid", {"G"}, {"Gs"});
  g.node("Mul",     {"G", "Gs"}, {"Act"});      // SiLU
  g.node("Mul",     {"Act", "U"}, {"Hh"});
  projection("Down", "Hh", "Wd", ffn, d, 0x77777777u);
  g.node("Add",     {"R1", "Down"}, {"Y"});

  // ReduceMax rather than ReduceSum: summing rows of a product equals
  // multiplying the summed rows, a rewrite that would let an optimiser shrink
  // the work.  See onnxResidentMatMulModel.
  g.reduceRows("Y", "Yr", S, d, sh.reduceView);
  g.output("Yr", act, onnxReducedDims(sh.reduceView, d));
  if (decode)
  {
    // Keeps the K/V projections live, and mirrors the cache write a real
    // decode step performs.  Both are one row, so they cost nothing to return.
    g.output("Knew", act, {S, d});
    g.output("Vnew", act, {S, d});
  }
  return g.build();
}

// ---------------------------------------------------------------------------
// Scalar conversions
// ---------------------------------------------------------------------------

uint16_t floatToHalf(float f)
{
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t  exp  = (int32_t)((x >> 23) & 0xff) - 127 + 15;
  uint32_t man  = x & 0x7fffffu;

  if (exp <= 0)
    return (uint16_t)sign;                      // flush to zero (inputs are ~1)
  if (exp >= 31)
    return (uint16_t)(sign | 0x7c00u);          // inf
  return (uint16_t)(sign | ((uint32_t)exp << 10) | (man >> 13));
}

float halfToFloat(uint16_t h)
{
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp  = (h >> 10) & 0x1fu;
  uint32_t man  = h & 0x3ffu;
  uint32_t x;

  if (exp == 0)
    x = sign;                                   // zero / denormal -> zero
  else if (exp == 31)
    x = sign | 0x7f800000u | (man << 13);       // inf / NaN
  else
    x = sign | ((exp - 15 + 127) << 23) | (man << 13);

  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

void onnxStoreNibble(void *dst, int64_t index, uint8_t nib)
{
  uint8_t *b = static_cast<uint8_t *>(dst) + (index >> 1);
  nib &= 0x0F;
  if (index & 1)
    *b = (uint8_t)((*b & 0x0F) | (nib << 4));   // odd elements: high nibble
  else
    *b = (uint8_t)((*b & 0xF0) | nib);          // even elements: low nibble
}

uint8_t onnxLoadNibble(const void *src, int64_t index)
{
  const uint8_t b = static_cast<const uint8_t *>(src)[index >> 1];
  return (index & 1) ? (uint8_t)(b >> 4) : (uint8_t)(b & 0x0F);
}

void onnxStoreInt4(void *dst, int64_t index, int q)
{
  if (q < -8) q = -8;
  if (q >  7) q =  7;
  const uint8_t nib = (uint8_t)(q & 0x0F);
  onnxStoreNibble(dst, index, nib);
}

int onnxLoadInt4(const void *src, int64_t index)
{
  const uint8_t nib = onnxLoadNibble(src, index);
  return (nib & 0x8) ? (int)nib - 16 : (int)nib;   // sign-extend from 4 bits
}

uint64_t onnxElemBytes(int dtype, int64_t count)
{
  switch (dtype)
  {
  case ONNX_DT_FLOAT:                          return (uint64_t)count * 4;
  case ONNX_DT_FLOAT16: case ONNX_DT_BFLOAT16: return (uint64_t)count * 2;
  case ONNX_DT_UINT4:   case ONNX_DT_INT4:   case ONNX_DT_FLOAT4E2M1:
    return (uint64_t)((count + 1) / 2);        // two to a byte, last one padded
  default:                                     return (uint64_t)count;
  }
}

float onnxMixedWeightAt(int64_t i, int64_t j, uint32_t seed)
{
  uint64_t z = ((uint64_t)seed << 32) ^ ((uint64_t)i * 0x9E3779B97F4A7C15ull) ^
               ((uint64_t)j * 0xC2B2AE3D27D4EB4Full);
  z ^= z >> 30;
  z *= 0xBF58476D1CE4E5B9ull;
  z ^= z >> 27;
  z *= 0x94D049BB133111EBull;
  z ^= z >> 31;
  return (float)(z >> 40) / 16777216.0f - 0.5f;
}

void onnxFillBlockedWeights(std::string &packed, std::string &scales,
                            int64_t K, int64_t N, int64_t blockSize,
                            uint32_t seed, int wDtype)
{
  // Each format spends its block on its own widest magnitude: int4 reaches 7,
  // int8 reaches 127, and float4's largest code is 6.
  const bool  isFp4 = (wDtype == ONNX_DT_FLOAT4E2M1);
  const bool  isI4  = (wDtype == ONNX_DT_INT4);
  const float top   = isFp4 ? 6.0f : (isI4 ? 7.0f : 127.0f);

  packed.assign((size_t)onnxElemBytes(wDtype, K * N), '\0');
  const int64_t blocks = K / blockSize;
  scales.assign((size_t)blocks * (size_t)N * 2, '\0');
  uint16_t *sc = reinterpret_cast<uint16_t *>(&scales[0]);

  for (int64_t b = 0; b < blocks; b++)
  {
    for (int64_t j = 0; j < N; j++)
    {
      float maxAbs = 0.0f;
      for (int64_t r = 0; r < blockSize; r++)
      {
        const float w = onnxMixedWeightAt(b * blockSize + r, j, seed);
        const float a = w < 0.0f ? -w : w;
        if (a > maxAbs) maxAbs = a;
      }
      // A block of identical zeros cannot happen with this generator, but a
      // zero scale would produce NaNs on dequantize rather than a bad number.
      const float scale = (maxAbs > 0.0f) ? maxAbs / top : 1.0f;
      sc[b * N + j] = floatToHalf(scale);

      for (int64_t r = 0; r < blockSize; r++)
      {
        const int64_t i = b * blockSize + r;
        const float   w = onnxMixedWeightAt(i, j, seed);
        const float   t = w / scale;
        const int     q = (int)(t + (t < 0.0f ? -0.5f : 0.5f));
        if (isFp4)
          onnxStoreNibble(&packed[0], i * N + j, floatToFp4E2M1(t));
        else if (isI4)
          onnxStoreInt4(&packed[0], i * N + j, q);
        else
          packed[(size_t)(i * N + j)] =
              (char)(signed char)(q < -127 ? -127 : (q > 127 ? 127 : q));
      }
    }
  }
}

void onnxFillNvfp4(std::string &packed, std::string &blockScales,
                   int64_t rows, int64_t cols, int blockAxis, int64_t blockSize,
                   float globalScale, uint32_t seed)
{
  const int64_t sRows = (blockAxis == 0) ? rows / blockSize : rows;
  const int64_t sCols = (blockAxis == 0) ? cols : cols / blockSize;
  packed.assign((size_t)onnxElemBytes(ONNX_DT_FLOAT4E2M1, rows * cols), '\0');
  blockScales.assign((size_t)sRows * (size_t)sCols, '\0');
  uint8_t *bs = reinterpret_cast<uint8_t *>(&blockScales[0]);

  for (int64_t sr = 0; sr < sRows; sr++)
  {
    for (int64_t sc = 0; sc < sCols; sc++)
    {
      const int64_t i0 = (blockAxis == 0) ? sr * blockSize : sr;
      const int64_t j0 = (blockAxis == 0) ? sc : sc * blockSize;

      float maxAbs = 0.0f;
      for (int64_t b = 0; b < blockSize; b++)
      {
        const int64_t i = (blockAxis == 0) ? i0 + b : i0;
        const int64_t j = (blockAxis == 0) ? j0 : j0 + b;
        const float   w = onnxMixedWeightAt(i, j, seed) * 2.0f;  // over [-1, 1]
        const float   a = w < 0.0f ? -w : w;
        if (a > maxAbs) maxAbs = a;
      }

      // The block scale maps this block's peak onto float4's largest
      // magnitude, and is stored in E4M3 with the global scale divided out.
      // Rounding it there is part of the format, so the data below is
      // quantized against the value that will actually be recovered rather
      // than the one that was intended.
      const float wanted = (maxAbs > 0.0f) ? maxAbs / 6.0f : 1.0f;
      const uint8_t stored = floatToFp8E4M3(wanted / globalScale);
      bs[sr * sCols + sc] = stored;
      const float scale = fp8E4M3ToFloat(stored) * globalScale;
      const float inv   = (scale > 0.0f) ? 1.0f / scale : 0.0f;

      for (int64_t b = 0; b < blockSize; b++)
      {
        const int64_t i = (blockAxis == 0) ? i0 + b : i0;
        const int64_t j = (blockAxis == 0) ? j0 : j0 + b;
        const float   w = onnxMixedWeightAt(i, j, seed) * 2.0f;
        onnxStoreNibble(&packed[0], i * cols + j, floatToFp4E2M1(w * inv));
      }
    }
  }
}

std::string onnxFloatScalar(float v, int dtype)
{
  if (dtype == ONNX_DT_FLOAT)
  {
    std::string s(4, '\0');
    std::memcpy(&s[0], &v, 4);
    return s;
  }
  std::string s(2, '\0');
  const uint16_t h = (dtype == ONNX_DT_BFLOAT16) ? floatToBf16(v) : floatToHalf(v);
  std::memcpy(&s[0], &h, 2);
  return s;
}

bool onnxIsQuantElem(int dtype)
{
  return dtype == ONNX_DT_INT8 || dtype == ONNX_DT_UINT8 ||
         dtype == ONNX_DT_FLOAT8E4M3FN || dtype == ONNX_DT_FLOAT8E5M2 ||
         dtype == ONNX_DT_FLOAT4E2M1;
}

bool onnxQdqFusionIsLegal(int dtype)
{
  return dtype == ONNX_DT_INT8 || dtype == ONNX_DT_UINT8;
}

float onnxQuantScaleFor(int dtype)
{
  // int8 stores [-127, 127] and needs 1/127 to come back to [-1, 1]; the
  // float8 types store the value itself, so their scale is one.  Both land in
  // the same dequantized range on purpose -- the accuracy rows then differ
  // only by how each format rounded, which is the comparison worth having.
  //
  // The int8 codes span the whole range, never the narrower one ONNX
  // Runtime's quantizer offers for x86 without VNNI (`reduce_range`).  There
  // MLAS's U8S8 kernel sums pairs of products in int16, which saturates on
  // full-range weights -- 18% RMS error on a Zen 2 beside a 1.3 TOPS rate --
  // and that cost is what the int8 rows exist to report.
  switch (dtype)
  {
  case ONNX_DT_FLOAT8E4M3FN:
  case ONNX_DT_FLOAT8E5M2:
    return 1.0f;
  // Float4's largest magnitude is 6, and it has eight of them in total.  A
  // scale of one would leave [-1, 1] using five codes out of sixteen; spending
  // the whole range and scaling back by a sixth is what makes the row a
  // measurement of the format rather than of a badly chosen scale.
  case ONNX_DT_FLOAT4E2M1:
    return 1.0f / 6.0f;
  default:
    return 1.0f / 127.0f;
  }
}

void onnxStoreQuantElem(void *dst, int64_t index, int dtype, float v)
{
  switch (dtype)
  {
  case ONNX_DT_UINT8:
    static_cast<uint8_t *>(dst)[index] = (uint8_t)(v * 127.0f + 128.0f);
    break;
  case ONNX_DT_FLOAT8E4M3FN:
    static_cast<uint8_t *>(dst)[index] = floatToFp8E4M3(v);
    break;
  case ONNX_DT_FLOAT8E5M2:
    static_cast<uint8_t *>(dst)[index] = floatToFp8E5M2(v);
    break;
  case ONNX_DT_FLOAT4E2M1:
    onnxStoreNibble(dst, index, floatToFp4E2M1(v * 6.0f));
    break;
  default:
    static_cast<int8_t *>(dst)[index] = (int8_t)(v * 127.0f);
    break;
  }
}

// E4M3FN: sign, 4 exponent bits biased by 7, 3 mantissa bits, no infinity.
// Exponent 15 with mantissa 7 is the only NaN, so the largest finite value is
// 2^8 * 1.75 = 448.
// Float4 E2M1 has eight magnitudes and nothing else, so rounding is a search
// over them rather than bit surgery.  Ties go to the even code, as IEEE
// rounding does: 0.25 lands on 0 rather than 0.5, and 5.0 on 4 rather than 6.
static const float kFp4Magnitudes[8] = {
  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
};

uint8_t floatToFp4E2M1(float f)
{
  const uint32_t sign = (f < 0.0f) ? 8u : 0u;
  float a = f < 0.0f ? -f : f;
  if (!(a == a))                       // NaN: E2M1 has none, so saturate
    a = kFp4Magnitudes[7];

  uint32_t best = 7;                   // saturating, since there is no infinity
  for (uint32_t i = 0; i < 7; i++)
  {
    const float mid = 0.5f * (kFp4Magnitudes[i] + kFp4Magnitudes[i + 1]);
    if (a < mid || (a == mid && (i & 1u) == 0u))
    {
      best = i;
      break;
    }
    if (a < kFp4Magnitudes[i + 1])
    {
      best = i + 1;
      break;
    }
  }
  return (uint8_t)(sign | best);
}

float fp4E2M1ToFloat(uint8_t code)
{
  const float mag = kFp4Magnitudes[code & 0x7u];
  return (code & 0x8u) ? -mag : mag;
}

uint8_t floatToFp8E4M3(float f)
{
  uint32_t b;
  std::memcpy(&b, &f, 4);
  const uint32_t sign = (b >> 31) & 1u;
  const uint32_t rawE = (b >> 23) & 0xFFu;
  const uint32_t man  = b & 0x7FFFFFu;

  if (rawE == 0xFFu)                       // inf or NaN: E4M3FN has only NaN
    return (uint8_t)((sign << 7) | 0x7Fu);

  int32_t  e = (int32_t)rawE - 127 + 7;
  uint32_t m;
  if (e >= 1)
  {
    m = man >> 20;                         // keep 3 mantissa bits
    const uint32_t rem = man & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u)))
    {
      if (++m == 8u) { m = 0; e++; }
    }
  }
  else
  {
    // Subnormal: shift the implicit one down into the stored mantissa.
    const int32_t shift = 1 - e;
    if (shift > 24)
      return (uint8_t)(sign << 7);         // underflows to a signed zero
    const uint32_t full  = (1u << 23) | man;
    const uint32_t drop  = (uint32_t)(20 + shift);
    m = (drop >= 32) ? 0u : (full >> drop);
    const uint32_t rem   = (drop >= 32) ? full : (full & ((1u << drop) - 1u));
    const uint32_t half  = (drop >= 32) ? 0u : (1u << (drop - 1));
    if (rem > half || (rem == half && (m & 1u)))
      m++;
    e = 0;
    if (m == 8u) { m = 0; e = 1; }
  }

  if (e > 15 || (e == 15 && m > 6))        // saturate rather than signal
    return (uint8_t)((sign << 7) | 0x7Eu); // 448, the largest finite
  return (uint8_t)((sign << 7) | ((uint32_t)e << 3) | m);
}

float fp8E4M3ToFloat(uint8_t v)
{
  const uint32_t sign = (v >> 7) & 1u;
  const uint32_t e    = (v >> 3) & 0xFu;
  const uint32_t m    = v & 0x7u;
  float mag;
  if (e == 0)
    mag = std::ldexp((float)m, -9);        // 2^-6 * m/8
  else if (e == 15u && m == 7u)
    mag = std::numeric_limits<float>::quiet_NaN();
  else
    mag = std::ldexp((float)(8u + m), (int)e - 10);   // 2^(e-7) * (8+m)/8
  return sign ? -mag : mag;
}

// E5M2 has fp16's exponent field exactly, so it is fp16 with eight mantissa
// bits rounded away -- no separate exponent handling needed.
uint8_t floatToFp8E5M2(float f)
{
  const uint16_t h  = floatToHalf(f);
  const uint16_t lo = h & 0xFFu;
  uint8_t        hi = (uint8_t)(h >> 8);
  const bool     isNaNOrInf = ((h & 0x7C00u) == 0x7C00u);
  if (!isNaNOrInf && (lo > 0x80u || (lo == 0x80u && (hi & 1u))))
    hi++;                                  // may carry into the exponent, correctly
  return hi;
}

float fp8E5M2ToFloat(uint8_t v)
{
  return halfToFloat((uint16_t)((uint16_t)v << 8));
}

float bf16ToFloat(uint16_t h)
{
  // bfloat16 is the top half of an fp32, so widening is a shift -- exact for
  // every value including the NaNs and infinities.
  const uint32_t bits = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

uint16_t floatToBf16(float f)
{
  uint32_t x;
  std::memcpy(&x, &f, 4);
  // Round to nearest even on the truncated 16 bits.
  x += 0x7fffu + ((x >> 16) & 1u);
  return (uint16_t)(x >> 16);
}

#endif // ENABLE_ONNX
