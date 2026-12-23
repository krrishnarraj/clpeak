#ifndef XPUPEAK_TFLITE_MODEL_H
#define XPUPEAK_TFLITE_MODEL_H

// .tflite models emitted as FlatBuffer bytes, without flatc, the FlatBuffers
// library or the 1.1 MB schema_generated.h -- the same choice the ONNX and
// Core ML backends make with protobuf.  A model is a handful of tables
// (Model, SubGraph, Tensor, Buffer, OperatorCode, Operator, a few options
// tables) and a minimal back-to-front builder writes them exactly as the
// reference implementation would: vtables, forward uoffsets, 16-byte-aligned
// weight buffers, the "TFL3" file identifier.
//
// Field ids and enum values are transcribed from tflite/converter/schema/
// schema.fbs at the LiteRT release pinned in third_party/runtimes.properties.
// A FlatBuffer reader tolerates a *missing* field (it reads the default),
// so a table written here with fewer fields than the schema has is valid;
// what must be exact is the id of every field written and the position of
// every union member, and each is commented with its schema source below.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xpupeak_tflite
{

// schema.fbs `enum TensorType : byte`.
enum class TfType : int8_t
{
  F32 = 0,
  F16 = 1,
  I32 = 2,
  U8 = 3,
  I64 = 4,
  Bool = 6,
  I16 = 7,
  I8 = 9,
  U16 = 16,
  I4 = 17,
  BF16 = 18,
  I2 = 19,
  U4 = 20,
  F8E4M3 = 21,
  F8E5M2 = 22,
};

// Bytes per element; nibble types count 0.5 rounded up per element only in
// packedBytes(), which is what callers want for a buffer.
size_t tfliteElementBits(TfType t);
size_t tflitePackedBytes(TfType t, size_t count);
const char *tfliteTypeName(TfType t);

// schema.fbs `enum BuiltinOperator`, the subset the recipes use.
enum class TfOp : int32_t
{
  Add = 0,
  Conv2d = 3,
  Dequantize = 6,
  FullyConnected = 9,
  Logistic = 14,
  Mul = 18,
  Reshape = 22,
  Softmax = 25,
  Transpose = 39,
  StridedSlice = 45,
  ReduceMax = 82,
  Quantize = 114,
  BatchMatMul = 126,
  StablehloComposite = 206,
};

// schema.fbs `enum Padding`.
enum class TfPadding : int8_t { Same = 0, Valid = 1 };

// Quantization of one tensor (schema `QuantizationParameters`).  Affine:
// `scale` and `zeroPoint` of equal length -- one entry per tensor, or one
// per index along `quantizedDim` for per-channel weights.  Blockwise (the
// LLM weight format): `blockSize` > 0 with the scales (and optionally zero
// points) living in *other tensors* of the subgraph, named by index.
struct TfQuant
{
  std::vector<float> scale;
  std::vector<int64_t> zeroPoint;
  int32_t quantizedDim = 0;
  int32_t blockSize = 0;        // > 0: blockwise; scale/zeroPoint above unused
  int32_t scalesTensor = -1;    // blockwise: tensor index of the scales
  int32_t zeroPointsTensor = -1;

  bool empty() const { return scale.empty() && blockSize == 0; }
};

// Builtin options of one operator: the kinds and fields the recipes set, every
// other field of the schema's table left at its default (no recipe fuses an
// activation).  One struct for every kind, since each recipe sets two or three
// fields and a variant per op would be noise; the `kind` says which fields are
// read.  Everything not listed for a kind is ignored, and an op whose options
// table has no fields (Quantize, Dequantize, Transpose ...) takes kind None.
struct TfOptions
{
  enum class Kind
  {
    None,
    FullyConnected,   // keepNumDims, asymmetricQuantizeInputs
    BatchMatMul,      // adjY
    Conv2d,           // padding, strideW/H
    Softmax,          // beta
    Mul,
    Add,
    Reducer,          // keepDims  (ReduceMax)
    Reshape,          // newShape
    Composite,        // compositeName, decompositionSubgraph, compositeVersion, compositeAttributes
  };
  Kind kind = Kind::None;

  bool keepNumDims = false;
  bool asymmetricQuantizeInputs = false;
  bool adjY = false;
  TfPadding padding = TfPadding::Same;
  int32_t strideW = 1, strideH = 1;
  float beta = 1.0f;
  bool keepDims = false;
  std::vector<int32_t> newShape;
  std::string compositeName;
  int32_t decompositionSubgraph = -1;
  int32_t compositeVersion = 1;
  std::vector<uint8_t> compositeAttributes;   // a FlexBuffer map; empty for none
};

// The finished model.  The bytes live inside `storage` starting at `head`
// (a back-to-front builder fills from the end), so the model is
// `data()`/`size()` and never copied out; storage stays 16-byte aligned so a
// runtime that maps weights in place sees them aligned.
struct TfliteBytes
{
  std::vector<uint8_t> storage;
  size_t head = 0;
  std::string description;   // the model's own description string
  double buildUs = 0.0;      // what build() took: the fills are most of it
  const uint8_t *data() const { return storage.data() + head; }
  size_t size() const { return storage.size() - head; }
};

// One model under construction: tensors, buffers and operators of one or
// more subgraphs.  Subgraph 0 is the one that runs; further subgraphs exist
// only as composite-op decompositions.  Tensor and buffer indices are the
// integers the add* calls return.
class TfliteModel
{
public:
  TfliteModel();

  // A weight buffer.  Index 0 is the empty buffer every non-constant tensor
  // refers to, so the first call returns 1.  Not copied: `data` must stay
  // valid until build() returns.
  int addBuffer(const void *data, size_t bytes);

  // A weight buffer generated straight into the model bytes: build() reserves
  // `bytes` inside the FlatBuffer and calls `fill` with the destination.  A
  // model's weights then exist once in memory instead of twice, which on a
  // phone is the difference between a 1 GB rung and a killed process.
  int addBufferFill(size_t bytes, void (*fill)(uint8_t *dst, size_t bytes, void *ctx), void *ctx);

  // Add a tensor to subgraph `sg`.  `buffer` 0 makes it an activation (an
  // input, output or intermediate); a positive index makes it a constant.
  int addTensor(int sg, const std::vector<int32_t> &shape, TfType type,
                const std::string &name, int buffer = 0, const TfQuant &q = TfQuant());

  // Add an operator to subgraph `sg`.  -1 in `inputs` is the schema's
  // "optional input absent" (a FULLY_CONNECTED with no bias).
  void addOp(int sg, TfOp op, int version, const std::vector<int32_t> &inputs,
             const std::vector<int32_t> &outputs, const TfOptions &opts = TfOptions());

  // Graph inputs / outputs of subgraph `sg`, in signature order.
  void setInputs(int sg, const std::vector<int32_t> &tensors);
  void setOutputs(int sg, const std::vector<int32_t> &tensors);

  // A further subgraph (returns its index); subgraph 0 always exists.
  int addSubgraph(const std::string &name);

  // Serialize.  Every recipe finishes with this exactly once.
  TfliteBytes build(const std::string &description) const;

private:
  struct Tensor
  {
    std::vector<int32_t> shape;
    TfType type;
    int buffer;
    std::string name;
    TfQuant quant;
  };
  struct Op
  {
    TfOp op;
    int version;
    std::vector<int32_t> inputs, outputs;
    TfOptions opts;
  };
  struct Subgraph
  {
    std::string name;
    std::vector<Tensor> tensors;
    std::vector<Op> ops;
    std::vector<int32_t> inputs, outputs;
  };
  struct Buffer
  {
    const uint8_t *data;   // null when `fill` generates the bytes
    size_t bytes;
    void (*fill)(uint8_t *, size_t, void *);
    void *ctx;
  };

  std::vector<Subgraph> subgraphs_;
  std::vector<Buffer> buffers_;
};

} // namespace xpupeak_tflite

#endif // XPUPEAK_TFLITE_MODEL_H
