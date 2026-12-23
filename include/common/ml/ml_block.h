#ifndef XPUPEAK_ML_BLOCK_H
#define XPUPEAK_ML_BLOCK_H

// What the transformer block's rows say of their projections' arithmetic, and
// the accuracy rows of the weight-only formats, which only the block runs: the
// verdict and the words the ONNX Runtime, Core ML and LiteRT backends share,
// so that one row reads the same from all three.
//
// Only a prompt's row speaks of arithmetic.  A token's counts the bytes its
// format stores, and is named for those, whatever multiplied them.
//
// A weight-only graph asks for floating-point arithmetic over narrow weights,
// and a kernel may run it so or quantize the activations as it goes and
// multiply integers.  Either way the row stands: the verdict decides whether
// it counts flops or ops.

#include <common/ml/answer_check.h>
#include <common/arith_proof.h>

#include <cmath>
#include <string>

namespace xpupeak
{

// What a weight-only format's kernel multiplied in, and the evidence, as the
// clause after the colon.
struct MultiplyShown
{
  Multiply multiply = Multiply::Unknown;
  std::string evidence;

  bool integer() const { return multiply == Multiply::Integer; }
};

// By a check product (CancelProbe): Proven is integers and Refuted is not.
// Unknown where the probe could not run; the error's size is asked then.
inline MultiplyShown multiplyByProof(const ArithProof &p)
{
  if (p.proven())
    return {Multiply::Integer, "a check product came back exactly as integer arithmetic gives it" +
                                   (p.upTo > 0 ? ", up to sums of " + std::to_string(p.upTo) + " products"
                                               : std::string())};
  if (p.refuted())
    return {Multiply::Float, "in a check product " + outputShare(p.wrong, p.outputs) + " differ from integer arithmetic's"};
  return {};
}

// By the size of the answer's error against fp16's (weightOnlyMultiply): the
// weaker evidence, for a kernel no check product settles -- ONNX Runtime's
// MatMulNBits, whose integer kernel scales block by block.
inline MultiplyShown multiplyByError(const AnswerCheck &answer, const AnswerCheck &fp16)
{
  const Multiply m = weightOnlyMultiply(answer, fp16);
  if (m == Multiply::Unknown)
    return {};
  const std::string figures = std::to_string(std::llround(answer.ppm)) + " ppm against " +
                              std::to_string(std::llround(fp16.ppm)) + " ppm for fp16";
  if (m == Multiply::Float)
    return {m, "its answer carries no int8 rounding of the activations (" + figures + ")"};
  return {m, "its answer carries the activations' int8 rounding (" + figures +
                 (answer.ppm < fp16.ppm ? ", whose running total is kept in 16 bits" : "") + ")"};
}

// The sentence a weight-only row adds, and its `acc` into `dims`.  `whose` is
// the kernel's owner ("The projections'", or "The" for the accuracy row's one
// matmul), `act` the type of the graph's activations, and `total` gives the
// running total of the format's own graph (AbsorbProbe), asked only of a
// kernel that was not shown to multiply integers: an integer one's products
// are added up in integers, which no float accumulator names.
template <class AskTotal>
std::string nameWeightOnly(const MultiplyShown &m, Dims &dims, DType act, const std::string &whose, AskTotal total)
{
  if (m.integer())
    return whose + " kernel multiplies integers: " + m.evidence + ".";
  const TotalProof &sum = total();
  if (sum.total != Total::Unknown)
    dims.set({Dim::Acc, totalAcc(sum, act)});
  const std::string added = ", its products " + totalWords(sum);
  if (m.multiply == Multiply::Float)
    return whose + " kernel multiplies in floating point" + added + ": " + m.evidence + ".";
  return whose + " kernel could not be shown to multiply integers or floats, so it counts as floats" + added + ".";
}

// A prompt's sentence for a format quantized on both sides, whose row stands
// only where its answer was proven: `type` is the format's ("int8").  Not that
// the kernel is exact, which the check product does not ask past the ends of
// its range: an x86 CPU without VNNI saturates there (its accuracy row says
// by how much).
inline std::string provenKernel(const std::string &type, const ArithProof &p)
{
  return "The projections' kernel multiplies " + type + ": a check product came back exactly as " + type +
         " arithmetic gives it." + depthClause(p);
}

// And for an fp16 or bf16 one: the operands and the total, `type` the former's.
inline std::string floatKernel(const TotalProof &sum, const std::string &type)
{
  return "The projections' kernel takes " + totalClause(sum, type) + ".";
}

} // namespace xpupeak

#endif // XPUPEAK_ML_BLOCK_H
