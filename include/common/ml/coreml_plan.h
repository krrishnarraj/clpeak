#ifndef XPUPEAK_ML_COREML_PLAN_H
#define XPUPEAK_ML_COREML_PLAN_H

// How a Core ML compute plan is read, by the Core ML backend, which asks the
// framework for it, and by the ONNX Runtime backend, which finds it in what the
// CoreML provider logs.

#include <cstddef>
#include <string>

namespace xpupeak
{

// The share of a model's estimated cost that may run off its device before the
// session is refused.  A [1, N] scalar multiply on the CPU after a 2048-cube
// matmul on the Neural Engine is not a CPU measurement -- and the plan never
// lists the GPU as able to run a standalone elementwise op at all -- while a
// matmul moved off the device carries most of the cost and fails whatever else
// stayed.
constexpr double kCoremlOffDeviceShare = 0.05;

// "ios17.matmul" -> "matmul": the version prefix says nothing a reader needs.
inline std::string coremlBareOp(const std::string &op)
{
  const size_t dot = op.find('.');
  return dot == std::string::npos ? op : op.substr(dot + 1);
}

} // namespace xpupeak

#endif // XPUPEAK_ML_COREML_PLAN_H
