#ifndef XPUPEAK_ONNX_COREML_PLAN_H
#define XPUPEAK_ONNX_COREML_PLAN_H

// The Core ML compute plan behind a CoreML-provider session: which compute unit
// Core ML gave each operation, read from the lines the provider logs when asked
// for it.
//
// ORT's fallback guard (session.disable_cpu_ep_fallback) proves the CoreML
// provider took every node.  It cannot prove Core ML *ran* them where the row
// says: CPUAndNeuralEngine is the strictest request there is, and Core ML moves
// an operation the ANE cannot take -- or one its planner judges too small to
// send -- onto the CPU without a word.  The speed does not give it away: on an
// M1 Pro that CPU path is faster than ORT's own CPU provider at everything, so
// its 2.36 TFLOPS of fp32 matmul pass for the Neural Engine's.
//
// The provider option ProfileComputePlan=1 (ONNX Runtime 1.20+) makes the
// CoreML EP load MLComputePlan for the compiled model and NSLog one line per
// operation, synchronously, before the session is initialised:
//
//   Operation: ios18.matmul, Device Usage: <MLNeuralEngineComputeDevice: 0x…>, Estimated Cost: 0.049300
//
// NSLog writes to stderr, so a console capture around session creation holds
// the plan.  This header parses that text and judges it as the native Core ML
// backend judges its own (onDevice(), src/coreml/coreml_session.mm): a session
// is on its unit when the operations placed elsewhere carry under
// kCoremlOffDeviceShare of the estimated cost
// (include/common/ml/coreml_plan.h).
//
// The plan does not say whether the unit *could* have taken an operation (the
// provider logs only the preferred one), so a refusal here names the placement
// and nothing more, and a ladder that meets one at its smallest size climbs on:
// too small for the planner is not too big for the unit.
//
// Pure string handling, no Apple headers: it builds everywhere and the
// judgement can be read without a Mac.

#include <string>
#include <vector>

struct OnnxCoremlPlanOp
{
  std::string op;       // "ios18.matmul"
  std::string device;   // "MLNeuralEngineComputeDevice", "MLCPUComputeDevice", "MLGPUComputeDevice"
  double cost = 0.0;    // the plan's estimated share of the model's cost
};

struct OnnxCoremlPlan
{
  bool known = false;   // at least one placement line was seen
  std::string failure;  // Core ML's own words when the plan could not be loaded
  std::vector<OnnxCoremlPlanOp> ops;
};

// Every placement line in `consoleText`, in order.  Lines that are not the
// provider's plan output are ignored, so the whole capture can be handed in.
OnnxCoremlPlan onnxParseCoremlPlan(const std::string &consoleText);

// Empty when the plan puts the work on `unitClass` (an MLComputeDevice
// class name, as the lines spell it); otherwise the one-line reason a row
// reports, naming the operations that moved and their share of the cost.
// `unitName` is how the reason calls the unit ("the Neural Engine").
//
// A plan whose every cost is zero -- Core ML answers that for a model it
// costs on the CPU end to end, as it did for the block's 64-token prefill
// -- is judged by operation count instead, since a zero-weighted operation
// off the unit is still an operation off the unit.
std::string onnxCoremlPlanOffDeviceReason(const OnnxCoremlPlan &plan,
                                          const std::string &unitClass,
                                          const std::string &unitName);

// The MLComputeDevice class the CoreML provider's MLComputeUnits request
// names, and how a reason refers to it: "CPUAndNeuralEngine" ->
// {"MLNeuralEngineComputeDevice", "the Neural Engine"}.  Empty for a
// request no single unit answers for (CPUOnly is judged by nothing).
struct OnnxCoremlUnit
{
  std::string cls;
  std::string name;
};
OnnxCoremlUnit onnxCoremlUnitFor(const std::string &computeUnits);

#endif // XPUPEAK_ONNX_COREML_PLAN_H
