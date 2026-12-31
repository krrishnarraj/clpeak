#ifndef XPUPEAK_ML_TRANSFER_H
#define XPUPEAK_ML_TRANSFER_H

// transfer-bandwidth through an ML runtime: the sizes, the plan of a size's
// build and the names of the three readings, which the ONNX Runtime, Core ML
// and LiteRT backends share.  How a trip is isolated is each backend's own
// (its transfer.cpp): ONNX Runtime and LiteRT time a graph that does next to
// nothing with a tensor, and Core ML, whose planner keeps such a graph on the
// CPU, subtracts one matmul from another.

#include <common/host_resources.h>
#include <common/ml/ml_build.h>
#include <common/ml/ml_stream.h>
#include <common/reading_id.h>
#include <common/run_document.h>

#include <cstdint>
#include <string>

namespace xpupeak
{

// The tensor doubles from 16 MB of fp16 to at most 128 MB.  The ceiling is a
// safety bound: a link moves a fixed number of bytes a second, so nothing
// larger would read otherwise.
constexpr int64_t kMlTransferMinElems = 8ll << 20;
inline uint64_t mlTransferMaxBytes() { return memoryBudget(128ull << 20); }

// One graph at one size, timed.
struct MlTransferRun
{
  double us = -1.0;
  std::string error;
  ResultStatus status = ResultStatus::Ok;
};

// One of the three readings: its dims, and the id they spell.
struct MlTransferRow
{
  Dims dims;
  std::string id;

  explicit MlTransferRow(dim::Direction d) : dims{{Dim::Direction, d}}, id(readingId(dims, {Dim::Direction})) {}
};

// A size's build key in the history (MlBuild).
inline std::string mlTransferKey(int64_t elems)
{
  return std::to_string(elems) + " elems";
}

// The plan of the trip out's build at `elems`: predicted from the last two
// sizes' (a doubled tensor, mlStreamPredictCreateUs), and a first build where
// there are none.
inline MlBuildPlan mlTransferPlan(int64_t elems, double capUs)
{
  const MlBuildHistory *h = mlBuildHistory();
  const MlBuildRecord *prev = h ? h->latestBuilt("transfer-bandwidth", "h2d", mlTransferKey(elems / 2)) : nullptr;
  const MlBuildRecord *prevPrev = h ? h->latestBuilt("transfer-bandwidth", "h2d", mlTransferKey(elems / 4)) : nullptr;
  return MlBuildPlan::predicted(
      prev ? mlStreamPredictCreateUs(prev->buildUs, prevPrev ? prevPrev->buildUs : 0.0) : 0.0, capUs);
}

} // namespace xpupeak

#endif // XPUPEAK_ML_TRANSFER_H
