#ifndef XPUPEAK_ML_LAUNCH_H
#define XPUPEAK_ML_LAUNCH_H

// kernel-launch-latency through an ML runtime: the race, the row and the
// skip, which the ONNX Runtime, Core ML and LiteRT backends share.  The graphs
// and their timing are each backend's own (its dispatch_latency.cpp).
//
// An accelerator is reached through a runtime, a driver and often an
// ahead-of-time compiled graph, and every one of those layers charges a toll
// per submission.  That toll is why a device advertising tens of TOPS can
// still lose to a CPU on small work, and it is invisible in every throughput
// row.  It is one reading, `{op: roundtrip}`: submit, and wait for the result,
// which is what the native GPU backends' round trip times, so they share a
// key.
//
// Two workloads stand for "one piece of work", and they race (FormRace): the
// smallest graph that can be expressed, one multiply over 64 values, and a
// 256-cube matmul -- 34 MFLOP, which any accelerator finishes in well under a
// millisecond, so its time too is overhead rather than arithmetic.  Neither is
// always the shorter: a runtime can take a matmul down a tuned kernel and an
// elementwise operator down a generic one.  The row is the shorter, and `form`
// names it.

#include <common/form_race.h>
#include <common/logger.h>
#include <common/reading_id.h>
#include <common/run_cancel.h>
#include <common/units.h>

#include <cstdint>
#include <string>

namespace xpupeak
{

// One of the two workloads: what its backend timed, and how the row words it.
struct MlLaunchForm
{
  double perRunUs = -1.0;   // one submission, waited for; <= 0 when there is none
  double createUs = -1.0;   // building it, which the race's tie rule weighs
  std::string error;        // why there is no time
  ResultStatus status = ResultStatus::Ok;
  int64_t problemSize = 0;  // the size, where a ladder chose it and the row's dims say so

  // The row's description is the winner's `won`, then the other's `lost` with
  // its time after it, or its `absent` where it did not run.
  std::string won, lost, absent;
};

// The reason of a row neither workload gave: the first's, and both where they
// differ.
inline std::string mlLaunchReason(const MlLaunchForm (&timed)[2])
{
  if (timed[0].error == timed[1].error)
    return timed[0].error;
  return "trivial_op: " + timed[0].error + "; small_matmul: " + timed[1].error;
}

// Race the two, in the order a tie keeps, and file the test's one reading.
// `reason` and `asked` are the skip's reason and description where neither
// ran, `tag` the device in the log.  Closes the test.
inline void mlLaunchRow(logger::TestScope &test, const MlLaunchForm (&timed)[2], const std::string &reason,
                        const std::string &asked, const char *tag)
{
  // A race cut short has no winner: file nothing, so a resumed run measures
  // the test again.
  if (cancelRequested())
  {
    test.end();
    return;
  }

  Dims dims{{Dim::Op, dim::Op::Roundtrip}};
  const std::string id = readingId(dims, {Dim::Op});
  const char *const formName[2] = {"trivial_op", "small_matmul"};
  const bool ran[2] = {timed[0].perRunUs > 0.0, timed[1].perRunUs > 0.0};
  for (int f = 0; f < 2; f++)
    if (!ran[f])
      XPUPEAK_VLOG("kernel-launch-latency[%s]: %s: %s\n", tag, formName[f], timed[f].error.c_str());

  if (!ran[0] && !ran[1])
  {
    const bool error = timed[0].status == ResultStatus::Error || timed[1].status == ResultStatus::Error;
    test.skip(id, error ? ResultStatus::Error : ResultStatus::Unsupported, reason, asked, dims);
    test.end();
    return;
  }

  int win = ran[0] ? 0 : 1;
  if (ran[0] && ran[1])
  {
    const double rate[2] = {1.0 / timed[0].perRunUs, 1.0 / timed[1].perRunUs};
    const double buildUs[2] = {timed[0].createUs, timed[1].createUs};
    win = FormRace::pick(rate, buildUs) ? 1 : 0;
  }
  const MlLaunchForm &best = timed[win], &other = timed[1 - win];

  std::string note = best.won;
  if (ran[1 - win])
  {
    const ScaledValue v = formatScaledValue(other.perRunUs * 1e-6, unitInfo("s"));
    note += other.lost + " read " + v.text + " " + v.unit + ".";
  }
  else
    note += other.absent;

  dims.set({Dim::Form, formName[win]});
  if (best.problemSize > 0)
    dims.set({Dim::ProblemSize, best.problemSize});
  test.emit(id, (float)(best.perRunUs * 1e-6), note.c_str(), dims);
  test.end();
}

} // namespace xpupeak

#endif // XPUPEAK_ML_LAUNCH_H
