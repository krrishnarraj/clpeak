#ifndef XPUPEAK_THERMAL_H
#define XPUPEAK_THERMAL_H

// Pauses a run while the OS says the device is too hot to touch.
//
// A phone has no fan, and minutes at full load take it to where the OS warns
// its user and throttles everything, so a reading taken then is below what
// the device does.  At every boundary between readings -- a test starting, a
// row recorded -- the run asks the OS for its thermal status, and from severe
// up it waits for the device to fall back to light, for at most five minutes
// a pause.  Per platform:
//
//   Android  AThermal_getCurrentThermalStatus (API 30; libandroid is opened
//            at run time, so a build for an older API still links), whose
//            NONE..SHUTDOWN levels are the scale here.
//   iOS      NSProcessInfo.thermalState: nominal, fair, serious and critical
//            read as none, light, severe and critical.
//   Others   nothing: a desktop or laptop cools itself.
//
// Every change of status is logged, so the log says which rows were measured
// hot; a pause is a warning, which the CLI prints with the results, and its
// end an info line.

#include <functional>

namespace xpupeak {

// The OS's thermal status is watched for as long as one lives: one per run,
// beside KeepAwake, in the run both hosts drive (runBenchmarks(), run_host.h).
// Outside a run -- the device listing, the GUI's catalog -- the gate does
// nothing.
class ThermalWatch
{
public:
  ThermalWatch();
  ~ThermalWatch();

  ThermalWatch(const ThermalWatch &) = delete;
  ThermalWatch &operator=(const ThermalWatch &) = delete;
};

// A boundary between readings: log a changed status, and wait while it is
// severe or worse.  A cancelled run stops waiting at once.  `beforePausing`
// runs once, when the gate is about to wait (see holdGate in screen_hold.h).
void thermalGate(const std::function<void()> &beforePausing = {});

} // namespace xpupeak

#endif // XPUPEAK_THERMAL_H
