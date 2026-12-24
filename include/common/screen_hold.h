#ifndef XPUPEAK_SCREEN_HOLD_H
#define XPUPEAK_SCREEN_HOLD_H

// Holds a run while the app hosting it is off screen, or while the person
// running it has paused it.
//
// Android and iOS move an app off screen to background cores at background
// clocks, then freeze it, and end it when memory is wanted: a Galaxy Z Fold8
// froze a run about 45 s after the app left the screen.  A reading taken then
// measures the background or the freeze.  So at every boundary between
// readings (the thermal gate's: a test starting, a row recorded), and before
// the CPU backend reads which cores it may use, the run waits until the app is
// back or the run is cancelled.  There is no time limit.
//
// A pause waits at the same boundaries, so no reading is cut in two, until the
// person resumes the run, wherever the app is meanwhile.
//
// Only an app says where it is (xpupeak_set_on_screen, src/ffi/xpupeak_ffi.h)
// or pauses (xpupeak_set_paused, which a backend's worker hears as a "pause"
// line, include/common/run_workers.h).  The CLI's runs never wait.

#include <functional>

namespace xpupeak {

// Whether the app is on screen; true until said otherwise.  Each change
// during a run is recorded on its log (RunLog::hostNote).  Safe from any
// thread.
void setHostOnScreen(bool onScreen);

// Whether the run is paused; false until said otherwise, and again at each
// launch.  Each change during a run is recorded on its log.  Safe from any
// thread.
void setRunPaused(bool paused);
// Whether it is: what a backend's worker is told (include/common/run_workers.h).
bool runPaused();

// A boundary between readings: while the run is paused or the app is off
// screen, log where the run stopped and wait.  A cancelled run stops waiting
// at once.  `beforeWaiting` runs once, when the gate is about to wait -- the
// logger's saves what the run has measured, since a phone may end an app it
// holds off screen.  True when it waited: whatever was timed just before ran
// off screen or paused.
bool holdGate(const std::function<void()> &beforeWaiting = {});

} // namespace xpupeak

#endif // XPUPEAK_SCREEN_HOLD_H
