#ifndef XPUPEAK_KEEP_AWAKE_H
#define XPUPEAK_KEEP_AWAKE_H

#include <memory>

// Holds the machine out of idle sleep for as long as it lives: one per run,
// held by runBenchmarks() (run_host.h).
//
// No OS idle timer counts CPU or GPU load as activity, and a machine that
// sleeps partway through ends the run, or leaves a reading that straddles the
// gap.  Only idle sleep is held off: closing the lid or choosing Sleep still
// sleeps the machine.  Per platform:
//
//   Windows  a power request, system-required -- and display-required on a
//            Modern Standby machine, which on battery honours a system-only
//            request for just five minutes past the sleep timeout.  Listed by
//            `powercfg /requests`.
//   macOS    an IOKit PreventUserIdleSystemSleep assertion; the display may
//            still sleep.  Listed by `pmset -g assertions`.
//   Linux    a logind sleep inhibitor (`systemd-inhibit --list`), and the
//            desktop's own, since a desktop suspends on idle by that: the
//            session manager's on GNOME and its forks,
//            org.freedesktop.PowerManagement's on KDE and Xfce.  Inside
//            Flatpak, the Inhibit portal instead.
//   Android and iOS  nothing: the app holds the screen on for itself
//            (app/lib/src/services/screen_wake.dart).
//
// Best-effort.  A platform that refuses costs a --verbose line and nothing
// else.  What was taken is released with this object, or by the OS when the
// process dies.

namespace xpupeak {

class KeepAwake
{
public:
    KeepAwake();
    ~KeepAwake();

    KeepAwake(const KeepAwake &) = delete;
    KeepAwake &operator=(const KeepAwake &) = delete;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace xpupeak

#endif // XPUPEAK_KEEP_AWAKE_H
