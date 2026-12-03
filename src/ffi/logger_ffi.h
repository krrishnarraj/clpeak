#ifndef XPUPEAK_LOGGER_FFI_H
#define XPUPEAK_LOGGER_FFI_H

#include <common/logger.h>
#include "xpupeak_ffi.h"

// ── FFI logger ──────────────────────────────────────────────────────────────
//
// Forwards the LogEvent stream as malloc'd JSON documents through the
// C event callback (see xpupeak_ffi.h for the schema).  This is the single
// bridge every GUI platform consumes via Dart FFI.

class LoggerFfi : public logger
{
public:
    LoggerFfi(XpuPeakEventCallback onEventCb, void *userData,
              bool mirrorToRunLog = false)
        : logger("", mirrorToRunLog), onEventCb(onEventCb), userData(userData) {}

protected:
    void onEvent(const LogEvent &e) override;

private:
    XpuPeakEventCallback onEventCb;
    void               *userData;
};

// Serialize one event to its JSON document (exposed for the synthetic
// `log`/`done` events xpupeak_launch emits itself).
std::string ffiEventToJson(const LogEvent &e);

// malloc-copy a string and hand it to the callback (no-op when cb is null).
void ffiEmitJson(XpuPeakEventCallback cb, void *userData, const std::string &json);

#endif // XPUPEAK_LOGGER_FFI_H
