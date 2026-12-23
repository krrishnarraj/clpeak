#ifndef XPUPEAK_COMMON_H
#define XPUPEAK_COMMON_H

// The shared headers every backend reaches for, in one include.  A file that
// needs one concern includes its header instead:
//
//   kernel_constants.h  the per-work-item budgets kernels hard-code, MAX_WG_SIZE,
//                       targetGlobalThreads(), populate()
//   calibration.h       the default time budgets, pickIters(),
//                       benchmark_config_t
//   host_resources.h    systemMemoryBytes(), memoryBudget(),
//                       openFileDescriptors()
//   diagnostics.h       LogLevel, logMessage(), LogSink, XPUPEAK_LOG /
//                       XPUPEAK_VLOG, the verbose flag
//   run_cancel.h        requestCancel() / cancelRequested()

#if defined(__APPLE__) || defined(__MACOSX) || defined(__FreeBSD__)
#include <sys/types.h>
#endif

#include <stdlib.h>
#include <cstdio>
#include <chrono>
#include <string>
#include <cstdint>
#include <algorithm>
#include <common/benchmark_enums.h>

#include <common/kernel_constants.h>
#include <common/calibration.h>
#include <common/host_resources.h>
#include <common/diagnostics.h>
#include <common/run_cancel.h>

#endif  // XPUPEAK_COMMON_H
