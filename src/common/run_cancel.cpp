#include <common/run_cancel.h>
#include <atomic>

namespace xpupeak {
static std::atomic<bool> g_cancelRequested{false};
void requestCancel()   { g_cancelRequested.store(true, std::memory_order_relaxed); }
bool cancelRequested() { return g_cancelRequested.load(std::memory_order_relaxed); }
void resetCancel()     { g_cancelRequested.store(false, std::memory_order_relaxed); }
}
