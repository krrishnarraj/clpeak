#ifndef XPUPEAK_RUN_CANCEL_H
#define XPUPEAK_RUN_CANCEL_H

// ---------------------------------------------------------------------------
// Cooperative run cancellation.  A process-global atomic flag observed at
// test boundaries: Peak::isAllowed() returns false once cancellation is
// requested, so every remaining test silently no-ops and runAll() unwinds
// quickly.  Backends additionally break out of their device loops.  Used by
// the GUI (via xpupeak_ffi) — the CLI never sets it.  Reset at the start of
// each embedded launch.
// ---------------------------------------------------------------------------
namespace xpupeak {
void requestCancel();
bool cancelRequested();
void resetCancel();
}

#endif  // XPUPEAK_RUN_CANCEL_H
