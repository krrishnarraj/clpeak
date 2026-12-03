#ifndef XPUPEAK_HOST_RESOURCES_H
#define XPUPEAK_HOST_RESOURCES_H

// What the machine and the process have to spend: physical memory, the
// largest allocation a test should attempt (memoryBudget()), and the file
// descriptors held against their limit.

#include <cstdint>

namespace xpupeak {

// Total physical RAM in bytes, or 0 if it cannot be determined.
//
// Benchmarks that size their own buffers need this: a ceiling that suits a
// workstation is a crash on a phone, and the difference between them is two
// orders of magnitude.  Prefer `memoryBudget()` over using this directly.
uint64_t systemMemoryBytes();

// The largest allocation a test should attempt, being `fraction` of physical
// memory, never more than `ceiling`.  When physical memory is unknown the
// ceiling is used, which is why the ceiling should be a figure that is safe
// on modest hardware rather than the most a big machine could manage.
uint64_t memoryBudget(uint64_t ceiling, unsigned fraction = 4);

// How many file descriptors this process holds open, and its soft limit
// (0 when unlimited or unknown).  False where the count cannot be read
// (Windows).  A vendor runtime that leaks descriptors -- LiteRT's WebGPU
// accelerator on Linux exhausts them and is lost -- takes every later
// backend in the process down with it, and this is how a run says so
// instead of leaving the later failures to look like their own.
bool openFileDescriptors(unsigned long &used, unsigned long &limit);

} // namespace xpupeak

#endif  // XPUPEAK_HOST_RESOURCES_H
