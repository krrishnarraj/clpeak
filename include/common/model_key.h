#ifndef XPUPEAK_MODEL_KEY_H
#define XPUPEAK_MODEL_KEY_H

#include <string>

#include <common/measures.h>
#include <common/run_document.h>

// ── Model keys ─────────────────────────────────────────────────────────────
//
// Which part a processor is, as one string: two processors, of two runs or of
// two machines, are one part when their keys are equal.  docs/format-v4.md,
// Model keys, fixes the algorithm, which is derived from a file and never
// stored; the app runs the same one (app/lib/src/model/model_key.dart), and
// the two answer alike, byte for byte.

namespace xpupeak {

// `g`'s model key in its document, "gpu|pci=10de:2d05", or empty for a
// processor nothing in the file names, which is no known part and equals no
// other: ask sameModelKey(), not ==.
std::string modelKey(const RunDocument &doc, const ProcessorMeasures &g);

// The system's, "system|maker=dell inc.|model=optiplex 7060", or empty where
// the file gives neither a model nor a board.
std::string systemModelKey(const SystemInfo &system);

// Package family, independent of enabled units and OS-visible RAM.
std::string packageModelKey(const RunDocument &doc, const PackageInfo &package);

inline bool sameModelKey(const std::string &a, const std::string &b)
{
    return !a.empty() && a == b;
}

} // namespace xpupeak

#endif  // XPUPEAK_MODEL_KEY_H
