#ifndef XPUPEAK_CPU_COMPUTE_COMMON_H
#define XPUPEAK_CPU_COMPUTE_COMMON_H

#ifdef ENABLE_CPU

#include <cpu/cpu_peak.h>
#include <common/form_race.h>
#include <common/reading_id.h>
#include <common/run_document.h>
#include "cpu_kernels.h"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

// Every file that drives these runners authors dims (include/common/AGENTS.md).
using xpupeak::Dim;
using xpupeak::DType;
namespace dim = xpupeak::dim;

// A test's spec with the dims every one of its readings shares: a vector
// test's data type, a family's operation.  The runners below add the ISA
// (emitVariants, emitFamily) and the thread scope (emitCompute) themselves.
[[maybe_unused]] static logger::TestSpec withDims(logger::TestSpec spec, Dims dims)
{
  spec.dims = std::move(dims);
  return spec;
}

// The id of a reading of `peak`'s open test whose dims are `d`: readingId()
// over the keys `named`, the ones its call site says tell its readings apart
// (include/common/reading_id.h).
//
// A test whose kernel this host lacks holds one skip in place of its ST and
// MT readings, which nothing tells apart: it takes its format's word (`bf16`,
// `int8`) or, with none, its family's (`aes`), since an id is never empty.
[[maybe_unused]] static std::string cpuReadingId(const CpuPeak &peak, const Dims &d,
                                                 const std::vector<Dim> &named)
{
  std::string id = xpupeak::readingId(d, named, peak.openFamily());
  if (id.empty()) id = xpupeak::formatWord(d);
  if (id.empty()) id = peak.openFamily();
  return id;
}

// The same at a thread `scope`, which is named at both of its values: `ST` on
// one core, and `MT` across the device, where the dims leave it at its
// default.
[[maybe_unused]] static std::string cpuReadingId(const CpuPeak &peak, Dims d,
                                                 std::vector<Dim> named, dim::Scope scope)
{
  d.set({Dim::Scope, scope});
  named.push_back(Dim::Scope);
  return cpuReadingId(peak, d, named);
}

// The ISA dims of a test that runs `iv`: the instruction set its kernel is
// written in and the register width it runs at, as kernelMenu() authored
// them beside the label that becomes the test's variant.
[[maybe_unused]] static void setIsaDims(Dims &dims, const xpupeak_cpu::IsaVariant &iv)
{
  dims.set({Dim::Isa, iv.isaDim});
  dims.set({Dim::SimdBits, iv.simdBits});
}

// Run one compute variant single-threaded (1T, on the fastest core) and across
// all logical cores (NT), emitting both metrics.  `v.fn(iters)` performs
// `iters` outer iterations of the kernel and returns a sink value (kept live so
// the compiler can't elide the work); `v.opsPerIter` is the op count one
// thread performs in one outer iteration (flops for FP, ops for INT).  `unit`,
// when non-empty, overrides the test's for these two readings -- what lets an
// int8 row live inside an otherwise floating-point test.  `named` are the
// keys of `dims` that tell this pair apart from the test's other readings;
// each reading's id is them and its scope (`fp32 fdiv ST`, or `ST` alone).
//
// A variant with other spellings (ChainVariant::alts) races them in each
// reading: every form runs for a quarter of the budget, and the fastest -- the
// earlier on a tie (kFormRaceTie) -- is timed again over the whole of it, so
// the reading is one measurement rather than the best of several noisy ones.
// Its note names the form, and so does the reading's `form` dim; --verbose
// logs every form's rate.  `dims` are the two readings' own (a family row's
// data type or operation); the ST reading adds `scope: core` -- one thread on
// one core -- while MT keeps the default, the whole processor.
[[maybe_unused]] static void emitCompute(CpuPeak &peak, logger::TestScope &test,
                                         const std::vector<Dim> &named,
                                         const xpupeak_cpu::ChainVariant &v,
                                         benchmark_config_t &cfg,
                                         const char *description = nullptr,
                                         const char *unit = nullptr,
                                         const Dims &dims = {})
{
  const int maxT = peak.pool->maxThreads();
  std::vector<double> sink((size_t)maxT, 0.0);
  unsigned int forced = peak.forceIters ? peak.specifiedIters : 0;

  // Ops per second of one form on `nThreads`, timed over `budgetUs`; <= 0 on failure.
  auto rate = [&](const xpupeak_cpu::ChainVariant &f, int nThreads, unsigned int budgetUs) {
    CpuPeak::Workload body = [&](int tid, uint64_t iters) {
      sink[(size_t)tid] += f.fn(iters);
    };
    return f.opsPerIter * peak.runWorkload(nThreads, body, budgetUs, forced);
  };

  std::vector<const xpupeak_cpu::ChainVariant *> forms{&v};
  for (int i = 0; i < v.nAlts; i++)
    forms.push_back(&v.alts[i]);

  const std::string stId = cpuReadingId(peak, dims, named, dim::Scope::Core);
  const std::string mtId = cpuReadingId(peak, dims, named, dim::Scope::Device);

  struct Reading { double rate; const xpupeak_cpu::ChainVariant *form; };
  auto measure = [&](int nThreads, const std::string &id) -> Reading {
    if (forms.size() == 1)
      return {rate(v, nThreads, cfg.targetTimeUs), &v};
    // A discarded warm-up first: the first probe otherwise runs on a core
    // still ramping (an M1 Pro's read 312 against its twin's 408), and with
    // ties going to the earlier form it is the one that loses.
    rate(v, nThreads, cfg.targetTimeUs / 8);
    std::vector<double> probe(forms.size());
    size_t best = 0;
    for (size_t i = 0; i < forms.size(); i++)
    {
      probe[i] = rate(*forms[i], nThreads, cfg.targetTimeUs / 4);
      if (probe[i] > probe[best] * xpupeak::kFormRaceTie)
        best = i;
    }
    if (xpupeak::verboseEnabled())
    {
      std::string line;
      for (size_t i = 0; i < forms.size(); i++)
      {
        char r[48];
        snprintf(r, sizeof(r), " %.4g G/s", probe[i] * 1e-9);
        line += (i ? "; " : "") + std::string(forms[i]->form) + r;
      }
      XPUPEAK_VLOG("[cpu] %s %s race: %s -- timing %s\n", peak.openFamily(), id.c_str(),
                   line.c_str(), forms[best]->form);
    }
    return {rate(*forms[best], nThreads, cfg.targetTimeUs), forms[best]};
  };

  const Reading st = measure(1, stId);
  const Reading mt = measure(maxT, mtId);

  // Keep the accumulated work observable so -O3 can't delete the kernels.
  volatile double keep = 0.0;
  for (int t = 0; t < maxT; t++) keep += sink[(size_t)t];
  (void)keep;

  // ST/MT mean the same thing in every test routed through this runner, so the
  // notes live here rather than at each call site.  A reading that names a
  // data type as well ("bf16 ST") has it in its id; the note only has to
  // explain the thread count.
  static const char *stNote = "One thread, on the fastest core.";
  static const char *mtNote = "Every hardware thread at once -- the whole chip, each core "
                              "doing as much as it can.";

  // A race names its winner inside the thread note, so the reading keeps to
  // two sentences.
  auto opts = [&](const char *threadNote, const Reading &r, bool singleThread) {
    logger::EmitOptions o;
    std::string note = threadNote;
    o.dims = dims;
    if (singleThread) o.dims.set({Dim::Scope, dim::Scope::Core});
    if (forms.size() > 1)
    {
      note.pop_back();   // the full stop
      note += " (fastest of " + std::to_string(forms.size()) + " spellings: " +
              r.form->form + ").";
      o.dims.set({Dim::Form, r.form->form});
    }
    o.description = description ? std::string(description) + "  " + note : note;
    if (unit) o.unit = unit;
    return o;
  };

  if (st.rate > 0.0) test.emit(stId, (float)st.rate, opts(stNote, st, true));
  else               test.skip(stId, ResultStatus::Error, "workload failed",
                               opts(stNote, st, true));

  if (mt.rate > 0.0) test.emit(mtId, (float)mt.rate, opts(mtNote, mt, false));
  else               test.skip(mtId, ResultStatus::Error, "workload failed",
                               opts(mtNote, mt, false));
}

// Why `slot` has no variant on this host.  `cpuLacks` is the call site's
// reason, right when the CPU lacks every feature that would give one; when the
// CPU has one but this binary cannot run it (xpupeak_cpu::MissingKernel), the
// skip names whose gap it is instead -- one clause per cause:
//   "this CPU has FEAT_SME, but this build has no kernel for it (its compiler
//    could not build one)"
[[maybe_unused]] static std::string unsupportedReason(const xpupeak_cpu::MenuSlot &slot,
                                                      const char *cpuLacks)
{
  using xpupeak_cpu::MissingKernel;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  const char *arch = "x86";
#else
  const char *arch = "Arm";
#endif
  std::string out;
  for (MissingKernel::Why why : {MissingKernel::NotBuilt, MissingKernel::TileStateRefused,
                                 MissingKernel::NotWritten})
  {
    std::vector<const char *> feats;
    for (const MissingKernel &k : slot.missing)
      if (k.why == why) feats.push_back(k.feature);
    if (feats.empty()) continue;

    std::string list = feats[0];
    for (size_t i = 1; i < feats.size(); i++)
      list += std::string(i + 1 < feats.size() ? ", " : " and ") + feats[i];
    const bool one = feats.size() == 1;
    const char *it = one ? "it" : "them";

    if (!out.empty()) out += "; ";
    out += "this CPU has " + list + ", but ";
    switch (why)
    {
    case MissingKernel::NotBuilt:
      out += std::string("this build has no kernel for ") + it +
             " (its compiler could not build " + (one ? "one" : "any") + ")";
      break;
    case MissingKernel::TileStateRefused:
      out += std::string("the OS refused ") + (one ? "its" : "their") + " tile state";
      break;
    case MissingKernel::NotWritten:
      out += std::string("XpuPeak has no ") + arch + " kernel for " + it + " yet";
      break;
    }
  }
  return out.empty() ? std::string(cpuLacks) : out;
}

// Run EVERY supported ISA variant of one compute kernel.  Each ISA is its own
// test -- comparing SSE2 against AVX-512 is the point of running both -- but
// they share one tag and are told apart by `variant`, so the ISA never gets
// slugged into the tag.  That keeps the tag identical across machines, which
// is what makes `--compare` work between them.  `unsupReason` is the skip when
// the CPU lacks the kernel's feature (see unsupportedReason()).  Each ISA's
// test holds one kernel at two thread counts, so its readings are `ST` and
// `MT`.
[[maybe_unused]] static void emitVariants(CpuPeak &peak, const logger::TestSpec &base,
                         const xpupeak_cpu::MenuSlot &slot,
                         const char *unsupReason, benchmark_config_t &cfg)
{
  logger::TestSpec spec = base;
  // Every test routed through emitCompute reports the same kernel at one thread
  // and at all of them.  That is homogeneous: the larger reading is the chip's
  // real peak for this kernel, not a number invented by picking the biggest of
  // several unrelated ones, which is the case the distinction exists to catch.
  // The per-core figure is one tap away, exactly as float2 is under float4.
  //
  // smt_scaling is the deliberate exception, and opens its own scope: there the
  // comparison between the two thread counts IS the result, so collapsing to
  // the larger would delete the finding.
  //
  // Set here rather than at thirty call sites because it is a property of this
  // runner -- every test it drives has exactly this pair of readings.
  spec.shape = TestShape::Homogeneous;
  if (spec.axis.empty()) spec.axis = "threads";

  if (slot.vars.empty())
  {
    // No ISA ran, so the test carries only the spec's dims (the data type
    // the missing reading would have had).
    auto test = peak.currentDeviceScope->beginTest(spec);
    // One skip, named by the format (or the family, cpuReadingId): there is
    // no ST/MT pair to distinguish when the kernel does not exist on this
    // host at all.
    test.skip(cpuReadingId(peak, base.dims, {}), ResultStatus::Unsupported,
              unsupportedReason(slot, unsupReason));
    return;
  }
  for (const auto &iv : slot.vars)
  {
    spec.variant = iv.isa;
    spec.dims = base.dims;
    setIsaDims(spec.dims, iv);
    auto test = peak.currentDeviceScope->beginTest(spec);
    emitCompute(peak, test, {}, iv.v, cfg);
  }
}

// One row of a family that shares a test: a data type, or an operation.
struct FamilyRow {
  const char *description;   // what this row measures, beyond the family
  const char *unsupReason;   // shown when the CPU lacks every variant of it
  const xpupeak_cpu::MenuSlot *slot;
  const char *unit = nullptr;  // nullptr = the test's unit
  // What the row measures, in dims: every family that shares a test holds
  // several data types or operations, so each row names its own -- on its
  // skips too, which say which measurement is missing.  Its readings' ids
  // are spelled from them (emitFamily's `named`).
  Dims dims{};
};

// Run a family of related kernels as ONE test per ISA, instead of one test per
// row.  The CPU matrix engine is six data types on one unit and the divide /
// sqrt rows are four operations on one unit; as separate tests they were six
// and four near-identical lines whose names carried the only difference.
//
// Rows are grouped by ISA rather than the other way round because the ISA is
// what makes two readings incomparable: bf16 on AMX and bf16 on SME are
// different hardware, while bf16 and fp16 on the same AMX are the same unit
// asked for a different format.  A row the host cannot run at all still
// appears, as a skip, so the reader sees which formats the engine lacks; a
// row another ISA runs skips in this ISA's test naming that ISA instead.
//
// `named` are the keys of the rows' dims that tell them apart -- the same on
// every machine, so a row's id does not change with which rows a build has:
// `{Dtype, Op}` spells `fp32 fdiv ST`, `{Dtype}` `bf16 MT`, and none `ST`.
[[maybe_unused]] static void emitFamily(CpuPeak &peak, const logger::TestSpec &base,
                       const std::vector<FamilyRow> &rows,
                       const std::vector<Dim> &named,
                       benchmark_config_t &cfg)
{
  logger::TestSpec spec = base;
  spec.shape = TestShape::Heterogeneous;

  // When every row of THIS call shares one unit override, it is the unit of
  // the readings this opening produces, so it heads them.  A mixed-unit call
  // keeps the family's unit and the rows carry their own.
  {
    const char *shared = rows.empty() ? nullptr : rows.front().unit;
    bool uniform = shared != nullptr;
    for (const FamilyRow &r : rows)
      if (!r.unit || std::string(r.unit) != shared) { uniform = false; break; }
    if (uniform) spec.unit = shared;
  }

  // A row that never ran still names the unit it would have been measured in:
  // an unsupported int8 row inside a floating-point test must not read as
  // flops.
  auto rowOpts = [](const FamilyRow &r) {
    logger::EmitOptions o;
    if (r.description) o.description = r.description;
    if (r.unit) o.unit = r.unit;
    o.dims = r.dims;
    return o;
  };

  // A row's one skip, where nothing ran it, takes the row's words alone.
  auto rowId = [&](const FamilyRow &r) { return cpuReadingId(peak, r.dims, named); };

  // Why row `r` has no reading in the `isa` test.  One that runs under another
  // ISA is missing here because this ISA has no form of it, not because the
  // CPU lacks it, which is all the row's own reason can say.
  auto rowReason = [&](const FamilyRow &r, const char *isa) {
    if (r.slot->vars.empty())
      return unsupportedReason(*r.slot, r.unsupReason);
    std::string runs;
    for (const auto &iv : r.slot->vars)
      runs += (runs.empty() ? "" : ", ") + std::string(iv.isa);
    return std::string(isa) + " has no " + rowId(r) + " form; this CPU runs it as " + runs;
  };

  // Ordered union of the ISAs any row supports, first-seen order (the menus
  // are built baseline-first, so this stays low-ISA to high-ISA).  Each is
  // kept as the first variant seen under its label, which carries the
  // label's dims.
  std::vector<const xpupeak_cpu::IsaVariant *> isas;
  for (const FamilyRow &r : rows)
    for (const auto &iv : r.slot->vars)
    {
      bool known = false;
      for (const xpupeak_cpu::IsaVariant *seen : isas)
        if (std::string(seen->isa) == iv.isa) { known = true; break; }
      if (!known) isas.push_back(&iv);
    }

  // Nothing on this host runs any of it: one test, one skip per row, each
  // saying why that particular format or operation is missing.
  if (isas.empty())
  {
    auto test = peak.currentDeviceScope->beginTest(spec);
    for (const FamilyRow &r : rows)
      test.skip(rowId(r), ResultStatus::Unsupported,
                unsupportedReason(*r.slot, r.unsupReason), rowOpts(r));
    return;
  }

  for (const xpupeak_cpu::IsaVariant *first : isas)
  {
    const char *isa = first->isa;
    spec.variant = isa;
    spec.dims = base.dims;
    setIsaDims(spec.dims, *first);
    auto test = peak.currentDeviceScope->beginTest(spec);
    for (const FamilyRow &r : rows)
    {
      const xpupeak_cpu::IsaVariant *match = nullptr;
      for (const auto &iv : r.slot->vars)
        if (std::string(iv.isa) == isa) { match = &iv; break; }

      if (!match)
      {
        test.skip(rowId(r), ResultStatus::Unsupported, rowReason(r, isa), rowOpts(r));
        continue;
      }
      emitCompute(peak, test, named, match->v, cfg,
                  r.description, r.unit, r.dims);
    }
  }
}

#endif // ENABLE_CPU
#endif // XPUPEAK_CPU_COMPUTE_COMMON_H
