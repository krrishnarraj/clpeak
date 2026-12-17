#ifndef XPUPEAK_PEAK_H
#define XPUPEAK_PEAK_H

#include <memory>
#include <string>
#include <bitset>
#include <map>
#include <vector>
#include <common/common.h>
#include <common/logger.h>

struct CliOptions;

class Peak {
public:
    std::unique_ptr<logger> log;

    // Which backend this is, for the device selector and the run loop.
    virtual Backend backend() const = 0;

    unsigned int warmupCount = 2;
    unsigned int specifiedIters = 0;
    unsigned int targetTimeUs = DEFAULT_TARGET_TIME_US;
    bool forceIters = false;

    // ---- Gating state (was BackendGating) -------------------------------
    std::bitset<static_cast<size_t>(Benchmark::COUNT)> enabledTests;
    // Unknown is the sentinel and never gets a bit (isCategoryEnabled
    // rejects it), so it doubles as the count of real categories.
    std::bitset<static_cast<size_t>(Category::Unknown)> enabledCategories;

    Peak() {
        enabledTests.set();
        enabledTests.reset(static_cast<size_t>(Benchmark::HostMemoryRead));
        enabledCategories.set();
    }

    bool isTestEnabled(Benchmark b) const {
        return enabledTests.test(static_cast<size_t>(b));
    }

    bool isCategoryEnabled(Category c) const {
        if (c == Category::Unknown) return false;
        return enabledCategories.test(static_cast<size_t>(c));
    }

    // What the run was asked for -- the category and test flags -- and
    // nothing else: blind to a cancel and to a resume.  For a test that asks
    // whether another one measures its family, where "already measured by
    // the part of the run this one resumes" must read as measured, not as
    // deselected.
    bool isSelected(Benchmark b) const {
        return isCategoryEnabled(categoryOf(b)) && isTestEnabled(b);
    }

    // A requested cancellation (xpupeak::requestCancel) gates every remaining
    // test off, so runAll() unwinds quickly at the next test boundary.  So
    // does a Benchmark the part of the run this one resumes already finished
    // on the open device (--resume).
    bool isAllowed(Benchmark b) const {
        return !xpupeak::cancelRequested() && isSelected(b) && !resumedPast(b);
    }

    // ---- Benchmark admission --------------------------------------------
    //
    // A backend's one gate per Benchmark per device:
    //
    //   if (auto run = admit(Benchmark::ComputeSP)) runComputeSP(dev, cfg);
    //
    // True when isAllowed() is.  When the guard goes out of scope -- the
    // runner has returned -- the Benchmark is finished on the open device:
    // the run's checkpoint records it, and a run resumed from that
    // checkpoint skips it (include/common/run_checkpoint.h).  A cancel or an
    // exception that cuts it short leaves it unfinished.
    //
    // While it lives, the backend's logger knows the Benchmark is open
    // (logger::openBenchmark): every test the runner opens is that family's
    // -- the document's `benchmark`, and the test's id, title and category
    // -- with no call site saying so.  A test opened under none is a bug a
    // debug build stops at.
    //
    // isAllowed() stays the question a backend asks without starting
    // anything -- which kernels to build, whether a shared probe is needed.
    // A Benchmark measured by several runners takes one guard around all of
    // them: one per runner would mark it finished after the first.
    class Admission {
    public:
        Admission(Peak *peak, Benchmark b, bool admitted);
        ~Admission();
        Admission(const Admission &) = delete;
        Admission &operator=(const Admission &) = delete;
        Admission(Admission &&other) noexcept;
        Admission &operator=(Admission &&) = delete;

        explicit operator bool() const { return admitted; }

    private:
        Peak     *peak;
        Benchmark bench;
        bool      admitted;
        int       exceptionsAtEntry;
        Benchmark outer = Benchmark::COUNT;   // the logger's open Benchmark before this one
    };

    Admission admit(Benchmark b);

    // The family the open admission measures, by its flag ("gemm"): the id
    // of the test it opens, and what a --verbose line names it by.  "" with
    // none open.
    const char *openFamily() const {
        return log ? benchmarkFlag(log->openBenchmark()) : "";
    }

    // ---- A step that may end the process -------------------------------
    //
    // Work outside every Benchmark that a runtime may answer by ending the
    // process rather than declining -- a probe compiled as a device opens --
    // taken under a guard:
    //
    //   if (auto step = riskyStep("probing fp8_e4m3", "that data type recorded as unsupported"))
    //     build();
    //   else
    //     refuse("... (" + step.ended() + ")");
    //
    // In a worker (include/common/run_workers.h) the supervisor is told
    // where the worker is while the guard lives, `step` naming it on the
    // open device and `skipped` what passing over it means, both in the
    // supervisor's message should the worker die there.  The worker it then
    // starts is armed with the step, and its guard there is false, with
    // ended() how the worker before it ended ("exit code 1"): the backend
    // records what that step would have told it as refused, and goes on.
    // `step` must name the same work in every process of the run.  In one
    // process -- --in-process, Android, iOS -- it is always true and does
    // nothing.
    class RiskyStep {
    public:
        RiskyStep() = default;
        ~RiskyStep();
        RiskyStep(const RiskyStep &) = delete;
        RiskyStep &operator=(const RiskyStep &) = delete;
        RiskyStep(RiskyStep &&other) noexcept;
        RiskyStep &operator=(RiskyStep &&) = delete;

        // False where a worker before this one died at the step.
        explicit operator bool() const { return armedEnded.empty(); }
        // How it ended there: "exit code 1", "signal 6, SIGABRT".
        const std::string &ended() const { return armedEnded; }

    private:
        friend class Peak;
        bool        open = false;   // the supervisor was told it began
        std::string armedEnded;
    };

    RiskyStep riskyStep(const std::string &step, const std::string &skipped);

    // ---- Device selection ------------------------------------------------
    // The --devices items that name this backend, resolved by applyOptions.
    // Empty = every device.  `index` is the backend's own numbering, the one
    // --list-devices prints and the document records.
    std::vector<int> selectedDevices;

    // --resume: this backend's devices the part of the run before finished
    // whole, and on the rest the Benchmarks it finished, by device index.
    std::vector<int> resumeDevicesDone;
    std::map<int, std::bitset<static_cast<size_t>(Benchmark::COUNT)>> resumeBenchmarksDone;

    // Asked once of every device the backend finds, which is also how
    // recordOutcome() knows whether it found any and took one.
    bool isDeviceSelected(int index) {
        devicesFound++;
        for (int i : resumeDevicesDone)
            if (i == index) return false;
        bool selected = selectedDevices.empty();
        for (int i : selectedDevices)
            if (i == index) selected = true;
        if (selected) devicesTaken++;
        return selected;
    }
    // --------------------------------------------------------------------

    virtual ~Peak() = default;

    // Copy common fields from CliOptions, including the device selection
    // for backend().  A derived class that overrides this MUST call the base
    // implementation.
    virtual void applyOptions(const CliOptions &opts);

    // Run all enabled benchmarks on available devices.
    virtual int runAll() = 0;

    // What became of the backend, onto its logger's document once runAll()
    // has returned `status` (run_host.cpp): what it said itself, else what
    // its devices and that status say.
    void recordOutcome(int status);

protected:
    // runAll() has nothing to run on: the note a person sees, the backend's
    // outcome in the document (docs/format-v4.md, What each backend did),
    // and what runAll() returns, an absent runtime or device being no error:
    //
    //   if (devIndices.empty())
    //     return unavailable(BackendStatus::NoDevice, "no devices found");
    int unavailable(xpupeak::BackendStatus why, const std::string &reason);

private:
    int devicesFound = 0;
    int devicesTaken = 0;

    // Whether the part of the run this one resumes finished `b` on the
    // device open in this backend's logger.
    bool resumedPast(Benchmark b) const;

    // `b` finished on the open device: tell the run's checkpoint.
    void benchmarkFinished(Benchmark b);

    // --skip-crashed: the Benchmark a resumed run reaches first is where the
    // part before it died, and is recorded as such instead of run again.
    void recordCrashed(Benchmark b);
};

#endif // XPUPEAK_PEAK_H
