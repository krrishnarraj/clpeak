#include <common/peak.h>
#include <common/common.h>
#include <common/coreml_cache.h>
#include <common/options.h>
#include <common/inventory.h>
#include <common/backend_registry.h>
#include <common/run_checkpoint.h>
#include <common/run_document.h>
#include <common/run_log.h>
#include <common/run_resume.h>
#include <common/logger_text.h>
#include <common/host_info.h>
#include <common/keep_awake.h>
#include <common/thermal.h>
#include <common/console_mute.h>
#include <common/hardware_link.h>
#include <common/measures.h>
#include <common/run_compare.h>
#include <version.h>
#include <iostream>
#include <vector>

#ifdef ENABLE_ONNX
#include <onnx/onnx_peak.h>  // onnxSetLibraryOverride, for --onnx-lib
#endif
#ifdef ENABLE_LITERT
#include <litert/litert_peak.h>  // litertSetLibraryOverride, for --litert-lib
#endif
#ifdef ENABLE_WEBGPU
#include <webgpu/webgpu_peak.h>  // webgpuSetLibraryOverride, for --webgpu-lib
#endif

int main(int argc, char **argv)
{
    // `clpeak` (the 3.x command) and `xpupeak` are one program; its messages
    // use the name it was started as.
    setProgramName(argc > 0 ? argv[0] : nullptr);
    CliOptions opts;
    parseCliOptions(argc, argv, opts);

    // --resume: carry on with an interrupted run's own options, from its
    // checkpoint, less what it finished (include/common/run_resume.h).
    ResumePlan resume;
    const bool resuming = !opts.resumeFile.empty();
    if (resuming)
    {
        CliOptions resumed;
        std::string error;
        if (!loadResumePlan(opts.resumeFile, resume, error) ||
            !resumeOptions(resume, opts, resumed, error))
        {
            std::cerr << error << "\n";
            return 1;
        }
        opts = std::move(resumed);
        size_t tests = 0;
        for (const DeviceResult &d : resume.seed.devices) tests += d.tests.size();
        std::cout << "Resuming " << opts.outputFile << ": " << tests
                  << " tests measured before it stopped";
        if (!resume.after.empty()) std::cout << " (" << resume.after << ")";
        std::cout << "\n";
    }
    xpupeak::setVerbose(opts.verbose);
#ifdef ENABLE_ONNX
    // Before any enumeration: --onnx-lib decides which runtime gets loaded,
    // and enumerate() is what loads it.
    if (!opts.onnxLibPath.empty())
        onnxSetLibraryOverride(opts.onnxLibPath);
    // Plugin providers register on the runtime's environment, which the
    // first enumeration creates: the set has to be in place before it.
    if (!opts.onnxEpLibraries.empty())
    {
        std::vector<OnnxEpLibrary> libs;
        for (const auto &e : opts.onnxEpLibraries)
            libs.push_back({e.first, e.second, true});
        onnxSetEpLibraries(std::move(libs));
    }
    if (opts.onnxWinml)
        onnxSetWinml(true, opts.onnxWinmlPath);
#endif
#ifdef ENABLE_LITERT
    if (!opts.litertLibPath.empty())
        litertSetLibraryOverride(opts.litertLibPath);
    if (!opts.litertNpuDir.empty())
        litertSetNpuDirOverride(opts.litertNpuDir);
#endif
#ifdef ENABLE_WEBGPU
    if (!opts.webgpuLibPath.empty())
        webgpuSetLibraryOverride(opts.webgpuLibPath);
#endif

    const auto &backends = backendRegistry();

    // Every backend `on` says, enumerated in run order, vendor stderr muted:
    // the table goes to stdout.
    auto enumerate = [&](auto on) {
        std::vector<BackendInventory> invs;
        for (const auto &be : backends)
            if (on(be.id))
            {
                xpupeak::ScopedConsoleMute mute(
                    xpupeak::ScopedConsoleMute::Capture::Verbose, {},
                    /*stderrOnly=*/true);
                invs.push_back(be.enumerate());
            }
        return invs;
    };

    // --list-devices: the hardware -- the system, its packages, its
    // processors and the devices that reach each, linked as a run links
    // them -- then every enabled backend's inventory, in one format and in
    // the order a run would visit them.
    if (opts.listDevices)
    {
        for (Backend b : opts.requestedButNotBuilt())
            std::cout << programName() << ": the " << backendInfo(b).name
                      << " backend is not in this build\n";
        std::vector<BackendInventory> invs =
            enumerate([&](Backend b) { return opts.backendEnabled(b); });
        const InventoryHardware hw = linkInventory(invs);
        printInventory(invs, std::cout, &hw);
        return 0;
    }

    // --devices gpu0: every device on that processor, as --list-devices with
    // these backend flags links them -- a listing of the backends the flags
    // leave on, whatever --devices also names.
    if (!opts.deviceProcessors.empty())
    {
        std::vector<BackendInventory> invs = enumerate(
            [&](Backend b) { return opts.enabledBackends.test(static_cast<size_t>(b)); });
        const InventoryHardware hw = linkInventory(invs);
        std::string error;
        if (!resolveProcessorSelectors(invs, hw, opts, error))
        {
            std::cerr << programName() << ": " << error << "\n";
            return 1;
        }
    }

    // --compare: the baseline, read once and before anything runs, so a file
    // that cannot be compared with -- a clpeak 3.x one among them -- says so
    // now rather than after the run.  Every backend's logger shares the load.
    std::shared_ptr<const xpupeak::CompareBaseline> baseline;
    if (!opts.compareFile.empty())
    {
        baseline = xpupeak::loadCompareBaseline(opts.compareFile);
        if (!baseline)
            return 1;   // the loader has said why
    }

    RunDocument combined;
    if (!resuming)
    {
        combined.meta.generator     = {RESULT_GENERATOR_NAME, XPUPEAK_VERSION_STR};
        combined.meta.generatedAt   = isoTimestampUtc();
        combined.meta.runId         = newRunId();
        combined.meta.evidenceKey   = newEvidenceKey();
        for (const auto &be : backends)
        {
            BuildBackend built = buildBackendFor(be.id);
            built.sdk = be.sdk();
            combined.meta.build.backends.push_back(std::move(built));
        }
#ifdef XPUPEAK_BUILD_CONFIG
        combined.meta.build.config = XPUPEAK_BUILD_CONFIG;
#endif
        combined.meta.system        = probeSystem();
        combined.meta.conditions    = probeConditions();
        combined.meta.invocation    = invocationFrom(opts, argc, argv);
        // --annotate: what only the person running it knows.  A resumed run
        // keeps its checkpoint's, which the app's Details editor may have
        // added to since.
        combined.meta.annotations   = opts.annotations;
    }

    // The run's diagnostic stream: every note, XPUPEAK_LOG line and relayed
    // library message from here on lands on combined.log -- and, with -o,
    // on the sidecar as it happens, so a crash inside a driver still leaves
    // a record.  Between backends no logger is open to print for it, so it
    // prints the way LoggerText would.
    RunLog runLog(combined);
    // And with -o, what has finished, which a run that dies continues from
    // (include/common/run_checkpoint.h).
    RunCheckpoint checkpoint(combined);
    runLog.setFallbackRenderer([&](const LogEntry &e) {
        if (!e.source.empty() || e.level == xpupeak::LogLevel::Debug ||
            e.level == xpupeak::LogLevel::Info)
        {
            if (opts.verbose) xpupeak::stderrWrite(e.message + "\n");
            return;
        }
        std::cout << e.message << "\n";
    });
    if (resuming)
        seedResume(resume, opts, combined, runLog, checkpoint);
    if (opts.enableOutput)
    {
        runLog.openSidecar(opts.outputFile, /*append=*/resuming && resume.sidecarFound);
        checkpoint.open(opts.outputFile);
    }

    // A backend asked for by name that this binary does not carry: say so,
    // or the run reads as "no devices".
    for (Backend b : opts.requestedButNotBuilt())
        XPUPEAK_LOG(Warning, "%s: the %s backend is not in this build",
                    programName(), backendInfo(b).name);

    // --verbose: the file also carries what --list-devices would have shown
    // -- every device each backend saw, and why a backend had none -- since
    // "my NPU is not listed" is the question a verbose dump exists to answer.
    // Costs an enumeration pass, which is why it is not on by default.
    if (opts.verbose && opts.enableOutput)
        for (const auto &be : backends)
            if (opts.backendEnabled(be.id))
            {
                xpupeak::ScopedConsoleMute mute(
                    xpupeak::ScopedConsoleMute::Capture::Verbose, {},
                    /*stderrOnly=*/true);
                combined.inventory.push_back(be.enumerate());
            }

    // Held until main returns: the run is compute with no user input, which
    // every OS idle timer counts as idle (include/common/keep_awake.h).
    xpupeak::KeepAwake keepAwake;
    // And paused while the OS says the device is too hot (thermal.h).
    xpupeak::ThermalWatch thermalWatch;

    // Run every enabled backend in order.  No devices is not an error
    // (normal in VM/CI environments).  Only real failures (driver init,
    // runtime errors) produce a non-zero status.  We OR the statuses so
    // any real error from any backend surfaces in the exit code.
    int lastError = 0;

    for (const auto &be : backends)
    {
        if (!opts.backendEnabled(be.id))
            continue;
        // Finished by the part of the run this one resumes.
        if (opts.resume.backendsDone.test(static_cast<size_t>(be.id)))
            continue;

        auto peak = be.create();
        // --verbose with -o: the base logger mirrors the metric rows onto the
        // document's log beside the backend/device/test headers it always
        // records, so the file's `log` reads as the run looked live.  The
        // sidecar gets them either way.
        const bool mirror = opts.verbose && opts.enableOutput;
        peak->log.reset(
            new LoggerText(std::cout, opts.compareFile, opts.describe, opts.verbose, mirror));
        peak->applyOptions(opts);
        int status = peak->runAll();
        combined.append(peak->log->doc);
        // Whatever this backend had Core ML compile is finished with; the
        // backends that use Core ML clean up after themselves as they go,
        // and this is the backstop for one that does not yet (see
        // include/common/coreml_cache.h).  A no-op off Apple platforms.
        xpupeak::purgeCoreMLCompileCache();

        if (status != 0)
            lastError |= status;
    }

    // Every device onto the processor it is a view of, before the file is
    // written (include/common/hardware_link.h).
    xpupeak::linkHardware(combined);

    combined.meta.durationS = checkpoint.runningS();
    finishConditions(combined.meta.conditions);
    if (resuming)
        combined.meta.resumed.push_back(checkpoint.partRecord(combined));
    runLog.finish();

    // Centralized file dump.  A failed dump surfaces in the exit code like any
    // backend failure -- and keeps the sidecar, which is then the only record
    // of the run.
    if (opts.enableOutput)
    {
        const bool saved = saveRunJson(combined, opts.outputFile);
        runLog.closeSidecar(/*remove=*/saved);
        checkpoint.close(/*remove=*/saved);
        if (!saved)
            lastError |= 1;
    }

    // --summary and --compare's report: from the run as its file holds it --
    // canonical dims, values as written -- so they say what the app says of
    // the same file (include/common/measures.h).
    if (opts.summary || baseline)
    {
        RunDocument asFile;
        std::string error;
        if (!xpupeak::asSaved(combined, asFile, error))
        {
            std::cerr << programName() << ": " << error << "\n";
            lastError |= 1;
        }
        else
        {
            const xpupeak::HeadlineCatalog &catalog = xpupeak::HeadlineCatalog::bundled();
            if (opts.summary)
                printRunSummary(asFile, catalog, std::cout);
            if (baseline)
                printRunCompare(asFile, *baseline, catalog, opts.verbose, std::cout);
        }
    }

    return lastError;
}
