// runBenchmarks(): the run both hosts drive (include/common/run_host.h).

#include <common/run_host.h>
#include <common/backend_registry.h>
#include <common/diagnostics.h>
#include <common/console_mute.h>
#include <common/coreml_cache.h>
#include <common/hardware_link.h>
#include <common/host_info.h>
#include <common/keep_awake.h>
#include <common/logger.h>
#include <common/peak.h>
#include <common/run_checkpoint.h>
#include <common/run_log.h>
#include <common/run_cancel.h>
#include <common/run_resume.h>
#include <common/run_workers.h>
#include <common/thermal.h>
#include <version.h>

void configureBackends(const CliOptions &opts)
{
    for (const auto &be : backendRegistry())
        be.configure(opts);
}

std::vector<BackendInventory> enumerateBackends(
    const std::function<bool(Backend)> &on, const std::vector<std::string> &args,
    const std::function<void(const std::string &)> &initializing)
{
    std::vector<BackendInventory> invs;
    for (const auto &be : backendRegistry())
        if (on(be.id))
        {
            if (initializing) initializing(backendInfo(be.id).name);
            // A runtime that aborts or clashes with another's takes only its
            // own worker down (include/common/run_workers.h).
            if (xpupeak::workerLauncher())
            {
                invs.push_back(xpupeak::listInWorker(be.id, args));
                continue;
            }
            xpupeak::ScopedConsoleMute mute(
                xpupeak::ScopedConsoleMute::Capture::Verbose, {},
                /*stderrOnly=*/true);
            invs.push_back(be.enumerate());
        }
    return invs;
}

int runBackendHere(const RunHost &host, Backend b, const CliOptions &opts, bool mirror,
                   const std::function<void(const RunDocument &)> &finished)
{
    for (const auto &be : backendRegistry())
    {
        if (be.id != b) continue;
        if (host.initializing) host.initializing(backendInfo(b).name);
        auto peak = be.create();
        // --verbose with -o: the base logger mirrors the metric rows onto the
        // document's log beside the backend/device/test headers it always
        // records, so the file's `log` reads as the run looked live.  The
        // sidecar gets them either way.
        peak->log = host.makeLogger(mirror);
        peak->applyOptions(opts);
        const int status = peak->runAll();
        peak->recordOutcome(status);
        finished(peak->log->doc);
        // Whatever this backend had Core ML compile is finished with; the
        // backends that use Core ML clean up after themselves as they go,
        // and this is the backstop for one that does not yet (see
        // include/common/coreml_cache.h).  A no-op off Apple platforms.
        xpupeak::purgeCoreMLCompileCache();
        return status;
    }
    return 0;
}

std::optional<int> runBenchmarks(const RunHost &host, CliOptions &opts, int argc,
                                 char **argv, RunDocument &doc)
{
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
            host.refuse(error);
            return std::nullopt;
        }
        opts = std::move(resumed);
    }
    xpupeak::setVerbose(opts.verbose);
    configureBackends(opts);
    // The argv the run's options came from, less the program's name: what a
    // worker parses them from again.  A resumed run's is its checkpoint's.
    std::vector<std::string> runArgs;
    if (resuming)
    {
        const std::vector<std::string> &given = resume.seed.meta.invocation.argv;
        if (!given.empty())
            runArgs.assign(given.begin() + 1, given.end());
    }
    else
        for (int i = 1; i < argc; i++)
            if (argv[i])
                runArgs.push_back(argv[i]);

    // --devices gpu0: every device on that processor, as --list-devices with
    // these backend flags links them -- a listing of the backends the flags
    // leave on, whatever --devices also names.
    if (!opts.deviceProcessors.empty())
    {
        std::vector<BackendInventory> invs = enumerateBackends(
            [&](Backend b) { return opts.enabledBackends.test(static_cast<size_t>(b)); },
            runArgs, host.initializing);
        const InventoryHardware hw = linkInventory(invs);
        std::string error;
        if (!resolveProcessorSelectors(invs, hw, opts, error))
        {
            host.refuse(std::string(programName()) + ": " + error);
            return std::nullopt;
        }
    }

    if (host.ready && !host.ready(resuming ? &resume : nullptr))
        return std::nullopt;

    const auto &backends = backendRegistry();
    if (!resuming)
    {
        doc.meta.generator     = {RESULT_GENERATOR_NAME, XPUPEAK_VERSION_STR};
        doc.meta.generatedAt   = isoTimestampUtc();
        doc.meta.runId         = newRunId();
        doc.meta.evidenceKey   = newEvidenceKey();
        for (const auto &be : backends)
        {
            BuildBackend built = buildBackendFor(be.id);
            built.sdk = be.sdk();
            doc.meta.build.backends.push_back(std::move(built));
        }
#ifdef XPUPEAK_BUILD_CONFIG
        doc.meta.build.config = XPUPEAK_BUILD_CONFIG;
#endif
        doc.meta.system        = probeSystem();
        doc.meta.conditions    = probeConditions();
        doc.meta.invocation    = invocationFrom(opts, argc, argv);
        // --annotate: what only the person running it knows.  A resumed run
        // keeps its checkpoint's, which the app's Details editor may have
        // added to since.
        doc.meta.annotations   = opts.annotations;
    }

    // The run's diagnostic stream: every note, XPUPEAK_LOG line and relayed
    // library message from here on lands on doc.log -- and, with -o, on the
    // sidecar as it happens, so a crash inside a driver still leaves a
    // record (the app adopts one left behind on its next launch).  Between
    // backends no logger is open to show an entry, so the host's renderLog
    // does.
    RunLog runLog(doc);
    // And with -o, what has finished, which a run that dies continues from
    // (include/common/run_checkpoint.h).
    RunCheckpoint checkpoint(doc);
    runLog.setFallbackRenderer(host.renderLog);
    if (resuming)
        seedResume(resume, opts, doc, runLog, checkpoint);   // the parts before
    else
        // Until a backend says what became of it: what a run that ends
        // before it leaves in its file.
        for (const auto &be : backends)
            doc.backendOutcome(backendInfo(be.id).name,
                               opts.backendEnabled(be.id) ? xpupeak::BackendStatus::NotReached
                                                          : xpupeak::BackendStatus::NotSelected);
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
    // An enumeration pass in the CLI; in the app, which enumerated for its
    // run screen, the memoised probes make it cheap.
    if (opts.verbose && opts.enableOutput)
        for (BackendInventory &inv :
             enumerateBackends([&](Backend b) { return opts.backendEnabled(b); }, runArgs,
                               host.initializing))
            doc.inventory.push_back(std::move(inv));

    // Held for the run: it is compute with no user input, which every OS
    // idle timer counts as idle, and a window being open does not count as
    // activity either; on Android and iOS it is a no-op and the app keeps the
    // screen on itself (include/common/keep_awake.h).
    xpupeak::KeepAwake keepAwake;
    // And paused while the OS says the device is too hot (thermal.h) -- on a
    // phone, where it matters.
    xpupeak::ThermalWatch thermalWatch;

    // Every enabled backend in order.  No devices is not an error (normal in
    // VM/CI environments); only real failures (driver init, runtime errors)
    // give a non-zero status, OR'd so any backend's error surfaces.
    int status = 0;
    for (const auto &be : backends)
    {
        if (!opts.backendEnabled(be.id) || xpupeak::cancelRequested())
            continue;
        // Finished by the part of the run this one resumes.
        if (opts.resume.backendsDone.test(static_cast<size_t>(be.id)))
            continue;

        checkpoint.beginBackend(backendInfo(be.id).name);
        // A runtime that crashes takes only its own worker down, and two
        // runtimes that cannot share a process never meet: the worker's
        // readings, log and checkpoint writes come back here as they happen
        // (include/common/run_workers.h).
        if (xpupeak::workerLauncher())
            status |= xpupeak::runInWorker(host, be.id, runArgs, opts, doc);
        else
            status |= runBackendHere(host, be.id, opts, opts.verbose && opts.enableOutput,
                                     [&](const RunDocument &part) { doc.append(part); });
        checkpoint.endBackend();
    }

    // Every device onto the processor it is a view of, before the file is
    // written (include/common/hardware_link.h).
    xpupeak::linkHardware(doc);

    const bool cancelled = xpupeak::cancelRequested();
    doc.meta.cancelled = cancelled;
    doc.meta.durationS = checkpoint.runningS();
    finishConditions(doc.meta.conditions);
    if (resuming)
        doc.meta.resumed.push_back(checkpoint.partRecord(doc));
    runLog.finish();

    // The file, also after a cancellation, so partial results are kept: the
    // `cancelled` flag is what tells a reader they are partial -- without
    // it, every test the run never reached looks like hardware that lacks
    // the feature.  A failed save surfaces in the status like any backend
    // failure and keeps the sidecar, which is then the only record of the
    // run.  A cancelled run keeps its checkpoint too, so it can still be
    // continued (--resume): what it saved is its result until then.
    if (opts.enableOutput)
    {
        const bool saved = saveRunJson(doc, opts.outputFile);
        runLog.closeSidecar(/*remove=*/saved);
        checkpoint.close(/*remove=*/saved && !cancelled);
        if (!saved)
            status |= 1;
    }
    return status;
}
