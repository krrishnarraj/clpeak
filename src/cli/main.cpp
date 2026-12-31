#include <common/common.h>
#include <common/options.h>
#include <common/inventory.h>
#include <common/run_document.h>
#include <common/run_host.h>
#include <common/run_resume.h>
#include <common/logger_text.h>
#include <common/measures.h>
#include <common/run_compare.h>
#include <common/diagnostics.h>
#include <common/run_log.h>
#include <common/run_workers.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

// --list-devices has no run, so no RunLog: its diagnostics (what --verbose
// is for) go to the terminal as with no sink, and with -o also to the
// `<output>.log` beside the listing, as a run's do.
class ListingLog : public xpupeak::LogSink
{
public:
    ListingLog(const std::string &path, bool verbose) : verbose_(verbose)
    {
        if (!path.empty()) file_ = std::fopen(path.c_str(), "w");
    }
    ~ListingLog() override { if (file_) std::fclose(file_); }
    bool opened() const { return file_ != nullptr; }

    void onLog(xpupeak::LogLevel level, const std::string &, const std::string &message) override
    {
        if (level == xpupeak::LogLevel::Debug && !verbose_) return;
        xpupeak::stderrWrite(message + "\n");
        if (file_)
        {
            std::fputs(message.c_str(), file_);
            std::fputs("\n", file_);
            std::fflush(file_);
        }
    }

private:
    FILE *file_ = nullptr;
    bool  verbose_;
};

// The CLI's run host: each backend's results as text on stdout, an entry
// recorded between backends printed the way LoggerText would print it,
// refusals on stderr.  A backend's `run` worker reports through the same
// (include/common/run_workers.h), straight to the stdout it inherits.  Every
// hook reads `opts` as it is when called: for the run, a resumed run's own
// options.
RunHost textHost(const CliOptions &opts)
{
    RunHost host;
    host.makeLogger = [&opts](bool mirror) -> std::unique_ptr<logger> {
        return std::make_unique<LoggerText>(std::cout, opts.compareFile, opts.describe,
                                            opts.verbose, mirror);
    };
    // Between backends no logger is open to print an entry, so it prints the
    // way LoggerText would.
    host.renderLog = [&opts](const LogEntry &e) {
        if (!e.source.empty() || e.level == xpupeak::LogLevel::Debug ||
            e.level == xpupeak::LogLevel::Info)
        {
            if (opts.verbose) xpupeak::stderrWrite(e.message + "\n");
            return;
        }
        std::cout << e.message << "\n";
    };
    host.refuse = [](const std::string &why) { std::cerr << why << "\n"; };
    return host;
}

} // namespace

int main(int argc, char **argv)
{
#ifdef _WIN32
    // Every string the program prints is UTF-8 (the "·" between a device's
    // facts); a console left on its OEM code page (437/850) shows those
    // bytes as "┬À".  Switch it for this process and put it back on exit.
    static const UINT previousCodePage = GetConsoleOutputCP();
    if (previousCodePage != 0 && previousCodePage != CP_UTF8 && SetConsoleOutputCP(CP_UTF8))
        std::atexit([] { SetConsoleOutputCP(previousCodePage); });
#endif
    // `clpeak` (the 3.x command) and `xpupeak` are one program; its messages
    // use the name it was started as.
    setProgramName(argc > 0 ? argv[0] : nullptr);
    // One backend's worker, which this program starts as itself
    // (include/common/run_workers.h): its hidden head is not an option.
    if (xpupeak::isWorkerArgv(argc, argv))
        return xpupeak::runWorker(argc, argv, textHost);
    CliOptions opts;
    parseCliOptions(argc, argv, opts);
    // Each backend in a process of its own, this executable again, unless
    // --in-process asks for one process to debug.
    xpupeak::WorkerLauncher self;
    if (!opts.inProcess && xpupeak::selfWorkerLauncher(argc > 0 ? argv[0] : nullptr, self))
        xpupeak::setWorkerLauncher(std::move(self));

    // --list-devices: the hardware -- the system, its packages, its
    // processors and the devices that reach each, linked as a run links
    // them -- then every enabled backend's inventory, in one format and in
    // the order a run would visit them.
    if (opts.listDevices)
    {
        xpupeak::setVerbose(opts.verbose);
        const bool sidecar = opts.enableOutput && opts.verbose;   // no diagnostics, no file
        ListingLog log(sidecar ? RunLog::sidecarPathFor(opts.outputFile) : "",
                       opts.verbose);
        if (sidecar && !log.opened())
        {
            std::cerr << programName() << ": cannot write "
                      << RunLog::sidecarPathFor(opts.outputFile) << "\n";
            return 1;
        }
        xpupeak::setLogSink(&log);
        configureBackends(opts);
        for (Backend b : opts.requestedButNotBuilt())
            std::cout << programName() << ": the " << backendInfo(b).name
                      << " backend is not in this build\n";
        std::vector<BackendInventory> invs =
            enumerateBackends([&](Backend b) { return opts.backendEnabled(b); },
                              std::vector<std::string>(argv + 1, argv + argc));
        const InventoryHardware hw = linkInventory(invs);
        printInventory(invs, std::cout, &hw);
        xpupeak::setLogSink(nullptr);
        // -o: the same listing as JSON, the document the app's catalog reads.
        if (opts.enableOutput)
        {
            std::ofstream f(opts.outputFile);
            f << inventoryToJson(invs, &hw) << "\n";
            if (!f)
            {
                std::cerr << programName() << ": cannot write " << opts.outputFile << "\n";
                return 1;
            }
        }
        return 0;
    }

    // The run (include/common/run_host.h), in text on stdout.  Every hook
    // reads `opts` as the run left it: a resumed run's own options.
    std::shared_ptr<const xpupeak::CompareBaseline> baseline;
    RunHost host = textHost(opts);
    host.ready = [&](const ResumePlan *resumed) {
        if (resumed)
        {
            size_t tests = 0;
            for (const DeviceResult &d : resumed->seed.devices) tests += d.tests.size();
            std::cout << "Resuming " << opts.outputFile << ": " << tests
                      << " tests measured before it stopped";
            if (!resumed->after.empty()) std::cout << " (" << resumed->after << ")";
            std::cout << "\n";
        }
        // --compare: the baseline, read once and before anything runs, so a
        // file that cannot be compared with -- a clpeak 3.x one among them --
        // says so now rather than after the run.  Every backend's logger
        // shares the load.
        if (!opts.compareFile.empty())
        {
            baseline = xpupeak::loadCompareBaseline(opts.compareFile);
            if (!baseline)
                return false;   // the loader has said why
        }
        return true;
    };

    RunDocument combined;
    const std::optional<int> run = runBenchmarks(host, opts, argc, argv, combined);
    if (!run)
        return 1;
    int lastError = *run;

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
