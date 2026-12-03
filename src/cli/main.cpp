#include <common/common.h>
#include <common/options.h>
#include <common/inventory.h>
#include <common/run_document.h>
#include <common/run_host.h>
#include <common/run_resume.h>
#include <common/logger_text.h>
#include <common/measures.h>
#include <common/run_compare.h>
#include <iostream>
#include <memory>
#include <vector>

int main(int argc, char **argv)
{
    // `clpeak` (the 3.x command) and `xpupeak` are one program; its messages
    // use the name it was started as.
    setProgramName(argc > 0 ? argv[0] : nullptr);
    CliOptions opts;
    parseCliOptions(argc, argv, opts);

    // --list-devices: the hardware -- the system, its packages, its
    // processors and the devices that reach each, linked as a run links
    // them -- then every enabled backend's inventory, in one format and in
    // the order a run would visit them.
    if (opts.listDevices)
    {
        xpupeak::setVerbose(opts.verbose);
        configureBackends(opts);
        for (Backend b : opts.requestedButNotBuilt())
            std::cout << programName() << ": the " << backendInfo(b).name
                      << " backend is not in this build\n";
        std::vector<BackendInventory> invs =
            enumerateBackends([&](Backend b) { return opts.backendEnabled(b); });
        const InventoryHardware hw = linkInventory(invs);
        printInventory(invs, std::cout, &hw);
        return 0;
    }

    // The run (include/common/run_host.h), in text on stdout.  Every hook
    // reads `opts` as the run left it: a resumed run's own options.
    std::shared_ptr<const xpupeak::CompareBaseline> baseline;
    RunHost host;
    host.makeLogger = [&](bool mirror) -> std::unique_ptr<logger> {
        return std::make_unique<LoggerText>(std::cout, opts.compareFile, opts.describe,
                                            opts.verbose, mirror);
    };
    // Between backends no logger is open to print an entry, so it prints the
    // way LoggerText would.
    host.renderLog = [&](const LogEntry &e) {
        if (!e.source.empty() || e.level == xpupeak::LogLevel::Debug ||
            e.level == xpupeak::LogLevel::Info)
        {
            if (opts.verbose) xpupeak::stderrWrite(e.message + "\n");
            return;
        }
        std::cout << e.message << "\n";
    };
    host.refuse = [](const std::string &why) { std::cerr << why << "\n"; };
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
