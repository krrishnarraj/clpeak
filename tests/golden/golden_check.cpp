#include <common/json.h>
#include <common/model_key.h>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace xpupeak;

static std::string address(const MeasuredReading &r)
{
    const int platform = r.device->platformIndex;
    return r.backend() + ":" + (platform < 0 ? "" : std::to_string(platform) + ":") +
           std::to_string(r.device->deviceIndex) + "/" + r.test->key() +
           (r.revision() == 1 ? "" : "#" + std::to_string(r.revision())) + "/" + r.metric->id;
}

int main(int argc, char **argv)
{
    RunDocument doc;
    if (argc != 2 || !loadRunJson(argv[1], doc)) return 1;
    RunDocument saved;
    std::string error;
    if (!asSaved(doc, saved, error))
    {
        std::cerr << error << '\n';
        return 1;
    }
    doc = std::move(saved);
    const std::string file = argv[1];
    std::ifstream input(file.substr(0, file.rfind(".xpupeak.json")) + ".expected.json");
    std::ostringstream raw;
    raw << input.rdbuf();
    const auto expected = jsonParse(raw.str());
    std::map<std::string, std::string> actual;
    const auto &catalog = HeadlineCatalog::bundled();
    actual["catalog"] = std::to_string(catalog.version);
    actual["system"] = systemModelKey(doc.meta.system);
    auto fact = [&](const std::string &key, const std::string &value) {
        if (!value.empty()) actual[key] = value;
    };
    auto number = [&](const std::string &key, std::uint64_t value) {
        if (value) actual[key] = std::to_string(value);
    };
    const auto &system = doc.meta.system;
    fact("soc", system.soc);
    fact("socModel", system.socModel);
    fact("formFactorFrom", system.formFactorFrom);
    fact("socFrom", system.socFrom);
    fact("socManufacturer", system.socManufacturer);
    fact("formFactor", system.formFactor);
    fact("installedFrom", system.memory.installedFrom);
    number("installed", system.memory.installedBytes);
    for (const auto &pkg : doc.packages)
    {
        actual["package/" + pkg.id] = packageModelKey(doc, pkg);
        fact(pkg.id + "/kindFrom", pkg.kindFrom);
        fact(pkg.id + "/nameFrom", pkg.nameFrom);
    }
    for (const auto &p : doc.processors)
    {
        const auto &f = p.facts;
        fact(p.id + "/nameFrom", p.nameFrom);
        fact(p.id + "/nameBackend", p.nameBackend);
        fact(p.id + "/idScheme", f.idScheme);
        fact(p.id + "/subsystemVendorId", f.subsystemVendorId);
        fact(p.id + "/subsystemDeviceId", f.subsystemDeviceId);
        number(p.id + "/coresPerSocket", f.cpu.coresPerSocket);
        number(p.id + "/threadsAvailable", f.cpu.threadsAvailable);
        fact(p.id + "/memoryKind", f.memoryKind);
        fact(p.id + "/memoryBytesFrom", f.memoryBytesFrom);
        fact(p.id + "/memoryType", f.memoryType);
        number(p.id + "/memoryBusWidthBits", f.memoryBusWidthBits);
        number(p.id + "/dedicatedMemoryBytes", f.dedicatedMemoryBytes);
    }
    const auto measures = RunMeasures::of(doc);
    int i = 0;
    for (const auto &g : measures.groups)
    {
        const auto prefix = std::to_string(i++) + "/";
        actual[prefix + "model"] = modelKey(doc, g);
        auto &members = actual[prefix + "members"];
        for (const auto *p : g.listed) members += (members.empty() ? "" : ",") + p->id;
        actual[prefix + "views"] = std::to_string(g.devices.size());
        unsigned attempts = 0, readings = 0;
        for (const auto *view : g.devices)
        {
            for (const auto &test : view->tests)
            {
                ++attempts;
                for (const auto &metric : test.metrics)
                {
                    MeasuredReading reading;
                    if (measureReading(*view, test, metric, doc.meta.dimKeyClasses, reading))
                        ++readings;
                }
            }
        }
        actual[prefix + "coverage"] = std::to_string(attempts) + "/" + std::to_string(readings);
        for (const auto &b : g.byKey)
        {
            const auto key = prefix + b.key.id;
            actual[key] = address(b.best);
            for (const auto &r : b.byBackend)
            {
                actual[key + "/" + r.backend()] = address(r);
                for (const auto &d : r.dims)
                    actual[prefix + address(r) + "/" + d.key] = dimValueText(d.value);
            }
        }
        for (const auto &h : catalog.headlines)
        {
            HeadlineValue v;
            if (g.headline(h, v)) actual[prefix + "headline/" + h.id] = address(v.best);
        }
    }
    bool ok = actual.size() == expected.obj.size();
    for (const auto &kv : actual)
        if (!expected.has(kv.first) || expected.str(kv.first) != kv.second)
        {
            std::cerr << kv.first << " got [" << kv.second << "] expected ["
                      << expected.str(kv.first, "missing") << "]\n";
            ok = false;
        }
    for (const auto &kv : expected.obj)
        if (!actual.count(kv.first)) std::cerr << "Missing " << kv.first << '\n';
    return ok ? 0 : 1;
}
