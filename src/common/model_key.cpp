#include <common/model_key.h>

#include <common/hardware_names.h>
#include <common/text.h>

#include <set>

// docs/format-v4.md, Model keys, step for step.  The app's
// (app/lib/src/model/model_key.dart) is the other half of a pair: a rule
// changed here is changed there in the same commit.

namespace xpupeak {

namespace {

// A field's text: runs of ASCII whitespace and `|` one space, none at either
// end, A-Z in lower case.
std::string fieldText(const std::string &s)
{
    std::string out;
    bool gap = false;
    for (char c : s)
    {
        if (c == '|' || c == ' ' || (c >= '\t' && c <= '\r'))
        {
            gap = !out.empty();
            continue;
        }
        if (gap) out += ' ';
        gap = false;
        out += c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    }
    return out;
}

// "|key=value", or nothing for an empty value: an absent part is left out.
std::string field(const char *key, const std::string &value)
{
    const std::string text = fieldText(value);
    return text.empty() ? "" : std::string("|") + key + "=" + text;
}

std::string systemFields(const SystemInfo &s)
{
    const std::string product = !fieldText(s.model).empty() ? field("model", s.model)
                                                            : field("board", s.board);
    return product.empty() ? "" : field("maker", s.manufacturer) + product;
}

bool namesHardware(const std::string &name)
{
    return !fieldText(name).empty() && nameWorth(trimmed(name)) == NameWorth::Api;
}

const char *const kHostPackage = "pkg0";

// What names the host package: its SoC, a phone's model where the OS names
// no SoC, or nothing.
std::string socFields(const RunDocument &doc)
{
    const SystemInfo &s = doc.meta.system;
    const PackageInfo *host = nullptr;
    for (const PackageInfo &p : doc.packages)
        if (fieldText(p.id) == kHostPackage)
        {
            host = &p;
            break;
        }
    const std::string vendor = host ? field("vendor", host->vendor) : "";
    if (!fieldText(s.socModel).empty()) return vendor + field("soc", s.socModel);
    const std::string arch = fieldText(s.arch);
    if (host && fieldText(host->kind) == "soc" && arch != "x86_64" && arch != "x86" &&
        !fieldText(s.soc).empty())
        return vendor + field("soc", s.soc);
    if (s.os.name == "Android" || s.os.name == "iOS") return systemFields(s);
    return "";
}

// An x86 host CPU, by which its package's other processors are known.
std::string x86HostFields(const RunDocument &doc)
{
    const std::string arch = fieldText(doc.meta.system.arch);
    if (arch != "x86_64" && arch != "x86") return "";
    for (const ProcessorInfo &p : doc.processors)
        if (fieldText(p.kind) == "cpu" && fieldText(p.package) == kHostPackage)
            return namesHardware(p.name) ? field("vendor", p.vendor) + field("cpu", p.name) : "";
    return "";
}

// A PCI id as a key writes it, or empty for what is none: a vendor's id in
// another scheme (ACPI's 4d4f4351, Khronos's 10005) is wider than PCI's.
std::string pciId(const std::string &hex)
{
    std::string id = fieldText(hex);
    id.erase(0, id.find_first_not_of('0'));
    if (id.empty() || id.size() > 4 || id.find_first_not_of("0123456789abcdef") != std::string::npos)
        return "";
    return id;
}

// A PCI revision the same way, where 0 is a revision like any other: "c8",
// "0", or empty for what is none.
std::string pciRevision(const std::string &hex)
{
    std::string id = fieldText(hex);
    if (id.empty()) return "";
    id.erase(0, id.find_first_not_of('0'));
    if (id.empty()) return "0";
    return id.size() <= 2 && id.find_first_not_of("0123456789abcdef") == std::string::npos ? id : "";
}

// "41:d0b": a MIDR's implementer and part, without its variant and revision,
// which are steppings.
std::string midrPart(const std::string &hex)
{
    const std::string m = fieldText(hex);
    return m.size() == 8 ? m.substr(0, 2) + ":" + m.substr(4, 3) : "";
}

std::string clusterCores(const CpuFacts &c)
{
    std::string out;
    for (const CpuCluster &k : c.clusters)
        out += (out.empty() ? "" : "+") + std::to_string(k.cores);
    return out;
}

// A CPU by itself: an x86 one, an ARM server's.
std::string ownCpuKey(const std::string &vendor, const std::string &name, const CpuFacts &c)
{
    std::string ids;
    if (c.cpuidFamily >= 0 && c.cpuidModel >= 0)
        ids = field("cpuid", std::to_string(c.cpuidFamily) + ":" + std::to_string(c.cpuidModel));
    else
    {
        std::set<std::string> parts;
        for (const CpuCluster &k : c.clusters)
            if (const std::string part = midrPart(k.midr); !part.empty()) parts.insert(part);
        std::string all;
        for (const std::string &part : parts) all += (all.empty() ? "" : "+") + part;
        ids = field("midr", all);
    }
    const bool named = namesHardware(name);
    if (!named && ids.empty()) return "";
    return "cpu" + field("vendor", vendor) + (named ? field("name", name) : "") +
           (c.cores ? field("cores", std::to_string(c.cores)) : "") + ids;
}

// Any other processor by itself: a card.
std::string ownKey(const std::string &kind, const std::string &vendor, const std::string &name,
                   const HardwareFacts &f)
{
    const std::string vid = pciId(f.vendorId), did = pciId(f.deviceId);
    const std::string named = namesHardware(name) ? field("name", name) : "";
    if ((f.idScheme.empty() || f.idScheme == "pci") && !vid.empty() && !did.empty())
    {
        // One AMD device id covers the cards cut from one chip: 1002:744c is
        // the RX 7900 XTX, XT and GRE, which their revisions tell apart.
        const std::string rev = field("rev", pciRevision(f.revisionId));
        return kind + field("pci", vid + ":" + did) +
               (vid != "1002" ? "" : !rev.empty() ? rev : named);
    }
    return named.empty() ? "" : kind + field("vendor", vendor) + named;
}

} // namespace

std::string systemModelKey(const SystemInfo &system)
{
    const std::string fields = systemFields(system);
    return fields.empty() ? "" : "system" + fields;
}

std::string packageModelKey(const RunDocument &doc, const PackageInfo &pkg)
{
    const bool host = fieldText(pkg.id) == kHostPackage;
    if (!host && fieldText(pkg.kind) != "discrete") return {};
    if (host)
    {
        const auto &s = doc.meta.system;
        const bool chip = s.socFrom == "property" || s.socFrom == "device_tree" ||
                          s.socFrom == "gpu_name" ||
                          (fieldText(pkg.vendor) == "apple" && fieldText(pkg.kind) == "soc");
        std::string soc = field("soc", s.socModel);
        if (soc.empty() && chip) soc = field("soc", s.soc);
        if (!soc.empty())
        {
            const auto vendor = field("vendor", pkg.vendor);
            return vendor.empty() ? "" : "package" + vendor + soc;
        }
    }
    const ProcessorInfo *one = nullptr;
    for (const auto &p : doc.processors)
        if (fieldText(p.package) == fieldText(pkg.id) && (!host || fieldText(p.kind) == "cpu"))
        {
            if (one) return {};
            one = &p;
        }
    if (!one) return {};
    if (!host)
    {
        const auto key = ownKey(fieldText(one->kind), one->vendor, one->name, one->facts);
        return key.empty() ? "" : "package|" + key;
    }
    const auto &c = one->facts.cpu;
    if (fieldText(one->vendor).empty() || !namesHardware(one->name)) return {};
    // An ARM fallback such as "4x Cortex-A55 + 4x Cortex-A78" describes
    // the enabled cores. It cannot identify a package family.
    const auto name = fieldText(one->name);
    const auto end = name.find_first_not_of("0123456789");
    if (end != 0 && end != std::string::npos && name.compare(end, 2, "x ") == 0) return {};
    for (const auto &cluster : c.clusters)
        if (fieldText(cluster.microarch) == name) return {};
    std::string key = "package" + field("vendor", one->vendor) + field("cpu", one->name);
    if (c.cpuidFamily >= 0 && c.cpuidModel >= 0)
        key += field("cpuid", std::to_string(c.cpuidFamily) + ":" + std::to_string(c.cpuidModel));
    return key;
}

std::string modelKey(const RunDocument &doc, const ProcessorMeasures &g)
{
    const std::string kind = fieldText(g.kind());
    const ProcessorInfo *p = g.processor;
    if (!p && g.devices.empty()) return "";
    // A device linked to no processor is one of its own, with no vendor word.
    const HardwareFacts &f     = p ? p->facts : g.devices.front()->facts;
    const std::string   vendor = p ? p->vendor : "";
    if (p && fieldText(p->package) == kHostPackage)
    {
        const std::string soc   = socFields(doc);
        const bool        apple = startsWith(soc, "|vendor=apple|");
        // One SoC name covers parts binned to fewer cores: Apple's, and on
        // Linux NVIDIA's tegra234, of 6, 8 and 12.  A phone's parks cores.
        if (kind == "cpu" && !soc.empty())
            return "cpu" + soc +
                   (apple ? field("cores", clusterCores(f.cpu))
                    : doc.meta.system.os.name == "Linux" && f.cpu.cores
                        ? field("cores", std::to_string(f.cpu.cores))
                        : "");
        if (kind != "cpu")
        {
            const std::string host   = soc.empty() ? x86HostFields(doc) : soc;
            const bool        binned = apple || startsWith(soc, "|vendor=nvidia|");
            if (!host.empty())
                return kind + host +
                       (binned && kind == "gpu" && f.computeUnits
                            ? field("units", std::to_string(f.computeUnits))
                            : "");
        }
    }
    return kind == "cpu" ? ownCpuKey(vendor, g.name(), f.cpu) : ownKey(kind, vendor, g.name(), f);
}

} // namespace xpupeak
