// The linker (include/common/hardware_link.h): a run's devices merged into
// processors and packages, the facts it reads a vendor from, and processor
// ids.  The identifiers it links by are in hardware_link_identity.cpp.

#include <common/hardware_link.h>
#include <common/diagnostics.h> // XPUPEAK_VLOG
#include <common/hardware_names.h>  // nameWorth, hardwareName
#include <common/host_cpu.h>    // probeHostCpu
#include <common/host_gpus.h>   // probeHostGpus
#include <common/host_info.h>   // systemIsSoc, deviceTreeSoc
#include <common/options.h>     // backendFromName, backendInfo
#include <common/text.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <map>
#include <set>
#include <utility>

#include "hardware_link_internal.h"

namespace xpupeak {

// ── The linker ─────────────────────────────────────────────────────────────

namespace {

// Strong evidence in the order a device's `link` names it when it shares
// more than one kind: a UUID first, as the most specific.
const char *const kStrong[]    = {"uuid", "luid", "pci_bus", "registry"};
// The kinds every API writes in one scheme, so two different values say two
// different devices.  A UUID only ever adds a link: its schemes differ from
// one vendor's API to another's, so two different UUIDs say nothing.
const char *const kUniversal[] = {"luid", "pci_bus", "registry"};

const char *kindWords(const std::string &kind)
{
    if (kind == "luid")    return "LUIDs";
    if (kind == "pci_bus") return "PCI bus addresses";
    if (kind == "registry") return "registry IDs";
    return "UUIDs";
}

bool pciIdOf(const std::string &hex, std::uint32_t &out)
{
    if (hex.empty() || hex.size() > 8) return false;
    for (char c : hex)
        if (hexDigit(c) < 0) return false;
    out = static_cast<std::uint32_t>(std::strtoul(hex.c_str(), nullptr, 16));
    return true;
}

// The vendor an id names, and whether that is only who wrote the driver:
// Khronos's ids for Mesa and PoCL, which they answer for hardware that has no
// PCI vendor.
bool idVendor(const HardwareFacts &f, Vendor &out, bool &driver)
{
    std::uint32_t id = 0;
    driver = false;
    if (!pciIdOf(f.vendorId, id) || !vendorFromPciId(id, out)) return false;
    driver = out == Vendor::Mesa || out == Vendor::Pocl;
    return true;
}

} // namespace

bool qualifyPciPair(HardwareFacts &facts)
{
    std::uint32_t vendor = 0, device = 0;
    if ((!facts.idScheme.empty() && facts.idScheme != "pci") ||
        !pciIdOf(facts.vendorId, vendor) || !pciIdOf(facts.deviceId, device) ||
        !vendor || vendor >= 0xffff || !device || device >= 0xffff)
        return false;
    facts.idScheme = "pci";
    return true;
}

bool vendorOf(const HardwareFacts &f, Vendor &out)
{
    Vendor byId, byName;
    bool driver = false;
    const bool known = idVendor(f, byId, driver);
    if (known && !driver)
        out = byId;
    else if (vendorFromName(f.vendorName, byName))
        out = byName;
    else if (known)
        out = byId;
    else
        return false;
    return true;
}

void makerFromName(HardwareFacts &facts, const std::string &deviceName)
{
    Vendor v;
    bool driver = false;
    if (!idVendor(facts, v, driver) || !driver) return;
    if (vendorFromName(deviceName, v) && v != Vendor::Mesa && v != Vendor::Pocl)
        facts.vendorName = deviceName.substr(0, deviceName.find(' '));
}

std::string computeUnitName(const HardwareFacts &facts, DeviceType type)
{
    if (type == DeviceType::Cpu) return "thread";
    Vendor v;
    if (type != DeviceType::Gpu || !vendorOf(facts, v)) return "";
    switch (v)
    {
    case Vendor::Nvidia: return "SM";
    case Vendor::Amd:    return "CU";
    case Vendor::Intel:  return "EU";
    case Vendor::Apple:
    case Vendor::Arm:    return "core";
    default:             return "";
    }
}

namespace {

ProcessorKind kindOf(DeviceType t)
{
    switch (t)
    {
    case DeviceType::Cpu: return ProcessorKind::Cpu;
    case DeviceType::Gpu: return ProcessorKind::Gpu;
    case DeviceType::Npu: return ProcessorKind::Npu;
    default:              return ProcessorKind::Accelerator;
    }
}

int backendOrder(const std::string &name)
{
    Backend b;
    return backendFromName(name, b) ? static_cast<int>(b) : static_cast<int>(Backend::COUNT);
}

// As --list-devices prints it and --devices takes it: "vulkan:0".
std::string tokenOf(const LinkDevice &d)
{
    Backend b;
    const std::string flag = backendFromName(d.backend, b) ? std::string(backendInfo(b).flag)
                                                           : lower(d.backend);
    return d.deviceIndex >= 0 ? flag + ":" + std::to_string(d.deviceIndex) : flag;
}

struct Node
{
    const LinkDevice *d = nullptr;
    size_t        input = 0;     // index into the caller's devices
    int           os = -1;       // the OS's own view: its place in the OS's list, and no device
    ProcessorKind kind = ProcessorKind::Accelerator;
    bool          host = false;
    std::string   soc;           // "npu" | "gpu" | "accelerator" | ""
    bool          vendorKnown = false;
    Vendor        vendor = Vendor::COUNT;
    std::string   link;          // decided so far
};

// One set of devices: what the rules ask of it.
struct Group
{
    std::vector<size_t> members;           // node positions, in run order
    ProcessorKind kind = ProcessorKind::Accelerator;
    bool          host = false;
    bool          soc = false;             // holds a device on the SoC by evidence
    bool          socGpuOnly = true;       // every member is an SoC GPU delegate
    bool          vendorKnown = false;
    Vendor        vendor = Vendor::COUNT;
    // With a known vendor: the model ids its views report, by the vendor id
    // they report them under.  One GPU can carry two numbering schemes --
    // Windows gives an Adreno DXGI's 4d4f4351:37314430 beside Vulkan's
    // 5143:<its own id> -- so ids are compared only under one vendor id.
    std::map<std::string, std::set<std::string>> deviceIds;
    int           integrated = -1;
    std::map<std::string, std::set<std::string>> universal;
    std::map<std::string, int> backends;   // devices per backend, per provider and API under it
    int           os = -1;                 // its place in the OS's list; -1 for a GPU not there
};

// What the OS's list counts as beside the backends: it lists a GPU once, so
// two of its entries are two GPUs.
const char kOsList[] = "the OS";

// A node as a --verbose line names it: a device's token, and a GPU of the
// OS's by its model's ids or its name, neither of which is an identifier.
std::string nodeText(const Node &n)
{
    if (n.os < 0) return tokenOf(*n.d);
    const HardwareFacts &f = n.d->facts;
    return std::string(kOsList) + "'s " +
           (!f.deviceId.empty() ? f.vendorId + ":" + f.deviceId
            : n.d->name.empty() ? std::string("GPU") : n.d->name);
}

class Linker
{
public:
    Linker(const std::vector<LinkDevice> &devices, const LinkHost &host, const std::string &socName)
        : in(devices), machine(host), soc(socName)
    {
        std::vector<size_t> order(devices.size());
        for (size_t i = 0; i < order.size(); i++) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const int oa = backendOrder(devices[a].backend), ob = backendOrder(devices[b].backend);
            if (oa != ob) return oa < ob;
            return devices[a].deviceIndex < devices[b].deviceIndex;
        });
        for (size_t i : order)
        {
            Node n;
            n.d     = &devices[i];
            n.input = i;
            n.kind  = kindOf(devices[i].type);
            n.host  = devices[i].evidence.host || devices[i].type == DeviceType::Cpu;
            n.soc   = n.host ? std::string() : devices[i].evidence.soc;
            n.vendorKnown = vendorOf(devices[i].facts, n.vendor);
            nodes.push_back(n);
        }
        // After every device, so that a device's word on its GPU comes first.
        for (const LinkGpu &g : host.gpus)
        {
            LinkDevice d;
            d.backend  = kOsList;
            d.name     = g.name;
            d.type     = DeviceType::Gpu;
            d.evidence = g.evidence;
            d.facts    = g.facts;
            osGpus.push_back(std::move(d));
        }
        for (size_t i = 0; i < osGpus.size(); i++)
        {
            Node n;
            n.d    = &osGpus[i];
            n.os   = static_cast<int>(i);
            n.kind = ProcessorKind::Gpu;
            n.vendorKnown = vendorOf(osGpus[i].facts, n.vendor);
            nodes.push_back(n);
        }
        parent.resize(nodes.size());
        for (size_t i = 0; i < parent.size(); i++) parent[i] = i;
    }

    HardwareLink run();

private:
    const std::vector<LinkDevice> &in;
    LinkHost     machine;
    std::string  soc;
    std::vector<LinkDevice> osGpus; // the OS's list, as views of no backend
    std::vector<Node>   nodes;      // run order, then the OS's list
    std::set<size_t> ambiguous;  // SoC delegates with multiple possible adapters
    std::vector<size_t> parent;
    std::vector<std::string> notes; // the --verbose lines for pairs left apart

    size_t find(size_t x)
    {
        while (parent[x] != x) x = parent[x] = parent[parent[x]];
        return x;
    }
    // The set's root is its first device in run order.
    void unite(size_t a, size_t b)
    {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (b < a) std::swap(a, b);
        parent[b] = a;
    }

    std::map<size_t, Group> groups();
    static bool distinct(const Group &a, const Group &b, std::string &why);
    void markUnlinked(const Group &g, const char *link);
    std::string tokens(const Group &g) const
    {
        std::string s;
        for (size_t m : g.members) s += (s.empty() ? "" : ", ") + nodeText(nodes[m]);
        return s;
    }

    void ruleHost();
    void ruleStrong();
    void joinSocPeers(const std::set<size_t> &roots);
    void ruleSocNpu();
    void ruleSole();
    void ruleSocGpu();
    void ruleWildcard();
    std::set<size_t> unplaced();
};

std::map<size_t, Group> Linker::groups()
{
    std::map<size_t, Group> out;
    for (size_t i = 0; i < nodes.size(); i++)
    {
        const Node &n = nodes[i];
        Group &g = out[find(i)];
        if (g.members.empty())
            g.kind = n.kind;
        else if (n.kind == ProcessorKind::Gpu || (n.kind == ProcessorKind::Npu && g.kind != ProcessorKind::Gpu))
            g.kind = n.kind;      // a typed view outranks an untyped one
        g.members.push_back(i);
        g.host = g.host || n.host;
        if (g.os < 0) g.os = n.os;
        g.soc  = g.soc || !n.soc.empty();
        g.socGpuOnly = g.socGpuOnly && n.soc == "gpu";
        if (n.vendorKnown && !g.vendorKnown)
        {
            g.vendorKnown = true;
            g.vendor      = n.vendor;
        }
        if (g.integrated < 0) g.integrated = n.d->facts.integrated;
        if (n.vendorKnown && !n.d->facts.deviceId.empty() && !n.d->facts.vendorId.empty())
            g.deviceIds[n.d->facts.idScheme + "|" + n.d->facts.vendorId].insert(n.d->facts.deviceId);
        for (const char *k : kUniversal)
        {
            auto t = n.d->evidence.tokens.find(k);
            if (t != n.d->evidence.tokens.end()) g.universal[k].insert(t->second);
        }
        // A backend listing a GPU once per API under it (WebGPU over D3D12
        // and Vulkan, oneAPI over Level Zero and OpenCL) shows one GPU, not
        // two: what it lists is counted per API.  So it is per provider: two
        // of ONNX Runtime's often reach one GPU or NPU.
        const SoftwareInfo &sw = n.d->software;
        g.backends[n.d->backend + (sw.provider.empty() ? "" : " through " + sw.provider) +
                   (sw.nativeApi.empty() ? "" : " over " + sw.nativeApi)]++;
    }
    return out;
}

bool Linker::distinct(const Group &a, const Group &b, std::string &why)
{
    if (a.vendorKnown && b.vendorKnown && a.vendor != b.vendor)
    {
        why = "their vendors differ";
        return true;
    }
    for (const auto &ia : a.deviceIds)
    {
        auto ib = b.deviceIds.find(ia.first);
        if (ib == b.deviceIds.end()) continue;
        bool shared = false;
        for (const std::string &id : ia.second) shared = shared || ib->second.count(id);
        if (!shared)
        {
            why = "their device ids differ";
            return true;
        }
    }
    if (a.integrated >= 0 && b.integrated >= 0 && a.integrated != b.integrated)
    {
        why = "one is integrated and the other is not";
        return true;
    }
    for (const char *k : kUniversal)
    {
        auto ta = a.universal.find(k), tb = b.universal.find(k);
        if (ta == a.universal.end() || tb == b.universal.end()) continue;
        bool shared = false;
        for (const std::string &t : ta->second) shared = shared || tb->second.count(t);
        if (!shared)
        {
            why = std::string("their ") + kindWords(k) + " differ";
            return true;
        }
    }
    for (const auto &kv : a.backends)
        if (b.backends.count(kv.first))
        {
            why = kv.first + " lists both";
            return true;
        }
    return false;
}

void Linker::markUnlinked(const Group &g, const char *link)
{
    for (size_t m : g.members)
        if (nodes[m].link.empty()) nodes[m].link = link;
}

// Host: every device that executes on the CPU is the host CPU.
void Linker::ruleHost()
{
    size_t first = nodes.size();
    for (size_t i = 0; i < nodes.size(); i++)
        if (nodes[i].host)
        {
            nodes[i].link = toString(LinkEvidence::Host);
            if (first == nodes.size())
                first = i;
            else
                unite(first, i);
        }
}

// Strong: an equal token of one kind merges.  A device's `link` names the
// first kind it shares with another device of its set, or with the OS's
// listing of it.
void Linker::ruleStrong()
{
    for (const char *k : kStrong)
    {
        std::map<std::string, size_t> seen;
        for (size_t i = 0; i < nodes.size(); i++)
        {
            if (nodes[i].host) continue;
            auto t = nodes[i].d->evidence.tokens.find(k);
            if (t == nodes[i].d->evidence.tokens.end()) continue;
            auto it = seen.find(t->second);
            if (it == seen.end())
                seen.emplace(t->second, i);
            else
                unite(it->second, i);
        }
    }
    for (size_t i = 0; i < nodes.size(); i++)
    {
        if (nodes[i].host) continue;
        for (const char *k : kStrong)
        {
            auto t = nodes[i].d->evidence.tokens.find(k);
            if (t == nodes[i].d->evidence.tokens.end()) continue;
            bool shared = false;
            for (size_t j = 0; j < nodes.size() && !shared; j++)
            {
                if (j == i || nodes[j].host || find(j) != find(i)) continue;
                auto u = nodes[j].d->evidence.tokens.find(k);
                shared = u != nodes[j].d->evidence.tokens.end() && u->second == t->second;
            }
            if (shared)
            {
                nodes[i].link = k;
                break;
            }
        }
    }
}

// A weak view compatible with two distinguishable SoC units cannot
// select one by enumeration order. Keep its readings unassigned.
void Linker::joinSocPeers(const std::set<size_t> &roots)
{
    if (roots.size() < 2) return;
    const auto gs = groups();
    std::string why;
    std::set<size_t> distinctRoots;
    for (size_t a : roots)
        for (size_t b : roots)
            if (a < b && distinct(gs.at(a), gs.at(b), why))
            {
                distinctRoots.insert(a);
                distinctRoots.insert(b);
            }
    if (distinctRoots.empty())
    {
        for (size_t r : roots) unite(*roots.begin(), r);
        return;
    }
    for (size_t r : roots)
        if (!distinctRoots.count(r) && gs.at(r).universal.empty())
        {
            ambiguous.insert(r);
            notes.push_back(tokens(gs.at(r)) + " could be on several SoC processors");
        }
}

void Linker::ruleSocNpu()
{
    std::set<size_t> roots;
    for (size_t i = 0; i < nodes.size(); i++)
    {
        if (nodes[i].soc == "accelerator" && nodes[i].link.empty())
            nodes[i].link = toString(LinkEvidence::Soc);
        if (nodes[i].soc != "npu") continue;
        if (nodes[i].link.empty()) nodes[i].link = toString(LinkEvidence::Soc);
        roots.insert(find(i));
    }
    joinSocPeers(roots);
}

// Sole: the views of one vendor's one GPU (NPU, accelerator) merge, when the
// run shows there is only one: neither a backend nor the OS lists two, and
// nothing says two of them are different devices.
void Linker::ruleSole()
{
    const ProcessorKind kinds[] = {ProcessorKind::Gpu, ProcessorKind::Npu, ProcessorKind::Accelerator};
    for (ProcessorKind kind : kinds)
    {
        std::map<size_t, Group> gs = groups();
        std::map<Vendor, std::vector<size_t>> byVendor;   // roots
        for (const auto &kv : gs)
            if (!kv.second.host && kv.second.kind == kind && kv.second.vendorKnown &&
                !kv.second.socGpuOnly && !ambiguous.count(kv.first))
                byVendor[kv.second.vendor].push_back(kv.first);
        for (const auto &bv : byVendor)
        {
            const std::vector<size_t> &roots = bv.second;
            if (roots.size() < 2) continue;
            // How many of these sets each backend is in: two of its devices
            // the strong rules already joined (ONNX's DirectML and TensorRT
            // providers on one GPU, by LUID) are one GPU, not two.
            std::map<std::string, int> perBackend;
            for (size_t r : roots)
                for (const auto &b : gs[r].backends) perBackend[b.first]++;
            std::string why;
            for (const auto &b : perBackend)
                if (b.second > 1)
                    why = b.first + " lists " + std::to_string(b.second) + " " +
                          toString(bv.first) + " " + toString(kind) + "s";
            for (size_t a = 0; a < roots.size() && why.empty(); a++)
                for (size_t b = a + 1; b < roots.size() && why.empty(); b++)
                {
                    std::string w;
                    if (distinct(gs[roots[a]], gs[roots[b]], w))
                        why = tokens(gs[roots[a]]) + " and " + tokens(gs[roots[b]]) + ": " + w;
                }
            if (!why.empty())
            {
                // Said for the sets nothing universal identifies: the ones a
                // better rule might have joined to another.
                for (size_t r : roots)
                    if (gs[r].universal.empty() && nodes[r].os < 0)
                        notes.push_back(tokens(gs[r]) + " not linked by vendor: " + why);
                continue;
            }
            for (size_t r : roots)
            {
                markUnlinked(gs[r], toString(LinkEvidence::Sole));
                unite(roots.front(), r);
            }
        }
    }
}

// SoC: an Android GPU delegate, or the GPU Qualcomm's QNN runs on, is the
// SoC's GPU -- the one integrated GPU another backend sees, or else a
// processor of its own on the SoC.
void Linker::ruleSocGpu()
{
    for (auto &n : nodes)
        if (n.soc == "gpu" && n.link.empty()) n.link = toString(LinkEvidence::Soc);

    std::map<size_t, Group> gs = groups();
    std::vector<size_t> candidates;
    for (const auto &kv : gs)
        if (!kv.second.host && kv.second.kind == ProcessorKind::Gpu && !kv.second.socGpuOnly &&
            kv.second.integrated == 1)
            candidates.push_back(kv.first);
    // Resolve every delegate against the same snapshot. Two conflicting
    // views cannot both claim the sole adapter just because one arrived first.
    std::map<size_t, std::set<size_t>> claims;
    std::set<size_t> peers;
    std::string why;
    for (const auto &kv : gs)
    {
        const auto &view = kv.second;
        if (!view.socGpuOnly) continue;
        std::vector<size_t> compatible;
        for (size_t r : candidates)
            if (!distinct(view, gs.at(r), why)) compatible.push_back(r);
        if (compatible.size() > 1)
        {
            ambiguous.insert(kv.first);
            notes.push_back(tokens(view) + " could be on several integrated GPUs");
        }
        else if (compatible.size() == 1)
            claims[compatible.front()].insert(kv.first);
        else
            peers.insert(kv.first);
    }
    for (const auto &claim : claims)
    {
        const auto &roots = claim.second;
        for (size_t a : roots)
            for (size_t b : roots)
                if (a < b && distinct(gs.at(a), gs.at(b), why))
                {
                    ambiguous.insert(a);
                    ambiguous.insert(b);
                }
        for (size_t r : roots)
            if (!ambiguous.count(r))
            {
                markUnlinked(gs.at(claim.first), toString(LinkEvidence::Soc));
                unite(claim.first, r);
            }
    }
    joinSocPeers(peers);
}

// Sole, for a GPU nothing identifies and whose vendor is unknown -- the
// platform's default GPU (LiteRT's WebGPU and Metal accelerators), a runtime
// that names no adapter: it joins the one GPU the run and the OS show, and
// never one of several.
void Linker::ruleWildcard()
{
    std::map<size_t, Group> gs = groups();
    std::vector<size_t> wild, candidates;
    for (const auto &kv : gs)
    {
        const Group &g = kv.second;
        if (g.host || g.kind != ProcessorKind::Gpu || ambiguous.count(kv.first)) continue;
        const bool isWild = !g.vendorKnown && g.universal.empty() && !g.soc;
        (isWild ? wild : candidates).push_back(kv.first);
    }
    if (wild.empty()) return;

    std::map<std::string, int> gpusPerBackend;
    for (const auto &kv : gs)
        if (!kv.second.host && kv.second.kind == ProcessorKind::Gpu && !ambiguous.count(kv.first))
            for (const auto &b : kv.second.backends) gpusPerBackend[b.first]++;
    std::string why;
    for (const auto &b : gpusPerBackend)
        if (b.second > 1) why = b.first + " lists " + std::to_string(b.second) + " GPUs";
    if (why.empty() && candidates.size() != 1)
        why = candidates.empty() ? "nothing identifies a GPU here"
                                 : std::to_string(candidates.size()) + " GPUs are in this run";
    for (size_t w : wild)
    {
        std::string reason = why;
        if (reason.empty() && distinct(gs[w], gs[candidates.front()], reason))
            reason = "it and " + tokens(gs[candidates.front()]) + " differ: " + reason;
        if (!reason.empty())
        {
            notes.push_back(tokens(gs[w]) + " not linked: its GPU is not named (" + reason + ")");
            continue;
        }
        markUnlinked(gs[w], toString(LinkEvidence::Sole));
        markUnlinked(gs[candidates.front()], toString(LinkEvidence::Sole));
        unite(candidates.front(), w);
    }
}

// The GPUs' devices no rule placed that are not known to be on a GPU of their
// own: nothing universal identifies them, and nothing says they are not one of
// the GPUs that is better identified -- by a LUID, a bus address, a registry ID
// or the OS's list before a vendor alone, and that before nothing.  Which one
// is not known, and a processor of their own would be a GPU the machine does
// not have.  Their roots.
std::set<size_t> Linker::unplaced()
{
    std::set<size_t> out;
    const std::map<size_t, Group> gs = groups();
    for (size_t i : ambiguous) out.insert(find(i));
    auto known = [](const Group &g) {
        return g.os >= 0 || !g.universal.empty() ? 2 : g.vendorKnown ? 1 : 0;
    };
    for (const auto &a : gs)
    {
        const Group &g = a.second;
        if (g.host || g.soc || g.kind != ProcessorKind::Gpu) continue;
        std::string could, why;
        for (const auto &b : gs)
            if (!b.second.host && !ambiguous.count(b.first) && b.second.kind == ProcessorKind::Gpu &&
                known(b.second) > known(g) &&
                !distinct(g, b.second, why))
                could += (could.empty() ? "" : "; ") + tokens(b.second);
        if (could.empty()) continue;
        out.insert(a.first);
        notes.push_back(tokens(g) + " is on no processor: it could be any of " + could);
    }
    return out;
}

int kindRank(ProcessorKind k)
{
    switch (k)
    {
    case ProcessorKind::Cpu: return 0;
    case ProcessorKind::Gpu: return 1;
    case ProcessorKind::Npu: return 2;
    default:                 return 3;
    }
}

// Facts merged from the views of one processor, most native first (run
// order is the registry's): each field from the first view that gives it,
// the vendor and device ids together from the first view whose vendor id is
// a known one with the revision of the first that has those two, and a count
// together with what it counts.  The OS's own view comes last, so it only
// fills what no API gave.
HardwareFacts mergedFacts(const std::vector<const LinkDevice *> &views)
{
    HardwareFacts m;
    const LinkDevice *ids = nullptr;
    for (int pass = 0; pass < 3 && !ids; pass++)
        for (const LinkDevice *d : views)
        {
            Vendor v;
            bool driver = false;
            const bool known = idVendor(d->facts, v, driver) && !driver;
            if ((pass == 0 && known && !d->facts.deviceId.empty()) || (pass == 1 && known) ||
                (pass == 2 && !d->facts.vendorId.empty()))
            {
                ids = d;
                break;
            }
        }
    if (ids)
    {
        m.vendorId = ids->facts.vendorId;
        m.deviceId = ids->facts.deviceId;
        m.idScheme = ids->facts.idScheme;
    }
    for (const LinkDevice *d : views)
    {
        const HardwareFacts &f = d->facts;
        if (!m.deviceId.empty() && f.vendorId == m.vendorId && f.deviceId == m.deviceId &&
            (m.idScheme.empty() || m.idScheme == f.idScheme))
        {
            if (m.idScheme.empty()) m.idScheme = f.idScheme;
            if (m.idScheme == "pci")
            {
                if (m.revisionId.empty()) m.revisionId = f.revisionId;
                if (m.subsystemVendorId.empty() && !f.subsystemVendorId.empty() &&
                    !f.subsystemDeviceId.empty())
                {
                    m.subsystemVendorId = f.subsystemVendorId;
                    m.subsystemDeviceId = f.subsystemDeviceId;
                }
            }
        }
        if (m.vendorName.empty()) m.vendorName = f.vendorName;
        if (m.arch.empty()) m.arch = f.arch;
        if (!m.computeUnits && f.computeUnits)
        {
            m.computeUnits = f.computeUnits;
            m.computeUnit  = f.computeUnit;
        }
        if (!m.clockMhz) m.clockMhz = f.clockMhz;
        if (!m.memoryBytes && f.memoryBytes)
        {
            m.memoryBytes = f.memoryBytes;
            m.memoryBytesFrom = f.memoryBytesFrom;
        }
        if (m.memoryKind.empty()) m.memoryKind = f.memoryKind;
        if (!m.dedicatedMemoryBytes) m.dedicatedMemoryBytes = f.dedicatedMemoryBytes;
        if (m.memoryType.empty()) m.memoryType = f.memoryType;
        if (!m.memoryBusWidthBits) m.memoryBusWidthBits = f.memoryBusWidthBits;
        if (!m.powerLimitW) m.powerLimitW = f.powerLimitW;
        if (m.integrated < 0) m.integrated = f.integrated;
    }
    return m;
}

// What one processor's views call it: of the names worth most -- an API's
// before an NPU's unit name, and that before a kind's plain word -- each less
// the codename a Mesa driver appends, the one most views give, and of those
// the first in run order.  The OS's own name for it has no vote, and stands
// only where no API has one.  A view that says no driver (LiteRT's, over its own
// WebGPU) has a Mesa driver's name where one of the others has the same.
std::string viewsName(const std::vector<const LinkDevice *> &views, const std::string &osName,
                      ProcessorInfo &info)
{
    std::map<std::string, std::string> plain;   // a Mesa driver's name -> the hardware's
    for (const LinkDevice *d : views)
    {
        const std::string name = hardwareName(d->name, d->software);
        if (name != d->name) plain[d->name] = name;
    }
    std::vector<std::pair<std::string, int>> names;   // in run order
    NameWorth worth = NameWorth::Kind;
    for (const LinkDevice *d : views)
    {
        const NameWorth w = nameWorth(d->name);
        if (w < worth) continue;
        if (w > worth) names.clear();
        worth = w;
        const auto mesa = plain.find(d->name);
        const std::string &name = mesa == plain.end() ? d->name : mesa->second;
        auto it = std::find_if(names.begin(), names.end(),
                               [&](const std::pair<std::string, int> &n) { return n.first == name; });
        if (it == names.end())
            names.emplace_back(name, 1);
        else
            it->second++;
    }
    auto best = std::max_element(names.begin(), names.end(),
                                 [](const std::pair<std::string, int> &a,
                                    const std::pair<std::string, int> &b) { return a.second < b.second; });
    if (worth < NameWorth::Api && !osName.empty())
    {
        info.nameFrom = "os";
        return osName;
    }
    if (best == names.end() || best->first.empty()) return {};
    info.nameFrom = worth == NameWorth::Api ? "backend" :
                    worth == NameWorth::Unit ? "unit" : "placeholder";
    if (worth == NameWorth::Api)
        for (const auto *d : views)
            if ((plain.count(d->name) ? plain.at(d->name) : d->name) == best->first)
            {
                info.nameBackend = d->backend;
                break;
            }
    return best->first;
}

// A CPU's vendor: CPUID's vendor string, an ARM MIDR's implementer, else the
// first word of what it is called.
bool cpuVendor(const HardwareFacts &f, const std::string &name, Vendor &out)
{
    if (!f.cpu.cpuidVendor.empty() && vendorFromCpuid(f.cpu.cpuidVendor, out)) return true;
    for (const CpuCluster &c : f.cpu.clusters)
    {
        std::uint32_t midr = 0;
        if (pciIdOf(withoutHexPrefix(c.midr), midr) &&
            vendorFromMidrImplementer((midr >> 24) & 0xffu, out))
            return true;
    }
    return vendorFromName(f.vendorName, out) || vendorFromName(name, out);
}

HardwareLink Linker::run()
{
    ruleHost();
    ruleStrong();
    ruleSocNpu();
    ruleSole();
    ruleSocGpu();
    ruleWildcard();
    const std::set<size_t> nowhere = unplaced();
    for (Node &n : nodes)
        if (n.link.empty()) n.link = toString(LinkEvidence::Own);

    // One processor per set, the host CPU's whether or not a device is in it,
    // and a GPU's that only the OS lists; none for a set that could be another.
    struct Proc
    {
        Group group;
        bool  inHost = false;
        size_t first = 0;      // run position of its first device
        ProcessorInfo info;
    };
    std::vector<Proc> procs;
    bool haveHost = false;
    for (auto &kv : groups())
    {
        if (nowhere.count(kv.first)) continue;
        Proc p;
        p.group = kv.second;
        p.first = kv.first + 1;          // the host CPU without devices sorts first
        if (p.group.host)
        {
            p.group.kind = ProcessorKind::Cpu;
            haveHost = true;
        }
        p.inHost = p.group.host || p.group.soc || p.group.integrated == 1;
        procs.push_back(std::move(p));
    }
    if (!haveHost)
    {
        Proc p;
        p.group.kind = ProcessorKind::Cpu;
        p.group.host = true;
        p.inHost = true;
        p.first = 0;
        procs.push_back(std::move(p));
    }
    std::stable_sort(procs.begin(), procs.end(), [](const Proc &a, const Proc &b) {
        if (a.inHost != b.inHost) return a.inHost;
        if (kindRank(a.group.kind) != kindRank(b.group.kind))
            return kindRank(a.group.kind) < kindRank(b.group.kind);
        // The OS's list in its order, then what it does not list in run order:
        // a run of fewer devices then numbers the machine's GPUs alike.
        if ((a.group.os >= 0) != (b.group.os >= 0)) return a.group.os >= 0;
        if (a.group.os != b.group.os) return a.group.os < b.group.os;
        return a.first < b.first;
    });

    HardwareLink out;
    out.processorOf.assign(in.size(), std::string());
    out.linkOf.assign(in.size(), std::string());

    PackageInfo hostPkg;
    hostPkg.id   = "pkg0";
    hostPkg.kind = toString(machine.soc ? PackageKind::Soc : PackageKind::Cpu);
    out.packages.push_back(hostPkg);

    std::map<ProcessorKind, unsigned> counts;
    for (Proc &p : procs)
    {
        ProcessorInfo &info = p.info;
        info.kind = toString(p.group.kind);
        info.id   = processorIdFor(p.group.kind, counts[p.group.kind]++);
        std::vector<const LinkDevice *> views;
        for (size_t m : p.group.members) views.push_back(nodes[m].d);
        const LinkGpu *os = p.group.os >= 0 ? &machine.gpus[static_cast<size_t>(p.group.os)] : nullptr;

        if (p.group.host)
        {
            // The host's own, whatever ran on it: never a device's, whose
            // CPU driver reports its own vendor (Intel's OpenCL runtime on
            // an AMD CPU) and its own idea of a count.
            info.name             = machine.name;
            if (!info.name.empty()) info.nameFrom = "host_cpu";
            info.facts.cpu        = machine.cpu;
            info.facts.vendorName = machine.vendorName;
            Vendor v;
            if (cpuVendor(info.facts, info.name, v)) info.vendor = toString(v);
            info.vendorName = !info.facts.vendorName.empty() ? info.facts.vendorName
                                                             : info.facts.cpu.cpuidVendor;
        }
        else
        {
            info.facts = mergedFacts(views);
            // The names its devices give, the OS's view not among them.
            std::vector<const LinkDevice *> named;
            for (size_t m : p.group.members)
                if (nodes[m].os < 0) named.push_back(nodes[m].d);
            info.name = viewsName(named, os ? os->name : std::string(), info);
            if (os) info.evidence = os->evidence;
            Vendor v;
            if (vendorOf(info.facts, v)) info.vendor = toString(v);
            info.vendorName = info.facts.vendorName;
        }
        info.facts.vendorName.clear();   // the processor's own `vendor_name`

        if (p.inHost)
        {
            info.package = out.packages.front().id;
            if (!p.group.host) out.packages.front().kind = toString(PackageKind::Soc);
        }
        else
        {
            PackageInfo pkg;
            pkg.id     = "pkg" + std::to_string(out.packages.size());
            pkg.kind   = p.group.integrated == 0 ? toString(PackageKind::Discrete) : "";
            pkg.vendor = info.vendor;
            pkg.name   = info.name;
            if (!pkg.name.empty()) pkg.nameFrom = "processor";
            if (!pkg.kind.empty()) pkg.kindFrom = "discrete";
            info.package = pkg.id;
            out.packages.push_back(pkg);
        }
        for (size_t m : p.group.members)
        {
            if (nodes[m].os >= 0)
            {
                const int in = nodes[m].d->facts.integrated;
                XPUPEAK_VLOG("hardware: %s%s -> %s%s\n", nodeText(nodes[m]).c_str(),
                             in < 0 ? "" : in ? " (integrated)" : " (discrete)", info.id.c_str(),
                             nodes[p.group.members.front()].os < 0 ? "" : ", which no device reached");
                continue;
            }
            out.processorOf[nodes[m].input] = info.id;
            out.linkOf[nodes[m].input]      = nodes[m].link;
        }
        out.processors.push_back(info);
    }

    // The host package is named for the SoC where the system names one, and
    // otherwise for its CPU.
    PackageInfo &host = out.packages.front();
    host.kindFrom = machine.soc ? "platform" : host.kind == "soc" ? "integrated" : "host_cpu";
    for (const ProcessorInfo &p : out.processors)
        if (p.package == host.id && p.kind == toString(ProcessorKind::Cpu))
        {
            Vendor v;
            host.name   = soc.empty() ? p.name : soc;
            if (!host.name.empty()) host.nameFrom = soc.empty() ? "host_cpu" : "system_soc";
            host.vendor = vendorFromName(soc, v) ? toString(v) : p.vendor;
            break;
        }

    for (size_t i = 0; i < nodes.size(); i++)
    {
        const Node &n = nodes[i];
        if (n.os >= 0) continue;   // said above
        const std::string &id = out.processorOf[n.input];
        if (id.empty()) continue;  // among the notes
        XPUPEAK_VLOG("hardware: %s (%s) -> %s by %s\n", tokenOf(*n.d).c_str(), n.d->name.c_str(),
                     id.c_str(), n.link.c_str());
    }
    for (const std::string &note : notes)
        XPUPEAK_VLOG("hardware: %s\n", note.c_str());
    return out;
}

} // namespace

HardwareLink linkDevices(const std::vector<LinkDevice> &devices, const LinkHost &host,
                         const std::string &socName)
{
    return Linker(devices, host, socName).run();
}

namespace {

// A LUID and a registry ID last until the machine restarts, and a resumed
// run's devices can be from before it did.  Where its GPUs have tokens of such
// a kind and none is of one the OS lists now, the list's say nothing, and
// would only tell each GPU apart from itself.
void dropStaleTokens(std::vector<LinkGpu> &gpus, const std::vector<LinkDevice> &devices)
{
    for (const char *kind : {"luid", "registry"})
    {
        bool any = false, shared = false;
        for (const LinkDevice &d : devices)
        {
            const auto t = d.evidence.tokens.find(kind);
            if (d.type != DeviceType::Gpu || t == d.evidence.tokens.end()) continue;
            any = true;
            for (const LinkGpu &g : gpus)
            {
                const auto u = g.evidence.tokens.find(kind);
                shared = shared || (u != g.evidence.tokens.end() && u->second == t->second);
            }
        }
        if (any && !shared)
            for (LinkGpu &g : gpus) g.evidence.tokens.erase(kind);
    }
}

} // namespace

void linkHardware(RunDocument &doc)
{
    std::vector<LinkDevice> devices;
    devices.reserve(doc.devices.size());
    bool cpuBackend = false;
    for (const DeviceResult &d : doc.devices)
    {
        devices.push_back({d.backend, d.software, d.deviceIndex, d.name, d.type, d.evidence,
                           d.facts});
        cpuBackend = cpuBackend || backendOrder(d.backend) == static_cast<int>(Backend::Cpu);
    }

    LinkHost host;
    host.soc = systemIsSoc(doc.meta.system);
    HostCpu h       = probeHostCpu();
    host.name       = std::move(h.name);
    host.vendorName = std::move(h.vendor);
    host.cpu        = std::move(h.facts);
    host.soc        = host.soc || deviceTreeSoc();
    // What its facts were drawn from, which the CPU backend logs where it
    // ran.
    if (!cpuBackend)
        for (const std::string &line : h.topologyLines)
            XPUPEAK_VLOG("hardware: host %s\n", line.c_str());
    for (const HostGpu &g : probeHostGpus(doc.meta.system))
        host.gpus.push_back({g.name, evidenceFrom(g.identity, doc.meta.evidenceKey), g.facts});
    dropStaleTokens(host.gpus, devices);

    HardwareLink link = linkDevices(devices, host, doc.meta.system.soc);
    doc.packages   = std::move(link.packages);
    doc.processors = std::move(link.processors);
    for (size_t i = 0; i < doc.devices.size(); i++)
    {
        doc.devices[i].processor = link.processorOf[i];
        doc.devices[i].link      = link.linkOf[i];
    }
}

// ── Processor ids ──────────────────────────────────────────────────────────

std::string processorIdFor(ProcessorKind kind, unsigned ordinal)
{
    return std::string(toString(kind)) + std::to_string(ordinal);
}

bool parseProcessorId(const std::string &id, ProcessorKind &kind, unsigned &ordinal)
{
    size_t digits = id.size();
    while (digits > 0 && std::isdigit(static_cast<unsigned char>(id[digits - 1]))) digits--;
    if (digits == 0 || digits == id.size()) return false;
    const std::string number = id.substr(digits);
    if (number.size() > 1 && number[0] == '0') return false;
    if (number.size() > 9) return false;
    if (!fromString(id.substr(0, digits), kind)) return false;
    ordinal = static_cast<unsigned>(std::stoul(number));
    return true;
}

} // namespace xpupeak
