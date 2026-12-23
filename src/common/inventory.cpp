#include <common/inventory.h>
#include <common/diagnostics.h>
#include <common/device_text.h>
#include <common/hardware_link.h>
#include <common/json_writer.h>
#include <common/options.h>
#include <common/path_scrub.h>
#include <common/run_document.h>
#include <common/vocabulary.h>
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <ostream>
#include <sstream>
#include <string>

namespace
{

  std::string joined(const std::vector<std::string> &parts, const char *sep = ", ")
  {
    std::string out;
    for (const std::string &p : parts)
    {
      if (p.empty())
        continue;
      if (!out.empty())
        out += sep;
      out += p;
    }
    return out;
  }

  // The columns a terminal gives a UTF-8 string, one per code point: the
  // presenter's " · " is four bytes and three columns.
  size_t columns(const std::string &s)
  {
    size_t n = 0;
    for (unsigned char c : s)
      if ((c & 0xC0) != 0x80)
        n++;
    return n;
  }

  std::string padded(const std::string &s, size_t width)
  {
    const size_t n = columns(s);
    return n >= width ? s : s + std::string(width - n, ' ');
  }

  // A row as the terminal shows it: no spaces padded past its last word.
  std::string trimmed(std::string row)
  {
    while (!row.empty() && row.back() == ' ')
      row.pop_back();
    return row;
  }

  std::string counted(unsigned n, const std::string &unit)
  {
    return std::to_string(n) + " " + unit + (n == 1 ? "" : "s");
  }

  // A clock as the presenter writes one (device_text.cpp): GHz to one
  // decimal, rounded half up.
  std::string gigahertz(unsigned mhz)
  {
    const unsigned tenths = (mhz + 50) / 100;
    return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + " GHz";
  }

  // A cache's size: "32 KB", "12 MB", "1.5 MB".
  std::string cacheSize(std::uint64_t bytes)
  {
    const char *units[] = {"B", "KB", "MB", "GB"};
    double v = static_cast<double>(bytes);
    int u = 0;
    while (v >= 1024.0 && u < 3)
    {
      v /= 1024.0;
      u++;
    }
    char buf[32];
    if (v == static_cast<double>(static_cast<std::uint64_t>(v)))
      std::snprintf(buf, sizeof(buf), "%llu %s", static_cast<unsigned long long>(v), units[u]);
    else
      std::snprintf(buf, sizeof(buf), "%.1f %s", v, units[u]);
    return buf;
  }

  // The machine in one line: what a person calls it, then what the OS says
  // it is.  Never anything that names the unit or its owner: `system` holds
  // none of that (docs/format-v4.md, Never recorded).  Its memory is the CPU
  // line's (device_text.h, processorLine()).
  std::string systemLine(const SystemInfo &s)
  {
    const std::string title = !s.name.empty() ? s.name : !s.model.empty() ? s.model
                            : !s.board.empty() ? s.board : s.soc;
    std::vector<std::string> parts = {title};
    if (!s.formFactor.empty())
      parts.push_back(s.formFactor + (s.formFactorDetail.empty() ? "" : " (" + s.formFactorDetail + ")"));
    if (s.isVirtual)
      parts.push_back("virtual");
    if (s.translated)
      parts.push_back("translated");
    std::string id = s.manufacturer;
    if (!s.model.empty() && s.model != title)
      id += (id.empty() ? "" : " ") + s.model;
    parts.push_back(id);
    if (!s.board.empty() && s.board != title && s.board != s.model)
      parts.push_back("board " + s.board);
    std::string os = s.os.distribution;
    if (os.empty())
      os = joined({s.os.name, s.os.version}, " ");
    parts.push_back(os);
    parts.push_back(s.arch);
    return joined(parts, " · ");
  }

  std::string cachesText(const std::vector<CacheInfo> &caches)
  {
    std::vector<std::string> parts;
    for (const CacheInfo &c : caches)
    {
      // l1d -> L1d, l2 -> L2, slc -> system cache.
      std::string level = c.level;
      if (level == "slc")
        level = "system cache";
      else if (!level.empty())
        level[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(level[0])));
      std::string text = level;
      if (c.sizeBytes)
        text += " " + cacheSize(c.sizeBytes);
      if (c.instances > 1)
        text += " x" + std::to_string(c.instances);
      parts.push_back(text);
    }
    return joined(parts, " · ");
  }

  // What --verbose adds under a processor's facts line: an x86 CPU's CPUID,
  // the caches the whole CPU shares and each of its clusters with its
  // microarch and caches; a discrete GPU's PCI ids, which name its model.
  std::vector<std::string> processorDetail(const ProcessorInfo &p)
  {
    std::vector<std::string> lines;
    const HardwareFacts &f = p.facts;
    if (p.kind == xpupeak::toString(xpupeak::ProcessorKind::Cpu))
    {
      const CpuFacts &c = f.cpu;
      if (c.cpuidFamily >= 0)
        lines.push_back(joined({"CPUID", c.cpuidVendor, "family " + std::to_string(c.cpuidFamily),
                                "model " + std::to_string(c.cpuidModel),
                                c.cpuidStepping >= 0 ? "stepping " + std::to_string(c.cpuidStepping)
                                                     : ""},
                               " "));
      if (!c.caches.empty())
        lines.push_back("shared: " + cachesText(c.caches));
      for (const CpuCluster &k : c.clusters)
      {
        std::string cores = counted(k.cores, "core");
        if (k.threadsPerCore > 1)
          cores += " x " + std::to_string(k.threadsPerCore) + " threads";
        std::string kind = k.kind;
        std::replace(kind.begin(), kind.end(), '_', ' ');
        lines.push_back((kind.empty() ? "" : kind + ": ") +
                        joined({cores, k.maxMhz ? gigahertz(k.maxMhz) : "", k.microarch,
                                k.midr.empty() ? "" : "MIDR " + k.midr, cachesText(k.caches)},
                               " · "));
      }
    }
    else if (f.integrated != 1 && !f.vendorId.empty() && !f.deviceId.empty())
      lines.push_back("PCI " + f.vendorId + ":" + f.deviceId +
                      (f.revisionId.empty() ? "" : " rev " + f.revisionId));
    return lines;
  }

} // namespace

std::string inventoryDeviceToken(Backend b, int index)
{
  return std::string(backendInfo(b).flag) + ":" + std::to_string(index);
}

DeviceResult inventoryDeviceResult(const BackendInventory &b, const InventoryDevice &d)
{
  DeviceResult dev = deviceFromDescription(backendInfo(b.id).name, d);
  dev.processor = d.processor;
  dev.link      = d.link;
  return dev;
}

InventoryHardware linkInventory(std::vector<BackendInventory> &inv)
{
  // The listing as a run's document would hold its devices, linked by the
  // run's own linker: the same rules, the same ids, the same --verbose lines.
  // The evidence is made here, under this process's key, from the identity
  // each description holds and from the OS's list of GPUs, and never leaves
  // this function.
  RunDocument doc;
  doc.meta.system = probeSystem();
  for (const BackendInventory &b : inv)
    for (const InventoryDevice &d : b.devices)
    {
      DeviceResult dev = deviceFromDescription(backendInfo(b.id).name, d);
      dev.evidence     = xpupeak::listingEvidence(d.identity);
      doc.devices.push_back(std::move(dev));
    }
  xpupeak::linkHardware(doc);

  size_t i = 0;
  for (BackendInventory &b : inv)
    for (InventoryDevice &d : b.devices)
    {
      d.processor = doc.devices[i].processor;
      d.link      = doc.devices[i].link;
      i++;
    }

  InventoryHardware hw;
  hw.system     = std::move(doc.meta.system);
  hw.packages   = std::move(doc.packages);
  hw.processors = std::move(doc.processors);
  for (ProcessorInfo &p : hw.processors)
    p.evidence = DeviceEvidence();
  return hw;
}

bool resolveProcessorSelectors(const std::vector<BackendInventory> &inv,
                               const InventoryHardware &hw, CliOptions &opts,
                               std::string &error)
{
  for (const std::string &id : opts.deviceProcessors)
  {
    bool found = false;
    for (const BackendInventory &b : inv)
    {
      if (!opts.enabledBackends.test(static_cast<size_t>(b.id)))
        continue;
      for (const InventoryDevice &d : b.devices)
      {
        if (d.processor != id)
          continue;
        found = true;
        const bool listed = std::any_of(opts.devices.begin(), opts.devices.end(),
                                        [&](const DeviceSelector &s) {
                                          return s.backend == b.id && s.index == d.index;
                                        });
        if (!listed)
          opts.devices.push_back({b.id, d.index});
      }
    }
    if (found)
      continue;
    // The processors they do reach: the machine can have others (the host
    // CPU, a GPU only the OS lists).
    std::vector<std::string> reached;
    for (const ProcessorInfo &p : hw.processors)
      for (const BackendInventory &b : inv)
        if (opts.enabledBackends.test(static_cast<size_t>(b.id)) &&
            std::any_of(b.devices.begin(), b.devices.end(),
                        [&](const InventoryDevice &d) { return d.processor == p.id; }))
        {
          reached.push_back(p.id);
          break;
        }
    const auto known = std::find_if(hw.processors.begin(), hw.processors.end(),
                                    [&](const ProcessorInfo &p) { return p.id == id; });
    std::string what;
    if (known != hw.processors.end())
      what = !known->name.empty()             ? known->name
             : known->facts.deviceId.empty() ? known->vendor
                                             : known->facts.vendorId + ":" + known->facts.deviceId;
    error = "--devices " + id + ": the backends that run reach no " + id +
            (known == hw.processors.end() ? ""
                                          : ", which this machine has" +
                                                (what.empty() ? "" : " (" + what + ")")) +
            (reached.empty() ? "" : "; they reach " + joined(reached) +
                                        " (--list-devices with the same backend flags lists them)");
    return false;
  }
  return true;
}

// The text a backend gives its listing -- `reason`, `warnings`, `notes` --
// can name a library by its path: a runtime that would not load from
// --onnx-lib or --litert-lib, a plugin provider's library.  The array goes
// into a --verbose result, which is made to be shared, so those paths are
// written as the log writes them (include/common/path_scrub.h,
// docs/format-v4.md § Never recorded).  printInventory() keeps them whole:
// --list-devices is for the person at that terminal.  A device is written as
// a result writes one, without its tests (writeDeviceJson): its properties
// hold no path by their own rule.
void writeInventoryBackends(JsonWriter &w, const std::vector<BackendInventory> &inv)
{
  auto texts = [&](const char *key, const std::vector<std::string> &list) {
    if (list.empty())
      return;
    w.beginArray(key);
    for (const auto &n : list) w.rawString(xpupeak::scrubPaths(n));
    w.endArray();
  };
  for (const auto &b : inv)
  {
    w.beginObject();
    w.str("name", backendInfo(b.id).name);
    w.str("flag", backendInfo(b.id).flag);
    w.boolean("available", b.available);
    // A backend that lists nothing and said no word for it has a runtime
    // that gives it no device.
    if (b.devices.empty())
      w.str("status", toString(b.status != xpupeak::BackendStatus::COUNT
                                   ? b.status
                                   : xpupeak::BackendStatus::NoDevice));
    w.strIf("reason", xpupeak::scrubPaths(b.unavailableReason));
    texts("warnings", b.warnings);
    texts("notes", b.notes);
    w.beginArray("devices");
    for (const auto &d : b.devices)
      writeDeviceJson(w, inventoryDeviceResult(b, d), DeviceJson::Listing);
    w.endArray();
    w.endObject();
  }
}

std::string inventoryToJson(const std::vector<BackendInventory> &inv,
                            const InventoryHardware *hw)
{
  // Machine-readable interchange: compact, and locale-free by construction
  // (JsonWriter) -- the GUI decodes this with the host toolkit's locale
  // already installed.
  std::ostringstream os;
  JsonWriter w(os, /*compact=*/true);
  w.beginObject();
  w.beginArray("backends");
  writeInventoryBackends(w, inv);
  w.endArray();
  if (hw)
    writeHardwareJson(w, &hw->system, hw->packages, hw->processors);
  w.endObject();
  return os.str();
}

void printInventory(const std::vector<BackendInventory> &inv, std::ostream &os,
                    const InventoryHardware *hw)
{
  const bool verbose = xpupeak::verboseEnabled();

  // Every listed device as the presenter reads it (device_text.h), in run
  // order: the backends in the registry's, each one's devices in its own.
  struct Listed
  {
    DeviceResult device;
    std::string  token, line;
  };
  std::vector<Listed> listed;
  for (const auto &b : inv)
    for (const auto &d : b.devices)
      listed.push_back({inventoryDeviceResult(b, d), inventoryDeviceToken(b.id, d.index), ""});
  {
    std::vector<const DeviceResult *> refs;
    for (const Listed &l : listed)
      refs.push_back(&l.device);
    const std::vector<std::string> lines = xpupeak::deviceLines(refs);
    for (size_t i = 0; i < listed.size(); i++)
      listed[i].line = lines[i];
  }

  // The groups: each processor with the devices that reach it, less a GPU
  // only the OS lists, then on its own each device that is on none: one whose
  // GPU could be any of several (docs/format-v4.md, Linking).
  struct Group
  {
    ProcessorInfo                processor;
    const PackageInfo           *package = nullptr;
    std::vector<const Listed *>  devices;
  };
  std::vector<Group> groups;
  if (hw)
    for (const ProcessorInfo &p : hw->processors)
    {
      Group g;
      g.processor = p;
      for (const PackageInfo &pkg : hw->packages)
        if (pkg.id == p.package)
          g.package = &pkg;
      for (const Listed &l : listed)
        if (l.device.processor == p.id)
          g.devices.push_back(&l);
      // The host CPU always, and any other processor only where --devices can
      // take it.
      if (g.devices.empty() && p.kind != toString(xpupeak::ProcessorKind::Cpu))
        continue;
      groups.push_back(std::move(g));
    }
  for (const Listed &l : listed)
  {
    const bool placed = std::any_of(groups.begin(), groups.end(), [&](const Group &g) {
      return !g.processor.id.empty() && g.processor.id == l.device.processor;
    });
    if (placed)
      continue;
    Group g;
    g.processor.kind  = deviceTypeString(l.device.type);
    g.processor.name  = l.device.name;
    g.processor.facts = l.device.facts;
    g.devices.push_back(&l);
    groups.push_back(std::move(g));
  }
  const std::uint64_t memory = hw ? hw->system.memoryBytes : 0;

  // Columns: a processor's id, then under it each device's token and line.
  // The processors' labels and the devices' drivers start one column past
  // the longest line and the longest processor name.
  size_t idWidth = 4, tokenWidth = 0, lineWidth = 0, nameWidth = 0;
  for (const Group &g : groups)
  {
    idWidth   = std::max(idWidth, columns(g.processor.id));
    nameWidth = std::max(nameWidth, columns(g.processor.name));
  }
  for (const Listed &l : listed)
  {
    tokenWidth = std::max(tokenWidth, columns(l.token));
    lineWidth  = std::max(lineWidth, columns(l.line));
  }
  idWidth += 2;
  tokenWidth += 3;
  const size_t right = std::max(tokenWidth + lineWidth, nameWidth) + 3;
  const std::string under(1 + idWidth, ' ');
  // Devices one step in from their processor's facts, so the two read apart.
  const std::string deviceIndent = under + "  ";

  if (hw)
  {
    const std::string system = systemLine(hw->system);
    if (!system.empty())
      os << "\n " << system << "\n";
  }

  for (const Group &g : groups)
  {
    const ProcessorInfo &p = g.processor;
    os << "\n"
       << trimmed(" " + padded(p.id, idWidth) +
                  padded(p.name.empty() ? "(unnamed)" : p.name, right) +
                  xpupeak::processorLabel(p))
       << "\n";
    const std::string facts = xpupeak::processorLine(p, g.package, memory);
    if (!facts.empty())
      os << under << facts << "\n";
    if (hw && p.id.empty())
      os << under << "which processor this is is not known\n";
    if (verbose)
      for (const std::string &line : processorDetail(p))
        os << under << line << "\n";

    for (const Listed *l : g.devices)
    {
      const std::string driver =
          xpupeak::driverInLine(l->device) ? std::string() : l->device.software.driver;
      os << trimmed(deviceIndent + padded(l->token, tokenWidth) + padded(l->line, right - tokenWidth) +
                    (driver.empty() ? "" : "driver " + driver))
         << "\n";
      if (!verbose)
        continue;
      // Its name where it is not the processor's, its backend's extras and
      // what linked it: the device card's rows a list leaves out.
      std::vector<xpupeak::DeviceRow> rows;
      for (const xpupeak::DeviceRow &r : xpupeak::deviceRows(l->device, &p))
        if (r.extra || r.label == "Name")
          rows.push_back(r);
      size_t labelWidth = 0;
      for (const xpupeak::DeviceRow &r : rows)
        labelWidth = std::max(labelWidth, columns(r.label));
      for (const xpupeak::DeviceRow &r : rows)
        os << deviceIndent << std::string(tokenWidth, ' ') << padded(r.label, labelWidth) << " : "
           << r.value << "\n";
    }
  }

  // What the backends say beyond their devices: warnings always, notes
  // under --verbose.
  std::vector<std::string> said;
  for (const auto &b : inv)
  {
    const std::string title = xpupeak::backendTitle(backendInfo(b.id).name);
    for (const auto &w : b.warnings)
      said.push_back(title + ": " + w);
    if (verbose)
      for (const auto &n : b.notes)
        said.push_back(title + ": " + n);
  }
  if (!said.empty())
  {
    os << "\n";
    for (const std::string &s : said)
      os << " " << s << "\n";
  }

  std::vector<std::string> absent;
  for (const auto &b : inv)
  {
    const std::string title = xpupeak::backendTitle(backendInfo(b.id).name);
    if (!b.available)
      absent.push_back(title + (b.unavailableReason.empty() ? "" : " (" + b.unavailableReason + ")"));
    else if (b.devices.empty())
      absent.push_back(title + " (no usable devices)");
  }
  if (!absent.empty())
    os << "\n Not available: " << joined(absent) << "\n";

  os << "\n --devices takes one device (vulkan:0), several (cuda:0,vulkan:1) or a processor "
        "(gpu0).\n\n";
}
