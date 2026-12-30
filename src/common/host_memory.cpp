#include <common/host_memory.h>
#include <common/diagnostics.h>
#include <common/system_read.h>
#include <common/text.h>
#include <common/vocabulary.h>

#include <algorithm>
#include <charconv>
#include <limits>
#include <cctype>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
#include <sstream>

#if defined(__APPLE__)
namespace xpupeak {
namespace apple {
std::string memoryType();   // host_info_apple.mm: "LPDDR5" on Apple silicon; "" elsewhere
} // namespace apple
} // namespace xpupeak
#endif

namespace xpupeak {
namespace {

// "LPDDR5" as the vocabulary has it, "" for what is none of its words: a
// hypervisor's "RAM", "Unknown", an Optane module's "Logical non-volatile
// device".
std::string memoryTypeWord(const std::string &text)
{
    MemoryType t;
    const std::string word = lower(trimmed(text));
    return fromString(word, t) ? word : "";
}

// What a kind of memory device can hold of the machine's RAM.
enum class Holds {
    Ram,       // RAM, unless its sizes say otherwise: also "Other" and "Unknown"
    Chip,      // none: the board's BIOS chip, listed beside its DIMMs
    Storage,   // storage, unless its sizes say otherwise: Optane can be either
};

// By udev's name for the kind.
Holds holdsOf(const std::string &text)
{
    const std::string word = lower(trimmed(text));
    for (const char *chip : {"rom", "flash", "eeprom", "feprom", "eprom"})
        if (word == chip) return Holds::Chip;
    return word == "logical non-volatile device" ? Holds::Storage : Holds::Ram;
}

// By SMBIOS's number (DSP0134, Memory Device — Type).
Holds holdsOf(unsigned code)
{
    if (code >= 0x08 && code <= 0x0c) return Holds::Chip;
    return code == 0x1f ? Holds::Storage : Holds::Ram;
}

// The bytes of a module that the firmware says keep their contents without
// power, and that do not.  Nothing where it does not say.
struct ModuleSplit {
    std::optional<std::uint64_t> nonVolatile, isVolatile;
};

// Leaves in `m.bytes`, the module's whole size, its RAM alone: 0 where what is
// said does not tell.  False for a module with no RAM.  The type does not
// settle it: an NVDIMM can call itself DDR4, and an Optane module that serves
// as main memory a non-volatile device.
bool keepRam(MemoryModule &m, Holds holds, const ModuleSplit &split)
{
    if (holds == Holds::Chip) return false;
    if (const std::uint64_t ram = split.isVolatile.value_or(0))
    {
        m.bytes = ram <= m.bytes ? ram : 0;
        return true;
    }
    if (holds == Holds::Storage) return false;
    const std::uint64_t kept = split.nonVolatile.value_or(0);
    if (!kept) return true;   // an ordinary DIMM, whose firmware may give neither
    if (split.isVolatile || (m.bytes && kept >= m.bytes)) return false;
    // Partly storage, and the rest not said to be RAM.
    m.bytes = 0;
    m.type.clear();
    return true;
}

// The channel a slot is on, as a key two slots of one channel share: its name
// up to the channel's own letter or number.  "ChannelA-DIMM1" and
// "Controller1-ChannelA-DIMM0" give "channela" and "controller1-channela",
// "P0 CHANNEL A" "p0 channela".  Only a name that says "channel" tells:
// "DIMM_A1" is channel A on a desktop board and CPU A on a server's.  "" too
// where what comes before is the slot's own.
std::string channelIn(const std::string &name)
{
    static const char kWord[] = "channel";
    const std::string s = lower(name);
    const size_t word = s.find(kWord);
    if (word == std::string::npos) return "";
    const std::string before = s.substr(0, word);
    if (before.find("dimm") != std::string::npos || before.find("slot") != std::string::npos)
        return "";
    size_t at = word + sizeof(kWord) - 1;
    while (at < s.size() && !std::isalnum(static_cast<unsigned char>(s[at]))) at++;
    // One run of digits, or one letter: "ChannelA0" is channel A.
    size_t end = at;
    while (end < s.size() && std::isdigit(static_cast<unsigned char>(s[end]))) end++;
    if (end == at && at < s.size()) end++;
    return end == at ? "" : before + kWord + s.substr(at, end - at);
}

// A module's channel, by either of its slot's names.  Where the other one
// names a node, a processor or a controller, that is part of it: a server can
// say "Channel A" once for each of its CPUs.
std::string channelOf(const MemoryModule &m)
{
    std::string channel = channelIn(m.locator);
    const std::string &other = lower(channel.empty() ? m.locator : m.bank);
    if (channel.empty()) channel = channelIn(m.bank);
    if (channel.empty()) return "";
    auto says = [&other](const char *word) { return other.find(word) != std::string::npos; };
    const bool ownPlace = says("channel") || says("dimm") || says("slot");
    const bool within   = says("node") || says("cpu") || says("socket") || says("proc") ||
                          says("controller");
    return within && !ownPlace ? other + " " + channel : channel;
}

// SMBIOS's number for a kind of memory (DSP0134, Memory Device — Type).
const char *smbiosMemoryType(unsigned code)
{
    switch (code)
    {
    case 0x12: return "ddr";
    case 0x13: case 0x14: return "ddr2";   // 14: fully buffered
    case 0x18: return "ddr3";
    case 0x1a: return "ddr4";
    case 0x1b: return "lpddr";
    case 0x1c: return "lpddr2";
    case 0x1d: return "lpddr3";
    case 0x1e: return "lpddr4";
    case 0x20: return "hbm";
    case 0x21: return "hbm2";
    case 0x22: return "ddr5";
    case 0x23: return "lpddr5";
    case 0x24: return "hbm3";
    default:   return "";
    }
}

// Count only complete system arrays. A short table must not turn one
// known DIMM into a machine's installed capacity.
struct MemoryTable {
    std::map<unsigned, unsigned> arrays, counts;
    std::set<unsigned> other, handles;
    std::vector<std::pair<unsigned, MemoryModule>> modules;
    bool complete = true;

    bool visit(const SmbiosStructure &s)
    {
        if (s.type != 16 && s.type != 17) return true;
        const unsigned handle = s.word(2);
        if (!handles.insert(handle).second)
        {
            complete = false;
            return true;
        }
        if (s.type == 16)
        {
            if (s.length < 15) complete = false;
            else if (s.byte(5) == 3) arrays[handle] = s.word(13);
            else other.insert(handle);
            return true;
        }
        if (s.length < 0x15)
        {
            complete = false;
            return true;
        }
        const unsigned array = s.word(4);
        counts[array]++;
        const unsigned size = s.word(0x0c);
        if (!size) return true;
        MemoryModule m;
        m.source = "smbios";
        if (size == 0x7fff)
            m.bytes = std::uint64_t(s.dword(0x1c) & 0x7fffffffu) << 20;
        else if (size != 0xffff)
            m.bytes = std::uint64_t(size & 0x7fff) << ((size & 0x8000) ? 10 : 20);
        m.type = smbiosMemoryType(s.byte(0x12));
        const unsigned width = s.word(0x0a), speed = s.word(0x20);
        m.widthBits = width == 0xffff ? 0 : width;
        m.speedMts  = speed == 0xffff ? s.dword(0x58) & 0x7fffffffu : speed;
        m.locator   = s.text(0x10);
        m.bank      = s.text(0x11);
        // Both came with SMBIOS 3.2: an older structure ends before them.
        const auto bytesAt = [&s](std::size_t at) {
            std::optional<std::uint64_t> n;
            if (s.length >= at + 8) n = std::uint64_t(s.dword(at + 4)) << 32 | s.dword(at);
            if (n == std::numeric_limits<std::uint64_t>::max()) n.reset();
            return n;
        };
        if (!keepRam(m, holdsOf(s.byte(0x12)), {bytesAt(0x34), bytesAt(0x3c)})) return true;
        modules.emplace_back(array, std::move(m));
        return true;
    }

    std::vector<MemoryModule> finish()
    {
        for (const auto &a : arrays)
            if (counts[a.first] != a.second) complete = false;
        for (const auto &entry : counts)
            if (!arrays.count(entry.first) && !other.count(entry.first)) complete = false;
        std::vector<MemoryModule> out;
        for (auto &entry : modules)
        {
            if (other.count(entry.first)) continue;
            if (!complete) entry.second.bytes = 0;
            out.push_back(std::move(entry.second));
        }
        return out;
    }
};

std::uint64_t decimal(const std::string &s)
{
    std::uint64_t n = 0;
    const auto end = s.data() + s.size();
    const auto result = std::from_chars(s.data(), end, n);
    return result.ec == std::errc() && result.ptr == end ? n : 0;
}

} // namespace

std::vector<MemoryModule> memoryInTable(const unsigned char *data, std::size_t size)
{
    MemoryTable table;
    if (!eachSmbiosStructure(data, size, [&](const auto &s) { return table.visit(s); })) return {};
    return table.finish();
}

// Lines of the form `E:MEMORY_DEVICE_0_TYPE=DDR5`, by systemd's dmi_memory_id
// (systemd 248 on).  A slot with nothing in it has no SIZE, and a volatile or
// non-volatile size of 0 is left out like an unknown one.  The record has
// the modules' serial numbers too: a key not named here is passed over.
std::vector<MemoryModule> memoryInUdev(const std::string &record)
{
    static const char kPrefix[] = "E:MEMORY_DEVICE_";
    std::map<unsigned, MemoryModule> slots;
    std::set<unsigned> filled, empty, present;
    std::map<unsigned, Holds> holds;
    std::map<unsigned, ModuleSplit> splits;
    const std::string total = "E:MEMORY_ARRAY_NUM_DEVICES=";
    std::uint64_t expected = 0;
    bool haveTotal = false;
    bool complete = true;
    std::istringstream in(record);
    std::string line;
    while (std::getline(in, line))
    {
        if (startsWith(line, total))
        {
            if (haveTotal) complete = false;
            haveTotal = true;
            expected = decimal(line.substr(total.size()));
            continue;
        }
        if (!startsWith(line, kPrefix)) continue;
        const size_t number = sizeof(kPrefix) - 1;
        const size_t key    = line.find('_', number);
        const size_t eq     = line.find('=', number);
        if (key == std::string::npos || eq == std::string::npos || key > eq) continue;
        const std::string name = line.substr(key + 1, eq - key - 1);
        const auto value = [&] { return trimmed(line.substr(eq + 1)); };
        const auto count = [&] {
            return static_cast<unsigned>(std::strtoul(value().c_str(), nullptr, 10));
        };
        // One part of a module's size, said once and as a number.
        const auto part = [&](std::optional<std::uint64_t> &bytes) {
            if (bytes || !decimal(value())) complete = false;
            bytes = decimal(value());
        };
        const auto index = line.substr(number, key - number);
        const auto id = decimal(index);
        if (id > 65535 || index != std::to_string(id)) { complete = false; continue; }
        const auto slot = static_cast<unsigned>(id);
        if (name == "SIZE")
        {
            if (!filled.insert(slot).second) complete = false;
            slots[slot].bytes = decimal(value());
            slots[slot].source = "udev";
        }
        else if (name == "PRESENT")
        {
            if (value() == "0") empty.insert(slot);
            else if (value() == "1") present.insert(slot);
            else complete = false;
        }
        else if (name == "TYPE")
        {
            slots[slot].type = memoryTypeWord(value());
            holds[slot] = holdsOf(value());
        }
        else if (name == "VOLATILE_SIZE") part(splits[slot].isVolatile);
        else if (name == "NON_VOLATILE_SIZE") part(splits[slot].nonVolatile);
        else if (name == "CONFIGURED_SPEED_MTS") slots[slot].speedMts = count();
        else if (name == "DATA_WIDTH") slots[slot].widthBits = count();
        else if (name == "LOCATOR") slots[slot].locator = value();
        else if (name == "BANK_LOCATOR") slots[slot].bank = value();
    }
    std::vector<MemoryModule> out;
    if (expected != filled.size() + empty.size()) complete = false;
    for (unsigned i : present)
        if (!filled.count(i)) complete = false;
    for (unsigned i : filled)
        if (i >= expected || empty.count(i)) complete = false;
    for (unsigned i : empty)
        if (i >= expected) complete = false;
    for (auto &kv : slots)
        if (filled.count(kv.first) && keepRam(kv.second, holds[kv.first], splits[kv.first]))
        {
            if (!complete) kv.second.bytes = 0;
            out.push_back(std::move(kv.second));
        }
    return out;
}

MemoryInfo memoryOf(const std::vector<MemoryModule> &modules)
{
    MemoryInfo capacity;
    for (const auto &x : modules)
    {
        if (!x.bytes || x.source.empty() || x.bytes > std::numeric_limits<std::uint64_t>::max() - capacity.installedBytes ||
            (capacity.installedBytes && capacity.installedFrom != x.source))
        {
            capacity = {};
            break;
        }
        capacity.installedBytes += x.bytes;
        capacity.installedFrom = x.source;
    }
    MemoryInfo m = capacity;
    std::set<std::string> channels;
    bool named = true, oneWidth = true;
    for (const MemoryModule &x : modules)
    {
        // Unknown technology invalidates the layout, not a complete total.
        if (x.type.empty()) return capacity;
        if (!m.modules)
        {
            m.type      = x.type;
            m.widthBits = x.widthBits;
        }
        // A Xeon Max has HBM beside its DDR5, and which one a test used no
        // table says.
        if (x.type != m.type) return capacity;
        m.modules++;
        oneWidth = oneWidth && x.widthBits == m.widthBits;
        // Memory runs at one rate, its slowest module's.
        if (x.speedMts) m.speedMts = m.speedMts ? std::min(m.speedMts, x.speedMts) : x.speedMts;
        const std::string channel = channelOf(x);
        named = named && !channel.empty();
        channels.insert(channel);
    }
    if (!oneWidth) m.widthBits = 0;
    if (m.modules && named) m.channels = static_cast<unsigned>(channels.size());
    // No system's memory is one 16-bit channel, which is what a list with one
    // LPDDR device of 16 bits says of a Snapdragon X's 16 GB: it left the rest
    // out, so nothing it counts is the memory's.
    if (m.widthBits && m.modules * m.widthBits < 32)
    {
        m.modules = m.channels = m.widthBits = 0;
        m.installedBytes = 0;
        m.installedFrom.clear();
    }
    return m;
}

MemoryInfo probeMemory()
{
#if defined(__APPLE__)
    MemoryInfo m;
    m.type = memoryTypeWord(apple::memoryType());
    return m;
#elif defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__))
    std::vector<MemoryModule> modules;
    const char *from = "SMBIOS";
    MemoryTable table;
    if (eachSmbiosStructure([&](const auto &s) { return table.visit(s); }))
        modules = table.finish();
    else
    {
#if defined(__linux__)
        from    = "udev";
        modules = memoryInUdev(readFile("/run/udev/data/+dmi:id"));
#endif
    }
    XPUPEAK_VLOG("memory: %s lists %zu populated slots\n", from, modules.size());
    return memoryOf(modules);
#else
    return MemoryInfo();
#endif
}

} // namespace xpupeak
