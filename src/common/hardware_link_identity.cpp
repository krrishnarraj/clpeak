// A device's identifiers (include/common/hardware_link.h): the one form each is
// written in, the tokens that stand for them outside the process, and a
// library's message with its identifiers replaced by them.  The linker, which
// reads only the tokens, is hardware_link.cpp.

#include <common/hardware_link.h>
#include <common/run_checkpoint.h>  // the run's evidence key
#include <common/system_read.h>
#include <common/text.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "hardware_link_internal.h"

namespace xpupeak {

// ── Identifiers ────────────────────────────────────────────────────────────

int hexDigit(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::string withoutHexPrefix(const std::string &s)
{
    return s.size() > 2 && (startsWith(s, "0x") || startsWith(s, "0X")) ? s.substr(2) : s;
}

namespace {

bool allZero(const unsigned char *bytes, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (bytes[i]) return false;
    return true;
}

// The hex digits of `s`, lower-case, with every separator dropped; "" when
// anything else is in it.
std::string hexDigitsOf(const std::string &s)
{
    std::string out;
    for (char c : s)
    {
        if (hexDigit(c) >= 0)
            out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        else if (c != '-' && c != ':' && c != ' ' && c != '{' && c != '}')
            return "";
    }
    return out;
}

bool isZeroText(const std::string &hex)
{
    return hex.find_first_not_of('0') == std::string::npos;
}

// The canonical form of one raw identifier of `kind`, or "" for none.
std::string canonicalIdentifier(const std::string &kind, const std::string &raw)
{
    if (kind == "pci_bus") return pciBusFromText(raw);
    std::string hex = hexDigitsOf(withoutHexPrefix(raw));
    if (hex.empty() || isZeroText(hex)) return "";
    // A number written short ("1f2") is the same number written long.
    if (kind == "luid" || kind == "registry")
    {
        if (hex.size() > 16) return "";
        hex.insert(0, 16 - hex.size(), '0');
    }
    else if (hex.size() != 32)
    {
        return "";   // a UUID is 16 bytes
    }
    return hex;
}

} // namespace

std::string uuidText(const unsigned char bytes[16])
{
    if (allZero(bytes, 16)) return "";
    // ROCm's runtime answers "GPU-XX" for a GPU with no unique id, the same
    // for every such card, and two cards with one UUID would merge.
    static const unsigned char kNoUniqueId[] = {'G', 'P', 'U', '-', 'X', 'X'};
    if (std::memcmp(bytes, kNoUniqueId, sizeof(kNoUniqueId)) == 0 &&
        allZero(bytes + sizeof(kNoUniqueId), 16 - sizeof(kNoUniqueId)))
        return "";
    return hexOf(bytes, 16);
}

std::string luidText(const unsigned char bytes[8])
{
    std::uint64_t v = 0;
    for (int i = 7; i >= 0; i--) v = (v << 8) | bytes[i];
    return v ? registryText(v) : std::string();
}

std::string luidText(std::uint32_t lowPart, std::int32_t highPart)
{
    const std::uint64_t v = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(highPart)) << 32) |
                            lowPart;
    return v ? registryText(v) : std::string();
}

std::string pciBusText(unsigned domain, unsigned bus, unsigned device, unsigned function)
{
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", domain & 0xffffu, bus & 0xffu,
                  device & 0x1fu, function & 0x7u);
    return buf;
}

std::string pciBusFromText(const std::string &text)
{
    // [domain:]bus:device[.function], in hex, as lspci and the APIs write it.
    std::vector<unsigned long> parts;
    std::string cur;
    char lastSep = 0, funcSep = 0;
    for (size_t i = 0; i <= text.size(); i++)
    {
        const char c = i < text.size() ? text[i] : '\0';
        if (hexDigit(c) >= 0)
        {
            cur += c;
            continue;
        }
        if (c == ':' || c == '.' || c == '\0')
        {
            if (cur.empty() || cur.size() > 8) return "";
            parts.push_back(std::strtoul(cur.c_str(), nullptr, 16));
            cur.clear();
            if (c == '.') funcSep = '.';
            lastSep = c;
            if (c == '\0') break;
            continue;
        }
        if (c == ' ' && cur.empty() && parts.empty()) continue;   // leading blanks
        return "";
    }
    (void)lastSep;
    unsigned long domain = 0, bus = 0, device = 0, function = 0;
    if (funcSep)
    {
        if (parts.size() == 4)      { domain = parts[0]; bus = parts[1]; device = parts[2]; function = parts[3]; }
        else if (parts.size() == 3) { bus = parts[0]; device = parts[1]; function = parts[2]; }
        else return "";
    }
    else
    {
        if (parts.size() == 3)      { domain = parts[0]; bus = parts[1]; device = parts[2]; }
        else if (parts.size() == 2) { bus = parts[0]; device = parts[1]; }
        else return "";
    }
    if (domain > 0xffff || bus > 0xff || device > 0x1f || function > 7) return "";
    return pciBusText(static_cast<unsigned>(domain), static_cast<unsigned>(bus),
                      static_cast<unsigned>(device), static_cast<unsigned>(function));
}

std::string registryText(std::uint64_t id)
{
    if (!id) return "";
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(id));
    return buf;
}

std::string pciIdText(std::uint32_t id)
{
    if (!id) return "";
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%x", id);
    return buf;
}

std::string pciRevisionText(std::uint32_t revision)
{
    return revision ? pciIdText(revision) : "0";
}

std::string pciDeviceIdAt(const std::string &pciBus)
{
#if defined(__linux__)
    if (pciBus.empty()) return "";
    return pciIdText(readHexNumber("/sys/bus/pci/devices/" + pciBus + "/device"));
#else
    (void)pciBus;
    return "";
#endif
}

// ── Tokens: HMAC-SHA256 ────────────────────────────────────────────────────
//
// A self-contained SHA-256 (FIPS 180-4): the tokens are the only thing that
// needs one, and a crypto library for one hash is not worth a dependency on
// every platform the tool builds for.

namespace {

struct Sha256
{
    std::uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                          0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    unsigned char block[64] = {};
    size_t        used = 0;
    std::uint64_t bits = 0;

    static std::uint32_t rotr(std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void compress(const unsigned char *p)
    {
        static const std::uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2};
        std::uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = (std::uint32_t(p[4 * i]) << 24) | (std::uint32_t(p[4 * i + 1]) << 16) |
                   (std::uint32_t(p[4 * i + 2]) << 8) | std::uint32_t(p[4 * i + 3]);
        for (int i = 16; i < 64; i++)
        {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++)
        {
            const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ (~e & g);
            const std::uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = s0 + mj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const unsigned char *p, size_t n)
    {
        bits += static_cast<std::uint64_t>(n) * 8;
        while (n)
        {
            const size_t take = std::min(n, sizeof(block) - used);
            std::memcpy(block + used, p, take);
            used += take;
            p += take;
            n -= take;
            if (used == sizeof(block))
            {
                compress(block);
                used = 0;
            }
        }
    }

    void finish(unsigned char out[32])
    {
        const std::uint64_t total = bits;
        const unsigned char one = 0x80, zero = 0;
        update(&one, 1);
        while (used != 56) update(&zero, 1);
        unsigned char len[8];
        for (int i = 0; i < 8; i++) len[i] = static_cast<unsigned char>(total >> (56 - 8 * i));
        update(len, 8);
        for (int i = 0; i < 8; i++)
        {
            out[4 * i]     = static_cast<unsigned char>(h[i] >> 24);
            out[4 * i + 1] = static_cast<unsigned char>(h[i] >> 16);
            out[4 * i + 2] = static_cast<unsigned char>(h[i] >> 8);
            out[4 * i + 3] = static_cast<unsigned char>(h[i]);
        }
    }
};

void hmacSha256(const std::vector<unsigned char> &key, const std::string &message,
                unsigned char out[32])
{
    unsigned char k[64] = {};
    if (key.size() > sizeof(k))
    {
        Sha256 kh;
        kh.update(key.data(), key.size());
        kh.finish(k);
    }
    else
    {
        std::memcpy(k, key.data(), key.size());
    }
    unsigned char ipad[64], opad[64];
    for (int i = 0; i < 64; i++)
    {
        ipad[i] = static_cast<unsigned char>(k[i] ^ 0x36);
        opad[i] = static_cast<unsigned char>(k[i] ^ 0x5c);
    }
    unsigned char inner[32];
    Sha256 in;
    in.update(ipad, sizeof(ipad));
    in.update(reinterpret_cast<const unsigned char *>(message.data()), message.size());
    in.finish(inner);
    Sha256 outer;
    outer.update(opad, sizeof(opad));
    outer.update(inner, sizeof(inner));
    outer.finish(out);
}

// The key's bytes; empty for a key that is not even-length hex.
std::vector<unsigned char> keyBytes(const std::string &hex)
{
    std::vector<unsigned char> out;
    if (hex.empty() || hex.size() % 2) return out;
    for (size_t i = 0; i < hex.size(); i += 2)
    {
        const int a = hexDigit(hex[i]), b = hexDigit(hex[i + 1]);
        if (a < 0 || b < 0) return {};
        out.push_back(static_cast<unsigned char>(a * 16 + b));
    }
    return out;
}

} // namespace

const std::string &processEvidenceKey()
{
    static const std::string key = newEvidenceKey();
    return key;
}

std::string evidenceToken(const std::string &keyHex, const std::string &kind,
                          const std::string &value)
{
    std::vector<unsigned char> key = keyBytes(keyHex);
    if (key.empty()) key = keyBytes(processEvidenceKey());
    std::string message = kind;
    message += '\0';
    message += value;
    unsigned char mac[32];
    hmacSha256(key, message, mac);
    return hexOf(mac, 8);
}

DeviceEvidence evidenceFrom(const logger::Identity &id, const std::string &keyHex)
{
    DeviceEvidence e;
    const std::pair<const char *, const std::string *> raw[] = {
        {"uuid", &id.uuid}, {"luid", &id.luid}, {"pci_bus", &id.pciBus}, {"registry", &id.registryId}};
    for (const auto &r : raw)
    {
        const std::string value = canonicalIdentifier(r.first, *r.second);
        if (!value.empty()) e.tokens[r.first] = evidenceToken(keyHex, r.first, value);
    }
    e.host = id.host;
    e.soc  = id.socNpu         ? toString(ProcessorKind::Npu)
           : id.socGpu         ? toString(ProcessorKind::Gpu)
           : id.socAccelerator ? toString(ProcessorKind::Accelerator)
                               : "";
    e.defaultGpu = id.defaultGpu;
    return e;
}

DeviceEvidence listingEvidence(const logger::Identity &id)
{
    return evidenceFrom(id, processEvidenceKey());
}

std::string currentEvidenceKey()
{
    const RunCheckpoint *run = RunCheckpoint::current();
    return run && !run->evidenceKey().empty() ? run->evidenceKey() : processEvidenceKey();
}

// ── Scrubbing a library's message ───────────────────────────────────────────

namespace {

bool isHex(char c) { return hexDigit(c) >= 0; }
bool isWordChar(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }

size_t hexRun(const std::string &s, size_t at)
{
    size_t n = 0;
    while (at + n < s.size() && isHex(s[at + n])) n++;
    return n;
}

// "0000:01:00.0", the domain 4 to 8 digits (nvidia-smi writes 8).
bool matchPci(const std::string &s, size_t at, size_t &len)
{
    const size_t d = hexRun(s, at);
    if (d < 4 || d > 8) return false;
    size_t i = at + d;
    if (i >= s.size() || s[i] != ':' || hexRun(s, i + 1) != 2) return false;
    i += 3;
    if (i >= s.size() || s[i] != ':' || hexRun(s, i + 1) != 2) return false;
    i += 3;
    if (i + 1 >= s.size() || s[i] != '.' || s[i + 1] < '0' || s[i + 1] > '7') return false;
    i += 2;
    if (i < s.size() && isWordChar(s[i])) return false;
    len = i - at;
    return true;
}

// 8-4-4-4-12 hex digits, or 32 together.
bool matchUuid(const std::string &s, size_t at, size_t &len, std::string &hex)
{
    static const size_t groups[] = {8, 4, 4, 4, 12};
    size_t i = at;
    hex.clear();
    bool dashed = true;
    for (size_t g = 0; g < 5 && dashed; g++)
    {
        if (hexRun(s, i) < groups[g]) { dashed = false; break; }
        hex += s.substr(i, groups[g]);
        i += groups[g];
        if (g < 4)
        {
            if (i >= s.size() || s[i] != '-') { dashed = false; break; }
            i++;
        }
    }
    if (dashed && (i >= s.size() || !isWordChar(s[i])))
    {
        len = i - at;
        return true;
    }
    if (hexRun(s, at) == 32 && (at + 32 >= s.size() || !isWordChar(s[at + 32])))
    {
        hex = s.substr(at, 32);
        len = 32;
        return true;
    }
    return false;
}

// "LUID=1234", "luid: 0x4d2", "registryID 4294969843": the number after a
// name, which is the identifier.
bool matchNamedNumber(const std::string &s, size_t at, const char *name, size_t &numAt,
                      size_t &numLen, std::uint64_t &value)
{
    const size_t n = std::strlen(name);
    if (at + n > s.size()) return false;
    for (size_t k = 0; k < n; k++)
        if (std::tolower(static_cast<unsigned char>(s[at + k])) != name[k]) return false;
    size_t i = at + n;
    if (i < s.size() && isWordChar(s[i]) && !(s[i] == '_' || std::isdigit((unsigned char)s[i])))
        return false;
    while (i < s.size() && (s[i] == '"' || s[i] == '=' || s[i] == ':' || s[i] == ' ' || s[i] == '_'))
        i++;
    const bool hex = i + 1 < s.size() && s[i] == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X');
    const size_t from = hex ? i + 2 : i;
    size_t j = from;
    while (j < s.size() && (hex ? isHex(s[j]) : std::isdigit(static_cast<unsigned char>(s[j])) != 0))
        j++;
    if (j == from || j - from > (hex ? 16u : 20u) || (j < s.size() && isWordChar(s[j])))
        return false;
    value = std::strtoull(s.substr(from, j - from).c_str(), nullptr, hex ? 16 : 10);
    if (!value) return false;
    numAt  = i;
    numLen = j - i;
    return true;
}

} // namespace

std::string scrubIdentifiers(const std::string &message)
{
    // Most lines hold nothing of the kind: leave them as they are, uncopied.
    bool maybe = false;
    for (char c : message)
        if (c == ':' || c == '-' || c == '=')
        {
            maybe = true;
            break;
        }
    if (!maybe && message.size() < 32) return message;

    const std::string key = currentEvidenceKey();
    auto token = [&](const char *kind, const std::string &canonical) {
        return std::string("<") + kind + " " + evidenceToken(key, kind, canonical) + ">";
    };
    std::string out;
    out.reserve(message.size());
    size_t i = 0;
    while (i < message.size())
    {
        const bool boundary = i == 0 || !isWordChar(message[i - 1]);
        if (boundary)
        {
            size_t len = 0, numAt = 0, numLen = 0;
            std::uint64_t value = 0;
            std::string hex;
            if (matchPci(message, i, len))
            {
                const std::string canonical = pciBusFromText(message.substr(i, len));
                out += canonical.empty() ? std::string("<pci_bus>") : token("pci_bus", canonical);
                i += len;
                continue;
            }
            if (matchUuid(message, i, len, hex))
            {
                out += token("uuid", lower(hex));
                i += len;
                continue;
            }
            const char *const named[][2] = {{"luid", "luid"}, {"registryid", "registry"},
                                            {"registry id", "registry"}};
            bool done = false;
            for (const auto &nm : named)
                if (matchNamedNumber(message, i, nm[0], numAt, numLen, value))
                {
                    out += message.substr(i, numAt - i);
                    out += token(nm[1], registryText(value));
                    i = numAt + numLen;
                    done = true;
                    break;
                }
            if (done) continue;
        }
        out += message[i++];
    }
    return out;
}

} // namespace xpupeak
