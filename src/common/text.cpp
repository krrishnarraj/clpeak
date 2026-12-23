#include <common/text.h>

#include <cctype>

namespace xpupeak {

std::string trimmed(const std::string &s)
{
    const char *ws = " \t\r\n";
    const size_t b = s.find_first_not_of(ws);
    if (b == std::string::npos) return "";
    return s.substr(b, s.find_last_not_of(ws) - b + 1);
}

std::string trimmedEnd(const std::string &row)
{
    return row.substr(0, row.find_last_not_of(' ') + 1);
}

std::string lower(std::string s)
{
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool startsWith(std::string_view s, std::string_view prefix)
{
    return s.substr(0, prefix.size()) == prefix;
}

bool endsWith(std::string_view s, std::string_view tail)
{
    return s.size() > tail.size() && s.substr(s.size() - tail.size()) == tail;
}

std::string withoutEnd(const std::string &s, std::string_view tail)
{
    return endsWith(s, tail) ? s.substr(0, s.size() - tail.size()) : s;
}

std::string joined(const std::vector<std::string> &parts, const char *sep)
{
    std::string out;
    for (const std::string &p : parts)
    {
        if (p.empty()) continue;
        if (!out.empty()) out += sep;
        out += p;
    }
    return out;
}

std::string counted(std::size_t n, const std::string &unit)
{
    return std::to_string(n) + " " + unit + (n == 1 ? "" : "s");
}

std::size_t columns(const std::string &s)
{
    size_t n = 0;
    for (unsigned char c : s)
        if ((c & 0xC0) != 0x80) n++;
    return n;
}

std::string padded(const std::string &s, std::size_t width)
{
    const size_t n = columns(s);
    return n >= width ? s : s + std::string(width - n, ' ');
}

std::string hexOf(const unsigned char *bytes, std::size_t n)
{
    static const char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(n * 2);
    for (size_t i = 0; i < n; i++)
    {
        out += digits[bytes[i] >> 4];
        out += digits[bytes[i] & 0xf];
    }
    return out;
}

} // namespace xpupeak
