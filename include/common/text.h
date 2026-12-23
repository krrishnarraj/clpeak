#ifndef XPUPEAK_TEXT_H
#define XPUPEAK_TEXT_H

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

// What several files do to a piece of text, each once.  How a memory or a
// clock reads is the presenter's (device_text.h), and an identifier's form the
// linker's (hardware_link.h).

namespace xpupeak {

// Without the spaces, tabs and line ends at either end.
std::string trimmed(const std::string &s);
// A row without the spaces that pad its last column.
std::string trimmedEnd(const std::string &row);

std::string lower(std::string s);

bool startsWith(std::string_view s, std::string_view prefix);
// Whether `s` is something and then `tail`: a file named ".json" has a name
// and no extension.
bool endsWith(std::string_view s, std::string_view tail);
// `s` less `tail`, or `s` as it is where it does not end with it.
std::string withoutEnd(const std::string &s, std::string_view tail);

// The parts that are not empty, with `sep` between them.
std::string joined(const std::vector<std::string> &parts, const char *sep = ", ");

// "1 core", "10 cores".
std::string counted(std::size_t n, const std::string &unit);

// The columns a terminal gives a UTF-8 string, one per code point: the
// presenter's " · " is four bytes and three columns.
std::size_t columns(const std::string &s);
// Spaces after it, up to `width` columns.
std::string padded(const std::string &s, std::size_t width);

// Two lower-case hex digits a byte.
std::string hexOf(const unsigned char *bytes, std::size_t n);

} // namespace xpupeak

#endif  // XPUPEAK_TEXT_H
