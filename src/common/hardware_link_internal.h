#ifndef XPUPEAK_HARDWARE_LINK_INTERNAL_H
#define XPUPEAK_HARDWARE_LINK_INTERNAL_H

// What the files behind include/common/hardware_link.h share.
// hardware_link.cpp is the linker, and hardware_link_identity.cpp the
// identifiers it links by.

#include <string>

namespace xpupeak {

int hexDigit(char c);   // -1 for a character that is none
std::string withoutHexPrefix(const std::string &s);

} // namespace xpupeak

#endif // XPUPEAK_HARDWARE_LINK_INTERNAL_H
