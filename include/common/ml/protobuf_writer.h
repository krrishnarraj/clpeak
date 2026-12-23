#ifndef XPUPEAK_ML_PROTOBUF_WRITER_H
#define XPUPEAK_ML_PROTOBUF_WRITER_H

// Minimal protobuf wire-format writer, for the models written by hand: ONNX's
// ModelProto (src/onnx/onnx_model.cpp) and Core ML's Model
// (src/coreml/coreml_model.cpp).  Everything they need is varints (wire type 0)
// and length-delimited fields (wire type 2).

#include <cstddef>
#include <cstdint>
#include <string>

namespace xpupeak
{

// One message, its bytes in `b`.
struct Pb
{
  std::string b;

  void varint(uint64_t v)
  {
    while (v >= 0x80)
    {
      b.push_back((char)(0x80 | (v & 0x7f)));
      v >>= 7;
    }
    b.push_back((char)v);
  }
  void tag(int field, int wire) { varint(((uint64_t)field << 3) | wire); }

  void vint(int field, uint64_t v)
  {
    tag(field, 0);
    varint(v);
  }
  // A string, bytes or a message already written.
  void str(int field, const std::string &s) { raw(field, s.data(), s.size()); }
  void raw(int field, const void *p, size_t n)
  {
    tag(field, 2);
    varint(n);
    b.append(static_cast<const char *>(p), n);
  }
};

} // namespace xpupeak

#endif // XPUPEAK_ML_PROTOBUF_WRITER_H
