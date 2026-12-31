#ifndef XPUPEAK_FLOAT_FORMATS_H
#define XPUPEAK_FLOAT_FORMATS_H

// The narrow number formats the ML runtimes' models store -- fp16, bfloat16,
// float8 E4M3FN and E5M2 -- to and from fp32, bit for bit, and the integer
// mix their operand values come from.  The ONNX Runtime, Core ML and LiteRT
// backends write every model byte and every accuracy reference with these,
// so a format rounds the same way in all three.
//
// Narrowing rounds to nearest, ties to even, and keeps subnormals and the
// sign of zero.  fp16 and bfloat16 have infinity and keep it.  The float8
// converters saturate: anything past the largest finite value, infinity
// included, becomes that value (448 for E4M3FN, 57344 for E5M2), so a weight
// divided by a scale that rounded small lands on the top code rather than on
// a NaN.  NaN stays NaN.  Widening is exact.

#include <cstdint>
#include <cstring>
#include <initializer_list>

// AArch64 converts fp32 <-> fp16 in one instruction (fcvt: round to nearest
// even, subnormals kept), which the fills lean on: a phone rounds a
// 64M-element constant to half in the time the bit-level routine takes for a
// fraction of it.  The two agree to the bit -- the routine is the same
// rounding spelt out, and halfConversionsAgree() checks it -- and the routine
// stays as the other platforms' path and the definition.
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
#define XPUPEAK_HALF_IN_HARDWARE 1
#else
#define XPUPEAK_HALF_IN_HARDWARE 0
#endif

namespace xpupeak
{

namespace detail
{

inline uint32_t floatBits(float f)
{
  uint32_t x;
  std::memcpy(&x, &f, 4);
  return x;
}

inline float bitsFloat(uint32_t x)
{
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

// A finite fp32 magnitude `a` (its bits, sign clear) rounded to nearest even
// into a format with `manBits` mantissa bits and exponent bias `bias`: the
// code without its sign, exponent field above the mantissa.  A rounding carry
// moves into the exponent, and a code past the format's largest is the
// caller's to saturate or make infinite.
inline uint32_t roundToNarrow(uint32_t a, int manBits, int bias)
{
  const uint32_t rawExp = a >> 23;
  const uint32_t man = a & 0x7fffffu;
  // An fp32 subnormal has no implicit one and the first normal's exponent.
  const int32_t exp = (int32_t)(rawExp ? rawExp : 1u) - 127 + bias;
  uint32_t code, rem, half;
  if (exp >= 1)
  {
    const int drop = 23 - manBits;
    code = ((uint32_t)exp << manBits) | (man >> drop);
    rem = man & ((1u << drop) - 1u);
    half = 1u << (drop - 1);
  }
  else
  {
    // Below the format's smallest normal: the implicit one shifts down into
    // the mantissa, and the code is a subnormal, zero, or the smallest normal
    // it rounds up into.
    const uint32_t full = rawExp ? (man | 0x800000u) : man;
    const uint32_t shift = (uint32_t)(23 - manBits + 1 - exp);
    if (shift > 24)
      return 0;   // under half the smallest subnormal
    code = full >> shift;
    rem = full & ((1u << shift) - 1u);
    half = 1u << (shift - 1);
  }
  if (rem > half || (rem == half && (code & 1u)))
    code++;
  return code;
}

} // namespace detail

// ---- fp16 -----------------------------------------------------------------

// The bit-level conversions: the definition, and every platform's path but
// AArch64's.  A NaN comes back quiet.
inline uint16_t floatToHalfBits(float f)
{
  const uint32_t x = detail::floatBits(f);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t a = x & 0x7fffffffu;
  if (a >= 0x7f800000u)
    return (uint16_t)(sign | 0x7c00u | (a > 0x7f800000u ? 0x200u : 0u));
  const uint32_t code = detail::roundToNarrow(a, 10, 15);
  return (uint16_t)(sign | (code < 0x7c00u ? code : 0x7c00u));
}

inline float halfBitsToFloat(uint16_t h)
{
  const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t man = h & 0x3ffu;
  if (exp == 31)
    return detail::bitsFloat(sign | 0x7f800000u | (man << 13));
  if (exp != 0)
    return detail::bitsFloat(sign | ((exp + 112u) << 23) | (man << 13));
  if (man == 0)
    return detail::bitsFloat(sign);
  // Subnormal: normalise.
  uint32_t e = 113;
  while (!(man & 0x400u))
  {
    man <<= 1;
    e--;
  }
  return detail::bitsFloat(sign | (e << 23) | ((man & 0x3ffu) << 13));
}

inline uint16_t floatToHalf(float f)
{
#if XPUPEAK_HALF_IN_HARDWARE
  const __fp16 h = (__fp16)f;
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
#else
  return floatToHalfBits(f);
#endif
}

inline float halfToFloat(uint16_t h)
{
#if XPUPEAK_HALF_IN_HARDWARE
  __fp16 v;
  std::memcpy(&v, &h, 2);
  return (float)v;
#else
  return halfBitsToFloat(h);
#endif
}

// Whether the hardware conversions agree with the bit-level ones: every fp16
// code widened, and every float with a rounding case narrowed -- one per 2^10
// codes across the whole range plus the halfway points, which covers the
// subnormal band and the overflow edge.  NaN payloads are the hardware's own.
// True where there is no hardware path.
inline bool halfConversionsAgree()
{
#if XPUPEAK_HALF_IN_HARDWARE
  for (uint32_t h = 0; h < 0x10000u; h++)
  {
    const float a = halfToFloat((uint16_t)h), b = halfBitsToFloat((uint16_t)h);
    if (std::memcmp(&a, &b, 4) != 0 && !(a != a && b != b))
      return false;
  }
  for (uint32_t i = 0; i < (1u << 22); i++)
  {
    const uint32_t x = i << 10;
    for (uint32_t y : {x, x + 0x1000u, x + 0x1fffu, x + 0x2000u})
    {
      const float f = detail::bitsFloat(y);
      if (f != f)
        continue;
      if (floatToHalf(f) != floatToHalfBits(f))
        return false;
    }
  }
#endif
  return true;
}

// ---- bfloat16 -------------------------------------------------------------

// The top half of an fp32, rounded.  A NaN keeps its top payload bits and
// comes back quiet, so no rounding carry can turn it into infinity.
inline uint16_t floatToBf16(float f)
{
  uint32_t x = detail::floatBits(f);
  if ((x & 0x7f800000u) == 0x7f800000u)
    return (uint16_t)((x >> 16) | ((x & 0x7fffffu) ? 0x40u : 0u));
  x += 0x7fffu + ((x >> 16) & 1u);
  return (uint16_t)(x >> 16);
}

inline float bf16ToFloat(uint16_t b) { return detail::bitsFloat((uint32_t)b << 16); }

// ---- float8 ---------------------------------------------------------------

// E4M3FN: bias 7, three mantissa bits, no infinity; exponent 15 with
// mantissa 7 is the only NaN, so 0x7e (448) is the largest finite code.
inline uint8_t floatToFp8E4M3(float f)
{
  const uint32_t x = detail::floatBits(f);
  const uint32_t sign = (x >> 24) & 0x80u;
  const uint32_t a = x & 0x7fffffffu;
  if (a > 0x7f800000u)
    return (uint8_t)(sign | 0x7fu);
  const uint32_t code = a == 0x7f800000u ? 0x7eu : detail::roundToNarrow(a, 3, 7);
  return (uint8_t)(sign | (code < 0x7eu ? code : 0x7eu));
}

inline float fp8E4M3ToFloat(uint8_t v)
{
  const uint32_t sign = ((uint32_t)v & 0x80u) << 24;
  const uint32_t exp = (v >> 3) & 0xfu;
  const uint32_t man = v & 0x7u;
  if (exp == 15 && man == 7)
    return detail::bitsFloat(sign | 0x7fc00000u);
  if (exp != 0)
    return detail::bitsFloat(sign | ((exp + 120u) << 23) | (man << 20));
  const float mag = (float)man * 0.001953125f;   // subnormal: man * 2^-9
  return sign ? -mag : mag;
}

// E5M2: fp16's exponent with two mantissa bits; 0x7b (57344) is the largest
// finite code.
inline uint8_t floatToFp8E5M2(float f)
{
  const uint32_t x = detail::floatBits(f);
  const uint32_t sign = (x >> 24) & 0x80u;
  const uint32_t a = x & 0x7fffffffu;
  if (a > 0x7f800000u)
    return (uint8_t)(sign | 0x7eu);
  const uint32_t code = a == 0x7f800000u ? 0x7bu : detail::roundToNarrow(a, 2, 15);
  return (uint8_t)(sign | (code < 0x7bu ? code : 0x7bu));
}

inline float fp8E5M2ToFloat(uint8_t v) { return halfBitsToFloat((uint16_t)((uint16_t)v << 8)); }

// ---- operand values -------------------------------------------------------

// A 32-bit integer mix (lowbias32): every input bit moves about half the
// output bits, so an element of a constant is a pure function of its indices
// and a seed -- the same bytes on every platform, in any fill order, on any
// number of threads.
inline uint32_t hash32(uint32_t h)
{
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  h ^= h >> 16;
  return h;
}

} // namespace xpupeak

#endif // XPUPEAK_FLOAT_FORMATS_H
