#ifdef ENABLE_CPU

#include "cpu_peak.h"
#include <common/common.h>
#include "cpu_kernels.h"
#include "compute_common.h"

// Crypto/hash throughput tests (Category::Crypto): AES-128 encrypt, SHA-256 /
// SHA-512 compression, CRC32-C.
// These measure the dedicated crypto pipes in GB/s -- the kernels' opsPerIter
// is the byte count per outer iteration, so the shared emitCompute() math
// lands directly in GB/s.  Kernel bodies live in kernels/crypto_compute.h;
// per-ISA variants (e.g. AES-NI vs VAES-512) come from kernelMenu() like the
// compute tests.  The unit is "bps"; the category is the family's (crypto).

using xpupeak_cpu::kernelMenu;

int CpuPeak::runCryptoAes(benchmark_config_t &cfg)
{
  emitVariants(*this, {"bps",
                       "How many bytes per second the CPU's dedicated AES "
                       "instructions encrypt -- the ceiling for disk encryption and "
                       "HTTPS traffic."},
               kernelMenu().aes, "no AES instructions on this CPU", cfg);
  return 0;
}

int CpuPeak::runCryptoSha256(benchmark_config_t &cfg)
{
  emitVariants(*this, {"bps",
                       "How many bytes per second the CPU hashes with SHA-256, the "
                       "fingerprint function behind signatures, integrity checks and "
                       "git-style content addressing."},
               kernelMenu().sha256, "no SHA-256 instructions on this CPU", cfg);
  return 0;
}

int CpuPeak::runCryptoSha512(benchmark_config_t &cfg)
{
  // Arm only.  XpuPeak has no kernel for the x86 SHA512 extension
  // (Arrow/Lunar Lake), so x86 runs no sha512 test rather than a permanent
  // skip about XpuPeak itself -- as Arm runs no int16 dot test.
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  (void)cfg;
#else
  emitVariants(*this, {"bps",
                       "How many bytes per second the CPU hashes with SHA-512, the "
                       "wider member of the same family.  Only Arm cores have an "
                       "instruction for it today."},
               kernelMenu().sha512, "no SHA-512 instruction path on this CPU", cfg);
#endif
  return 0;
}

int CpuPeak::runCryptoCrc32c(benchmark_config_t &cfg)
{
  emitVariants(*this, {"bps",
                       "How many bytes per second the CPU checksums with CRC32-C, "
                       "the corruption check storage and network stacks run over "
                       "every block and packet."},
               kernelMenu().crc32c, "no hardware CRC32 instruction on this CPU", cfg);
  return 0;
}

#endif // ENABLE_CPU
