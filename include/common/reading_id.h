#ifndef XPUPEAK_READING_ID_H
#define XPUPEAK_READING_ID_H

// A reading's id, spelled from its dims: `fp16 acc_fp16`, `fp8_e4m3 2:4`,
// `L1 ST`, `DRAM x8`, `rgba32f`, `int8_qdq`, `int4_weight kv2048`.  The
// words are the vocabulary's, never typed beside the dim that says the same,
// so one measurement has one name on every backend and a reading's id cannot
// say what its dims do not.  An id is informational: a reader never parses
// it, and the measure key does the comparing.
//
// An id names what tells a reading apart from the others of its test, which
// each call site knows and says by the keys it passes; what every reading
// shares is on the test and its title.  A variant dim is named only where
// two readings of the test differ by it, never where its value is a race's
// winner or the size a ladder peaked at.  Two readings of one test whose
// dims are equal cannot be spelled apart, which is the dims' fault -- a
// missing dim or a duplicate row -- never a word's to paper over.

#include <common/run_document.h>
#include <common/vocabulary.h>

#include <cctype>
#include <cstdlib>
#include <string>
#include <vector>

namespace xpupeak
{

// A format's word: its data type's (`fp16`, `fp8_e4m3`, `nvfp4`).  The ML
// backends' readings add the dims of a mixed format, which take the word
// the three share for it --
//
//   narrow weights against wider activations   int8_weight, int4_weight,
//                                              fp8_weight, fp4_weight
//   integer activations and weights, QDQ'd     int8_qdq
//   int16 activations against int8 weights     int16x8
//   the KV cache narrower than the arithmetic  int8_kv
//
// -- built from `dtype`, `weights`, `quant` and `kv`, so a block reading on
// one of them divides by a gemm reading on another.  A weight type is named
// by its kind and width alone (fp8_e4m3 weights are `fp8_weight`): the
// encoding is the dim's to say, and so is how the weights are scaled:
// `quant` is a variant dim, and sixteen levels found through a table are
// four bits a weight as blocked int4's are, so Core ML's lookup-table
// weights are `int4_weight` too, their `quant: lut` the form that won.
// Only `qdq`, which narrows the arithmetic as well, changes the word.
// Weights as wide as the data type are not narrow weights but another
// encoding of the same width -- a GPU GEMM's fp8 E5M2 against E4M3, a
// matrix tile's bf16 against fp16 -- and take the data type's word, the
// weights again the dim's to say.  Empty for a reading with no data type.
inline std::string formatWord(const Dims &d)
{
    auto text = [&](Dim key) {
        const DimValue *v = d.find(toString(key));
        return v ? v->str() : std::string();
    };
    // A word's width in bits: its first number (fp8_e4m3 8, bf16 16, int4
    // 4, mxfp4 4), or 0 for a word with none.
    auto widthOf = [](const std::string &word) {
        const size_t at = word.find_first_of("0123456789");
        return at == std::string::npos ? 0 : std::atoi(word.c_str() + at);
    };
    const std::string dtype = text(Dim::Dtype);
    const std::string weights = text(Dim::Weights);
    const std::string quant = text(Dim::Quant);
    const std::string kv = text(Dim::Kv);
    const bool qdq = quant == dim::toString(dim::Quant::Qdq);
    if (!weights.empty())
    {
        if (qdq)  // both operands integer, the weights the narrower: int16x8
        {
            const size_t bits = weights.find_first_of("0123456789");
            return dtype + "x" + (bits == std::string::npos ? weights : weights.substr(bits));
        }
        if (quant.empty() && widthOf(dtype) > 0 && widthOf(weights) >= widthOf(dtype))
            return dtype;
        return weights.substr(0, weights.find('_')) + "_weight";
    }
    if (!kv.empty())
        return kv + "_kv";
    DType t;
    if (qdq && fromString(dtype, t) && isInteger(t))
        return dtype + "_" + quant;
    return dtype;
}

// The id of a reading whose dims are `d`: each key of `named` that `d`
// carries, joined by one space in one order whatever the call site's --
// format, accumulator, sparsity, operation, where the data was, phase and
// context, pattern and contention, width, chains and in flight, form, tile
// and problem size, scope (kOrder).  `Dim::Dtype` stands for the format
// (formatWord).  How each key is written:
//
//   acc                    acc_<type>, and nothing at the default of the
//                          reading's `family` (a Benchmark's flag; with
//                          none, the usual accumulator of its data type)
//   level                  in capitals: L1, SLC, DRAM
//   working_set            <n>mb, or <n>kb under a whole MiB
//   context                s<n> in prefill, kv<n> in decode, by `phase`
//   width, chains,
//   in_flight              x<n>
//   problem_size           n<n>
//   scope                  ST (a core), MT (the device)
//   the rest               its word: 2:4, copy, conv1x1, rgba32f, h2d, sdpa
inline std::string readingId(const Dims &d, const std::vector<Dim> &named,
                             const std::string &family = std::string())
{
    static const Dim kOrder[] = {
        Dim::Dtype, Dim::Acc, Dim::Sparsity,
        Dim::Op, Dim::Layer, Dim::Workload,
        Dim::PixelFormat, Dim::Level, Dim::WorkingSet, Dim::Direction, Dim::Memory,
        Dim::Phase, Dim::Context,
        Dim::Pattern, Dim::Contention,
        Dim::Width, Dim::Chains, Dim::InFlight,
        Dim::Form, Dim::Tile, Dim::ProblemSize,
        Dim::Scope,
    };
    auto value = [&](Dim key) { return d.find(toString(key)); };
    auto number = [](const DimValue &v) { return std::to_string((long long)v.number); };
    std::string id;
    for (Dim key : kOrder)
    {
        bool wanted = false;
        for (Dim n : named)
            wanted = wanted || n == key;
        if (!wanted)
            continue;
        std::string word;
        if (key == Dim::Dtype)
            word = formatWord(d);
        else if (const DimValue *v = value(key))
        {
            switch (key)
            {
            // At its default an accumulator names nothing, as a result does
            // not write it: `fp16 acc_fp16` beside `fp16`.
            case Dim::Acc:
            {
                const DimValue *dtype = value(Dim::Dtype);
                if (v->str() != dimDefaultFor(toString(Dim::Acc), family, dtype ? dtype->str() : ""))
                    word = "acc_" + v->str();
                break;
            }
            case Dim::Level:
                word = v->str();
                for (char &c : word)
                    c = (char)std::toupper((unsigned char)c);
                break;
            case Dim::WorkingSet:
            {
                const long long bytes = (long long)v->number;
                word = bytes % (1ll << 20) == 0 ? std::to_string(bytes >> 20) + "mb"
                                                : std::to_string(bytes >> 10) + "kb";
                break;
            }
            case Dim::Context:
            {
                const DimValue *phase = value(Dim::Phase);
                const bool decode = phase && phase->str() == dim::toString(dim::Phase::Decode);
                word = (decode ? "kv" : "s") + number(*v);
                break;
            }
            case Dim::Width:
            case Dim::Chains:
            case Dim::InFlight: word = "x" + number(*v); break;
            case Dim::ProblemSize: word = "n" + number(*v); break;
            case Dim::Scope: word = v->str() == dim::toString(dim::Scope::Core) ? "ST" : "MT"; break;
            default: word = v->str(); break;
            }
        }
        if (word.empty())
            continue;
        if (!id.empty())
            id += ' ';
        id += word;
    }
    return id;
}

} // namespace xpupeak

#endif // XPUPEAK_READING_ID_H
