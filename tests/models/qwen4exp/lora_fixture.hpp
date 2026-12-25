// tests/models/qwen4exp/lora_fixture.hpp - helpers shared by the three --lora logic tests: writing real safetensors
// bytes, bf16 payloads, synthetic int8 projections, and an independent reference merge written from the documented
// conventions (converter i8_quantize for the arithmetic, model_sections gdn_index for the order) rather than from
// lora_internal.hpp's code.  Host only: nothing here touches a card.
#pragma once

#include "models/qwen4exp/load/lora_internal.hpp"

#include "basalt/kernels/bf16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace basalt::tests::lora_fixture {

using basalt::models::qwen4exp::lora_internal::Entry;

// ---- writing a real safetensors file: 8-byte LE header length, JSON header, then the tensors' bytes in order.

struct TensorSpec {
    std::string name;
    std::string dtype = "BF16";
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;   // little-endian payload
};

inline bool write_safetensors(const std::string& path, const std::vector<TensorSpec>& tensors,
                              const std::string* metadata_json, std::string& err) {
    std::string hdr = "{";
    if (metadata_json != nullptr && !metadata_json->empty()) hdr += "\"__metadata__\":" + *metadata_json + ",";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const TensorSpec& t = tensors[i];
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) hdr += (d ? "," : "") + std::to_string(t.shape[d]);
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
        off += t.bytes.size();
        if (i + 1 < tensors.size()) hdr += ",";
    }
    hdr += "}";
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "cannot write '" + path + "'";
        return false;
    }
    const uint64_t len = hdr.size();
    char lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = (char)((len >> (8 * i)) & 0xFF);
    f.write(lb, 8);
    f.write(hdr.data(), (std::streamoff) hdr.size());
    for (const TensorSpec& t : tensors) f.write(reinterpret_cast<const char*>(t.bytes.data()), (std::streamoff) t.bytes.size());
    if (!f) {
        err = "cannot finish writing '" + path + "'";
        return false;
    }
    return true;
}

inline bool write_safetensors(const std::string& path, const std::vector<TensorSpec>& tensors,
                              const char* metadata_json, std::string& err) {
    if (metadata_json == nullptr) return write_safetensors(path, tensors, (const std::string*) nullptr, err);
    const std::string md(metadata_json);   // lives through the call below
    return write_safetensors(path, tensors, &md, err);
}

// ---- bf16 payloads: what a PEFT file holds and what the merge decodes.

inline std::vector<uint8_t> bf16_payload(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint16_t h = basalt::kernels::bf16_from_f32(vals[i]);
        out[2 * i] = (uint8_t)(h & 0xFF);
        out[2 * i + 1] = (uint8_t)(h >> 8);
    }
    return out;
}

// ---- synthetic int8 projections: deterministic codes and row scales to merge into.

inline void synth_projection(int64_t in, int64_t out, uint32_t seed, std::vector<uint8_t>& codes,
                             std::vector<float>& scales) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> code(-60, 60);
    std::uniform_real_distribution<float> scale(0.004f, 0.05f);
    codes.assign((size_t) out * (size_t) in, 0);
    scales.resize((size_t) out);
    for (int64_t j = 0; j < out; ++j) {
        for (int64_t c = 0; c < in; ++c) codes[(size_t) j * in + (size_t) c] = (uint8_t)(int8_t) code(rng);
        scales[(size_t) j] = scale(rng);
    }
}

// Small integer A/B values: exact in bf16, so the file's bytes round-trip and the merge's f32 arithmetic stays tidy.
inline std::vector<float> small_matrix(int64_t rows, int64_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> v(-4, 4);
    std::vector<float> out((size_t) rows * (size_t) cols);
    for (float& x : out) x = (float) v(rng);
    return out;
}

// ---- the independent reference merge: same documented conventions as the engine's, computed in double precision.
// row_src/col_src map a stored row/column to the checkpoint one it reads through (null: identity - the caller builds
// them from the spec formula when a test exercises a permutation).  q_out receives each element's w/s BEFORE rounding,
// so a mismatch can be checked against the ties-to-even boundary instead of taken at face value.

inline void ref_merge(int64_t in, int64_t out, int64_t rank, double lora_scale, const float* a, const float* b,
                      const std::vector<int64_t>* row_src, const std::vector<int64_t>* col_src,
                      std::vector<uint8_t>& codes, std::vector<float>& scales, std::vector<double>* q_out) {
    for (int64_t j = 0; j < out; ++j) {
        const int64_t src = row_src != nullptr ? (*row_src)[(size_t) j] : j;
        std::vector<double> w((size_t) in);
        for (int64_t c = 0; c < in; ++c)
            w[(size_t) c] = (double)(int8_t) codes[(size_t) j * in + (size_t) c] * (double) scales[(size_t) j];
        const float* brow = b + (size_t) src * rank;
        for (int64_t kk = 0; kk < rank; ++kk) {
            const double bv = brow[kk];
            if (bv == 0.0f) continue;
            const double scaled = bv * lora_scale;
            const float* arow = a + (size_t) kk * in;
            for (int64_t c = 0; c < in; ++c) {
                const int64_t ac = col_src != nullptr ? (*col_src)[(size_t) c] : c;
                w[(size_t) c] += scaled * (double) arow[(size_t) ac];
            }
        }
        double amax = 0.0;
        for (int64_t c = 0; c < in; ++c) amax = std::fmax(amax, std::fabs(w[(size_t) c]));
        const double s = amax / 127.0;
        scales[(size_t) j] = (float) s;
        int8_t* crow = reinterpret_cast<int8_t*>(codes.data() + (size_t) j * in);
        if (s > 0.0) {
            for (int64_t c = 0; c < in; ++c) {
                const double q = w[(size_t) c] / s;
                if (q_out != nullptr) (*q_out)[(size_t) j * in + (size_t) c] = q;
                double r = std::rint(q);
                r = std::fmin(std::fmax(r, -127.0), 127.0);
                crow[c] = (int8_t)(int) r;
            }
        } else {
            std::memset(crow, 0, (size_t) in);
            if (q_out != nullptr)
                for (int64_t c = 0; c < in; ++c) (*q_out)[(size_t) j * in + (size_t) c] = 0.0;
        }
    }
}

// ---- comparing a production merge against the reference.

struct DiffReport {
    int64_t mismatches = 0;       // elements whose code differs at all
    int64_t worst_delta = 0;      // largest |Δcode| among them
    int64_t unexplained = 0;      // mismatches that are not ±1 on a near-tie boundary with agreeing scales
    double worst_scale_rel = 0.0; // largest relative scale difference
};

// A mismatch is explained when it moves the code by exactly one step, its w/s sat within 5e-4 of a rounding
// boundary (f32 against the reference's f64 can flip those), and the row's scale agrees to 1e-3 - anything else is
// a real disagreement between the two implementations.
inline DiffReport compare_merged(const std::vector<uint8_t>& prod_codes, const std::vector<float>& prod_scales,
                                 const std::vector<uint8_t>& ref_codes, const std::vector<float>& ref_scales,
                                 int64_t in, const std::vector<double>* q_ref) {
    DiffReport r;
    for (size_t i = 0; i < prod_codes.size(); ++i) {
        const int64_t pc = (int8_t) prod_codes[i], rc = (int8_t) ref_codes[i];
        if (pc == rc) continue;
        ++r.mismatches;
        const int64_t d = std::abs((int) pc - (int) rc);
        r.worst_delta = std::max(r.worst_delta, d);
        const int64_t j = (int64_t)(i / (size_t) in);
        const double scale_rel = ref_scales[(size_t) j] == 0.0f
                                     ? (prod_scales[(size_t) j] == 0.0f ? 0.0 : 1.0)
                                     : std::fabs((double) prod_scales[(size_t) j] - (double) ref_scales[(size_t) j]) /
                                               (double) ref_scales[(size_t) j];
        bool near_tie = false;
        if (q_ref != nullptr && i < q_ref->size()) {
            // the distance from a half-integer is what matters: |frac(q) - 0.5| small means the rounding boundary sits under it
            const double frac = std::fabs((*q_ref)[i] - std::floor((*q_ref)[i]));
            near_tie = std::fabs(frac - 0.5) < 5e-4;
        }
        if (!(d == 1 && near_tie && scale_rel < 1e-3)) ++r.unexplained;
    }
    for (size_t j = 0; j < prod_scales.size(); ++j) {
        const double rs = ref_scales[j], ps = prod_scales[j];
        const double rel = rs == 0.0 ? (ps == 0.0 ? 0.0 : 1.0) : std::fabs(ps - rs) / rs;
        r.worst_scale_rel = std::fmax(r.worst_scale_rel, rel);
    }
    return r;
}

// The spec formula for one stored position above `first` (model_sections gdn_index), written here from the document
// rather than imported from lora_internal.hpp: block_source(b) = (b % k) * (v / k) + b / k.
inline int64_t spec_gdn_src(int64_t pos, int64_t first, int64_t v_heads, int64_t k_heads, int64_t head_dim) {
    if (pos < first) return pos;
    const int64_t b = (pos - first) / head_dim;
    const int64_t lane = (pos - first) % head_dim;
    const int64_t src_head = (b % k_heads) * (v_heads / k_heads) + b / k_heads;
    return first + src_head * head_dim + lane;
}

}  // namespace basalt::tests::lora_fixture