// src/models/hy4flash/f32_read_matrices.hpp - the pack tensors the hy4flash kernels read as raw f32 through F(),
// and the loader conversion that makes a quantized copy of one readable. Shared by model.cpp and its regression
// test, so the predicate under test is the one the loader runs. Header-only, no CUDA.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/ggml/ggml.h"

#include <cstdint>
#include <string_view>

namespace basalt::models::hy4flash::f32_read {

// F() casts the tensor's device pointer to float with no type check, so a blob stored in a block format would be
// read past its end as if it were the longer f32. Suffixes only: `blk.<l>.` varies by layer. A new F() consumer
// that a pack may store quantized is added here; a tensor not listed is never converted.
inline constexpr std::string_view kHcAttnFn = "hc_attn_fn.weight";
inline constexpr std::string_view kHcFfnFn = "hc_ffn_fn.weight";
inline constexpr std::string_view kIndexerProj = "indexer.proj.weight";

inline bool ends_with(std::string_view s, std::string_view suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}
inline bool layer_tensor(std::string_view name) { return name.rfind("blk.", 0) == 0; }

/// `blk.<l>.hc_attn_fn.weight` / `blk.<l>.hc_ffn_fn.weight`: the hyper-connection function matrices. The global
/// `output_hc_fn.weight` is not one of them.
inline bool is_hc_fn(std::string_view name) {
    return layer_tensor(name) && (ends_with(name, kHcAttnFn) || ends_with(name, kHcFfnFn));
}
/// `blk.<l>.indexer.proj.weight`: the indexer projection of a sparse layer.
inline bool is_indexer_proj(std::string_view name) { return layer_tensor(name) && ends_with(name, kIndexerProj); }

/// Every tensor the engine reads as f32 through F().
inline bool is_f32_read(std::string_view name) { return is_hc_fn(name) || is_indexer_proj(name); }

inline constexpr int kTypeF32 = 0;   // ggml's F32 (ggml.h lists the quantized types only)

/// What the loader does with an f32-read tensor stored as `type`: Copy leaves the bytes as they are (f32 already),
/// a conversion dequantizes the blob to f32 on its way to the device, and `unsupported` is a type no conversion
/// knows: the loader fails closed on it rather than reading the blob raw.
struct Decision { core::Conv conv; bool unsupported; };

inline Decision decide(std::string_view name, int type) {
    if (!is_f32_read(name) || type == kTypeF32) return {core::Conv::Copy, false};
    if (type == GGML_TYPE_Q8_0) return {core::Conv::Q8_0ToF32, false};
    if (type == GGML_TYPE_IQ2_S) return {core::Conv::Iq2SToF32, false};
    return {core::Conv::Copy, true};
}

}  // namespace basalt::models::hy4flash::f32_read
