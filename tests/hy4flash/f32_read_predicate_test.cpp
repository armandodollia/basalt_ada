// tests/hy4flash/f32_read_predicate_test.cpp - the production predicate (f32_read_matrices.hpp, as model.cpp calls
// it): every f32-read matrix of a pack that stores it quantized gets the conversion its type needs, the f32 ones are
// left alone, a tensor that is not read through F() is never converted, and a type no conversion knows fails closed.
// Shares the header with the loader on purpose.
#include "models/hy4flash/f32_read_matrices.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::core;
using namespace basalt::models::hy4flash::f32_read;

static int fails = 0;
static void check(bool ok, const char* what) { if (!ok) { std::printf("FAIL %s\n", what); ++fails; } }

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // the indexer projections of every layer: a quantized one converts, the shape's bytes come out whole
    int hit = 0;
    for (int l = 0; l < 64; ++l) {
        const std::string n = "blk." + std::to_string(l) + ".indexer.proj.weight";
        const auto d = decide(n, GGML_TYPE_Q8_0);
        check(d.conv == Conv::Q8_0ToF32 && !d.unsupported, "indexer.proj Q8_0 dequantizes");
        check(is_f32_read(n), "is_f32_read: indexer.proj");
        ++hit;
    }
    check(hit == 64, "every layer's indexer.proj");
    check(kIndexerProj.size() == 19, "the indexer.proj suffix");
    check(ends_with("blk.0.indexer.proj.weight", kIndexerProj), "ends_with exact");
    check(!ends_with("blk.0.indexer.proj.weigh", kIndexerProj), "ends_with rejects a truncated suffix");

    // the hyper-connection function matrices: attn as Q8_0, ffn as IQ2_S
    for (int l = 0; l < 42; ++l) {
        const std::string a = "blk." + std::to_string(l) + ".hc_attn_fn.weight", f = "blk." + std::to_string(l) + ".hc_ffn_fn.weight";
        check(decide(a, GGML_TYPE_Q8_0).conv == Conv::Q8_0ToF32, "hc_attn_fn Q8_0 dequantizes");
        check(decide(f, GGML_TYPE_IQ2_S).conv == Conv::Iq2SToF32, "hc_ffn_fn IQ2_S dequantizes");
        check(decide(f, GGML_TYPE_Q8_0).conv == Conv::Q8_0ToF32, "hc_ffn_fn Q8_0 dequantizes too");
        check(decide(a, GGML_TYPE_IQ2_S).conv == Conv::Iq2SToF32, "hc_attn_fn IQ2_S dequantizes too");
    }

    // a tensor that is not read through F() is never converted, whatever its type
    const int any_type[] = {GGML_TYPE_Q8_0, GGML_TYPE_IQ2_S, GGML_TYPE_Q4_K, kTypeF32};
    for (const char* n : {"blk.0.indexer.attn_k.weight", "blk.0.indexer.attn_q_b.weight", "blk.0.indexer_compressor_gate.weight",
                          "blk.0.attn_norm.weight", "blk.0.hc_attn_scale.weight", "blk.0.hc_attn_base.weight", "blk.0.hc_ffn_scale.weight",
                          "blk.0.attn_sinks.weight", "blk.0.exp_probs_b.bias", "blk.1.engram_gate.weight", "blk.1.ffn_routed_up.weight",
                          "blk.0.attn_q_a.weight", "blk.0.ffn_gate_inp.weight", "token_embd.weight", "output.weight",
                          "per_layer_token_embd.weight", "indexer.proj.weight", "hc_attn_fn.weight"})
        for (int ty : any_type) {
            const auto d = decide(n, ty);
            check(d.conv == Conv::Copy && !d.unsupported, "a tensor outside F() is left alone");
            check(!is_f32_read(n), n);
        }
    // the global output_hc_fn is f32 and not a layer tensor: not ours even by name
    check(!is_f32_read("output_hc_fn.weight"), "output_hc_fn not f32-read");

    // a pack that stores these f32: nothing to do
    check(decide("blk.0.indexer.proj.weight", kTypeF32).conv == Conv::Copy, "f32 indexer.proj untouched");
    check(decide("blk.0.hc_ffn_fn.weight", kTypeF32).conv == Conv::Copy, "f32 hc_ffn_fn untouched");

    // fail closed: a type no conversion knows would be read raw past its end
    const int unknown_type[] = {GGML_TYPE_Q5_0, GGML_TYPE_Q6_K, GGML_TYPE_Q8_1, GGML_TYPE_MXFP4, GGML_TYPE_NVFP4, -1, 99};
    for (int ty : unknown_type) {
        const auto d = decide("blk.0.indexer.proj.weight", ty);
        check(d.conv == Conv::Copy && d.unsupported, "an unknown f32-read type fails closed");
    }

    // the geometry model.cpp asserts against: whole blocks, and the f32 the bytes become
    check(conv_unit(Conv::Q8_0ToF32) == 34 && conv_unit(Conv::Iq2SToF32) == 82, "block sizes 34 and 82");
    check(conv_out_bytes(Conv::Q8_0ToF32, 1536 * 34) == 3072 * 16 * 4, "indexer.proj Q8_0: 1536 blocks -> 49152 f32");
    check(conv_out_bytes(Conv::Q8_0ToF32, 3072 * 34) == 12288 * 8 * 4, "hc_attn_fn Q8_0: 3072 blocks -> 98304 f32");
    check(conv_out_bytes(Conv::Iq2SToF32, 384 * 82) == 12288 * 8 * 4, "hc_ffn_fn IQ2_S: 384 blocks -> 98304 f32");
    check(conv_out_bytes(Conv::Iq2SToF32, 34) == 0, "a Q8_0-sized blob is no IQ2_S block");
    check(conv_out_bytes(Conv::Q8_0ToF32, 82) == 2 * 128, "two Q8_0 blocks in 82 bytes: not whole IQ2_S either way");

    if (fails == 0) std::printf("f32_read_predicate_test: ok\n");
    return fails ? 1 : 0;
}
