// src/models/qwen4exp/load/lora.cpp - --lora: merge a PEFT-style LoRA safetensors file into the pack's int8-row
// dense projections at start (see lora.hpp).  This file is the device I/O around the arithmetic in
// lora_internal.hpp; everything order- and value-related lives there so it can be tested without a card.
//
// The requantization rule is the converter's (checkpoint_tensors.py i8_quantize): one FP32 scale per row - the row's
// amax / 127 stored as float32 - and codes rounded against that stored scale to nearest with ties to even, clamped
// to +/-127; a zero scale's codes are zero. The delta lands on the DEQUANTIZED int8 rows rather than on the original
// checkpoint weights: every base weight sits exactly on a code, so a change under half a step of its row leaves that
// code unchanged and the adapter does not show up there (a large adapter moves nearly everything; the merge logs the
// share of codes it changed). Non-finite A/B weights are refused before anything lands, as the converter refuses them.
//
// The order convention is the converter's too (model_sections.py gdn_index): above `first`, GGUF position p holds
// checkpoint row/col first + block_source((p - first) / d) * d + (p - first) % d, where
// block_source(b) = (b % k_heads) * (v_heads / k_heads) + b / k_heads.  The converter stores attn_qkv's value rows
// (first = 2*k*d, the q and k channels ahead of them), attn_gate's rows and ssm_out's columns in that order, while
// a LoRA's A/B matrices are in checkpoint order - so the merge reads each targeted row or column through this map.
// The geometry is the model's own (ModelGeometry's GDN fields, which the converter reads as linear_num_key_heads /
// linear_num_value_heads / linear_key_head_dim); a pack whose stored order disagrees with it is refused by name.
//
// rank/alpha come from the file: PEFT-style safetensors metadata first ("rank"/"alpha", numbers or strings, alpha
// kept as written - fractional included), and - because save_pretrained writes those only into the sibling
// adapter_config.json, its header saying just {"format": "pt"} - that config beside the file when the header lacks a
// usable pair.  rslora and DoRA adapters are refused, as is any config setting per-module alpha_pattern/rank_pattern:
// v1 merges B @ A * alpha / rank with one whole-number rank and nothing else.
//
// The merge runs on the host: each tensor's codes and scales come off the device, every row is dequantized, the
// delta B @ A scaled by alpha / rank is added, and the row is requantized by the rule above; results go back in
// place.  Rows are independent and each element's sum runs over the rank in one fixed order, so a merge is
// bit-identical whatever the thread count.
#include "lora.hpp"

#include "lora_internal.hpp"

#include "basalt/core/conversation_store.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {

using namespace lora_internal;

bool apply_lora(const std::string& path, basalt::core::WeightTable& wt, const basalt::core::ModelGeometry& g,
                std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<uint8_t> buf;
    if (!read_file(path, buf, err)) return false;

    std::map<std::string, Entry> entries;
    uint64_t data_base = 0;
    basalt::core::Json metadata;   // owned: the parse copies what it finds
    if (!parse_safetensors(buf, entries, data_base, metadata, err)) {
        err = path + ": " + err;
        return false;
    }

    int64_t rank = 0;
    double alpha = 0;   // as written: fractional lora_alpha scales the delta exactly
    if (!resolve_rank_alpha(path, metadata, rank, alpha, err)) return false;
    const float lora_scale = (float)((double) alpha / (double) rank);

    std::map<std::string, LoraPair> pairs;
    if (!collect_pairs(entries, g.n_layers, pairs, err)) {
        // the file's own key names lead most refusals; "holds no mappable LoRA tensors" is about the whole file
        if (err == "holds no mappable LoRA tensors") err = path + ": " + err;
        return false;
    }

    // The loader's queued reads may still be in flight when this runs; one sync before anything moves.
    cudaDeviceSynchronize();

    size_t merged = 0;
    uint64_t bytes_moved = 0;
    uint64_t codes_total = 0, codes_changed = 0;   // how much of the int8 mass the adapters actually moved
    for (const auto& kv : pairs) {
        const LoraPair& pr = kv.second;
        const Entry& ae = entries.at(pr.a_key);
        const Entry& be = entries.at(pr.b_key);

        const basalt::core::WeightRef* ref = wt.find(pr.canonical);
        if (ref == nullptr) {
            err = pr.canonical + " (" + pr.a_key + "): the pack has no such tensor";
            return false;
        }
        if (ref->i8 == nullptr || ref->i8_scales == nullptr) {
            err = pr.canonical + ": is not served from an int8 copy (native GGUF blocks or absent); --lora v1 merges "
                  "only the pack's int8 projections";
            return false;
        }

        const int64_t in = ref->ne0, out = ref->ne1;
        if (!pair_tensors_ok(pr.canonical, ae, be, in, out, rank, err)) return false;

        // The permuted tensors' stored order must match the model's own GDN geometry, or the merge would read the
        // wrong rows or columns.
        int64_t first = 0;
        if (!gdn_order_ok(*pr.rule, g.ssm_k_heads, g.ssm_v_heads, g.ssm_state_size, out, in, first, err)) {
            err = pr.canonical + ": " + err;
            return false;
        }

        // Its bytes off the device, merged on the host, back in place.
        std::vector<uint8_t> codes((size_t) out * (size_t) in);
        std::vector<float> scales((size_t) out);
        if (cudaMemcpy(codes.data(), ref->i8, codes.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(scales.data(), ref->i8_scales, scales.size() * sizeof(float), cudaMemcpyDeviceToHost) !=
                cudaSuccess) {
            err = pr.canonical + ": reading its int8 copy off the device failed";
            return false;
        }

        const uint16_t* a_raw = reinterpret_cast<const uint16_t*>(buf.data() + data_base + ae.begin);
        const uint16_t* b_raw = reinterpret_cast<const uint16_t*>(buf.data() + data_base + be.begin);
        std::vector<float> a_f32((size_t) rank * (size_t) in), b_f32((size_t) out * (size_t) rank);
        for (size_t i = 0; i < a_f32.size(); ++i) a_f32[i] = basalt::bf16_to_fp32(a_raw[i]);
        for (size_t i = 0; i < b_f32.size(); ++i) b_f32[i] = basalt::bf16_to_fp32(b_raw[i]);

        // The converter refuses non-finite weights before storing them; a NaN or Inf here would otherwise requantize
        // to code -127 or an Inf row scale instead of stopping the start.
        if (!finite_ok(pr.canonical, a_f32.data(), a_f32.size(), err) ||
            !finite_ok(pr.canonical, b_f32.data(), b_f32.size(), err)) return false;

        std::vector<int64_t> col_src;
        if (pr.rule->perm == Perm::Cols) {
            col_src.resize((size_t) in);
            for (int64_t c = 0; c < in; ++c) col_src[(size_t) c] = gdn_src(c, 0, g.ssm_v_heads, g.ssm_k_heads, g.ssm_state_size);
        }

        std::vector<uint8_t> orig_codes = codes;   // what the rows held before their deltas landed

        merge_rows(in, out, rank, lora_scale, a_f32.data(), b_f32.data(), pr.rule->perm, first, g.ssm_k_heads,
                   g.ssm_v_heads, g.ssm_state_size, pr.rule->perm == Perm::Cols ? &col_src : nullptr, codes.data(),
                   scales.data());

        for (size_t i = 0; i < codes.size(); ++i)
            if (codes[i] != orig_codes[i]) ++codes_changed;
        codes_total += codes.size();

        void* d_codes = (void*) ref->i8;
        void* d_scales = (void*) ref->i8_scales;
        if (cudaMemcpy(d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_scales, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            err = pr.canonical + ": writing its merged copy back to the device failed";
            return false;
        }
        bytes_moved += codes.size() + scales.size() * sizeof(float);
        ++merged;
    }

    // Everything the merge wrote must be visible before any graph captures or reads these matrices.
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "the merged copies did not settle on the device";
        return false;
    }

    // The identity of what was consumed: the hash of exactly these bytes plus the effective rank and alpha, so the
    // disk conversation store names the weights merged here rather than whatever sits at the path when it is queried.
    applied_adapter().emplace(AppliedAdapter{basalt::core::conversation_store_hash(buf.data(), buf.size(), 2), rank,
                                             alpha});

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info("basalt lora",
                      "merged %zu LoRA A/B pairs (rank %lld, alpha %s, scale %.4f) into their int8 projections: "
                      "%.1f%% of the merged codes changed (%.0f MiB moved, %.1f s)",
                      merged, (long long) rank, num_to_words(alpha).c_str(), (double) lora_scale,
                      codes_total ? 100.0 * (double) codes_changed / (double) codes_total : 0.0,
                      (double) bytes_moved / 1048576.0, secs);
    return true;
}

}  // namespace basalt::models::qwen4exp