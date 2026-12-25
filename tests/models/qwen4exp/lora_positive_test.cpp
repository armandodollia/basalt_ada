// tests/models/qwen4exp/lora_positive_test.cpp - --lora's happy path, end to end without a card: a real PEFT-style
// safetensors file on disk is parsed (owned metadata), its wrapped checkpoint keys map onto the pack's canonical
// tensors at the right layers, rank/alpha resolve from the header or from the sibling adapter_config.json exactly as
// PEFT saves them, and every merge - attention (unpermuted), gated delta net rows above `first`, shared-expert column
// permutation included - agrees with an independent double-precision reference. Host only.
#include "lora_fixture.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/core/model_file.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace li = basalt::models::qwen4exp::lora_internal;
namespace fx = basalt::tests::lora_fixture;
namespace fs = std::filesystem;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// the test geometry: k=2 key heads, 4 value heads of dim 8 - small enough to hold in a test, shaped like the model's
static constexpr int64_t K = 2, V = 4, D = 8;
static constexpr int64_t RANK = 4;
static constexpr double SCALE = 2.0;   // alpha 8 over rank 4

// one merge through the production code and through the reference, compared element-wise.
static void merged_vs_reference(const std::string& what, int64_t in, int64_t out, const std::vector<float>& a,
                                const std::vector<float>& b, li::Perm perm, int64_t first,
                                const std::vector<int64_t>* row_src, const std::vector<int64_t>* col_src) {
    std::vector<uint8_t> codes;
    std::vector<float> scales;
    fx::synth_projection(in, out, 1234u + (uint32_t)(in * 31 + out), codes, scales);

    std::vector<uint8_t> prod_codes = codes;
    std::vector<float> prod_scales = scales;
    li::merge_rows(in, out, RANK, (float) SCALE, a.data(), b.data(), perm, first, K, V, D, col_src, prod_codes.data(),
                   prod_scales.data());

    std::vector<uint8_t> ref_codes = codes;
    std::vector<float> ref_scales = scales;
    std::vector<double> q_ref((size_t) out * (size_t) in);
    fx::ref_merge(in, out, RANK, SCALE, a.data(), b.data(), row_src, col_src, ref_codes, ref_scales, &q_ref);

    const fx::DiffReport r = fx::compare_merged(prod_codes, prod_scales, ref_codes, ref_scales, in, &q_ref);
    check(r.unexplained == 0 && r.worst_delta <= 1,
          what + ": every mismatch explained (" + std::to_string(r.mismatches) + " of " + std::to_string(out * in) +
              ", worst step " + std::to_string(r.worst_delta) + ")");
    check(r.worst_scale_rel < 1e-3, what + ": row scales agree with the reference (worst rel " +
                                       std::to_string(r.worst_scale_rel) + ")");

    // and the merge is not a no-op: some code moved
    bool changed = false;
    for (size_t i = 0; i < codes.size(); ++i)
        if (prod_codes[i] != codes[i]) { changed = true; break; }
    check(changed, what + ": the delta actually moved codes");
}

// decode a tensor's BF16 bytes out of the parsed file, as apply_lora does.
static std::vector<float> decoded(const std::vector<uint8_t>& buf, uint64_t data_base, const li::Entry& e) {
    const uint16_t* raw = reinterpret_cast<const uint16_t*>(buf.data() + data_base + (size_t) e.begin);
    const size_t n = (size_t)(e.end - e.begin) / 2;
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = basalt::bf16_to_fp32(raw[i]);
    return out;
}

int main() {
    const fs::path dir = fs::temp_directory_path() / "basalt_lora_positive_test";
    std::filesystem::remove_all(dir);
    fs::create_directories(dir);

    // ---- a real PEFT-shaped checkpoint: wrapped keys, string rank/alpha in the header's metadata. One tensor per
    // stored order the engine merges: attention (None), GDN rows above `first` (Rows), shared-expert columns (Cols).
    const std::vector<float> a_q = fx::small_matrix(RANK, 16, 11);       // blk.3.attn_q        [out=8][in=16]
    const std::vector<float> b_q = fx::small_matrix(8, RANK, 12);
    const std::vector<float> a_kv = fx::small_matrix(RANK, 16, 21);      // blk.5.attn_qkv     [out=64][in=16]
    const std::vector<float> b_kv = fx::small_matrix(64, RANK, 22);
    const std::vector<float> a_out = fx::small_matrix(RANK, 32, 31);     // blk.7.ssm_out      [out=8][in=32]
    const std::vector<float> b_out = fx::small_matrix(8, RANK, 32);

    const fs::path wrapped = dir / "adapter_model.safetensors";
    std::string err;
    check(fx::write_safetensors(wrapped.string(), {
              {"base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight", "BF16", {RANK, 16}, fx::bf16_payload(a_q)},
              {"base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight", "BF16", {8, RANK}, fx::bf16_payload(b_q)},
              {"model.layers.5.linear_attn.in_proj_qkv.lora_A", "BF16", {RANK, 16}, fx::bf16_payload(a_kv)},
              {"model.layers.5.linear_attn.in_proj_qkv.lora_B", "BF16", {64, RANK}, fx::bf16_payload(b_kv)},
              {"base_model.model.model.layers.7.linear_attn.out_proj.lora_A.weight", "BF16", {RANK, 32}, fx::bf16_payload(a_out)},
              {"base_model.model.model.layers.7.linear_attn.out_proj.lora_B.weight", "BF16", {8, RANK}, fx::bf16_payload(b_out)},
          },
          "{\"format\":\"pt\",\"rank\":\"4\",\"alpha\":\"8\"}", err),
          "the PEFT-shaped file writes");

    std::vector<uint8_t> buf;
    check(li::read_file(wrapped.string(), buf, err), "the file reads");
    std::map<std::string, li::Entry> entries;
    uint64_t data_base = 0;
    basalt::core::Json metadata;   // owned by the caller
    check(li::parse_safetensors(buf, entries, data_base, metadata, err), "the safetensors header parses");

    int64_t rank = 0;
    double alpha = 0;
    check(li::resolve_rank_alpha(wrapped.string(), metadata, rank, alpha, err) && rank == 4 && alpha == 8,
          "rank/alpha resolve from the header's string metadata (4/8)");

    // ---- a fractional lora_alpha survives end to end: PEFT writes whatever it was configured with, and the scale is
    // alpha / rank in floating point. Both statement forms must arrive untruncated.
    for (const char* md_json : {"{\"rank\":\"4\",\"alpha\":12.5}", "{\"rank\":\"4\",\"alpha\":\"12.5\"}"}) {
        const fs::path frac = dir / (std::string(md_json).find(":12.5}") != std::string::npos ? "frac_num.safetensors"
                                                                                              : "frac_str.safetensors");
        check(fx::write_safetensors(frac.string(), {{"t", "BF16", {2}, {0x00, 0x3F, 0x00, 0x3F}}}, md_json, err),
              std::string("the fractional-alpha file writes: ") + md_json);
        std::vector<uint8_t> fbuf;
        std::map<std::string, li::Entry> fentries;
        uint64_t fdb = 0;
        basalt::core::Json fmd;
        check(li::read_file(frac.string(), fbuf, err) && li::parse_safetensors(fbuf, fentries, fdb, fmd, err),
              std::string("it parses: ") + md_json);
        int64_t fr = 0;
        double fa = 0;
        check(li::resolve_rank_alpha(frac.string(), fmd, fr, fa, err) && fr == 4 && fa == 12.5,
              std::string("alpha resolves as written, not truncated (12.5): ") + md_json);
    }

    std::map<std::string, li::LoraPair> pairs;
    check(li::collect_pairs(entries, 48, pairs, err), "every mappable tensor is collected");
    const li::LoraPair* pq = nullptr;
    const li::LoraPair* pkv = nullptr;
    const li::LoraPair* po = nullptr;
    for (const auto& kv : pairs) {
        if (kv.second.canonical == "blk.3.attn_q.weight") pq = &kv.second;
        if (kv.second.canonical == "blk.5.attn_qkv.weight") pkv = &kv.second;
        if (kv.second.canonical == "blk.7.ssm_out.weight") po = &kv.second;
    }
    check(pairs.size() == 3 && pq && pkv && po,
          "the wrapped and the bare keys map onto blk.3.attn_q / blk.5.attn_qkv / blk.7.ssm_out");
    if (!pq || !pkv || !po) {
        std::printf("FAILED\n");
        return 1;   // everything below needs the three pairs
    }
    check(pq->layer == 3 && pq->rule->perm == li::Perm::None && !pq->rule->gdn_first, "q_proj: layer 3, unpermuted");
    check(pq->a_key == "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight" &&
              pq->b_key == "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight",
          "the pair keeps the file's own (wrapped) key names");
    check(pkv->layer == 5 && pkv->rule->perm == li::Perm::Rows && pkv->rule->gdn_first,
          "in_proj_qkv: layer 5, rows permuted above first=2*k*d");
    check(pkv->a_key == "model.layers.5.linear_attn.in_proj_qkv.lora_A", "the bare key is recognized as-is");
    check(po->layer == 7 && po->rule->perm == li::Perm::Cols, "out_proj: layer 7, columns permuted");

    // the pack side agrees: shapes and byte sizes against projections of the right dimensions, and each stored order
    // matches the geometry.
    {
        const li::Entry& ae = entries.at(pq->a_key);
        const li::Entry& be = entries.at(pq->b_key);
        check(li::pair_tensors_ok(pq->canonical, ae, be, 16, 8, RANK, err), "attn_q's A/B fit [8][16] at rank 4");
        int64_t first = -1;
        check(li::gdn_order_ok(*pq->rule, K, V, D, 8, 16, first, err) && first == 0, "attn_q needs no stored order");
    }
    {
        const li::Entry& ae = entries.at(pkv->a_key);
        const li::Entry& be = entries.at(pkv->b_key);
        check(li::pair_tensors_ok(pkv->canonical, ae, be, 16, 64, RANK, err), "attn_qkv's A/B fit [64][16] at rank 4");
        int64_t first = -1;
        check(li::gdn_order_ok(*pkv->rule, K, V, D, 64, 16, first, err) && first == 2 * K * D,
              "attn_qkv's stored rows agree with the geometry (first=32)");
    }
    {
        const li::Entry& ae = entries.at(po->a_key);
        const li::Entry& be = entries.at(po->b_key);
        check(li::pair_tensors_ok(po->canonical, ae, be, 32, 8, RANK, err), "ssm_out's A/B fit [8][32] at rank 4");
        int64_t first = -1;
        check(li::gdn_order_ok(*po->rule, K, V, D, 8, 32, first, err) && first == 0, "ssm_out's columns agree (first=0)");
    }

    // the merges themselves: production against the independent reference, each through its stored order.
    {
        const std::vector<float> a = decoded(buf, data_base, entries.at(pq->a_key));
        const std::vector<float> b = decoded(buf, data_base, entries.at(pq->b_key));
        check(a == a_q && b == b_q, "the file's BF16 bytes decode back to the values written");
        merged_vs_reference("attn_q (unpermuted)", 16, 8, a, b, li::Perm::None, 0, nullptr, nullptr);
    }
    {
        const std::vector<float> a = decoded(buf, data_base, entries.at(pkv->a_key));
        const std::vector<float> b = decoded(buf, data_base, entries.at(pkv->b_key));
        std::vector<int64_t> row_src(64);
        for (int64_t j = 0; j < 64; ++j) row_src[(size_t) j] = fx::spec_gdn_src(j, 2 * K * D, V, K, D);
        merged_vs_reference("attn_qkv (GDN rows above first)", 16, 64, a, b, li::Perm::Rows, 2 * K * D, &row_src, nullptr);
    }
    {
        const std::vector<float> a = decoded(buf, data_base, entries.at(po->a_key));
        const std::vector<float> b = decoded(buf, data_base, entries.at(po->b_key));
        std::vector<int64_t> col_src(32);
        for (int64_t c = 0; c < 32; ++c) col_src[(size_t) c] = fx::spec_gdn_src(c, 0, V, K, D);
        merged_vs_reference("ssm_out (GDN columns)", 32, 8, a, b, li::Perm::Cols, 0, nullptr, &col_src);
    }

    // ---- what PEFT itself saves: the header says only {"format": "pt"} and r/lora_alpha live in the sibling
    // adapter_config.json. The same file must resolve through that config instead.
    const fs::path bare = dir / "save_pretrained_model.safetensors";
    check(fx::write_safetensors(bare.string(), {
              {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", "BF16", {RANK, 16}, fx::bf16_payload(a_q)},
              {"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", "BF16", {8, RANK}, fx::bf16_payload(b_q)},
          },
          "{\"format\":\"pt\"}", err),
          "a save_pretrained-shaped file writes");
    {
        std::ofstream cfg(dir / "adapter_config.json");
        cfg << R"({"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj"], "use_rslora": false})";
    }
    {
        std::vector<uint8_t> buf2;
        std::map<std::string, li::Entry> entries2;
        uint64_t db2 = 0;
        basalt::core::Json md2;
        check(li::read_file(bare.string(), buf2, err) && li::parse_safetensors(buf2, entries2, db2, md2, err),
              "the config-shaped file parses");
        int64_t r2 = 0;
        double al2 = 0;
        check(li::resolve_rank_alpha(bare.string(), md2, r2, al2, err) && r2 == 8 && al2 == 16,
              "rank/alpha resolve from the sibling adapter_config.json (8/16)");
    }

    // ---- identity words for a merge snapshot: the same bytes under different effective configurations must not share one.
    {
        const li::AppliedAdapter snap{0x9A7B5C3D2E1Fu, 8, 16};
        li::AppliedAdapter other = snap;
        other.alpha = 32;   // same file bytes, different effective alpha: the config beside it said so
        const std::string w = li::applied_adapter_words(snap);
        check(w.rfind("lora ", 0) == 0 && w.find("rank 8 alpha 16") != std::string::npos,
              "the words carry the snapshot's hash and effective configuration");
        check(li::applied_adapter_words(other) != w, "different effective configurations get different identities");
        check(li::applied_adapter_words(snap) == w, "the same snapshot always yields the same words");
        li::AppliedAdapter frac = snap;
        frac.alpha = 12.5;   // a fractional alpha reaches the identity exactly as written
        check(li::applied_adapter_words(frac).find("alpha 12.5") != std::string::npos,
              "the words carry a fractional alpha untruncated");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}