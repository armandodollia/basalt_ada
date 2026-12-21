// tests/models/museglimmer/adapter_test.cpp - what the Muse Glimmer adapter answers (CPU only): its architecture, its
// caches, its turn and tool tokens, its card modes and its --spec checks; with a pack (argument or
// BASALT_MUSEGLIMMER_PACK), the pack's metadata and geometry. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/prompt.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

}  // namespace

int main(int argc, char** argv) {
    {
        std::vector<mg::VisionCopy> copies{{nullptr, nullptr, 257}, {nullptr, nullptr, 1024}, {nullptr, nullptr, 256}};
        check(mg::place_vision_copies(copies, 255, 1024) == 513 && copies.size() == 2 &&
                  copies[0].offset == 256 && copies[1].offset == 768,
              "vision copies skip oversized weights, respect prompt alignment and allow an exact fit");
        check(mg::place_vision_copies(copies, 1025, 1024) == 0 && copies.empty(), "no space beyond prompt buffers");
    }
    {
        mg::Pack pack;
        auto& g = pack.geo;
        g.native = true;
        g.n_layers = 52, g.n_kv = 2, g.hd = 128, g.window = 2048, g.n_vocab = 202048;
        for (int i = 0; i < 52; ++i) g.swa.push_back(i % 4 != 3);
        for (uint64_t gran : {0ull, 2ull << 20}) {
            const auto plan = mg::kv_floor_shape(pack, mg::KvType::I8, 65536, 1, false, gran);
            check(mg::conversation_budget(pack, 65536, mg::KvType::I8, 1, false, gran) ==
                      plan.plan.conv(65536) + mg::kSessionGraphs, "GGUF placement covers full KV and graphs");
        }
    }
    const std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    check(a != nullptr, "make_adapter() returns an adapter");
    if (!a) return 1;
    check(std::strcmp(a->arch(), mg::kArch) == 0, "the adapter answers for museglimmer");
    check(std::strcmp(a->pretokenizer().name, "museglimmer") == 0 && a->pretokenizer().ignore_merges,
          "its own split, ignoring merges as the release's tokenizer.json sets it");
    const program::GpuModes m = a->gpu_modes();
    check(m.peer == 0 && m.split == 8 && m.tensor == 0 && m.split_main_first, "a split over up to 8 cards, the main card first");
    const model::KvFormats kf = a->kv_formats();
    check(kf.size() == 5 && kf[4].experimental && std::strcmp(kf[4].name, "zha") == 0 && std::strcmp(kf[0].name, "fp16") == 0 && std::strcmp(kf[1].name, "fp8") == 0 &&
              std::strcmp(kf[2].name, "int8") == 0 && std::strcmp(kf[3].name, "nvfp4") == 0,
          "fp16 by default, fp8, int8, nvfp4 or experimental zha on --kv");
    {
        program::CommonOptions o;
        o.kv = "zha";
        check(!a->finish_flags(o).has_value() && o.spec == 0 && o.suffix_draft == 0 && o.lossy.size() == 1,
              "ZHA is explicit, reports approximate attention and bypasses automatic drafting");
        o.spec_given = true;
        o.spec = 16;
        check(a->finish_flags(o).has_value(), "ZHA rejects explicit drafting");
        o.spec = 0;
        o.max_running = 2;
        check(a->finish_flags(o).has_value(), "ZHA rejects concurrent slots");
    }
    const model::TokenNames n = a->token_names();
    check(n.eos.size() == 2 && n.eos[0] == "<|eot|>" && n.eos[1] == "<|end_of_text|>", "a reply ends on <|eot|>, not <|eom|>");
    check(n.turn == "<|start|>" && n.reply_role == "assistant" && n.system_role == "system", "the Atem turn and roles");
    check(n.image_pad == "<|patch|>" && n.video_pad == "<|video|>", "the media placeholders");
    const program::grammar::ToolForm tf = a->tool_form();
    check(tf.trigger == "<atem:function_calls>" && tf.text_end == "</atem:parameter>",
          "the Atem call form names its trigger and raw-value close");
    check(tf.call_join == "<|eom|><|start|>assistant to=" && tf.call_join_end == "<|message|>",
          "a later call is a message of its own, after <|eom|>");
    check(a->max_slots() > 1, "slots");
    {
        program::CommonOptions o;   // no pack: no drafter, so --spec falls back to plain decode
        o.spec = 16, o.spec_given = true;
        check(!a->finish_flags(o).has_value() && o.spec == 0, "--spec 16 without a drafter turns off");
        o.kv = "nvfp4";
        check(!a->finish_flags(o).has_value() && o.kv == "nvfp4", "--kv nvfp4 is taken");
        o.kv = "k8v5";
        check(a->finish_flags(o).has_value(), "an unknown --kv is refused");
        o.kv = "int8", o.spec = 99;
        check(a->finish_flags(o).has_value(), "--spec past the widest window is refused");
    }
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    if (!pack.empty()) {
        core::ModelFile file;
        std::string err;
        if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
            std::printf("FAIL: %s: %s\n", pack.c_str(), err.c_str());
            ++g_failures;
        } else {
            const GgufFile gg(pack);
            check(mg::validate_meta(gg).empty(), "the pack's metadata validates");
            const model::ModelDesc d = mg::describe_meta(gg);
            check(d.arch == "museglimmer" && d.n_layers == 52 && d.n_embd == 6656 && d.n_vocab == 202048,
                  "the pack's geometry: 52 layers, 6656 wide, 202048 tokens");
            const auto* kv = file.meta().get("gguf_kv");
            const auto* native = kv ? kv->get("museglimmer.native_gguf") : nullptr;
            if (native && native->b) {
                mg::Pack p;
                check(mg::open_pack(pack, p, err), "open the native pack for placement");
                if (const uint64_t extra = mg::vision_room(p, true, false)) {
                    const uint64_t prompt = mg::PromptPath::bytes(p.geo, false);
                    const uint64_t keep = mg::conversation_budget(p, 65536, mg::KvType::I8, 1, false, 2ull << 20);
                    std::vector<mg::VisionCopy> copies;
                    for (const auto& [name, t] : p.tensors)
                        if (name.starts_with("blk.") && t.shape.size() == 2) copies.push_back({nullptr, nullptr, t.bytes});
                    const uint64_t used = mg::place_vision_copies(copies, prompt, prompt + extra);
                    check(used && used <= extra, "native projection cache fits inside the vision allowance");
                    uint64_t end = prompt;
                    for (const auto& c : copies) {
                        check(c.offset >= end && c.offset % 256 == 0, "nonoverlapping, aligned projection");
                        end = c.offset + c.bytes;
                    }
                    check(end <= prompt + extra, "projection copies end inside vision workspace");
                    std::printf("vision beyond prompt %llu bytes, 64K int8 KV with graphs %llu bytes\n",
                                (unsigned long long) extra, (unsigned long long) keep);
                }
            }
            const int block = gg.get("museglimmer.dflash.block_size") ? 16 : 0;
            const int automatic = native && native->b ? 0 : block;
            program::CommonOptions o;
            o.model = pack;
            check(!a->finish_flags(o).has_value() && o.spec == automatic && a->planned_spec(o) == automatic,
                  "native GGUF defaults to plain decode, other packs use the available drafter");
            o.spec = 16, o.spec_given = true;
            check(!a->finish_flags(o).has_value() && o.spec == block && a->planned_spec(o) == block,
                  "explicit --spec 16 uses the drafter when present");
        }
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
