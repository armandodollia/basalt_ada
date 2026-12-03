#include "context.hpp"

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <memory>

namespace basalt::models::qwen4exp::generate {
namespace {

using basalt::core::is_qsa_layer;

bool cuda_ok(cudaError_t status, std::string& err) {
    if (status == cudaSuccess) return true;
    err = cudaGetErrorString(status);
    return false;
}

struct Visit {
    int layer;
    int state_layer;
    int pass;
};

class ExpertScratch {
public:
    explicit ExpertScratch(Context& context) : parts(context.ss->k * context.g->n_embd) {}
    ~ExpertScratch() {
        if (plan_) cudaFree(plan_);
        if (activation_) cudaFree(activation_);
        if (grouped_) cudaFree(grouped_);
    }
    ExpertScratch(const ExpertScratch&) = delete;
    ExpertScratch& operator=(const ExpertScratch&) = delete;

    bool init(Context& context) {
        if (!context.drive->d.host_res) return true;
        const auto& geometry = *context.g;
        auto& err = *context.err;
        return cuda_ok(cudaMalloc(reinterpret_cast<void**>(&plan_), sizeof(host_plan_)), err) &&
               cuda_ok(cudaMalloc(&activation_, basalt::kernels::native_q8_1_bytes(static_cast<int>(geometry.n_embd))), err) &&
               cuda_ok(cudaMalloc(&grouped_, basalt::kernels::native_expert_scratch_bytes(context.ss->k, geometry.n_ff)), err);
    }

    bool merge_cached(Context& context, int layer, cudaStream_t stream) {
        if (!plan_) return true;
        const auto& geometry = *context.g;
        const auto* slots = context.drive->d.host_res + layer * geometry.n_expert;
        const auto& cache = *context.xcache;
        int groups = 0;
        for (int route = 0; route < context.ss->k; ++route) {
            const int expert = context.db->h_ids[route];
            const int slot = slots[expert];
            if (slot < 0) continue;
            host_plan_.ptr[groups] = reinterpret_cast<unsigned long long>(cache.device_slot(slot));
            host_plan_.start[groups] = groups;
            host_plan_.dst[groups++] = route;
        }
        if (groups == 0) return true;
        host_plan_.counts[0] = host_plan_.counts[1] = host_plan_.start[groups] = groups;
        if (!cuda_ok(cudaMemcpyAsync(plan_, &host_plan_, sizeof(host_plan_), cudaMemcpyHostToDevice, stream), *context.err))
            return false;

        const auto& format = basalt::kernels::cpu::expert_layout().fmt[layer];
        const auto layout = basalt::kernels::native_expert_layout(format.gu_type, format.d_type, format.n_embd,
                                                                 format.n_ff, 0, format.up_type);
        basalt::kernels::native_quantize_q8_1(context.ss->block.mixed, activation_, static_cast<int>(geometry.n_embd), 1, stream);
        basalt::kernels::native_expert_grouped(layout, plan_->ptr, plan_->start, plan_->counts, plan_->dst, plan_->tok,
                                             context.ss->k, context.ss->k, activation_, grouped_, *context.d_parts, stream, groups);
        return true;
    }

    std::vector<float> parts;
private:
    basalt::kernels::DmPlan host_plan_{};
    basalt::kernels::DmPlan* plan_ = nullptr;
    void* activation_ = nullptr;
    void* grouped_ = nullptr;
};

std::vector<Visit> visits(const core::ModelGeometry& geometry, const loop::Checkpoint& checkpoint) {
    std::vector<Visit> order;
    for (int layer = 0; layer < checkpoint.core_end; ++layer) order.push_back({layer, layer, 0});
    int extra = static_cast<int>(geometry.n_layers);
    for (int pass = 1; pass < checkpoint.passes; ++pass)
        for (int layer = checkpoint.core_start; layer < checkpoint.core_end; ++layer)
            order.push_back({layer, extra++, pass});
    for (int layer = checkpoint.core_end; layer < geometry.n_layers; ++layer) order.push_back({layer, layer, 0});
    return order;
}

bool run_layer(Context& context, const Visit& visit, int64_t position, ExpertScratch& experts) {
    const auto& geometry = *context.g;
    auto& state = *context.ss;
    auto& drive = *context.drive;
    auto& err = *context.err;
    const auto stream = static_cast<cudaStream_t>(*context.main_cs);
    const int64_t physical = visit.layer;
    const int64_t state_layer = visit.state_layer;
    core::gdn_point_at(geometry, state_layer, state);
    const int64_t qsa_index = is_qsa_layer(geometry, state_layer) ? state_layer / geometry.qsa_interval : state.qsa_primary();
    const auto& checkpoint = *context.loop_checkpoint;
    const bool in_coda = physical >= checkpoint.core_end && physical < checkpoint.core_end + checkpoint.coda_layers;
    const loop::Layer adapter{visit.pass || in_coda ? context.loop_weights : nullptr, visit.layer, visit.pass};
    if (!core::block_layer_pre(*context.wt, geometry, physical, position, 0, state.gdn,
                              state.qsa_states[qsa_index], state.qsa_bufs, state.moe, state.k,
                              state.block, stream, err, context.db, &state.ple, 0, 0, adapter) ||
        !cuda_ok(cudaStreamSynchronize(stream), err)) return false;

    // The native CPU pool leaves resident experts' output rows for the GPU.
    drive_pool_multi(&drive, context.db->h_x_f, context.db->h_ids, 1, state.k, experts.parts.data(), physical);
    if (drive.d.failed) {
        err = "expert pool: " + std::string(drive.d.fail ? drive.d.fail : "unknown error");
        return false;
    }
    return cuda_ok(cudaMemcpyAsync(*context.d_parts, experts.parts.data(), experts.parts.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, stream), err) &&
           experts.merge_cached(context, visit.layer, stream) &&
           core::block_layer_post(*context.wt, geometry, physical, state.k, state.moe, state.block,
                                  *context.d_parts, stream, err);
}

bool run_token(Context& context, int64_t token, int64_t position, const std::vector<Visit>& order,
               ExpertScratch& experts) {
    const auto& geometry = *context.g;
    const auto& checkpoint = *context.loop_checkpoint;
    const auto* adapter = context.loop_weights;
    auto& state = *context.ss;
    const auto stream = static_cast<cudaStream_t>(*context.main_cs);
    auto& err = *context.err;

    if (token < 0 || token >= *context.n_vocab) {
        err = "input token outside the model vocabulary";
        return false;
    }
    state.ple_token = static_cast<int32_t>(token);
    if (!core::ple_stage_token(state.ple, stream, err) ||
        !core::embed_row(*context.wt, geometry, token, *context.d_emb, stream, err)) return false;
    for (int64_t channel = 0; channel < geometry.hc; ++channel)
        if (!cuda_ok(cudaMemcpyAsync(state.R + channel * geometry.n_embd, *context.d_emb,
                                    geometry.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream), err))
            return false;

    core::doorbell_reset(*context.db);
    for (const Visit& visit : order) {
        if (adapter && visit.layer == checkpoint.core_start) {
            if (visit.pass == 0) adapter->save_anchor(state.R, stream);
            else adapter->enter_pass(state.R, visit.pass, stream);
        }
        if (adapter && visit.pass != 0) adapter->mix(state.R, visit.pass, visit.layer - checkpoint.core_start, stream);
        if (!run_layer(context, visit, position, experts)) {
            err = "layer " + std::to_string(visit.layer) + " pass " + std::to_string(visit.pass + 1) + ": " + err;
            return false;
        }
        if (adapter && visit.layer == checkpoint.core_end - 1 && visit.pass + 1 < checkpoint.passes)
            adapter->save_previous(state.R, stream);
    }
    if (!cuda_ok(cudaStreamSynchronize(stream), err)) return false;
    state.ple_prev[0] = state.ple_prev[1];
    state.ple_prev[1] = state.ple_token;
    return true;
}

bool sample(Context& context, uint64_t draw, int& token, std::FILE* dump, std::vector<float>& logits_host) {
    const auto& geometry = *context.g;
    const auto& block = context.ss->block;
    const auto& tables = *context.wt;
    auto& native_head = *context.native_head;
    auto& err = *context.err;
    const auto stream = static_cast<cudaStream_t>(*context.main_cs);
    float* logits = *context.d_logits;
    const bool made_logits = native_head.loaded()
        ? core::lm_head_mix(tables, geometry, block, stream, err) && native_head.run(block.mixed, logits, stream, err)
        : core::lm_head(tables, geometry, block, logits, stream, err);
    if (!made_logits) return false;
    if (dump) {
        if (!cuda_ok(cudaMemcpyAsync(logits_host.data(), logits, logits_host.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream), err) ||
            !cuda_ok(cudaStreamSynchronize(stream), err)) return false;
        if (std::fwrite(logits_host.data(), sizeof(float), logits_host.size(), dump) != logits_host.size()) {
            err = "could not write the looped logits";
            return false;
        }
    }
    auto sampler = *context.sp;
    sampler.counter += draw;
    basalt::kernels::sample_tokens(logits, 1, static_cast<int>(*context.n_vocab), nullptr, 0,
                                  sampler, *context.d_next, stream);
    return cuda_ok(cudaMemcpyAsync(&token, *context.d_next, sizeof(token), cudaMemcpyDeviceToHost, stream), err) &&
           cuda_ok(cudaStreamSynchronize(stream), err);
}

int generate_looped(Context& context) {
    const auto& options = *context.o;
    const auto& checkpoint = *context.loop_checkpoint;
    const auto order = visits(*context.g, checkpoint);
    auto& produced = *context.produced;
    auto& err = *context.err;
    const auto started = Clock::now();
    const auto prompt_size = static_cast<int64_t>(options.tokens.size());
    ExpertScratch experts(context);
    if (!experts.init(context)) return fatal_start_error(err);
    std::unique_ptr<std::FILE, decltype(&std::fclose)> dump(nullptr, &std::fclose);
    if (!options.diag_logits.empty()) {
        dump.reset(std::fopen(options.diag_logits.c_str(), "wb"));
        if (!dump) return fatal_start_error("could not open the looped logits output");
    }
    std::vector<float> logits_host(dump ? *context.n_vocab : 0);
    basalt::log::info("basalt generate", "loop adapter: %d passes over layers %d through %d",
                      checkpoint.passes, checkpoint.core_start, checkpoint.core_end - 1);
    if (prompt_size <= 0 || prompt_size > options.max_context) return fatal_start_error("prompt outside the context");
    for (int64_t position = 0; position < prompt_size - 1; ++position)
        if (!run_token(context, options.tokens[position], position, order, experts)) return fatal_start_error(err);

    const auto prefill = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    int token = static_cast<int>(options.tokens.back());
    double ttft = 0;
    for (int64_t index = 0; index < options.max_new; ++index) {
        const int64_t position = prompt_size - 1 + index;
        if (position >= options.max_context) return fatal_start_error("loop generation ran out of context");
        if (!run_token(context, token, position, order, experts) || !sample(context, index, token, dump.get(), logits_host))
            return fatal_start_error(err);
        if (index == 0) ttft = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
        produced.push_back(token);
        if (options.stop_eos && std::find(options.eos_ids.begin(), options.eos_ids.end(), token) != options.eos_ids.end())
            break;
    }
    const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
    cli::print_generation(options, produced, prompt_size, elapsed - prefill, prefill, ttft);
    return 0;
}

}  // namespace

int looped_generation(Context& context) {
    try {
        return generate_looped(context);
    } catch (const std::exception& failure) {
        return fatal_start_error(failure.what());
    }
}

}  // namespace basalt::models::qwen4exp::generate
