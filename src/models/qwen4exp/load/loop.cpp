#include "context.hpp"
#include "../../../program/serve/session_engine.hpp"

#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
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

using loop::Visit;

class ExpertScratch {
public:
    explicit ExpertScratch(Context& context) : part_elements_(context.ss->k * context.g->n_embd) {}
    ~ExpertScratch() {
        if (graph_) cudaGraphExecDestroy(graph_);
        if (ready_) cudaEventDestroy(ready_);
        if (parts_) cudaFreeHost(parts_);
        if (slot_offsets_) cudaFree(slot_offsets_);
        if (plan_) cudaFree(plan_);
        if (activation_) cudaFree(activation_);
        if (grouped_) cudaFree(grouped_);
    }
    ExpertScratch(const ExpertScratch&) = delete;
    ExpertScratch& operator=(const ExpertScratch&) = delete;

    bool init(Context& context) {
        auto& err = *context.err;
        if (!cuda_ok(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming), err) ||
            !cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&parts_), part_elements_ * sizeof(float), cudaHostAllocMapped), err) ||
            !cuda_ok(cudaHostGetDevicePointer(reinterpret_cast<void**>(&parts_device_), parts_, 0), err)) return false;
        if (!context.drive->d.host_res) return true;
        const auto& geometry = *context.g;
        const auto& cache = *context.xcache;
        if (const auto* offsets = cache.slot_offsets()) {
            const size_t bytes = cache.slots() * sizeof(*offsets);
            if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&slot_offsets_), bytes), err) ||
                !cuda_ok(cudaMemcpy(slot_offsets_, offsets, bytes, cudaMemcpyHostToDevice), err)) return false;
        }
        return cuda_ok(cudaMalloc(reinterpret_cast<void**>(&plan_), sizeof(host_plan_)), err) &&
               cuda_ok(cudaMalloc(&activation_, basalt::kernels::native_q8_1_bytes(static_cast<int>(geometry.n_embd))), err) &&
               cuda_ok(cudaMalloc(&grouped_, basalt::kernels::native_expert_scratch_bytes(context.ss->k, geometry.n_ff)), err);
    }

    bool wait_routes(Context& context, uint32_t visit, cudaStream_t stream) {
        return cuda_ok(cudaEventRecord(ready_, stream), *context.err) &&
               core::doorbell_poll(*context.db, visit, ready_, nullptr, *context.err);
    }

    bool start_cached(Context& context, int layer, cudaStream_t stream) {
        groups_ = 0;
        if (!plan_) return true;
        const auto& geometry = *context.g;
        const auto* slots = context.drive->d.host_res + layer * geometry.n_expert;
        const auto& cache = *context.xcache;
        for (int route = 0; route < context.ss->k; ++route) {
            const int expert = context.db->h_ids[route];
            if (expert < 0 || expert >= geometry.n_expert) {
                *context.err = "routed expert outside the model";
                return false;
            }
            const int slot = slots[expert];
            if (slot < 0) continue;
            host_plan_.ptr[groups_] = reinterpret_cast<unsigned long long>(cache.device_slot(slot));
            host_plan_.start[groups_] = groups_;
            host_plan_.dst[groups_++] = route;
        }
        if (groups_ == 0) return true;
        host_plan_.counts[0] = host_plan_.counts[1] = host_plan_.start[groups_] = groups_;
        if (!cuda_ok(cudaMemcpyAsync(plan_, &host_plan_, sizeof(host_plan_), cudaMemcpyHostToDevice, stream), *context.err))
            return false;

        const auto& format = basalt::kernels::cpu::expert_layout().fmt[layer];
        const auto layout = basalt::kernels::native_expert_layout(format.gu_type, format.d_type, format.n_embd,
                                                                 format.n_ff, 0, format.up_type);
        basalt::kernels::native_quantize_q8_1(context.ss->block.mixed, activation_, static_cast<int>(geometry.n_embd), 1, stream);
        basalt::kernels::native_expert_grouped(layout, plan_->ptr, plan_->start, plan_->counts, plan_->dst, plan_->tok,
                                             context.ss->k, context.ss->k, activation_, grouped_, context.drive->d.hit_out,
                                             stream, groups_);
        if (!cuda_ok(cudaEventRecord(ready_, stream), *context.err)) return false;
        const auto status = cudaEventQuery(ready_);
        return status == cudaErrorNotReady || cuda_ok(status, *context.err);
    }

    bool merge(Context& context, cudaStream_t stream) const {
        if (!cuda_ok(cudaMemcpyAsync(*context.d_parts, parts_, part_elements_ * sizeof(float),
                                     cudaMemcpyHostToDevice, stream), *context.err)) return false;
        if (groups_ > 0)
            basalt::kernels::moe_hit_add(*context.d_parts, context.drive->d.hit_out, plan_->dst, plan_->counts + 1,
                                         context.ss->k, context.g->n_embd, stream);
        return true;
    }

    float* parts() const { return parts_; }
    bool capture(Context& context, const std::vector<Visit>& order);
    bool replay(Context& context, const std::vector<Visit>& order, int64_t position);
    bool captured() const { return graph_ != nullptr; }
    bool attempted() const { return capture_attempted_; }
private:
    void record_experts(Context& context, int layer, cudaStream_t stream);
    basalt::kernels::DmPlan host_plan_{};
    basalt::kernels::DmPlan* plan_ = nullptr;
    cudaGraphExec_t graph_ = nullptr;
    cudaEvent_t ready_ = nullptr;
    float* parts_ = nullptr;
    float* parts_device_ = nullptr;
    size_t part_elements_;
    unsigned long long* slot_offsets_ = nullptr;
    int groups_ = 0;
    bool capture_attempted_ = false;
    void* activation_ = nullptr;
    void* grouped_ = nullptr;
};

bool prepare_layer(Context& context, const Visit& visit, int64_t position, bool input_materialized) {
    const auto& geometry = *context.g;
    auto& state = *context.ss;
    auto& err = *context.err;
    const auto stream = static_cast<cudaStream_t>(*context.main_cs);
    const int64_t physical = visit.layer;
    const int64_t state_layer = visit.state_layer;
    core::gdn_point_at(geometry, state_layer, state);
    const int64_t qsa_index = is_qsa_layer(geometry, state_layer) ? state_layer / geometry.qsa_interval : state.qsa_primary();
    const auto& checkpoint = *context.loop_checkpoint;
    const auto adapter = loop::layer_adapter(checkpoint, context.loop_weights, visit);
    return core::block_layer_pre(*context.wt, geometry, physical, position, 0, state.gdn,
                                 state.qsa_states[qsa_index], state.qsa_bufs, state.moe, state.k,
                                 state.block, stream, err, context.db, &state.ple, 0, 0, adapter, input_materialized);
}

bool run_misses(Context& context, int layer, float* parts) {
    auto& drive = *context.drive;
    // The native CPU pool leaves resident experts' output rows for the GPU.
    drive_pool_multi(&drive, context.db->h_x_f, context.db->h_ids, 1, context.ss->k, parts, layer);
    if (drive.d.failed) {
        *context.err = "expert pool: " + std::string(drive.d.fail ? drive.d.fail : "unknown error");
        return false;
    }
    return true;
}

bool finish_layer(Context& context, const Visit& visit, bool materialize_output) {
    const auto& state = *context.ss;
    return core::block_layer_post(*context.wt, *context.g, visit.layer, state.k, state.moe, state.block,
                                  *context.d_parts, *context.main_cs, *context.err, materialize_output);
}

template <typename Process>
bool walk_layers(Context& context, const std::vector<Visit>& order, Process process) {
    const auto& checkpoint = *context.loop_checkpoint;
    const auto* adapter = context.loop_weights;
    const auto stream = static_cast<cudaStream_t>(*context.main_cs);
    float* residual = context.ss->R;
    auto& err = *context.err;
    const auto workspace_reads = [&](const Visit& visit) {
        return adapter && (visit.pass > 0 || visit.layer == checkpoint.core_start);
    };
    bool input_materialized = false;
    for (size_t index = 0; index < order.size(); ++index) {
        const Visit& visit = order[index];
        const bool materialize_output = index + 1 < order.size() && workspace_reads(order[index + 1]);
        loop::enter_layer(checkpoint, adapter, visit, residual, stream);
        if (!process(visit, static_cast<uint32_t>(index + 1), input_materialized, materialize_output)) {
            err = "layer " + std::to_string(visit.layer) + " pass " + std::to_string(visit.pass + 1) + ": " + err;
            return false;
        }
        loop::leave_layer(checkpoint, adapter, visit, residual, stream);
        input_materialized = materialize_output;
    }
    return true;
}

void ExpertScratch::record_experts(Context& context, int layer, cudaStream_t stream) {
    using namespace basalt::kernels;
    const auto& geometry = *context.g;
    const auto& state = *context.ss;
    auto& drive = context.drive->d;
    if (plan_) {
        DmRouteArgs route;
        route.ids = state.moe.ids; route.x = state.block.mixed;
        route.n_tok = 1; route.k = static_cast<int>(state.k);
        route.n_embd = static_cast<int>(geometry.n_embd); route.n_expert = static_cast<int>(geometry.n_expert);
        route.res0 = *context.d_res + layer * geometry.n_expert;
        route.cache_base = drive.cache_base; route.slot_off = slot_offsets_; route.blob = drive.cache_blob;
        route.plan = plan_; route.xq = activation_; route.mode = 1;
        dec_moe_route(route, stream);
        const auto& format = cpu::expert_layout().fmt[layer];
        const auto layout = native_expert_layout(format.gu_type, format.d_type, format.n_embd, format.n_ff, 0, format.up_type);
        native_expert_grouped(layout, plan_->ptr, plan_->start, plan_->counts, plan_->dst, plan_->tok,
                              state.k, state.k, activation_, grouped_, drive.hit_out, stream);
    }
    doorbell_wait(context.db->d_flag, context.db->d_seq, stream);
    if (plan_) {
        copy_rows_from_mapped(*context.d_parts, parts_device_, state.k, geometry.n_embd, plan_->dst, plan_->counts + 1, stream);
        moe_hit_add(*context.d_parts, drive.hit_out, plan_->dst, plan_->counts + 1, state.k, geometry.n_embd, stream);
    } else {
        copy_from_mapped(*context.d_parts, parts_device_, part_elements_, stream);
    }
}

bool ExpertScratch::capture(Context& context, const std::vector<Visit>& order) {
    capture_attempted_ = true;
    auto& err = *context.err;
    const auto stream = static_cast<cudaStream_t>(*context.main_cs);
    if (!cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), err)) return false;
    bool recorded = false;
    try {
        recorded = walk_layers(context, order, [&](const Visit& visit, uint32_t, bool input, bool output) {
            if (!prepare_layer(context, visit, 0, input)) return false;
            record_experts(context, visit.layer, stream);
            return finish_layer(context, visit, output);
        });
    } catch (const std::exception& failure) {
        err = failure.what();
    }
    cudaGraph_t graph = nullptr;
    const auto ended = cudaStreamEndCapture(stream, &graph);
    const bool built = recorded && cuda_ok(ended, err) && cuda_ok(cudaGraphInstantiate(&graph_, graph, 0), err);
    if (graph) cudaGraphDestroy(graph);
    return built;
}

bool ExpertScratch::replay(Context& context, const std::vector<Visit>& order, int64_t position) {
    auto& err = *context.err;
    const auto stream = static_cast<cudaStream_t>(*context.main_cs);
    core::stage_token(*context.g, position, 0, *context.ss);
    if (!cuda_ok(cudaGraphLaunch(graph_, stream), err) || !cuda_ok(cudaEventRecord(ready_, stream), err)) return false;
    bool ok = true;
    for (size_t index = 0; index < order.size(); ++index) {
        const auto sequence = static_cast<uint32_t>(index + 1);
        if (!core::doorbell_poll(*context.db, sequence, ready_, nullptr, err)) return false;
        if (ok) ok = run_misses(context, order[index].layer, parts_);
        if (!ok) std::fill_n(parts_, part_elements_, 0.0f);
        core::doorbell_release(*context.db, sequence);
    }
    return cuda_ok(cudaStreamSynchronize(stream), err) && ok;
}

bool run_token(Context& context, int64_t token, int64_t position, const std::vector<Visit>& order,
               ExpertScratch& experts) {
    const auto& geometry = *context.g;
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
    if (experts.captured()) {
        if (!experts.replay(context, order, position)) return false;
    } else {
        if (!walk_layers(context, order, [&](const Visit& visit, uint32_t sequence, bool input, bool output) {
                return prepare_layer(context, visit, position, input) &&
                       experts.wait_routes(context, sequence, stream) && experts.start_cached(context, visit.layer, stream) &&
                       run_misses(context, visit.layer, experts.parts()) && experts.merge(context, stream) &&
                       finish_layer(context, visit, output);
            }) || !cuda_ok(cudaStreamSynchronize(stream), err)) return false;
        if (!experts.attempted()) {
            if (experts.capture(context, order)) {
                basalt::log::info("basalt generate", "CUDA graph captured for the recurrent token path");
            } else {
                basalt::log::warn("basalt generate", "using eager recurrent decode after CUDA graph capture failed (%s)", err.c_str());
                err.clear();
                (void) cudaGetLastError();
            }
        }
    }
    state.ple_prev[0] = state.ple_prev[1];
    state.ple_prev[1] = state.ple_token;
    return true;
}

bool compute_logits(Context& context) {
    const auto& geometry = *context.g;
    const auto& block = context.ss->block;
    const auto& tables = *context.wt;
    auto& native_head = *context.native_head;
    auto& err = *context.err;
    const auto stream = static_cast<cudaStream_t>(*context.main_cs);
    float* logits = *context.d_logits;
    return native_head.loaded()
        ? core::lm_head_mix(tables, geometry, block, stream, err) && native_head.run(block.mixed, logits, stream, err)
        : core::lm_head(tables, geometry, block, logits, stream, err);
}

bool read_logits(Context& context, float* out) {
    const auto stream = static_cast<cudaStream_t>(*context.main_cs);
    auto& err = *context.err;
    return cuda_ok(cudaMemcpyAsync(out, *context.d_logits, *context.n_vocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), err) && cuda_ok(cudaStreamSynchronize(stream), err);
}

bool draw_token(Context& context, const basalt::kernels::SamplerParams& params, int& token,
                const int32_t* history = nullptr, int history_len = 0) {
    const auto stream = static_cast<cudaStream_t>(*context.main_cs);
    const auto vocab = static_cast<int>(*context.n_vocab);
    auto& err = *context.err;
    if (!params.greedy && params.temperature > 0 &&
        basalt::kernels::sampler_list_len(params.top_k, vocab) > basalt::kernels::kSamplerNarrowMax &&
        !basalt::kernels::sampler_wide_reserve(vocab, stream)) {
        err = "could not reserve sampling buffers";
        return false;
    }
    basalt::kernels::sample_tokens(*context.d_logits, 1, vocab, history, history_len, params, *context.d_next, stream);
    return cuda_ok(cudaMemcpyAsync(&token, *context.d_next, sizeof(token), cudaMemcpyDeviceToHost, stream), err) &&
           cuda_ok(cudaStreamSynchronize(stream), err);
}

bool sample(Context& context, uint64_t draw, int& token, std::FILE* dump, std::vector<float>& logits_host) {
    if (!compute_logits(context)) return false;
    if (dump) {
        if (!read_logits(context, logits_host.data())) return false;
        if (std::fwrite(logits_host.data(), sizeof(float), logits_host.size(), dump) != logits_host.size()) {
            *context.err = "could not write the looped logits";
            return false;
        }
    }
    auto sampler = *context.sp;
    sampler.counter += draw;
    return draw_token(context, sampler, token);
}

bool init_prefill(Context& context, prefill::Prefill& prompt) {
    if (context.loop_weights) prompt.set_loop(*context.loop_checkpoint, *context.loop_weights);
    prompt.set_cpu_pool(context.pool);
    prompt.set_cpu_share(context.o->prefill_cpu_share);
    const auto& slots = *context.host_res;
    return prompt.init(*context.wt, *context.g, *context.ss, *context.srcp,
                       slots.empty() ? nullptr : context.xcache, slots.empty() ? nullptr : slots.data(),
                       context.o->prefill_chunk, *context.main_cs, *context.err);
}

class LoopSession final : public model::ModelSession {
public:
    explicit LoopSession(Context& context)
        : context_(context), state_(*context.ss), geometry_(*context.session_geometry),
          stream_(static_cast<cudaStream_t>(*context.main_cs)), vocab_(static_cast<int>(*context.n_vocab)),
          order_(loop::visits(context.g->n_layers, *context.loop_checkpoint)), experts_(context) {}

    ~LoopSession() override {
        if (logit_work_) cudaFree(logit_work_);
        if (history_) cudaFree(history_);
    }

    model::Result prepare() override {
        const size_t logits = 2 * vocab_ + kernels::row_logprobs_scratch_floats(1, vocab_) + kernels::kLogprobStride;
        if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&logit_work_), logits * sizeof(float)), error()) ||
            !cuda_ok(cudaMalloc(reinterpret_cast<void**>(&history_), kHistoryCap * sizeof(int32_t)), error()) ||
            !experts_.init(context_)) return failed(error());
        if (context_.o->prefill_chunk > 0) {
            prompt_ = std::make_unique<prefill::Prefill>();
            if (!init_prefill(context_, *prompt_)) return failed(error());
        }
        return {};
    }

    model::Result prefill_chunk(const model::PrefillRequest& request) override {
        if (auto r = begin(request.pos, request.n_tokens); !r.ok()) return r;
        int i = 0;
        while (i < request.n_tokens) {
            if (request.stop && request.stop()) break;
            const int rows = prompt_ ? std::min<int64_t>(request.n_tokens - i, prompt_->chunk()) : 1;
            if (rows > 1) {
                prompt_tokens_.assign(request.tokens + i, request.tokens + i + rows);
                if (!prompt_->run(prompt_tokens_.data(), rows, position_, error())) return failed(error());
                position_ += rows;
            } else if (!advance(request.tokens[i])) return failed(error());
            i += rows;
            if (request.live) request.live(i);
        }
        if (request.progress) request.progress(static_cast<int>(position_ - request.pos));
        return {};
    }

    model::Result decode_window(const model::DecodeRequest& request) override {
        if (request.n_tokens != 1 || request.history_len < 0 || request.history_len > kHistoryCap ||
            (request.history_len > 0 && !request.history)) return failed("invalid loop adapter decode window");
        if (auto r = begin(request.pos, 1); !r.ok()) return r;
        if (!advance(request.tokens[0]) || !compute_logits(context_)) return failed(error());
        params_ = request.sampling ? *request.sampling : kernels::SamplerParams{};
        if (!request.sampling) params_.greedy = true;
        params_.logit_bias = bias_ ? logit_work_ : nullptr;
        history_len_ = request.history_len;
        if (history_len_ > 0 && !cuda_ok(cudaMemcpyAsync(history_, request.history, history_len_ * sizeof(int32_t),
                                                         cudaMemcpyHostToDevice, stream_), error())) return failed(error());
        int32_t token = 0;
        if (!draw_token(context_, params_, token, history_, history_len_)) return failed(error());
        if (request.next_token) *request.next_token = token;
        if (request.row_tokens) *request.row_tokens = token;
        return request.logits ? copy_logits(0, request.logits) : model::Result{};
    }

    model::Result set_logit_bias(const float* bias) override {
        bias_ = bias != nullptr;
        return bias_ ? upload_bias(logit_work_, bias) : model::Result{};
    }

    model::Result resample_row(int row, const float* bias, int32_t& token) override {
        if (row != 0) return failed("loop adapter keeps one row of logits");
        float* mask = logit_work_ + vocab_;
        if (auto r = upload_bias(mask, bias); !r.ok()) return r;
        auto params = params_;
        params.logit_bias = mask;
        return draw_token(context_, params, token, history_, history_len_) ? model::Result{} : failed(error());
    }

    model::Result copy_logits(int row, float* out) override {
        if (row != 0) return failed("loop adapter keeps one row of logits");
        return read_logits(context_, out) ? model::Result{} : failed(error());
    }

    model::Result row_logprobs(int row, int n, const int32_t* picks, int top, float* out) override {
        if (row != 0 || n != 1) return failed("loop adapter keeps one row of logits");
        auto* pick = *context_.d_next;
        auto* scratch = logit_work_ + 2 * vocab_;
        auto* result = scratch + kernels::row_logprobs_scratch_floats(1, vocab_);
        if (!cuda_ok(cudaMemcpyAsync(pick, picks, sizeof(int32_t), cudaMemcpyHostToDevice, stream_), error()))
            return failed(error());
        kernels::row_logprobs(*context_.d_logits, 1, vocab_, pick, top, result, scratch, stream_);
        if (!cuda_ok(cudaMemcpyAsync(out, result, kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                     error()) || !cuda_ok(cudaStreamSynchronize(stream_), error())) return failed(error());
        return {};
    }

    size_t running_bytes() const override {
        return sizeof(state_.ple_prev) + core::conversation_checkpoint_bytes(state_, geometry_);
    }

    model::Result running_state(int64_t positions, bool save, core::RunningState& state) override {
        if (save && positions != position_) return failed("loop adapter checkpoint position differs from the live state");
        if (!core::conversation_running_regions(state_, geometry_, positions, state.regions, error())) return failed(error());
        state.stream = stream_;
        state.head.resize(sizeof(state_.ple_prev));
        if (save) std::memcpy(state.head.data(), state_.ple_prev, state.head.size());
        return {};
    }

    model::Result running_restored(int64_t positions, const uint8_t* head) override {
        if (!core::conversation_running_resume(state_, geometry_, positions, stream_, error())) return failed(error());
        std::memcpy(state_.ple_prev, head, sizeof(state_.ple_prev));
        position_ = positions;
        return {};
    }

    size_t cells_bytes(int64_t positions) const override {
        size_t bytes = 0;
        for (int64_t i = 0; i < state_.qsa_alloc; ++i)
            bytes += core::conversation_kv_bytes(qsa(i), geometry_, positions, true);
        return bytes;
    }

    model::Result save_cells(std::vector<core::ConversationKv>& cells, int64_t positions) override {
        cells.resize(state_.qsa_alloc);
        for (int64_t i = 0; i < state_.qsa_alloc; ++i)
            if (!core::conversation_kv_save(cells[i], qsa(i), geometry_, positions, true, error())) return failed(error());
        return {};
    }

    model::Result restore_cells(const std::vector<core::ConversationKv>& cells, int64_t positions) override {
        if (cells.size() != static_cast<size_t>(state_.qsa_alloc)) return failed("invalid loop adapter K/V layer count");
        for (int64_t i = 0; i < state_.qsa_alloc; ++i)
            if (!core::conversation_kv_validate(cells[i], qsa(i), geometry_, positions, true, error())) return failed(error());
        for (int64_t i = 0; i < state_.qsa_alloc; ++i)
            if (!core::conversation_kv_restore(cells[i], qsa(i), geometry_, positions, true, error())) return failed(error());
        return cuda_ok(cudaDeviceSynchronize(), error()) ? model::Result{} : failed(error());
    }

private:
    static constexpr int kHistoryCap = basalt::program::serve::Runtime::kPenaltyWindowCap;

    static model::Result failed(const std::string& message) { return {model::Status::Error, message}; }
    std::string& error() const { return *context_.err; }
    const core::QsaState& qsa(int64_t index) const { return state_.qsa_states[state_.qsa_ord0 + index]; }

    model::Result begin(int64_t position, int count) {
        if (position < 0 || count < 0 || position > state_.max_cells || count > state_.max_cells - position)
            return failed("loop adapter request outside the context");
        if (position == 0) {
            core::session_zero(state_, geometry_, nullptr, stream_);
            position_ = 0;
        }
        return position == position_ ? model::Result{} : failed("loop adapter request needs its preceding state");
    }

    bool advance(int32_t token) {
        if (!run_token(context_, token, position_, order_, experts_)) return false;
        ++position_;
        return true;
    }

    model::Result upload_bias(float* target, const float* bias) {
        if (!cuda_ok(cudaMemcpyAsync(target, bias, vocab_ * sizeof(float), cudaMemcpyHostToDevice, stream_), error()) ||
            !cuda_ok(cudaStreamSynchronize(stream_), error())) return failed(error());
        return {};
    }

    Context& context_;
    core::SessionState& state_;
    const core::ModelGeometry& geometry_;
    cudaStream_t stream_;
    int vocab_;
    std::vector<Visit> order_;
    ExpertScratch experts_;
    std::unique_ptr<prefill::Prefill> prompt_;
    std::vector<int64_t> prompt_tokens_;
    float* logit_work_ = nullptr;
    int32_t* history_ = nullptr;
    int64_t position_ = 0;
    kernels::SamplerParams params_;
    int history_len_ = 0;
    bool bias_ = false;
};

int serve_looped(Context& context) {
    auto& file = *context.model_file;
    auto& options = *context.o;
    const auto* adapter = model::find_adapter("qwen4exp");
    if (!adapter) return fatal_start_error("Flash-Next adapter is unavailable");
    const auto desc = adapter->describe(GgufFile(file.path()));
    std::vector<std::unique_ptr<model::ModelSession>> sessions;
    sessions.push_back(std::make_unique<LoopSession>(context));
    const auto& checkpoint = *context.loop_checkpoint;
    const std::string cache_layout = "Flash-Next loop v1 " + std::to_string(checkpoint.passes) + " " + options.kv;
    const uint64_t seed = core::conversation_store_hash(cache_layout.data(), cache_layout.size(), 1);
    const uint64_t weights = core::conversation_store_hash_file(checkpoint.path, seed);
    const uint64_t identity = core::conversation_store_hash_file(checkpoint.config_path, weights);
    return program::serve::run_session(options, file, *adapter, desc, std::move(sessions), identity);
}

int generate_looped(Context& context) {
    const auto& options = *context.o;
    const auto& checkpoint = *context.loop_checkpoint;
    const auto order = loop::visits(context.g->n_layers, checkpoint);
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
    if (options.prefill_chunk > 0 && prompt_size > 1) {
        prefill::Prefill prompt;
        if (!init_prefill(context, prompt) || !prompt.run(options.tokens.data(), prompt_size - 1, 0, err))
            return fatal_start_error(err);
    } else {
        for (int64_t position = 0; position < prompt_size - 1; ++position)
            if (!run_token(context, options.tokens[position], position, order, experts)) return fatal_start_error(err);
    }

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
        return context.o->serve ? serve_looped(context) : generate_looped(context);
    } catch (const std::exception& failure) {
        return fatal_start_error(failure.what());
    }
}

}  // namespace basalt::models::qwen4exp::generate
