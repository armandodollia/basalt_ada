// include/basalt/models/qwen4exp/kernels/capture.hpp - per-layer activation capture for steering vectors.
//
// After layer l's FFN write (and after the control vector, when one covers l: the same point `cvec_apply` runs at, so
// the capture sees what the next layer reads), the residual of every prompt token of a prefill chunk is reduced over its
// hc streams to ONE n_embd vector (the plain mean of the hc streams, which is what a control vector shifts: a vector v
// added to every stream moves this mean by exactly v).  For two spans of absolute positions ([think), [answer)) the
// capture sums that vector over the tokens of the span (double) and the squared L2 norm of it (double), so the host can
// form the span mean AND the rms over tokens, not only the norm of the mean.
//
// Off unless `capture_arm` was called.  When it is off nothing in the engine changes: the prefill keeps its fused writes.
// When it is on, the prefill does not fuse the FFN write into the next layer's read (the same unfused path a control
// vector takes), so the residual is final at the capture point.  Prefill chunks only: tokens read through decode
// windows (the last prompt token, --short-read) are not captured; keep the spans off the last token.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels {

/// Allocate the accumulators for layers 0..n_layers-1 (only layers 1.. are read back by the driver) and switch capture on.
bool capture_arm(int n_layers, int64_t n_embd, int hc, std::string& err);
void capture_disarm();
bool capture_active();

/// Zero the accumulators and set the spans (absolute positions, half-open): span 0 = [a0, a1), span 1 = [b0, b1).
bool capture_begin(int64_t a0, int64_t a1, int64_t b0, int64_t b1, std::string& err);

/// Layer `layer`'s residual of T tokens at absolute positions p0.., rows `R + t * r_ld` (hc streams of n_embd, float).
void capture_apply(const float* R, int64_t layer, int64_t T, int64_t r_ld, int64_t p0, void* stream);

/// Read back: sum[(span * n_layers + layer) * n_embd + d] and sumsq[span * n_layers + layer] (double); synchronizes.
bool capture_fetch(std::vector<double>& sum, std::vector<double>& sumsq, std::string& err);

}  // namespace basalt::kernels
