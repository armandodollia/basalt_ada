// src/kernels/cuda/route_tail_skip.cu - see basalt/kernels/route_lossy.hpp.
#include "basalt/kernels/route_lossy.hpp"

#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::kernels {
namespace {

// One block, one thread per window entry.
template <bool kTiered>
__global__ void __launch_bounds__(kRouteTailSkipWide) route_tail_skip_kernel(int32_t* __restrict__ ids, float* __restrict__ w,
                                                                           ResidentTabs held, int n, int k, RouteSkipArgs args,
                                                                           int n_expert, unsigned long long* counts) {
    __shared__ int32_t s_ids[kRouteTailSkipWide];
    __shared__ uint8_t s_tail[kRouteTailSkipWide];   // this entry is eligible to drop for its token
    const int tid = threadIdx.x;
    bool miss = false;
    bool disk = false;
    int32_t e = -1;
    if (tid < n) {
        e = ids[tid];
        s_ids[tid] = e;
        const bool valid = e >= 0 && e < n_expert;
        miss = valid && !held.held(e);
        disk = kTiered && valid && held.on_disk(e);
        const int r = route_weight_rank(w, tid, k);
        bool droppable = args.rank >= 1 && args.rank < k && r >= args.rank;
        if constexpr (kTiered) {
            if (!droppable && miss && r >= 1) {
                const float thresh = disk ? args.ssd_thresh : args.ram_thresh;
                if (thresh > 0.0f && route_weight_share(w, tid, k) < thresh) droppable = true;
            }
        }
        s_tail[tid] = droppable ? 1 : 0;
    }
    __syncthreads();
    const bool drop = tid < n && route_tail_drop(s_ids, s_tail, n, tid, miss);
    const int n_miss = __syncthreads_count(miss), n_drop = __syncthreads_count(drop);
    const int n_disk = kTiered ? __syncthreads_count(disk) : 0;
    const int n_disk_drop = kTiered ? __syncthreads_count(drop && disk) : 0;
    if (drop) {
        ids[tid] = (kTiered && args.ssd_warm && disk) ? encode_ssd_warm_drop(e) : -1;
        w[tid] = 0.0f;
    }
    if (counts != nullptr && tid == 0) {
        atomicAdd(&counts[0], (unsigned long long) n);
        atomicAdd(&counts[1], (unsigned long long) n_miss);
        atomicAdd(&counts[2], (unsigned long long) n_drop);
        if constexpr (kTiered) {
            atomicAdd(&counts[6], (unsigned long long) n_disk);
            atomicAdd(&counts[7], (unsigned long long) n_disk_drop);
        }
    }
}

}  // namespace

void route_tail_skip(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k, int rank, int n_expert,
                     unsigned long long* counts, void* stream, int max_entries) {
    if (rank < 1 || rank >= k || n_entries < 1 || n_entries > std::min(max_entries, kRouteTailSkipWide) || k < 1) return;
    RouteSkipArgs args;
    args.rank = rank;
    route_tail_skip_kernel<false><<<1, (n_entries + 31) / 32 * 32, 0, (cudaStream_t) stream>>>(
        ids, weights, held, n_entries, k, args, n_expert, counts);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "route_tail_skip: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void route_skip_tiered(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k,
                       const RouteSkipArgs& args, int n_expert, unsigned long long* counts, void* stream, int max_entries) {
    if (!args.active() || n_entries < 1 || n_entries > std::min(max_entries, kRouteTailSkipWide) || k < 1) return;
    const bool valid_rank = args.rank >= 1 && args.rank < k;
    if (!valid_rank && args.ssd_thresh <= 0.0f && args.ram_thresh <= 0.0f) return;
    route_tail_skip_kernel<true><<<1, (n_entries + 31) / 32 * 32, 0, (cudaStream_t) stream>>>(
        ids, weights, held, n_entries, k, args, n_expert, counts);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "route_skip_tiered: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
