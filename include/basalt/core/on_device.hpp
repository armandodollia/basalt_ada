#pragma once
// Multi-GPU: make `device` current for a scope and restore the caller's device after it.  An object that owns CUDA
// streams, graphs and buffers on one device (a verify stage, the drafter) wraps its public calls in this, so the
// caller's thread may be on any device.  A negative device, or the device already current, does nothing.

#include <cuda_runtime.h>

#include "basalt/log.hpp"

namespace basalt::core {

struct OnDevice {
    int previous = -1;
    /// Not cudaSuccess: `device` is not current, and a call that means the current device reaches another one.
    cudaError_t status = cudaSuccess;
    explicit OnDevice(int device) {
        if (device < 0) return;
        int cur = 0;
        status = cudaGetDevice(&cur);
        if (status != cudaSuccess || cur == device) return;
        status = cudaSetDevice(device);
        if (status == cudaSuccess) previous = cur;
    }
    ~OnDevice() {
        if (previous < 0) return;
        const cudaError_t e = cudaSetDevice(previous);   // a failure stays the thread's last error too, for its next launch
        if (e != cudaSuccess) basalt::log::error("basalt", "cannot make GPU %d current again: %s", previous, cudaGetErrorString(e));
    }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

}  // namespace basalt::core
