// src/models/mistral5/vision.cpp - Mistral 5 image input: the release's preprocessing (mistral_common's image encoder)
// and the image encoder on the card, its products on cuBLAS (BF16 in, fp32 out), its weights streamed a layer at a time
// from page-locked RAM. A pack stores the tower's dense matrices Q8_0 (ggml type 8) or, in a pack made before, BF16;
// either way a layer is staged on the card as the BF16 values its products read.
#include "models/mistral5/vision.hpp"

#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/platform/file.hpp"
#include "models/mistral5/pack.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::models::mistral5 {

namespace {

constexpr int kTypeF32 = 0, kTypeQ8_0 = 8, kTypeBF16 = 30;
constexpr int kCell = 28;                 // pixels a merged cell spans (14-pixel patches, 2x2)
constexpr int kQueryBlock = 256;          // the attention's query rows a pass
constexpr uint64_t kCublasWorkspace = 32ull << 20;
// mistral_common's DATASET_MEAN and DATASET_STD
constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

uint64_t align(uint64_t v) { return (v + 255) & ~255ull; }

// Bytes of a [rows][cols] dense matrix as a pack stores it: BF16 (two bytes a value) or Q8_0 (ggml's blocks of 32: an fp16
// scale then 32 int8 codes, 34 bytes).
uint64_t matrix_bytes(int type, uint64_t rows, uint64_t cols) {
    return type == kTypeQ8_0 ? rows * (cols / 32) * 34 : rows * cols * 2;
}

// cv2's cubic weights (a = -0.75), in float as cv2 computes them for float pictures
void cubic_weights(float x, float w[4]) {
    const float A = -0.75f;
    w[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    w[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    w[3] = 1.f - w[0] - w[1] - w[2];
}

struct Taps {
    std::vector<int> at;      // 4 source indices an output index, clamped (cv2's replicated border)
    std::vector<float> w;     // their weights
};

Taps taps(int src, int dst) {
    Taps t;
    t.at.resize((size_t) dst * 4);
    t.w.resize((size_t) dst * 4);
    const double scale = (double) src / (double) dst;
    for (int d = 0; d < dst; ++d) {
        float f = (float) ((d + 0.5) * scale - 0.5);
        const int s = (int) std::floor(f);
        f -= (float) s;
        cubic_weights(f, &t.w[(size_t) d * 4]);
        for (int k = 0; k < 4; ++k) t.at[(size_t) d * 4 + k] = std::clamp(s - 1 + k, 0, src - 1);
    }
    return t;
}

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

bool blas_ok(cublasStatus_t s, const char* what, std::string& err) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    err = std::string(what) + ": cuBLAS status " + std::to_string((int) s);
    return false;
}

}  // namespace

ImagePlan plan_image(int w, int h, int image_size) {
    double fw = w, fh = h;
    const double ratio = std::max(fh / image_size, fw / image_size);
    if (ratio > 1) {   // Python's round: half to even
        fw = std::max(std::nearbyint(fw / ratio), 1.0);
        fh = std::max(std::nearbyint(fh / ratio), 1.0);
    }
    ImagePlan p;
    p.cols = ((int) fw - 1) / kCell + 1;
    p.rows = ((int) fh - 1) / kCell + 1;
    return p;
}

void preprocess(const vision::Image& src, const ImagePlan& p, std::vector<float>& planar) {
    const int W = p.w(), H = p.h(), sw = src.w, sh = src.h;
    planar.assign((size_t) 3 * W * H, 0.f);
    const auto put = [&](int y, int x, int c, float v) {
        float n = v / 255.f;
        n -= kMean[c];
        n /= kStd[c];
        planar[((size_t) c * H + y) * W + x] = n;
    };
    if (W == sw && H == sh) {   // cv2 copies a picture already at its size
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) put(y, x, c, (float) src.rgb[((size_t) y * W + x) * 3 + c]);
        return;
    }
    // cv2 resizes both ways once either side changes. Only the source rows an output row reads are resized across: a very
    // tall picture has millions of others. An output row reads up to four source rows in a run, so four slots hold them.
    const Taps tx = taps(sw, W), ty = taps(sh, H);
    const size_t stride = (size_t) W * 3;
    std::vector<float> slots(4 * stride);
    int held[4] = {-1, -1, -1, -1};
    const auto across = [&](int y) {
        float* row = slots.data() + (size_t) (y % 4) * stride;
        if (held[y % 4] == y) return (const float*) row;
        held[y % 4] = y;
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c) {
                const size_t b = (size_t) x * 4;
                float v = 0.f;
                for (int k = 0; k < 4; ++k) v += (float) src.rgb[((size_t) y * sw + tx.at[b + k]) * 3 + c] * tx.w[b + k];
                row[(size_t) x * 3 + c] = v;
            }
        return (const float*) row;
    };
    for (int y = 0; y < H; ++y) {
        const size_t b = (size_t) y * 4;
        const float* rows[4];
        for (int k = 0; k < 4; ++k) rows[k] = across(ty.at[b + k]);
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c) {
                float v = 0.f;
                for (int k = 0; k < 4; ++k) v += rows[k][(size_t) x * 3 + c] * ty.w[b + k];
                put(y, x, c, v);
            }
    }
}

// ---- the encoder

struct LayerSlices {
    uint64_t qkv = 0, out = 0, gate_up = 0, down = 0, attn_norm = 0, ffn_norm = 0, bytes = 0;
};

struct GlobalSlices {
    uint64_t patch = 0, ln_pre = 0, pre_proj = 0, merger = 0, ad_in = 0, ad_out = 0, bytes = 0;
};

struct ImageEncoder::Impl {
    int W = 0, F = 0, heads = 0, hd = 0, patch = 0, image = 0, layers = 0, E = 0;
    float theta = 1e4f, eps = 1e-5f, text_eps = 1e-5f;
    int mtype;                     // the type the pack stores the tower's dense matrices in: Q8_0 or BF16
    bool quantized = false;        // the matrices are Q8_0: the card decodes them into its BF16 staging
    LayerSlices ls, lh;            // a layer in the card's staging and in the host buffer
    GlobalSlices gs, gh;           // the globals in the card's staging and in the host buffer
    uint64_t g_bytes = 0, g_host = 0, raw_bytes = 0;   // the staging globals, the host globals, the packed staging
    uint64_t g_host_plain = 0;     // the patch embedding and both norms: the head of the host globals, copied as stored
    uint8_t* host = nullptr;   // page-locked: globals then every layer's slices
    uint64_t host_bytes = 0;

    ~Impl() {
        if (host) cudaFreeHost(host);
    }
    int max_patches() const {
        const int side = (image - 1) / kCell + 1;
        return side * side * 4;
    }
    // the work buffers of n patches, carved in order
    struct Region {
        float* x;
        uint16_t *h, *q, *k, *v;
        uint8_t* big;
        uint64_t big_bytes;
        uint8_t* globals;
        uint8_t* layer[2];
        uint8_t* raw;      // the packed matrices of a quantized pack, decoded into the staging
        void* ws;
        uint64_t bytes;
    };
    Region carve(uint8_t* base, int n) const {
        Region r{};
        uint64_t o = 0;
        auto take = [&](uint64_t b) {
            uint8_t* p = base ? base + o : nullptr;
            o += align(b);
            return p;
        };
        r.x = (float*) take((uint64_t) n * W * 4);
        r.h = (uint16_t*) take((uint64_t) n * W * 2);
        r.q = (uint16_t*) take((uint64_t) n * W * 2);
        r.k = (uint16_t*) take((uint64_t) n * W * 2);
        r.v = (uint16_t*) take(std::max<uint64_t>((uint64_t) n * W, (uint64_t) (n / 4) * E) * 2);   // and the adapter's rows, E wide
        r.big_bytes = std::max<uint64_t>((uint64_t) n * 3 * W * 4, (uint64_t) heads * std::min(n, kQueryBlock) * n * 6);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * 3 * patch * patch * 4 * 2);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * (E + 1024) * 4);
        r.big = take(r.big_bytes);
        r.globals = take(g_bytes);
        r.layer[0] = take(ls.bytes);
        r.layer[1] = take(ls.bytes);
        r.raw = take(raw_bytes);
        r.ws = take(kCublasWorkspace);
        r.bytes = o;
        return r;
    }
};

ImageEncoder::ImageEncoder() = default;
ImageEncoder::~ImageEncoder() = default;

uint64_t ImageEncoder::weights_bytes() const { return impl_ ? impl_->host_bytes : 0; }

uint64_t ImageEncoder::region_bytes() const { return impl_ ? impl_->carve(nullptr, impl_->max_patches()).bytes : 0; }

uint64_t ImageEncoder::staged_bytes(const Geometry& g) {
    const uint64_t W = (uint64_t) g.v_width, F = (uint64_t) g.v_ff, E = (uint64_t) g.n_embd, pp = 3ull * g.v_patch * g.v_patch;
    // the globals as stage() lays them (the patch embedding widened to fp32), then every layer's slices
    const uint64_t globals = align(W * pp * 2 * 2) + align(W * 4) + align(W * 4) + align(W * W * 4 * 2) + align(E * W * 2) + align(E * E * 2);
    const uint64_t layer = align(3 * W * W * 2) + align(W * W * 2) + align(2 * F * W * 2) + align(W * F * 2) + align(W * 4) + align(W * 4);
    return globals + (uint64_t) g.v_layers * layer;
}

bool ImageEncoder::stage(const Pack& pack, int fd, std::string& err) {
    const Geometry& g = pack.geo;
    auto m = std::make_unique<Impl>();
    m->W = g.v_width;
    m->F = g.v_ff;
    m->heads = g.v_heads;
    m->hd = g.v_width / g.v_heads;
    m->patch = g.v_patch;
    m->image = g.v_image;
    m->layers = g.v_layers;
    m->E = g.n_embd;
    m->theta = g.v_theta;
    m->text_eps = g.rms_eps;
    if (m->patch * g.v_merge != kCell || m->hd % 4) {
        err = "an image encoder of another patch or head size";
        return false;
    }
    const int W = m->W, F = m->F, E = m->E, pp = 3 * m->patch * m->patch;
    // the tower's dense matrices: Q8_0 in a pack that quantizes them, BF16 as stored in one made before. The card's
    // staging is BF16 either way, so its products read the same values.
    const TensorRef* probe = pack.find("v.merger");
    if (!probe || (probe->type != kTypeBF16 && probe->type != kTypeQ8_0)) {
        err = "v.merger: missing or neither Q8_0 nor BF16";
        return false;
    }
    m->mtype = probe->type;
    m->quantized = m->mtype == kTypeQ8_0;
    if (m->quantized && (W % 32 || F % 32 || E % 32)) {
        err = "a Q8_0 vision tower whose widths are not multiples of 32";
        return false;
    }
    const int mt = m->mtype;
    auto mb = [&](uint64_t rows, uint64_t cols) { return matrix_bytes(mt, rows, cols); };
    uint64_t o = 0;
    auto slice = [&](uint64_t b) {
        const uint64_t at = o;
        o += align(b);
        return at;
    };
    // the card's staging: what the products read (matrices BF16, the patch embedding widened to fp32)
    GlobalSlices& gs = m->gs;
    gs.patch = slice((uint64_t) W * pp * 4);
    gs.ln_pre = slice((uint64_t) W * 4);
    gs.pre_proj = slice((uint64_t) W * 4);
    gs.merger = slice((uint64_t) W * W * 4 * 2);
    gs.ad_in = slice((uint64_t) E * W * 2);
    gs.ad_out = slice((uint64_t) E * E * 2);
    gs.bytes = o;
    m->g_bytes = o;
    o = 0;
    LayerSlices& ls = m->ls;
    ls.qkv = slice((uint64_t) 3 * W * W * 2);
    ls.out = slice((uint64_t) W * W * 2);
    ls.gate_up = slice((uint64_t) 2 * F * W * 2);
    ls.down = slice((uint64_t) W * F * 2);
    ls.attn_norm = slice((uint64_t) W * 4);
    ls.ffn_norm = slice((uint64_t) W * 4);
    ls.bytes = o;
    // the host: the globals then every layer as the pack stores them (the patch embedding widened to fp32 in place)
    o = 0;
    GlobalSlices& gh = m->gh;
    gh.patch = slice((uint64_t) W * pp * 4);
    gh.ln_pre = slice((uint64_t) W * 4);
    gh.pre_proj = slice((uint64_t) W * 4);
    gh.merger = slice(mb(W, 4 * W));
    gh.ad_in = slice(mb(E, W));
    gh.ad_out = slice(mb(E, E));
    gh.bytes = o;
    m->g_host = o;
    m->g_host_plain = gh.merger - gh.patch;
    o = 0;
    LayerSlices& lh = m->lh;
    lh.qkv = slice(mb(3 * W, W));
    lh.out = slice(mb(W, W));
    lh.gate_up = slice(mb(2 * F, W));
    lh.down = slice(mb(W, F));
    lh.attn_norm = slice((uint64_t) W * 4);
    lh.ffn_norm = slice((uint64_t) W * 4);
    lh.bytes = o;
    m->raw_bytes = m->quantized ? std::max({mb(3 * W, W), mb(W, W), mb(2 * F, W), mb(W, F), mb(W, 4 * W), mb(E, W), mb(E, E)})
                                 : 0;
    m->host_bytes = m->g_host + (uint64_t) m->layers * lh.bytes;
    if (!cuda_ok(cudaHostAlloc((void**) &m->host, m->host_bytes, cudaHostAllocPortable), "pinning the encoder's weights", err))
        return false;
    auto read = [&](const std::string& name, int type, uint64_t bytes, uint8_t* dst) {
        const TensorRef* t = pack.find(name);
        if (!t || t->type != type || t->bytes != bytes) {
            err = name + ": missing or not of the encoder's shape";
            return false;
        }
        if (!platform::pread_all(fd, dst, bytes, t->offset)) {
            err = "reading " + name + " failed";
            return false;
        }
        return true;
    };
    auto read_matrix = [&](const std::string& name, uint64_t rows, uint64_t cols, uint8_t* dst) {
        const TensorRef* t = pack.find(name);
        if (t && t->type != mt) {
            err = name + ": a mixed vision tower, a matrix is not the type v.merger has";
            return false;
        }
        return read(name, mt, mb(rows, cols), dst);
    };
    {
        const uint64_t bytes = (uint64_t) W * pp * 2;
        uint8_t* dst = m->host + gh.patch;
        if (!read("v.patch_embd", kTypeBF16, bytes, dst)) return false;
        const uint64_t n = bytes / 2;   // widen in place, from the end
        const uint16_t* s = (const uint16_t*) dst;
        float* d = (float*) dst;
        for (uint64_t i = n; i-- > 0;) {
            const uint32_t u = (uint32_t) s[i] << 16;
            std::memcpy(d + i, &u, 4);
        }
    }
    if (!read("v.ln_pre", kTypeF32, (uint64_t) W * 4, m->host + gh.ln_pre) ||
        !read("v.pre_proj_norm", kTypeF32, (uint64_t) W * 4, m->host + gh.pre_proj) ||
        !read_matrix("v.merger", W, 4 * W, m->host + gh.merger) ||
        !read_matrix("v.adapter_in", E, W, m->host + gh.ad_in) ||
        !read_matrix("v.adapter_out", E, E, m->host + gh.ad_out))
        return false;
    for (int l = 0; l < m->layers; ++l) {
        uint8_t* base = m->host + m->g_host + (uint64_t) l * lh.bytes;
        const std::string b = "v.blk." + std::to_string(l) + ".";
        if (!read_matrix(b + "attn_qkv", 3 * W, W, base + lh.qkv) ||
            !read_matrix(b + "attn_out", W, W, base + lh.out) ||
            !read_matrix(b + "ffn_gate_up", 2 * F, W, base + lh.gate_up) ||
            !read_matrix(b + "ffn_down", W, F, base + lh.down) ||
            !read(b + "attn_norm", kTypeF32, (uint64_t) W * 4, base + lh.attn_norm) ||
            !read(b + "ffn_norm", kTypeF32, (uint64_t) W * 4, base + lh.ffn_norm))
            return false;
    }
    impl_ = std::move(m);
    return true;
}

bool ImageEncoder::encode(const uint8_t* data, size_t bytes, const float* brk, const float* end, std::vector<float>& rows,
                          int& n_rows, int& w, int& h, std::string& err) {
    if (!impl_) {
        err = "no image encoder";
        return false;
    }
    vision::Image img;
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, img, err, vision::kMaxImagePixels, &alpha)) return false;
    if (!alpha.empty()) {   // a transparent picture over white, as PIL's paste with its alpha as the mask
        for (size_t i = 0; i < alpha.size(); ++i)
            for (int c = 0; c < 3; ++c) {
                const int a = alpha[i], s = img.rgb[i * 3 + c];
                const int t = 255 * (255 - a) + s * a + 128;
                img.rgb[i * 3 + c] = (uint8_t) (((t >> 8) + t) >> 8);
            }
    }
    const ImagePlan p = plan_image(img.w, img.h, impl_->image);
    std::vector<float> planar;
    preprocess(img, p, planar);
    std::vector<float> cells;
    if (!run(planar, p, cells, err)) return false;
    const int E = impl_->E;
    w = p.w();
    h = p.h();
    n_rows = p.block_rows();
    rows.resize((size_t) n_rows * E);
    float* o = rows.data();
    for (int y = 0; y < p.rows; ++y) {
        std::memcpy(o, cells.data() + (size_t) y * p.cols * E, (size_t) p.cols * E * 4);
        o += (size_t) p.cols * E;
        std::memcpy(o, y + 1 == p.rows ? end : brk, (size_t) E * 4);
        o += E;
    }
    return true;
}

bool ImageEncoder::run(const std::vector<float>& planar, const ImagePlan& p, std::vector<float>& out, std::string& err) {
    const Impl& m = *impl_;
    const int gx = p.cols * 2, gy = p.rows * 2, n = gx * gy, W = m.W, F = m.F, E = m.E, H = m.heads, hd = m.hd;
    const int pp = 3 * m.patch * m.patch, nm = n / 4;
    if (p.cols < 1 || p.rows < 1 || n > m.max_patches() || planar.size() != (size_t) 3 * p.w() * p.h()) {
        err = "a picture outside the encoder's plan";
        return false;
    }
    Impl::Region r = m.carve(nullptr, n);
    uint8_t* base = nullptr;
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t ready[2] = {}, freed[2] = {}, gready = nullptr;
    cublasHandle_t blas = nullptr;
    bool ok = cuda_ok(cudaMalloc((void**) &base, r.bytes), "the encoder's buffers", err) &&
              cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream", err) &&
              cuda_ok(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream", err);
    for (int i = 0; ok && i < 2; ++i)
        ok = cuda_ok(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming), "event", err) &&
             cuda_ok(cudaEventCreateWithFlags(&freed[i], cudaEventDisableTiming), "event", err);
    ok = ok && blas_ok(cublasCreate(&blas), "cublasCreate", err) &&
         (m.quantized ? cuda_ok(cudaEventCreateWithFlags(&gready, cudaEventDisableTiming), "event", err) : true);
    if (ok) {
        r = m.carve(base, n);
        cublasSetStream(blas, s);
        cublasSetWorkspace(blas, r.ws, kCublasWorkspace);
        cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH);
    }
    const float one = 1.f, zero = 0.f;
    // Y[rows][out] (+)= X[rows][in] . Wt[out][in]^T; X, Wt of type `in_t`, Y of type `out_t`
    auto linear = [&](const void* X, const void* Wt, void* Y, int rows_, int in, int outn, cudaDataType in_t,
                      cudaDataType out_t, bool accumulate) {
        ok = ok && blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, outn, rows_, in, &one, Wt, in_t, in, X, in_t, in,
                                        accumulate ? &one : &zero, Y, out_t, outn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                           "an encoder product", err);
        return ok;
    };
    const uint8_t* host_layers = m.host + m.g_host;
    // a packed matrix of the host buffer staged on the card and decoded into the BF16 values the products read (the copy
    // stream orders the raw staging's uses). r.raw is one scratch buffer for all matrices, so a second layer's prefetch
    // waits behind the first layer's decodes on that stream; the packed copy is small beside the decoded staging.
    auto load_matrix = [&](const uint8_t* src, int rows_, int cols_, uint8_t* out) {
        if (!ok) return;
        ok = cuda_ok(cudaMemcpyAsync(r.raw, src, matrix_bytes(m.mtype, (uint64_t) rows_, (uint64_t) cols_),
                                     cudaMemcpyHostToDevice, cs), "streaming a layer", err);
        if (ok) basalt::kernels::dequant_bf16(m.mtype, r.raw, 0, rows_, cols_, (uint16_t*) out, cs);
    };
    auto fetch = [&](int l) {   // layer l into buffer l % 2 on the copy stream, once the layer before it there is done
        const int b = l & 1;
        if (l >= 2) cudaStreamWaitEvent(cs, freed[b], 0);
        const uint8_t* src = host_layers + (uint64_t) l * m.lh.bytes;
        uint8_t* L = r.layer[b];
        if (!m.quantized) {
            ok = ok && cuda_ok(cudaMemcpyAsync(L, src, m.ls.bytes, cudaMemcpyHostToDevice, cs), "streaming a layer", err);
        } else {
            load_matrix(src + m.lh.qkv, 3 * W, W, L + m.ls.qkv);
            load_matrix(src + m.lh.out, W, W, L + m.ls.out);
            load_matrix(src + m.lh.gate_up, 2 * F, W, L + m.ls.gate_up);
            load_matrix(src + m.lh.down, W, F, L + m.ls.down);
            ok = ok && cuda_ok(cudaMemcpyAsync(L + m.ls.attn_norm, src + m.lh.attn_norm, m.lh.bytes - m.lh.attn_norm,
                                               cudaMemcpyHostToDevice, cs), "streaming a layer", err);
        }
        cudaEventRecord(ready[b], cs);
    };
    try {
        if (ok) {
            if (!m.quantized) {
                ok = cuda_ok(cudaMemcpyAsync(r.globals, m.host, m.g_bytes, cudaMemcpyHostToDevice, s), "the encoder's weights", err);
            } else {
                // the patch embedding (fp32) and the norms as stored; the matrices decoded through the raw staging
                ok = cuda_ok(cudaMemcpyAsync(r.globals + m.gs.patch, m.host + m.gh.patch, m.g_host_plain,
                                             cudaMemcpyHostToDevice, s), "the encoder's weights", err);
                load_matrix(m.host + m.gh.merger, W, 4 * W, r.globals + m.gs.merger);
                load_matrix(m.host + m.gh.ad_in, E, W, r.globals + m.gs.ad_in);
                load_matrix(m.host + m.gh.ad_out, E, E, r.globals + m.gs.ad_out);
                ok = ok && cuda_ok(cudaEventRecord(gready, cs), "event", err) &&
                     cuda_ok(cudaStreamWaitEvent(s, gready, 0), "event", err);
            }
            if (m.layers > 0) fetch(0);
            if (m.layers > 1) fetch(1);
            // the patches: planar in the big buffer's second half, its rows in the first
            float* rowsf = (float*) r.big;
            float* pl = rowsf + (size_t) n * pp;
            ok = ok && cuda_ok(cudaMemcpyAsync(pl, planar.data(), planar.size() * 4, cudaMemcpyHostToDevice, s), "the picture", err);
            if (ok) v_patches(pl, gx, gy, m.patch, rowsf, s);
            ok = ok && blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, W, n, pp, &one, r.globals + m.gs.patch, CUDA_R_32F, pp,
                                            rowsf, CUDA_R_32F, pp, &zero, pl, CUDA_R_32F, W, CUBLAS_COMPUTE_32F,
                                            CUBLAS_GEMM_DEFAULT),
                               "the patch embedding", err);
            if (ok) kernels::rms_norm_rows(pl, (const float*) (r.globals + m.gs.ln_pre), r.x, n, W, m.eps, s);
        }
        for (int l = 0; ok && l < m.layers; ++l) {
            const int b = l & 1;
            cudaStreamWaitEvent(s, ready[b], 0);
            const uint8_t* L = r.layer[b];
            const uint16_t* qkv_w = (const uint16_t*) (L + m.ls.qkv);
            float* qkv = (float*) r.big;
            v_rms_bf16(r.x, (const float*) (L + m.ls.attn_norm), n, W, m.eps, r.h, s);
            if (!linear(r.h, qkv_w, qkv, n, W, 3 * W, CUDA_R_16BF, CUDA_R_32F, false)) break;
            v_qkv_rope(qkv, n, gx, H, hd, m.theta, r.q, r.k, r.v, s);
            // attention a block of queries at a time: scores [H][qb][n] fp32, then probabilities BF16 after them
            for (int q0 = 0; ok && q0 < n; q0 += kQueryBlock) {
                const int qb = std::min(kQueryBlock, n - q0);
                float* sc = (float*) r.big;
                uint16_t* pr = (uint16_t*) (r.big + (uint64_t) H * qb * n * 4);
                const float scale = 1.f / std::sqrt((float) hd);
                ok = blas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, qb, hd, &scale, r.k, CUDA_R_16BF, W,
                                                        hd, r.q + (size_t) q0 * W, CUDA_R_16BF, W, hd, &zero, sc, CUDA_R_32F, n,
                                                        (long long) qb * n, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                             "the encoder's scores", err);
                if (!ok) break;
                v_softmax_bf16(sc, (int64_t) H * qb, n, pr, s);
                ok = blas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, hd, qb, n, &one, r.v, CUDA_R_16BF, W, hd,
                                                        pr, CUDA_R_16BF, n, (long long) qb * n, &zero, r.h + (size_t) q0 * W,
                                                        CUDA_R_16BF, W, hd, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                             "the encoder's attention", err);
            }
            if (!linear(r.h, L + m.ls.out, r.x, n, W, W, CUDA_R_16BF, CUDA_R_32F, true)) break;
            v_rms_bf16(r.x, (const float*) (L + m.ls.ffn_norm), n, W, m.eps, r.h, s);
            // the MLP a chunk of rows at a time: gate|up fp32, then the gated product BF16 after it
            const int chunk = (int) std::max<uint64_t>(1, std::min<uint64_t>(n, r.big_bytes / ((uint64_t) F * 10)));
            for (int r0 = 0; ok && r0 < n; r0 += chunk) {
                const int rc = std::min(chunk, n - r0);
                float* gu = (float*) r.big;
                uint16_t* act = (uint16_t*) (r.big + (uint64_t) rc * 2 * F * 4);
                if (!linear(r.h + (size_t) r0 * W, L + m.ls.gate_up, gu, rc, W, 2 * F, CUDA_R_16BF, CUDA_R_32F, false)) break;
                v_swiglu(gu, rc, F, act, s);
                if (!linear(act, L + m.ls.down, r.x + (size_t) r0 * W, rc, F, W, CUDA_R_16BF, CUDA_R_32F, true)) break;
            }
            cudaEventRecord(freed[b], s);
            if (ok && l + 2 < m.layers) fetch(l + 2);
        }
        if (ok) {
            // the 2x2 merge, then the adapter: gelu(x . in^T) . out^T
            v_rms_bf16(r.x, (const float*) (r.globals + m.gs.pre_proj), n, W, m.text_eps, r.h, s);
            v_unfold2(r.h, gx, gy, W, r.q, s);
            linear(r.q, r.globals + m.gs.merger, r.k, nm, 4 * W, W, CUDA_R_16BF, CUDA_R_16BF, false);
            float* a = (float*) r.big;
            linear(r.k, r.globals + m.gs.ad_in, a, nm, W, E, CUDA_R_16BF, CUDA_R_32F, false);
            if (ok) v_gelu_bf16(a, (int64_t) nm * E, r.v, s);
            float* y = a + (size_t) nm * E;
            linear(r.v, r.globals + m.gs.ad_out, y, nm, E, E, CUDA_R_16BF, CUDA_R_32F, false);
            out.resize((size_t) nm * E);
            ok = ok && cuda_ok(cudaMemcpyAsync(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost, s), "the rows", err) &&
                 cuda_ok(cudaStreamSynchronize(s), "the encoder", err);
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    if (s) cudaStreamSynchronize(s);
    if (cs) cudaStreamSynchronize(cs);
    if (blas) cublasDestroy(blas);
    for (int i = 0; i < 2; ++i) {
        if (ready[i]) cudaEventDestroy(ready[i]);
        if (freed[i]) cudaEventDestroy(freed[i]);
    }
    if (gready) cudaEventDestroy(gready);
    if (s) cudaStreamDestroy(s);
    if (cs) cudaStreamDestroy(cs);
    if (base) cudaFree(base);
    return ok;
}

}  // namespace basalt::models::mistral5
