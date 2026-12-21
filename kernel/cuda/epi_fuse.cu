// Epilogue-fused QKV front-end: 7 kernels (best-case separate) vs 1 fused kernel.
// Model: Qwen3-TTS predictor layer, M=1 decode.  H=1024, HQ=16, HKV=8, D=128.
//
// path A (7 nodes): ln -> q_gemv -> k_gemv -> v_gemv -> qk_norm -> rope -> cache_write
// path B (1 node) : ln+qkv+qk_norm+rope+cache_write all inside one block-per-head kernel
//
// Both paths are captured into CUDA graphs and replayed, because the thing under test
// is the cost of graph nodes, not the CPU launch overhead.
// Methodology: random weights, 64 MB L2 flush before every replay, GPU idle.
//
// 这是 fusion-experiments.md 第 7.2 节那张表（7 节点 0.0412 ms vs 1 节点 0.0310 ms = 1.33x）
// 的独立探针。纯 CUDA，不依赖 torch，可以单独编译运行：
//
//   vcvars64.bat
//   nvcc -O3 -std=c++17 -arch=sm_120 -o epi_fuse.exe kernel\cuda\epi_fuse.cu
//   epi_fuse.exe
//
// 注意：正式实现（kernel/fused_qkv.py 的 _CUDA）比这个探针多了 mrope、残差 epilogue、
// MLP 和 attention；这里是用来决定"要不要做融合"的一次性实验，留作参考。
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CK(x)                                                                      \
    do {                                                                           \
        cudaError_t e_ = (x);                                                      \
        if (e_ != cudaSuccess) {                                                   \
            printf("CUDA ERR %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            exit(1);                                                               \
        }                                                                          \
    } while (0)

static const int H = 1024;      // hidden
static const int HQ = 16;       // q heads
static const int HKV = 8;       // kv heads
static const int D = 128;       // head_dim
static const int QROWS = HQ * D;   // 2048
static const int KVROWS = HKV * D; // 1024
static const int MAXPOS = 32;
static const float EPS = 1e-6f;
static const int ITERS = 100;

// ---------------------------------------------------------------- helpers

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__global__ void k_fill(unsigned long long seed, __nv_bfloat16* p, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        // small magnitudes so the layer stays in bf16 range
        p[i] = __float2bfloat16((float)((seed >> 11) & 0xFFFF) / 65536.0f - 0.5f);
    }
}

__global__ void k_flush(unsigned int* p, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) p[i] = (unsigned int)(i * 2654435761u) ^ 0x9E3779B9u;
}

// ---------------------------------------------------------------- path A (7 kernels)

__global__ void k_ln(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                     __nv_bfloat16* __restrict__ y, int n, float eps) {
    __shared__ float red[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = __bfloat162float(x[i]);
        s = fmaf(v, v, s);
    }
    s = warp_reduce_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) t += red[i];
        red[0] = t;
    }
    __syncthreads();
    const float scale = rsqrtf(red[0] / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const __nv_bfloat16 t = __float2bfloat16(__bfloat162float(x[i]) * scale);
        y[i] = __float2bfloat16(__bfloat162float(t) * __bfloat162float(w[i]));
    }
}

__global__ void k_gemv(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ W,
                       __nv_bfloat16* __restrict__ y, int rows, int K) {
    const int lane = threadIdx.x & 31;
    const int gwarps = gridDim.x * (blockDim.x >> 5);
    const int gwarp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    for (int row = gwarp; row < rows; row += gwarps) {
        const __nv_bfloat16* wrow = W + (size_t)row * K;
        float acc = 0.f;
        for (int it = 0; it < K / (32 * 8); ++it) {
            const int off = (it * 32 + lane) * 8;
            const float4 wv = *reinterpret_cast<const float4*>(wrow + off);
            const float4 xv = *reinterpret_cast<const float4*>(x + off);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __bfloat1622float2(w2[j]);
                const float2 xf = __bfloat1622float2(x2[j]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) y[row] = __float2bfloat16(acc);
    }
}

// one block per head: RMSNorm over head_dim
__global__ void k_qk_norm(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                          const __nv_bfloat16* __restrict__ qw, const __nv_bfloat16* __restrict__ kw,
                          float eps) {
    const int g = blockIdx.x, t = threadIdx.x;
    __nv_bfloat16* p = (g < HQ) ? q + (size_t)g * D : k + (size_t)(g - HQ) * D;
    const __nv_bfloat16* w = (g < HQ) ? qw : kw;
    __shared__ float red[8];
    const float v = __bfloat162float(p[t]);
    const float s = warp_reduce_sum(v * v);
    if ((t & 31) == 0) red[t >> 5] = s;
    __syncthreads();
    const float tot = red[0] + red[1] + red[2] + red[3];
    const float sc = rsqrtf(tot / (float)D + eps);
    const __nv_bfloat16 nb = __float2bfloat16(v * sc);
    p[t] = __float2bfloat16(__bfloat162float(nb) * __bfloat162float(w[t]));
}

// one block per head: half-rotate rope
__global__ void k_rope(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                       const __nv_bfloat16* __restrict__ cosT, const __nv_bfloat16* __restrict__ sinT,
                       int pos) {
    const int g = blockIdx.x, t = threadIdx.x;
    __nv_bfloat16* p = (g < HQ) ? q + (size_t)g * D : k + (size_t)(g - HQ) * D;
    __shared__ float buf[D];
    buf[t] = __bfloat162float(p[t]);
    __syncthreads();
    const float c = __bfloat162float(cosT[pos * D + t]);
    const float s = __bfloat162float(sinT[pos * D + t]);
    float out;
    if (t < D / 2) {
        out = buf[t] * c - buf[t + D / 2] * s;
    } else {
        out = buf[t] * c + buf[t - D / 2] * s;
    }
    p[t] = __float2bfloat16(out);
}

__global__ void k_cache(const __nv_bfloat16* __restrict__ kout, const __nv_bfloat16* __restrict__ vout,
                        __nv_bfloat16* __restrict__ kc, __nv_bfloat16* __restrict__ vc, int pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int head = i / D, d = i % D;
    if (i < KVROWS) {
        kc[(size_t)head * MAXPOS * D + (size_t)pos * D + d] = kout[i];
        vc[(size_t)head * MAXPOS * D + (size_t)pos * D + d] = vout[i];
    }
}

// ---------------------------------------------------------------- path B (1 kernel)

template <int BLOCK>
__global__ void __launch_bounds__(BLOCK) k_qkv_fused(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ lnw,
    const __nv_bfloat16* __restrict__ Wq, const __nv_bfloat16* __restrict__ Wk,
    const __nv_bfloat16* __restrict__ Wv, const __nv_bfloat16* __restrict__ qnw,
    const __nv_bfloat16* __restrict__ knw, const __nv_bfloat16* __restrict__ cosT,
    const __nv_bfloat16* __restrict__ sinT, int pos, __nv_bfloat16* __restrict__ qout,
    __nv_bfloat16* __restrict__ kc, __nv_bfloat16* __restrict__ vc, float eps) {
    __shared__ __align__(16) __nv_bfloat16 sh[H];
    __shared__ float fout[D];
    __shared__ float red[32];
    __shared__ float fpost[D];

    const int g = blockIdx.x;  // 0..HQ-1 q heads, HQ..HQ+HKV-1 k heads, rest v heads
    const int kind = (g < HQ) ? 0 : (g < HQ + HKV ? 1 : 2);
    const int head = (kind == 0) ? g : (kind == 1 ? g - HQ : g - HQ - HKV);
    const __nv_bfloat16* W = (kind == 0) ? Wq : (kind == 1 ? Wk : Wv);
    const int row0 = head * D;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int nwarp = BLOCK / 32;

    // ---- 1. input RMSNorm over the whole hidden vector (redundant per block, trivial cost)
    float s = 0.f;
    for (int i = t; i < H; i += BLOCK) {
        const float v = __bfloat162float(x[i]);
        s = fmaf(v, v, s);
    }
    s = warp_reduce_sum(s);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (t == 0) {
        float tot = 0.f;
        for (int i = 0; i < nwarp; ++i) tot += red[i];
        red[0] = tot;
    }
    __syncthreads();
    const float sc = rsqrtf(red[0] / (float)H + eps);
    for (int i = t; i < H; i += BLOCK) {
        const __nv_bfloat16 n = __float2bfloat16(__bfloat162float(x[i]) * sc);
        sh[i] = __float2bfloat16(__bfloat162float(n) * __bfloat162float(lnw[i]));
    }
    __syncthreads();

    // ---- 2. 128 dot products (one head's slice of the projection)
    for (int r = warp; r < D; r += nwarp) {
        const __nv_bfloat16* wrow = W + (size_t)(row0 + r) * H;
        float acc = 0.f;
        for (int it = 0; it < H / (32 * 8); ++it) {
            const int off = (it * 32 + lane) * 8;
            const float4 wv = *reinterpret_cast<const float4*>(wrow + off);
            const float4 xv = *reinterpret_cast<const float4*>(&sh[off]);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __bfloat1622float2(w2[j]);
                const float2 xf = __bfloat1622float2(x2[j]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) fout[r] = acc;
    }
    __syncthreads();

    // ---- 3a. value head: just store
    if (kind == 2) {
        if (t < D) vc[(size_t)head * MAXPOS * D + (size_t)pos * D + t] = __float2bfloat16(fout[t]);
        return;
    }

    // ---- 3b. q/k head: per-head RMSNorm, then rope, then store
    float sv = 0.f;
    if (t < D) sv = fout[t] * fout[t];
    sv = warp_reduce_sum(sv);
    if (lane == 0 && warp < D / 32) red[warp] = sv;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < D / 32; ++i) tot += red[i];
    const float nsc = rsqrtf(tot / (float)D + eps);
    const __nv_bfloat16* nw = (kind == 0) ? qnw : knw;
    if (t < D) {
        const __nv_bfloat16 nb = __float2bfloat16(fout[t] * nsc);
        fpost[t] = __float2bfloat16(__bfloat162float(nb) * __bfloat162float(nw[t]));
    }
    __syncthreads();
    if (t < D) {
        const float c = __bfloat162float(cosT[pos * D + t]);
        const float sn = __bfloat162float(sinT[pos * D + t]);
        float out;
        if (t < D / 2) {
            out = fpost[t] * c - fpost[t + D / 2] * sn;
        } else {
            out = fpost[t] * c + fpost[t - D / 2] * sn;
        }
        __nv_bfloat16* dst = (kind == 0) ? qout + (size_t)head * D
                                         : kc + (size_t)head * MAXPOS * D + (size_t)pos * D;
        dst[t] = __float2bfloat16(out);
    }
}

// ---------------------------------------------------------------- graph harness

static unsigned int* dFlush = nullptr;
static const size_t FLUSH_BYTES = 64ull * 1024 * 1024;

static __nv_bfloat16 *dX, *dLnW, *dWq, *dWk, *dWv, *dQnW, *dKnW, *dCos, *dSin;
static __nv_bfloat16 *dH, *dQ, *dK, *dV, *dQ2, *dKC, *dVC, *dKC2, *dVC2;
static cudaStream_t capS;

struct G {
    cudaGraphExec_t ex = nullptr;
};

static void launchA(cudaStream_t s, int pos, int gemvGrid, bool variant) {
    k_ln<<<1, 256, 0, s>>>(dX, dLnW, dH, H, EPS);
    k_gemv<<<gemvGrid, 256, 0, s>>>(dH, dWq, dQ, QROWS, H);
    k_gemv<<<gemvGrid, 256, 0, s>>>(dH, dWk, dK, KVROWS, H);
    k_gemv<<<gemvGrid, 256, 0, s>>>(dH, dWv, dV, KVROWS, H);
    k_qk_norm<<<HQ + HKV, D, 0, s>>>(dQ, dK, dQnW, dKnW, EPS);
    k_rope<<<HQ + HKV, D, 0, s>>>(dQ, dK, dCos, dSin, pos);
    k_cache<<<(KVROWS + 255) / 256, 256, 0, s>>>(dK, dV, dKC, dVC, pos);
    (void)variant;
}

template <int BLOCK>
static void launchB(cudaStream_t s, int pos) {
    k_qkv_fused<BLOCK><<<HQ + 2 * HKV, BLOCK, 0, s>>>(
        dX, dLnW, dWq, dWk, dWv, dQnW, dKnW, dCos, dSin, pos, dQ2, dKC2, dVC2, EPS);
}

template <typename F>
static G capture(F&& f) {
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(capS, cudaStreamCaptureModeGlobal));
    f(capS);
    CK(cudaStreamEndCapture(capS, &g));
    G out;
    CK(cudaGraphInstantiate(&out.ex, g, 0));
    CK(cudaGraphDestroy(g));
    return out;
}

static void flushL2() { k_flush<<<432, 256>>>(dFlush, FLUSH_BYTES / 4); }

static float timeGraph(G& g) {
    float total = 0.f;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int it = 0; it < ITERS; ++it) {
        flushL2();
        CK(cudaEventRecord(a));
        CK(cudaGraphLaunch(g.ex, 0));
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        total += ms;
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return total / ITERS;
}

// warm clocks: keep the same work flowing until 600 ms have elapsed (clock ramp on this laptop
// needs ~100 ms; a short burst would time the first iterations at the cold clock)
static void warmClocks(G& g) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    CK(cudaEventRecord(a));
    float ms = 0.f;
    do {
        for (int i = 0; i < 200; ++i) CK(cudaGraphLaunch(g.ex, 0));
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        cudaEventElapsedTime(&ms, a, b);
    } while (ms < 600.f);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    CK(cudaStreamCreate(&capS));
    CK(cudaMalloc(&dFlush, FLUSH_BYTES));
    CK(cudaMemset(dFlush, 1, FLUSH_BYTES));

    const size_t qbytes = (size_t)QROWS * H * 2, kvbytes = (size_t)KVROWS * H * 2;
    CK(cudaMalloc(&dWq, qbytes));
    CK(cudaMalloc(&dWk, kvbytes));
    CK(cudaMalloc(&dWv, kvbytes));
    CK(cudaMalloc(&dX, H * 2));
    CK(cudaMalloc(&dLnW, H * 2));
    CK(cudaMalloc(&dQnW, D * 2));
    CK(cudaMalloc(&dKnW, D * 2));
    CK(cudaMalloc(&dCos, MAXPOS * D * 2));
    CK(cudaMalloc(&dSin, MAXPOS * D * 2));
    CK(cudaMalloc(&dH, H * 2));
    CK(cudaMalloc(&dQ, (size_t)QROWS * 2));
    CK(cudaMalloc(&dK, (size_t)KVROWS * 2));
    CK(cudaMalloc(&dV, (size_t)KVROWS * 2));
    CK(cudaMalloc(&dQ2, (size_t)QROWS * 2));
    CK(cudaMalloc(&dKC, (size_t)KVROWS * MAXPOS * 2));
    CK(cudaMalloc(&dVC, (size_t)KVROWS * MAXPOS * 2));
    CK(cudaMalloc(&dKC2, (size_t)KVROWS * MAXPOS * 2));
    CK(cudaMalloc(&dVC2, (size_t)KVROWS * MAXPOS * 2));

    k_fill<<<512, 256>>>(11ull, dWq, (size_t)QROWS * H);
    k_fill<<<256, 256>>>(12ull, dWk, (size_t)KVROWS * H);
    k_fill<<<256, 256>>>(13ull, dWv, (size_t)KVROWS * H);
    k_fill<<<8, 256>>>(14ull, dX, H);
    k_fill<<<8, 256>>>(15ull, dLnW, H);
    k_fill<<<8, 256>>>(16ull, dQnW, D);
    k_fill<<<8, 256>>>(17ull, dKnW, D);
    k_fill<<<8, 256>>>(18ull, dCos, MAXPOS * D);
    k_fill<<<8, 256>>>(19ull, dSin, MAXPOS * D);
    CK(cudaDeviceSynchronize());
    // cos/sin in [-0.5,0.5) is fine for timing; make the norms sane (weight ~1)
    {
        __nv_bfloat16* host = (__nv_bfloat16*)malloc(H * 2);
        k_fill<<<8, 256>>>(15ull, dLnW, H);
        CK(cudaMemcpy(host, dLnW, H * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < H; ++i) host[i] = __float2bfloat16(1.0f + 0.02f * __bfloat162float(host[i]));
        CK(cudaMemcpy(dLnW, host, H * 2, cudaMemcpyHostToDevice));
        free(host);
    }
    CK(cudaDeviceSynchronize());

    const int POS = 7;
    const double qkv_mb = (double)(QROWS + 2 * KVROWS) * H * 2 / 1024.0 / 1024.0;
    printf("QKV weights = %.2f MB, heads = %d+%d+%d blocks\n\n", qkv_mb, HQ, HKV, HKV);

    // correctness: path A then path B, compare
    launchA(nullptr, POS, 216, false);
    CK(cudaDeviceSynchronize());
    launchB<512>(nullptr, POS);
    CK(cudaDeviceSynchronize());
    {
        __nv_bfloat16 *h1 = (__nv_bfloat16*)malloc((size_t)QROWS * 2);
        __nv_bfloat16 *h2 = (__nv_bfloat16*)malloc((size_t)QROWS * 2);
        CK(cudaMemcpy(h1, dQ, (size_t)QROWS * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h2, dQ2, (size_t)QROWS * 2, cudaMemcpyDeviceToHost));
        double maxd = 0, mag = 0;
        for (int i = 0; i < QROWS; ++i) {
            const double a = __bfloat162float(h1[i]), b = __bfloat162float(h2[i]);
            maxd = fmax(maxd, fabs(a - b));
            mag = fmax(mag, fabs(a));
        }
        __nv_bfloat16 *c1 = (__nv_bfloat16*)malloc((size_t)KVROWS * MAXPOS * 2);
        __nv_bfloat16 *c2 = (__nv_bfloat16*)malloc((size_t)KVROWS * MAXPOS * 2);
        CK(cudaMemcpy(c1, dKC, (size_t)KVROWS * MAXPOS * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(c2, dKC2, (size_t)KVROWS * MAXPOS * 2, cudaMemcpyDeviceToHost));
        double maxk = 0, magk = 0;
        for (int i = 0; i < KVROWS * MAXPOS; ++i) {
            const double a = __bfloat162float(c1[i]), b = __bfloat162float(c2[i]);
            maxk = fmax(maxk, fabs(a - b));
            magk = fmax(magk, fabs(a));
        }
        printf("correctness: q max|d| = %.3e (|q|max %.3e)   k cache max|d| = %.3e (|k|max %.3e)\n",
               maxd, mag, maxk, magk);
        free(h1); free(h2); free(c1); free(c2);
    }

    G gA = capture([&](cudaStream_t s) { launchA(s, POS, 216, false); });
    G gB256 = capture([&](cudaStream_t s) { launchB<256>(s, POS); });
    G gB512 = capture([&](cudaStream_t s) { launchB<512>(s, POS); });
    G gB1024 = capture([&](cudaStream_t s) { launchB<1024>(s, POS); });

    warmClocks(gA);
    const float tA = timeGraph(gA);
    const float t256 = timeGraph(gB256);
    const float t512 = timeGraph(gB512);
    const float t1024 = timeGraph(gB1024);

    printf("\n%-22s %10s %10s %8s\n", "variant", "ms", "GB/s", "vs A");
    printf("%-22s %10.4f %10.0f %8s\n", "A: 7 nodes", tA, qkv_mb / 1024.0 / (tA / 1000.0), "1.00x");
    printf("%-22s %10.4f %10.0f %8.2fx\n", "B: 1 node, 256thr", t256, qkv_mb / 1024.0 / (t256 / 1000.0), tA / t256);
    printf("%-22s %10.4f %10.0f %8.2fx\n", "B: 1 node, 512thr", t512, qkv_mb / 1024.0 / (t512 / 1000.0), tA / t512);
    printf("%-22s %10.4f %10.0f %8.2fx\n", "B: 1 node, 1024thr", t1024, qkv_mb / 1024.0 / (t1024 / 1000.0), tA / t1024);
    printf("\n(node overhead implied by A: %.2f us per node if B is pure compute)\n",
           (tA - t512) * 1000.0 / 6.0);
    return 0;
}
