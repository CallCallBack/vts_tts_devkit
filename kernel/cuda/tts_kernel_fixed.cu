// tts_kernel_fixed.cu
// predictor 的 2048 -> 1024 投影（bf16 输入、fp32 累加、bf16 输出）
//
// 对应 PyTorch:  y = F.linear(x, W, b)
//   x: [M, 2048] bf16   (M=2: past_hidden ‖ 首码本 embedding；M=1: 每个 decode step)
//   W: [1024, 2048] bf16  (nn.Linear 的 weight，行优先)
//   b: [1024] bf16        (每个输出通道一个偏置，所有行共用)
//   y: [M, 1024] bf16
//
// 与原 tts_kernel.cu 的差异（详见评审）：
//   1) m2 补齐花括号、shared 缓冲、__syncthreads()，归约从 for(j) 里移出来
//   2) 去掉 block-per-row 下错误的 `col>=1024` 早退（会让绝大多数 block 直接 return）
//   3) y 用行偏移写：y[n] / y[N+n]，原 y[0,n] 是逗号运算符，两行写到同一地址
//   4) m1 补上缺失的向量加载（w2 / x2 之前未定义）
//   5) K 用模板参数 + ITERS 循环，不再是“写死一轮”
//   6) 用 size_t 算偏移（Windows 上 long 是 32 位）
//   7) THREADS 必须 32 的倍数、K 必须 THREADS*8 的倍数，编译期检查

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace tts_proj {

constexpr int kK = 2048;   // in_features
constexpr int kN = 1024;   // out_features
constexpr int kVEC = 8;    // 每个线程一次搬 8 个 bf16 = 16 B

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// ---------------------------------------------------------------- M = 2
template <int K, int N, int THREADS>
__global__ void predictor_m2(
    const __nv_bfloat16* __restrict__ x,   // [2, K]
    const __nv_bfloat16* __restrict__ w,   // [N, K]
    const __nv_bfloat16* __restrict__ b,   // [N]
    __nv_bfloat16* __restrict__ y) {        // [2, N]
    static_assert(THREADS % 32 == 0, "THREADS 必须是 32 的倍数");
    static_assert(K % (THREADS * kVEC) == 0, "K 必须是 THREADS*8 的倍数");
    constexpr int ITERS = K / (THREADS * kVEC);
    constexpr int NW = THREADS / 32;

    const int n = blockIdx.x;      // 一个 block 负责一行输出 n
    if (n >= N) return;            // 整块一致，放在 __syncthreads() 之前是安全的

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const __nv_bfloat16* wrow = w + static_cast<std::size_t>(n) * K;

    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int off = (it * THREADS + tid) * kVEC;   // 16 B 对齐

        // 16 B 搬运；按 bf16x2 解释成 4 组
        const float4 wv = *reinterpret_cast<const float4*>(wrow + off);
        const float4 x0v = *reinterpret_cast<const float4*>(x + off);
        const float4 x1v = *reinterpret_cast<const float4*>(x + K + off);

        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* x02 = reinterpret_cast<const __nv_bfloat162*>(&x0v);
        const __nv_bfloat162* x12 = reinterpret_cast<const __nv_bfloat162*>(&x1v);

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __bfloat1622float2(w2[j]);
            const float2 f0 = __bfloat1622float2(x02[j]);
            const float2 f1 = __bfloat1622float2(x12[j]);
            a0 = fmaf(wf.x, f0.x, a0);
            a0 = fmaf(wf.y, f0.y, a0);
            a1 = fmaf(wf.x, f1.x, a1);
            a1 = fmaf(wf.y, f1.y, a1);
        }
    }

    // warp 内归约（在 for 循环外！）
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);

    __shared__ float s0[NW];
    __shared__ float s1[NW];
    if (lane == 0) {
        s0[warp] = a0;
        s1[warp] = a1;
    }
    __syncthreads();

    if (warp == 0) {
        a0 = (lane < NW) ? s0[lane] : 0.f;
        a1 = (lane < NW) ? s1[lane] : 0.f;
        a0 = warp_reduce_sum(a0);
        a1 = warp_reduce_sum(a1);

        if (lane == 0) {
            const float bias = __bfloat162float(b[n]);   // 读一次，两行共用
            y[n] = __float2bfloat16(a0 + bias);           // y[0, n]
            y[N + n] = __float2bfloat16(a1 + bias);       // y[1, n]
        }
    }
}

// ---------------------------------------------------------------- M = 1
template <int K, int N, int THREADS>
__global__ void predictor_m1(
    const __nv_bfloat16* __restrict__ x,   // [K]
    const __nv_bfloat16* __restrict__ w,   // [N, K]
    const __nv_bfloat16* __restrict__ b,   // [N]
    __nv_bfloat16* __restrict__ y) {        // [N]
    static_assert(THREADS % 32 == 0, "THREADS 必须是 32 的倍数");
    static_assert(K % (THREADS * kVEC) == 0, "K 必须是 THREADS*8 的倍数");
    constexpr int ITERS = K / (THREADS * kVEC);
    constexpr int NW = THREADS / 32;

    const int n = blockIdx.x;
    if (n >= N) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const __nv_bfloat16* wrow = w + static_cast<std::size_t>(n) * K;

    float acc = 0.f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int off = (it * THREADS + tid) * kVEC;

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

    __shared__ float warp_sums[NW];
    if (lane == 0) warp_sums[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        acc = (lane < NW) ? warp_sums[lane] : 0.f;
        acc = warp_reduce_sum(acc);
        if (lane == 0) y[n] = __float2bfloat16(acc + __bfloat162float(b[n]));
    }
}

}  // namespace tts_proj

// ---------------------------------------------------------------- 启动方式
// dim3 grid(1024), block(256);   // grid.x = N
// tts_proj::predictor_m2<2048, 1024, 256><<<grid, block, 0, stream>>>(x, w, b, y);
// tts_proj::predictor_m1<2048, 1024, 256><<<grid, block, 0, stream>>>(x, w, b, y);
//
// 前提：x / w / b 连续，且首地址 16 B 对齐（PyTorch 张量默认 256 B 对齐）。
