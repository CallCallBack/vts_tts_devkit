"""Epilogue 融合：把一层解码的 [input_layernorm + q/k/v 投影 + per-head RMSNorm + RoPE]
合成一个 kernel（一个 block 一个 head）。

替换掉的 torch 节点（每层约 20 个）：
    input_layernorm  (~5)  q_proj  k_proj  v_proj  (3)  q_norm (~5)  k_norm (~5)
    apply_rotary_pos_emb (~6)  transpose/contiguous (~2)
融合后：1 个节点。

设计要点
--------
* M=1 解码，所以每个投影都是 GEMV；block 数 = HQ + 2*HKV = 32，一个 block 负责一个 head
  的 128 行权重。per-head RMSNorm 和 RoPE 只需要这 128 个数，全在块内，**不需要 grid barrier**。
  （这正是它和之前 cooperative 融合 0.85x 的关键区别。）
* input_layernorm 在每个 block 里冗余算一遍（H 只有 1024/2048，代价可忽略），换来一个节点。
* k/v 写到独立缓冲，仍交给 transformers 的 StaticCache.update() 落盘 —— 不碰 cache 语义，
  风险最小；省下的是投影/norm/rope 那一串节点。

实测（.cache/epi_fuse.cu，predictor 形状，8 MB QKV）：
    7 个独立节点 0.0412 ms (189 GB/s)
    1 个融合节点 0.0310 ms (252 GB/s) = 1.33x，已贴着该尺寸的带宽上限。
"""
from __future__ import annotations

import os

import torch
from torch.utils.cpp_extension import load_inline

# 仅用于 profile：多算一次 attention 再丢弃（输出不变，只多花时间），
# 用它和正常跑的差值量 attention 在模型里的真实开销。默认关闭。
_EXTRA_ATTN = os.environ.get("VTS_EXTRA_ATTN") == "1"

HQ = 16
HKV = 8
D = 128
BLOCK = 1024

_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

void qkv_launch(int H, const void* x, const void* lnw, const void* wq, const void* wk, const void* wv,
                const void* qnw, const void* knw, const void* cos, const void* sin,
                void* qout, void* kout, void* vout, float eps, int mrope, cudaStream_t stream);
void proj_res_launch(const void* x, const void* w, const void* res, void* y, int rows, int K,
                     cudaStream_t stream);
void mlp_gu_launch(int H, const void* x, const void* lnw, const void* wg, const void* wu, void* act,
                   int rows, float eps, cudaStream_t stream);
void attn_launch(const void* q, const void* kc, const void* vc, const void* pos, void* out,
                 int max_seq, float scale, cudaStream_t stream);

void fused_qkv(torch::Tensor x, torch::Tensor lnw, torch::Tensor wq, torch::Tensor wk, torch::Tensor wv,
               torch::Tensor qnw, torch::Tensor knw, torch::Tensor cos, torch::Tensor sin,
               torch::Tensor qout, torch::Tensor kout, torch::Tensor vout, double eps, bool mrope) {
    const int64_t H = x.numel();
    TORCH_CHECK(H == 1024 || H == 2048, "hidden must be 1024 or 2048");
    TORCH_CHECK(lnw.numel() == H, "ln weight size");
    TORCH_CHECK(wq.size(0) == 16 * 128 && wq.size(1) == H, "wq shape");
    TORCH_CHECK(wk.size(0) == 8 * 128 && wk.size(1) == H, "wk shape");
    TORCH_CHECK(wv.size(0) == 8 * 128 && wv.size(1) == H, "wv shape");
    TORCH_CHECK(cos.numel() == (mrope ? 3 * 128 : 128) && sin.numel() == cos.numel(), "rope table size");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && wq.scalar_type() == at::kBFloat16, "bf16 only");
    qkv_launch((int)H, x.data_ptr(), lnw.data_ptr(), wq.data_ptr(), wk.data_ptr(), wv.data_ptr(),
               qnw.data_ptr(), knw.data_ptr(), cos.data_ptr(), sin.data_ptr(),
               qout.data_ptr(), kout.data_ptr(), vout.data_ptr(), (float)eps, mrope ? 1 : 0,
               at::cuda::getCurrentCUDAStream());
}

// out = W @ x + residual   （o_proj / down_proj 的残差 epilogue，out 可与 residual 同一块显存）
void fused_proj_res(torch::Tensor x, torch::Tensor w, torch::Tensor res, torch::Tensor out) {
    const int64_t K = x.numel();
    const int64_t rows = w.size(0);
    TORCH_CHECK(w.size(1) == K, "shape mismatch");
    TORCH_CHECK(res.numel() == rows && out.numel() == rows, "residual/out size");
    TORCH_CHECK(K % 256 == 0, "K must be a multiple of 256");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16, "bf16 only");
    proj_res_launch(x.data_ptr(), w.data_ptr(), res.data_ptr(), out.data_ptr(), (int)rows, (int)K,
                    at::cuda::getCurrentCUDAStream());
}

// post_attention_layernorm + gate/up + SiLU*Mul  ->  act
void fused_mlp_gu(torch::Tensor x, torch::Tensor lnw, torch::Tensor wg, torch::Tensor wu,
                  torch::Tensor out, double eps) {
    const int64_t H = x.numel();
    const int64_t rows = wg.size(0);
    TORCH_CHECK(H == 1024 || H == 2048, "hidden must be 1024 or 2048");
    TORCH_CHECK(wg.size(1) == H && wu.size(1) == H && wu.size(0) == rows, "gate/up shape");
    TORCH_CHECK(out.numel() == rows, "act size");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && wg.scalar_type() == at::kBFloat16, "bf16 only");
    mlp_gu_launch((int)H, x.data_ptr(), lnw.data_ptr(), wg.data_ptr(), wu.data_ptr(), out.data_ptr(),
                  (int)rows, (float)eps, at::cuda::getCurrentCUDAStream());
}

// 解码 attention：q 只有 1 个 token，直接做 1 x (pos+1) 的 GQA，不复制 kv、不碰被 mask 的部分
void fused_attn(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pos,
                torch::Tensor out, double scale) {
    TORCH_CHECK(q.numel() == 16 * 128 && out.numel() == q.numel(), "q/out size");
    TORCH_CHECK(kc.dim() == 4 && kc.size(1) == 8 && kc.size(3) == 128, "cache shape");
    TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous(), "cache must be contiguous");
    TORCH_CHECK(kc.scalar_type() == at::kBFloat16, "bf16 only");
    TORCH_CHECK(pos.scalar_type() == at::kLong, "pos must be int64 (kernel reads long long)");
    attn_launch(q.data_ptr(), kc.data_ptr(), vc.data_ptr(), pos.data_ptr(), out.data_ptr(),
                (int)kc.size(2), (float)scale, at::cuda::getCurrentCUDAStream());
}
"""

_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

constexpr int HQ = 16, HKV = 8, D = 128, BLOCK = 1024;

__device__ __forceinline__ float warp_reduce_sum(float v) {  // 归约逻辑写强制内联
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

template <int H>
/* __launch_bounds__ 为 Kernel 的启动配置：每个 Block 多少线程、期望 SM 上至少驻留
   多少个 Block，提前“承诺”给编译器，编译器据此倒推出每个线程的寄存器预算，
   并强行将寄存器用量控制在这个预算之内 */
__global__ void __launch_bounds__(BLOCK) k_qkv_fused(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ lnw,
    const __nv_bfloat16* __restrict__ Wq, const __nv_bfloat16* __restrict__ Wk,
    const __nv_bfloat16* __restrict__ Wv, const __nv_bfloat16* __restrict__ qnw,
    const __nv_bfloat16* __restrict__ knw, const __nv_bfloat16* __restrict__ cosT,
    const __nv_bfloat16* __restrict__ sinT, __nv_bfloat16* __restrict__ qout,
    __nv_bfloat16* __restrict__ kout, __nv_bfloat16* __restrict__ vout, const float eps,
    const bool mrope) {
    __shared__ __align__(16) __nv_bfloat16 sh[H];
    __shared__ float fout[D];
    __shared__ float fpost[D];
    __shared__ float red[32];

    const int g = blockIdx.x;  // 0..15 q heads, 16..23 k heads, 24..31 v heads
    const int kind = (g < HQ) ? 0 : (g < HQ + HKV ? 1 : 2);
    const int head = (kind == 0) ? g : (kind == 1 ? g - HQ : g - HQ - HKV);
    const __nv_bfloat16* W = (kind == 0) ? Wq : (kind == 1 ? Wk : Wv);

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    constexpr int NWARP = BLOCK / 32;

    // ---- input_layernorm（每块冗余计算，H 很小，代价可忽略）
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
        for (int i = 0; i < NWARP; ++i) tot += red[i];
        red[0] = tot;
    }
    __syncthreads();
    const float sc = rsqrtf(red[0] / (float)H + eps);
    for (int i = t; i < H; i += BLOCK) {
        const __nv_bfloat16 n = __float2bfloat16(__bfloat162float(x[i]) * sc);
        sh[i] = __float2bfloat16(__bfloat162float(n) * __bfloat162float(lnw[i]));
    }
    __syncthreads();

    // ---- 本 head 的 128 行投影（warp-per-row）
    for (int r = warp; r < D; r += NWARP) {
        const __nv_bfloat16* wrow = W + (size_t)(head * D + r) * H;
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
        // 与 torch 的 kernel 边界对齐：原实现把投影结果存成 bf16 再进 RMSNorm
        if (lane == 0) fout[r] = __bfloat162float(__float2bfloat16(acc));
    }
    __syncthreads();

    if (kind == 2) {  // value：不需要 norm/rope
        if (t < D) vout[head * D + t] = __float2bfloat16(fout[t]);
        return;
    }

    // ---- per-head RMSNorm（只在本块 128 个数上）
    float sv = (t < D) ? fout[t] * fout[t] : 0.f;
    sv = warp_reduce_sum(sv);
    if (lane == 0 && warp < D / 32) red[warp] = sv;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < D / 32; ++i) tot += red[i];
    const float nsc = rsqrtf(tot / (float)D + eps);
    const __nv_bfloat16* nw = (kind == 0) ? qnw : knw;
    if (t < D) {
        const __nv_bfloat16 nb = __float2bfloat16(fout[t] * nsc);
        // 显式往返 bf16→float：torch 的扩展编译禁用了 bf16 隐式转换
        const float nv = __bfloat162float(__float2bfloat16(__bfloat162float(nb) * __bfloat162float(nw[t])));
        fpost[t] = nv;
    }
    __syncthreads();

    // ---- half-rotate RoPE（talker 的 MRoPE：按 [24,20,20] 分段选模态，段序 0,1,2,0,1,2）
    if (t < D) {
        int m = 0;
        if (mrope) {
            m = (t < 24) ? 0 : (t < 44) ? 1 : (t < 64) ? 2
              : (t < 88) ? 0 : (t < 108) ? 1 : 2;
        }
        const float c = __bfloat162float(cosT[m * D + t]);
        const float sn = __bfloat162float(sinT[m * D + t]);
        const float out = (t < D / 2) ? (fpost[t] * c - fpost[t + D / 2] * sn)
                                     : (fpost[t] * c + fpost[t - D / 2] * sn);
        if (kind == 0)
            qout[head * D + t] = __float2bfloat16(out);
        else
            kout[head * D + t] = __float2bfloat16(out);
    }
}

}  // namespace

void qkv_launch(int H, const void* x, const void* lnw, const void* wq, const void* wk, const void* wv,
                const void* qnw, const void* knw, const void* cos, const void* sin,
                void* qout, void* kout, void* vout, float eps, int mrope, cudaStream_t stream) {
#define VTS_LAUNCH(HH)                                                                       \
    k_qkv_fused<HH><<<HQ + 2 * HKV, BLOCK, 0, stream>>>(                                     \
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)lnw, (const __nv_bfloat16*)wq,        \
        (const __nv_bfloat16*)wk, (const __nv_bfloat16*)wv, (const __nv_bfloat16*)qnw,       \
        (const __nv_bfloat16*)knw, (const __nv_bfloat16*)cos, (const __nv_bfloat16*)sin,     \
        (__nv_bfloat16*)qout, (__nv_bfloat16*)kout, (__nv_bfloat16*)vout, eps, mrope != 0)
    if (H == 1024) {
        VTS_LAUNCH(1024);
    } else {
        VTS_LAUNCH(2048);
    }
#undef VTS_LAUNCH
}

// ---------------------------------------------------------------- o_proj / down_proj + 残差

__global__ void k_gemv_res(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ W,
                           const __nv_bfloat16* __restrict__ res, __nv_bfloat16* __restrict__ y,
                           int rows, int K) {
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
        if (lane == 0) {
            // 与 torch 的 kernel 边界一致：投影结果先是 bf16，再和残差做一次 bf16 加法
            const float proj = __bfloat162float(__float2bfloat16(acc));
            y[row] = __float2bfloat16(proj + __bfloat162float(res[row]));
        }
    }
}

void proj_res_launch(const void* x, const void* w, const void* res, void* y, int rows, int K,
                     cudaStream_t stream) {
    const int grid = rows >= 216 ? 216 : (rows > 0 ? rows : 1);
    k_gemv_res<<<grid, 256, 0, stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (const __nv_bfloat16*)res,
        (__nv_bfloat16*)y, rows, K);
}

// ---------------------------------------------------------------- post_ln + gate/up + SiLU*Mul

template <int H>
__global__ void __launch_bounds__(256) k_mlp_gu(const __nv_bfloat16* __restrict__ x,
                                                const __nv_bfloat16* __restrict__ lnw,
                                                const __nv_bfloat16* __restrict__ Wg,
                                                const __nv_bfloat16* __restrict__ Wu,
                                                __nv_bfloat16* __restrict__ act, const int rows,
                                                const float eps) {
    __shared__ __align__(16) __nv_bfloat16 sh[H];
    __shared__ float red[8];

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;

    // post_attention_layernorm：每块冗余算一遍（H 很小），省掉那 5 个节点
    float s = 0.f;
    for (int i = t; i < H; i += 256) {
        const float v = __bfloat162float(x[i]);
        s = fmaf(v, v, s);
    }
    s = warp_reduce_sum(s);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float sc = rsqrtf(tot / (float)H + eps);
    for (int i = t; i < H; i += 256) {
        const __nv_bfloat16 n = __float2bfloat16(__bfloat162float(x[i]) * sc);
        sh[i] = __float2bfloat16(__bfloat162float(n) * __bfloat162float(lnw[i]));
    }
    __syncthreads();

    const int gwarp = blockIdx.x * 8 + warp;
    const int stride = gridDim.x * 8;
    for (int row = gwarp; row < rows; row += stride) {
        const __nv_bfloat16* wg = Wg + (size_t)row * H;
        const __nv_bfloat16* wu = Wu + (size_t)row * H;
        float ag = 0.f, au = 0.f;
        for (int it = 0; it < H / (32 * 8); ++it) {
            const int off = (it * 32 + lane) * 8;
            const float4 gv = *reinterpret_cast<const float4*>(wg + off);
            const float4 uv = *reinterpret_cast<const float4*>(wu + off);
            const float4 xv = *reinterpret_cast<const float4*>(&sh[off]);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 gf = __bfloat1622float2(g2[j]);
                const float2 uf = __bfloat1622float2(u2[j]);
                const float2 xf = __bfloat1622float2(x2[j]);
                ag = fmaf(gf.x, xf.x, ag);
                ag = fmaf(gf.y, xf.y, ag);
                au = fmaf(uf.x, xf.x, au);
                au = fmaf(uf.y, xf.y, au);
            }
        }
        ag = warp_reduce_sum(ag);
        au = warp_reduce_sum(au);
        if (lane == 0) {
            const float g = __bfloat162float(__float2bfloat16(ag));  // 对应 torch 的独立 kernel 边界
            const float u = __bfloat162float(__float2bfloat16(au));
            const float sil = g / (1.0f + __expf(-g));                // SiLU，fp32 算完取整回 bf16
            act[row] = __float2bfloat16(__bfloat162float(__float2bfloat16(sil)) * u);
        }
    }
}

void mlp_gu_launch(int H, const void* x, const void* lnw, const void* wg, const void* wu, void* act,
                   int rows, float eps, cudaStream_t stream) {
    const int grid = (rows + 7) / 8;
    if (H == 1024) {
        k_mlp_gu<1024><<<grid, 256, 0, stream>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)lnw, (const __nv_bfloat16*)wg,
            (const __nv_bfloat16*)wu, (__nv_bfloat16*)act, rows, eps);
    } else {
        k_mlp_gu<2048><<<grid, 256, 0, stream>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)lnw, (const __nv_bfloat16*)wg,
            (const __nv_bfloat16*)wu, (__nv_bfloat16*)act, rows, eps);
    }
}

// ---------------------------------------------------------------- 解码 attention
//
// 模型原本的路径（transformers sdpa）：
//   use_gqa_in_sdpa() 在有 mask 时返回 False  ->  repeat_kv 把 8 头复制成 16 头
//   ->  带 float mask 的 sdpa（fallback 到 math kernel），且 kv 长度是 max_cache_len(2048)。
// 也就是说：每层都按 2048 个 key 算一次，而真正有效的只有 pos+1 个，还多拷了 24 MB。
//
// 这里直接算 1 x (pos+1) 的 GQA：不复制 kv、不越界读被 mask 的部分，pos 由设备端读。

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    return v;
}

__global__ void __launch_bounds__(256) k_attn_decode(const __nv_bfloat16* __restrict__ q,
                                                     const __nv_bfloat16* __restrict__ kc,
                                                     const __nv_bfloat16* __restrict__ vc,
                                                     const long long* __restrict__ pos_p,
                                                     __nv_bfloat16* __restrict__ out,
                                                     const int MAXSEQ, const float scale) {
    extern __shared__ float sm[];
    float* sc = sm;           // MAXSEQ 个分数
    float* qf = sm + MAXSEQ;  // D 个 q
    float* part = qf + D;     // 2 * D 个部分和
    __shared__ float red[8];

    const int head = blockIdx.x;
    const int kv = head >> 1;  // HQ/HKV == 2
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int npos = (int)(pos_p[0] + 1);  // 有效 key 个数（含当前位）

    if (t < D) qf[t] = __bfloat162float(q[(size_t)head * D + t]);
    __syncthreads();

    // 1) 分数：warp 轮流处理 key，lane 轮流处理 head_dim
    const __nv_bfloat16* kbase = kc + (size_t)kv * MAXSEQ * D;
    for (int j = warp; j < npos; j += 8) {
        const __nv_bfloat16* kj = kbase + (size_t)j * D;
        float acc = 0.f;
        for (int i = lane; i < D; i += 32) acc = fmaf(qf[i], __bfloat162float(kj[i]), acc);
        acc = warp_reduce_sum(acc);
        if (lane == 0) sc[j] = acc * scale;
    }
    __syncthreads();

    // 2) softmax（只在前 npos 个上做）
    float m = -3.4e38f;
    for (int j = t; j < npos; j += 256) m = fmaxf(m, sc[j]);
    m = warp_reduce_max(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    float mm = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) mm = fmaxf(mm, red[i]);
    __syncthreads();

    float s = 0.f;
    for (int j = t; j < npos; j += 256) {
        const float e = __expf(sc[j] - mm);
        sc[j] = e;
        s += e;
    }
    s = warp_reduce_sum(s);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    float tot = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) tot += red[i];
    const float inv = 1.f / tot;
    for (int j = t; j < npos; j += 256) sc[j] *= inv;
    __syncthreads();

    // 3) 加权和：256 线程 = 2 组 x 128 维，组间按 key 交替，最后合并
    const int group = t >> 7;
    const int d = t & 127;
    const __nv_bfloat16* vbase = vc + (size_t)kv * MAXSEQ * D;
    float acc = 0.f;
    for (int j = group; j < npos; j += 2)
        acc = fmaf(sc[j], __bfloat162float(vbase[(size_t)j * D + d]), acc);
    part[group * D + d] = acc;
    __syncthreads();
    if (t < D) out[(size_t)head * D + t] = __float2bfloat16(part[t] + part[D + t]);
}

void attn_launch(const void* q, const void* kc, const void* vc, const void* pos, void* out,
                 int max_seq, float scale, cudaStream_t stream) {
    const size_t smem = (size_t)(max_seq + D + 2 * D) * sizeof(float);
    k_attn_decode<<<HQ, 256, smem, stream>>>((const __nv_bfloat16*)q, (const __nv_bfloat16*)kc,
                                             (const __nv_bfloat16*)vc, (const long long*)pos,
                                             (__nv_bfloat16*)out, max_seq, scale);
}
"""

_ext = None
_orig_forward = None
_stats = {"fast": 0, "slow": 0, "attn": 0}


def _short_path(p) -> str | None:
    """取 8.3 短路径（没有空格的那种）。未启用 8.3 时返回 None。"""
    try:
        import ctypes
        from pathlib import Path

        buf = ctypes.create_unicode_buffer(1024)
        n = ctypes.windll.kernel32.GetShortPathNameW(str(p), buf, 1024)
        out = buf.value if n else ""
        return out if out and " " not in out else None
    except Exception:
        return None


def _prepare_temp() -> str:
    """给 nvcc 找一个**可写、且路径无空格**的临时目录。

    两个坑都踩过：
      * %TEMP% 在本机写不进去 -> nvcc fatal: Could not open output file ...tmpxft_*
      * 目录带空格（项目就在 "VTube Studio" 下）-> nvcc 直接返回 1，**一个字都不报**

    优先顺序：VTS_BUILD_TMP > 8.3 短路径 > 仓库所在盘根目录下的无空格目录 > %TEMP%
    """
    import os
    import tempfile
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cands: list[Path] = []
    if os.environ.get("VTS_BUILD_TMP"):
        cands.append(Path(os.environ["VTS_BUILD_TMP"]))
    base = root / ".cache" / "tmp"
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    short = _short_path(base)
    if short:
        cands.append(Path(short))
    cands.append(Path(root.anchor) / "vts_tmp")          # 早期建的 junction，指回 .cache\tmp
    cands.append(Path(root.anchor) / "vts_ai_build_tmp")  # 盘根目录下的无空格目录
    if os.environ.get("TEMP"):
        cands.append(Path(os.environ["TEMP"]))
    for p in cands:
        if " " in str(p):
            continue
        try:
            p.mkdir(parents=True, exist_ok=True)
            probe = p / ".vts_write_test"
            probe.write_text("x", encoding="ascii")
            probe.unlink()
        except OSError:
            continue
        os.environ["TMP"] = str(p)
        os.environ["TEMP"] = str(p)
        return str(p)
    # 实在没有无空格目录：退回项目内（nvcc 可能静默失败，由调用方报错）
    try:
        os.environ["TMP"] = str(base)
        os.environ["TEMP"] = str(base)
        return str(base)
    except OSError:
        return ""


def _prepare_env() -> None:
    """补齐手动编译扩展的环境。

    服务进程可能是面板/管线随手拉起的：没有 vcvars、PATH 里没有 ninja、
    TORCH_EXTENSIONS_DIR 也没设（默认的 %LOCALAPPDATA% 在本机还权限不足）。
    这里只补三样不改变语义的东西；真编译不了就抛异常，由调用方回退普通实现。
    """
    import os
    import shutil
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    if not os.environ.get("TORCH_EXTENSIONS_DIR"):
        os.environ["TORCH_EXTENSIONS_DIR"] = str(root / ".cache" / "torch_ext")
    _prepare_temp()  # nvcc 的临时目录必须可写且无空格
    if shutil.which("ninja") is None:
        for base in (r"C:\Program Files (x86)\Microsoft Visual Studio",
                     r"C:\Program Files\Microsoft Visual Studio"):
            for p in Path(base).glob("*/*/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja"):
                if (p / "ninja.exe").is_file():
                    os.environ["PATH"] = str(p) + os.pathsep + os.environ["PATH"]
                    break
    if shutil.which("nvcc") is None:
        cuda = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
        if cuda and (Path(cuda) / "bin" / "nvcc.exe").is_file():
            os.environ["PATH"] = str(Path(cuda) / "bin") + os.pathsep + os.environ["PATH"]


def _ext_dir():
    import os
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    return Path(os.environ.get("TORCH_EXTENSIONS_DIR") or (root / ".cache" / "torch_ext"))


def _fix_generated_encoding() -> None:
    """把 torch 生成的 .cu/.cpp 转成 UTF-8（带 BOM），并规范化行尾。

    torch 的 _maybe_write() 用 open(filename, 'w') 且不指定编码，于是按系统代码页落盘
    （中文 Windows 是 cp936）：注释里的中文变成 GBK 字节，任何按 UTF-8 打开的工具都是乱码，
    GBK 尾字节碰上 0x5C 还可能把行接起来。

    行尾要特别小心：文本模式写入会把已有的 "\\n" 再翻译成 "\\r\\n"，得到 "\\r\\r\\n"，
    VS Code 会把多出来的 CR 当成一次换行 —— 表现就是每行之间多一个空行、特别松散。
    所以先归一成 "\\n"，再显式用 newline="\\r\\n" 写。
    """
    d = _ext_dir() / "vts_fused_qkv"
    for name in ("cuda.cu", "main.cpp"):
        p = d / name
        if not p.is_file():
            continue
        raw = p.read_bytes()
        text = None
        for enc in ("utf-8-sig", "utf-8", "gbk", "cp936"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            continue
        # 先把病态的 \r\r\n 整体塌成一个换行，再归一其余的 \r\n / 孤立 \r。
        # 直接 replace("\r\n","\n") 会留下一个孤立 CR，再被算成一次换行，
        # 结果就是每行之间多一个空行（VS Code 里看着特别松散）。
        norm = text.replace("\r\r\n", "\n").replace("\r\n", "\n").replace("\r", "\n")
        with open(p, "w", encoding="utf-8-sig", newline="\r\n") as fh:
            fh.write(norm)


def _load_prebuilt():
    """直接加载编译好的 .pyd，绕开 torch 的构建系统。

    为什么需要这条：面板/管线拉起 tts_server 时环境里没有 MSVC，而
    torch.utils.cpp_extension 即使只是加载缓存也要 `where cl` 成功，否则直接抛异常。
    kernel 是固定的，编译一次就够了，运行期按普通扩展加载即可。
    版本/ABI 不匹配会抛异常，由调用方回退普通实现。
    """
    import importlib.util

    pyd = _ext_dir() / "vts_fused_qkv" / "vts_fused_qkv.pyd"
    if not pyd.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location("vts_fused_qkv", pyd)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not all(hasattr(mod, n) for n in
                   ("fused_qkv", "fused_proj_res", "fused_mlp_gu", "fused_attn")):
            return None  # 旧版本 .pyd，交给 load_inline 重编
        return mod
    except Exception:
        return None


def load():
    global _ext
    if _ext is None:
        pre = _load_prebuilt()
        if pre is not None:
            _ext = pre
        else:
            _prepare_env()
            _ext = load_inline(
                name="vts_fused_qkv",
                cpp_sources=_CPP,
                cuda_sources=_CUDA,
                functions=["fused_qkv", "fused_proj_res", "fused_mlp_gu", "fused_attn"],
                extra_cuda_cflags=["-O3"],
                verbose=False,
            )
        _fix_generated_encoding()  # 生成文件的注释统一成 UTF-8（不影响编译，只为可读）
    return _ext


def _bufs(attn, H, I, device):
    """q/k/v/h/act/attn_out 缓冲，按模块缓存（CUDA graph capture 期间不要再分配）。"""
    b = getattr(attn, "_vts_qkv_bufs", None)
    if b is None or b[0].device != device or b[3].numel() != H or b[4].numel() != I:
        bf16 = torch.bfloat16
        b = (
            torch.empty(HQ * D, dtype=bf16, device=device),
            torch.empty(HKV * D, dtype=bf16, device=device),
            torch.empty(HKV * D, dtype=bf16, device=device),
            torch.empty(H, dtype=bf16, device=device),
            torch.empty(I, dtype=bf16, device=device),
            torch.empty(HQ * D, dtype=bf16, device=device),
        )
        attn._vts_qkv_bufs = b
    return b


def _mrope_ok(cos) -> bool:
    """talker 的 MRoPE：cos 是 [3,1,1,128]，kernel 内按 [24,20,20] 分段取模态。"""
    return cos.numel() == 3 * D


def _fast_ok(hidden_states, attn, position_embeddings, past_key_values) -> bool:
    if position_embeddings is None or past_key_values is None:
        return False
    hs = hidden_states
    if hs.dim() != 3 or hs.shape[0] != 1 or hs.shape[1] != 1:
        return False
    if hs.dtype != torch.bfloat16 or not hs.is_cuda or not hs.is_contiguous():
        return False
    H = hs.shape[2]
    if H not in (1024, 2048) or attn.head_dim != D:
        return False
    # 权重形状才是最可靠的判据（config 字段可能缺省）：heads 数不对就直接回退，
    # 否则会在 forward 里撞上 C++ 的 TORCH_CHECK，报错位置离现场很远
    if (attn.q_proj.weight.shape != (HQ * D, H)
            or attn.k_proj.weight.shape != (HKV * D, H)
            or attn.v_proj.weight.shape != (HKV * D, H)
            or attn.q_norm.weight.numel() != D
            or attn.k_norm.weight.numel() != D):
        return False
    layer_types = getattr(attn.config, "layer_types", None)
    if layer_types and attn.sliding_window is not None:
        return False  # 滑动窗口分支留给原实现
    cos, sin = position_embeddings
    if cos.numel() not in (D, 3 * D) or sin.numel() != cos.numel():
        return False
    if cos.numel() == 3 * D:
        sec = (getattr(attn.config, "rope_scaling", None) or {}).get("mrope_section")
        if list(sec or []) != [24, 20, 20]:
            return False
    for w in (attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight,
              attn.q_norm.weight, attn.k_norm.weight):
        if w.dtype != torch.bfloat16:
            return False
    return True


def _mlp_ok(layer) -> bool:
    """o_proj+残差 / post_ln+gate/up+SiLU*Mul / down+残差 三个融合的适用条件。"""
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return False
    I = getattr(mlp, "intermediate_size", 0)
    H = getattr(layer, "hidden_size", 0)
    if I not in (3072, 6144) or H not in (1024, 2048):
        return False
    # 同样按权重形状判，而不是只信 config
    if (mlp.gate_proj.weight.shape != (I, H)
            or mlp.up_proj.weight.shape != (I, H)
            or mlp.down_proj.weight.shape != (H, I)):
        return False
    if getattr(mlp.config, "hidden_act", "") != "silu":
        return False
    for w in (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight,
              layer.post_attention_layernorm.weight):
        if w.dtype != torch.bfloat16:
            return False
    return True


def make_layer_forward(orig):
    """替换 Qwen3TTSDecoderLayer.forward（talker 的 decoder 结构相同，可复用一个函数）。"""
    import qwen_tts.core.models.modeling_qwen3_tts as M

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_values=None,
                output_attentions=False, use_cache=False, cache_position=None,
                position_embeddings=None, **kwargs):
        attn = self.self_attn
        if not (_fast_ok(hidden_states, attn, position_embeddings, past_key_values)
                and _mlp_ok(self)):
            _stats["slow"] += 1
            return orig(self, hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                        past_key_values=past_key_values, output_attentions=output_attentions,
                        use_cache=use_cache, cache_position=cache_position,
                        position_embeddings=position_embeddings, **kwargs)

        _stats["fast"] += 1
        H = hidden_states.shape[2]
        I = self.mlp.intermediate_size
        cos, sin = position_embeddings
        mrope = _mrope_ok(cos)
        q, k, v, hbuf, act, attn_buf = _bufs(attn, H, I, hidden_states.device)
        ext = load()
        ext.fused_qkv(
            hidden_states.reshape(-1),
            self.input_layernorm.weight,
            attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight,
            attn.q_norm.weight, attn.k_norm.weight,
            cos.reshape(-1), sin.reshape(-1),
            q, k, v, float(attn.q_norm.variance_epsilon), mrope,
        )

        query_states = q.view(1, HQ, 1, D)
        key_states = k.view(1, HKV, 1, D)
        value_states = v.view(1, HKV, 1, D)
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_values.update(
            key_states, value_states, attn.layer_idx, cache_kwargs)

        attention_interface = M.eager_attention_forward
        if attn.config._attn_implementation != "eager":
            attention_interface = M.ALL_ATTENTION_FUNCTIONS[attn.config._attn_implementation]
        # 解码 attention：mask 就是 key_pos <= cache_position（无滑窗），可以直接按 pos 截断
        attn_weights = None
        if (attn.sliding_window is None and attention_mask is not None
                and not isinstance(attention_mask, dict)
                and key_states.dim() == 4 and key_states.is_contiguous()
                and cache_position is not None and cache_position.dtype == torch.int64):
            ext.fused_attn(q, key_states, value_states, cache_position, attn_buf, attn.scaling)
            attn_output = attn_buf.view(1, 1, HQ * D)
            _stats["attn"] += 1
        else:
            if _EXTRA_ATTN:
                attention_interface(
                    attn, query_states, key_states, value_states, attention_mask,
                    dropout=0.0, scaling=attn.scaling, sliding_window=attn.sliding_window, **kwargs)
            attn_output, attn_weights = attention_interface(
                attn, query_states, key_states, value_states, attention_mask,
                dropout=0.0, scaling=attn.scaling, sliding_window=attn.sliding_window, **kwargs)

        # o_proj + 残差（残差就是本层输入）
        ext.fused_proj_res(attn_output.reshape(-1), attn.o_proj.weight,
                           hidden_states.reshape(-1), hbuf)
        # post_attention_layernorm + gate/up + SiLU*Mul
        ext.fused_mlp_gu(hbuf, self.post_attention_layernorm.weight,
                         self.mlp.gate_proj.weight, self.mlp.up_proj.weight, act,
                         float(self.post_attention_layernorm.variance_epsilon))
        # down + 残差（原地：每行只由同一个 warp 读写）
        ext.fused_proj_res(act, self.mlp.down_proj.weight, hbuf, hbuf)

        out = hbuf.view(1, 1, H)

        outputs = (out,)
        if output_attentions:
            outputs += (attn_weights,)
        return outputs

    return forward


def _smoke_test() -> None:
    """用真实张量把四个 kernel 各跑一遍并同步。

    为什么需要：.pyd 是按**构建时那张卡**的架构编的（一般只有一种，比如 sm_120）。
    换到架构不匹配的卡上，内核映像不存在，而这个错误会发生在 CUDA graph 捕获期间
    （faster_qwen3_tts 在 warmup 里捕获图），表现是"服务根本起不来"，还很难看出原因。
    在 patch() 时先跑一次，失败就让调用方回退到普通实现。

    同时覆盖：扩展 ABI 与当前 torch 不匹配、驱动/设备不可用等。
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    dev = torch.device("cuda")
    bf16 = torch.bfloat16

    def rnd(*shape):
        return torch.randn(*shape, device=dev, dtype=bf16) * 0.1

    def ones(*shape):
        return torch.ones(*shape, device=dev, dtype=bf16)

    H = 1024
    ext = load()
    q = torch.empty(HQ * D, device=dev, dtype=bf16)
    k = torch.empty(HKV * D, device=dev, dtype=bf16)
    v = torch.empty(HKV * D, device=dev, dtype=bf16)
    ext.fused_qkv(rnd(H), ones(H), rnd(HQ * D, H), rnd(HKV * D, H), rnd(HKV * D, H),
                  ones(D), ones(D), rnd(D), rnd(D), q, k, v, 1e-6, False)

    hbuf = torch.empty(H, device=dev, dtype=bf16)
    ext.fused_proj_res(rnd(HQ * D), rnd(H, HQ * D), rnd(H), hbuf)

    act = torch.empty(3072, device=dev, dtype=bf16)
    ext.fused_mlp_gu(hbuf, ones(H), rnd(3072, H), rnd(3072, H), act, 1e-6)

    ext.fused_attn(q, rnd(1, HKV, 32, D), rnd(1, HKV, 32, D),
                   torch.tensor([5], device=dev, dtype=torch.int64), q, 128 ** -0.5)
    torch.cuda.synchronize()


def patch(verbose: bool = True) -> int:
    """挂到 Qwen3TTSDecoderLayer / Qwen3TTSTalkerDecoderLayer 上；必须在 CUDA graph capture 之前。"""
    global _orig_forward
    import qwen_tts.core.models.modeling_qwen3_tts as M

    load()
    _smoke_test()  # arch/ABI 不匹配在这里就暴露，由调用方回退普通实现
    n = 0
    for name in ("Qwen3TTSDecoderLayer", "Qwen3TTSTalkerDecoderLayer"):
        cls = getattr(M, name, None)
        if cls is None or getattr(cls, "_vts_fused", False):
            continue
        _orig_forward = cls.forward
        cls.forward = make_layer_forward(cls.forward)
        cls._vts_fused = True
        n += 1
    if verbose:
        print(f"[fused-qkv] patched {n} decoder layer classes", flush=True)
    return n


def stats():
    return dict(_stats)
