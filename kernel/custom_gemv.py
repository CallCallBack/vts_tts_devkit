"""A/B 用：把 F.linear（M=1、无 bias、bf16）替换成自写 grid-stride warp-per-row GEMV。

CUDA 源文件里不 include torch（否则 nvcc 会在 MSVC 下报 std 歧义），
torch 绑定放在 cpp 源里，通过一个裸 C 启动函数对接。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

void gemv_launch(const void* x, const void* w, void* y, int rows, int K, cudaStream_t stream);

torch::Tensor gemv_bf16(torch::Tensor x, torch::Tensor w) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda(), "cuda only");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16, "bf16 only");
    auto xc = x.contiguous();
    auto wc = w.contiguous();
    const int64_t K = xc.numel();
    const int64_t N = wc.size(0);
    TORCH_CHECK(wc.size(1) == K, "shape mismatch");
    TORCH_CHECK(K % 256 == 0, "K must be a multiple of 256");
    auto y = torch::empty({N}, xc.options());
    gemv_launch(xc.data_ptr(), wc.data_ptr(), y.data_ptr(), (int)N, (int)K,
                at::cuda::getCurrentCUDAStream());
    return y;
}
"""

_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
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

void gemv_launch(const void* x, const void* w, void* y, int rows, int K, cudaStream_t stream) {
    const int grid = rows >= 216 ? 216 : (rows > 0 ? rows : 1);
    k_gemv<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(w),
        reinterpret_cast<__nv_bfloat16*>(y), rows, K);
}
"""

_ext = None
_orig_linear = None


def load():
    global _ext
    if _ext is None:
        _ext = load_inline(
            name="vts_gemv",
            cpp_sources=_CPP,
            cuda_sources=_CUDA,
            functions=["gemv_bf16"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _ext


def _eligible(input, weight, bias) -> bool:
    return (
        bias is None
        and input.is_cuda
        and input.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.size(1) == input.numel()
        and input.numel() % 256 == 0
        and weight.size(0) >= 1
    )


def patch() -> None:
    """全局替换 F.linear；必须在模型 warmup/CUDA graph capture 之前调用。"""
    global _orig_linear
    ext = load()
    if _orig_linear is None:
        _orig_linear = F.linear

    def linear(input, weight, bias=None):
        if _eligible(input, weight, bias):
            shape = input.shape[:-1]
            y = ext.gemv_bf16(input.reshape(-1), weight)
            return y.reshape(*shape, weight.size(0))
        return _orig_linear(input, weight, bias)

    F.linear = linear
    torch.nn.functional.linear = linear


def unpatch() -> None:
    if _orig_linear is not None:
        F.linear = _orig_linear
        torch.nn.functional.linear = _orig_linear
