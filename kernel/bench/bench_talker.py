"""挖 talker 每层 164 us 的差额：按真实尺寸逐算子计时。

每个算子单独捕获成 CUDA graph 回放（去掉 CPU 发射开销），回放前写 64 MB 冲刷 L2。

注意：**单算子必须 reps=1**。如果一次捕获里回放多次，16 MB 的 QKV 会在 32 MB L2 里
重复命中，量出 399 GB/s 这种超过理论上限的假数（本探针踩过）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]  # kernel/
sys.path.insert(0, str(ROOT))
import fused_qkv  # noqa: E402

dev = "cuda"
H, I = 2048, 6144
HQ, HKV, D = 16, 8, 128
BF = torch.bfloat16


def rnd(*shape, scale=0.1):
    return torch.randn(*shape, device=dev, dtype=BF) * scale


def ones(*shape):
    return torch.ones(*shape, device=dev, dtype=BF)


def main() -> int:
    ext = fused_qkv.load()

    x = rnd(H)
    lnw = ones(H)
    wq, wk, wv = rnd(HQ * D, H), rnd(HKV * D, H), rnd(HKV * D, H)
    qn, kn = ones(D), ones(D)
    cos, sin = rnd(3 * D), rnd(3 * D)
    qb = torch.empty(HQ * D, device=dev, dtype=BF)
    kb = torch.empty(HKV * D, device=dev, dtype=BF)
    vb = torch.empty(HKV * D, device=dev, dtype=BF)

    a_out = rnd(HQ * D)
    wo = rnd(H, HQ * D)
    res = rnd(H)
    hbuf = torch.empty(H, device=dev, dtype=BF)

    wg, wu = rnd(I, H), rnd(I, H)
    act = torch.empty(I, device=dev, dtype=BF)

    wd = rnd(H, I)

    flush = torch.empty(16 * 1024 * 1024, dtype=torch.int32, device=dev)
    torch.cuda.synchronize()

    def bench(name, fn, mb, reps=4, iters=20):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(reps):
                fn()
        torch.cuda.synchronize()
        for _ in range(600):  # 时钟爬坡
            g.replay()
        torch.cuda.synchronize()
        best = 1e9
        for _ in range(iters):
            flush.fill_(1)
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            g.replay()
            e.record()
            torch.cuda.synchronize()
            best = min(best, s.elapsed_time(e) / reps)
        print(f"{name:24s} {best * 1000:7.1f} us   {mb / 1024 / (best / 1000):6.0f} GB/s   ({mb:.1f} MB)")
        return best * 1000

    print(f"talker layer  H={H} I={I}  (weights {8.4 + 4.2 + 4.2 + 8.4 + 25.2 + 25.2 + 25.2:.1f} MB)")
    t_qkv = bench("fused_qkv (32 blk)", lambda: ext.fused_qkv(
        x, lnw, wq, wk, wv, qn, kn, cos, sin, qb, kb, vb, 1e-6, True),
        (HQ * D + 2 * HKV * D) * H * 2 / 1024 / 1024, reps=1)
    t_o = bench("proj_res o_proj", lambda: ext.fused_proj_res(a_out, wo, res, hbuf),
                H * HQ * D * 2 / 1024 / 1024, reps=1)
    t_mlp = bench("mlp_gu gate+up", lambda: ext.fused_mlp_gu(x, lnw, wg, wu, act, 1e-6),
                  2 * I * H * 2 / 1024 / 1024, reps=1)
    t_down = bench("proj_res down", lambda: ext.fused_proj_res(act, wd, res, hbuf),
                   H * I * 2 / 1024 / 1024, reps=1)

    def seq():
        ext.fused_qkv(x, lnw, wq, wk, wv, qn, kn, cos, sin, qb, kb, vb, 1e-6, True)
        ext.fused_proj_res(a_out, wo, res, hbuf)
        ext.fused_mlp_gu(x, lnw, wg, wu, act, 1e-6)
        ext.fused_proj_res(act, wd, res, hbuf)

    total_mb = (HQ * D + 2 * HKV * D) * H * 2 / 1024 / 1024 + H * HQ * D * 2 / 1024 / 1024 \
        + 2 * I * H * 2 / 1024 / 1024 + H * I * 2 / 1024 / 1024
    t_all = bench("four kernels back-to-back", seq, total_mb, reps=2)
    s = t_qkv + t_o + t_mlp + t_down
    print(f"\nsum of parts {s:7.1f} us | back-to-back {t_all:7.1f} us | "
          f"{(s - t_all) / s * 100:+.1f}% overlap effect")
    print(f"pure streaming at 245 GB/s: {total_mb / 1024 / 245 * 1e6:7.1f} us")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
