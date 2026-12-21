"""talker 每层的 attention 到底多贵：按 transformers 真实走的路径复现。

关键：use_gqa_in_sdpa() 在有 attention_mask 时返回 False，
所以模型实际做的是 repeat_kv（把 8 头复制成 16 头，4 MB 拷贝）+ 带 float mask 的 SDPA
（后者按 transformers 自己的注释会 fallback 到 math kernel）。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

dev = "cuda"
BF = torch.bfloat16
HQ, HKV, D = 16, 8, 128
flush = torch.empty(16 * 1024 * 1024, dtype=torch.int32, device=dev)


def bench(name, fn, iters=40):
    for _ in range(200):
        fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(iters):
        flush.fill_(1)
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e))
    print(f"{name:42s} {best * 1000:7.1f} us")
    return best * 1000


def repeat_kv(x, n_rep):
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def main():
    for SEQ in (512, 256, 128):
        print(f"\n--- seq={SEQ} ---")
        q = torch.randn(1, HQ, 1, D, device=dev, dtype=BF) * 0.1
        kc = torch.randn(1, HKV, SEQ, D, device=dev, dtype=BF) * 0.1
        vc = torch.randn(1, HKV, SEQ, D, device=dev, dtype=BF) * 0.1
        mask = torch.zeros(1, 1, 1, SEQ, device=dev, dtype=BF)
        mask[..., SEQ // 2:] = torch.finfo(BF).min

        k16 = repeat_kv(kc, 2)
        v16 = repeat_kv(vc, 2)
        bench("  repeat_kv k+v", lambda: (repeat_kv(kc, 2), repeat_kv(vc, 2)))
        bench("  sdpa w/ mask (model path)", lambda: F.scaled_dot_product_attention(
            q, k16, v16, attn_mask=mask))
        bench("  sdpa no mask", lambda: F.scaled_dot_product_attention(q, k16, v16))
        bench("  sdpa no mask + gqa", lambda: F.scaled_dot_product_attention(
            q, kc, vc, enable_gqa=True))
        bench("  eager: matmul+softmax", lambda: (
            torch.softmax((q @ k16.transpose(2, 3)) * (D ** -0.5) + mask, -1, dtype=torch.float32)
            .to(BF) @ v16))
        bench("  read 2 MB ref (kv only)", lambda: kc.sum() + vc.sum())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
