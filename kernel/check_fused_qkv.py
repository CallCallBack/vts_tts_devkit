"""融合 kernel 的正确性自检：拿模型里真实的一层权重，对比 torch 原生实现。

对比的中间量就是 kernel 的三个输出：
    q  = rope(q_norm(q_proj(input_layernorm(x))))
    k  = rope(k_norm(k_proj(input_layernorm(x))))
    v  = v_proj(input_layernorm(x))
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402

from faster_qwen3_tts import FasterQwen3TTS  # noqa: E402
import qwen_tts.core.models.modeling_qwen3_tts as M  # noqa: E402
import fused_qkv  # noqa: E402


def find_layer(model, cls):
    """FasterQwen3TTS 不是 nn.Module，里面套了两三层，逐层往下找。"""
    node = model
    seen = 0
    while node is not None and seen < 4:
        if isinstance(node, torch.nn.Module):
            for mod in node.modules():
                if isinstance(mod, cls):
                    return mod
            return None
        node = getattr(node, "model", None)
        seen += 1
    return None


def rel(a, b):
    d = (a.float() - b.float()).abs().max().item()
    s = a.float().abs().max().item()
    return d, (d / s if s else 0.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Qwen3-TTS Base 模型目录（或 HF 名称）")
    args = parser.parse_args()
    model = FasterQwen3TTS.from_pretrained(args.model)

    for cls_name in ("Qwen3TTSDecoderLayer", "Qwen3TTSTalkerDecoderLayer"):
        cls = getattr(M, cls_name)
        layer = find_layer(model, cls)
        if layer is None:
            print(f"{cls_name}: not found")
            continue
        attn = layer.self_attn
        H = attn.config.hidden_size
        cfg_attn = attn.config
        print(f"\n=== {cls_name}  H={H} heads={cfg_attn.num_attention_heads}/{cfg_attn.num_key_value_heads}")
        if H not in (1024, 2048) or attn.head_dim != 128:
            print("  skip (shape not supported)")
            continue

        dev = "cuda"
        torch.manual_seed(0)
        x = (torch.randn(1, 1, H, device=dev, dtype=torch.bfloat16) * 0.3)
        mrope = cls_name == "Qwen3TTSTalkerDecoderLayer"
        if mrope:
            # talker 是 MRoPE：故意给三个模态不同的 position，逼出分段选模态的逻辑
            rot = M.Qwen3TTSTalkerRotaryEmbedding(config=cfg_attn, device=dev)
            pos3 = torch.tensor([[[3]], [[7]], [[9]]], device=dev)
            cos, sin = rot(x, pos3)
            print(f"  cos shape {tuple(cos.shape)} (mrope)")
        else:
            rot = M.Qwen3TTSRotaryEmbedding(config=cfg_attn, device=dev)
            pos = torch.tensor([[7]], device=dev)
            cos, sin = rot(x, pos)

        with torch.no_grad():
            h = layer.input_layernorm(x)
            hs = (1, 1, -1, 128)
            q = attn.q_norm(attn.q_proj(h).view(hs)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(h).view(hs)).transpose(1, 2)
            v = attn.v_proj(h).view(hs).transpose(1, 2)
            if mrope:
                qe, ke = M.apply_multimodal_rotary_pos_emb(
                    q, k, cos, sin, cfg_attn.rope_scaling["mrope_section"])
            else:
                qe, ke = M.apply_rotary_pos_emb(q, k, cos, sin)

            qb = torch.empty(16 * 128, device=dev, dtype=torch.bfloat16)
            kb = torch.empty(8 * 128, device=dev, dtype=torch.bfloat16)
            vb = torch.empty(8 * 128, device=dev, dtype=torch.bfloat16)
            fused_qkv.load().fused_qkv(
                x.reshape(-1), layer.input_layernorm.weight,
                attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight,
                attn.q_norm.weight, attn.k_norm.weight,
                cos.reshape(-1), sin.reshape(-1), qb, kb, vb,
                float(attn.q_norm.variance_epsilon), mrope)
            torch.cuda.synchronize()

        for name, ref, got in (("q", qe.reshape(-1), qb), ("k", ke.reshape(-1), kb), ("v", v.reshape(-1), vb)):
            d, r = rel(ref, got)
            print(f"  {name}: max|d| = {d:.3e}  rel = {r:.3e}  |{name}|max = {ref.float().abs().max().item():.3e}")

        # --- o_proj + 残差 / post_ln+gate/up+SiLU*Mul / down+残差
        ext = fused_qkv.load()
        with torch.no_grad():
            a_out = (torch.randn(1, 1, 16 * 128, device=dev, dtype=torch.bfloat16) * 0.2)
            res = (torch.randn(1, 1, H, device=dev, dtype=torch.bfloat16) * 0.2)
            ref_o = res + attn.o_proj(a_out)
            hbuf = torch.empty(H, device=dev, dtype=torch.bfloat16)
            ext.fused_proj_res(a_out.reshape(-1), attn.o_proj.weight, res.reshape(-1), hbuf)
            d, r = rel(ref_o.reshape(-1), hbuf)
            print(f"  o_proj+res:    max|d| = {d:.3e}  rel = {r:.3e}")

            mlp = layer.mlp
            I = mlp.intermediate_size
            x2 = (torch.randn(1, 1, H, device=dev, dtype=torch.bfloat16) * 0.3)
            ref_act = torch.nn.functional.silu(mlp.gate_proj(layer.post_attention_layernorm(x2))) \
                * mlp.up_proj(layer.post_attention_layernorm(x2))
            actb = torch.empty(I, device=dev, dtype=torch.bfloat16)
            ext.fused_mlp_gu(x2.reshape(-1), layer.post_attention_layernorm.weight,
                             mlp.gate_proj.weight, mlp.up_proj.weight, actb,
                             float(layer.post_attention_layernorm.variance_epsilon))
            d, r = rel(ref_act.reshape(-1), actb)
            print(f"  gate/up+silu:  max|d| = {d:.3e}  rel = {r:.3e}")

            ref_d = x2 + mlp.down_proj(ref_act)  # down 的残差是 MLP 之前的 hidden
            ext.fused_proj_res(actb, mlp.down_proj.weight, x2.reshape(-1), hbuf)
            d, r = rel(ref_d.reshape(-1), hbuf)
            print(f"  down+res:      max|d| = {d:.3e}  rel = {r:.3e}")

        # --- 解码 attention：和 repeat_kv + float mask 的 sdpa 对比
        with torch.no_grad():
            MAXLEN, P = 64, 30
            qq = (torch.randn(16, 128, device=dev, dtype=torch.bfloat16) * 0.3)
            kc = (torch.randn(1, 8, MAXLEN, 128, device=dev, dtype=torch.bfloat16) * 0.3)
            vc = (torch.randn(1, 8, MAXLEN, 128, device=dev, dtype=torch.bfloat16) * 0.3)
            mask = torch.full((1, 1, 1, MAXLEN), torch.finfo(x.dtype).min, device=dev, dtype=x.dtype)
            mask[..., : P + 1] = 0
            k16 = kc[:, :, None].expand(1, 8, 2, MAXLEN, 128).reshape(1, 16, MAXLEN, 128)
            v16 = vc[:, :, None].expand(1, 8, 2, MAXLEN, 128).reshape(1, 16, MAXLEN, 128)
            ref_a = torch.nn.functional.scaled_dot_product_attention(
                qq.view(1, 16, 1, 128), k16, v16, attn_mask=mask)
            out_a = torch.empty(16 * 128, device=dev, dtype=torch.bfloat16)
            ext.fused_attn(qq.reshape(-1), kc, vc,
                           torch.tensor([P], device=dev, dtype=torch.int64), out_a, 128 ** -0.5)
            d, r = rel(ref_a.reshape(-1), out_a)
            print(f"  attention:     max|d| = {d:.3e}  rel = {r:.3e}")

        # --- 整层：原始 forward vs 融合 forward（同一输入、同一 cache 初值）
        try:
            from transformers import StaticCache

            def run_layer(fn):
                cache = StaticCache(config=cfg_attn, max_cache_len=12, device=dev,
                                    dtype=torch.bfloat16)
                z = torch.zeros(1, cfg_attn.num_key_value_heads, 1, 128, device=dev,
                                dtype=torch.bfloat16)
                for lyr in cache.layers:
                    if not lyr.is_initialized:
                        lyr.lazy_initialization(z, z)
                p = 5
                mask = torch.full((1, 1, 1, 12), torch.finfo(x.dtype).min, device=dev, dtype=x.dtype)
                mask[..., : p + 1] = 0
                return fn(layer, x, attention_mask=mask, position_ids=None, past_key_values=cache,
                          output_attentions=False, use_cache=True,
                          cache_position=torch.tensor([p], device=dev),
                          position_embeddings=(cos, sin))[0]

            with torch.no_grad():
                ref_layer = run_layer(cls.forward)
                got_layer = run_layer(fused_qkv.make_layer_forward(cls.forward))
            d, r = rel(ref_layer.reshape(-1), got_layer.reshape(-1))
            print(f"  FULL LAYER:    max|d| = {d:.3e}  rel = {r:.3e}")
        except Exception as exc:
            print(f"  整层对比跳过：{type(exc).__name__}: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
