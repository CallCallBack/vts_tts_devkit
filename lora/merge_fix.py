# -*- coding: utf-8 -*-
"""把 LoRA 适配器合并进底座，并把说话人向量注入 codec_embedding[3000]，产出 custom_voice 模型。

不带 --adapter 时就是「不微调、只注入向量」的基线，用来和微调版对照。

  python merge_fix.py --base <base> --adapter out_fix1/adapter_epoch0.pt \
      --out out_fix1/final_mean --ref_jsonl ... --spk mean --speaker furina
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file

from dataset import TTSDataset
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

SPEAKER_CODE_ID = 3000


def mean_speaker_embedding(model, processor, jsonl: str, limit: int, device: str) -> torch.Tensor:
    data = [json.loads(line) for line in open(jsonl, encoding="utf-8")][:limit]
    ds = TTSDataset(data, processor, model.config)
    embs = []
    with torch.no_grad():
        for i in range(len(ds)):
            mel = ds[i]["ref_mel"].to(device).to(torch.bfloat16)
            embs.append(model.speaker_encoder(mel).float().cpu())
    return torch.cat(embs, dim=0).mean(dim=0, keepdim=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref_jsonl", default="")
    ap.add_argument("--spk", choices=["mean", "first"], default="mean")
    ap.add_argument("--spk_limit", type=int, default=128)
    ap.add_argument("--speaker", default="furina")
    args = ap.parse_args()

    device = "cuda:0"
    tts = Qwen3TTSModel.from_pretrained(args.base, dtype=torch.bfloat16,
                                        attn_implementation="sdpa", device_map=device)
    model = tts.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    if args.spk == "mean":
        assert args.ref_jsonl
        emb = mean_speaker_embedding(model, tts.processor, args.ref_jsonl, args.spk_limit, device)
        print(f"[spk] mean over {args.spk_limit}: norm={float(emb.norm()):.3f}", flush=True)
    else:
        assert args.ref_jsonl
        data = [json.loads(line) for line in open(args.ref_jsonl, encoding="utf-8")][:1]
        ds = TTSDataset(data, tts.processor, model.config)
        with torch.no_grad():
            emb = model.speaker_encoder(ds[0]["ref_mel"].to(device).to(torch.bfloat16)).float().cpu()
        print(f"[spk] first clip: norm={float(emb.norm()):.3f}", flush=True)

    if args.adapter:
        lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                              "gate_proj", "up_proj", "down_proj"])
        pm = get_peft_model(model, lora_cfg)
        sd = torch.load(args.adapter, map_location="cpu", weights_only=True)
        missing, unexpected = pm.load_state_dict(sd, strict=False)
        print(f"[adapter] {args.adapter} missing={len(missing)} unexpected={len(unexpected)}", flush=True)
        merged = pm.merge_and_unload()
    else:
        merged = model

    torch.cuda.empty_cache()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = Path(args.base)
    sdict = {k: v.detach().to("cpu") for k, v in merged.state_dict().items()}
    sdict = {k: v for k, v in sdict.items() if not k.startswith("speaker_encoder")}
    w = sdict["talker.model.codec_embedding.weight"]
    w[SPEAKER_CODE_ID] = emb[0].to(w.dtype)
    sdict["talker.model.codec_embedding.weight"] = w
    for item in base.iterdir():
        if item.name in ("model.safetensors", "model.safetensors.index.json"):
            continue
        dst = out_dir / item.name
        if dst.exists():
            continue
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            try:
                os.link(item, dst)
            except OSError:
                shutil.copy2(item, dst)
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    cfg["tts_model_type"] = "custom_voice"
    tc = cfg.get("talker_config", {})
    tc["spk_id"] = {args.speaker: SPEAKER_CODE_ID}
    tc["spk_is_dialect"] = {args.speaker: False}
    cfg["talker_config"] = tc
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    save_file(sdict, str(out_dir / "model.safetensors"))
    print(f"[save] {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
