# -*- coding: utf-8 -*-
"""修正版 fine-tune：修掉官方 finetuning/ 里两处致命 bug。

1) dataset.py 漏了 talker.text_projection
   官方：`input_text_embedding = model.talker.model.text_embedding(text_ids)`
   推理：`talker.text_projection(talker.get_text_embeddings()(text_ids))`
   实测：拿 base 模型自己生成的 codec 做 teacher-forcing，
        不投影 CE=9.98，投影后 CE=0.42 —— 差 24 倍。

2) loss_function 多 shift 了一格
   官方已经把 labels 手工左移（labels=codec_0_labels[:, 1:]），
   但 transformers>=4.46 的 PreTrainedModel.loss_function 内部又 shift 一次，
   于是模型在学「隔一个」预测：talker CE 12.45（正确 8.97），sub CE 9.65（正确 7.11）。
   这里自己算 CE，talker 用 logits[:, :-1] vs labels[:, 1:]，sub 用 group 对齐不 shift。

用法：
  python sft_fix.py --init_model_path <base> --train_jsonl ... --output out_fix --epochs 2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers import AutoConfig

from dataset import TTSDataset
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

SPEAKER_CODE_ID = 3000
PROBE_SENTS = [
    ("zh", "今天风有点凉，我们去河边走走吧。"),
    ("en", "The breeze is a bit chilly today."),
]


def build_embeddings(model, batch, device, spk_override=None):
    talker = model.talker
    input_ids = batch["input_ids"].to(device)
    codec_ids = batch["codec_ids"].to(device)
    ref_mels = batch["ref_mels"].to(device).to(torch.bfloat16)
    text_mask = batch["text_embedding_mask"].to(device)
    codec_mask_emb = batch["codec_embedding_mask"].to(device)
    codec_mask = batch["codec_mask"].to(device)

    with torch.no_grad():
        speaker_embedding = model.speaker_encoder(ref_mels)
    if spk_override is not None:
        speaker_embedding = spk_override.expand(speaker_embedding.shape[0], -1)
    # ← 关键修正 1：文本走 text_projection
    text_emb = talker.text_projection(talker.model.text_embedding(input_ids[:, :, 0])) * text_mask
    codec_emb = talker.model.codec_embedding(input_ids[:, :, 1]) * codec_mask_emb
    codec_emb[:, 6, :] = speaker_embedding
    embeds = text_emb + codec_emb
    cpb = talker.code_predictor.get_input_embeddings()
    for i in range(1, 16):
        embeds = embeds + cpb[i - 1](codec_ids[:, :, i]) * codec_mask.unsqueeze(-1)
    return embeds, speaker_embedding


def compute_losses(model, batch, device, per_group=False, spk_override=None):
    talker = model.talker
    embeds, speaker_embedding = build_embeddings(model, batch, device, spk_override)
    attention_mask = batch["attention_mask"].to(device)
    codec_0_labels = batch["codec_0_labels"].to(device)
    codec_mask = batch["codec_mask"].to(device)
    codec_ids = batch["codec_ids"].to(device)

    # 不再截断 inputs_embeds：直接在 loss 里左移一格对齐（等价但更不容易错）
    out = talker(inputs_embeds=embeds, attention_mask=attention_mask, output_hidden_states=True)
    logits = out.logits  # (B, T, 3072)
    vocab = logits.shape[-1]
    # ← 关键修正 2：位置 p 的 logits 预测 p+1 的 codec_0，不额外 shift
    talker_loss = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, vocab),
        codec_0_labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )

    hidden = out.hidden_states[0][-1]
    h = hidden[codec_mask]
    codes = codec_ids[codec_mask]
    parts = [h.unsqueeze(1), talker.get_input_embeddings()(codes[:, :1])]
    cpb = talker.code_predictor.get_input_embeddings()
    for i in range(1, codes.shape[1] - 1):
        parts.append(cpb[i - 1](codes[:, i : i + 1]))
    sub = talker.code_predictor.forward_finetune(inputs_embeds=torch.cat(parts, 1), labels=None)
    slg = sub.logits  # (N, 15, 2048)
    slab = codes[:, 1:]
    if per_group:
        ce = [float(F.cross_entropy(slg[:, g].float(), slab[:, g])) for g in range(slg.shape[1])]
    else:
        ce = None
    sub_loss = F.cross_entropy(slg.float().reshape(-1, slg.shape[-1]), slab.reshape(-1))
    return talker_loss, sub_loss, ce, int(slg.shape[0]), speaker_embedding


def probe_generate(pm, tts, out_dir: Path, tag: str, spk_mean=None, speaker_name="furina", max_new=200):
    """用真实推理模式（custom_voice + 注入向量）生成两句，看会不会停、多长。"""
    if spk_mean is not None:
        with torch.no_grad():
            w = pm.base_model.model.talker.model.codec_embedding.weight
            w[SPEAKER_CODE_ID] = spk_mean[0].to(w.dtype).to(w.device)
        tc = pm.base_model.model.config.talker_config
        tc.spk_id = {speaker_name: SPEAKER_CODE_ID}
        tc.spk_is_dialect = {speaker_name: False}
    rows = []
    for sid, text in PROBE_SENTS:
        ids = tts._tokenize_texts([tts._build_assistant_text(text)])
        torch.manual_seed(1234)
        try:
            codes, _ = pm.generate(input_ids=ids, languages=["Auto"], speakers=[speaker_name],
                                   max_new_tokens=max_new, do_sample=True, non_streaming_mode=True,
                                   temperature=0.9, top_k=50, top_p=1.0)
            c = codes[0].cpu()
            n = c.shape[0]
            has_eos = bool((c[:, 0] == tts.model.config.talker_config.codec_eos_token_id).any())
            wavs, sr = tts.model.speech_tokenizer.decode([{"audio_codes": c}])
            wav = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
            sf.write(out_dir / f"{tag}_{sid}.wav", wav, sr)
            rows.append(dict(tag=tag, sent=sid, frames=n, eos=has_eos, dur=round(len(wav) / sr, 2)))
            print(f"[probe {tag}] {sid}: frames={n} dur={len(wav) / sr:.2f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[probe {tag}] {sid}: 生成失败 {type(e).__name__}: {e}", flush=True)
    (out_dir / f"probe_{tag}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def save_merged(pm, speaker_embedding, init_path: Path, out_dir: Path, speaker_name: str):
    torch.cuda.empty_cache()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = pm.merge_and_unload()
    sdict = {k: v.detach().to("cpu") for k, v in merged.state_dict().items()}
    sdict = {k: v for k, v in sdict.items() if not k.startswith("speaker_encoder")}
    w = sdict["talker.model.codec_embedding.weight"]
    w[SPEAKER_CODE_ID] = speaker_embedding[0].detach().to("cpu").to(w.dtype)
    sdict["talker.model.codec_embedding.weight"] = w
    for item in init_path.iterdir():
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
    cfg = json.loads((init_path / "config.json").read_text(encoding="utf-8"))
    cfg["tts_model_type"] = "custom_voice"
    talker_cfg = cfg.get("talker_config", {})
    talker_cfg["spk_id"] = {speaker_name: SPEAKER_CODE_ID}
    talker_cfg["spk_is_dialect"] = {speaker_name: False}
    cfg["talker_config"] = talker_cfg
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    save_file(sdict, str(out_dir / "model.safetensors"))
    print(f"[save] {out_dir} {sum(v.numel() for v in sdict.values()) / 1e9:.2f}G params", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_model_path", required=True)
    ap.add_argument("--output_model_path", required=True)
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--speaker_name", default="furina")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--eval_limit", type=int, default=32, help="每个 epoch 用多少个 batch 做评估")
    ap.add_argument("--gen_probe", type=int, default=1)
    ap.add_argument("--merge", type=int, default=1)
    ap.add_argument("--init_adapter", default="")
    ap.add_argument("--fix_spk", type=int, default=0,
                    help="1=训练时就固定用「平均说话人向量」，对齐推理时的 custom_voice 用法")
    ap.add_argument("--fix_spk_limit", type=int, default=128)
    ap.add_argument("--sub_weight", type=float, default=0.0,
                    help="sub_talker loss 权重；默认 0（>0 会让生成停不下来，见 README）")
    args = ap.parse_args()

    device = "cuda:0"
    torch.manual_seed(42)
    out_dir = Path(args.output_model_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[load] {args.init_model_path}", flush=True)
    tts = Qwen3TTSModel.from_pretrained(
        args.init_model_path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device
    )
    model = tts.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[load] {time.perf_counter() - t0:.1f}s", flush=True)

    cfg = AutoConfig.from_pretrained(args.init_model_path)
    data = [json.loads(line) for line in open(args.train_jsonl, encoding="utf-8")]
    ds = TTSDataset(data, tts.processor, cfg)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=ds.collate_fn)
    evl = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=ds.collate_fn)
    print(f"[data] {len(ds)} 条 / {len(dl)} batch, batch={args.batch_size} accum={args.grad_accum}", flush=True)

    spk_mean = None
    embs, nclips = [], 0
    with torch.no_grad():
        for batch in evl:
            m = batch["ref_mels"].to(device).to(torch.bfloat16)
            embs.append(model.speaker_encoder(m).float())
            nclips += m.shape[0]
            if nclips >= args.fix_spk_limit:
                break
    spk_mean = torch.cat(embs, dim=0)[: args.fix_spk_limit].mean(dim=0, keepdim=True)
    print(f"[spk_mean] {min(nclips, args.fix_spk_limit)} 条片段，norm={float(spk_mean.norm()):.3f}", flush=True)
    spk_fixed = spk_mean if args.fix_spk else None

    lora_cfg = LoraConfig(r=args.r, lora_alpha=args.r * 2, lora_dropout=0.0, bias="none",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                          "gate_proj", "up_proj", "down_proj"])
    pm = get_peft_model(model, lora_cfg)
    for name, p in pm.named_parameters():
        if "lora_" in name:
            p.data = p.data.float()
        if "code_predictor" in name:
            p.requires_grad_(False)  # sub-talker 保持冻结（预训练就够用）
    train = [p for p in pm.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in train)
    print(f"[lora] r={args.r} trainable={n_tr / 1e6:.2f}M", flush=True)
    if args.init_adapter:
        sd = torch.load(args.init_adapter, map_location="cpu", weights_only=True)
        missing, unexpected = pm.load_state_dict(sd, strict=False)
        print(f"[adapter] 载入 {args.init_adapter} missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    opt = torch.optim.AdamW(train, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    steps_per_epoch = max(1, len(dl) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warm = max(1, int(total_steps * 0.05))

    def lr_at(step):
        if step < warm:
            return (step + 1) / warm
        p = (step - warm) / max(1, total_steps - warm)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    # 训练前基线
    rows = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i, batch in enumerate(evl):
            tl, sl, ce, n, _ = compute_losses(pm, batch, device, per_group=True, spk_override=spk_fixed)
            rows.append((float(tl), float(sl), ce, n))
            if i + 1 >= args.eval_limit:
                break
    wsum = sum(r[3] for r in rows)
    print(f"[base] talker_CE={sum(r[0] * r[3] for r in rows) / wsum:.4f} "
          f"sub_CE={sum(r[1] * r[3] for r in rows) / wsum:.4f}", flush=True)

    log = []
    gstep = 0
    speaker_embedding = None
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        run_t = run_s = 0.0
        nb = 0
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(dl):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tl, sl, _, _, spk = compute_losses(pm, batch, device, spk_override=spk_fixed)
            if speaker_embedding is None:
                speaker_embedding = spk.detach()
            loss = tl + args.sub_weight * sl
            (loss / args.grad_accum).backward()
            run_t += float(tl.detach())
            run_s += float(sl.detach())
            nb += 1
            if (i + 1) % args.grad_accum == 0 or i == len(dl) - 1:
                torch.nn.utils.clip_grad_norm_(train, 1.0)
                for g in opt.param_groups:
                    g["lr"] = args.lr * lr_at(gstep)
                opt.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                if gstep % 10 == 0 or gstep == 1:
                    print(f"ep{epoch} step{gstep}/{total_steps} talker={run_t / nb:.4f} sub={run_s / nb:.4f} "
                          f"lr={args.lr * lr_at(gstep):.2e} peak={torch.cuda.max_memory_allocated() / 1e9:.2f}GB "
                          f"{time.perf_counter() - t0:.0f}s", flush=True)
                if args.max_steps and gstep >= args.max_steps:
                    break

        rows = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for j, batch in enumerate(evl):
                tl, sl, ce, n, _ = compute_losses(pm, batch, device, per_group=True, spk_override=spk_fixed)
                rows.append((float(tl), float(sl), ce, n))
                if j + 1 >= args.eval_limit:
                    break
        wsum = sum(r[3] for r in rows)
        nt = sum(r[0] * r[3] for r in rows) / wsum
        ns = sum(r[1] * r[3] for r in rows) / wsum
        ce = [sum(r[2][g] * r[3] for r in rows) / wsum for g in range(15)]
        print(f"[epoch {epoch}] train talker={run_t / nb:.4f} sub={run_s / nb:.4f} || "
              f"eval talker={nt:.4f} sub={ns:.4f} | " + " ".join(f"{c:.2f}" for c in ce), flush=True)
        log.append(dict(epoch=epoch, step=gstep, train_talker=run_t / nb, train_sub=run_s / nb,
                        eval_talker=nt, eval_sub=ns, per_group=ce))
        (out_dir / "log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
        torch.save({k: v.detach().to("cpu") for k, v in pm.state_dict().items() if "lora_" in k},
                   out_dir / f"adapter_epoch{epoch}.pt")
        print(f"[adapter] {out_dir / f'adapter_epoch{epoch}.pt'}", flush=True)
        if args.gen_probe:
            probe_generate(pm, tts, out_dir, f"ep{epoch}", spk_mean=spk_mean, speaker_name=args.speaker_name)
        if args.max_steps and gstep >= args.max_steps:
            break

    if args.merge:
        save_merged(pm, spk_mean, Path(args.init_model_path), out_dir / "final", args.speaker_name)
    print(f"[done] {time.perf_counter() - t0:.0f}s peak={torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
