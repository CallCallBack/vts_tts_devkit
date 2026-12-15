# -*- coding: utf-8 -*-
"""评估 custom_voice：合并后的微调模型 / 不微调只注入说话人向量。

用法：
  python eval_custom.py --model out_fix1/final --spk first --out takes_fix
  python eval_custom.py --model <base> --spk mean --ref_jsonl ../genshin/ds/furina_zh/train_with_codes.jsonl --out takes_nofix
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from dataset import TTSDataset
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

SPEAKER_CODE_ID = 3000
SENTS = [
    ("zh1", "今天风有点凉，我们去河边走走吧。", "Chinese"),
    ("zh2", "太好了！你居然真的把马拉松跑完了，我简直不敢相信！", "Chinese"),
    ("en1", "The breeze is a bit chilly today. Let's take a walk by the river.", "English"),
    ("ja1", "今日は風が少し冷たいね。川沿いを散歩しに行こう。", "Japanese"),
]
SEEDS = [1234, 7, 99]


def f0_med(wav: np.ndarray, sr: int) -> float:
    f0 = librosa.yin(wav, fmin=60, fmax=600, sr=sr, frame_length=1024, hop_length=256)
    f0 = f0[np.isfinite(f0)]
    return round(float(np.median(f0)), 1) if len(f0) else 0.0


def mean_speaker(model, processor, jsonl: str, limit: int, device: str) -> torch.Tensor:
    data = [json.loads(line) for line in open(jsonl, encoding="utf-8")][:limit]
    ds = TTSDataset(data, processor, model.config)
    embs = []
    with torch.no_grad():
        for i in range(len(ds)):
            item = ds[i]
            mel = item["ref_mel"].to(device).to(torch.bfloat16)
            embs.append(model.speaker_encoder(mel).float().cpu())
    e = torch.cat(embs, dim=0)
    return e.mean(dim=0, keepdim=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--spk", choices=["first", "mean", "none"], default="first")
    ap.add_argument("--ref_jsonl", default="")
    ap.add_argument("--spk_limit", type=int, default=128)
    ap.add_argument("--speaker", default="furina")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_new", type=int, default=600)
    ap.add_argument("--seeds", default="1234,7,99")
    ap.add_argument("--non_streaming", type=int, default=1,
                    help="1=按 custom_voice 默认走非流式布局（和训练数据一致）")
    ap.add_argument("--sents", default="all", help="all 或 zh1,en1")
    ap.add_argument('--greedy', type=int, default=0)
    ap.add_argument('--sub_sample', type=int, default=1)
    ap.add_argument('--rep_pen', type=float, default=1.05)
    ap.add_argument('--temp', type=float, default=0.9)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    t0 = time.perf_counter()
    tts = Qwen3TTSModel.from_pretrained(args.model, dtype=torch.bfloat16,
                                        attn_implementation="sdpa", device_map=device)
    model = tts.model
    model.eval()
    print(f"[load] {time.perf_counter() - t0:.1f}s type={model.tts_model_type}", flush=True)

    if args.spk == "mean":
        assert args.ref_jsonl, "--spk mean 需要 --ref_jsonl"
        t0 = time.perf_counter()
        e = mean_speaker(model, tts.processor, args.ref_jsonl, args.spk_limit, device)
        with torch.no_grad():
            model.talker.model.codec_embedding.weight[SPEAKER_CODE_ID] = e[0].to(
                model.talker.model.codec_embedding.weight.dtype).to(model.talker.model.codec_embedding.weight.device)
        print(f"[spk] mean over {args.spk_limit} clips, norm={float(e.norm()):.3f}, "
              f"{time.perf_counter() - t0:.1f}s", flush=True)

    tc = model.config.talker_config
    tc.spk_id = {args.speaker: SPEAKER_CODE_ID}
    tc.spk_is_dialect = {args.speaker: False}
    model.tts_model_type = "custom_voice"
    if args.spk == "none":
        w = model.talker.model.codec_embedding.weight
        print(f"[spk] row3000 norm={float(w[SPEAKER_CODE_ID].float().norm()):.3f} (未注入)", flush=True)

    want = None if args.sents == "all" else set(args.sents.split(","))
    seeds = [int(s) for s in args.seeds.split(',')]
    rows = []
    for sid, text, lang in SENTS:
        if want and sid not in want:
            continue
        for seed in seeds:
            ids = tts._tokenize_texts([tts._build_assistant_text(text)])
            torch.manual_seed(seed)
            t0 = time.perf_counter()
            codes, _ = model.generate(input_ids=ids, languages=[lang], speakers=[args.speaker],
                                      max_new_tokens=args.max_new, do_sample=not args.greedy,
                                      non_streaming_mode=bool(args.non_streaming),
                                      temperature=args.temp, top_k=50, top_p=1.0,
                                      subtalker_dosample=bool(args.sub_sample),
                                      repetition_penalty=args.rep_pen)
            c = codes[0].cpu()
            n = int(c.shape[0])
            eos = bool((c[:, 0] == tc.codec_eos_token_id).any())
            wavs, sr = model.speech_tokenizer.decode([{"audio_codes": c}])
            wav = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
            name = f"{sid}_s{seed}.wav"
            sf.write(out / name, wav, sr)
            dt = time.perf_counter() - t0
            uniq0 = len(set(c[:, 0].tolist()))
            rows.append(dict(model=args.model, spk=args.spk, sent=sid, lang=lang, seed=seed, file=name,
                             uniq0=uniq0,
                             frames=n, eos=eos, dur=round(len(wav) / sr, 2), wall=round(dt, 2),
                             f0=f0_med(wav, sr)))
            print(f"{sid:4s} s{seed:4d} frames={n:4d} uniq0={uniq0:4d} eos={eos} dur={rows[-1]['dur']:5.2f}s "
                  f"f0={rows[-1]['f0']:6.1f}Hz {dt:5.2f}s", flush=True)
    (out / "metrics.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    d = [r["dur"] for r in rows]
    print(f"[sum] {len(rows)} takes, dur {min(d):.2f}-{max(d):.2f}s, eos {sum(r['eos'] for r in rows)}/{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
