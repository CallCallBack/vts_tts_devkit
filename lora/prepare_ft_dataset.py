"""把原始录音整理成 Qwen3-TTS 官方微调格式（train_raw.jsonl）。

官方格式（Qwen3-TTS/finetuning/README.md）每行：
    {"audio": "...wav", "text": "转录文本", "ref_audio": "...ref.wav"}
之后用官方 prepare_data.py 抽 audio_codes，再 sft_12hz.py 训练。

本脚本负责：
1. 统一转 24 kHz 单声道、峰值归一；
2. 按静音切 3~20 秒片段，丢掉过短/削波/太安静的；
3. 选一段 8~15 秒最干净的当 ref_audio；
4. 生成 dataset/audio/*.wav、train_raw.jsonl、transcripts.csv（待填/自动转录）。

用法：
    python lora/prepare_ft_dataset.py --input <raw 目录> --out <dataset 目录>
    python lora/prepare_ft_dataset.py ... --transcribe      # 需要装 faster-whisper
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8")

TARGET_SR = 24000
AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac"}


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    y, sr = sf.read(str(path), always_2d=True, dtype="float32")
    y = y.mean(axis=1)
    return y, int(sr)


def resample(y: np.ndarray, sr: int, target: int = TARGET_SR) -> np.ndarray:
    if sr == target:
        return y
    return librosa.resample(y, orig_sr=sr, target_sr=target).astype(np.float32)


def split_segments(y: np.ndarray, sr: int, min_s: float, max_s: float,
                   top_db: float = 35.0, gap_s: float = 0.35) -> list[np.ndarray]:
    """按静音切分，再拼成 3~20 秒的片段。"""
    if len(y) == 0:
        return []
    intervals = librosa.effects.split(y, top_db=top_db, frame_length=2048, hop_length=512)
    if len(intervals) == 0:
        return []
    gap = int(gap_s * sr)
    max_len = int(max_s * sr)
    min_len = int(min_s * sr)

    segments: list[np.ndarray] = []
    start, end = int(intervals[0][0]), int(intervals[0][1])
    for a, b in intervals[1:]:
        a, b = int(a), int(b)
        if b - start <= max_len and a - end <= gap:
            end = b
            continue
        segments.append(y[start:end].copy())
        start, end = a, b
    segments.append(y[start:end].copy())

    # 单段仍然过长（连续说话没停顿）→ 硬切
    out: list[np.ndarray] = []
    for seg in segments:
        if len(seg) <= max_len:
            out.append(seg)
        else:
            for i in range(0, len(seg), max_len):
                out.append(seg[i:i + max_len])
    # 过短的丢掉
    return [s for s in out if len(s) >= min_len]


def normalize(seg: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(seg)) + 1e-9)
    seg = seg * (0.90 / peak)
    return np.clip(seg, -1.0, 1.0)


def quality(seg: np.ndarray) -> dict:
    rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-9)
    peak = float(np.max(np.abs(seg)))
    return {
        "rms_dbfs": round(20 * math.log10(rms), 1),
        "peak": round(peak, 3),
        "clipped": bool(peak >= 0.999),
    }


def transcribe_all(paths: list[Path], language: str, model_size: str) -> list[str]:
    from faster_whisper import WhisperModel

    print(f"[asr] faster-whisper {model_size} …", flush=True)
    model = WhisperModel(model_size, device="auto", compute_type="int8")
    texts = []
    for p in paths:
        segments, _ = model.transcribe(str(p), language=language, vad_filter=True)
        texts.append("".join(s.text for s in segments).strip())
        print(f"[asr] {p.name}: {texts[-1][:40]}", flush=True)
    return texts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True, help="原始录音目录或单个文件")
    ap.add_argument("--out", type=Path, required=True, help="输出数据集目录")
    ap.add_argument("--min-sec", type=float, default=3.0)
    ap.add_argument("--max-sec", type=float, default=20.0)
    ap.add_argument("--ref", type=Path, default=None, help="指定参考音频；不指定则自动挑 8~15 s 最干净的一段")
    ap.add_argument("--transcribe", action="store_true", help="用 faster-whisper 自动转录（需先安装）")
    ap.add_argument("--asr-model", default="small", help="faster-whisper 模型大小：tiny/base/small/medium")
    ap.add_argument("--language", default="zh")
    ap.add_argument("--min-rms-dbfs", type=float, default=-45.0)
    args = ap.parse_args()

    inputs: list[Path] = []
    if args.input.is_file():
        inputs = [args.input]
    else:
        inputs = sorted(p for p in args.input.rglob("*") if p.suffix.lower() in AUDIO_EXT)
    if not inputs:
        print(f"[err] {args.input} 里没有音频文件（支持 {sorted(AUDIO_EXT)}）")
        return 2

    audio_dir = args.out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    skipped = 0
    index = 0
    for src in inputs:
        try:
            y, sr = load_audio(src)
        except Exception as exc:  # noqa: BLE001
            print(f"[skip] {src.name}: 读不了（{exc}）")
            skipped += 1
            continue
        y = resample(np.asarray(y, dtype=np.float32), sr)
        y, _ = librosa.effects.trim(y, top_db=35)
        for seg in split_segments(y, TARGET_SR, args.min_sec, args.max_sec):
            seg = normalize(seg)
            q = quality(seg)
            if q["clipped"] or q["rms_dbfs"] < args.min_rms_dbfs:
                skipped += 1
                continue
            index += 1
            name = f"utt{index:04d}.wav"
            sf.write(str(audio_dir / name), seg, TARGET_SR, subtype="PCM_16")
            records.append({
                "audio": str((audio_dir / name).resolve()),
                "text": "",
                "ref_audio": "",
                "duration": round(len(seg) / TARGET_SR, 2),
                **q,
                "source": src.name,
            })

    if not records:
        print("[err] 没有产出可用片段；检查录音音量/时长（需要 3~20 s 的清晰语音）")
        return 3

    # 参考音频：优先显式指定，否则从 8~15 s 里挑 RMS 最高的
    ref_path = args.out / "ref.wav"
    if args.ref is not None:
        y, sr = load_audio(args.ref)
        y = normalize(resample(np.asarray(y, dtype=np.float32), sr))
        sf.write(str(ref_path), y, TARGET_SR, subtype="PCM_16")
    else:
        cands = [r for r in records if 8.0 <= r["duration"] <= 15.0]
        if not cands:
            cands = sorted(records, key=lambda r: abs(r["duration"] - 10.0))[:1]
        best = max(cands, key=lambda r: r["rms_dbfs"])
        shutil.copy2(best["audio"], ref_path)
        print(f"[ref] 自动选：{Path(best['audio']).name}（{best['duration']}s, {best['rms_dbfs']} dBFS）")
    for r in records:
        r["ref_audio"] = str(ref_path.resolve())

    # 转录
    texts: list[str] = []
    if args.transcribe:
        try:
            texts = transcribe_all([Path(r["audio"]) for r in records], args.language, args.asr_model)
        except ImportError:
            print("[warn] 没装 faster-whisper，先留空：pip install faster-whisper（HF 走 hf-mirror）")
            texts = [""] * len(records)
    else:
        texts = [""] * len(records)
    for r, t in zip(records, texts):
        r["text"] = t

    # 输出官方 JSONL + 待校对 CSV
    jsonl = args.out / "train_raw.jsonl"
    with jsonl.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps({"audio": r["audio"], "text": r["text"], "ref_audio": r["ref_audio"]},
                                ensure_ascii=False) + "\n")
    csv = args.out / "transcripts.csv"
    with csv.open("w", encoding="utf-8") as fh:
        fh.write("file,text\n")
        for r in records:
            fh.write(f"{Path(r['audio']).name},{r['text']}\n")

    total = sum(r["duration"] for r in records)
    manifest = {
        "count": len(records),
        "total_seconds": round(total, 1),
        "total_minutes": round(total / 60, 2),
        "skipped": skipped,
        "target_sr": TARGET_SR,
        "ref_audio": str(ref_path.resolve()),
        "segments": records,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[ok] {len(records)} 段 / {total / 60:.1f} 分钟；跳过 {skipped} 段")
    print(f"     {jsonl}")
    print(f"     {csv}  ← 文本待填/校对（或加 --transcribe 自动转写）")
    print(f"     {ref_path}  ← 建议 8~15 s、最干净的一段")
    missing = sum(1 for r in records if not r["text"])
    if missing:
        print(f"[warn] {missing} 段没有文本；官方训练要求 text 非空，填好再跑 prepare_data.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
