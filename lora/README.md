# LoRA 微调（Qwen3-TTS 1.7B）工具

这套脚本把 Qwen3-TTS Base 微调成 `custom_voice` 模型（固定角色音色，推理时不再带参考音频），
产出可以直接在 `vts_ai` 声音库里登记的模型目录。

> 环境：能 import `qwen_tts` 的 Python 即可（`vts_ai` 里是 `.venv2`：torch cu128 / transformers 5.15 /
> peft 0.22 / qwen-tts）。需要 `sox` 在 PATH 上（`vts_ai\tools\bin\sox.exe`），否则 `qwen_tts` 导入即失败。

## 为什么不用官方 `finetuning/` 原样跑

QwenLM/Qwen3-TTS 的 `finetuning/sft_12hz.py` + `dataset.py` 在当前依赖上有两个致命 bug，
直接跑会得到「loss 看着在降、生成完全不能用」的模型：

1. **`dataset.py` 漏了 `talker.text_projection`**
   训练时文本嵌入是 `text_embedding(text_ids)`，推理时是 `text_projection(text_embedding(text_ids))`。
   实测 base 在自己生成的 codec 上做 teacher-forcing：不投影 CE=9.98，投影后 **0.42**；
   64 条训练片段上 8.97 → **1.04**。

2. **`loss_function` 多 shift 一格**
   官方已经手工把 labels 左移（`labels=codec_0_labels[:, 1:]`），但 transformers ≥4.46 的
   `PreTrainedModel.loss_function` 内部又 shift 一次，模型实际在学「隔一个」预测。
   实测 `outputs.loss` 精确等于 shift-1 的 CE：talker 12.4461（正确 8.9718），
   sub-talker 9.6463（正确 7.1110）。

本目录的 `sft_fix.py` 修了这两处（文本走 `text_projection`、loss 自己算不 shift），
`dataset.py` 是官方文件（只用来取 batch 组装逻辑，本身不改）。

## 流程

在 devkit 仓库根目录：

```powershell
$py = "<vts_ai>\.venv2\Scripts\python.exe"
$env:PATH = "<vts_ai>\tools\bin;$env:PATH"

# 0) 可选：原始录音 → 官方微调格式（3~20 秒切片、24kHz、选参考、生成 train_raw.jsonl）
& $py lora\prepare_ft_dataset.py --input <raw 目录> --out <dataset 目录>

# 1) 数据：jsonl 每行 {audio, text, ref_audio, language}，先补 audio_codes
& $py lora\prepare_data.py `
  --tokenizer_model_path "<Qwen3-TTS-Tokenizer-12Hz>" `
  --input_jsonl train_raw.jsonl --output_jsonl train_with_codes.jsonl

# 2) 训练（LoRA r=16，约 6 分钟/epoch，8 GB 卡峰值 6.3 GB）
& $py lora\sft_fix.py `
  --init_model_path "<Qwen3-TTS-1.7B-Base>" `
  --train_jsonl train_with_codes.jsonl `
  --output_model_path out_fix --epochs 1 --lr 1e-4 --sub_weight 0

# 3) 合并成 custom_voice 模型（注入参考音频的说话人向量）
& $py lora\merge_fix.py `
  --base "<Qwen3-TTS-1.7B-Base>" `
  --adapter out_fix\adapter_epoch0.pt `
  --out out_fix\final `
  --ref_jsonl train_with_codes.jsonl --spk mean --speaker furina

# 4) 评估（custom_voice 生成 + 时长/f0）
& $py lora\eval_custom.py --model out_fix\final --spk first --out takes
```

训练数据里所有样本的 `ref_audio` 要指向同一个参考文件（`build_dataset` 之类做数据集时定好）。
合并完的 `final/` 就是 `vts_ai` 的 `mode: "lora"` 音色要的模型目录：在 `vts_ai` 控制台
「声音库 → 导入 LoRA（微调模型）」登记，或：

```
POST http://127.0.0.1:8092/api/voices/lora
{"name":"角色（中·LoRA）","model":"out_fix/final","speaker":"furina",
 "ref_wav":"voices/<id>/ref.wav","select":true}
```

## 关键经验

- **`--sub_weight 0`**：官方 loss 里带 `0.3 × sub_talker_loss`。它能把声学码本 CE 从 6.8 压到 3.1，
  但会让 talker 依赖自己生成的声学码，**自由生成停不下来**（1 epoch 4/15 触顶，2 epoch 11/15）。
  去掉后 1 epoch 0/15 触顶，且 teacher-forced talker CE 更低（0.865 vs 0.944）。
- **说话人向量**：`dataset.py` 里每个样本的 `ref_audio` 决定训练时喂进去的说话人向量；推理时
  `custom_voice` 用的是注入 `codec_embedding[3000]` 的那个向量。所以**所有样本的 `ref_audio`
  必须指向同一个参考文件**，`merge_fix.py` 也用同一个文件的向量。
- **参考音频的音高会被带进模型**：用演出/播报腔参考，f0 会整体抬高（实测 333 Hz）；
  换成日常对话参考后降到 ~203 Hz（详见 `vts_ai/PROJECT.md` 13.10）。
- **显存**：8 GB 够用（LoRA + 冻结底座，峰值 6.3 GB）；不需要 DeepSpeed / 全参微调。
- 训练完只保留 `adapter_epoch*.pt`（约 73 MB）和最终合并目录；中间模型可以删。
- 同一配置下 1/2/3 epoch 都能自然停（0/15~0/12 触顶）；3 epoch 的 teacher-forced CE 最低
  （0.862 → 0.781 → 0.684），但生成时长/音高的方差也更大。
