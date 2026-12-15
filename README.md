# vts_tts_devkit

`vts_ai` 的 TTS 侧开发套件：**Qwen3-TTS 1.7B 的 LoRA 微调脚本** + **融合 CUDA kernel**。
两者都只跟 TTS 模型/推理有关，和 VTube Studio 管线本身解耦，所以单独放一个仓库。

| 目录 | 内容 |
|---|---|
| [`lora/`](lora/README.md) | 修正版 LoRA 微调（`sft_fix.py` / `merge_fix.py` / `eval_custom.py` / 数据准备），含官方 `finetuning/` 两个 bug 的说明 |
| [`kernel/`](kernel/README.md) | 融合 CUDA kernel（QKV+norm+RoPE 等 epilogue）+ 构建/检查脚本 + 实验记录 |

## 与 `vts_ai` 的关系

- **LoRA**：`lora/` 产出的 `custom_voice` 模型目录，在 `vts_ai` 控制台「声音库 → 导入 LoRA（微调模型）」
  里登记成 `mode: "lora"` 的音色（只登记路径，不复制权重）。
- **kernel**：`vts_ai` 的 `tts_server.py --kernel cuda` 启动时会 `import fused_qkv` 并 `patch()`。
  把本仓库 clone 到 `vts_ai` 的同级目录（`../vts_tts_devkit`）即可自动找到 `kernel/`；
  或者设环境变量 `VTS_TTS_DEVKIT=<本仓库路径>`。找不到时 `vts_ai` 会回退到普通实现，并在 `/health`
  的 `kernel_note` 里说明。
- kernel 的 `.pyd` 按构建机的显卡架构编译（本机 RTX 5070 Laptop = sm_120），不入库；
  `python kernel/build_fused_qkv.py` 在本机构建，产物落在本仓库 `.cache/torch_ext/`。

## 环境

- Python：`vts_ai` 的 `.venv2`（torch cu128 / transformers 5.15 / peft 0.22 / qwen-tts / faster_qwen3_tts）
- kernel 构建额外需要：nvcc、MSVC（`cl.exe`）、ninja——只构建时用，运行期只需 `.pyd`
- sox 在 PATH（否则 `qwen_tts` 导入失败）；`vts_ai\tools\bin\sox.exe` 可直接用
