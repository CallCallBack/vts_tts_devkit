# vts_tts_devkit

`vts_ai` 的 TTS 侧 **CUDA 融合内核**开发套件。

> LoRA 微调工具已拆分到独立仓库
> [`vts_tts_lora`](https://github.com/CallCallBack/vts_tts_lora)（只存 adapter + 紧凑包，不存基座）。

| 目录 | 内容 |
|---|---|
| [`kernel/`](kernel/README.md) | 融合 CUDA kernel（QKV+norm+RoPE 等 epilogue）+ 构建/检查脚本 + 实验记录 |

## 与 `vts_ai` 的关系

- **kernel**：`vts_ai` 的 `tts_server.py --kernel cuda` 启动时会 `import fused_qkv` 并 `patch()`。
  把本仓库 clone 到 `vts_ai` 的同级目录（`../vts_tts_devkit`）即可自动找到 `kernel/`；
  或者设环境变量 `VTS_TTS_DEVKIT=<本仓库路径>`。找不到时 `vts_ai` 会回退到普通实现，并在 `/health`
  的 `kernel_note` 里说明。
- kernel 的 `.pyd` 按构建机的显卡架构编译（本机 RTX 5070 Laptop = sm_120），不入库；
  `python kernel/build_fused_qkv.py` 在本机构建，产物落在本仓库 `.cache/torch_ext/`。

## 环境

- Python：`vts_ai` 的 `.venv2`（torch cu128 / transformers 5.15 / qwen-tts / faster_qwen3_tts）
- kernel 构建额外需要：nvcc、MSVC（`cl.exe`）、ninja——只构建时用，运行期只需 `.pyd`
- sox 在 PATH（否则 `qwen_tts` 导入失败）；`vts_ai\tools\bin\sox.exe` 可直接用
