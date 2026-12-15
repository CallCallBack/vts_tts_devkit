# 融合 CUDA kernel（Qwen3-TTS talker decode）

把一层解码里的多个小算子合成一个 kernel，减少 kernel 启动/排空开销。`fused_qkv.py` 里嵌了
C++/CUDA 源码（权威版本），构建成 `vts_fused_qkv.pyd` 后由 `vts_ai` 的 `tts_server` 在 CUDA graph
捕获之前 `patch()` 进 `faster_qwen3_tts`。

## 文件

| 文件 | 说明 |
|---|---|
| `fused_qkv.py` | 内核源码（`_CPP`/`_CUDA` 字符串）+ `patch()`：替换 talker/predictor 解码层里的 |
| | `input_layernorm + q/k/v_proj + q/k_norm + RoPE`（按 head 分块，一个 block 一个 head）、 |
| | `o_proj/down_proj` 的残差 epilogue、`post_attention_layernorm + gate/up + SiLU*Mul`、解码 attention |
| `build_fused_qkv.py` | 找到 vcvars/ninja、调用 `fused_qkv.load()` 编译，产物 `.cache/torch_ext/vts_fused_qkv/`；`--check` 只报告状态 |
| `check_fused_qkv.py` | 正确性自检：拿模型里真实一层，逐输出与 torch 原生实现对比（`--model <Qwen3-TTS Base>`） |
| `custom_gemv.py` | 独立的 GEMV 实验（grid-stride warp-per-row），不依赖模型 |
| `cuda/tts_kernel.cu`、`cuda/tts_kernel_fixed.cu` | 早期实验用的独立 `.cu` 副本（已被 `fused_qkv.py` 内嵌版取代，留作参考） |
| `docs/fusion-experiments.md` | 融合实验记录（为什么 per-layer barrier 更慢、最终选了 epilogue 融合） |
| `docs/performance-notes.md` | RTX 5070 Laptop 8GB 的功耗/带宽/TTS 推理笔记 |

## 构建与检查（Windows）

```powershell
# 构建（已存在则跳过；--force 强制重编）
python kernel\build_fused_qkv.py
# 只看状态（不导入 torch，很快）
python kernel\build_fused_qkv.py --check
# 正确性自检
python kernel\check_fused_qkv.py --model "<Qwen3-TTS-1.7B-Base 目录>"
```

产物：

```
.cache\torch_ext\vts_fused_qkv\
    vts_fused_qkv.pyd       编译好的扩展（运行期直接 importlib 加载，不需要编译器）
    BUILD_INFO.json          arch / torch / cuda / 编译时间
```

`.pyd` 是按**构建机那张卡**的架构编的（默认只编当前设备）。换卡要重编，或用
`TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;12.0"` 编多架构再分发。

## 在 `vts_ai` 里启用

`vts_ai\tts_server.py` 的 `_apply_kernel()` 会在 `--kernel cuda` 时导入 `fused_qkv`：
- 优先找环境变量 `VTS_TTS_DEVKIT` 指向的本仓库；
- 否则找 `vts_ai` 同级目录 `vts_tts_devkit\kernel\`；
- 都没有就回退普通实现（`/health.kernel=torch` + `kernel_note` 说明）。

注意：patch 必须在 `FasterQwen3TTS.warmup()`（CUDA graph 捕获）之前。已验证的形状：
talker H=2048 / predictor H=1024、16 Q head / 8 KV head、head_dim=128。
