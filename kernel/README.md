# 融合 CUDA kernel（Qwen3-TTS talker decode）

把一层解码里的多个小算子合成一个 kernel，减少 kernel 启动/排空开销。`fused_qkv.py` 里嵌了
C++/CUDA 源码（权威版本），构建成 `vts_fused_qkv.pyd` 后由 `vts_ai` 的 `tts_server` 在 CUDA graph
捕获之前 `patch()` 进 `faster_qwen3_tts`。

## 文件

| 文件 | 说明 |
|---|---|
| `fused_qkv.py` | 内核源码（`_CPP`/`_CUDA` 字符串）+ `patch()`：替换 talker/predictor 解码层里的 | 
| | `input_layernorm + q/k/v_proj + q/k_norm + RoPE`（按 head 分块，一个 block 一个 head）、 | 
| | `o_proj/down_proj` 的残差 epilogue、`post_attention_layernorm + gate/up + SiLU*Mul`、解码 attention、 | 
| | 以及运行期的守卫（形状/dtype）和 `.pyd` 加载 |
| `build_fused_qkv.py` | 找到 vcvars/ninja、调用 `fused_qkv.load()` 编译，产物 `.cache/torch_ext/vts_fused_qkv/`；`--check` 只报告状态 |
| `check_fused_qkv.py` | 正确性自检：拿模型里真实一层，逐输出与 torch 原生实现对比（`--model <Qwen3-TTS Base>`） |
| `custom_gemv.py` | 独立的 GEMV 实验（grid-stride warp-per-row），不依赖模型 |
| `cuda/epi_fuse.cu` | 早期形状探针：7 个独立节点 vs 1 个融合节点（1.33×），纯 CUDA 可单独编译 |
| `cuda/tts_kernel.cu`、`cuda/tts_kernel_fixed.cu` | 更早的独立 `.cu` 副本（已被 `fused_qkv.py` 内嵌版取代，留作参考） |
| `bench/bench_talker.py` | 四个融合算子按 talker 真实尺寸逐项计时（CUDA graph + L2 冲刷） |
| `bench/bench_attn.py` | 解码 attention 各路径对比：repeat_kv / 带 mask 的 sdpa / 无 mask / gqa，seq 512/256/128 |
| `docs/fusion-experiments.md` | 融合实验记录（为什么 per-layer barrier 更慢、最终选了 epilogue 融合、每阶段实测） |
| `docs/tts-kernel-speedup-2026-12-11.md` | 加速账：每步省多少、总共快多少、两个测量口径的区别 |
| `docs/performance-notes.md` | RTX 5070 Laptop 8GB 的功耗/带宽/TTS 推理笔记 |

## 四个融合算子

都在 `fused_qkv.py` 里，一个 Python 调用 = 一个 CUDA kernel 节点。

| Python 入口 | 融合了什么 | 并行方式 | 来源 |
|---|---|---|---|
| `fused_qkv` | `input_layernorm` + q/k/v 投影 + per-head RMSNorm + RoPE（含 talker 的 MRoPE 分段） | grid=32（一个 block 一个 head），block=1024，warp-per-row | 每层约 20 个节点 → 1 个 |
| `fused_proj_res` | `o_proj` / `down_proj` + 残差 epilogue（可原地写回） | grid=min(216,rows)，block=256，warp-per-row | idem |
| `fused_mlp_gu` | `post_attention_layernorm` + `gate_proj`/`up_proj` + SiLU×Mul | grid=(rows+7)/8，block=256，一行同时算 gate/up | idem |
| `fused_attn` | 解码 attention：GQA 直接寻址（不 `repeat_kv`）、按 `pos` 截断、不吃 mask | grid=16（一个 q 头），block=256 | 每层 204 µs → ~32 µs |

**都不需要 grid barrier**：per-head RMSNorm/RoPE 只依赖本 head 的 128 个数，全在块内；
`gate/up` 在同一 block 里各算一行。之前试过 cooperative 融合（20 个 kernel + 19 次 grid barrier）
反而只有 0.85×，见 `docs/fusion-experiments.md` §6.2。

关键设计点（`docs/fusion-experiments.md` §7~§10 有完整数据）：

* **对齐 torch 的 kernel 边界**：投影结果先取整回 bf16 再进 RMSNorm/残差，所以 `v`、`o_proj`、
  `gate/up`、`down` 都与 torch **逐位一致**；q/k 唯一差异来自 fp32 保留（rel ~3e-3），整层 rel 3.3e-3。
* **`input_layernorm` 每块冗余算一遍**：H 只有 1024/2048，换掉 5 个节点很划算。
* **解码 attention 是这条链上最大的一笔**：模型 `max_seq_len` 默认 2048，而有效 key 只有 `pos+1`；
  且 transformers 在有 mask 时不用 GQA，每层先 `repeat_kv` 复制 24 MB。改成按 `pos` 截断后
  2.3 ms/step 降到 ~0.9 ms。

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

## 测量（复现文档里的数字）

```powershell
# 四个算子逐项计时（talker 形状 H=2048 I=6144）
python kernel\bench\bench_talker.py
# attention 各路径对比（seq 512/256/128）
python kernel\bench\bench_attn.py
# 早期形状探针：7 节点 vs 1 节点
vcvars64.bat
nvcc -O3 -std=c++17 -arch=sm_120 -o epi_fuse.exe kernel\cuda\epi_fuse.cu
epi_fuse.exe
```

阶段级 profile（`tools/profile_tts.py`）和真实服务 A/B（`tools/ab_audio.py`）在 `vts_ai` 仓库，
因为它们要加载模型；数字和口径见 `docs/tts-kernel-speedup-2026-12-11.md`。

两个坑（都踩过）：

* **单算子计时必须 reps=1**：一次捕获里回放多次，16 MB 的 QKV 会在 32 MB L2 里重复命中，
  量出 399 GB/s 这种超过理论带宽的假数；
* **冷时钟**：空闲后前 ~100 ms 只有 ~91 GB/s，计时前要先把时钟跑热。

绝对数还受**显存时钟**影响：空闲时 9001 MHz、满载 11001 MHz，同样的 kernel 差 ~20%
（上面文档里的数都是 11001 MHz 时量的）。所以别把两次不同状态下的数字混着比。

## 在 `vts_ai` 里启用

`vts_ai\tts_server.py` 的 `_apply_kernel()` 会在 `--kernel cuda` 时导入 `fused_qkv`：
- 优先找环境变量 `VTS_TTS_DEVKIT` 指向的本仓库；
- 否则找 `vts_ai` 同级目录 `vts_tts_devkit\kernel\`；
- 都没有就回退普通实现（`/health.kernel=torch` + `kernel_note` 说明）。

注意：patch 必须在 `FasterQwen3TTS.warmup()`（CUDA graph 捕获）之前。已验证的形状：
talker H=2048 / predictor H=1024、16 Q head / 8 KV head、head_dim=128。
