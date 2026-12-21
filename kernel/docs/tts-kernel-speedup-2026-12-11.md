# TTS 推理加速账（2026-12-11）

这一轮把 Qwen3-TTS 的解码路径重写成了融合 CUDA kernel，**RTF 从 0.554 降到 0.399（1.39×）**。
这份文档只回答两件事：每步省了多少、总共快了多少。

> 本文是 `vts_ai/docs/tts-kernel-speedup-2026-12-11.md` 的镜像。
> kernel 源码与测量脚本在本仓库：`kernel/fused_qkv.py`、`kernel/bench/`、`kernel/cuda/epi_fuse.cu`；
> 阶段级 profile（`tools/profile_tts.py`）与真实服务 A/B（`tools/ab_audio.py`）仍在 `vts_ai`。

---

## 0. TL;DR

| 口径 | 之前 | 之后 | 加速比 |
|---|---|---|---|
| profile 每步墙钟（chunk 16） | 44.3 ms | **31.7–31.9 ms** | **1.39×** |
| profile RTF（chunk 16） | 0.554 | **0.396–0.399** | **1.39×** |
| 真实服务 RTF（chunk 8，HTTP 流式） | 0.685 | **0.533** | **1.29×** |
| 首块延迟 | 636 / 654 / 637 ms | **547 / 577 / 558 ms** | −0.08 ~ −0.13 s |
| 5.12 s 音频的端到端墙钟 | 2.84 s | **2.03–2.04 s** | 1.39× |

RTF < 1 表示比实时快；0.399 意味着**同样的显卡现在能同时喂 2.5 路实时**。

---

## 1. 两个口径，别混用

| 工具 | 测什么 | 用途 |
|---|---|---|
| `tools/profile_tts.py` | 用 CUDA event 给 talker / predictor / vocoder / sample 打点，**不经过 HTTP** | 干净地看每步的钱花在哪；换实现时做 A/B |
| `tools/ab_audio.py` | 起真实 TTS 服务（`tts_server.py`），走 HTTP 流式，边收边算 | 用户真正感知到的速度（含首块延迟、服务开销） |

两者数值不一样是正常的：真实服务多了 HTTP/分块/队列，而且 `chunk_size` 不同
（profile 用 16，服务配置用 8）。**同一口径下的前后对比才有意义。**

> 注意：采样是随机的，同一句话两次生成的音频长度不同（1.92 s vs 2.08 s 这种）。
> 所以比较要用 **RTF（每音频秒的合成耗时）**，不能直接比合成总耗时。

---

## 2. 每步的账（ms/step，chunk 16）

| 组成 | 之前 | 之后 | 变化 |
|---|---|---|---|
| predictor（每步 15 个码本 × 5 层） | 17.23 | **11.76** | −5.47 |
| talker（每步 28 层） | 17.91 | **11.23** | −6.68 |
| 声码器（vocab_decode，每 16 步一次，摊到每步） | 5.98 | 5.81 | −0.17 |
| 采样（sample） | 0.44 | 0.44 | 0 |
| codec_head | 0.04 | 0.05 | 0 |
| 未归因（进程间/发图/同步） | 2.7 | 2.6 | −0.1 |
| **合计** | **44.3** | **31.9** | **−12.4** |

省下来的 12.4 ms 里，**talker 和 predictor 各占一半左右**，声码器基本没动
（它现在成了单步里第三大项，下一步该动它）。

---

## 3. 分阶段加速比

四步做下来的增量（每一步都是独立 A/B，同一会话背靠背）：

| 阶段 | predictor | talker | 每步 | RTF | 相对上一步 |
|---|---|---|---|---|---|
| baseline（torch 原生） | 17.08 | 18.08 | 44.2 | 0.553 | — |
| ① QKV epilogue 融合 | 14.24 | 17.07 | 40.4 | 0.505 | 1.09× |
| ② + o_proj / MLP / down 融合 | 12.55 | 16.02 | 37.3 | 0.467 | 1.08× |
| ③ + 解码 attention kernel | 11.76 | 11.23 | **31.9** | **0.399** | 1.17× |
| **累计** | **1.45×** | **1.61×** | **1.39×** | **1.39×** | |

三个阶段的收益来源完全不同：

* ① 和 ② 是**减少节点数**：每层从 ~11 个 GPU 节点压到 4 个。换 kernel 实现没用（之前
  单独换 GEMV 只有 1.02×），但把 layernorm/RoPE 那一串小算子吞进 GEMV，收益立刻出来。
* ③ 是**减少无用功**：attention 之前每层都在 max_cache_len=2048 上算，而真正有效的
  key 只有 `pos+1` 个；顺带省掉了 `repeat_kv` 的 24 MB 拷贝。这一项单独就有 1.17×。

---

## 4. 单层的账（为什么是这些地方）

| | 每层耗时 | 权重流量下限* | 差额 |
|---|---|---|---|
| talker（H=2048, I=6144, 100.8 MB/层） | 640 µs → **401 µs** | 342 µs | 298 → **59 µs** |
| predictor（H=1024, I=3072, 31.5 MB/层） | 230 µs → **157 µs** | 107 µs | 123 → **50 µs** |

\* 按实测的 295 GB/s（连续流）算，不是理论 384 GB/s。

talker 每层现在 401 µs，其中 342 µs 是**必须读的权重**，只剩 59 µs 的余量。
也就是说 talker 已经接近这颗卡在这套权重上的物理下限。

---

## 5. 关键的那次"挖"：attention 被埋掉了

一开始按静态分析估 attention 只有 ~80 µs/层。实测方法是**让它多算一遍再丢掉**
（输出不变，只多花时间），拿差值反推：

```
talker 16.02 ms/step  ->  21.76 ms/step      多算一次 attention = 5.74 ms/step
```

5.74 ms / 28 层 = **204 µs/层**，比估算大 2.5 倍。原因查出来是两条：

1. `model.py` 的 `max_seq_len` 默认 **2048**。每层 attention 都在 2048 个 key 上算，
   而实际有效的只有 `pos+1`（生成早期只有一百多）。等于 **90% 的算力和带宽花在被 mask 掉的位置上**。
2. transformers 的 `use_gqa_in_sdpa()` 在**有 attention_mask 时返回 False** ——
   于是每层先 `repeat_kv` 把 8 个 KV 头复制成 16 个（**24 MB 拷贝/层**），
   再走带 float mask 的 SDPA（按它自己的注释会 fallback 到 math kernel）。

自己写的解码 attention（`fused_attn`）：一个 block 一个 q 头，按 `pos` 截断，
GQA 直接寻址不复制：

| | 之前 | 之后 |
|---|---|---|
| 每层 attention | 204 µs | **~32 µs** |
| 每步（28 层） | 5.74 ms | ~0.9 ms |
| 每层流量 | ~40 MB | ~1.6 MB（随 pos 增长） |

---

## 6. 正确性

融合 kernel 全部和 torch 原生实现对过（`tools/check_fused_qkv.py`，真实权重）：

| 算子 | predictor | talker |
|---|---|---|
| v 投影 | 逐位一致 | 逐位一致 |
| q / k（含 RMSNorm + RoPE） | rel 2.9e-3 | rel 2.5e-3 ~ 3.9e-4 |
| o_proj + 残差 | 逐位一致 | 逐位一致 |
| gate/up + SiLU×Mul | 逐位一致 | 7.5e-9 |
| down + 残差 | 逐位一致 | 逐位一致 |
| 解码 attention | rel 5.3e-3 | rel 5.3e-3 |
| **整层输出** | rel 3.3e-3 | rel 3.8e-3 |

整层那 3e-3 全部来自"投影结果在 fp32 里做 RMSNorm"（torch 先取整到 bf16），是精度差异不是 bug。

听感：`.cache/ab_audio/{torch,cuda}/` 下有同一批文本的 wav，无削波、响度分布一致。

---

## 7. 怎么切回去 / 怎么复现

**面板**：「语音 TTS」页 → 合成引擎 → **推理实现 [普通 | CUDA 融合]**，旁边显示当前模式，
顶部 TTS pill 也会显示。点一下会保存配置并重启管线，约 40 s 后自动刷新到新状态。

```powershell
# 命令行
python main.py --repl --kernel cuda     # 融合实现
python main.py --repl --kernel torch    # 普通实现

# 面板接口
curl -X POST http://127.0.0.1:8092/api/kernel/cuda
curl -X POST http://127.0.0.1:8092/api/kernel/normal

# 控制台（管线内热切换，可能卡，有 180 s 超时回退）
/cuda   /normal   /kernel
```

> 为什么面板不直接让管线热重启 TTS：实测管线内 stop → start 时，新拉起的 `tts_server`
> 会卡在解释器启动阶段（1 线程 / CPU 0 / 不写 pid）。面板改走"重启整条管线"，
> 由新进程首次拉起 TTS，这条路径每次都正常。细节见 `_CUDA/fusion-experiments.md` 8.0.1。

```powershell
# 构建 / 检查融合 kernel（换显卡或重装环境后需要）
python tools\build_fused_qkv.py            # 构建（已存在则跳过，--force 重编）
python tools\build_fused_qkv.py --check    # 只报告状态
python doctor.py                           # 也会显示融合 kernel 是否可用

# 阶段级 A/B
.\.venv2\Scripts\python.exe tools\profile_tts.py --steps 64 --chunk 16
.\.venv2\Scripts\python.exe tools\profile_tts.py --steps 64 --chunk 16 --fused-qkv

# 真实服务音频 A/B
.\.venv2\Scripts\python.exe tools\ab_audio.py --kernel torch
.\.venv2\Scripts\python.exe tools\ab_audio.py --kernel cuda

# 正确性
.\.cache\pyenv.bat tools\check_fused_qkv.py
```

> `check_fused_qkv.py` 会 `import qwen_tts`，那条链上依赖 SoX；本机用 `.cache\bin\sox.exe` 桩
> 放在 PATH 最前面（`pyenv.bat` 就是这么做的）。

---

## 8. 现在的瓶颈排序

| 项 | 每步 | 占比 | 说明 |
|---|---|---|---|
| talker | 11.23 ms | 35% | 每层 401 µs，其中 342 µs 是权重流量，接近下限 |
| predictor | 11.76 ms | 37% | 每层 157 µs，权重下限 107 µs |
| **声码器** | **5.81 ms** | **18%** | 没动过，下一个数量级的目标 |
| 采样 + 其他 | 3.1 ms | 10% | |

下一步候选：
1. 声码器（`vocab_decode`）——它现在和 predictor 单层同量级，但只是 16 步一次的前向；
2. predictor 每层的 QKV kernel 只有 195 GB/s（32 个 block 喂不满），拆成两段能到 ~300 GB/s，
   预计再省 ~0.7 ms/step；
3. `StaticCache.update` 的两次 `index_copy_` 并进 `fused_qkv`（省 2 个节点/层，~0.3 ms/step）。

---

## 9. 换环境 / 换显卡

kernel 的架构约束、形状约束、三层守卫和构建自动化都在
[portability.md](portability.md)。一句话版本：

* RTX 50 系（**sm_120**）全覆盖，现有 `.pyd` 直接能用，不用重编；
* 40 系及更早要重编：`python tools\build_fused_qkv.py --force`
  （多代卡共存就先设 `TORCH_CUDA_ARCH_LIST`，如 `8.0;8.6;8.9;12.0`）；
* 任何不匹配都会**回退普通实现**并在 `/health` 的 `kernel_note` 里写原因，不会静默出错；
* 换机器后先跑一次 `python tools\build_fused_qkv.py`，再 `python doctor.py` 确认
  「融合 kernel」那一项是 `[ OK ] 可用`。
