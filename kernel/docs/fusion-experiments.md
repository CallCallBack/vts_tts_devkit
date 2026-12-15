# 融合算子实验记录（2026-12-11 晚）

针对 `performance-notes.md` §4.2 的融合估算做了一轮实测，结论和原估算不完全一致，先记下来。

## 0. TL;DR

| 结论 | 说明 |
|---|---|
| **跨 15 步融合不可行** | 第 i 步的输入依赖第 i−1 步采样出的 token，没有并行空间；权重 157 MB 也放不进 32 MB L2 |
| **per-layer 融合（1 kernel + 19 次 grid barrier）实测更慢** | 0.583 ms vs 20 个独立 kernel 的 0.498 ms（同样 150 MB），**0.85×** |
| 原因 | 19 次全 grid 屏障 ≈ 85 µs，比省下的 kernel 启动/排空还贵；CUDA graph 已经把启动开销去掉了 |
| 小 kernel 慢的锅不在“kernel 太小”本身 | 用固定满 grid + grid-stride warp-per-row 时，4 MB GEMV 单次可以很快（L2 命中下 550+ GB/s） |
| 真正该先做的 | 把 torch Linear（cuBLAS GEMV）换成自己的 grid-stride warp-per-row GEMV，**先 A/B 单层再谈融合** |

## 1. 实验 A：4 个 GEMV 阶段融合 vs 独立

`.cache/fusion_probe4.cu`（复现：`nvcc -O3 -arch=sm_120`）

- 5 层 × 4 阶段 = 20 个 GEMV，共 150 MB 随机权重（不是 0，避免显存压缩）；
- separate：20 次 `k_one<<<288,256>>>`；
- fused：1 个 cooperative kernel，4 blocks/SM（144 blocks），阶段间 19 次设备级 barrier（ticket 方案，可跨 launch 复用）。

```
separate 20 kernels : 0.498 ms -> 294 GB/s
fused 1 kernel      : 0.583 ms -> 251 GB/s  (0.85x)
```

结论：**这种形态的融合不划算**。barrier 每次约 4.5 µs（(0.583−0.498)/19），而独立 kernel 在 graph/队列里本来就是背靠背执行，没有可省的 launch 开销。

> 备注：150 MB > L2，但这轮仍可能有 20% 左右 L2 命中；两种形态同等条件，相对比较有效。

## 2. 实验 B：grid 大小对 4/8 MB GEMV 的影响

`.cache/grid_probe.cu`：同一个 warp-per-row GEMV，只改 grid。

- 4 MB（1024×2048）：grid=128 → 0.007 ms；grid=288 → 0.041 ms；波动 6×；
- 8 MB（4096×1024）：grid=512 → 0.009 ms；grid=72 → 0.054 ms。

两组数字都**超过 384 GB/s 的理论显存带宽**，说明循环里反复读同一块矩阵，命中 L2（4–8 MB 远小于 32 MB），这把尺子量不了 DRAM。
要测 DRAM 必须：① 工作集 > 32 MB 且每轮换数据；② 或用 64 MB dummy buffer 在每个 iteration 前冲 L2。

## 3. 踩到的三个测量坑

1. **零填充会被显存压缩**：`cudaMemset(W,0,...)` 后的 GEMV 带宽虚高（第一版 probe 150 MB 跑出 300+ GB/s，随机数据后掉到 ~250–290）。
2. **小矩阵循环命中 L2**：4–8 MB 反复读会得到 500–900 GB/s 的假象，必须 flush 或换工作集。
3. **VTS 常驻会干扰**：它是持续渲染的进程，测的时候要么关掉，要么多测几轮取中位数。

## 4. 修正后的优先级

1. **单层 A/B（先做这个）**：把 predictor 里一个 `nn.Linear` 换成自定义 grid-stride warp-per-row GEMV，量这一层的时间变化；如果 4–12 MB 的 GEMV 真能到 250–300 GB/s，整个 predictor 会从 16.9 ms 掉到 8–9 ms，**根本不需要融合**。
2. 再测 **QKV 合并成一个 [4096,1024] GEMV**（8.4 MB）和 **gate+up 合并**（12.6 MB），看是否比 3 次小 GEMV 快。
3. per-layer 融合（cooperative + barrier）放最后：当前形态是负收益，除非把 barrier 降到 ~1 µs 以内（减少阶段数、或只在层间同步）。
4. chunk 8→16（实测 1.28×）与上述正交，可以先做。

## 5. 待验证

- 用 CUDA graph 捕获 20 个独立 kernel 时，是否与 probe 里队列背靠背一致（应该一致）；
- 把 `k_one` 的 grid 固定为 216（resident 上限）而不是 288，是否更稳；
- 换成 CUTLASS/cuBLASLt 的 GEMV 是否本来就能到 300 GB/s（若是，则 torch 路径不该这么慢，需查 torch 的 kernel 选择）。

---

## 6. 2026-12-11 晚补测：GPU 空闲 + L2 冲刷 + 随机权重（推翻前面部分结论）

### 6.1 干净基线（VTS 已关，GPU 0%）

`tools/profile_tts.py --chunk 16 --steps 64`：

| 阶段 | 每帧 |
|---|---|
| talker | 18.05 ms |
| predictor | 17.11 ms |
| 声码器 | 5.78 ms |
| sampling / codec_head | 0.39 / 0.05 ms |
| 合计墙钟 | 43.8 ms（RTF 0.548） |

和 VTS 开着时几乎一样 → 之前的 16.9/17.9 ms 不是 VTS 干扰造成的。

### 6.2 单层 7 个 GEMV：cuBLAS vs 自写 grid-stride

`.cache/ab_gemv.cu`：随机权重、每次测量前 64 MB L2 冲刷、GPU 空闲。

| | 每层（30 MB） | 有效带宽 |
|---|---|---|
| cuBLAS（torch 路径） | 0.1439 ms | 204 GB/s |
| 自写 warp-per-row | 0.1245 ms | 235 GB/s |
| 纯读上限（同尺寸） | 0.1205 ms | 243 GB/s |

自写 kernel 已经贴着同尺寸的读上限（235/243 = 97%），比 cuBLAS 快 16%。

### 6.3 端到端 A/B：把模型里所有 M=1 bf16 `F.linear` 换成自写 GEMV

`tools/custom_gemv.py` + `tools/profile_tts.py --patch-gemv`，在 CUDA graph capture **之前**打补丁，所以图里跑的就是自定义 kernel。

| | baseline | patched | 变化 |
|---|---|---|---|
| predictor | 17.11 ms | 16.77 ms | **1.02×** |
| talker | 18.05 ms | 17.76 ms | 1.02× |
| 整段墙钟 | 2.81 s | 2.76 s | 1.02× |

**换 GEMV 实现几乎没用**。说明 predictor 的 17.11 ms 里，GEMV 并不是被 torch 实现拖慢的那部分。

### 6.4 持续负载带宽

`.cache/sustain.cu`：150 MB 工作集（5 层 × 7 矩阵），循环 200 次：

```
chunk 0-2:  ~91 GB/s     ← 从空闲冷启动，SM 频率还在爬
chunk 3-9:  235-253 GB/s ← 稳定后
```

稳定值 ~245 GB/s，仍低于大流量的 337 GB/s。predictor 实测 2.36 GB / 17.11 ms = **138 GB/s**，只有稳定上限的 56%。

### 6.5 修正结论

1. 单层 GEMV 已经接近该尺寸的读上限，**换 kernel / 合 GEMV 收益≈0**（实测 2%）；
2. per-layer 大阶段融合是负收益（0.85×，barrier 4.5 µs/次）；
3. 17.11 ms 与 9.6 ms（2.36 GB @ 245 GB/s）之间还有 **~7.5 ms**，只能来自图里的小算子（rmsnorm、qk_norm+rope、attention、残差、lm_head、sampling）和节点调度间隙；
4. 要定位这 7.5 ms，需要 CUPTI/nsys 的 kernel 级时间线——本机普通权限下 CUPTI 报 `CUPTI_ERROR_INVALID_DEVICE`，nsys 的 agent RPC 也起不来，**必须管理员权限**。

### 6.6 下一步建议

- 用管理员权限跑一次 `nsys profile --trace=cuda --sample=none --cpuctxsw=none`，拿到 900 个节点的 kernel 时间线，确认是"小算子慢"还是"节点间隙"；
- 若是小算子：做**epilogue 融合**（QKV 按 head 分块，块内完成 q/k per-head RMSNorm + RoPE + 写 cache；o_proj 带残差；down 带残差），把每层节点数从 ~12 降到 ~6，**不需要 grid barrier**；
- 若是节点间隙：把整层做成一个 kernel（但 6.2 已证明 barrier 方案不划算，需要更便宜的同步）。

---

## 7. Epilogue 融合（2026-12-11，已实现并接进模型）

### 7.1 nsys 结论：拿不到图内时间线

| 工具 | 结果 |
|---|---|
| Nsight Systems 2024.6.2（本机） | 提权后仍 0 kernel：版本早于 Blackwell，`--list-chips` 里没有 gb206 |
| Nsight Compute 2025.1（本机） | 提权后 `LibraryNotLoaded`：芯片表只有 gb100/gb202/gb203/gb205，**没有 gb206** |
| Nsight Systems 2026.3（免安装 zip，提权） | ✅ 能采到 kernel；但 `--cuda-graph-trace=node` **死锁**（nsys 与目标进程互等，CPU 0%），default 模式看不到图内节点 |

顺带确认：**nsys 需要管理员**（非提权报 `boost::interprocess: 拒绝访问`），旧版 2024.6.2 的"agent RPC 超时"是沙箱拦命名管道，不是权限。

结论：无法用人眼时间线归因，改用 **CUDA graph 内 A/B**——这也是更直接的证据。

### 7.2 形状探针（`.cache/epi_fuse.cu`）

predictor 一层的前端（input_layernorm + q/k/v + q_norm/k_norm + RoPE + 写 cache），8 MB，
两条路径都**捕获成 CUDA graph 再回放**（否则 CPU 发射开销会污染结论），每次回放前 64 MB L2 冲刷：

| 形态 | 耗时 | 有效带宽 |
|---|---|---|
| 7 个独立节点（手写最优小 kernel） | 0.0412 ms | 189 GB/s |
| 1 个融合节点，256 线程 | 0.0378 ms | 206 GB/s |
| 1 个融合节点，512 线程 | 0.0326 ms | 240 GB/s |
| **1 个融合节点，1024 线程** | **0.0310 ms** | **252 GB/s（1.33×）** |

1024 线程那档已经贴着该尺寸的带宽上限（6.5 节持续上限 245–253 GB/s），**没有进一步空间**。

### 7.3 为什么这个融合不需要 barrier

一个 block 负责一个 head 的 128 行权重；per-head RMSNorm 与 RoPE 只依赖这 128 个数，
全在块内 —— 这与 6.2 里 20 个 kernel + 19 次 grid barrier 的 0.85× 是两回事。

### 7.4 接进模型（`tools/fused_qkv.py`）

patch `Qwen3TTSDecoderLayer` / `Qwen3TTSTalkerDecoderLayer` 的 forward，每层把约 20 个节点换成 1 个：

```
input_layernorm (~5) + q/k/v_proj (3) + q_norm (~5) + k_norm (~5) + RoPE (~6) + transpose/contiguous (~2)
                                                                                    -> 1 个 kernel
```

* `input_layernorm` 在每个 block 里冗余算一遍（H 只有 1024/2048），换来省掉那 5 个节点；
* k/v 仍写独立缓冲、仍交给 `StaticCache.update()` 落盘 —— 不碰 cache 语义，风险最小；
* talker 的 MRoPE 在 kernel 内按 `[24,20,20]` 分段取模态（三路 position 不同时也验证过）。

正确性（`tools/check_fused_qkv.py`，真实权重）：

| | v（纯投影） | q / k（含 norm+rope） |
|---|---|---|
| predictor H=1024 | 逐位一致 (0.0) | rel 5.8e-3 |
| talker H=2048（mrope 三路不同 position） | 逐位一致 (0.0) | rel 3.2e-3~5.1e-3 |

q/k 的 5e-3 来自**融合版把投影保留在 fp32 里做 RMSNorm**（torch 先取整到 bf16），是精度差异不是 bug。

### 7.5 实测（64 steps, chunk 16，同一会话背靠背）

| | baseline | fused | 变化 |
|---|---|---|---|
| predictor | 17.06 ms/step | **14.24** | **1.20×** |
| talker | 18.06 | 17.07 | 1.06× |
| 整段墙钟 | 2.83 s | 2.58 s | 1.10× |
| RTF | 0.553 | **0.505** | 1.10× |

对比第 5 节的"换 GEMV 实现只有 1.02×"：**同一个数量级的内存流量，只减节点不换数学，就拿到 20%**——
证实 7.5 ms 缺口的来源是**节点/小算子的固定开销**，不是 GEMV 实现。

按层归一：predictor 2.82 ms / 75 层 = 37.6 µs/层，talker 0.99 ms / 28 层 = 35.4 µs/层，两条独立路径一致。

### 7.6 下一步

剩余可融（每层还有 ~10 个节点）：

1. `o_proj` + 残差（2 → 1）；
2. `gate_proj`+`up_proj`+`silu`+`mul`（4 → 1，同输入，块内各算一行 gate/up 再做 SiLU×Mul），并把 `post_attention_layernorm` 也冗余进去；
3. `down_proj` + 残差（2 → 1）。

预计再省 ~20 µs/层 ≈ predictor 1.5 ms、talker 0.6 ms。做完后 talker（17.14）会重新成为瓶颈。


---

## 8. 怎么用：普通启动 / CUDA 启动的切换

kernel 是**启动期一次性绑定**的（融合 kernel 必须在模型 warmup 捕获 CUDA graph 之前打补丁），
所以切换 = 重新拉起 TTS 服务，模型要重新加载（约 40 s）。

优先级：命令行 `--kernel` > `config.json` 的 `tts.kernel` > 默认 `torch`。

### 8.0 面板（推荐）

「语音 TTS」页 → 合成引擎 → **推理实现 [普通 | CUDA 融合]**，左边显示当前实现；
顶部状态栏的 TTS pill 也会显示模式。点一下 = 保存配置 + 重启管线，约 40 s 后自动刷新到新状态。

实测：`POST /api/kernel/cuda` → `{"ok":true,"kernel":"cuda","restarted":true}` → 36 s 后
`stage=ready kernel=cuda`，`config.json` 的 `tts.kernel` 落盘为 `cuda`。

```powershell
# 命令行
python main.py --repl --kernel torch   # 普通启动
python main.py --repl --kernel cuda    # CUDA 启动

# 面板接口
curl -X POST http://127.0.0.1:8092/api/kernel/cuda
curl -X POST http://127.0.0.1:8092/api/kernel/normal

# 控制台（管线进程内热切换，注意下面的坑）
/cuda      # 切到融合 kernel
/normal    # 切回普通实现（/torch 同义）
/kernel    # 看当前用的是哪个
```

### 8.0.1 一个坑：管线内热重启 TTS 服务不稳

最初的做法是管线收到 `/kernel cuda` 后自己 stop → start TTS 服务。实测在面板这条路径上，
**新拉起的 tts_server 子进程会卡在解释器启动阶段**：1 个线程、CPU 0、不写 pid 文件、
日志一个字都没有（复现两次）。而最小化的 spawn-after-kill 测试是正常的，
说明是这条路径本身的问题，不是环境。

所以：

* **面板**改成"保存配置 + 重启整条管线"，由**新进程**去拉起 TTS —— 这条路径每次都正常；
* **控制台** `/cuda` `/normal` 仍是热重启，可能卡；现在有 180 s 超时（杀掉并按原模式回退），
  不会再干等 5 分钟，也不会让管线落个没有 TTS 的状态。

实现位置：

| 文件 | 作用 |
|---|---|
| `webui/index.html` `webui/app.js` | 「语音 TTS」页的分段控件 + 状态显示 + 切换后轮询；TTS pill 显示模式 |
| `panel.py` | `POST /api/kernel/{cuda,normal}`：写 `tts.kernel` → 重启管线；`launch_args()` 传 `--kernel` |
| `tts_server.py --kernel` | 在 `_load()` 里、`from_pretrained`/`warmup` 之前 `fused_qkv.patch()`；失败自动回退 `torch`，并在 `/health` 的 `kernel`/`kernel_note` 里如实报告 |
| `main.py` | 启动时把 kernel 传下去；`/cuda` `/normal` `/kernel` 控制行；服务起不来时 180 s 超时 + 按原模式回退 |
| `tools/fused_qkv.py` | 运行期直接加载预编译 `.pyd`（`torch.utils.cpp_extension` 即使只加载缓存也要求 `where cl` 成功，面板环境没有 MSVC） |

### 8.1 真实服务路径的 A/B（chunk 8，3 段音频）

| kernel | 音频合计 | 首块延迟 | 合成合计 | RTF |
|---|---|---|---|---|
| torch | 11.52 s | 638 / 653 / 669 ms | 7.89 s | **0.685** |
| cuda | 12.00 s | 632 / 614 / 608 ms | 7.53 s | **0.628** |

平均 RTF 0.685 → 0.628（**1.09×**），与 7.5 节 chunk 16 的口径一致（0.553 → 0.505）。
首块延迟略降但变化不大 —— 融合吃的是每层固定开销，不在首块路径上。

wav 落在 `.cache/ab_audio/{torch,cuda}/01_greet.wav` 等，可直接对比听。

### 8.2 累计加速比

| 阶段 | ms/step | RTF | 相对 baseline |
|---|---|---|---|
| baseline | 44.2 | 0.553 | 1.00× |
| + QKV epilogue 融合 | 40.4 | 0.505 | 1.094× |
| + o_proj / MLP / down 融合（见第 9 节） | 37.3 | 0.467 | **1.185×** |

---

## 9. 第二阶段：o_proj / MLP / down 也融合（2026-12-11）

每层节点数从 ~11 降到 4：

```
1. fused_qkv        input_layernorm + q/k/v + per-head RMSNorm + RoPE
2. attention        保持 torch（sdpa/eager 自带融合）
3. fused_proj_res   o_proj + 残差                （2 → 1）
4. fused_mlp_gu     post_attention_layernorm + gate/up + SiLU*Mul （6 → 1）
5. fused_proj_res   down + 残差                  （2 → 1）
```

* `post_attention_layernorm` 和第一阶段一样：每个 block 冗余算一遍，换掉那 5 个节点；
* `gate`/`up` 在同一 block 内各算一行，SiLU×Mul 直接落盘，不用中间张量；
* `down` 的残差 epilogue 原地写回（每行只由同一个 warp 读写，无跨行依赖）；
* 三处都对齐了 torch 的 kernel 边界（投影先取整回 bf16 再参与后续），所以是**逐位一致**。

### 9.1 正确性（真实权重，`tools/check_fused_qkv.py`）

| 算子 | predictor (H=1024) | talker (H=2048) |
|---|---|---|
| o_proj + 残差 | 0.0 | 0.0 |
| gate/up + SiLU×Mul | 0.0 | 7.5e-9（fp32 噪声） |
| down + 残差 | 0.0 | 0.0 |
| **整层输出** vs 原实现 | rel 3.3e-3 | rel 3.8e-3 |

整层那 3e-3 全部来自第一阶段 q/k RMSNorm 的 fp32 保留（见 7.4），不是这一阶段引入的。

### 9.2 实测（64 steps, chunk 16，同一会话背靠背）

| | baseline | fused | 变化 |
|---|---|---|---|
| predictor | 17.08 ms/step | **12.55** | **1.36×** |
| talker | 18.08 | **16.02** | 1.13× |
| 整段墙钟 | 2.83 s | **2.39 s** | 1.18× |
| RTF | 0.553 | **0.467** | 1.185× |

比 7.6 节的预估（每层再省 20 µs）好：predictor 实际省 60.4 µs/层、talker 省 73.6 µs/层。

### 9.3 真实服务路径（chunk 8，3 段音频，重新生成）

| kernel | 首块延迟 | 合成 | RTF |
|---|---|---|---|
| torch | 636 / 654 / 637 ms | 7.62 s / 11.04 s 音频 | **0.690** |
| cuda | 577 / 573 / 592 ms | 6.83 s / 11.44 s 音频 | **0.597** |

RTF **1.156×**；首块延迟降了约 60 ms（首块要等 8 步解码，每步省 ~8 ms 正好对上）。
wav 已重新生成到 `.cache/ab_audio/{torch,cuda}/`，电平无削波、两种模式响度分布一致。

### 9.4 还剩什么

| 每层 | 实际耗时 | 纯权重流（245 GB/s） | 差额 |
|---|---|---|---|
| predictor | 167 µs | 122 µs | 45 µs |
| talker | 572 µs | 408 µs | 164 µs |

每层剩余节点 ~7 个（attention 1-3、`StaticCache.update` 2、三个融合 kernel）。
下一步优先级：

1. 把 `StaticCache.update` 的 `index_copy_` 并进 fused_qkv（直接写 cache 的 pos 位），省 2 节点/层；
2. talker 的差额最大，重点看它的 attention（序列更长）和 32-block 的 QKV kernel 在这颗芯片上的带宽；
3. vocoder（`vocab_decode` 5.65 ms/16 步）现在占单步 15%，是下一个数量级的对象。

---

## 10. 第三阶段：解码 attention（挖 talker 的 164 µs，2026-12-11）

### 10.1 先量，别猜

按算子单独计时（`reps=1`，每次回放前 64 MB 冲刷；注意 `reps>1` 会让 16 MB 的 QKV 在
32 MB L2 里重复命中，量出 399 GB/s 这种假数）：

| talker 单层算子 | 耗时 | 带宽 |
|---|---|---|
| fused_qkv（32 block） | 80.0 µs | **195 GB/s** ← 唯一一个喂不满的 |
| proj_res o_proj | 30.7 µs | 254 GB/s |
| mlp_gu gate+up | 175.2 µs | 268 GB/s |
| proj_res down | 78.2 µs | 300 GB/s |
| 四个连跑（96 MB，超 L2） | 317.9 µs | 295 GB/s |

权重合计 ~318–364 µs，而模型里 talker 每层 572 µs —— 还差 200 µs 没解释。

### 10.2 决定性实验：让 attention 多算一遍

改输出会改变 token、模型提前 EOS（第一次试"跳过 attention"只跑了 6 步，数不可信）。
改成**多算一次再丢弃**，输出不变、只多花时间：

```
talker  16.02 ms/step  ->  21.76 ms/step      =>  attention = 5.74 ms/step = 204 µs/层
predictor 12.55        ->  13.47              =>  0.92 ms/step  = 12 µs/层
```

204 µs/层，是静态估算（80 µs）的 2.5 倍。两条原因：

1. `model.py` 的 `max_seq_len` 默认 **2048**：每层都在 2048 个 key 上做 attention，
   而有效 key 只有 `pos+1`（生成早期一百多），**90% 的算力和带宽花在被 mask 的位置上**；
2. transformers 的 `use_gqa_in_sdpa()` 在**有 mask 时返回 False**：每层先 `repeat_kv`
   把 8 个 KV 头复制成 16 个（24 MB 拷贝），再走带 float mask 的 SDPA（fallback 到 math kernel）。

每层流量约 40 MB × 28 层 = 1.1 GB/step，和 5.74 ms 完全对得上（~200 GB/s）。

### 10.3 fused_attn

一个 block 一个 q 头（16 块），256 线程：

1. q 进 smem；
2. warp 轮流处理 key、lane 轮流处理 head_dim，算 `score[j] = q·k[j] * scale`，只到 `pos`（设备端读）；
3. 块内 softmax（只在 `0..pos` 上）；
4. 加权和：256 线程 = 2 组 × 128 维，组间按 key 交替，`part[2][128]` 合并后写回。

GQA 直接按 `head>>1` 寻址，**不复制 kv**。

| | 之前 | 之后 |
|---|---|---|
| 每层 | 204 µs | **~32 µs** |
| 每步（28 层） | 5.74 ms | ~0.9 ms |
| 每层流量 | ~40 MB | ~1.6 MB（随 pos 增长） |

### 10.4 实测（64 steps, chunk 16）

| | baseline | ①②融合 | ③+attention | 累计 |
|---|---|---|---|---|
| predictor | 17.23 | 12.55 | **11.76** | 1.47× |
| talker | 17.91 | 16.02 | **11.23** | 1.59× |
| 每步 | 44.3 | 37.3 | **31.9** | **1.39×** |
| RTF | 0.554 | 0.467 | **0.399** | **1.39×** |

真实服务（chunk 8）：RTF 0.680 → **0.533**（1.28×），首块延迟 636/654/637 → 547/577/558 ms。

正确性：attention rel 5.3e-3，整层输出仍是 3.3e-3/3.8e-3（和 9.1 一致，说明新 kernel 没引入额外误差）。

### 10.5 现在每层的账

| | 每层 | 权重下限（295 GB/s） | 余量 |
|---|---|---|---|
| talker | 401 µs | 342 µs | 59 µs |
| predictor | 157 µs | 107 µs | 50 µs |

talker 基本到顶了。剩下的候选：声码器（5.81 ms/step，占 18%，还没动过）、
predictor 的 QKV kernel（195 GB/s，拆两段可到 ~300）、`StaticCache.update` 并进 fused_qkv。
