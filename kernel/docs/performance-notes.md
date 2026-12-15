# RTX 5070 Laptop 8GB：功耗、带宽与 TTS 推理优化笔记

测量日期 2026-12-11｜驱动 616.92｜CUDA 12.8｜torch 2.11.0+cu128
电源档位：当前配置 `Current 74.02 W / Default 80 W / Max 115 W`

所有数字都是本机实测；估算的地方单独标了「估算」。

---

## 0. TL;DR

| 项目 | 结论 |
|---|---|
| 功耗墙 | 当前被 74/80 W 的厂商配置压着，vBIOS 上限 115 W；满载 73–87 W，温度只有 57–68 °C，不是温度墙 |
| 带宽墙 | 真实存在：GEMV 满载 `mem util 98–99%`，337 GB/s（mclk 12 GHz 下约 88% 理论），提功耗也压不出更多带宽 |
| talker | 17.9 ms/帧，2.82 GB → **158 GB/s**（峰值的 47%） |
| predictor | 16.9 ms/帧，2.36 GB → **140 GB/s**（42%） |
| 声码器 | 6.3 ms/帧（compute-bound） |
| 整帧 | ~44 ms / 80 ms 音频 → **RTF 0.55** |
| 融合算子 | **估算 1.25–1.6×，最可能 1.4–1.5×**；天花板 ~25 ms/帧、RTF ~0.31 |
| 放开功耗 | **估算 5–15%**（mem 已饱和的部分几乎无收益） |
| warp-per-row | 投影层快 32–35%，但投影只占整帧 4–5%，端到端 <1% |
| 调 chunk 8→16 | 实测 RTF 0.658 → 0.514（1.28×），声码器 1.03 s → 0.51 s |

---

## 1. 功耗墙

### 1.1 是什么

GPU 有板级功耗上限（TGP / board power limit）。功耗顶到上限后，驱动会降电压/降频（`SW Power Cap`），SM 频率和显存频率一起掉，算力和带宽同时下降。

笔记本上不止一道墙：

- **厂商 TGP 配置**：同一颗 5070 Laptop 可配 50–115 W；
- **Dynamic Boost**：CPU 闲时把预算挪给 GPU，功耗可短暂超过 base limit；
- **温度墙**：85–90 °C 触发 SW/HW Thermal Slowdown；
- **供电**：电池 vs 插电、Windows 电源模式、厂商性能档。

### 1.2 怎么查

```powershell
nvidia-smi -q -d POWER          # Current / Default / Min / Max 限制 + 当前功耗
nvidia-smi -q -d CLOCK          # 当前 SM / 显存时钟
nvidia-smi -q -d PERFORMANCE    # 降频原因（SW Power Cap / Thermal ...）
nvidia-smi -q -d TEMPERATURE

# 滚动采样
nvidia-smi --query-gpu=power.draw,clocks.sm,temperature.gpu,utilization.gpu --format=csv -l 1
nvidia-smi dmon -s pucm -d 1    # 功耗/温度/SM%/mem%/mclk/pclk 一张表
```

`clocks_throttle_reasons.active` 位掩码：

| 位 | 含义 |
|---|---|
| `0x4` | SW Power Cap（功耗墙） |
| `0x8` | HW Slowdown |
| `0x20` | SW Thermal Slowdown |
| `0x40` | HW Thermal Slowdown |
| `0x80` | HW Power Brake |

注意：这张卡**空闲时也报 `0x4`**（Current 74 W < Default 80 W，驱动把它标成限功耗），必须结合 `utilization.gpu` 和 `power.draw` 判断。

`--query-gpu=power.limit` 在这版驱动返回 `N/A`，限制值用 `-q -d POWER` 看；`clocks.memory` 不是合法字段，用 `clocks.mem`。

### 1.3 本机实测

**限制**

```
Current Power Limit : 74.02 W
Default Power Limit : 80.00 W
Max Power Limit     : 115.00 W
Min Power Limit     : 5.00 W
```

**空闲**：`~19–21 W`，SM `0 MHz`，mem `11001 MHz`，`45–52 °C`，util 0%。

**matmul 满载**（8192³ bf16，steady）：

```
SM util  100%
power    63–84 W（首个采样 101 W 是 Dynamic Boost 瞬时值）
SM clock 1852–2332 MHz
mem util 13–29%
temp     63–68 °C
```

**GEMV 满载**（3.09 GB/次）：

```
mem util 98–99%
SM util  100%
power    73–87 W
SM clock 1237–2400 MHz
mem clock 11001 → 12001 MHz
temp     57–61 °C
```

结论：**功耗贴着 74 W 配置上限，但温度离墙很远**；这台机器是「配置/供电档位」限制，不是散热限制。

### 1.4 放开限制的副作用

| 方式 | 风险 |
|---|---|
| 厂商工具切性能模式 + 插电 | 低（官方允许） |
| `nvidia-smi -pl` | 中；笔记本通常不支持 |
| 刷 vBIOS / 改 shunt | 高，可能变砖、失保 |

代价：热量与风扇噪音、续航、CPU/GPU 共享功耗预算（Dynamic Boost 会互相抢）、长期高温对电池不友好。**对已经 mem-bound 的 GEMV 几乎没有收益**（见第 2 节）。

---

## 2. 带宽墙

### 2.1 GEMV 满载实测

```
3.09 GB/call × 3048 次 / 27.95 s = 337 GB/s
mem util 98–99%（内存控制器打满）
mclk 12001 MHz
理论：12001 MHz × 2 × 128 bit / 8 = ~384 GB/s
337 / 384 ≈ 88%
```

**显存控制器已经 99% 忙**，说明这个负载撞的是显存墙；此时加 TGP 主要加在 SM 上，带宽不会同比上涨（mclk 由 vBIOS 档位决定，不是 TGP 给）。

### 2.2 kernel 大小 → 带宽曲线（warp-per-row GEMV）

| 矩阵大小 | 每次耗时 | 有效带宽 |
|---|---|---|
| 4 MB | 0.044 ms | **90 GB/s** |
| 8 MB | 0.055 ms | **142 GB/s** |
| 16 MB | 0.012 ms | 1330 GB/s（L2 命中，假象） |
| 32 MB | 0.028 ms | 1119 GB/s（同上） |
| 50 MB | 0.156 ms | **313 GB/s** |
| 100 MB | 0.306 ms | **319 GB/s** |

16–32 MB 那两行是循环复用同一块数据、命中 L2 的结果，真实推理里权重只读一次、157 MB 远大于 L2，要按 DRAM 那两行估。

**核心结论：4–8 MB 的小 kernel 只有 90–142 GB/s，50 MB 以上才能到 315–320 GB/s。** 模型里每层被切成 2–25 MB 的小 GEMV，正是卡在曲线左边。

---

## 3. TTS 各阶段 profile（chunk 16，64 步）

| 阶段 | 每帧 | 数据量 | 有效带宽 |
|---|---|---|---|
| talker（28 层，1 步/帧） | 17.93 ms | 2.82 GB | 158 GB/s |
| predictor（15 步 × 5 层） | 16.93 ms | 2.36 GB | 140 GB/s |
| 声码器（摊到每帧） | 6.27 ms | — | — |
| sampling | 0.4 ms | — | — |
| codec_head | 0.04 ms | — | — |
| 其余（同步/拷贝/Python） | 2.6 ms | — | — |
| **合计** | **~44 ms/帧** | | **RTF 0.55** |

（12.5 帧/秒 → 每帧 80 ms 音频；44/80 ≈ 0.55。）

投影层（`small_to_mtp`，4 MB/次）：

| 版本 | 每次 | 有效带宽 |
|---|---|---|
| block-per-row m1 | 0.060 ms | 69 GB/s |
| warp-per-row m1 | 0.041 ms | 103 GB/s |
| block-per-row m2 | 0.078 ms | 54 GB/s |
| warp-per-row m2 | 0.051 ms | 82 GB/s |

投影只占 predictor 的 4–5%，不是瓶颈。

### chunk 8 vs 16（实测）

| chunk | RTF | 声码器总计 | talker ms/step |
|---|---|---|---|
| 8 | 0.658 | 1.03 s | 37.2 |
| 16 | 0.514 | 0.51 s | 36.9 |

chunk 翻倍 ≈ 1.28× 端到端，代价是首块延迟变长。

---

## 4. 各种优化手段的收益

### 4.1 warp-per-row（实测，仅投影层）

| 版本 | 每次 | 提升 |
|---|---|---|
| block-per-row m1 | 0.060 ms | — |
| warp-per-row m1 | 0.041 ms | **+32%** |
| block-per-row m2 | 0.078 ms | — |
| warp-per-row m2 | 0.051 ms | **+35%** |

原因：block-per-row 每行只有 2048 个 MAC，却要 `__syncthreads` + 两级归约；warp-per-row 每 warp 一行、只在 warp 内 shuffle，无 shared/无 sync。

### 4.2 融合算子（估算）

把每层 7 个小 GEMV 融成 3–4 个（QKV 合一 16.8 MB、gate+up 合一 25 MB、down 25 MB、o 8.4 MB），让单次读取量上移：

| 融合后有效带宽 | talker | predictor | 整帧 | RTF | 端到端 |
|---|---|---|---|---|---|
| 200 GB/s | 14.1 ms | 11.8 ms | ~35 ms | 0.44 | 1.25× |
| 250 GB/s | 11.3 ms | 9.4 ms | ~30 ms | 0.38 | 1.45× |
| 300 GB/s | 9.4 ms | 7.9 ms | ~27 ms | 0.33 | 1.6× |

- **最可能 1.4–1.5×**，talker/predictor 各快 35–45%；声码器不变。
- **天花板**：2.82/0.337 = 8.4 ms（talker）、2.36/0.337 = 7.0 ms（predictor）+ 声码器 6.3 + 其余 ~3 ms ≈ **25 ms/帧、RTF 0.31**。
- 收益来源是「把 4–8 MB 的小 kernel 变成 16–25 MB 的大块」，不是减少激活流量（每步激活只有几 KB）。
- 跨 15 步融合不可行（第 i 步依赖第 i−1 步的 token）。

### 4.3 放开功耗（估算，未实测）

- 对**已经 mem util 99%** 的 GEMV：几乎无收益；
- 对 talker/predictor（140–158 GB/s，没打满显存）：SM 频率上去能减少一点每步延迟，**估计 5–15%**；
- 对投影层（latency-bound）：几乎为零；
- 代价：热量、噪音、续航、稳定性余量。

### 4.4 其他

| 手段 | 状态 | 预期 |
|---|---|---|
| chunk 8→16 | 实测 | 1.28×（RTF 0.658→0.514） |
| 融合 lm_head + sampling | 未做 | 省一次 logits 往返 + sync，收益 <2% |
| RMSNorm/RoPE/SwiGLU 融进 GEMV epilogue | 未做 | 主要是降延迟，5–10% |
| 量化权重（int8/fp8） | 未测 | 权重流量减半，mem-bound 部分理论 1.5–2×，但精度需验证 |
| 声码器与生成流水线重叠 | 未做 | 省 6.3 ms 里的一部分（当前串行） |

---

## 5. 优先级建议

1. **融合 QKV / gate+up**（收益最大、改动可控）：预期整帧 1.3–1.4×；
2. 再把 norm/rope/attention 融进 layer kernel：再拿 5–10%；
3. chunk 8→16（实测 1.28×，最简单）；
4. 声码器与生成重叠；
5. 功耗/散热最后考虑（热量换来的通常 <15%）；
6. 量化放在最后（要重新验证音质）。

---

## 6. 复现方法

| 用途 | 脚本 |
|---|---|
| 阶段级 profile（CUDA event） | `tools/profile_tts.py`（已入库） |
| GEMV 满载带宽 + 功耗采样 | `.cache/gemv_load.py` + `nvidia-smi dmon -s pucm -d 1` |
| kernel 大小-带宽曲线 | `.cache/size_curve.cu` |
| 投影层 block vs warp 对比 | `.cache/bench_all.cu` + `.cache/alt_kernels.cu` |
| 投影层数值对拍 | `.cache/test_run.cu`（CPU double 参考） |

`.cache/` 下的脚本是临时验证用的，没入库；要长期用可以移到 `_CUDA/` 或 `tools/`。

---

## 7. 已知坑

1. **首次 cuBLAS 调用要 13.4 s**（sm_120 首次初始化/JIT），之后 16.5 ms。所有性能/功耗测量必须先 warmup，否则会看到「GPU 0%、20 W」的假象。
2. **L2 假象**：16–32 MB 的 kernel 反复读同一块会命中 L2，带宽虚高到 1000+ GB/s；真实推理权重只读一次，按 DRAM 曲线估。
3. **空闲也报 `SW Power Cap`**：Current 74 W < Default 80 W 的驱动行为，别只看掩码。
4. `--query-gpu=power.limit` 返回 N/A；`clocks.memory` 字段名错误，应使用 `clocks.mem`。
5. **中文注释 + 无 BOM**：MSVC 按 GBK 解码会吞行尾，`nvcc` 要加 `-Xcompiler /utf-8` 或给 `.cu` 存 UTF-8 BOM。
6. 8 GB 显存下，VTS/浏览器会占用 1–2 GB，TTS 峰值 4.3 GB；显存紧张时 RTF 会明显变差，这和功耗/带宽是两回事。

---

## 8. 一句话总结

**带宽墙（337 GB/s）是硬墙，功耗墙（74/80 W）是配置墙；当前 talker/predictor 只跑到 140–158 GB/s，差距来自「每层被切成小 kernel + 串行依赖」，不是 DRAM 不够快。融合算子预期 1.3–1.5×，chunk 翻倍实测 1.28×，放开功耗最多 5–15%，优先级最低。**
