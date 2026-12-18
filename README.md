# FoldMind

**FoldMind** 是一个基于 [MiniMind](https://github.com/jingyaogong/minimind) 深度重构的开源实验性语言模型架构：**在时间维折叠深度（Looped Transformer），在计算维卸载固定算法（Load-Execute-Store 神经 CPU 原语库与寄存器），在空间维折叠序列与权重（LZ77 语义压缩 + 共享基矩阵 + `zstd` 深度压缩）**。

> 完全向后兼容原版 MiniMind（所有新特性均通过 `FoldMindConfig` 开关控制，默认关闭时退化为标准 MiniMind）。

---

## 核心创新架构

```text
Input Tokens ──► [LZ77 Token Compressor] ──► <REF(offset, length)> 指针嵌入 (重复序列最高 46x 压缩)
                       │
                       ▼
              [Prelude Layers] ──► (SharedBasisLinear: 跨层共享基矩阵 + 低秩特化)
                       │
                       ▼
        ┌───► [Recurrent Core (共享循环层)] ◄─── 持久化寄存器文件 R[B, S, N_reg, D]
        │       ├─ Attention (GQA + QK-Norm + Gated Attn + Value Residual)
        │       ├─ FFN / Aux-Free MoE + Shared Experts
        │       └─ Load ─► Execute (12 正交 RISC 原语 / NO_OP) ─► Store
        │              │
        └── (未停机) ◄──┴──► [Halting Gate (PonderNet + 熵正则)] ──► (动态 Early-Exit)
                                                                       │
                                                                       ▼
                                                                [Coda Layers]
                                                                       │
                                                                       ▼
                                                       [.zst 深度权重压缩 (15x~19x)]
```

### 1. 时间折叠：自适应深度循环 Transformer（Adaptive-Depth Looped Transformer）
- **Prelude → 共享 Recurrent Core → Coda** 三段式结构，带循环步数编码（`loop_step_embed`）与可学习输入残差注入（`loop_input_gate`）。
- **可微停机门控（`halt_head`）**：训练期使用 PonderNet 期望交叉熵损失 $\sum_t p_t \mathcal{L}_{\text{CE}}(h_t, y)$ + 几何先验 KL + 防塌缩熵正则，端到端学习按 token 难度动态分配循环深度；推理期支持动态 Early-Exit 与 Test-Time Compute 深度外推。

### 2. 算法卸载：Load → Execute → Store 可微神经 CPU（[primitive_bank.py](model/primitive_bank.py)）
- 剔除可由线性层与残差表达的冗余算子，提供 **12 个数学正交 RISC 基础原语**：
  `NO_OP`, `MUL`, `SAFE_DIV`, `FLOOR`, `MOD`, `MAX`, `CMP_GT`, `CMP_EQ`, `SELECT`, `XOR`, `CUMSUM`, `SHIFT`。
- **三段式流水线 + 持久化寄存器文件（Persistent Register File）**：
  1. **LOAD**：从跨循环步持久化的寄存器堆 $R \in \mathbb{R}^{B \times S \times N_{\text{reg}} \times D}$ 读取操作数候选，并与隐状态门控融合；
  2. **EXECUTE**：稀疏路由执行正交原语（高初始 `NO_OP` 偏置 + 零初始化输出投影，纯文本任务默认静默、零副作用）；
  3. **STORE**：将 ALU 计算结果并行门控写回寄存器供下一循环步使用。

### 3. 空间折叠：LZ77 语义输入压缩 + 共享基矩阵去重 + `zstd` 深度权重压缩（[zstd_compression.py](model/zstd_compression.py)）
- **输入端（`LZTokenCompressor` + `LZPointerEmbedding`）**：保留 `zstd` 阶段一（LZ77 重复匹配）而去掉破坏语义的阶段二（FSE/Huffman 熵编码），将重复片段折叠为 `<REF(offset, length)>`，大幅削减 $O(S^2)$ 注意力算力且模型可直接理解压缩流。
- **运行时参数去重（`SharedBasisLinear`）**：跨层共享基矩阵 $W_l = \alpha_l W_{\text{shared}} + B_l A_l$，端到端训练直接减少 30%–69% 运行时参数量。
- **存储/加载端（`save_zstd` / `load_zstd`）**：共享张量指针去重 + ZipNN 风格 BF16 指数/尾数 Byte-Shuffle + 逐通道 INT8 量化 + `zstd -9`。

### 4. 训练与对齐增强
- **优化器 & 调度**（[foldmind_optim.py](trainer/foldmind_optim.py)）：Muon + AdamW 混合优化器（控制/路由头自动隔离回稳健 1× AdamW）+ WSD（Warmup-Stable-Decay）学习率调度。
- **后训练对齐**（[foldmind_align.py](trainer/foldmind_align.py)）：SimPO（无参考模型、长度归一化偏好优化）、DPO-NLL、Dr. GRPO + DAPO Clip-Higher。

---

## RTX 4060 (8GB) 实测结果

### 实验 1：混合难度模算术状态追踪（Easy: $(a+b)\bmod 16$ vs Hard: $((ab+c)\bmod 16 \cdot d + a)\bmod 16$）
| 模型 | 参数量 | Easy 准确率 | Hard 准确率 | 原语调用率 | 寄存器 R/W | Top 激活原语 |
| --- | ---: | ---: | ---: | ---: | :---: | --- |
| `MiniMind-Std-4L` (AdamW) | 0.89M | 11.7% | 11.4% | — | — | — |
| `Looped-1+2x4+1` (AdamW) | 0.89M | 23.5% | 23.9% | — | — | — |
| **`FoldMind-CPU` (Looped+Load-Exec-Store+Muon)** | **1.04M** | **100.0%** | **39.4%** | **27%** (`NO_OP` 73%) | **0.13 / 0.13** | `MUL`, `CMP_EQ` |

### 实验 2：All-in-One 端到端集成（直接理解 LZ77 压缩输入 + SharedBasis + `.zst` 往返加载）
任务：含大量重复片段的序列理解（平均 32.0 tokens 经 LZ77 折叠至 9.0 tokens），直接从压缩流预测结果：

| 模型 | 参数量 | 平均输入长度 | 验证集准确率 | `.zst` 权重体积 | 重新加载准确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `MiniMind-Std-4L` (未压缩输入) | 0.890M | 32.0 tokens | 98.3% | — | — |
| **`FoldMind-AllInOne` (LZ77 + SharedBasis)** | **0.601M** (-32.5%) | **9.0 tokens** (3.56×↓) | **99.5%** | **576.1 KB** (INT8+zstd, 19.6×↓) | **99.5%** (零掉点) |

### 实验 3：重复长输入推理加速 & 30M 模型权重 `zstd` 压缩
- **重复长输入（2502 → 54 tokens，46.3× 压缩）**：GPU 前向耗时 `55.99 ms → 3.48 ms`（**16.08× 加速**）。
- **8 层模型（30.03M，FP32 `127.06 MB`）权重压缩**：
  - `BF16 + Byte-Shuffle + zstd`（无损）：**40.24 MB**（`3.16×`）
  - `Looped-1+2x4+1 + INT8 + zstd`：**14.68 MB**（`8.66×`，加载 43.9 ms）
  - `SharedBasis + INT8 + zstd`：**8.27 MB**（**`15.37×`**，加载 27.7 ms，MSE `2.31e-8`）

---

## 快速开始

```bash
# 1. 使用 uv 创建 Python 3.12 环境并安装依赖
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch transformers datasets numpy einops tqdm

# 2. 运行 Neural-CPU 单元测试与消融实验
.venv/bin/python experiments/exp_neural_cpu.py

# 3. 运行 All-in-One (LZ77 + SharedBasis + zstd) 端到端实验
.venv/bin/python experiments/exp_integrated_foldmind.py

# 4. 运行压缩与推理加速基准测试
.venv/bin/python experiments/exp_zstd_compression.py
```

### 预训练 CLI 示例
```bash
.venv/bin/python trainer/train_pretrain.py \
  --use_looped_transformer 1 --num_prelude_layers 1 --num_loop_layers 2 --num_coda_layers 1 --max_loops 4 \
  --use_primitive_bank 1 --primitive_dim 32 \
  --use_shared_basis 1 --shared_basis_rank 32 \
  --use_gated_attn 1 --use_value_residual 1 --use_resid_lambdas 1 --logit_softcap 30.0 \
  --optimizer muon --lr_schedule wsd \
  --save_zstd 1 --zstd_mode int8_zstd
```

---

## 致谢与协议
本项目基于优秀的开源项目 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 二次开发，原版说明保留于 [README_minimind.md](README_minimind.md)，遵循原仓库 [LICENSE](LICENSE) 开源协议。
