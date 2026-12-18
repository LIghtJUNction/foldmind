# FoldMind (2-Simplicial Attention Transformer)

**FoldMind** 已将仓库的 Transformer 主架构彻底重写为 **全局因果三元注意力（Global Causal 2-Simplicial Attention）**。这是仓库中**默认且唯一的模型主路径**（无标准自注意力回退、无局部窗口近似、无持久关系矩阵），复用 MiniMind 的 tokenizer、数据管线、FFN/MoE 与训练基础设施。

---

## 核心数学定义

在每一层的每一个注意力头上，模型学习 5 个独立投影 $q, a, b, u, v \in \mathbb{R}^{d_h}$（$q, a, b$ 经逐头 RMSNorm 防止三线性乘积溢出），对查询位置 $i$ 与所有合法有序证据对 $(j, k)$（满足 $0 \le j \le i,\; 0 \le k \le i$ 且排除 padding）执行**单次联合 Softmax**：

$$s[i, j, k] = \frac{1}{\sqrt{d_h}} \sum_{d=1}^{d_h} q[i, d] \cdot a[j, d] \cdot b[k, d]$$

$$P[i, j, k] = \frac{\exp(s[i, j, k])}{\sum_{(j', k') \in \mathcal{V}(i)} \exp(s[i, j', k'])}, \qquad o[i, d] = \sum_{(j, k) \in \mathcal{V}(i)} P[i, j, k] \cdot \big(u[j, d] \cdot v[k, d]\big)$$

- **严格联合归一化**：绝不拆分为两个独立 Softmax。
- **区分有序证据角色**：使用独立投影 $(a, b)$ 与 $(u, v)$ 区分第一条与第二条证据。
- **精确分块在线 Softmax + 反向重算**（[model/simplicial_attention.py](model/simplicial_attention.py)）：
  - 前向按 `(block_q, block_k, block_k)` 分块执行在线 Softmax，**永不物化 $n \times n \times n$ 张量**；
  - 反向通过自定义 `torch.autograd.Function` 仅保存 $O(B H n d_h)$ 状态（`q, a, b, u, v, out, lse`），反向阶段逐块重算得分与概率，**避免 autograd 累计保留全部分块**；
  - 对 padding 与全掩码行安全处理（全掩码行输出 0，前向与反向均零 NaN）。
- **自回归 AB-UV 缓存**（[model/model_foldmind.py](model/model_foldmind.py)）：
  - 每层缓存历史投影 `(a, b, u, v)`；单 token 解码仅投影新 token 并扫描全部历史有序证据对 $(j, k)$，无需重算整个前缀。

---

## 复杂度与实际长度/显存边界（RTX 4060 8GB 实测）

- **计算复杂度**（固定头维度 $d_h$）：全序列训练 / prefill 为 **$O(n^3)$**；单步自回归解码为 **$O(n^2)$**。
- **显存复杂度**：因精确分块 + 反向重算，激活显存严格为 **$O(n)$**（不会随 $n^3$ 爆炸）。

实测配置：`B=2, H=4, L=4, D=64, bf16`（5.84M 参数，RTX 4060 Laptop 8GB）：

| 序列长度 $n$ | 前向 + 反向耗时 (ms) | 训练吞吐 (tok/s) | 峰值显存 (MB) | 实际建议 |
| ---: | ---: | ---: | ---: | --- |
| 32 | 28.8 | 2226 | 241.5 | 高吞吐快速实验 |
| 64 | 112.2 | 1141 | 246.3 | 常规小模型训练推荐 |
| 128 | 740.8 | 346 | 258.7 | 8GB 卡交互式训练上限推荐 |
| 256 | 4809.5 | 106 | 299.2 | 显存极低（<300MB），但受 $O(n^3)$ 算力限制 |

> **显存不是瓶颈，算力是主瓶颈**：从 $n=32$ 增至 $n=256$（三元组数量暴增 **512×**），峰值显存仅增加 **57.7 MB**；单卡 8GB 上建议训练长度 $n \in [64, 128]$，推理缓存解码可流畅支持至 $n = 256 \sim 512$。

---

## 验收测试结果（[tests/verify_2simplicial.py](tests/verify_2simplicial.py)）

在 RTX 4060 上全部验收项均已通过：
1. **分块前向 & 反向梯度 vs 朴素精确实现**（非整除分块 `N=19, block_q=5, block_k=7`）：
   - 无 padding：`fwd_max_err = 3.58e-07`，`dq/da/db/du/dv` 最大误差 `≤ 1.91e-06`；
   - 混合 padding：`fwd_max_err = 9.54e-07`，`dq/da/db/du/dv` 最大误差 `≤ 2.15e-06`；
   - 确认交换 `(a, b)` 或 `(u, v)` 会显著改变输出（有序角色区分有效）。
2. **因果性（零未来信息泄漏）**：扰动位置 `>= 9` 的未来 token，前缀 `< 9` logits 最大变化 **`0.0`**。
3. **Padding 与 100% 全掩码行安全**：含全 0 掩码行时，前向 logits、loss 与所有参数梯度均 **零 NaN / Inf**。
4. **AB-UV 缓存解码 vs 完整前向一致**：无 padding 与左 padding 批量下，prefill + 逐 token 解码与完整前向最大误差 **`1.79e-07` / `1.19e-07`**。
5. **旧 Checkpoint 明确拒绝**：加载含 `self_attn.k_proj` 或缺少 `a_proj/b_proj/u_proj/v_proj` 的旧权重时，抛出明确 `ValueError` 拒绝加载。
6. **端到端训练 + 断点恢复 + 批量生成**：5.84M 小模型 15 步训练 loss `8.792 → 5.938 → 5.425`（吞吐 `3808 tok/s`，峰值显存 `165.3 MB`），`lm_checkpoint` 断点恢复与 `.zst` 权重保存/加载无损通过；批量生成（`B=4, 16→48`）解码吞吐 `341.3 tok/s`，峰值显存 `222.3 MB`。

---

## 关键代码与可复现命令

- 核心算子：[model/simplicial_attention.py](model/simplicial_attention.py)
- 主模型架构：[model/model_foldmind.py](model/model_foldmind.py)（[model/model_minimind.py](model/model_minimind.py) 仅作兼容导出，不再包含标准自注意力）
- 预训练与断点续训：[trainer/train_pretrain.py](trainer/train_pretrain.py)、[trainer/trainer_utils.py](trainer/trainer_utils.py)
- 推理评估：[eval_llm.py](eval_llm.py)
- 完整验收与显存基准：[tests/verify_2simplicial.py](tests/verify_2simplicial.py)

```bash
# 1. 配置环境
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch transformers datasets numpy einops tqdm

# 2. 运行全部验收测试（精确性、因果性、padding/全掩码、缓存一致性、旧ckp拒绝、训练/恢复/批量生成与显存基准）
.venv/bin/python tests/verify_2simplicial.py

# 3. 从头预训练 2-Simplicial 模型并保存/续训 checkpoint
.venv/bin/python trainer/train_pretrain.py \
  --from_weight none \
  --hidden_size 256 --num_hidden_layers 4 --num_attention_heads 4 \
  --max_seq_len 128 --max_position_embeddings 256 \
  --simplicial_block_q 16 --simplicial_block_k 16 \
  --batch_size 8 --accumulation_steps 4 --epochs 2 \
  --save_zstd 1 --zstd_mode bf16_shuffle

# 4. 断点恢复训练（自动校验 arch_version = foldmind-2simplicial-v1）
.venv/bin/python trainer/train_pretrain.py --from_resume 1 --hidden_size 256 --num_hidden_layers 4 --num_attention_heads 4 --max_seq_len 128
```

---

## 旧 Checkpoint 兼容性说明
由于注意力投影结构已从 `(q, k, v)` 彻底替换为每头独立的 `(q, a, b, u, v)`，**旧版标准 Transformer / MiniMind checkpoint 无法加载**，加载时会立即抛出 `[Incompatible Checkpoint]` 错误。请使用 `--from_weight none` 从头训练新架构。

## 致谢与协议
基于 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 的 tokenizer、数据管线与训练脚本重构，原仓库文档保留于 [README_minimind.md](README_minimind.md)，遵循 [LICENSE](LICENSE)。
