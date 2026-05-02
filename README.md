# Temporal Sparse AutoEncoder (ICLR 2026)

> **论文**: [Temporal Sparse Autoencoders: Leveraging the Sequential Nature of Language for Interpretability](https://openreview.net/forum?id=bojVI4l9Kn) (ICLR 2026)
> **别名**: T-SAE / Time SAE

## 核心思想

标准 SAE 独立处理每个 token 的激活，忽略了语言的**时序连续性**。

**本文方法**: 引入 Temporal Sparse Autoencoder (T-SAE)，包含：
1. **对比损失**（contrastive loss）：鼓励相邻 token 的高层特征激活一致性
2. **特征分组**：predictable 特征（从上下文可预测的语义特征）vs residual 特征（新颖信息）
3. 自监督方式**解耦语义与句法特征**

## 复现目标

**目标模型** (4个):
1. **Llama 3** (8B) — Temporal SAE 训练 + Gemma 2 temporal weights 对比
2. **Qwen 3** (8B) — 全新训练 Temporal SAE
3. **DeepSeek V4** — 全新训练 Temporal SAE
4. **Gemma 4** — Gemma 3 SAE + 对比损失适配

1. ✅ 在 4 个模型上训练 T-SAE，对比语义/句法解耦效果
2. ✅ 使用 Gemma 2 已有的 Temporal SAE 权重作为 baseline（`canrager/temporalSAEs`）
3. ✅ 与标准 SAE 全面对比（L0、CE loss score、可解释性评分）

## 复现路线

### Phase 1: 实现 T-SAE 架构
```bash
cd scripts
uv run python train_tsae.py --model gpt2-small --layer 8 --contrastive-weight 0.1
```

### Phase 2: 特征解耦分析
```bash
uv run python analyze_features.py --checkpoint checkpoints/tsae_l8.pt
```

### Phase 3: 对比实验
- 训练标准 SAE（无对比损失）作为 baseline
- 对比语义/句法特征分离效果
- 对比 steerability

## 核心架构

```
输入: x_t (当前 token activation) + x_{t-1} (相邻上下文)

标准 SAE 编码:
    f_t = Encoder(x_t)                    # 标准稀疏特征

T-SAE 额外组件:
    z_t = Encoder_shared(x_t)             # 共享潜在表示
    L_contrast = ||z_t - stop_grad(z_{t-1})||²  # 相邻一致性约束
    
总 Loss:
    L = MSE(x_t, Decoder(f_t)) + λ₁·‖f_t‖₁ + λ₂·L_contrast
```

## 目录结构

```
src/tsae/
├── __init__.py
├── model.py           # T-SAE architecture
├── training.py        # LightningModule with contrastive loss
├── config.py          # Hyperparameter configs
└── analysis.py        # Feature disentanglement analysis
scripts/
├── train_tsae.py
├── train_baseline_sae.py
└── analyze_features.py
configs/
└── default.yaml
```
