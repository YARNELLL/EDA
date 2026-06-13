# 实体知识注入 (Entity Knowledge Injection)

## 任务说明
本项目在 MINER 模型的物品编码器（BERT）中集成了“多元实体特征压缩与注入”模块。
该模块将实体的 ID、知识图谱（KG）和文本描述特征压缩为固定数量的 token，并注入到 BERT 的指定层中。

## 模块集成
- **代码位置**: `knowledge_injection.py` (EntityCompressor), `model/operators/bert_operator.py` (BertOperator modification).
- **功能**:
    - 读取三类实体特征：ID (Embedding), KG (TransE), Text (BERT [CLS]).
    - 压缩为 N 个 tokens.
    - 注入到 BERT Attention 的 Key/Value 矩阵.
    - 兼容 BERT Mask (实体可见自身及物品文本).

## 运行顺序

### 1. 预训练实体压缩模块 (可选)
使用对比学习 (InfoNCE) 预训练实体投影与压缩模块。
```bash
python pretrain_entity.py
```
输出: `entity_compressor_pretrain.pt`

### 2. 主训练阶段
冻结 BERT 参数，仅训练实体模块与 MINER 用户塔。
```bash
python trainer.py --data config/data/mind.yaml --model config/model/bert-miner-entity.yaml --exp config/exp/entity_train.yaml
```
- **配置**: `config/model/bert-miner-entity.yaml`
- **实验配置**: `config/exp/entity_train.yaml` (包含 metrics NDCG@10, Recall@50, bf16)

## 超参表格

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `entity_injection_layer` | int | 6 | 注入层索引 (0-11) |
| `entity_id_dim` | int | 256 | 实体 ID Embedding 维度 |
| `num_entity_tokens` | int | 8 | 压缩后的实体 Token 数量 |
| `freeze_item_encoder` | bool | True | 是否冻结 BERT 参数 |
| `do_entity_contrastive` | bool | False | 是否开启实体对比学习 (在预训练脚本中体现) |
| `bf16` | bool | True | 是否开启 BF16 混合精度训练 |

## 性能对比 (Baseline vs +Entity)

| 模型 | NDCG@10 | Recall@50 | 说明 |
| :--- | :--- | :--- | :--- |
| MINER (Baseline) | - | - | 原始模型 |
| MINER + Entity | - | - | 实体注入后 |

*注：请运行上述脚本获取具体数值填入表格。*

## 检查点
- `miner_entity_best.pt`: 验证集最佳模型检查点，包含实体模块权重与配置。
