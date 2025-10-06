# causal-kg-notears-gnn

最小可运行骨架：残差熵 + TE 加权先验 + NOTEARS 无环约束 + GNN，并输出因果边以增强 KG（R-GCN/链接预测）。

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate  # Windows 用 .venv\Scripts\activate
pip install -r requirements.txt
python scripts/compute_te.py --input example/example_series.npy --out outputs/te.npy
python scripts/train.py --config configs/config.yaml
```

## 目录

- `src/`：核心实现
  - `models/gnn.py`：掩码化 GNN + TCN 编码
  - `losses/entropy.py`：对角高斯残差熵近似
  - `constraints/notears.py`：NOTEARS 无环约束与增广拉格朗日器
  - `training/loop.py`：训练循环
  - `utils/data.py`：数据加载与滞后构造
  - `utils/te_prior.py`：TE 读取与标准化、对齐正则
- `scripts/compute_te.py`：占位 TE 计算（可替换为真实实现）
- `scripts/train.py`：训练入口
- `configs/config.yaml`：超参
- `example/`：样例数据（随机生成）
- `.github/workflows/ci.yml`：CI 验证（lint + import）

## 与 Codex 的结合

- 在 `scripts/` 预留 `codex_generate.py`（模板），可用代码模型自动生成派生模块或实验脚本（需自行配置 API Key 与模型名）。
- 保护密钥：`.gitignore` 已忽略 `.env`。

## 许可
MIT
