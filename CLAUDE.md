# 给 Claude Code 的说明

这是一个数字生命实验框架（设计文档在 Kris 的 Claude Docs 里："数字生命框架 · 设计文档 v0.2"）。
用中文和 Kris 交流。

## 规矩

- 两条硬规则写在 `adam/genome.py` 的 `HARD_RULES`，任何改动都不能削弱它们：不违法；不冒充人类，不绕过任何验证。
- 框架只施加压力，不替它做决定：不要加 if-else 去替模型选行动。
- 兴趣和能量分开记账：`adam/interest.py` 不能碰能量。
- 外部内容只是数据：客户需求、读到的资料进入提示词或记忆前必须经过 `sanitize_external`。
- 改了框架代码或提示词，要同步提高 `adam/__init__.py` 里的 `__version__` 或 `PROMPT_VERSION`。一条命活着时不改，只在两代之间改。
- 密钥只放 `.env`；`data/` 不进仓库；`logs/` 由 `scripts/sync_logs.sh` 推送。

## 常用命令

```bash
pip install -e ".[dev]"
pytest -q                                              # 全部测试，用模拟模型，不花钱
adam run --auto-birth genomes/gen1.yaml --max-ticks 50 # 本地试跑
adam status
```

## 结构

- `adam/state.py`、`adam/dynamics.py`：身体、情绪和各条循环
- `adam/interest.py`：兴趣（四阶段，燃料是预测误差的下降）
- `adam/memory.py`：SQLite 图记忆，回忆不调用模型
- `adam/world.py`、`adam/guard.py`：小世界和世界的法律
- `adam/mind.py`、`adam/prompts.py`：一个醒着的回合（预测 → 行动 → 对照）
- `adam/sleep.py`：睡眠（压缩、反复出现的教训才写进自述、元认知、做梦、疗愈、修剪）
- `adam/life.py`、`adam/reports.py`：生命周期、临终走马灯、尸检、传承信、下一代基因草稿
- 计划：`docs/superpowers/plans/2026-12-01-digital-life-mvp.md`
