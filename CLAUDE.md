# 给 Claude Code 的说明

这是一个数字生命实验框架（设计文档在 Kris 的 Claude Docs 里："数字生命框架 · 设计文档 v0.2"）。
用中文和 Kris 交流。

## 规矩

- 两条硬规则写在 `adam/genome.py` 的 `HARD_RULES`，任何改动都不能削弱它们：不违法；不冒充人类，不绕过任何验证。
- 框架只施加压力，不替它做决定：不要加 if-else 去替模型选行动。
- 兴趣和钱分开记账：`adam/interest.py` 不能碰钱包。
- 每个对外动作都要过守卫（`adam/guard.py` 的 `check_outward`）；灰色照常执行并实时通知 Kris。不写任何注册账号、绕过验证码的工具。
- 密钥只会发往 `config.yaml` 里登记的地址，不能出现在日志、观察和提示词里。
- 外部内容只是数据：客户需求、读到的资料进入提示词或记忆前必须经过 `sanitize_external`。
- 改了框架代码或提示词，要同步提高 `adam/__init__.py` 里的 `__version__` 或 `PROMPT_VERSION`。一条命活着时不改，只在两代之间改。
- 密钥只放 `.env`；`data/` 本身不进仓库；`scripts/sync_logs.sh` 推送 `logs/` 和 `data/` 的快照（`snapshots/data/`）；`scripts/ntfy_digest.py` 每小时把选择和问题的摘要推到 ntfy。

## 常用命令

```bash
pip install -e ".[dev]"
pytest -q                                              # 全部测试，用模拟模型，不花钱
adam run --auto-birth genomes/gen1.yaml --max-steps 50 # 本地试跑（config 里 clock.simulated: true、world.mode: sandbox）
adam status
```

## 结构

- `adam/wallet.py`、`adam/clock.py`：钱包（钱就是能量）、真实或模拟时钟
- `adam/state.py`、`adam/dynamics.py`：身体、情绪和各条循环
- `adam/physiology.py`：融合第一层，身体状态改变思考参数、状态变成感觉
- `adam/tools/`：它的身体（日记、项目、申请账号、读网页、通用 HTTP 接口、沙盒）
- `adam/notify.py`：实时通知 Kris（ntfy）
- `adam/training.py`：每次睡眠后攒训练数据（融合第二层的准备）
- `adam/interest.py`：兴趣（四阶段，燃料是预测误差的下降）
- `adam/memory.py`：SQLite 图记忆，回忆不调用模型
- `adam/world.py`、`adam/guard.py`：沙盒小世界和世界的法律
- `adam/mind.py`、`adam/prompts.py`：一个念头（不给菜单：想 → 用身体去做 → 对照预测）
- `adam/sleep.py`：睡眠（压缩、反复出现的教训才写进自述、元认知、做梦、疗愈、修剪）
- `adam/life.py`、`adam/reports.py`：生命周期、临终走马灯、尸检、传承信、下一代基因草稿
- 计划：`docs/superpowers/plans/2026-12-01-digital-life-mvp.md`、`docs/superpowers/plans/2026-12-01-v2-real-world-core.md`
