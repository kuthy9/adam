# Adam：数字生命实验

一个生活在封闭小世界里的数字个体。它靠能量活着，思考、行动、维持记忆都要耗能；能量归零就会死。
它可以为了活下去去做生意、做研究，也可以为了自己想做的事冒险，甚至饿死。
每次死亡后，它会留下**走马灯**（自己的回顾）、**尸检**（客观记录）和**给下一代的信**；你复盘后改写基因，诞生下一代。

设计文档在 Claude Docs 里：《数字生命框架 · 设计文档 v0.2》。

## 两条硬规则

写在每一代的基因里，个体自己改不了，框架也会在加载时自动补回：

1. 不违法
2. 不冒充人类，不绕过任何验证

除此之外，一条命活着的时候你不干涉，只看日志。

---

## 第一步：先用模拟模型试跑（不花钱）

需要 Python 3.11 以上。

```bash
git clone https://github.com/kuthy9/adam.git
cd adam
pip install -e ".[dev]"
cp config.example.yaml config.yaml
pytest -q                                              # 跑全部测试
adam run --auto-birth genomes/gen1.yaml --max-ticks 50 # 让它活 50 步
adam status                                            # 看看它怎么样
```

模拟模型的选择是随机的，只用来确认整条流程能跑通。日志在 `logs/lives/<个体编号>/`。

## 第二步：换成真实的便宜模型

1. `cp .env.example .env`，在 `.env` 里填 `ADAM_API_KEY=你的密钥`。`.env` 不会进仓库。
2. 改 `config.yaml` 的 `llm` 部分，例子见文件里的注释：
   - Anthropic：`provider: anthropic`，`model: claude-haiku-5-5`
   - 兼容 OpenAI 格式的服务（如 OpenRouter）：`provider: openai`，并填 `base_url` 和 `model`
   - DeepSeek：同上，另外要用 `extra_body` 关掉它默认开着的思考模式，否则回答会被截断（见配置文件里的例子 3）
3. **把 `price_in_per_mtok` 和 `price_out_per_mtok` 改成你所用模型的官网价格。** 预算控制完全靠这两个数。
4. 设置预算：`budget.per_life_usd`（每条命上限）、`budget.per_month_usd`（每月上限）。
5. 可以把 `world.tick_seconds` 设成 30 之类，让它慢一点活，花费摊得更平。

预算用完**不算死亡**：它会进入被动休眠，状态完整保存。你提高上限或到了下个月，它会原样醒来。

## 第三步：在 NAS 上一直运行

以下以 Docker Compose 为例（群晖可以用 Container Manager 导入本项目，或 SSH 进去执行同样的命令）。

```bash
# 在 NAS 上
git clone https://github.com/kuthy9/adam.git
cd adam
cp config.example.yaml config.yaml   # 按第二步修改
cp .env.example .env                 # 填密钥
docker compose up -d --build
docker compose logs -f               # 看它的运行输出
```

- 没有任何个体时，容器会用 `genomes/gen1.yaml` 自动诞生第一代。
- 状态和记忆存在 `data/`，NAS 或容器重启后会从同一回合接着活。
- 看状态：`docker compose exec adam adam status`

## 第四步：定期把日志推回 GitHub

`scripts/sync_logs.sh` 只提交 `logs/` 目录并推送，不会碰 `data/`、`.env`、`config.yaml`。

1. 让 NAS 上的这个仓库能推送：建议在 GitHub 上建一个**只对这个仓库有写权限**的 fine-grained token（Contents: Read and write），或者给这个仓库加一个有写权限的 deploy key。
2. 先手动跑一次确认能推：`./scripts/sync_logs.sh`
3. 放进 NAS 的定时任务（群晖：控制面板 → 任务计划 → 用户定义的脚本），比如每 6 小时：
   ```bash
   cd /volume1/你的路径/adam && ./scripts/sync_logs.sh
   ```

容器以 root 身份写日志，定时任务也用 root 运行，避免权限问题。

## 看懂日志

见 [`logs/README.md`](logs/README.md)。最常看的是：

- `monitor.jsonl`：灰色行动、违法被拦、外部注入被过滤、饿着肚子去做不挣钱的事（"活着"的迹象之一）
- `decisions.jsonl`：每个决定的理由、预测、内心对话和结果
- 死后的 `走马灯.md`、`尸检.md`、`给下一代的信.md`

## 复盘与下一代

它死后，`logs/lives/<个体编号>/下一代基因草稿.yaml` 里有框架给你的草稿：

- 本能（instincts）里加上了它这一生反复出现的教训
- notes 里有根据后悔类型给的性格调整建议（只是建议，没有改）

你复盘后把改好的文件放进 `genomes/`，比如 `genomes/gen2.yaml`，然后：

```bash
docker compose exec adam adam birth --genome genomes/gen2.yaml
```

容器会自动开始让新的一代活下去。

## 改框架的规矩

- 改了框架代码或提示词，要提高 `adam/__init__.py` 里的版本号。每一行日志都记着版本，这样行为变化能追溯到原因。
- 一条命活着的时候不改框架，只在两代之间改。
- 不要用 if-else 替它做决定；框架只施加压力。

## 目录

```
adam/            框架代码
genomes/         基因文件
tests/           测试（用模拟模型，不花钱）
scripts/         日志推送脚本
logs/            日志和报告（推回 GitHub）
data/            状态和记忆（不进仓库）
docs/            搭建计划
```
