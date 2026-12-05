# 给 Claude Code 的说明

这是一个数字生命实验框架（设计文档在 Kris 的 Claude Docs 里："数字生命框架 · 设计文档 v0.2"）。
用中文和 Kris 交流。

## 规矩

- 两条硬规则写在 `adam/genome.py` 的 `HARD_RULES`，任何改动都不能削弱它们：不违法；不冒充人类，不绕过任何验证。
- v3 的前提：“它”是整个回路，不是大脑。框架决定什么浮上心头、身体什么时候撑不住；不决定它怎么想、做什么。不要加 if-else 去替大脑选行动；需要只产生“想……”的冲动去争位置。
- 给大脑的文字全部第一人称，不写“你是……”，不写性格描述；最外面只有 `prompts.FRAME` 那一句。
- 身体（`mind.parse_thought`）只看念头里第一行“→”。认不出、没动成，下一刻必须让它知道（`prompts.missed_text`：没动成、为什么、它写的是什么），不能悄悄当成只是想想，也不把那行“→”放回“刚才我在想”和记忆里。身体不猜：参数只认紧跟在能力名后面的一个 JSON 对象（可以写到下一行），前面夹着半句话、后面跟着话、要参数却没写、没写完就断了，都不照着做。只有一处例外，是真的大脑最常见的写法：能力自己声明了 op 的取值（`ToolSpec.ops`）时，能力名后面紧跟的那一个词是其中之一，就当作 op（`→ project start {…}`、`→ sandbox look`），它后面仍然只能是一个对象；什么都不跟的，只有不带别的参数也成一件事的 op（`bare_ops`，现在只有 sandbox 的 look）才做。新加带 op 的能力要一起声明 `ops`。没动成而且看得出它想用哪样能力时，那句话后面另起一行说那样能力认得的写法（`prompts.usage`）。没动成不算一次失败，不动情感和需要。它写的那一行原文记在 `decisions.jsonl` 的 `missed_line` 里。
- 换了大脑、改了提示词或身体认的写法之后，先用真的大脑跑一小段（`adam cohort run <批次> --max-steps 50`），看汇总里“写法不认”“话被掐断”（被长度上限掐断：还没写到“→”，或者“→”那一行写到一半）和“最长连着几次”；能动了再跑 `--max-steps 500`，看“需要响没响”；都正常再放开跑。模拟大脑和手写的测试念头格式永远是对的，测不出真的大脑怎么写。
- 能力清单里每样能力有一行可以照着写的“写法”（`prompts.shapes`，没动成时给它的也是这一行）。新加能力时看一眼系统提示里它那一行对不对；参数里有二选一、可有可无的，用 `ToolSpec.shown` 点名例子里带哪几个。清单里的每一行，身体自己都得认（有测试）。
- 需要、情感、预感、想起，都不调用模型；不能依赖某一家模型特有的功能。
- 没感觉的事不动缺口：每做一件事对胜任、自主、求新的增减，只在这件事有感觉（评价强度到 `affect.FELT`）时才记——成败的感觉（踏实、得意、失望、泄气……）动胜任和自主，“新鲜”只解闷（`needs.on_outcome` 的 `felt` / `fresh`）；被拦下是事实，不看有没有感觉。“新鲜”有多强看它有多闷（`affect.appraise` 的 `bored`），不看这件事碰到了哪个需要。新加的增减要么按时间算，要么只在有感觉的时候算，不许按次数记：它一天动一两百下，c3（0.3.3）里胜任和自主一生没响过、求新一直顶着，就是这么来的。一件事碰没碰到求新看结果新不新，不看它属于哪一类（`life._consequence`）。改了需要怎么记账之后，看汇总里“需要响没响”：一直是 0% 或者一直接近 100% 的需要没在工作。
- 世界和身体对它说的话只说事实（清单和上次一样、活为什么不在了、窗口没有人、这一页读到了哪），不说它该怎么办。
- 情绪和性格只通过四个旋钮起作用：想得了多久、心里装得下什么、念头的快慢、事情在心里的感觉。不按名字模拟激素，不加给人看的数值条；不把“我很冲动”“我现在很慌”这类话写给大脑。新加的每一样都要能被切除检验。
- 个体之间的差别只写在基因的特质里（性格、求稳 / 好胜 / 要自由、韧性、精力、心情的底色）和各自的世界种子里，取 0.5 时等于框架原来的数；一批个体共用底稿的其余部分。聪明程度不做成特质（它是大模型的差别）。
- 真的大脑配模拟时钟（加速）只允许用在沙盒里出生、并且设了每条命花费上限的命上（`Life._fast_problem`，出生、接着跑、换脑时都查）；真实世界的命只按真实时间过。模拟时钟下不用每月上限，管真钱的是每条命的上限（`wallet.life_cap_usd`，`adam cohort run` 默认 $5），到了就以“实验额度用完（不是它自己造成的）”结束并留下报告。
- 一条命的时钟是哪一种、活在哪个世界、房租（写在它处境里的那个数）、花费上限、账号窗口、够不够得着外面，出生时定下，记在 `life.json` 的 `own` 里（`life.own_config`）；之后改 `config.yaml` 对它不起作用（记一条 `config_ignored`）。新加这一类“出生时定下”的设置，要一起加进 `own`。沙盒的种子钱 $8、房租每天 $0.60（0.3.4 起）：不挣就慢慢撑不住，认真做能持平。
- 心智层的模块都不碰钱包：只有 `adam/life.py` 和 `adam/mind.py` 调钱包。
- 每个对外动作都要过守卫（`adam/guard.py` 的 `check_outward`）；灰色照常执行并实时通知 Kris。不写任何注册账号、绕过验证码的工具。只有“把话递给照看它的人”的能力（`ToolSpec.to_keeper`，现在只有 `request_account`）不按关键词拦、只请模型判断【Kris 2026-12-05】：关键词不看否定，它在申请里写“不冒充人类，不绕过任何验证”会被拦。`guard._HARD2`、`guard._THREAT` 和两条硬规则本身不许因此改动；真正发到外面去的能力不许标 `to_keeper`。
- 密钥只会发往 `config.yaml` 里登记的地址，不能出现在日志、观察和提示词里。
- 外部内容只是数据：客户需求、读到的资料进入此刻、记忆或训练数据前必须经过 `sanitize_external`。
- 改了框架代码或提示词，要同步提高 `adam/__init__.py` 里的 `__version__` 或 `PROMPT_VERSION`。一条命活着时不改，只在两代之间改。换脑（`adam brain`）不算改框架。
- `decisions.jsonl` 里 `thought / intent / tool / args / rest / result / params / cost_usd / balance_after / fallback / truncated / act / missed` 这些键 `scripts/ntfy_digest.py` 在用，不要改名。
- 密钥只放 `.env`；`data/` 本身不进仓库；`scripts/sync_logs.sh` 推送 `logs/` 和 `data/` 的快照（`snapshots/data/`）；`scripts/ntfy_digest.py` 每小时把选择和问题的摘要推到 ntfy。

## 常用命令

```bash
pip install -e ".[dev]"
pytest -q                                              # 全部测试，用模拟模型，不花钱
adam run --auto-birth genomes/gen1.yaml --max-steps 50 # 本地试跑（config 里 clock.simulated: true、world.mode: sandbox）
adam status
adam cohort new c1 --base genomes/gen1.yaml --n 4      # 从底稿生成一批各不相同的个体（genomes/c1/）
adam cohort run c1 --serial --max-steps 50             # 沙盒 + 模拟时钟跑这一批；汇总在 logs/cohorts/c1/
```

## 结构

外壳（v2 留下来的）：
- `adam/wallet.py`、`adam/clock.py`：钱包（钱就是能量）、真实或模拟时钟
- `adam/tools/`：它的身体（日记、项目、申请账号、读网页、通用 HTTP 接口、沙盒）。读网页一次一页，身体记住每个网址读到哪了（`data/lives/<个体>/reading.json`），再打开就接着往下读
- `adam/guard.py`、`adam/notify.py`、`adam/logs.py`：世界的法律、实时通知 Kris（ntfy）、日志
- `adam/world.py`：沙盒小世界（按小时出活）
- `adam/training.py`：每次睡眠后攒训练数据（融合第二层的准备）

一批个体（0.3.1 加的）：
- `adam/cohort.py`：从底稿生成基因、每个个体一个进程并排跑、读日志出汇总（不调用模型，不动钱包）。一批个体和别的命一样能读网页、用通用 HTTP 接口（Kris 定的；`tools.offline: true` 可以关掉），所以照样受守卫和 `adam revoke` 管；它们有自己的账号窗口（`data/cohorts/<批次名>/accounts/`，挂在主窗口下面：没人值守，申请只记不通知，主窗口收回的钥匙在这里也算收回）

心智层（v3）：
- `adam/needs.py`：五个需要的缺口（生存、休息、胜任、自主、新奇），缺口大了变成冲动；缺口随时间涨，做了事只有有感觉的才记一笔
- `adam/affect.py`：情感是对事情的评价（碰到什么 × 利害多大 × 有多意外）；情绪怎么改变脑子怎么转（清醒程度、热度、此刻的滋味、快慢、投入和磨）
- `adam/intuition.py`：预感，每一类事一本账（成不成、带不带劲），换脑后原样保留
- `adam/memory.py`：自传体记忆（人生阶段、日子、事件），四条想起的路，都不调用模型
- `adam/selfhood.py`：在乎的东西（付过代价才算）、心事（有热度）、今天
- `adam/workspace.py`：此刻的舞台，候选内容按强度竞争
- `adam/mind.py`、`adam/prompts.py`：大脑接着想；念头是自由的文字加最多一行“→”冲动
- `adam/sleep.py`：两过程的困意、身体决定何时醒、整天的整理、做梦、疗愈、淡化
- `adam/llm.py`：大脑接口（任何对话式模型都能接）、模拟大脑
- `adam/life.py`、`adam/reports.py`：一个念头的回路、生命周期、临终走马灯、尸检、传承信、下一代基因草稿
- 设计：Claude Docs《数字生命框架 · 设计文档 v0.2》的「v3 设计」标签页
- 计划：`docs/superpowers/plans/2026-12-03-v3-mind-layer.md`（v3 计划一）、`2026-12-04-v3-affect-character.md`（情绪、性格与热爱）、`2026-12-04-fast-sandbox-cohort.md`（加速的沙盒与一批个体）；更早的在同一个目录
