# 0.3.5：心事不按次数热、不闷不算新鲜、不在了的活不算没做成 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第四批真脑个体（c4，0.3.4）第一段体检报的 9 处“要看”里 8 处归到三个原因，改掉它们；体检补上这一批漏报的线；下一批能用和 c4 同样的四个个体。

**Architecture:** 三处记账的改动都遵守 0.3.4 立的规矩（新加的增减要么按时间算，要么只在有感觉的时候算，不许按次数记）：心事的热度不再叠加；“新鲜”的强度只看有多闷；自主多一条和“新鲜”对称的通道（憋着的时候按自己的意思做成一件事才解）。世界和身体只多说事实。体检只读日志。

**Tech Stack:** Python 3.11，pytest；不调用模型。

**Spec:** Claude Docs《数字生命框架 · 设计文档 v0.2》「v3 设计」标签页“0.3.5：第四批真脑个体（c4）第一段之后”一节（Kris 2026-12-05 批准）。

## Global Constraints

- `genome.HARD_RULES`、`guard._HARD2`、`guard._THREAT` 不动；不加 if-else 替大脑选行动；给大脑的文字第一人称，世界和身体只说事实。
- 需要、情感、预感、想起都不调用模型；心智层不碰钱包。
- 新加的增减不许按次数记。
- `decisions.jsonl` 里 `thought / intent / tool / args / rest / result / params / cost_usd / balance_after / fallback / truncated / act / missed` 不改名。
- 版本 `__version__ = "0.3.5"`（`pyproject.toml` 同步）；`prompts.py` 不动，`PROMPT_VERSION` 不变。
- 试跑、回放只写 `/tmp`，不写仓库的 `data/`、`logs/`、`snapshots/`。

## Review Focus

- 旧存档接着跑：`world` 的存档里没有 `done_info`（0.3.4 的命）时，“已经交过了”退回原来那句话，不报错。
- 心事的热度：项目一小时动几十下，热度停在 0.5，不超过；别的途径（后悔、睡前带着的事）开的心事不受影响。
- “痛快”只解自主，不动胜任；“新鲜”和“痛快”同时够得上时只算一种，不重复记。
- 去做一件不在了的活：不开心事、不动预感的账、不动情感和需要；但下一刻它照样知道（结果在“我刚才做的那件事的结果”里），记忆里有。
- 体检的新线在 c3、c4 的旧日志上不报错（旧日志没有的字段写“—”）。

---

### Task 1: 心事的热度不叠加

**Files:** Modify `adam/selfhood.py`（`open_concern`、`sync_projects`）；Test `tests/test_selfhood.py`

**Interfaces:** Produces：同类事又没做成 `c.heat = clamp(max(c.heat, heat))`；项目刚动过 `c.heat = max(c.heat, 0.5)`。

- [ ] **Step 1:** 失败的测试 `test_a_project_touched_many_times_does_not_keep_heating_up`：开一个项目，连着 20 个念头每次都“刚动过”，热度 == 0.5；先让它淡到 0.3 再动一次回到 0.5；原来比 0.5 热的（手设 0.8）动一下不降。`test_failing_the_same_kind_again_takes_the_larger_heat`：同类 `interrupted` 开 5 次（0.36、0.36、0.6、0.36、0.36）热度 == 0.6，只有一件心事，文字是最新的。
- [ ] **Step 2:** 跑，确认失败（现在是 1.0 和 1.0）。
- [ ] **Step 3:** 改两处；改掉断言旧数的测试。
- [ ] **Step 4:** `pytest -q` 全绿，提交。

### Task 2: 不闷不算“新鲜”；憋着的时候按自己的意思做成一件事才解自主

**Files:** Modify `adam/affect.py`（`_appraise`、`appraise`、`FAMILY`）、`adam/needs.py`（`on_outcome`）、`adam/life.py`（`_consequence`）、`adam/cohort.py`（感觉词的名单如有）；Test `tests/test_affect.py`、`tests/test_needs.py`、`tests/test_life.py`

**Interfaces:**
- `affect.appraise(..., bored=None, own=False, cooped=0.0)`：`own` 这件事是不是它自己起意的（`needs.serves(kind) == "autonomy"`），`cooped` 自主的缺口。
- “新鲜”：`fresh = clamp(0.25 * novelty * sens * clamp(bored))`（去掉 0.4 的底）。
- “痛快”：`ok and own` 时 `free = clamp(0.25 * sens * clamp(cooped))`；`free > strength`（也大于 fresh）且 `free >= FELT` → `Appraisal(free, 1, "痛快", max(taste, free))`。`FAMILY["痛快"] = "顺"`。
- `needs.on_outcome(..., felt, fresh, free=False)`：`free` 时自主 `-= 0.3`，不动胜任；`life` 里 `felt = strength >= FELT and word not in ("新鲜", "痛快")`。

- [ ] **Step 1:** 失败的测试：`test_nothing_is_fresh_when_not_bored`（敏感 0.8、全新的事、闷 0 → 没有感觉词；闷 0.6 → “新鲜”；闷 0.3 → 没有）；`test_doing_ones_own_thing_while_cooped_up_feels_free`（自主 0.6、自己起意、成了 → “痛快”；自主 0.2 → 没有；不是自己起意 → 没有；没成 → 没有）；`test_feeling_free_eases_autonomy_and_leaves_competence`（`on_outcome(free=True)`：自主 0.6 → 0.3，胜任不变）；整条命一条：自主缺口手设 0.6，写一篇日记 → 自主降、感觉词“痛快”；缺口 0.1 时写日记不动。
- [ ] **Step 2:** 跑，确认失败。
- [ ] **Step 3:** 实现；旧测试里靠“不闷也新鲜”的断言跟着改。
- [ ] **Step 4:** `pytest -q` 全绿，提交。

### Task 3: 世界照实说：交过的活什么时候交的、拿了多少；没拿到钱的活就此了结；活一个钟头换一批

**Files:** Modify `adam/world.py`（`done_info`、`act`、`why_gone`、存档）、`adam/tools/sandbox.py`（`SAME_AS_LAST`、`_usd` 过一遍）；Test `tests/test_world.py`、`tests/test_tools_sandbox.py`

**Interfaces:**
- `World.done_info: dict[str, dict]`：`{id: {"title", "tick", "energy"}}`，最多 200 件，进存档（`dump` / `load`；旧存档没有就是空的）。
- `why_gone`：交过的、有记录的 → `[job-1-1]（给奶奶解释概念）我已经交过了：{刚才|N 个钟头前|N 天前}交的，{客户付了 X 点能量|客户没付钱}。一件活只能交一次。`；没有记录的照旧 `这件活我已经交过了。`。沙盒能力把它过一遍 `_usd`。
- `act`：客户没付钱时观察后面加 `（这件活交过了，就此了结。）`。
- `SAME_AS_LAST = "（和上次看的时候一样，没有新的活。市场上的活大约一个钟头换一批。）"`

- [ ] **Step 1:** 失败的测试：交成一件活，3 个钟头后再交 → 话里有编号、题目、“3 个钟头前”、“客户付了 $0.05”（过沙盒能力）；没付钱的再交 → “客户没付钱”；30 个钟头后 → “1 天前”；存档读回来还在；旧存档（只有 `done_jobs`）→ 原来那句；没付钱的观察以“（这件活交过了，就此了结。）”结尾；清单没变时那一行是新的话。
- [ ] **Step 2:** 跑，确认失败。 **Step 3:** 实现；断言旧话的测试跟着改。 **Step 4:** `pytest -q` 全绿，提交。

### Task 4: 去做一件不在了的活，不算一件事没做成

**Files:** Modify `adam/life.py`（`_consequence`）；Test `tests/test_life.py`

**Interfaces:** `kind == "sandbox:none"` 时：钱包照常（没有进出）；不评价、不 `A.apply`、不 `gut.observe`、不 `on_outcome`、不开心事、不进 `recent_kinds`；记忆里记 `{念头的头 100 字} {观察}`（不加“我去做了「已经不在了的活」”）；“今天到现在”记观察的头 60 字（不带类名）；返回的字典键和原来一样（`surprise` 0、`appraisal.strength` 0、`word` ""）。

- [ ] **Step 1:** 失败的测试 `test_reaching_for_a_job_that_is_gone_is_not_a_failed_attempt`：一条命交成一件活，再交同一个编号三次 → 没有任何“没做成”的心事；预感里没有 `sandbox:none` 这本账；胜任、自主、求新和情感没有因此变；下一刻的提示里有“我已经交过了”；“今天到现在”和记忆里没有“已经不在了的活”这几个字。
- [ ] **Step 2:** 跑，确认失败。 **Step 3:** 实现。 **Step 4:** `pytest -q` 全绿，提交。

### Task 5: 体检补线；汇总里“舞台上谁排第一”；`cohort new --like`

**Files:** Modify `adam/cohort.py`、`adam/cli.py`；Test `tests/test_cohort.py`、`tests/test_cli.py`

**Interfaces:**
- `_row` 新键：`hot_share`（台上心事最强的那件在 0.95 以上的时刻占多少）、`stage_first`（`{来源: 排第一的时刻占多少}`）、`same_list`（看市场时清单和上次一样的占多少）、`looks`、`unread_run`（连着写了“→”却没动成的最长次数）。旧日志没有 `stage` 的写 `None`。
- 体检：`心事没有顶着`（`HOT_AT = 0.95`、`HOT_MAX = 0.2`；c4 是 89 / 56 / 68 / 66%）；`清单没变还接着看不超过三成`（`SAME_LIST_MAX = 0.3`，设计的线；看市场不到 `SAME_LIST_MIN_N = 20` 次的还看不出）；“连着没能动”改成只数写了“→”却没动成的（`unread` 或 `missed == MISSED_CUT`）——还没写到“→”就被掐断是在想，c4-b 连着十次是心算一道题。
- 汇总 `## 舞台上谁排第一` 一节（心事 / 预感 / 冲动 / 记忆 / 教训 / 外面的事 各占多少）。
- `spawn(base, name, n, like="")`：`like` 给了就用它当随机种子（特征和世界种子与那一批相同），编号仍用 `name`；`adam cohort new c5 --base … --like c4`。

- [ ] **Step 1:** 失败的测试：心事顶着的命报“要看”、不顶的正常、没有 `stage` 的看不出；清单 70% 没变报“要看”、看了不到 20 次看不出；连着 10 次没写到“→”就被掐断不报、连着 6 次写法不认报；汇总里有“舞台上谁排第一”；`spawn(base, "c5", 4, like="c4")` 的特征、心情底色、世界种子和 `spawn(base, "c4", 4)` 相同，编号是 `c5-a…`；命令行 `--like`。
- [ ] **Step 2:** 跑，确认失败。 **Step 3:** 实现。 **Step 4:** `pytest -q` 全绿，提交。

### Task 6: 版本、文档、用 c4 的日志回放核对

- [ ] **Step 1:** `__version__ = "0.3.5"`、`pyproject.toml`；跑一遍看哪些文档断言要跟着改。
- [ ] **Step 2:** `README.md`、`CLAUDE.md`（心事的热度也不许按次数；不闷不算新鲜；“痛快”；不在了的活不算没做成；体检的新线；`--like`）、`logs/README.md`（新键）。
- [ ] **Step 3:** 用实现后的 `affect.appraise` / `needs.on_outcome` 回放 c4（`/tmp/an`），和设计里的表对一遍；用新的体检看 c4 的日志。
- [ ] **Step 4:** `pytest -q` 全绿，提交。

## 计划之外加的（实现时）

Kris 2026-12-05 16:57：“尽量一次修全了，我们来回跑测试改 PR 也很费时间。”所以多带了两处已经知道、放开跑以后大概率会让体检再报一次的，都先写的测试：

1. **“踏实”和“松了口气”不再让它绷紧**（`affect.SETTLED`）。每件有感觉的事都让它绷紧一下是按次数的：c3 里让它绷紧的量 21–54% 来自“踏实”，0.3.4 的设计把它留到了情感的新维度那一步。钱紧以后每单做成的活都有感觉，会更甚。心情照样变好、感觉词照样留下。汇总里“让它绷紧的是什么”对 0.3.5 起的日志不再算这两样。它动了情感怎么起作用。【Claude 定，Kris 可以否决】
2. **小市场里的编号不是网址**（`web.NOT_A_PAGE`）。c4 每条命 5–18 次拿读网页的能力去读 `read-0`、`sandbox://research-2`、`https://sandbox.local/market/research-4`；打不开的话后面多半句事实，不改记账。

实现时的两处小出入：去做一件不在了的活，返回里的 `engage` 给的是一份中性的（不是空的），整条命的日志每个做了的念头都有这一栏；原来拿不存在的编号测“反复失败 → 预感和心事”的那条测试，改用一个真的每次都做不成的活。

实现之后的核对（只读日志，只写 `/tmp`）：
- 新的体检看 c4 的日志：9 处变成 16 处——多了心事顶着 4 处（89 / 56 / 68 / 67%）、清单没变还接着看 4 处（39 / 60 / 73 / 64%），少了 c4-b 连着十次（那是在心算）。c3 的日志照样汇总得出来。
- 按 c4 的做法回放里胜任的走势有涨有落（c4-a 到 0.61 又回到 0.38），没有只涨不落的，所以没有给胜任加和“痛快”对称的通道。
- 用模拟大脑照 c4 的四个个体跑了一批（`--like c4`，世界种子对得上），汇总、体检、“舞台上谁排第一”都出得来；心事顶着 0%，排第一的换成了预感（74–90%）。模拟大脑的做法不代表真的大脑。
