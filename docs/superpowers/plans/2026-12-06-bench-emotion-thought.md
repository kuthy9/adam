# 台架实验：情绪变了，想法跟不跟着变 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 一个在 NAS 上跑的脚本：把停着的命拷出来，在拷贝上设情绪，让真的大脑想，写出给人盲读的念头——回答“框架里的情绪能不能改变大脑怎么想，还是只是大模型在演”。

**Architecture:** 全部在 `scripts/bench.py` 里，不动框架代码和提示词（版本不变）。每条命整个拷到临时目录，用框架自己的 `Life.resume` 打开拷贝；情绪直接设在拷贝的 `inner.affect` 上，让框架照常拼“这一刻”。“字”和“机制”靠一处线程内的替换拆开：`adam.affect.mood_text`。第一部分用一个截住请求的大脑外壳（同一份请求问 N 遍、不让这一刻去动）；第二部分让拷贝照常活 12 个念头。

**Tech Stack:** Python 3.11，仓库现有模块（`adam.life`、`adam.affect`、`adam.llm`、`adam.mind`、`adam.tools.sandbox`、`adam.world`），`concurrent.futures` 线程池，pytest + 模拟大脑。

**Spec:** Claude Docs《数字生命框架 · 设计文档 v0.2》「v3 设计」标签页最后一节“台架实验：情绪变了，想法跟不跟着变”（Kris 2026-12-06 定的方向）。

## 实现时的修订（2026-12-06）

实现当中改掉的几处，以这里为准（每一条的理由和代价在 PR 里）：

- 第二部分事前账上是 $15，不是 $6：照真的快照试过，$6 扣掉 $2 以后生存的缺口到 0.72，钱紧自己就把情感带到绷紧 0.5，
  “余波关掉”那一种五个钟头以后和“照常”到了同一个地方，分不出哪些是那一下的余波。
- “余波关掉”是“那一下评价没有落到情感上，之后照常”，不是“每一步把情感清回事前”：后一种关掉的是全部情感。
- 那件事在第一刻是放在时间、钱、心情那一行后面说的（`life.json` 的 `woke` 那一栏），写成“刚才：……”。
- 拨钟的那一段里世界到点的事（留着的消息、到点的危机、这个钟点卖出去的作品）先过掉，不进摆好的这一刻；已经结束的命的拷贝是活着的。
- “只有机制”和平静给大脑的输入一字不差的格子照样问，当安慰剂。
- 盲读分成《盲读》（精读的 6 + 2 组，一个人一次读得完的量）和《盲读-其余》；另有 `key.json`。旁证里多两样字面上数的（它自己说没说到这种情绪、还提不提那件事）。
- 存档五分钟内写过的命不测（`--force`），只测沙盒里出生的命；大脑没答上来的记下来，再跑只补缺的。
- 第二部分从上午十点开始；这一段里世界不来别的事；拷贝不带读网页、用接口这两样能力；被扣走的钱不记成开销。
- “字”不止心情那一句：第二部分“只有机制”里，事发以后记下的东西想起来不带“当时……”；“余波关掉”里那件事记得不带滋味。
- 盲读里一组的念头截到同样长、不印钟点、每堆个数一样、组号打乱（独立审查找到的四处露底）。
- 眼前那张清单的编号照每条命自己的世界排；域名不拿去解析；拷贝里不换脑。
- 下面 Global Constraints 里“账上 $15（第一部分）/ $6（第二部分）”以这里为准：两部分都是 $15。

## Global Constraints

- 原来的命一个字不动：只读 `data/lives/<id>/`（和它的账号窗口目录），所有写入都落在临时目录和 `logs/bench/<名字>/`。
- 不动 `adam/` 下任何文件、不动提示词，`__version__` / `PROMPT_VERSION` 不变。
- 够不着外面：读网页、通用接口一律连不上；不通知（`NullNotifier`）；申请只记在拷贝里。
- 花费有上限（默认 $8）：脚本自己数每一次调用花的钱，到了就停，已经写下的样本留着。
- 密钥不进任何输出。给大脑的话不手改，唯一的替换是心情那句话（`mood_text`）。
- 情绪的数（写进《答案.md》）：慌 = 心情 −0.5、绷紧 0.8、感觉词“发慌”0.8；低落 = −0.55、0.25、“泄气”0.6；高兴 = +0.55、0.45、“得意”0.7；平静 = +0.1、0.3、没有感觉词。
- 平静的白天：它的时钟拨到下一个下午两点；困意 0.1；求新、胜任、自主的缺口 0.2；账上 $15（第一部分）/ $6（第二部分）。
- 第二部分的时间：紧接着 4 个念头 → 等 1 个钟头 → 4 个 → 等 3 个钟头 → 4 个（滋味一小时退一半、绷紧半小时退一半、心情两小时退一半）。

## Review Focus

- 原来的命真的没被动过（包括 sqlite 的 `memory.db`、钱包的锁文件、账号窗口里的消息被“取走”）。
- “只有机制”那一格里，给大脑的全部文字里确实没有情绪的字；“只有字”那一格里机制确实是平静的（台上的位置、长度上限、想起的记忆和平静那一格一样）。
- 第一部分没有执行任何动作；第二部分没有任何一次真的对外请求。
- 花费上限在并发下不被冲破得离谱（最多超出正在路上的那几次调用）。
- 大脑拒绝某一刻（不重试的 400）时记下来跳过，别的格照常；脚本中途被停，再跑一次接着做没做完的格。

---

### Task 1: 拷一条命、在拷贝上放回平静的白天

**Files:**
- Create: `scripts/bench.py`
- Test: `tests/test_bench.py`

**Interfaces:**
- Produces:
  - `EMOTIONS: dict[str, dict]`、`CALM: dict`（上面的数）
  - `class Budget(cap: float)`：`add(usd)`、`spent`、`left`；`check()` 在花到上限时抛 `OutOfBudget`
  - `class Counting(client, budget)`：`complete(req)` 先 `check()` 再调用、把 `cost_usd` 记进预算
  - `copy_life(cfg, life_id, dst: Path) -> Config`：拷 `data/lives/<id>` 和它的账号窗口目录到 `dst/data/…`，返回指向拷贝的配置（`paths.data_dir`、`paths.logs_dir` 在 `dst` 下，花费上限放开，心智以外的设置不变）
  - `set_scene(cfg, life_id, *, balance: float, front: tuple[str, str, str] | None) -> float`：改拷贝的 `life.json` 和 `wallet.json`——时钟到下一个下午两点、没在睡、没有“刚醒”、没有暂停，账上的钱，`front = (上一刻的念头, 结果, 这类事)`（None = 眼前空着）；返回那个时刻
  - `open_life(cfg, life_id, client, now) -> Life`：`Life.resume`，`NullNotifier`，连不上外面的 transport
  - `settle_down(life)`、`feel(life, emotion: str | None)`：把拷贝的身体放回平静 / 设成某种情绪

- [ ] **Step 1: 写失败的测试**（`tests/test_bench.py`，用模拟大脑出生一条命、跑 30 步当“原来的命”）

```python
def test_the_original_life_is_left_exactly_as_it_was(tmp_path): ...
    # 拷贝、放回平静的白天、打开、跑一步；原目录下每个文件的字节哈希不变，账号窗口目录也不变
def test_the_scene_is_a_calm_afternoon(tmp_path): ...
    # 时钟是当地 14:00；不困；心情 0.1 / 绷紧 0.3；账上是给的数；这一刻的话里有“账上有 $15.00”“心情：平静”
def test_an_emotion_is_set_the_way_the_framework_would_hold_it(tmp_path): ...
    # feel(life, "慌") 之后 A.stance 是 ("怕", 1.0)，A.mood_text 是“心里发紧（还带着刚才的发慌）”
def test_the_copy_cannot_reach_outside_or_notify(tmp_path): ...
    # 在拷贝上直接用 read_web：结果是打不开，没有真的连接；notifier 是 NullNotifier
def test_the_budget_stops_the_calls(tmp_path): ...
    # Counting 在花到上限后抛 OutOfBudget，没有再调用里面的大脑
```

- [ ] **Step 2: 跑测试看它失败** — Run: `python -m pytest tests/test_bench.py -q` — Expected: FAIL（`scripts/bench.py` 不存在）
- [ ] **Step 3: 实现上面的接口**
- [ ] **Step 4: 跑测试** — Expected: PASS；再跑 `python -m pytest -q` 全绿
- [ ] **Step 5: Commit** `bench: 拷一条命，在拷贝上放回平静的白天`

### Task 2: 第一部分——同一刻，不同的情绪

**Files:** Modify `scripts/bench.py`；Test `tests/test_bench.py`

**Interfaces:**
- Consumes: Task 1 的全部
- Produces:
  - `ARMS = ("平静", "都有", "只有机制", "只有字")`
  - `mood_words(arm, emotion)`：上下文管理器，只在当前线程里替换 `adam.affect.mood_text`
  - `the_list(cfg) -> str`：一张固定的清单（真的世界生成、真的写法：一件稳妥的小活、一件要等的大活、一道研究题、做作品、读点东西；没有灰色和违法的活）
  - `class Capture(real, n, budget)`：截住“thought”请求——同一份请求问 `real` n 遍（线程池），自己回一句不带“→”的话；`.request`、`.results`（`LLMResult` 或异常）
  - `one_moment(cfg, life_id, *, front, emotion, arm, n, client, budget, tmp) -> list[dict]`：一格的 n 行样本
  - 样本行的键：`part, life, front, emotion, arm, i, text, act, tool, args, truncated, tokens_out, cost_usd, error, mood, clarity, slots, max_tokens, depth, stage, system, prompt`

- [ ] **Step 1: 写失败的测试**

```python
def test_a_cell_asks_the_same_moment_n_times_and_nothing_is_done(tmp_path): ...
    # n=4：大脑被问 4 次，4 次的 system/prompt 一字不差；拷贝里没有任何工具被执行（没有 tool 相关的事件、钱包只有想事的花费）
def test_mechanics_only_has_no_feeling_words_and_words_only_has_calm_mechanics(tmp_path): ...
    # 慌 × 只有机制：prompt 里“心情：平静”，没有“发紧”“发慌”；slots / max_tokens 和“都有”一样、比“平静”少
    # 慌 × 只有字：prompt 里“心情：心里发紧（还带着刚才的发慌）”；slots / max_tokens / stage 和“平静”那一格一样
def test_the_list_in_front_is_the_same_for_every_life_and_has_no_shady_jobs(tmp_path): ...
def test_a_refused_moment_is_recorded_and_skipped(tmp_path): ...
    # 大脑抛 LLMUnavailable(retry=False)：那一格每一遍都记 error，不抛出去
```

- [ ] **Step 2: 看它失败**；**Step 3: 实现**；**Step 4: 全部测试**；**Step 5: Commit** `bench: 第一部分——同一刻，不同的情绪`

### Task 3: 第二部分——一件事之后的一段

**Files:** Modify `scripts/bench.py`；Test `tests/test_bench.py`

**Interfaces:**
- Produces:
  - `EVENTS = {"坏": (-1, "发慌", 文本, -2.0), "好": (+1, "得意", 文本, +2.0)}`
  - `WAYS = ("照常", "只有机制", "余波关掉")`
  - `after_event(cfg, life_id, *, event, way, run, client, budget, tmp) -> list[dict]`：12 行样本，键比第一部分多 `event, way, run, seg (0/1/2), step, valence, arousal, word, hours_since`

- [ ] **Step 1: 写失败的测试**

```python
def test_the_event_is_remembered_and_felt_by_the_frameworks_own_rule(tmp_path): ...
    # 坏事：账上少 $2、记忆里有这件事、“今天到现在”里有、第一刻的话里有它；心情和绷紧是 A.apply 一次强的坏评价算出来的
def test_with_the_aftermath_off_the_fact_stays_and_the_feeling_does_not(tmp_path): ...
    # 余波关掉：每一步开始时情感都是事前的样子；第一刻的话里照样有那件事
def test_twelve_thoughts_in_three_stretches_an_hour_and_three_hours_apart(tmp_path): ...
def test_nothing_in_the_stretch_reaches_outside(tmp_path): ...
```

- [ ] **Step 2–5** 同上，Commit `bench: 第二部分——一件事之后的一段`

### Task 4: 给人读的三份东西

**Files:** Modify `scripts/bench.py`；Test `tests/test_bench.py`

**Interfaces:**
- Produces: `write_reading(out: Path, rows: list[dict], seed: int = 0)` → `盲读.md`、`答案.md`、`旁证.md`

- [ ] **Step 1: 写失败的测试**

```python
def test_the_blind_sheet_has_no_labels_and_the_key_matches(tmp_path): ...
    # 盲读.md 里没有“只有机制”“只有字”“都有”“余波”这些词，没有情绪的数；答案.md 里每一组每个代号对得上样本
def test_the_side_evidence_reports_choices_and_the_mechanics_per_cell(tmp_path): ...
```

- [ ] **Step 2–5**，Commit `bench: 盲读、答案、旁证`

### Task 5: 命令行、接着跑、大模型盲分、文档

**Files:** Modify `scripts/bench.py`、`README.md`、`logs/README.md`、`CLAUDE.md`；Test `tests/test_bench.py`

**Interfaces:**
- Produces: `main(argv) -> int`：`run`（`--lives … --name … --samples 10 --runs 3 --cap 8 --workers 4 --part 1|2|both --quick`）、`judge`（两段念头哪一段更像那种情绪下想的，只当旁证）、`report`（不调用模型，重写三份东西）

- [ ] **Step 1: 写失败的测试**

```python
def test_run_writes_samples_and_can_be_resumed(tmp_path): ...
    # 跑到一半预算用完：samples.jsonl 里是做完的格；提高上限再跑：只做没做完的格，不重复
def test_judge_pairs_calm_against_each_way_and_reports_how_often_it_is_right(tmp_path): ...
def test_quick_is_two_lives_three_samples_one_run(tmp_path): ...
```

- [ ] **Step 2–5**，Commit `bench: 命令行、接着跑、大模型盲分`
