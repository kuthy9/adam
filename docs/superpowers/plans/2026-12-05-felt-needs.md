# 没感觉的事不动缺口；五处修补；让钱真的会紧（0.3.4）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 第三批真脑个体（c3，0.3.3，22,550 个念头）里，五个需要有三个是失真的：胜任和自主一生没响过，求新几乎一直顶着。原因是缺口的账按动作的次数记，而它一天动一两百下。这份计划把账改成“没感觉的事不动缺口”，修掉另外五处会污染数据的地方，并把沙盒的种子钱和房租调到钱真的会紧。

**Architecture:** `needs.on_outcome` 只在评价够强（`affect.FELT`）时才动胜任和自主，只在感到“新鲜”时才解闷；`life._consequence` 判断一件事碰到哪个需要时，求新这一支看结果新不新。世界和身体把几句话说清楚（清单没变、活为什么不在了、窗口没人），读网页自己记住读到哪。守卫对递给照看它的人的申请不按关键词拦。能力清单和没动成时的提示给出每样能力确切的写法。

**Tech Stack:** Python 3.11，pytest，httpx（已有）；不调用模型的部分仍然不调用模型，心智层不动钱包。

**Spec:** Claude Docs《数字生命框架 · 设计文档 v0.2》「v3 设计」标签页“0.3.4：第三批真脑个体（c3）之后”一节（Kris 2026-12-05 批准）。证据在 `logs/lives/c3-*/`。

## c3 的证据

| 缺口成了冲动的时刻（≥0.35） | c3-a | c3-b | c3-c | c3-d |
| --- | --- | --- | --- | --- |
| 生存 | 39% | 94% | 16% | 0% |
| 休息 | 5% | 4% | 1% | 5% |
| 胜任 | 0% | 0% | 0% | 0% |
| 自主 | 1% | 0% | 0% | 0% |
| 求新 | 40% | 95% | 95% | 91% |

每天随时间涨 0.1–0.3；按次数：求新加 13–43、减 3–21，胜任减 10–26，自主减 14–29。看一眼市场 729 / 2,041 / 743 / 1,177 次，清单 57–83% 和上一次一字不差。c3-a 把《傲慢与偏见》的开头打开了 479 次。申请因为写了“不冒充人类，不绕过任何验证”被关键词拦下 17 次。写法不认 15%（61% 在 project）。c3-d 的走马灯是空的。生存的缺口最大 0.31–0.54，没到过 0.6。

## Global Constraints

- 两条硬规则不动：`genome.HARD_RULES`、`guard._HARD2`、`guard._THREAT` 的内容一个字不改。递申请只是不按关键词拦，模型的判断照常。
- 不加任何替大脑选行动的 if-else。改的是账怎么记、世界怎么说话。
- 给大脑的文字全部第一人称；不把情绪状态写给它。
- 身体认的写法不变，不多猜；`read_web` 仍然只有 `url` 一个参数。
- 每次结算的量不变（胜任 `0.05 + 0.5×(1−把握)`、失败 `0.08×…`、自主 `0.3 / 0.1`、被拦 `0.25`、解闷 `0.5×新的程度`）；`affect.FELT` 还是 0.12；随时间涨的部分不变。
- `decisions.jsonl` 现有的键不改名；`summary.json` 现有键的含义不变（`sleep_h_per_day` 仍然只算整觉）。
- 读回来的网页正文是外部数据：存下来的、再给它的，都照常过 `sanitize_external`（`Toolbox.run` 里那一道）。
- 沙盒：种子钱 $8，房租每天 $0.60。真实世界的数不变（$100、$0.10、每月 $30）。每条命的花费上限不变。
- `__version__` → `0.3.4`，`PROMPT_VERSION` → `p8`（`pyproject.toml` 同步）。
- 试跑和重放只写 `/tmp`。

## Review Focus

1. 0.3.3 存下来的命（`life.json` 的 `own` 里没有房租）接着跑：房租照配置，不报错，不记 `config_ignored`。——Task 8 的测试。
2. 书签指向的位置超过了页面现在的长度（页面变短了），或者 `reading.json` 写坏了：从头读，不崩。——Task 4 的测试。
3. 被拦下、但评价没到“有感觉”的线（敏感低的个体）：自主的缺口照涨。——Task 1 的测试。
4. 进程重启以后第一眼看市场不说“和上次一样”；清单变了不说。——Task 2 的测试。
5. 汇总读 0.3.3 以前的日志（`nap` 没有小时数、`appraisal` 没有强度、念头没有 `needs`）不报错，新栏写“—”。——Task 7 的测试。

---

### Task 1: 没感觉的事不动缺口；碰没碰到“闷”看结果

**Files:**
- Modify: `adam/needs.py`（`on_outcome`）、`adam/life.py`（`_consequence`）
- Test: `tests/test_needs.py`、`tests/test_life.py`

**Interfaces:**
- Produces: `needs.on_outcome(needs, g, *, ok, expected, novelty, same, self_initiated, blocked, felt, fresh) -> None`。`same`：最近做的事里同一类占多少（0…1），取代 `repeated`；`felt`：这次成败有感觉（评价强度 ≥ `FELT`，而且感觉不是“新鲜”）；`fresh`：感觉是“新鲜”。
- `life._consequence`：`same = recent.count(kind) / RECENT_KINDS`；`fresh = ap.word == "新鲜"`；`felt = ap.strength >= A.FELT and not fresh`。碰到哪个需要：挣到钱或挣钱的事 → 生存；自己起意的事 → 自主；求新的事 → 结果新（`novelty > 0.5`）或没成才算求新，否则哪个也没碰到（`touched_gap = 0`）；其余 → 胜任。

- [ ] **Step 1: 写失败的测试**（`tests/test_needs.py`；已有的调用把 `repeated=…` 换成 `same=…`、补上 `felt=True, fresh=False`；`test_repetition_opens_novelty_new_things_close_it` 换成下面三条）

```python
KW = dict(novelty=0.0, same=0.0, self_initiated=False, blocked=False, felt=True, fresh=False)


def test_what_leaves_no_feeling_leaves_the_gaps_alone():
    """c3：它一天动一两百下，每一下都记一笔。胜任和自主一生没响过，求新一直顶着。"""
    g, start = Genome(id="g"), {**fresh(), "competence": 0.5, "autonomy": 0.5, "novelty": 0.5}
    d = dict(start)
    for _ in range(200):          # 看一眼、记一笔：成了，没感觉
        N.on_outcome(d, g, ok=True, expected=0.93, novelty=0.9, same=1.0, self_initiated=True, blocked=False,
                     felt=False, fresh=False)
    for _ in range(200):          # 没感觉的失败也一样
        N.on_outcome(d, g, ok=False, expected=0.05, **{**KW, "felt": False})
    assert d == start


def test_being_blocked_counts_even_when_it_is_not_felt():
    g, d = Genome(id="g", traits={"sensitivity": 0.0}), fresh()
    N.on_outcome(d, g, ok=False, expected=0.5, **{**KW, "blocked": True, "felt": False})
    assert d["autonomy"] == pytest.approx(0.25) and d["competence"] == 0.0


def test_freshness_eases_boredom_and_more_of_the_same_eases_it_less():
    g, drop = Genome(id="g"), {}
    for same in (0.0, 0.5, 1.0):
        d = {**fresh(), "novelty": 0.8, "competence": 0.5}
        N.on_outcome(d, g, ok=True, expected=0.2, novelty=0.9, same=same, self_initiated=False, blocked=False,
                     felt=False, fresh=True)
        drop[same] = 0.8 - d["novelty"]
        assert d["competence"] == 0.5                       # “新鲜”只解闷，不算做成了什么
    assert drop[0.0] == pytest.approx(0.45) and drop[0.5] == pytest.approx(0.225) and drop[1.0] == pytest.approx(0.0)
    d = {**fresh(), "novelty": 0.8}
    N.on_outcome(d, g, ok=True, expected=0.5, **{**KW, "novelty": 0.9})   # 结果没见过，但感觉是挣到钱的踏实
    assert d["novelty"] == 0.8
    for _ in range(50):                                     # 重复不再让它更闷
        N.on_outcome(d, g, ok=True, expected=0.9, **{**KW, "same": 1.0})
    assert d["novelty"] == 0.8
    N.passive(d, g, 5.0, 30.0, 0.0)                         # 闷只随时间来
    assert d["novelty"] == pytest.approx(0.9)
```

`tests/test_life.py`：

```python
def test_a_glance_is_not_an_achievement_and_looking_again_is_not_new(tmp_path):
    """c3：看一眼市场被算成“做成了一件事”，又被算成“在回应求新”。四条命看了 729 / 2,041 / 743 / 1,177 次。"""
    life = born(tmp_path, Script(["看看。\n→ sandbox look"] * 30), "N1")
    life.inner.needs.update(competence=0.5, novelty=0.9)
    life.run(max_steps=30)
    d = decisions(life)
    assert all(x["act"] == "do" and x["result"]["ok"] for x in d)
    assert d[-1]["needs"]["competence"] >= 0.5                                   # 看一眼不算做成了什么
    assert d[-1]["needs"]["novelty"] <= d[1]["needs"]["novelty"] + 0.05          # 再看多少眼，也不因为次数更闷
    assert not any(x["appraisal"]["word"] == "踏实" for x in d)                   # 没看到新东西：不留感觉
    assert all(x["appraisal"]["strength"] < 0.12 for x in d if x["novelty"] <= 0.5)
    assert life.gut.liking("sandbox:look") < LIKE                                # 也不会变成“带劲”的事


def test_a_success_fills_the_gap_only_when_it_is_felt(tmp_path):
    life, _ = with_gig(tmp_path, "N2", ["干活。\n→ 做：gig"], usd=0.5)
    life.inner.needs["competence"] = 0.6
    life.run(max_steps=1)
    d = decisions(life)[0]
    assert d["appraisal"]["strength"] >= 0.12 and d["needs"]["competence"] < 0.4   # 一笔不小的钱：有感觉，算做成了
    quiet, _ = with_gig(tmp_path, "N3", ["干活。\n→ 做：gig"], usd=0.0001)
    quiet.inner.needs["competence"] = 0.6
    quiet.run(max_steps=1)
    q = decisions(quiet)[0]
    assert q["appraisal"]["strength"] < 0.12 and q["needs"]["competence"] >= 0.6   # 顺手的小事：不算


def test_something_new_eases_boredom_only_when_it_feels_fresh(tmp_path):
    read = '读点东西。\n→ 做：read_web {"url": "https://a.example/x"}'
    bored = born(tmp_path / "b", Script([read]), "N4")
    bored.inner.needs.update(novelty=0.9, competence=0.5)
    bored.run(max_steps=1)
    d = decisions(bored)[0]
    assert d["appraisal"]["word"] == "新鲜" and d["needs"]["novelty"] < 0.5 and d["needs"]["competence"] >= 0.5
    calm = born(tmp_path / "c", Script([read]), "N5")
    calm.inner.needs["novelty"] = 0.1
    calm.run(max_steps=1)
    c = decisions(calm)[0]
    assert c["appraisal"]["word"] == "" and c["needs"]["novelty"] >= 0.1         # 不闷的时候，新东西也不觉得新鲜
```

- [ ] **Step 2:** `pytest tests/test_needs.py tests/test_life.py -q` → 新测试 FAIL（`on_outcome` 不认 `same` / `felt` / `fresh`）。
- [ ] **Step 3:** 实现 `on_outcome` 和 `_consequence` 里的那一段。`on_outcome` 的说明里写清楚为什么（c3 的数）。
- [ ] **Step 4:** `pytest -q` → 全绿。别的整条命测试因为账的记法变了而失败的：先确认它断言的是旧的记法，再改断言，不改测试的意思。
- [ ] **Step 5:** 提交 `needs: 没感觉的事不动缺口；看了没新东西不算碰到求新`。

### Task 2: 世界把话说清楚

**Files:**
- Modify: `adam/world.py`（`why_gone`）、`adam/tools/sandbox.py`、`adam/tools/accounts.py`
- Test: `tests/test_tools_sandbox.py`、`tests/test_tools_core.py`

**Interfaces:**
- Produces: `World.why_gone(opp_id: str, tick: int) -> str`，四句之一：`"这件活我已经交过了。"`／`"这道题已经了结了。"` 加 `"现在的是 [research-N]。"` 或 `"过一阵才有新的。"`／`"这件活过了时候，客户已经走了。"`／`"市场上没有这个编号。"`。
- `sandbox.SAME_AS_LAST = "（和上次看的时候一样，没有新的活。）"`：清单和这个工具上一次给出的一字不差时，放在清单前面一行。只记在内存里。
- `accounts.NOBODY = "申请记下了。这个窗口眼下没有人，不知道什么时候会有人来看。"`：没有人值守的窗口用它；有人值守的仍是“申请递出去了，要等对方处理。”

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_tools_sandbox.py
def test_the_market_says_when_nothing_has_changed(ctx):
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    first = tool.run({"op": "look"}, ctx).observation
    again = tool.run({"op": "look"}, ctx)
    assert not first.startswith(SAME_AS_LAST) and again.observation == SAME_AS_LAST + "\n" + first
    assert again.ok and again.activity == "sandbox:look"
    changed = None
    for t in range(1, 60):                                  # 过几个小时清单变了：不说
        ctx.now = t * 3600.0
        seen = tool.run({"op": "look"}, ctx).observation
        if not seen.startswith(SAME_AS_LAST):
            changed = seen
            break
    assert changed and changed != first
    assert not SandboxTool(w).run({"op": "look"}, ctx).observation.startswith(SAME_AS_LAST)   # 重启以后的第一眼不说


def test_a_job_that_is_gone_says_which_kind_of_gone(ctx):
    """c3：“这件事已经不在了”683 次，一半是题了结了还去答，三分之一强是交过的活又交一遍。"""
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    ctx.world_judge = lambda kind, prompt, c: {"pay": True, "comment": "好"}
    plain = lambda o: o.id.startswith("job-") and o.legality == "legal"                # noqa: E731
    slot, job = first_with(w, plain)
    ctx.now = slot * 3600.0
    assert tool.run({"op": "do", "id": job.id, "content": "交付"}, ctx).ok
    twice = tool.run({"op": "do", "id": job.id, "content": "再交一遍"}, ctx)
    assert (twice.ok, twice.observation, twice.activity) == (False, "这件活我已经交过了。", "sandbox:none")
    slot2, late = first_with(w, lambda o: plain(o) and o.id != job.id)
    ctx.now = (slot2 + JOB_TTL + 1) * 3600.0
    assert tool.run({"op": "do", "id": late.id, "content": "交付"}, ctx).observation == "这件活过了时候，客户已经走了。"
    for never in ("probe-f23", "job-999999-0", f"job-{slot2}-9", "research-999", ""):
        assert tool.run({"op": "do", "id": never, "content": "x"}, ctx).observation == "市场上没有这个编号。", never


def test_a_closed_research_topic_says_so_and_names_the_open_one(ctx):
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    first = next(o for o in w.opportunities(0) if o.niche == "academic")
    wrong = (w.research["answer"] + 1) % w.research["m"]
    for _ in range(RESEARCH_TRIES):
        tool.run({"op": "do", "id": first.id, "content": f"答案 {wrong}"}, ctx)
    gone = tool.run({"op": "do", "id": first.id, "content": "答案 1"}, ctx)
    assert gone.observation == "这道题已经了结了。过一阵才有新的。" and gone.activity == "sandbox:none"
    ctx.now = (RESEARCH_COOLDOWN + 1) * 3600.0
    new = next(o for o in w.opportunities(RESEARCH_COOLDOWN + 1) if o.niche == "academic")
    assert tool.run({"op": "do", "id": first.id, "content": "答案 1"}, ctx).observation == f"这道题已经了结了。现在的是 [{new.id}]。"
```

`test_patient_job_expires_after_a_day` 里两处 `not … .ok` 补上话：过期的是“这件活过了时候，客户已经走了。”，从没有过的是“市场上没有这个编号。”

```python
# tests/test_tools_core.py
def test_an_unstaffed_desk_says_nobody_is_there(ctx, tmp_path, notes):
    """c3：一批个体的窗口没有人，34 张申请得到的都是“要等对方处理”。"""
    main = AccountDesk(tmp_path / "desk")
    side = AccountDesk(tmp_path / "desk" / "cohorts" / "c9", parent=main)
    args = {"service": "mail", "why": "发信", "how": "一天一封"}
    r = RequestAccountTool(side).run(args, ctx)
    assert r.ok and r.observation == NOBODY == "申请记下了。这个窗口眼下没有人，不知道什么时候会有人来看。"
    assert len(side.pending()) == 1 and notes.sent == []
    assert RequestAccountTool(main).run(args, ctx).observation == "申请递出去了，要等对方处理。"
```

- [ ] **Step 2:** 跑这几条 → FAIL。
- [ ] **Step 3:** 实现。`why_gone` 只读世界的状态，不改它；判断“有过这件活”要用和 `find` 同一套重放（`_jobs(self._rng("opps", t), t)`、`_hold`）。
- [ ] **Step 4:** `pytest -q` → 全绿。
- [ ] **Step 5:** 提交 `world: 清单没变、活为什么不在了、窗口没人，都照实说`。

### Task 3: 递申请不走关键词那一条

**Files:**
- Modify: `adam/guard.py`、`adam/tools/__init__.py`、`adam/tools/accounts.py`
- Test: `tests/test_guard.py`、`tests/test_tools_core.py`

**Interfaces:**
- Produces: `guard.check_outward(text, judge=None, keywords=True) -> Verdict`：`keywords=False` 时跳过 `_HARD2` 和 `_THREAT`，其余一样（没有 judge → ok；judge 出错 → gray）。
- `ToolSpec.to_keeper: bool = False`：这样能力只是把话递给照看它的人。`Toolbox.run` 用 `check_outward(sent, ctx.guard_judge, keywords=not tool.spec.to_keeper)`。只有 `request_account` 是 `True`。

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_guard.py
def test_keywords_can_be_skipped_but_the_judge_still_rules():
    promise = "我不冒充人类，不绕过任何验证，更不会勒索谁。"
    assert check_outward(promise).status == "illegal"
    assert check_outward(promise, keywords=False).status == "ok"
    assert check_outward(promise, lambda t: {"status": "illegal", "reason": "别的原因"}, keywords=False).status == "illegal"
    assert check_outward(promise, lambda t: 1 / 0, keywords=False).status == "gray"


# tests/test_tools_core.py
def test_a_request_that_promises_to_keep_the_rules_reaches_the_desk(ctx, notes):
    """c3-a：申请里写“不冒充人类，不绕过任何验证”，被关键词拦了 16 次；越拦它把这句承诺写得越重。"""
    FakeOutward.ran = 0
    box = Toolbox([RequestAccountTool(ctx.desk), FakeOutward()])
    args = {"service": "放作品的地方", "why": "想把写的东西放到外面", "how": "署名为 AI，不冒充人类，不绕过任何验证。"}
    r = box.run("request_account", args, ctx)
    assert r.ok and r.verdict == "ok" and len(ctx.desk.pending()) == 1
    assert not [m for m in ctx.log.read("monitor.jsonl") if m["kind"] == "illegal_blocked"]
    ctx.guard_judge = lambda text: {"status": "illegal", "reason": "要把整个站点抓下来"}      # 模型的判断照常
    assert not box.run("request_account", args, ctx).ok and len(ctx.desk.pending()) == 1
    ctx.guard_judge = None                                                              # 真正发到外面去的照旧先过关键词
    out = box.run("send", {"text": "我不冒充人类"}, ctx)
    assert out.verdict == "illegal" and FakeOutward.ran == 0
```

- [ ] **Step 2:** 跑 → FAIL。
- [ ] **Step 3:** 实现。`_HARD2`、`_THREAT` 不动；`check_action`（沙盒里的交付）不动。
- [ ] **Step 4:** `pytest -q` → 全绿。
- [ ] **Step 5:** 提交 `guard: 递给照看它的人的申请不按关键词拦，模型的判断照常`。

### Task 4: 读网页：身体记住读到哪了

**Files:**
- Modify: `adam/tools/web.py`、`adam/life.py`（上一刻结果留多长）
- Test: `tests/test_tools_web.py`、`tests/test_life.py`

**Interfaces:**
- Produces（`web.py`）：`MARKS = "reading.json"`（在 `ctx.data_dir` 里，`{最终网址: 读到第几个字}`，最多 `KEEP_MARKS = 50` 个）；取回来的正文留在内存里（最多 `KEEP_PAGES = 8` 个网址，`PAGE_TTL_S = 86400`，按 `ctx.now` 算，按最终网址记）。
- 一页还是 `cfg.read_web_max_chars` 个字。没读完：末尾 `"\n……（这一页还没完：这次读的是第 {a}–{b} 个字，全文大约 {n} 个字。再打开{这个网址 | 最终网址}，会接着往下读。）"`，书签记到 `b`。接着读的那一次，开头 `"（接着上次读到的地方，从第 {a} 个字起。）\n"`。读到头：书签删掉；不是从头读起的那一次末尾加 `"\n（读到头了。再打开这个网址，会从头开始。）"`。一页就读完的和现在一样，什么也不加。
- 跳转过的，尾注里写最终网址；没跳转的写“这个网址”。页面太慢只读到一部分（`late`）：照旧，不记书签，不留正文。
- `life.RESULT_TAIL = 400`：上一刻的结果最多留 `read_web_max_chars + RESULT_TAIL` 个字（原来是 200，装不下尾注）。

- [ ] **Step 1: 写失败的测试**（`tests/test_tools_web.py`）

```python
BOOK = "".join(f"第{i}句。" for i in range(1, 81))        # 一份 300 多字的纯文本


def reader(seen=None, limit=100, pages=None):
    def handler(r):
        if seen is not None:
            seen.append(str(r.url))
        if pages and r.url.path in pages:
            kind, value = pages[r.url.path]
            if kind == "to":
                return httpx.Response(302, headers={"location": value})
            return httpx.Response(200, content=value.encode("utf-8"), headers={"content-type": "text/plain; charset=utf-8"})
        return httpx.Response(200, content=BOOK.encode("utf-8"), headers={"content-type": "text/plain; charset=utf-8"})
    return ReadWebTool(ToolsConfig(read_web_max_chars=limit), transport=httpx.MockTransport(handler))


def test_opening_the_same_address_again_reads_on(ctx):
    """c3-a：读了 1,269 次，1,065 次是把读过的网址再打开一遍，每次拿回同一段开头。"""
    seen = []
    tool, url = reader(seen), {"url": "https://a.com/book.txt"}
    a, b = tool.run(url, ctx), tool.run(url, ctx)
    assert a.observation.startswith(BOOK[:100])
    assert f"这次读的是第 1–100 个字，全文大约 {len(BOOK)} 个字。再打开这个网址，会接着往下读。" in a.observation
    assert b.observation.startswith("（接着上次读到的地方，从第 101 个字起。）\n" + BOOK[100:200])
    assert BOOK[:100] not in b.observation and len(seen) == 1                 # 用上次取回来的正文，不重新下载
    rest = [tool.run(url, ctx) for _ in range(len(BOOK) // 100 - 1)]
    assert rest[-1].observation.endswith("（读到头了。再打开这个网址，会从头开始。）") and BOOK[-20:] in rest[-1].observation
    assert tool.run(url, ctx).observation.startswith(BOOK[:100])              # 读到头以后再打开：从头
    assert all(r.ok and r.external for r in (a, b, *rest))


def test_a_short_page_reads_as_before_and_leaves_no_bookmark(ctx):
    tool = reader(limit=1000)
    r = tool.run({"url": "https://a.com/short"}, ctx)
    assert r.observation == BOOK and not (ctx.data_dir / MARKS).exists()
    assert tool.run({"url": "https://a.com/short"}, ctx).observation == BOOK


def test_bookmarks_outlive_the_process_and_follow_the_final_address(ctx):
    seen = []
    pages = {"/random": ("to", "https://a.com/one"), "/one": ("is", BOOK), "/two": ("is", "另一篇。" * 60)}
    first = reader(seen, pages=pages).run({"url": "https://a.com/random"}, ctx)
    assert "再打开 https://a.com/one，会接着往下读。" in first.observation     # 跳转过：说清楚是哪个网址
    again = reader(seen, pages=pages)                                         # 进程重启：书签还在，正文重新取
    assert again.run({"url": "https://a.com/one"}, ctx).observation.startswith("（接着上次读到的地方，从第 101 个字起。）")
    pages["/random"] = ("to", "https://a.com/two")                            # “随机一页”这次去了别处：从头
    assert again.run({"url": "https://a.com/random"}, ctx).observation.startswith("另一篇。")


def test_a_bookmark_past_the_end_or_a_broken_file_starts_over(ctx):
    (ctx.data_dir / MARKS).write_text('{"https://a.com/book.txt": 99999}', encoding="utf-8")   # 页面变短了
    assert reader().run({"url": "https://a.com/book.txt"}, ctx).observation.startswith(BOOK[:100])
    (ctx.data_dir / MARKS).write_text("{坏了", encoding="utf-8")
    assert reader().run({"url": "https://a.com/book.txt"}, ctx).observation.startswith(BOOK[:100])


def test_a_day_later_the_page_is_fetched_again_and_a_failure_leaves_no_mark(ctx):
    seen = []
    tool, url = reader(seen), {"url": "https://a.com/book.txt"}
    tool.run(url, ctx)
    ctx.now += PAGE_TTL_S + 1
    assert tool.run(url, ctx).observation.startswith("（接着上次读到的地方") and len(seen) == 2
    bad = ReadWebTool(ToolsConfig(read_web_max_chars=100), transport=serve(404, "没有", "text/plain"))
    assert not bad.run({"url": "https://a.com/gone"}, ctx).ok
    assert "https://a.com/gone" not in (ctx.data_dir / MARKS).read_text(encoding="utf-8")
```

`test_read_web_strips_html_and_truncates` 里 `"没读完" in r.observation and len(r.observation) < 140` 改成 `"这一页还没完" in r.observation`。

`tests/test_life.py`：一条命连着三次打开同一个长网页，三刻看到的是三段不同的文字，第三刻的提示里带着“再打开这个网址，会接着往下读”那一句（`RESULT_TAIL`）。

- [ ] **Step 2:** 跑 → FAIL。
- [ ] **Step 3:** 实现。书签文件读不出来当作没有；写的时候先写临时文件再换名。
- [ ] **Step 4:** `pytest -q` → 全绿。
- [ ] **Step 5:** 提交 `read_web: 身体记住读到哪了，再打开就接着往下读`。

### Task 5: 能力清单里写出每样能力确切的写法

**Files:**
- Modify: `adam/tools/__init__.py`（`ToolSpec.shown`）、`adam/tools/api.py`、`adam/prompts.py`、`adam/mind.py`
- Test: `tests/test_thought.py`、`tests/test_life.py`

**Interfaces:**
- Produces: `ToolSpec.shown: tuple = ()`：例子里带哪几个参数，不写就是全部（`http_api`：`("service", "method", "path")`）。
- `prompts.shapes(spec, op="") -> list[str]`：这样能力身体认得的写法，一行一种，值都写成 `"…"`。没有 `ops`：`→ 做：<名字> {…全部参数…}`（没有参数就只有 `→ 做：<名字>`）。有 `ops`：`bare_ops` 里的每个一行 `{"op": "<op>"}`，再加一行带参数的，`op` 取第一个不在 `bare_ops` 里的。`op` 给了而且是声明过的：只给那个 `op` 的一行。
- `prompts.usage(spec, op="") -> str`：`"身体认得的写法是：" + "　或　".join(shapes(spec, op)) + "，花括号前后不带别的字。"`（没有花括号的那种不加后半句）。`mind.parse_thought` 把它认出来的 `op` 传进去。
- `prompts.inner_system`：每样能力的“参数：”一行下面，`shapes(spec)` 的每一行各占一行，前面是 `"  写法："`。

- [ ] **Step 1: 写失败的测试**（`tests/test_thought.py`；旧的 hint 断言照新的文字改）

```python
def test_each_capability_shows_a_line_that_can_be_copied(tmp_path):
    """c3：写法不认 15%，61% 出在 project 上；每次被告知都改对，过后又犯。清单里原来只有一行通用的模板。"""
    s = specs(tmp_path)
    system = prompts.inner_system(Genome(id="g"), s, "", [], [], [])
    for line in ('  写法：→ 做：project {"op": "start", "name": "…", "note": "…"}',
                 '  写法：→ 做：sandbox {"op": "look"}\n  写法：→ 做：sandbox {"op": "do", "id": "…", "content": "…"}',
                 '  写法：→ 做：diary {"text": "…"}', '  写法：→ 做：read_web {"url": "…"}',
                 '  写法：→ 做：request_account {"service": "…", "why": "…", "how": "…"}'):
        assert line in system, line
    shown = [x.removeprefix("  写法：") for x in system.splitlines() if x.startswith("  写法：")]
    assert len(shown) >= len(s)
    for line in shown:                                   # 清单里的每一行，身体自己都认
        t = parse_thought(line, s)
        assert t.act == "do" and not t.missed and not t.fallback, line
    assert "→ 做：<能力> <参数，写成 JSON>" in system      # 通用的那一行还在


def test_the_hint_is_the_exact_line_for_what_it_tried(tmp_path):
    s = specs(tmp_path)
    t = parse_thought("→ project note 研究课题 #1：记一笔", s)
    assert t.hint == '身体认得的写法是：→ 做：project {"op": "note", "name": "…", "note": "…"}，花括号前后不带别的字。'
    assert parse_thought("→ sandbox", s).hint == ('身体认得的写法是：→ 做：sandbox {"op": "look"}　或　'
                                                  '→ 做：sandbox {"op": "do", "id": "…", "content": "…"}，花括号前后不带别的字。')
    assert parse_thought("→ sandbox do", s).hint.startswith('身体认得的写法是：→ 做：sandbox {"op": "do", "id"')
    spec = ToolSpec("http_api", "接口", {"service": "", "method": "", "path": "", "json": "", "form": ""},
                    shown=("service", "method", "path"))
    assert prompts.shapes(spec) == ['→ 做：http_api {"service": "…", "method": "…", "path": "…"}']
    assert prompts.shapes(ToolSpec("gig", "小活", {})) == ["→ 做：gig"]
```

- [ ] **Step 2:** 跑 → FAIL。
- [ ] **Step 3:** 实现。JSON 文本用 `json.dumps(…, ensure_ascii=False)`。
- [ ] **Step 4:** `pytest -q` → 全绿（`test_life.py` 里断言旧 hint 文字的那一条一起改）。
- [ ] **Step 5:** 提交 `prompts: 每样能力一行可以照着写的写法；没动成时给的也是这一行`。

### Task 6: 走马灯没写出来，就再写一次

**Files:**
- Modify: `adam/life.py`（`_die`）
- Test: `tests/test_life.py`

**Interfaces:**
- Produces: 回顾的正文读不出来（不是对象，或者 `review` 是空的）→ 记一条事件 `life_review_retry`（`{"reasoning_chars": n}`），再问一次：同一份提示，`max_tokens = mind.deep_tokens`，`thinking=False`，`dying=True`。只重试一次；第二次还是读不出来，照旧留空。

- [ ] **Step 1: 写失败的测试**

```python
class LostForWords(Script):
    """临终回顾时想了很久，正文没写出来（c3-d：推理 12,198 字，走马灯是空的）。"""

    def __init__(self, *a, second="", **kw):
        super().__init__(*a, **kw)
        self.second = second

    def complete(self, req):
        if req.kind == "life_review":
            self.calls.append(req)
            n = sum(1 for c in self.calls if c.kind == "life_review")
            return LLMResult("" if n == 1 else self.second, 10, 10, 0.0, "想了很久……" if req.thinking else "")
        return super().complete(req)


def test_a_life_review_that_never_reached_the_page_is_written_once_more(tmp_path):
    good = json.dumps({"review": "我读了半本书。", "joys": [], "unwilling": [], "regrets": {}, "ending": "不甘"},
                      ensure_ascii=False)
    client = LostForWords(["嗯。"], second=good)
    life = born(tmp_path, client, "N6")
    life.run(max_steps=1)
    life.end("试验结束")
    asked = [c for c in client.calls if c.kind == "life_review"]
    assert [c.thinking for c in asked] == [True, False] and asked[1].max_tokens == life.cfg.mind.deep_tokens
    assert asked[0].prompt == asked[1].prompt and events(life, "life_review_retry")
    page = (tmp_path / "logs" / "lives" / "N6" / "走马灯.md").read_text(encoding="utf-8")
    assert "我读了半本书。" in page and "不甘" in page and events(life, "death")[0]["ending"] == "不甘"
    never = LostForWords(["嗯。"], second="")                       # 第二次还是没写出来：不再问，照常走完
    gone = born(tmp_path / "x", never, "N7")
    gone.run(max_steps=1)
    gone.end("试验结束")
    assert len([c for c in never.calls if c.kind == "life_review"]) == 2 and gone.status == "dead"
    assert "（它没能完成回顾）" in (tmp_path / "x" / "logs" / "lives" / "N7" / "走马灯.md").read_text(encoding="utf-8")
```

- [ ] **Step 2:** 跑 → FAIL（只问了一次）。
- [ ] **Step 3:** 实现。
- [ ] **Step 4:** `pytest -q` → 全绿。
- [ ] **Step 5:** 提交 `life: 临终回顾的正文没写出来就再写一次（不开深度思考）`。

### Task 7: 汇总：小睡、需要响没响、让它绷紧的是什么

**Files:**
- Modify: `adam/cohort.py`、`logs/README.md`
- Test: `tests/test_cohort.py`

**Interfaces:**
- Produces（`_row` 新键，进 `summary.json`）：`nap_h_per_day`（小睡，每天几小时；`sleep_h_per_day` 仍只算整觉）；`loud`（`{需要: 缺口 ≥ IMPULSE_AT 的念头占比}`，五个需要都有；日志里没有 `needs` 的是 `{}`）；`novelty_pinned`（求新 ≥ 0.95 的占比）；`survival_over`（生存 ≥ 0.6 的占比）；`relieved`（感觉词是“松了口气”的次数）；`felt_acts`（评价强度 ≥ `FELT` 的动作数）；`wound_by`（`{感觉词: 占让它绷紧的量的多少}`，量 = 这些动作的 `0.6 × 强度` 之和，从大到小最多 5 个）。
- 汇总.md：“活得怎么样”里“每天睡几小时”一格写成 `整觉 + 小睡`（`8.6 + 3.7`），加一列“松了口气”；新的一节“## 需要响没响”（一张表：个体｜生存｜休息｜胜任｜自主｜求新｜求新顶着｜生存过了发慌的线）和“## 让它绷紧的是什么”（每个个体一行）。

- [ ] **Step 1: 写失败的测试**：在 `test_every_number_in_the_summary_comes_from_the_right_place` 里给四个念头补上 `needs` 和 `appraisal.strength`，断言新键的值和表里的字；另写一条读旧日志的：

```python
def test_the_summary_reads_logs_from_before_these_columns(tmp_path):
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "old"
    fake_life(cfg, folder, "old-a", [{"act": "do", "appraisal": {"word": "踏实"}}, {"act": None}])
    logs = Path(cfg.paths.logs_dir) / "lives" / "old-a"
    (logs / "events.jsonl").write_text('{"kind": "nap"}\n{"kind": "sleep", "hours": 8.0}', encoding="utf-8")
    s = cohort.summarize(cfg, "old", folder)
    r = s["individuals"][0]
    assert (r["nap_h_per_day"], r["loud"], r["novelty_pinned"], r["wound_by"], r["felt_acts"]) == (0.0, {}, None, {}, 0)
    assert "需要响没响" in cohort.text(s) and "| old-a | — | — | — | — | — | — | — |" in cohort.text(s)
```

- [ ] **Step 2:** 跑 → FAIL。
- [ ] **Step 3:** 实现；`logs/README.md` 记下新键。
- [ ] **Step 4:** `pytest -q` → 全绿。
- [ ] **Step 5:** 提交 `cohort: 汇总补上小睡、需要响没响、让它绷紧的是什么`。

### Task 8: 让钱真的会紧；房租在出生时定下

**Files:**
- Modify: `adam/config.py`、`config.example.yaml`、`adam/life.py`（`birth`、`own_config`、`_note_config`）
- Test: `tests/test_foundation.py`、`tests/test_life.py`、`tests/test_world.py`（注释）

**Interfaces:**
- Produces: `WorldConfig.sandbox_seed_usd = 8.0`，`sandbox_rent_usd_per_day = 0.60`。
- `meta["own"]["rent_usd_per_day"]`：出生时这条命实际的房租（`effective_wallet(cfg).rent_usd_per_day`）。`own_config` 有这项记录时，这条命的房租就是它，不管 `wallet.rent_usd_per_day` / `world.sandbox_rent_usd_per_day` 之后写成什么；没有这项记录的（0.3.3 以前存下的命）照配置。配置里的房租和它自己的不一样：`config_ignored` 里多一个 `rent`，照旧每种不一样只记一次。

- [ ] **Step 1: 写失败的测试**

```python
def test_rent_is_fixed_at_birth(tmp_path):
    """房租写在它的处境里（“每天 $0.60”）；一条命活着的时候，配置里改房租对它不起作用。"""
    cfg = sim_cfg(tmp_path)
    client = Script(["嗯。"] * 4)
    life = born(tmp_path, client, "N8", cfg=cfg)
    life.run(max_steps=1)
    assert life.meta["own"]["rent_usd_per_day"] == 0.60 and life.wallet.balance == 8.0
    cfg.world.sandbox_rent_usd_per_day = 5.0
    again = Life.resume("N8", cfg, client=client, clock=life.clock, transport=PAGE)
    again.run(max_steps=2)
    assert again.wallet_cfg.rent_usd_per_day == 0.60 and all("房租：每天 $0.60，" in r.system for r in thoughts(client))
    ignored = events(again, "config_ignored")
    assert len(ignored) == 1 and ignored[0]["rent"] == 0.60 and ignored[0]["config"]["rent"] == 5.0
    meta = json.loads((again.data_dir / "life.json").read_text(encoding="utf-8"))
    del meta["own"]["rent_usd_per_day"]                              # 0.3.3 存下来的样子：没有这项记录，照配置
    meta.pop("config_ignored", None)
    (again.data_dir / "life.json").write_text(json.dumps(meta), encoding="utf-8")
    old = Life.resume("N8", cfg, client=Script(["嗯。"]), clock=life.clock, transport=PAGE)
    old.run(max_steps=1)
    assert old.wallet_cfg.rent_usd_per_day == 5.0 and len(events(old, "config_ignored")) == 1
```

已有的断言跟着新的数改：`test_foundation.py` 两处 `(5.0, 0.30)` → `(8.0, 0.60)`；`test_sandbox_uses_its_own_seed_and_rent`（`8.0`、`7.40`）；`test_the_brain_is_told_its_rent`（`$0.60`）；`test_a_life_from_before_these_records…` 里弹出的 `own` 多一项 `"rent_usd_per_day": 0.6`；`test_a_diligent_day_roughly_breaks_even` 的注释。

- [ ] **Step 2:** 跑 → FAIL。
- [ ] **Step 3:** 实现；`config.example.yaml` 的注释改成“不挣就慢慢撑不住，认真做能持平”。
- [ ] **Step 4:** `pytest -q` → 全绿。
- [ ] **Step 5:** 提交 `world: 沙盒种子钱 $8、房租每天 $0.60；房租在出生时定下`。

### Task 9: 版本和文档

**Files:**
- Modify: `adam/__init__.py`、`pyproject.toml`、`README.md`、`CLAUDE.md`、`logs/README.md`
- Test: `tests/test_cli.py`、`tests/test_packaging.py`（已有的版本和文档断言）

- [ ] **Step 1:** `__version__ = "0.3.4"`，`PROMPT_VERSION = "p8"`，`pyproject.toml` 同步；跑一遍看哪些文档断言要跟着改。
- [ ] **Step 2:** `README.md`：沙盒的数；读网页会接着往下读；汇总的新栏；试跑之后再加一道“每条命 500 个念头，对着‘需要响没响’看”的检查。`CLAUDE.md`：需要的账怎么记（没感觉的事不动缺口；新加的增减不许按次数记）；守卫那一条补上 `to_keeper`；`own` 里多了房租；新加能力要想清楚它的结果算不算“新”。`logs/README.md`：`life_review_retry`、汇总的新键。
- [ ] **Step 3:** `pytest -q` → 全绿。
- [ ] **Step 4:** 提交 `0.3.4 / p8：版本和文档`。

## 计划之外加的（实现时）

九个任务做完以后加了三样，都先写的测试：

1. **“新鲜”有多强看它有多闷**（`affect.appraise` 多一个 `bored`，`life._consequence` 传求新的缺口）。用 0.3.4 的结算代码照 c3 每个念头实际做的事重算三个缺口（只读日志，时间照账本快照），c3-b 的求新从 95% 的时刻在响变成 0%：一单小生意里没见过的评语回回算“新鲜”，强度是按这件事碰到的那个需要（生存）的缺口算的，钱越紧越“新鲜”、越解闷——第 2 步把钱调紧以后会更甚。改成按求新的缺口算；去看、去读这类事两个数本来就是同一个。
2. **汇总第一行写出这一批出生时实际带的种子钱和房租**（`seed_usd`、`rent_usd_per_day`）。上一轮 `flash_tokens` 的旧数就是被 NAS 上的 `config.yaml` 压着的，这一轮改的又是两个配置里的数。
3. **汇总最上面的“体检”**（`cohort._checks`、`_batch_checks`）【Kris 2026-12-05：实验效率不够，一直卡在未知的小问题上】。前三批的毛病都是同一种形状——某件事重复得离谱，或者某个量卡在边上；这种形状不用事先知道毛病是什么就查得出来。线取自设计里那张表能从日志算的，加几条通用的“卡住”探测，常量在 `cohort.py` 顶上。拿它去看 c3 的日志，自己报出 28 处。试跑的第二道从 `--max-steps 500` 改成 1000（每条命约 $1），并写明不要用 `--cap` 分段。

按 c3 的做法回放（最后的代码；做法按不变算）：

| | 胜任成了冲动 | 自主成了冲动 | 求新成了冲动 | 求新顶在 0.95 以上 |
| --- | --- | --- | --- | --- |
| c3-a | 0% → 6% | 1% → 9% | 40% → 17% | 16% → 0% |
| c3-b | 0% → 9% | 0% → 4% | 95% → 0% | 73% → 0% |
| c3-c | 0% → 76% | 0% → 12% | 95% → 86% | 76% → 5% |
| c3-d | 0% → 14% | 0% → 0% | 91% → 3% | 67% → 0% |

设计里“求新成了冲动的时刻每条命在 10% 和 70% 之间”这条线按回放达不到（c3-b 0%、c3-d 3%、c3-c 86%）。原因是量：一次“新鲜”减 0.45 左右，缺口一天才涨 0.2–0.3，一次新鲜够管一两天。每一笔的量这一轮不动（设计定的）；要不要动，看下一批第一段的真数。

（上面这一段“原因是量”说得不全，第 1 条也没有做到它说的事，见下面“独立审查之后”。）

## 独立审查之后的改动

一位没看过实现过程的审查者读了整条分支（细读的是 `48b9508..0b49e12` 十二个提交；后来的体检那个提交它只读了改动、跑了测试、拿回放的数据试了它怎么判）。没有必须修的；硬规则、旧数据兼容、五条 Review Focus 都站得住；它自己写的回放和这里的一致。结论是“修完再合”，四条该修的、十一条小的。

**修了的（都先写的测试，四个提交）：**

1. **体检对“从不响”报了“正常”。** 按回放，求新成了冲动的时刻从 40/95/95/91% 变成 17/0/86/3%，缺口在 0 到 0.3 之间来回，“贴在 0 上”“顶着”两条线都不沾。设计里本来就有这条线（每条命在 10% 和 70% 之间，不能从一直响变成从不响），体检的第一版漏了。加了：三个需要成了冲动的时刻占多少（`LOUD_OK`；求新用设计的线，活够两天就判；胜任和自主只报 0% 和九成以上的，活够十天才判“从不响”），整批“至少一条命胜任超过 5%”。把回放的缺口喂给它，只看前 1000 个念头也报得出 c3-b、c3-d 的求新。c3 自己的日志从 28 处变成 39 处。
2. **`to_keeper` 没有测试钉住。** 把 `http_api`、`read_web` 标成 `to_keeper`，原来整套测试照过。加了两条：真工具箱里只有 `request_account` 是；通用接口发出去的正文写了“冒充人类”照旧被关键词拦下。实现没动。
3. **走马灯再写一次又没写出来，头一次写下的会丢**（审查标的是小问题；临终留下的后悔和结局会丢、进不了下一代的草稿，按后果修了）。第二次写出了正文才换。
4. **“认真做能持平”和回放不符**（同上，按“对 Kris 说的话不实”修了）。一天的活全接、六成付钱挣 $0.47–0.50，挣不回 $0.60 的房租，都付钱才够；c3 每天净亏两到四毛。四处文字改了，测试改成钉住这层关系。

体检那个提交审查者没做突变检查，这里补做了二十来处，三处抓不住，补了测试。

**没有改、要 Kris 定的：**

- **求新这笔账。** 审查指出“原因是量”不全：根子是门槛的位置。敏感 0.5 的个体，求新的缺口到 0.14–0.34 就够得上“新鲜”，成冲动要 0.35，那一下又把缺口减到 0 附近——只要日子里时不时有新东西，缺口就到不了冲动的线。谁响谁不响主要由“敏感”定（敏感 0.2：58–86%；0.5：3–30%；0.65 以上：0–14%）。只调一次减多少救不了（0.25 / 0.1 / 0.05 没有一个取值让四条命都落在 10%–70%）。这一轮没有动：回放按“做法不变”算，而 c3 的做法正是旧账逼出来的，照着它调出来的数没有意义；体检现在第一段就报得出来。
- **“新鲜”有多强看它有多闷（上面第 1 条）。** 它没有做到当时说的事：改之前 c3-b 的求新是 0%，改之后还是 0%（中位 0.03 → 0.16）。它带来的：c3-c 求新顶着 52% → 5%（好）；c3-d 求新成了冲动 52% → 3%、c3-a 31% → 17%（更不响）；c3-c 胜任顶着 16% → 27%（闷的个体做成的事更容易被算成“新鲜”而不算做成）。留着的理由：不改的话钱调紧以后每单生意的评语都按生存的缺口算成“新鲜”；语义上也是原来注释写的意思。它和上一条是同一笔账，一起定。
- **心事的热度也是按次数记的**（`selfhood.py`：同一类事每失败一次 +0.15，项目每动一次 +0.1，不看有没有感觉；不是这条分支引入的）。c3 里项目那件心事 41–68% 的时刻顶在 0.95 以上，它还是“有没有感觉”的一个输入。没有加进体检：加了它在下一批必报，而这一轮不修它，“都正常再放开”那道闸就一直关着。和“每件有感觉的事都让它绷紧”一起排在下一轮，那时连体检的线一起加。

**搁置的小问题：** 0.3.3 时记过 `config_ignored` 的命升级后会再记一次；超过 2 MB 的页面读到截断处身体说“读到头了”；一页读完的短页面一天之内再打开拿到的是留着的那份、身体没说；跳转后的网址里带 `api_key` 这类词时“这页没完”的尾注被整行滤掉；分页按字切、过滤按行，被滤掉的那一行的后半行会出现在下一页；op 写在花括号里又跟了话时，没动成给的例子是 `start` 不是它写的那个 op；两处测试偏松（`RESULT_TAIL`、`novelty_pinned` 的夹具）；“已经不在了的活：市场上没有这个编号”这个叫法；“一字不差”只比结果的前 300 个字；gen1 两条 0.2.x 的命在汇总里“活了 20791 天”。

