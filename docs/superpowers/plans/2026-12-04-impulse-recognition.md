# 身体要认得它的动作 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 大脑想动的时候，身体认得它实际的写法；认不出的时候，它下一刻知道自己没动成；这一项在汇总里看得到。

**Architecture:** 只改“冲动 → 身体”这一小段：`mind.parse_thought` 多认两种写法并说明没认出的原因；`life` 把“没动成”带到下一刻的此刻里（第一人称的一句话），并且不再把没被认出的那行箭头放回“刚才我在想”和记忆；`cohort` 和 `reports` 把这一项算出来、写出来。

**Tech Stack:** Python 3.11，pytest，模拟大脑。

**Spec:** Claude Docs《数字生命框架 · 设计文档 v0.2》「v3 设计」标签页的“第一批真脑数据之后：身体要认得它的动作”一节（Kris 2026-12-04 同意）。

## Global Constraints

- 给大脑的文字全部第一人称；框架不替它选行动。新加的那句话只说“没动成、为什么、我写的是什么”，不说该怎么做。
- 不猜：参数写成 `op=look`、`do id: … content: …`、没写完的 JSON，一律不照着做。被长度上限截断的最后一行箭头，照旧不做。
- 没动成不算一次失败：不动情感、需要、预感。
- `decisions.jsonl` 里 `thought / intent / tool / args / rest / result / params / cost_usd / balance_after / fallback / truncated` 这些键不改名；新加的键是 `missed`。
- 框架版本 0.3.2，提示词版本 p6（此刻里多了一句话）。
- 旧日志没有 `missed` 这个键：汇总和尸检用“`fallback` 为真、`act` 为空”来算，新旧日志都能算。

## Review Focus

1. 省了“做：”的写法被认了以后，会不会把不是冲动的一行当成动作：念头里出现“→ sandbox 那边我还没看”这样的话（后面不是参数）不能被执行（Task 1 的 `test_a_capability_name_with_prose_is_not_executed`）。
2. 一刻里写了不止一行箭头：只看第一行。第一行认得出就做它，后面的不做，并且下一刻告诉它“后面那一行没有做”；第一行认不出，这一刻就没动成，后面的也不做（c1 里这种情况 23 个，都是它想连做两件事）。不能出现“前一件悄悄没做、后一件做了”（Task 1 的 `test_only_the_first_arrow_line_counts_and_the_rest_is_reported`）。
3. 没动成之后睡了一整觉：醒来不能还带着昨天那句“没动成”（Task 1 的 `test_missed_is_said_once_and_not_after_a_night`）。
4. 只有一行箭头、别的什么都没写的念头，没动成时“刚才我在想”是空的：此刻里只剩“没动成”那一句，不能出现空的“刚才我在想：”（同上）。
5. 0.3.1 存下来的命接着跑（`life.json` 里没有新字段）不能出错（Task 1 的 `test_a_life_saved_before_this_resumes`）。

---

### Task 1: 身体认得它的写法；没动成时它知道

**Files:**
- Modify: `adam/mind.py`、`adam/prompts.py`、`adam/life.py`
- Test: `tests/test_thought.py`、`tests/test_life.py`

**Interfaces:**
- Produces:
  - `Thought.missed: str = ""`（没动成的原因，一句第一人称的短话；动成了或者只是想想时为空）、`Thought.line: str = ""`（它写的那一行，去掉首尾空白，最多 160 字）
  - `parse_thought(raw, specs, truncated=False)`：箭头后第一个词是 `specs` 里的能力名时，等同写了“做：”；“歇”后面直接写时长（`10 分钟`、`2小时`、`等 5 分钟`）都认。认不出想做什么的箭头行、不存在的能力、认不出的参数、没写完就断了的那一行，都设 `fallback=True`、`act=None`、`missed`、`line`，`text` 里不带任何箭头行。
  - `prompts.moment(..., missed: str = "")`：有 `missed` 时在“刚才我在想”之后多一段。
  - `life.meta["last_missed"]`：下一刻用完就清空；睡了整觉醒来也清空。
  - `decisions.jsonl` 多一个键 `missed`。

- [ ] **Step 1: 写失败的测试**（样例都取自 c1 的真实日志）

```python
# tests/test_thought.py
def test_capability_name_right_after_the_arrow(tmp_path):
    s = specs(tmp_path)
    t = parse_thought('先看一眼。\n\n→ sandbox {"op":"look"}', s)
    assert (t.act, t.tool, t.args, t.fallback, t.missed) == ("do", "sandbox", {"op": "look"}, False, "")
    assert t.text == "先看一眼。"
    assert parse_thought('→ sandbox：{"op": "do", "id": "hold-125", "content": "节日问候卡"}', s).args["id"] == "hold-125"
    assert parse_thought('→ read_web：{"url":"https://en.wikipedia.org/wiki/Cloud_storage"}', s).tool == "read_web"
    t = parse_thought("→ diary：把线和模对完了。", s)                       # 只有一个参数的能力，可以直接写内容
    assert (t.tool, t.args) == ("diary", {"text": "把线和模对完了。"})
    t = parse_thought('→ project {"op":"note","name":"蜂巢笔记",\n"note":"第一则"}', s)   # JSON 写到了下一行
    assert t.tool == "project" and t.args["note"] == "第一则"
    assert parse_thought('**→ sandbox {"op":"look"}**', s).tool == "sandbox"

def test_rest_with_just_a_length(tmp_path):
    s = specs(tmp_path)
    assert (parse_thought("→ 歇：10 分钟", s).act, parse_thought("→ 歇：10 分钟", s).minutes) == ("wait", 10.0)
    assert parse_thought("→ 歇：2小时", s).minutes == 120.0 and parse_thought("→ 歇 等 5 分钟", s).minutes == 5.0
    t = parse_thought("→ 歇：3", s)                                          # 没写单位：不猜
    assert t.act is None and t.fallback and "多久" in t.missed

def test_what_it_cannot_read_is_not_done_and_says_why(tmp_path):
    s = specs(tmp_path)
    cases = [("→ sandbox：op=look", "认得的样子"), ("→ sandbox look", "认得的样子"),
             ("→ 做：sandbox do id: hold-125 content: 节日问候卡，温润得体", "认得的样子"),
             ("→ 去小市场看看：look", "认得的样子"), ("→ look（看看市场现在有什么活）", "认得的样子"),
             ('→ 做：send_email {"to": "a@b.c"}', "send_email"), ("→ 想起：", "想起什么"), ("→ 放下", "放下哪"),
             ('→ sandbox {"op": "do", "id": "create", "content": "《给一台', "认得的样子")]
    for raw, why in cases:
        t = parse_thought("我想动一下。\n\n" + raw + "\n\n（等结果回来。）", s)
        assert t.act is None and t.tool == "" and t.fallback and why in t.missed, raw
        assert t.line == raw and "→" not in t.text and t.text.startswith("我想动一下。") and "等结果回来" in t.text, raw
    bare = parse_thought("→ sandbox look", s)
    assert bare.text == "" and bare.line == "→ sandbox look"
    cut = parse_thought('写完了，交。\n→ sandbox {"op": "do", "id": "hold-208", "content": "别在跑步机上', s, truncated=True)
    assert cut.act is None and cut.fallback and "断了" in cut.missed and cut.text == "写完了，交。"
    assert len(parse_thought("→ sandbox " + "很长" * 400, s).line) <= 160
    for fine in ("今天有点闷。", '→ 做：sandbox {"op": "look"}', "→ 歇：睡"):
        assert parse_thought(fine, s).missed == "" and parse_thought(fine, s).line == ""

def test_a_capability_name_with_prose_is_not_executed(tmp_path):
    s = specs(tmp_path)
    t = parse_thought("→ sandbox 那边我还没看，先想想。", s)                  # 多个参数的能力，后面不是参数：不做
    assert t.act is None and t.fallback and t.missed
    t = parse_thought("我发现规律是 3 → 7 → 11。\n这说明 → sandbox 才是关键。", s)   # 不在行首：只是话
    assert t.act is None and not t.fallback and t.missed == ""
    assert parse_thought("→ Sandbox look", s).act is None                     # 不是我有的能力名（大小写也算）

def test_only_the_first_arrow_line_counts_and_the_rest_is_reported(tmp_path):
    s = specs(tmp_path)
    t = parse_thought('交掉。\n→ sandbox {"op":"look"}\n→ diary：今天交了一单。', s)     # 第一行认得出：做它，后面那行没做
    assert (t.act, t.tool, t.extra, t.fallback) == ("do", "sandbox", True, False)
    assert "只动一下" in t.missed and t.line == "→ diary：今天交了一单。" and t.text == "交掉。"
    t = parse_thought("困了。\n→ sandbox look\n→ 歇：睡", s)                                # 第一行认不出：这一刻没动成，后面的也不做
    assert t.act is None and t.fallback and t.line == "→ sandbox look" and t.text == "困了。"
```

```python
# tests/test_life.py
def test_the_capability_name_alone_moves_the_body(tmp_path):
    client = Script(['看一眼。\n\n→ sandbox {"op":"look"}', "嗯。"])
    life = born(tmp_path, client, "M1")
    life.run(max_steps=2)
    d = decisions(life)
    assert (d[0]["act"], d[0]["tool"], d[0]["fallback"], d[0]["missed"]) == ("do", "sandbox", False, "")
    assert d[0]["result"]["activity"] == "sandbox:look" and "我刚才做的那件事的结果" in thoughts(client)[1].prompt

def test_missed_is_said_once_and_not_after_a_night(tmp_path):
    client = Script(["先看看市场。\n\n→ sandbox look", "→ sandbox：op=look", "嗯。", "嗯。"])
    life = born(tmp_path, client, "M2")
    life.run(max_steps=3)
    p = [c.prompt for c in thoughts(client)]
    assert "我刚才想动，但没动成" in p[1] and "什么都没发生" in p[1] and "我写的是：→ sandbox look" in p[1]
    assert "刚才我在想：先看看市场。" in p[1] and "刚才我在想：先看看市场。\n\n→" not in p[1]      # 那行箭头不再跟着回来
    assert "我写的是：→ sandbox：op=look" in p[2] and "刚才我在想" not in p[2]                    # 只有一行箭头的念头：没有空的“刚才我在想：”
    d = decisions(life)
    assert d[0]["missed"] and d[0]["fallback"] and d[0]["act"] is None and d[2]["missed"] == ""
    assert not any("→ sandbox" in e["text"] for e in life.memory.recent(20))                        # 记忆里也不带那行
    life.run(max_steps=1)
    assert "没动成" not in thoughts(client)[3].prompt                                               # 只说一次
    # 没动成之后睡了一整觉：醒来不带着昨天那句
    night = Script(["→ sandbox look", "困了。\n→ 歇：睡", "嗯。"], other={"consolidate": dict(DAY_JSON)})
    life = born(tmp_path / "n", night, "M3", clock=FakeClock(SIM_START + 13 * 3600))
    life.run(max_steps=3)
    assert "没动成" in thoughts(night)[1].prompt and "没动成" not in thoughts(night)[2].prompt
    # 没动成不算一次失败：需要和情感不因此变化（只按时间走）
    quiet = born(tmp_path / "q", Script(["嗯。", "嗯。"]), "M4"); quiet.run(max_steps=2)
    missed = born(tmp_path / "m", Script(["→ sandbox look", "嗯。"]), "M5"); missed.run(max_steps=2)
    assert decisions(missed)[1]["needs"] == decisions(quiet)[1]["needs"]
    assert decisions(missed)[1]["affect"] == decisions(quiet)[1]["affect"]

def test_a_life_saved_before_this_resumes(tmp_path):
    cfg = sim_cfg(tmp_path)
    life = born(tmp_path, Script(["嗯。"]), "M6", cfg=cfg); life.run(max_steps=1)
    meta = json.loads((life.data_dir / "life.json").read_text(encoding="utf-8"))
    meta.pop("last_missed", None)
    (life.data_dir / "life.json").write_text(json.dumps(meta), encoding="utf-8")
    again = Life.resume("M6", cfg, client=Script(["嗯。"]))
    assert again.run(max_steps=1) == "paused"
```

- [ ] **Step 2: 跑测试，确认失败**
- [ ] **Step 3: 实现**
  - `_IMPULSE` 只匹配“认得出动词”的行；另加“箭头后第一个词是能力名”的判断（能力名来自 `specs`）。认得出的行里取第一行做冲动；一行都认不出但有箭头行时，取第一行箭头作为 `line`，按原因设 `missed`。
  - 原因的话（常量，放在 `prompts.py`，第一人称）：认不出想做什么 / 参数认不出 → “那一行我没写成身体认得的样子”；不存在的能力 → “我没有“{name}”这样东西”；想起、放下没写内容 → “我没写想起什么” / “我没写放下哪件事”；歇认不出多久 → “我没写清楚歇多久”；截断 → “那一行没写完就断了”。
  - `prompts.moment`：`我刚才想动，但没动成——{missed}，什么都没发生。我写的是：{line}`。
  - `life`：`meta["last_missed"]` 存这句话；`_moment` 里读出来传给 `prompts.moment` 后清空；整觉醒来清空；`_log_moment` 写 `missed`。
- [ ] **Step 4: 跑测试，确认通过**；全套测试通过。
- [ ] **Step 5: Commit** `身体认得省了“做：”的写法；没动成时它下一刻知道`

---

### Task 2: 汇总和尸检看得到；文档；版本

**Files:**
- Modify: `adam/cohort.py`、`adam/reports.py`、`adam/__init__.py`、`pyproject.toml`、`README.md`、`CLAUDE.md`、`logs/README.md`
- Test: `tests/test_cohort.py`、`tests/test_reports.py`（或现有测尸检的文件）、`tests/test_cli.py`、版本测试

**Interfaces:**
- Consumes: Task 1 的 `fallback` / `act` / `missed`。
- Produces: 汇总每行多 `missed`（想动没动成占念头的比例，0…1，三位小数）、`missed_run`（最长连着几次）；`汇总.md` 的“脑子怎么转”多两列“想动没动成”“最长连着几次”；尸检那一行改成“想动没动成 N 次”。

- [ ] **Step 1: 写失败的测试** —— 在 `test_every_number_in_the_summary_comes_from_the_right_place` 的手写日志里：4 个念头中第 2 个 `fallback` 且 `act` 为空、第 4 个 `fallback` 但 `act` 是 `do`（动成了，只是多写了一行）→ `missed == 0.25`、`missed_run == 1`；再加一组连着 3 个没动成的 → `missed_run == 3`。`汇总.md` 里有“想动没动成”和“25%”。尸检测试：有 2 个没动成的念头 → 文字里是“想动没动成 2 次”，没有“模型输出坏掉”。版本测试改成 0.3.2 / p6。文档测试：README 里有“想动没动成”和 `--max-steps 50`。
- [ ] **Step 2: 跑测试，确认失败**
- [ ] **Step 3: 实现**
- [ ] **Step 4: 跑测试，确认通过**
- [ ] **Step 5: Commit** `0.3.2：汇总和尸检里看得到“想动没动成”；文档`

验证（写在 `/tmp/`，不进仓库）：用 c1 四个个体的真实念头，把新的身体重新认一遍，报告认出来的比例（之前 31%）；用 c1 的日志重出汇总，看得到 60–68%。

---

## 独立审查之后的改动

一位没看过实现过程的审查者读了整个分支（5d6e401..68141ed），结论是“修正后可合并”：没有严重问题，两条重要的，十一条小的。下面是修正轮里改的（每一处都先有一个失败的测试）。

**身体还在猜（重要）。** 第一版只要那一行里某处有一个 `{…}` 就取出来照做：`→ sandbox op=do id=hold-94 content={"name": "拾光柜"}` 会把 `{"name": …}` 当成全部参数交上去；`→ read_web {"url": …} 不对——这是往外发东西的地址` 会照样去读；`→ sandbox`（什么都没写）会带着空参数去做。现在：
- 参数只认**紧跟在能力名后面**的一个 JSON 对象；这一行里对象没写完才接着拼下一行（拼进去的行不算念头）。
- 对象后面这一行只能剩收尾的标点（`。；，）*` 之类）；跟着话就不做。
- 能力要参数而什么都没写：不做，原因是“我没写要用它做什么”。
- 参数没写完话就断了：原因是“那一行没写完就断了”，那半截不放回“刚才我在想”。
- 能力名单独一行、JSON 另起一行：不拼（能力名那一行本身什么都没说）。

**日志里看不到它写了什么（重要）。** 0.3.2 起 `thought` 不带“→”行，而那一行原文哪里都没记。现在 `decisions.jsonl` 多一个 `missed_line`（全文，最多 2000 字）；没动成而且别的什么都没写时，`intent` 就是那一行的开头（尸检的“最后的几个念头”、每小时摘要的“最近的打算”不再是空白）。

**从“小问题”升上来改的**（每一条都会让它拿到不对的信息，或者改变它实际做的事）：
- 给它看的“我写的是：……”超过 160 字会截短，现在截短处标“……”（原来不标，它会以为自己只写了那么多）。
- 被截断而且只写了一行“→”的念头，下一刻不再出现空的“刚才我在想：……（没想完就断了）”。
- 同一行“→”写了两遍：就是做一次，不再告诉它“后面那行没做”（会引它再交一遍）。写了三行以上：引用第一行没做的，并说明“它后面还有 N 行，也没有做”。
- 没写“做：”而用了一样它没有的能力（`→ send_email {…}`）：原因是“我没有‘send_email’这样东西”，不再是笼统的“认不出”。
- 歇多久的单位 `h` 原来会匹配任何拉丁词的第一个字母（`→ 歇：5 hold 着` 会歇 5 小时）。现在单位必须是完整的词（h / hr / hrs / hour / hours / min / mins / minute / minutes，后面不跟拉丁字母；后面紧跟中文照认）。

**补的测试**（审查者做突变时活下来的）：没动成之后大脑出不来一次，恢复后那句话还在；小睡醒来仍然要说（只有整觉不提）；每小时摘要只数真的没动成的（动了但多写了一行的、一片空白的都不算）。

**措辞和文档**：汇总的说明改成“0.3.2 起，下一刻它会知道”（更早的批次没有被告知过）；每小时摘要的“输出出错 N 次”改成“想动没动成 N 次”；`mind.py` 开头的说明、`logs/README.md`（`missed_line`、`thought` 不带“→”行、`fallback` 事件）、`CLAUDE.md`（身体不猜到什么程度；摘要脚本现在也用 `act` / `missed`）。出生时 `life.json` 里就有 `last_missed`。

**计划里写错、实现没照做的一处**：Task 1 Step 3 写“`_moment` 里读出来之后清空”。实现是想完这一刻之后才换掉（大脑这一刻出不来的话，那句话要留到下一次）；现在有测试钉住。

**修正之后的重放**（c1 四个个体的 6,576 个真实念头，只读日志）：原来动了的 2,057 个（31%）→ 现在 5,604 个（85%）；没动成 750 个（11%），每一个下一刻都会被告知。比第一版的 89% 低，因为半句话的参数不再照着做（约 150 个），而且这次把“原来动了、现在不做”的也算进去了：旧身体做的是最后一行认得出的“→”，新身体只看第一行——原来动了的念头里，283 个现在做的是更早写的那一行（后面那行会被告知没做），68 个现在不做（第一行认不出，它会知道）。
