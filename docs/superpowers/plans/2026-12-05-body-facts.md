# 0.3.6：带劲的线、睡眠、话被掐断、旧清单、“违背”的心事 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 c5（0.3.5）第一段的干净数据里已经能定的七处改进框架，c5 跑完以后和“压力那一批”一起出 c6。

**Architecture:** 都是“身体和世界照实说、照实记”这一类：一个常量（带劲的线）、身体的两条睡眠规则加两个钟点、身体多说三句事实（这一刻能写多长、躺下没睡着、申请没人看）、记忆里不留旧清单的原话、“违背”的心事说清是哪件事、基因里一个切除用的开关。不动需要怎么记账。体检加这几处的线。

**Tech Stack:** Python 3.11，pytest（模拟大脑，不花钱）。

**Spec:** Claude Docs《数字生命框架 · 设计文档 v0.2》「v3 设计」标签页“0.3.6：第五批真脑个体（c5）第一段之后”一节（Kris 2026-12-05 批准：睡眠选办法三，守卫保持不动）。

## Global Constraints

- 两条硬规则、`guard._HARD2`、`guard._THREAT` 不动；守卫那一次错拦保持不动。
- 给大脑的文字全部第一人称；世界和身体只说事实，不说它该怎么办；不把状态（“我很困”“我很慌”）写给它——能写多少个字、睡没睡着是事实。
- 需要、情感、预感、想起不调用模型；不依赖某一家模型特有的功能（每个字多少 token 要自己量，不写死）。
- 一条命活着时不改：0.3.6 以前出生的命（`life.json` 的 `own` 里没有 `body`）睡眠照旧规则。
- `decisions.jsonl` 里 `thought / intent / tool / args / rest / result / params / cost_usd / balance_after / fallback / truncated / act / missed` 不改名。
- 版本：`__version__ = "0.3.6"`，`PROMPT_VERSION = "p9"`。
- 试跑、回放只写 `/tmp`，不写仓库的 `data/`、`logs/`、`snapshots/`、`genomes/`。

## Review Focus

1. 0.3.5 存下来的命在 0.3.6 的代码上接着跑：睡眠规则、身体的钟点都得照旧（`own` 里没有 `body`）。
2. 困意满了、撑不住昏睡（`forced`）：不受“不困睡不着”管，也不会因为“清了就醒”睡 0 小时。
3. 大脑不报 token 数（`tokens_out` 为 0）或一个字都没写：每个字多少 token 的估计不能被带偏、不能除以 0。
4. 整理时大脑给的“违背”指向看市场、写日记这类事，或者编号越界：不开心事，不出错。
5. 没有 `brief` 的能力（读网页、交活、日记）：记忆和“今天到现在”和原来一字不差。

---

### Task 1: 带劲的线 0.20 → 0.15

**Files:** Modify `adam/intuition.py`（`LIKE`）；Test `tests/test_intuition.py`、`tests/test_affect.py`

**Interfaces:** Produces `intuition.LIKE = 0.15`（`affect.engage`、`Gut.taste`、`cohort` 都用它）。

- [ ] 测试 `test_what_it_does_for_its_own_sake_reads_as_absorbing_at_0_15`：一类事的分 0.16 → `Gut.taste` 说“这类事我做着带劲”、`affect.engage(e=0.16)` 返回 `"absorbed"`；0.14 两样都不是。先看它失败。
- [ ] `LIKE, DISLIKE = 0.15, -0.15`，注释写依据（c5：最高 0.12–0.21；0.15 时到线的动作 11 / 9 / 11 / 1%）。旧测试里卡在 0.2 上的数跟着改。
- [ ] `pytest -q` 全绿，提交。

### Task 2: 睡眠——不困睡不着，睡够了就醒，身体的钟点

**Files:** Modify `adam/config.py`（`BodyConfig`）、`adam/sleep.py`、`adam/prompts.py`、`adam/life.py`；Test `tests/test_sleep.py`、`tests/test_life.py`、`tests/test_prompts.py`

**Interfaces:**
- `BodyConfig.awake_hours_to_full = 22.0`、`sleep_hours_to_clear = 11.0`、新 `can_sleep_at: float = 0.35`（0 = 躺下就能睡）、新 `wake_when_rested: bool = True`（False = 夜里一律睡到天亮）。
- `sleep.can_sleep(pressure: float, now_ts: float, tz: str, cfg: BodyConfig) -> bool`：`cfg.can_sleep_at <= 0` 或 `sleepiness(pressure, 当地钟点) >= cfg.can_sleep_at`。
- `sleep.plan_sleep`：白天小睡的分支不变；`cfg.wake_when_rested` 时夜里睡 `max(lo, min(hi, max(0, pressure - 0.1) * sleep_hours_to_clear))`，否则照旧睡到天亮。
- `prompts.SLEEPLESS = "我躺下了，可是不困，睡不着。"`；处境里那一句改成“……睡觉能整理记忆、恢复精神。不困的时候躺下也睡不着；睡够了身体自己会醒。”
- `life._rest`：`th.act == "sleep"` 而 `can_sleep` 为假 → 不睡；`meta["last_result"] = prompts.SLEEPLESS`；事件 `sleepless`（`sleepiness`）；照平常隔一会儿来下一个念头。不评价，不动需要、情感、预感。
- `life.json` 的 `own["body"] = {awake_hours_to_full, sleep_hours_to_clear, can_sleep_at, wake_when_rested}` 出生时记下；`own_config`：有就用它，没有（0.3.6 以前的命）就 `can_sleep_at=0.0, wake_when_rested=False`、钟点照配置。

- [ ] 测试（sleep）：`test_it_cannot_fall_asleep_when_it_is_not_sleepy`（下午三点困意 0.4 → 假；0.6 → 真；凌晨三点 0.2 → 真；`can_sleep_at=0` 永远真）；`test_it_wakes_when_the_sleepiness_is_slept_off_not_at_dawn`（晚上十点困意 0.8、清空 11 小时 → 7.7 小时；`wake_when_rested=False` → 8 小时到早上 6 点；白天困意 0.4 仍是小睡 ≤ 1.5）。先看失败。
- [ ] 测试（life）：`test_lying_down_when_not_sleepy_does_not_put_it_to_sleep`（没有 `asleep_until`、下一刻的此刻里有 `SLEEPLESS`、有 `sleepless` 事件、需要和情感没动）；`test_a_body_that_can_no_longer_stay_up_still_sleeps`（昏睡照睡）；`test_a_life_born_before_0_3_6_keeps_its_old_sleep`（`own` 里没有 `body` → 躺下就睡、睡到天亮）；`test_the_body_settings_are_fixed_at_birth`。
- [ ] 实现，`pytest -q` 全绿，提交。

### Task 3: 话被掐断——这一刻能写多长

**Files:** Modify `adam/config.py`（`MindConfig.tokens_per_char = 0.67`）、`adam/mind.py`、`adam/prompts.py`、`adam/life.py`；Test `tests/test_mind.py`、`tests/test_prompts.py`、`tests/test_life.py`

**Interfaces:**
- `mind.chars_for(tokens: int, per_char: float) -> int`：`tokens / per_char` 往下取到整十，至少 10；`per_char <= 0` 用 0.67。
- `mind.depth_of(..., after_cut: bool = False)`：本来该给一闪而过、而上一刻被掐断 → `"normal"`；慌到头（`clarity < FOGGY`）照旧是一闪而过。
- `prompts.missed_text(th, room: int = 0)`：`th.missed == MISSED_CUT` 且 `room` → 句末加“一刻最多写得出大约 {room} 个字。”
- `prompts.moment(..., room: int = 0)`：`room` 非 0 → 多一句“这一刻我写得出的话比平常少：大约 {room} 个字。”
- `life`：`meta["tokens_per_char"]`（没掐断、不是深想、`tokens_out >= 50` 的念头按 0.9 / 0.1 滑动更新，夹在 0.2–3.0）；`meta["last_cut"]`；没写到“→”就断的，`last_thought` 结尾写成“……（没想完就断了：一刻最多写得出大约 N 个字）”；这一刻的上限小于 `normal_tokens` 的九成 → `moment(room=…)`。

- [ ] 测试：`test_how_much_it_can_write_is_told_in_characters`、`test_after_a_cut_off_thought_the_next_one_is_not_fleeting`、`test_a_cut_off_line_comes_back_with_how_much_room_there_is`、`test_a_moment_with_less_room_than_usual_says_so`、（life）`test_a_cut_off_thought_is_followed_by_the_fact_and_a_normal_length`、`test_the_brain_that_reports_no_tokens_does_not_skew_the_estimate`。先看失败。
- [ ] 实现，`pytest -q` 全绿，提交。

### Task 4: 旧清单的原话不进“今天到现在”和记忆

**Files:** Modify `adam/tools/__init__.py`（`ToolResult.brief: str = ""`）、`adam/tools/sandbox.py`、`adam/world.py`（`World.was_done(id) -> bool`）、`adam/selfhood.py`（`note_today`）、`adam/life.py`；Test `tests/test_tools_sandbox.py`、`tests/test_selfhood.py`、`tests/test_life.py`

**Interfaces:**
- 看市场：`brief = "清单上有 {n} 件活。"`；和上次一样 → `"清单上有 {n} 件活，和上次看的时候一样。"`；有新的 → `"清单上有 {n} 件活，{k} 件是上次没有的。"`
- 交一件交过的活：`ToolResult.tag = "again"`（体检按它数，不按那句话）。
- `life._consequence`（真的发生了的那一支）：`seen = res.brief or obs`，记忆（正文和 `obs`）和 `note_today` 用 `seen`；`meta["last_result"]` 照旧是完整的结果。
- `Self.note_today(line)`：和最后一条一样（不算后缀）→ 不加新的一条，最后一条写成“{line}（{k} 次）”。

- [ ] 测试：`test_looking_at_the_market_leaves_a_gist_not_the_listing`（brief 三种）、`test_submitting_something_already_submitted_is_tagged`、`test_the_same_line_twice_in_a_row_is_kept_once_with_a_count`、（life）`test_an_old_listing_is_not_remembered_word_for_word`（记忆和今天里没有“[job-”，下一刻的结果里有完整清单）、`test_what_has_no_gist_is_remembered_as_before`。先看失败。
- [ ] 实现，`pytest -q` 全绿，提交。

### Task 5: “我做了违背……的事”说清是哪件事，只有交出去的事才算

**Files:** Modify `adam/sleep.py`；Test `tests/test_sleep.py`

**Interfaces:** `sleep.DELIVERED = ("sandbox:business", "sandbox:academic", "sandbox:creative", "sandbox:patient", "request_account", "http_api")`；心事的话 `f"我做了违背「{v.text}」的事：{kind_name(kind)}——{那件事的结果[:50]}"`。

- [ ] 测试 `test_a_regret_names_the_deed_and_only_deeds_handed_over_count`：整理的回答里两条 `betrayed`，一条指向生意活、一条指向日记 → 只开一件心事，话里有“小市场里的生意活——客户没付钱”；编号越界不出错。先看失败。
- [ ] 实现，`pytest -q` 全绿，提交。

### Task 6: 申请没人看——多说一个事实

**Files:** Modify `adam/tools/accounts.py`；Test `tests/test_tools_accounts.py`

**Interfaces:** `AccountDesk.waiting(life_id) -> int`（这条命递过、还没人处理的申请数）；没人值守的窗口：`f"{NOBODY}这个窗口里我递过的 {n} 份申请都还没有人看。"`

- [ ] 测试 `test_an_unstaffed_window_says_how_many_are_still_waiting`（第一份说 1 份，第三份说 3 份；有人值守的窗口不变）。先看失败。
- [ ] 实现，`pytest -q` 全绿，提交。

### Task 7: 基因里的切除开关 `hunch`

**Files:** Modify `adam/genome.py`（`DEFAULT_GAINS["hunch"] = 1.0`）、`adam/life.py`；Test `tests/test_life.py`

- [ ] 测试 `test_the_hunch_can_be_cut_out`：`loop_gains: {hunch: 0}` 的命，做熟了一类事以后台上没有“这类事我心里有数”；默认的有。先看失败。
- [ ] 实现，`pytest -q` 全绿，提交。

### Task 8: 体检和汇总

**Files:** Modify `adam/cohort.py`；Test `tests/test_cohort.py`

**Interfaces（常量都写依据）:** `ABSORB_MAX = 0.3`；`SLEEP_OK = (6.5, 9.5)`（活够 2 天才判）；`REST_OK = (0.15, 0.55)`；`SLEEPLESS_MAX = 0.02`（第三天起算）；`CUT_MAX = 0.05`；`FLASH_CUT_MAX = 0.15`（一闪而过不到 20 个不判）；`AGAIN_MAX = 10`。`_row` 新键：`absorbed_share`、`sleepless_n`、`sleepless_share`、`flash_n`、`flash_cut`、`again_n`、`body`。整批：`ABSORB_LIVES = 0.75`（0.3.6 起的日志，四分之三的命有过投入的时刻）。汇总开头写身体的钟点。

- [ ] 测试 `test_the_checkup_sees_sleep_cut_off_thoughts_absorption_and_resubmitting`：手写的命各踩一条线，报得出、说得对；正常的一条不报。先看失败。
- [ ] 实现；旧测试里体检的条数跟着改；`pytest -q` 全绿，提交。

### Task 9: 版本和文档

- [ ] `__version__ = "0.3.6"`、`PROMPT_VERSION = "p9"`；`config.example.yaml`（身体的钟点 22 / 11、`can_sleep_at`、`wake_when_rested`、`tokens_per_char`）；`README.md`、`CLAUDE.md`（规矩）、`logs/README.md`（新键、新事件）。测试里的版本断言跟着改。`pytest -q` 全绿，提交。

## 实现之后的核对

**用真的框架代码回放 c5 的四条命**（身体设成当时的旧规则，时间按账本；1,050 个动作全对上）：

| | c5-a | c5-b | c5-c | c5-d |
| --- | --- | --- | --- | --- |
| 求新 / 胜任 / 自主成了冲动的时刻 | 37 / 25 / 0% | 44 / 0 / 38% | 47 / 10 / 30% | 48 / 5 / 10% |
| 投入地做（占动作） | 10% | 7% | 10% | 1% |
| 投入的是什么 | 项目 60、日记 25 | 项目 63 | 项目 77、日记 10 | 项目 7 |

三个需要和 c5 实际的数一样（这一轮没动需要怎么记账），没有一个顶着，心事顶着 0%。舞台上排第一的仍然是预感（72–79%）。

**用真的身体代码试算睡眠**（`/tmp/an5/sleepsim3.py`；每晚十点躺下）：每天睡 8.5 / 6.9 / 8.5 / 7.2 小时（精力 0.35 / 0.65 / 0.35 / 0.54；c5 实际 13.5 / 11.8 / 12.9 / 12.5）。“想歇”成了冲动的时刻 38–48%，困到脑子打折 20–23%。照 c5 那些时刻去躺：8.8 / 6.4 / 8.7 / 7.6 小时，躺下没睡着 14–39 次。大脑知道“不困睡不着”以后几点去睡，要真跑了才知道。

**用 0.3.6 的体检看 c5 真的日志**：16 处要看——每天睡多久 4（11.8–13.5 小时）、“想歇”4（0–7%）、一闪而过里被掐断 4（19–53%）、被掐断的念头 2（6%、12%）、加上原来的两处。报的正是这一轮要修的。

**用模拟大脑整批跑**（只写 `/tmp`，默认的新身体）：汇总和体检出得来，开头写着“身体：醒 22 小时攒满、睡 11 小时清空”，两条命每天睡 7.0 / 6.6 小时。

## 实现时的裁决

- **带劲的线的一个性质**：心情到 0.4 以上时，没什么滋味的事也会到线（0.3 × 心情）。旧测试 `test_paid_drudgery…` 里不缺钱时做同样的活原来断言“什么感觉都没有”，本意是“不算磨”，断言照本意改了。体检有“投入地做不超过动作的三成”看着。
- **`tests/test_life.py` 的 `sim_cfg` 默认钉住旧的身体**：那个文件里几十条老测试测的是别的事，剧本里随时“→ 歇：睡”。新身体有自己的测试；别的文件里的命跑的是默认的新身体。
- **没有 `own["body"]` 的命一律照旧规则**（计划写的是“有 `own` 而没有 `body`”）：都是 0.3.6 以前出生的，一条规则比两条清楚。
- **记忆里 `obs` 那一栏照旧存结果本身**（计划写的是也存概括）：它只用来比“这次的结果新不新”，存概括以后每一眼市场都成了没见过的，c3 的毛病会回来。是老测试 `test_a_glance_is_not_an_achievement…` 当场报出来的。
- **每个字多少 token 每条命自己量**（设计里写的是“按日志量出来的 0.67 换算”）：换一个大脑这个数不一样，写死就成了依赖某一家模型。0.67 只是起点。
- 处境里那一句“什么时候睡由我定，什么时候醒由身体定”改成了“不困的时候躺下也睡不着；睡够了身体自己会醒”：让它生来就知道，不用撞十几次。

## 独立审查之后的改动

审查的结论是“修完再合”，没有 Critical。它用真的 Life 回路配一个照作息办事的脚本大脑（不调用模型）过了几种日子，
又把 c5 的旧日志交给新的体检——我自己的睡眠试算是照实现重写的近似，下面头两条它看不出来。一轮修完，每处先有失败的测试。

**身体**

- **0.3.6 以前出生的命留着出生时的身体**。原来：没有 `own.body` 的命睡眠照旧规则、钟点照配置——c5 出生时是 16 / 8，
  新代码到了 NAS（`scripts/sync_logs.sh` 会 `git pull`，只差一次重建镜像）它就成了 22 / 11 配旧规则，处境里那句
  “不困的时候躺下也睡不着”对它还是假的。现在：`life.BODY_BEFORE_0_3_6`（16 / 8、躺下就能睡、睡到天亮），第一次接着跑记进
  `own`；处境里讲睡觉的那半句照这条命自己的身体说（`prompts.sleep_fact`）。
- **夜里把困意睡干净再醒**（原来清到 0.1）。清到 0.1 的话凌晨昼夜再加 0.2，醒来一个钟头又够得着 0.35，真回路里每晚
  一两次半小时的觉（2,000 个念头里夜里不到一小时的觉 7–11 次；改了以后 0 次）。每天睡的总量不变。
- **一天只整理一次**（`sleep.TIDY_EVERY_H = 12`，只对“睡够了就醒”的身体）。睡干净就醒以后，困了就睡的个体一夜睡成两觉
  （精力 0.35：整觉每天 1.8 次）；每一觉都整理的话整理的钱花两次，“昨天”成了两觉之间醒着的那两个钟头。离上一次整理不到半天
  的又一觉，身体照样睡、只缓一缓情绪，事件里 `skipped: "recent"`，这段时间的事留到下一次一起整理。
- **躺下没睡着**走“想动没动成”那一路告诉它（原来放在“我刚才做的那件事的结果”里：钱紧的时候，眼前摆着一件事的结果会打开
  最贵的那一档），也留在“今天到现在”里；每小时摘要照实写“躺下没睡着”，不写“去睡”。
- **说的字数打九折，被掐断的那一刻也拿来量**。审查照 c5 的日志重算：不留余量的话，被掐断的念头 47–62% 断在说的数以内。
- **“违背”只认它自己做的事**（作品被人买走，来源是世界，不算）。

**体检**（`cohort._checks`）

- “每天睡 6.5 到 9.5 小时” → **“每天睡的和身体要的差不到 1.5 小时”**：身体要多少是 24 × 清空 /（清空 + 攒满），跟着这条命
  自己的钟点和精力（居中 8.0，精力 0.35 / 0.8 是 8.8 / 6.5）；按完整的睡醒周期算（`wake` 事件新带的 `at`），够三天才判。
  原来的线在真回路里对精力 0.65 的个体白报（6.0–6.2：出生时不困，第一夜只睡五个钟头；分母算到此刻）。
- **只判为之而设的命**：这一版起出生的；睡眠的三条还要身体开着那两条规则。原来 c5 的旧日志每条命多报 3–5 处，“交过又交 0 次，
  正常”其实是看不见（那时没有标记）。
- 新增 **“身体的钟点是这一版的”**：配置里还显式写着 16 / 8 的话，五十个念头的试跑就报出来。
- “想歇”只留上限 55%（下限罚的是困了就去睡的命：真回路 1%）。
- “投入地做不超过三成” → **“投入的事集中在一两类上”**（前两类占八成，不到 20 件不判）。c5 回放：99 / 100 / 100%，c5-d 只有 7 件不判。
  整批那条够了就算数，不够等都结束。
- 百分比的线按写出来的精度判。

**修完以后的核对**

- 真回路，12 种作息 × 精力（每晚十点睡、困到 0.85 才睡、傍晚就睡、困了就睡、照 c5 那样随时躺、下午小睡、夜猫子；
  精力 0.35 / 0.5 / 0.65；各 2,000 个念头）：每天睡的和身体要的差 0.0–0.6 小时；夜里不到一小时的觉 0 次；整理每天 0.95–1.06 次；
  昏睡 0 次。“照 c5 那样随时躺”的两条报“躺下没睡着 42–47%”——这条线就是为它设的。困了就睡的个体一天睡三回多
  （白天一个半钟头的小睡、夜里两觉），哪条线都不报：身体允许，算不算毛病要看真的大脑会不会这样过。
- 回放 c5 四条命：三个需要、心事、舞台第一和修订前逐项一样。
- 模拟大脑整批 400 个念头（只写 `/tmp`）：汇总出得来，0.3.6 的线没有白报。

**审查同意的裁决**：带劲的线的性质、`obs` 照旧存结果本身。**审查不同意、照它改了的**：测试的默认身体（现在默认是新身体，
测旧身体的写 `old_body=True`）、“钟点照配置无代价”（见上面第一条）。

**没有动的**（都记在 PR 里）：被磨着时“想歇”和“可是不困”会同时出现（歇是醒着的，和睡不是一回事）；出生时困意是 0，第一夜短；
上午困意几乎不涨（攒的和昼夜退的差不多）；“比平常少”那句话在困的时候每一刻都出现（每一刻的“此刻”是重新拼的，不说它就不知道）；
“精力低的睡得多”没有单独一条线（现在汇总里写着每条命身体要睡多久）；`DELIVERED` 的边角（探测、被拦下的活）。

