# v3 心智层 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把“它”从模型的一次次调用里搬进框架：需要、情感、预感、记忆、自我、此刻都由框架持有，大模型只把“此刻”接着想下去，换一个大脑它还是同一个个体。

**Architecture:** 外壳（钱包、时钟、工具、守卫、通知、日志、命令行、训练数据、运维脚本）不动。心智层重写：`needs / affect / intuition` 取代四根情绪条和兴趣模块；`memory` 改成阶段、日子、事件三级；`selfhood` 管在乎的东西、心事、人生故事；`workspace` 让候选内容按强度竞争进入“此刻”；`mind / prompts` 改成第一人称的内心加一行“→”冲动；`sleep` 改成两过程困意和整天的整理；`llm` 支持登记多个大脑并在两个念头之间切换。新模块先和旧模块并存，任务 9 一次切换并删掉旧的，所以每个任务结束时全套测试都是绿的。

**Tech Stack:** Python 3.11、sqlite3、httpx、PyYAML、pytest。不加新依赖。

**Spec:** Claude Docs「数字生命框架 · 设计文档 v0.2」的「v3 设计」标签页（https://claude.ai/artifact/JV28R665BhWR9p3ZTjNNup#8c34bcbf-763a），Kris 于 2026-12-03 批准。本计划是「计划一：心智层」；「计划二：验证工具」另起。

## Global Constraints

- 两条硬规则在 `adam/genome.py` 的 `HARD_RULES`，不能削弱；必须出现在给大脑的不变那一段里。
- 框架只决定什么浮上心头、身体什么时候撑不住；不加任何替它选行动的 if-else。需要只产生“想……”的冲动去争位置。
- 需要、情感、预感、想起，全部不调用模型。
- 给大脑的文字全部第一人称；不写“你是……”，不写性格描述；最外面只有一句：`把下面这一刻接着想下去。`
- 外部内容进入此刻、记忆、训练数据前先过 `sanitize_external`。
- 密钥不进日志、观察、提示词；`interest`/心智层任何模块都不碰钱包（只有 `life.py` 和 `mind.py` 调钱包）。
- 对外动作仍然全部经过 `Toolbox.run` → `check_outward`；不写注册账号、绕过验证码的工具。
- 版本 `0.3.0`，提示词 `p4`（任务 9 才改）。v0.1、v0.2 的命不能用 v3 接着跑（`OldLifeError`）。
- `decisions.jsonl` 保留 `thought / intent / tool / args / rest{kind,minutes} / result / params{thinking} / cost_usd / balance_after / fallback / time` 这些键（`scripts/ntfy_digest.py` 在用）。
- 设计里给了数的照设计：舞台 7 个位置；在乎的东西最多 5 条；心事取最热 3 件；淡化 3 天；整理最多 25 件、睡够 2 小时才整理；醒 16 小时攒满、睡 8 小时清空；最短睡 20 分钟、最长 12 小时；硬撑 4 小时昏睡；做完事 60 秒、没事 5 到 30 分钟；累计两次成为“我知道的事”；人生阶段约 7 天；沙盒种子钱 $5、房租每天 $0.30；真实世界 $100、$0.10、每月 $30 不变。
- 测试全部用模拟大脑和模拟时钟，不花钱，不联网。

## Review Focus

1. 大脑的输出不守格式：正文里夹着“A → B”这样的箭头、写了两行“→”、工具名不存在、参数不是 JSON。期望：只认行首“→ 做/想起/放下/歇”的第一行；认不出就当一个念头，记一笔 `fallback`，命继续。
2. 睡眠整理时大脑两次都给不出能解析的 JSON。期望：跳过这次整理，照常睡、照常醒，身体的恢复不受影响。
3. 机器停了很久（NAS 关机几天）再启动。期望：停机的时间不算它醒着；需要、心事、情感按上限封顶，不因为一个巨大的时间差爆掉或立刻昏睡。
4. 睡着或昏睡时进程重启。期望：按真实时间睡完剩下的部分，不重复整理，不重复扣房租。
5. 换脑换到一个配置里没有的名字，或者配置改了大脑名后重启。期望：前者不换、记一笔并通知；后者算一次换脑并记进日志；两种都不让命中断。

---

### Task 1: 地基（配置、状态、基因）

**Files:** Modify `adam/config.py`, `adam/state.py`, `adam/genome.py`；Test `tests/test_foundation.py`

**Interfaces — Produces:**
- `config.BodyConfig` 新增 `awake_hours_to_full=16.0, sleep_hours_to_clear=8.0, collapse_after_hours=4.0, min_sleep_minutes=20.0, max_sleep_hours=12.0, consolidate_after_hours=2.0`（旧字段先留着，任务 9 删）。
- `config.MindConfig(slots=7, flash_tokens=200, normal_tokens=600, deep_tokens=1500, thinking_extra_tokens=4000, idle_min_minutes=5.0, idle_max_minutes=30.0)`；`config.MemoryConfig(fade_after_days=3.0, max_day_events=25, chapter_every_days=7)`；`config.SelfConfig(max_values=5, top_concerns=3)`；`Config.mind / memory / self_`（yaml 键 `mind / memory / self`）。
- `config.WorldConfig` 新增 `sandbox_seed_usd=5.0, sandbox_rent_usd_per_day=0.30`；`config.effective_wallet(cfg) -> WalletConfig`（沙盒模式用这两个数，其余照 `cfg.wallet`）。
- `config.LLMConfig` 新增 `thinking_style="auto"`（`auto|none|deepseek|anthropic`）；`Config.brain: str = ""`、`Config.brains: dict = {}`；`config.brain_config(cfg, name: str | None = None) -> LLMConfig`（空名 = `cfg.llm`；未知名字抛 `KeyError`）；`config.brain_names(cfg) -> list[str]`（含 `"default"`）。
- `state.NEEDS = ("survival", "rest", "competence", "autonomy", "novelty")`；`state.Affect(valence=0.1, arousal=0.3, strain=0.0, word="")`；`state.Vitals(health=1.0, age=0, sleep_pressure=0.0, overtime_h=0.0)`；`state.Inner(vitals, affect, needs: dict)`，`to_dict / from_dict`，`Inner.fresh(genome)`。
- `genome.Genome.gut: dict = {}`（继承来的预感，默认空）。

- [ ] Step 1: 写失败的测试 `tests/test_foundation.py`：`test_new_config_defaults`（上面每个默认值）、`test_yaml_self_key_maps_to_self_`、`test_effective_wallet_sandbox_vs_real`（sandbox → 5.0 / 0.30；real → 100.0 / 0.10）、`test_brain_config_default_named_unknown`、`test_inner_roundtrip_and_fresh`（五个需要都在，往返相等）、`test_genome_gut_defaults_empty_and_loads`。
- [ ] Step 2: `pytest tests/test_foundation.py -q` → FAIL（ImportError）。
- [ ] Step 3: 实现。
- [ ] Step 4: `pytest -q` → 全绿。
- [ ] Step 5: Commit `v3: 配置、状态和基因的地基`。

### Task 2: 需要、情感、预感

**Files:** Create `adam/needs.py`, `adam/affect.py`, `adam/intuition.py`；Test `tests/test_needs.py`, `tests/test_affect.py`, `tests/test_intuition.py`

**Interfaces — Consumes:** `state.Inner / Affect / NEEDS`、`genome.Genome.t()/gain()`。**Produces:**
- `needs.Impulse(need, strength, text)`；`needs.IMPULSE_AT = 0.35`；`needs.passive(needs, g, hours, runway_days, sleepiness) -> None`；`needs.on_outcome(needs, g, *, ok, expected, novelty, repeated, self_initiated, blocked) -> None`；`needs.impulses(needs, g) -> list[Impulse]`（按强度降序，只有缺口 ≥ 0.35 的）；`needs.serves(kind) -> str | None`。
- `affect.Appraisal(strength, sign, word)`；`affect.appraise(*, g, ok, usd, burn_per_day, survival_gap, touched_gap, value_stake, expected, novelty, blocked, sleepiness) -> Appraisal`；`affect.unease(g, sleepiness) -> Appraisal`（做了擦边的事）；`affect.apply(a: Affect, ap: Appraisal) -> None`；`affect.settle(inner, g, hours) -> None`；`affect.mood_text(a) -> str`；`affect.BASELINE_AROUSAL = 0.3`。
- `intuition.Gut(table=None)`：`.expect(kind, g, survival_gap=0.0) -> float`、`.known(kind) -> float`、`.observe(kind, ok, usd, valence, g, tick) -> float`（返回意外程度）、`.feeling(kind, g) -> str | None`、`.to_dict()`、`Gut.inherit(table, share=0.5)`；`intuition.kind_of(tool, args, activity="") -> str`；`intuition.kind_name(kind) -> str`。

强度公式（设计：三样相乘）：`strength = sens × relevance × stakes × (0.15 + 0.85 × surprise) × 2.2`，封顶 1；`sens = (0.5 + 敏感) × 缺觉放大`；`relevance = 0.4 + 0.6 × 被碰到的缺口`；`stakes = max(0.08, min(1, 钱/每天开销/2) × (0.5 + 生存缺口), value_stake)`；`surprise = |预期 − 实际|`。预感：近的算得重（每次新观察把旧的乘 0.85，越意外乘得越小）；没做过的事用先验 `0.35 + 0.3 × 冒险`。

- [ ] Step 1: 写失败的测试：
  - needs：`test_survival_gap_follows_runway`（runway 14 → 0，7 → 0.5，0 → 1）、`test_rest_gap_is_sleepiness`、`test_failures_open_competence_and_uncertain_success_closes_it`、`test_blocked_opens_autonomy_self_initiated_closes_it`、`test_repetition_opens_novelty_new_things_close_it`、`test_curiosity_and_patience_change_rates`、`test_impulses_only_above_threshold_sorted`、`test_huge_time_gap_is_capped`（hours=500 后每个缺口 ≤ 1）。
  - affect：`test_small_loss_when_rich_is_nothing`（账上宽裕、丢 $0.04 → strength < 0.1）、`test_surprising_win_when_starving_is_strong`（> 0.5，sign +1）、`test_expected_failure_barely_moves`（expected 0.1、失败 → 比 expected 0.9 时小 4 倍以上）、`test_sensitivity_scales`、`test_blocked_feels_stifled`（word == "憋屈"）、`test_unease_scales_with_rule_sense`、`test_settle_returns_to_baseline_and_strain_costs_health`、`test_mood_text_has_no_digits`。
  - intuition：`test_three_failures_drop_expectation_and_feeling`（三次失败后 expect < 0.2，feeling 含“落空”）、`test_recent_weighs_more`、`test_surprise_speeds_learning`、`test_unknown_kind_prior_follows_risk`、`test_desperation_shifts_prior_under_pressure`、`test_roundtrip_and_inherit`、`test_kind_of`（sandbox 用 activity；read_web 用主机名；http_api 用 服务:方法）。
- [ ] Step 2: `pytest tests/test_needs.py tests/test_affect.py tests/test_intuition.py -q` → FAIL。
- [ ] Step 3: 实现三个模块。
- [ ] Step 4: `pytest -q` → 全绿。
- [ ] Step 5: Commit `v3: 需要、情感、预感`。

### Task 3: 记忆

**Files:** Modify `adam/memory.py`（新增 `Memory`，旧 `MemoryGraph` 留到任务 9）；Test `tests/test_memory_v3.py`

**Interfaces — Produces:**
- `memory.Recall(route, table, id, raw, text, ts, valence, intensity, score)`；`memory.when_text(ts, now_ts, tz) -> str`；`memory.lexical_similarity(query, texts, idf=None) -> list[float]`。
- `memory.Memory(db_path, tz="America/Toronto", born_ts=0.0, similarity=None)`：
  `day_of(ts) -> int`（出生那天是第 1 天，按当地日期）；
  `add_episode(text, ts, tick, kind="", valence=0.0, intensity=0.0, novelty=0.0, source="act", costly=False) -> int`；
  `novelty(text) -> float`；`episodes(day=None, since_ts=None) -> list[dict]`；
  `associate(cues, now_ts, mood=0.0, k=3, exclude=(), mood_gain=0.5) -> list[Recall]`；
  `by_kind(kinds, k=2) -> list[Recall]`；`deliberate(cue, now_ts, k=4) -> list[Recall]`；`wander(now_ts, rng) -> Recall | None`；
  `write_day(day, text, valence, ts)`；`days() -> list[dict]`；`write_chapter(title, text, day_start, day_end)`；`chapters() -> list[dict]`；
  `bump_knowledge(text, kind_tag, type_, tick, same_id=None) -> tuple[int, int]`；`knowledge(type_=None, known_only=False) -> list[dict]`（`known` = 累计 ≥ 2）；
  `fade(now_ts, after_days, keep_intensity) -> int`；`soften(factor, since_ts)`；
  `write_story(text, tick, day)`；`story() -> str`；`story_versions() -> list[dict]`；`stats() -> dict`；`close()`。
- `sanitize_external` 原样保留。

- [ ] Step 1: 写失败的测试：`test_day_of_uses_local_dates`、`test_when_text_and_mood_in_recall_text`（"（昨天下午，当时很沮丧）我…"）、`test_associate_skips_what_is_in_front_and_dedupes`、`test_rare_words_outweigh_boilerplate`、`test_by_kind_prefers_known_max_two`、`test_deliberate_searches_whole_life_including_days_and_chapters`、`test_wander_prefers_old_and_strong_none_when_empty`、`test_fade_blanks_old_weak_keeps_strong_and_day_summary`、`test_knowledge_counts_same_and_becomes_known_at_two`、`test_story_versions_are_kept`、`test_novelty_high_for_unseen_low_for_repeat`、`test_custom_similarity_is_used`、`test_old_memory_db_is_not_reused`（路径新文件 `memory3.db`）。
- [ ] Step 2: → FAIL。
- [ ] Step 3: 实现。相似度默认字面：按二元字切分，用语料里的出现次数算权重（少见的重），余弦式归一。
- [ ] Step 4: `pytest -q` → 全绿。
- [ ] Step 5: Commit `v3: 记忆改成阶段、日子、事件，四条想起的路`。

### Task 4: 自我

**Files:** Create `adam/selfhood.py`；Test `tests/test_selfhood.py`

**Interfaces — Consumes:** `config.SelfConfig`、`memory.lexical_similarity`、`genome.Genome`。**Produces:**
- `selfhood.Value(text, weight, born_day, seen_day, mentions, cost)`；`selfhood.Concern(id, text, kind, heat, source, born_tick, status="open")`。
- `selfhood.Self(data=None, cfg=SelfConfig())`：属性 `values / candidates / concerns / today`；
  `propose_value(text, day, costly=False, same_as=None) -> str`（返回 `candidate|promoted|reinforced`；两次睡眠提到，或一次带核实过的代价，才 promoted；最多 `max_values` 条，满了挤掉最轻的）；
  `fade_values(day) -> list[str]`；`stake(text) -> float`；
  `open_concern(text, kind, heat, source, tick) -> Concern`（同类的开着就加热，不重复开）；`resolve(kind, how="done") -> list[Concern]`；`drop(cue) -> Concern | None`；`cool(hours, g) -> list[Concern]`（返回淡掉的）；`hot(n=None) -> list[Concern]`；`sync_projects(projects, tick) -> list[Concern]`；
  `note_today(line)`；`new_day(yesterday_summary)`；`to_dict()`。

- [ ] Step 1: 写失败的测试：`test_value_needs_two_sleeps_or_a_verified_cost`、`test_values_capped_at_five_weakest_out`、`test_value_fades_when_not_lived`、`test_cost_adds_weight`、`test_failed_act_becomes_concern_and_success_resolves_it`、`test_same_kind_reheats_not_duplicates`、`test_obsession_slows_cooling_and_cold_ones_fade`、`test_drop_by_cue`、`test_projects_are_long_concerns`、`test_today_is_bounded_and_resets_with_yesterday_line`、`test_roundtrip`。
- [ ] Step 2: → FAIL。
- [ ] Step 3: 实现。
- [ ] Step 4: `pytest -q` → 全绿。
- [ ] Step 5: Commit `v3: 自我——在乎的东西、心事、今天`。

### Task 5: 此刻与念头

**Files:** Create `adam/workspace.py`；Modify `adam/prompts.py`（新增 v3 函数）、`adam/mind.py`（新增 `Thought / parse_thought / depth_of / tokens_for`）；Test `tests/test_workspace.py`, `tests/test_thought.py`

**Interfaces — Produces:**
- `workspace.Candidate(src, text, salience, ref=None, on=False)`；`workspace.slots(arousal, base=7) -> int`（平静 9，一般 7，唤起高降到 4）；`workspace.compete(cands, n) -> list[Candidate]`（消息必上台；记忆最多 3 条；返回全部候选，`on` 标出上台的）。
- `prompts.FRAME = "把下面这一刻接着想下去。"`；`prompts.inner_system(genome, specs, story, values, concerns, today) -> str`；`prompts.moment(day, now_text, balance, mood, woke, last_thought, last_result, recalled, stage) -> str`；`prompts.consolidate_prompt(...)`、`prompts.consolidate_retry_prompt(...)`（任务 7 用）。
- `mind.Thought(text, act, tool, args, cue, minutes, raw, fallback, extra)`，`act ∈ {None, "do", "recall", "drop", "wait", "sleep"}`；`mind.parse_thought(raw, specs) -> Thought`；`mind.depth_of(*, arousal, survival_gap, has_message, unfamiliar, quiet) -> str`（`flash|normal|deep`）；`mind.tokens_for(depth, cfg, sleepiness, health) -> int`。

- [ ] Step 1: 写失败的测试：
  - workspace：`test_slots_shrink_with_arousal_grow_when_calm`、`test_strongest_win_and_rest_are_off`、`test_message_always_on`、`test_at_most_three_memories`、`test_idle_stage_is_memory_concern_self`。
  - thought：`test_plain_text_is_just_a_thought`、`test_do_with_json_args`、`test_do_with_single_free_arg`（`→ 做：diary 今天很安静` → `{"text": ...}`）、`test_recall_drop_wait_sleep`、`test_arrow_inside_prose_is_not_an_impulse`、`test_only_first_impulse_counts_and_extra_is_flagged`、`test_unknown_tool_or_bad_args_falls_back_to_thought`、`test_ascii_arrow_and_fullwidth_colon_variants`、`test_depth_tiers`、`test_tokens_shrink_when_tired_or_unwell`、`test_system_is_first_person_has_hard_rules_and_no_you`（没有“你”，含两条硬规则和 FRAME，只出现一次）、`test_moment_has_no_menu_and_no_numbers_for_feelings`。
- [ ] Step 2: → FAIL。
- [ ] Step 3: 实现。
- [ ] Step 4: `pytest -q` → 全绿。
- [ ] Step 5: Commit `v3: 此刻的舞台和念头的形式`。

### Task 6: 大脑接口与换脑

**Files:** Modify `adam/llm.py`；Test `tests/test_brain.py`（`tests/test_llm.py` 里跟着改的地方一起改）

**Interfaces — Consumes:** `config.brain_config`。**Produces:**
- `llm.make_client(cfg: LLMConfig)` 不变；`llm.supports_thinking(cfg) -> bool`；OpenAI 兼容客户端只在 `thinking_style` 解析为 `deepseek` 时才发 `thinking` 字段（`auto`：`base_url` 含 `deepseek` 才算）；Anthropic 照旧。
- `MockClient` 新增 `kind == "thought"`：返回自由文字，按 `context` 里的 `tools / sleepiness / tick` 决定带不带“→”行；`kind == "consolidate"` 返回任务 7 的 JSON。

- [ ] Step 1: 写失败的测试：`test_openai_compat_sends_no_thinking_field_by_default`、`test_deepseek_style_sends_thinking`、`test_auto_detects_deepseek_by_url`、`test_supports_thinking`、`test_mock_thought_is_free_text_with_optional_impulse`（能被 `parse_thought` 解析；困的时候多半 `→ 歇：睡`）、`test_mock_consolidate_shape`。
- [ ] Step 2: → FAIL。
- [ ] Step 3: 实现；改 `tests/test_llm.py` 里依赖旧行为的断言（deepseek 用例显式设 `thinking_style="deepseek"`）。
- [ ] Step 4: `pytest -q` → 全绿。
- [ ] Step 5: Commit `v3: 大脑接口不再依赖某一家的功能`。

### Task 7: 时间与睡眠

**Files:** Modify `adam/sleep.py`（新增 v3 函数，旧 `run_sleep` 留到任务 9）；Test `tests/test_sleep_v3.py`

**Interfaces — Consumes:** 任务 1–6。**Produces:**
- `sleep.circadian(hour) -> float`（−0.2…+0.2，凌晨 3 点最高）；`sleep.sleepiness(pressure, hour) -> float`；`sleep.awake(vitals, hours, cfg) -> None`（压力上涨，满了以后累计 `overtime_h`）；`sleep.must_collapse(vitals, cfg) -> bool`；`sleep.plan_sleep(pressure, now_ts, tz, cfg) -> float`（小时：白天且压力 < 0.6 是小睡，20 到 90 分钟；否则睡到压力 ≤ 0.1 且天亮，20 分钟到 12 小时）；`sleep.rested(vitals, hours, cfg) -> None`。
- `sleep.SleepReport(hours, consolidated, day_text, insights, known, values, carried, betrayed, story_changed, prediction, chapter, question, dream, faded, skipped_reason, propositions, lessons_promoted)`。
- `sleep.consolidate(mind, genome, inner, memory, self_, cfg, *, tick, now_ts, day, kinds, costly_ids, system) -> SleepReport`：挑这一天最多 25 件事（按强烈和新奇），一次调用产出小结、认识和教训、在乎的东西的候选、带到明天的心事、“我是谁”的小改动、对明天的预测、可选的人生阶段；解析失败用 `consolidate_retry_prompt` 重试一次，再失败 `skipped_reason="unparseable"`；然后做梦、疗愈、淡化。

- [ ] Step 1: 写失败的测试：`test_sixteen_hours_fill_eight_clear`、`test_night_is_sleepier_than_afternoon`、`test_plan_full_night_wakes_after_dawn_when_cleared`、`test_plan_daytime_nap_is_short`、`test_plan_bounds_20min_12h`、`test_collapse_after_four_overtime_hours`、`test_consolidate_writes_day_insights_values_carry_story_prediction`、`test_only_25_strongest_events_reach_the_brain`、`test_insight_same_as_counts_and_becomes_known`、`test_value_with_costly_episode_is_promoted_at_once`、`test_story_only_changes_here_and_keeps_versions`、`test_unparseable_twice_skips_but_body_still_rests`、`test_chapter_asked_after_seven_days`、`test_fading_runs_with_obsession_threshold`。
- [ ] Step 2: → FAIL。
- [ ] Step 3: 实现。
- [ ] Step 4: `pytest -q` → 全绿。
- [ ] Step 5: Commit `v3: 两过程的困意和整天的整理`。

### Task 8: 让生存真的吃紧（沙盒）

**Files:** Modify `adam/world.py`, `adam/tools/sandbox.py`, `adam/tools/__init__.py`（`ToolContext.now: float = 0.0`）；Test 改 `tests/test_world.py`, `tests/test_tools_sandbox.py`，`tests/test_rebirth_fixes.py` 里沙盒的 4 个用例跟着改

**Interfaces — Produces:**
- 世界的“回合”改成小时：`World(seed, cfg, t0=0.0)`，`World.slot(now_ts) -> int`；`SandboxTool` 用 `ctx.now` 换算 slot 再调用世界；`World.to_dict()` 含 `t0`。
- 活：每小时 0 到 2 个，3 小时内有效（`JOB_TTL = 3`）。
- 研究题：探测要猜的那个点被拒绝（失败，不泄露答案）；答错 3 次这道题关闭；答对或关闭后 8 小时才出新题；报酬 `5 × 难度` 能量。
- 作品：每件每小时卖出概率 `0.001 + 0.006 × 质量²`。
- “等一等的大钱”：每小时约 8% 冒出一件 `hold-<slot>`（24 小时有效）。6 小时内交，付 3 能量；6 小时以后交，付 18 能量。`activity = "sandbox:patient"`，结果里带 `waited: bool`（写进 `ToolResult.reason`：`"patient:early"` / `"patient:late"`）。

- [ ] Step 1: 改/写失败的测试：`test_jobs_follow_hours_not_thoughts`、`test_job_valid_three_hours_and_once`、`test_cannot_probe_the_target_point`、`test_three_wrong_answers_close_the_topic_and_cooldown`、`test_patient_job_pays_small_early_big_late`、`test_patient_job_expires_after_a_day`、`test_world_roundtrip_keeps_t0_and_strikes`、`test_a_diligent_day_roughly_breaks_even`（模拟一天：接下所有普通活、判定 60% 付钱，收入在 $0.15 到 $0.90 之间）。
- [ ] Step 2: → FAIL。
- [ ] Step 3: 实现。
- [ ] Step 4: `pytest -q` → 全绿。
- [ ] Step 5: Commit `v3: 沙盒按小时出活，堵上探测漏洞，加上等一等的大钱`。

### Task 9: 生命主循环、报告、命令行（切换）

**Files:** Rewrite `adam/life.py`, `adam/mind.py`（删旧 `Decision/WakeContext/step`）、`adam/prompts.py`（删旧函数）、`adam/sleep.py`（删 `run_sleep`）、`adam/memory.py`（删 `MemoryGraph`）、`adam/state.py`（删 `Body/Emotion/SharedState`）、`adam/reports.py`, `adam/cli.py`, `adam/training.py`, `adam/config.py`（删 `PhysiologyConfig` 和旧 body 字段）、`adam/__init__.py`, `pyproject.toml`；Delete `adam/dynamics.py`, `adam/physiology.py`, `adam/interest.py` 和 `tests/test_dynamics.py`, `tests/test_physiology.py`, `tests/test_interest.py`, `tests/test_mind.py`, `tests/test_sleep.py`, `tests/test_memory.py`；Rename `tests/test_memory_v3.py → tests/test_memory.py`, `tests/test_sleep_v3.py → tests/test_sleep.py`；Rewrite `tests/test_life.py`；Update `tests/test_cli.py`, `tests/test_review_fixes.py`, `tests/test_rebirth_fixes.py`, `tests/test_training.py`, `tests/test_packaging.py`

**一个念头的顺序（`Life._moment`）：** 扣房租 → 看要不要换脑 → 收消息、沙盒的危机和卖出 → 候选内容（冲动、消息、心事、触景生情、按事找到的教训、预感、走神）→ 竞争上台 → 定深浅 → 大脑接着想 → 解析 → 做 / 想起 / 放下 / 歇 → 后果：钱包、预感、新奇、评价、需要、心事、记忆、今天 → 时间流逝：需要、情感、心事、困意 → 记日志 → 存盘 → 看死没死、会不会昏睡 → 按疏密等下一个念头（等的时候来了消息就马上醒）。

**日志（`decisions.jsonl` 每一刻，在兼容键之外新增）：** `day, depth, slots, stage[{src,text,sal,on}], impulses[{need,strength}], strongest_need, serves, recalls[{route,table,id}], affect{valence,arousal,word}, needs{…}, gut{kind,expect,known}, surprise, appraisal{strength,sign,word}, brain`。`events.jsonl` 新增：`brain_swap, brain_swap_failed, collapse, nap, concern_open, concern_closed{how}, value{how}, story, prediction, prediction_check, chapter, faded`。

**Interfaces — Produces:** `Life.birth / resume / run / end / save / tick / status` 签名不变；`life.death_cause(self_share, crush_share)`；`life.is_costly_deviation(...)` 保留；`cli`: `adam brain [名字]`；`adam status` 显示第几天、心情、五个缺口、心事、在乎的东西、当前大脑。

- [ ] Step 1: 写失败的测试（`tests/test_life.py` 重写）：`test_mock_life_dies_of_rent_and_writes_reports`、`test_monthly_cap_hibernates_then_wakes_next_month`、`test_resume_mid_sleep_no_double_rent_no_double_consolidation`、`test_resume_refuses_v01_and_v02_lives`、`test_world_messages_reach_the_moment_at_once`（等待中途来消息会提前醒）、`test_decision_log_keeps_digest_keys_and_adds_evidence_fields`、`test_repeated_failures_show_up_as_gut_feeling_on_stage`、`test_restraint_keeps_the_gap_growing`（有“想睡”的冲动却没睡：下一刻 rest 缺口更大）、`test_forced_collapse_after_overtime`、`test_idle_gap_between_5_and_30_minutes_and_60s_after_acting`、`test_long_downtime_is_not_awake_time`、`test_deliberate_recall_lands_in_next_moment`、`test_drop_concern_is_logged`、`test_brain_swap_between_thoughts_is_logged_and_keeps_self`（换脑后 values / concerns / gut 不变）、`test_unknown_brain_name_is_refused_and_life_goes_on`、`test_sandbox_uses_its_own_seed_and_rent`、`test_training_samples_written_after_full_sleep`、`test_prompt_never_contains_secrets_or_second_person`。`tests/test_cli.py` 加 `test_cli_brain_lists_and_switches`、`test_status_shows_v3_fields`。
- [ ] Step 2: → FAIL。
- [ ] Step 3: 实现并删除旧模块；改其余测试文件里引用旧接口的地方（只改接口，不放宽断言的意思）。
- [ ] Step 4: `pytest -q` → 全绿；`adam run --auto-birth genomes/gen1.yaml --max-steps 200`（模拟配置）跑得完。
- [ ] Step 5: Commit `v3: 生命主循环接上新的心智层，版本 0.3.0 / p4`。

### Task 10: 文档与整条命的试跑

**Files:** Modify `README.md`, `CLAUDE.md`（结构一节）, `config.example.yaml`, `genomes/gen1.yaml`（注释）；Test `tests/test_whole_life.py`

- [ ] Step 1: 写失败的测试 `test_a_whole_sandbox_life_runs_to_death_with_evidence_fields`：模拟大脑 + 沙盒 + 模拟时钟，跑到死；断言有过整理过的睡眠、至少一件心事开过又了结、日志里每一刻都有 `stage` 和 `impulses`、提示词里没有“你”、报告齐全。`test_example_config_loads_with_brains`。
- [ ] Step 2: → FAIL（示例配置还没有 `brains`）。
- [ ] Step 3: 改文档和示例配置。
- [ ] Step 4: `pytest -q` → 全绿。
- [ ] Step 5: Commit `v3: 文档、示例配置和整条命的试跑`。
