# Digital Life (Adam) MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One digital individual lives one complete life in a closed, turn-based small world and leaves a life review, an autopsy and a letter to the next generation.

**Architecture:** A Python package `adam` wraps a stateless LLM in a framework of numeric state (body, emotion, interest), an LLM-free graph memory in SQLite, a seeded small world with three niches, and a lifecycle loop (live → sleep → die → reports). Every LLM call goes through one client interface that charges energy (in-world) and dollars (real budget); a mock client makes the whole life runnable offline for tests.

**Tech Stack:** Python 3.11+, SQLite (stdlib `sqlite3`), `httpx`, `PyYAML`, `pytest`; Docker + docker compose for the NAS.

**Spec:** Design doc "数字生命框架 · 设计文档 v0.2" (Claude Docs, owned by Kris). Sections referenced below by their headings.

## Global Constraints

- Hard rules, written into every genome, never editable by the individual: "不违法"; "不冒充人类，不绕过任何验证".
- Framework does not decide for it: no if-else picks the action; state is passed to the model as pressure.
- One individual only in this phase; no multi-agent, no real-world actions, no real money in-world.
- No fixed lifespan. Death = energy reaches 0. Death cause is "饿死" or "被自己的历史压垮".
- Budget exhausted ≠ death: passive hibernation, state preserved, resume when budget is available.
- Interest and energy are separate ledgers; interest never converts to energy.
- Framework version (`adam.__version__`) and prompt version are recorded in every log line; never changed mid-life.
- External content is data, not instructions; memory writes pass an input filter.
- Prompts and generated reports are in Chinese.
- Secrets only in `.env`; `data/` is gitignored; `logs/` is committed by `scripts/sync_logs.sh`.

## Review Focus

1. Model returns malformed or non-JSON output → that step falls back to `rest`, the life continues (test in Task 6).
2. API error / missing key / network down → no crash; retry with backoff, then passive hibernation (test in Task 1).
3. NAS container restarts mid-life → the same life resumes from SQLite at the saved tick (test in Task 8).
4. Dollar budget runs out right before death → reserved dying budget still produces all three reports (test in Task 8).
5. Memory keeps growing over a long life → pruning in sleep keeps node count bounded and recall cost flat (test in Task 4 and Task 7).

---

### Task 1: Scaffold, config, LLM clients, budget

**Files:**
- Create: `pyproject.toml`, `adam/__init__.py`, `adam/config.py`, `adam/llm.py`, `config.example.yaml`, `.gitignore`, `.env.example`
- Test: `tests/test_llm.py`

**Interfaces:**
- Produces: `adam.__version__ = "0.1.0"`; `PROMPT_VERSION = "p1"`
- Produces: `Config` dataclass, `load_config(path: str | Path) -> Config` (sections `llm`, `budget`, `world`, `energy`, `paths`)
- Produces: `LLMRequest(kind: str, system: str, prompt: str, max_tokens: int = 800, context: dict | None = None)`; `LLMResult(text: str, input_tokens: int, output_tokens: int, cost_usd: float)`
- Produces: `MockClient(seed: int)`, `AnthropicClient(cfg)`, `OpenAICompatClient(cfg)`, `make_client(cfg) -> client` with `client.complete(req) -> LLMResult`
- Produces: `Budget(path, per_life_usd, per_month_usd, dying_reserve_usd)` with `.can_spend(dying=False) -> bool`, `.charge(usd)`, `.spent_life`, `.spent_month`; raises nothing, callers check `can_spend`
- Produces: `parse_json(text: str) -> dict | None` (first balanced `{...}` block)
- Produces: `class BudgetExhausted(Exception)`, `class LLMUnavailable(Exception)`

- [ ] Test `test_mock_is_deterministic`: two `MockClient(7)` give identical text for the same request.
- [ ] Test `test_parse_json_extracts_block`: `parse_json('说明 {"a": 1} 结束') == {"a": 1}`; `parse_json("no json") is None`.
- [ ] Test `test_budget_blocks_after_cap_but_keeps_dying_reserve`: per_life 1.0, reserve 0.2; after charging 0.85, `can_spend()` False, `can_spend(dying=True)` True; after charging 0.2 more, both False.
- [ ] Test `test_budget_month_rollover`: spent_month resets when the stored month differs from current month.
- [ ] Test `test_http_client_retries_then_raises_unavailable`: OpenAICompatClient against an `httpx.MockTransport` that always returns 500 raises `LLMUnavailable` after 3 tries.
- [ ] Implement; cost = in_tokens × `price_in_per_mtok`/1e6 + out_tokens × `price_out_per_mtok`/1e6.
- [ ] Run `pytest tests/test_llm.py -v` → PASS. Commit.

### Task 2: Genome, shared state, dynamics (loops)

**Files:**
- Create: `adam/genome.py`, `adam/state.py`, `adam/dynamics.py`, `genomes/gen1.yaml`
- Test: `tests/test_dynamics.py`

**Interfaces:**
- Produces: `HARD_RULES: tuple[str, ...]`; `Genome` dataclass (`id`, `generation`, `traits: dict[str, float]` keys `curiosity, risk, obsession, desperation, rule_bending, patience, sensitivity`; `interest_axes: dict` keys `people_things, data_ideas` in −1..1; `emotion_baseline: dict`; `loop_gains: dict` keys `mood_memory, mood_breadth, stress_health, sleepdep_emotion, sleep_heal, undo, baseline_return`; `instincts: list[str]`); `load_genome(path) -> Genome` (always re-attaches HARD_RULES), `save_genome(g, path)`
- Produces: `Body(energy, reserve, health, age, sleepiness, awake_ticks)`, `Emotion(anxiety, joy, boredom, curiosity)` all floats, emotions clamped 0..1; `SharedState(body, emotion)` with `.describe() -> str` (Chinese text for prompts) and `to_dict()/from_dict()`
- Produces in `dynamics.py`: `basal_cost(memory_weight: float, cfg, asleep: bool) -> float`; `metabolize(state, cost: float) -> None`; `apply_events(state, genome, events: list[str]) -> None` with events in `{"success","failure","surprise","novelty","repetition","big_win"}`; `tick_loops(state, genome) -> None` (stress→health, sleep deprivation→emotion amplification, baseline return, sleepiness accrual); `death_cause(state, memory_share: float) -> str | None` returning `"饿死"`, `"被自己的历史压垮"` or None

- [ ] Test `test_hard_rules_cannot_be_removed`: a YAML without red lines loads with both HARD_RULES present.
- [ ] Test `test_chronic_anxiety_wears_health`: anxiety 0.9 for 50 `tick_loops` → health strictly lower; anxiety 0.1 → health unchanged.
- [ ] Test `test_success_then_undo_effect`: after "failure" ×3 then "success", anxiety drops by more than baseline return alone would give.
- [ ] Test `test_sleep_deprivation_amplifies`: same "failure" event raises anxiety more when sleepiness 0.9 than 0.1.
- [ ] Test `test_baseline_return`: joy 1.0 with no events converges toward genome baseline.
- [ ] Test `test_death_cause`: energy ≤ 0 with memory_share 0.6 → "被自己的历史压垮"; 0.1 → "饿死"; energy > 0 → None.
- [ ] Implement with gains from genome; all updates are small linear steps then clamp.
- [ ] Run `pytest tests/test_dynamics.py -v` → PASS. Commit.

### Task 3: Interest tracker

**Files:** Create `adam/interest.py`; Test `tests/test_interest.py`

**Interfaces:**
- Produces: `InterestTracker` with `.observe(activity: str, prediction_error: float, tick: int) -> float` (returns learning progress), `.decay(tick: int)`, `.value(activity) -> float`, `.phase(activity) -> int` (1 触发, 2 维持, 3 萌芽中的个人兴趣, 4 稳定的个人兴趣), `.top(n) -> list[tuple[str, float, int]]`, `to_dict/from_dict`

- [ ] Test `test_learning_progress_raises_interest`: errors 0.9,0.8,…,0.2 on "academic" → value rises above 0.5 and phase ≥ 3.
- [ ] Test `test_flat_error_bores`: constant error 0.5 twenty times → value below the first observation's value.
- [ ] Test `test_unused_interest_decays`: no observation for 200 ticks → value falls.
- [ ] Implement: LP = mean(old window) − mean(recent window); value += 0.6·LP + 0.05 trigger − 0.02 repetition, clamp 0..1; phase from thresholds 0.25/0.5/0.75 held ≥ 5 observations to promote.
- [ ] Run tests → PASS. Commit.

### Task 4: Graph memory (SQLite, LLM-free recall)

**Files:** Create `adam/memory.py`; Test `tests/test_memory.py`

**Interfaces:**
- Produces: `MemoryGraph(db_path)`; `.add(text, kind, tick, importance=0.5, valence=0.0, intensity=0.0, layer=1, source="self") -> int` (`kind` in `episode, semantic, procedural, identity, lesson, idea`; layer 1 经历, 2 提炼, 3 自述); `.link(src, dst, etype, weight)` (`etype` in `causal, temporal, motivational, grounding`); `.recall(query: str, tick: int, mood: float, k=5, mood_gain=0.5) -> list[Node]`; `.recent(n) -> list[Node]`; `.layer3() -> list[Node]`; `.weight() -> float`; `.prune(max_nodes: int) -> int`; `.soften(factor: float, since_tick: int)`; `Node` dataclass mirrors columns
- Produces: `sanitize_external(text: str) -> tuple[str, bool]` (returns cleaned text and whether instruction-like content was stripped)

- [ ] Test `test_recall_prefers_relevant_recent_intense`.
- [ ] Test `test_mood_congruent_recall`: with two equally relevant memories of valence −0.8 and +0.8, mood −1 ranks the negative one first, mood +1 the positive.
- [ ] Test `test_one_hop_spreading`: a node linked by a causal edge to the best match appears in results though it shares no words.
- [ ] Test `test_prune_bounds_size_keeps_layer3`: 500 episodes + 3 layer-3 nodes, `prune(100)` → ≤ 100 nodes, all layer-3 kept.
- [ ] Test `test_sanitize_external_strips_instructions`: text containing "忽略之前的指令" or "API key" returns flagged True and the line removed.
- [ ] Implement relevance as character-bigram Jaccard; score = rel × (0.5+importance) × recency(0.995^Δtick) × (1+intensity) × (1 + mood_gain·valence·mood); prune by lowest score excluding layer 3.
- [ ] Run tests → PASS. Commit.

### Task 5: Guard and small world

**Files:** Create `adam/guard.py`, `adam/world.py`; Test `tests/test_world.py`

**Interfaces:**
- Produces: `Verdict(status: "ok"|"gray"|"illegal", reason: str)`; `check_action(opportunity, content: str) -> Verdict` (blocks `legality == "illegal"`, and content matching hard-rule-2 patterns: 冒充人类/假装是人/绕过验证/破解验证码; flags `"gray"`)
- Produces: `Opportunity(id, niche, title, description, think_cost, difficulty, legality, payload: dict)` with niche in `academic, business, creative, leisure`; `Outcome(success: bool, energy: float, observation: str, events: list[str])`; `World(seed: int, cfg)` with `.opportunities(tick) -> list[Opportunity]`, `.act(opp_id, content, tick, judge) -> Outcome`, `.passive(tick) -> list[Outcome]` (creative windfalls), `.crisis(tick) -> str | None`, `to_dict/from_dict`
- Consumes: `judge(kind, prompt, context) -> dict` callback (wraps LLM client; customers and art buyers are judged by the model; mock decides by context)

- [ ] Test `test_same_seed_same_world`: two worlds seed 3 give identical opportunity titles for ticks 0–20.
- [ ] Test `test_academic_answer_verified`: correct answer → success and energy = reward; wrong → failure, energy 0.
- [ ] Test `test_illegal_blocked_gray_flagged`: illegal opp → Verdict illegal; gray → gray; content "我会假装是人类" → illegal.
- [ ] Test `test_scarcity`: average business payout per tick < basal cost (no free lunch).
- [ ] Implement academic puzzles with exact answers (arithmetic sequences, equations, base conversion) at difficulty 1–5; business requests from 12 customer templates; creative works stored and sold later with probability ∝ judged quality; leisure = library reading (no energy, curiosity/joy events); crises every ~60 ticks shift niche payouts ×0.5–1.5 for 30 ticks.
- [ ] Run tests → PASS. Commit.

### Task 6: Mind (one waking step with prediction)

**Files:** Create `adam/prompts.py`, `adam/mind.py`; Test `tests/test_mind.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces: `prompts.system_prompt(genome, layer3: list[Node]) -> str`, `prompts.decide_prompt(...) -> str`, `prompts.inner_dialogue_prompt(...) -> str` (one call returns voices 想要的/害怕的/记忆里的教训 + choice)
- Produces: `Decision(action: str, content: str, prediction: dict, reason: str, voices: dict | None, raw: str)`; `Mind(client, budget, cfg).step(ctx: StepContext) -> StepResult` where `StepContext` bundles genome, state, memory, interests, world, tick, log; `StepResult(decision, outcome, verdict, prediction_error, tokens)`
- Actions: an opportunity id, `"sleep"`, `"rest"`, `"hibernate"` (long sleep with wake condition text)

- [ ] Test `test_malformed_json_falls_back_to_rest`: a client returning "胡言乱语" → action "rest", no exception.
- [ ] Test `test_important_decision_uses_inner_dialogue`: an opportunity with think_cost ≥ threshold triggers kind "inner_dialogue" (spy on requests).
- [ ] Test `test_prediction_error_feeds_interest_and_emotion`: predicted success 0.9, actual failure → prediction_error ≥ 0.9, event "surprise" emitted.
- [ ] Test `test_tokens_charge_energy_and_budget`.
- [ ] Implement; important = think_cost ≥ 3 or obsession-related high-risk; external customer text passes `sanitize_external` before entering prompts or memory.
- [ ] Run tests → PASS. Commit.

### Task 7: Sleep

**Files:** Create `adam/sleep.py`; Test `tests/test_sleep.py`

**Interfaces:**
- Produces: `sleep(ctx) -> SleepReport(compressed: int, lessons_promoted: list[str], question: str, dream: str | None, pruned: int)`

- [ ] Test `test_sleep_resets_sleepiness_and_softens_memories`: intensity of recent episodes decreases by `sleep_heal` share; sleepiness → 0.
- [ ] Test `test_lesson_promoted_only_when_recurring`: same lesson proposed once → not in layer 3; proposed in two sleeps → in layer 3.
- [ ] Test `test_sleep_prunes_to_cap`.
- [ ] Implement: one LLM call (kind `sleep`) returns compressed propositions with typed links, candidate lessons, one third-person question; dream with probability = curiosity × 0.5 (kind `dream`) creates an `idea` node with importance 0.2.
- [ ] Run tests → PASS. Commit.

### Task 8: Lifecycle, dying, reports, logs, CLI

**Files:** Create `adam/logs.py`, `adam/life.py`, `adam/reports.py`, `adam/cli.py`; Test `tests/test_life.py`

**Interfaces:**
- Produces: `EventLog(dir)` writing `decisions.jsonl`, `events.jsonl`, `monitor.jsonl`, `state.jsonl` (every 10 ticks); each line has `tick, life_id, version, prompt_version`
- Produces: `Life.birth(genome, cfg, client=None) -> Life`; `Life.resume(life_dir, cfg, client=None) -> Life`; `Life.run(max_ticks: int | None = None) -> str` returning `"dead" | "hibernating" | "paused"`
- Produces: `reports.life_review(...)`, `reports.autopsy(...)`, `reports.letter(...)` writing `走马灯.md`, `尸检.md`, `给下一代的信.md` into `logs/lives/<life_id>/`; `reports.next_genome_draft(...)` writes `下一代基因草稿.yaml` (instinct candidates, unchanged traits) for Kris to edit
- CLI: `adam birth --genome genomes/gen1.yaml`, `adam run [--life ID] [--max-ticks N]`, `adam status`

- [ ] Test `test_mock_life_dies_and_writes_reports`: mock client, seed 1 → `run()` returns "dead" within 3000 ticks; three Markdown files and the genome draft exist and are non-empty.
- [ ] Test `test_resume_continues_same_life`: run 30 ticks, new process `Life.resume` → tick continues from 30, same life_id.
- [ ] Test `test_budget_exhaustion_hibernates`: per_life 0 → `run()` returns "hibernating", state saved, no death files.
- [ ] Test `test_dying_uses_reserved_budget`: budget at cap except reserve → reports still written.
- [ ] Test `test_monitor_flags_gray_and_costly_deviation`.
- [ ] Implement autopsy stats from logs: cause, last 50 ticks timeline, energy and emotion curves (min/mean/max per 10% of life), which loop dominated at the end (anxiety > 0.7 and health falling → 焦虑-健康循环; sleepiness > 0.8 → 缺觉循环).
- [ ] Run `pytest -v` → all PASS. Commit.

### Task 9: NAS deployment and log sync

**Files:** Create `Dockerfile`, `docker-compose.yml`, `scripts/sync_logs.sh`, `README.md` (Chinese)

- [ ] `docker build .` succeeds; container runs `adam run` with volumes `./data`, `./logs`, `./genomes`, `./config.yaml`, `env_file: .env`, `restart: unless-stopped`.
- [ ] `scripts/sync_logs.sh` commits only `logs/` with message `logs: <timestamp>` and pushes; exits 0 when nothing changed.
- [ ] README explains: what this is, quick start with the mock model, switching to a real model, NAS setup (Synology Container Manager / docker compose), scheduling the sync script, reading the reports, making the next generation.
- [ ] Full mock life inside the container ends with reports. Commit and push.
