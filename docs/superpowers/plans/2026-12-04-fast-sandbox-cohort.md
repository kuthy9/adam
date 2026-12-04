# 加速的沙盒与并排的个体 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 沙盒里的命可以用真的大脑加速跑，每条命花的真钱有上限；一条命令从底稿基因生成一批各不相同的个体，一条命令并排跑完并出对照汇总。

**Architecture:** 个体特征仍然只是基因里的特质，变成心智层的参数（不调用模型）。加速只是“沙盒 + 模拟时钟 + 真的大脑”这个组合被放开，并换一道花钱的保护。一批个体由 `adam/cohort.py` 管：生成基因文件、每个个体一个子进程、最后读各自的日志出汇总。

**Tech Stack:** Python 3.11，pytest，模拟大脑。

**Spec:** Claude Docs《数字生命框架 · 设计文档 v0.2》「v3 设计」标签页的“加速的沙盒与并排的个体”一节（Kris 2026-12-04 批准）。

## Global Constraints

- 两条硬规则、守卫不变；框架不替它选行动；心智层不调用模型、不碰钱包。
- 只在 `world.mode: sandbox` 下允许“真的大脑 + 模拟时钟”。真实世界模式仍然只能用真实时钟。
- 每条命的花费上限 $5【Kris】：算这条命一生调用大脑花的真钱（它自己想的 + 世界那一侧的判定）。到了就像 `adam end` 一样结束，死因“实验额度用完（不是它自己造成的）”，照常留下走马灯、尸检、信；临终的调用不受上限拦。
- 模拟时钟下不用每月上限（由每条命的上限代替）；真实时钟下每月上限不变。
- 两次调用大脑之间最短的真实间隔 1 秒（只在“模拟时钟 + 真的大脑”时）。
- 新特质 5 个，取 0.5 时行为和现在完全一样：
  - `security` 求稳：钱剩多少天开始慌，7 / 14 / 21 天（0 / 0.5 / 1）。
  - `ambition` 好胜：“胜任”的缺口涨多快、失败让它张开多少，×0.5 / 1 / 1.5。
  - `independence` 要自由：“自主”的缺口涨多快；被拦下、被钱逼着做事有多难受，×0.5 / 1 / 1.5。
  - `resilience` 韧性：心情回到底色的快慢 ×0.5 / 1 / 1.5；长期紧张伤身体 ×1.5 / 1 / 0.5。
  - `stamina` 精力：醒 12 / 16 / 20 小时攒满困意；睡 10 / 8 / 6 小时清空。
- 聪明程度不作为个体特征【Kris】。
- 一批 4 个【Kris】；每个特质在底稿值上下浮动 0.3（夹在合法范围里），心情的底色（joy、anxiety）±0.15，每个个体一个不同的世界种子；同一个批次名每次生成的都一样。这一批都用同一个大脑【Kris】。
- 一批个体出生时不改 `data/current`（NAS 上按真实时间跑的那条命用它）。
- 版本升到 0.3.1；`PROMPT_VERSION` 不变（没有改给大脑的文字）。`decisions.jsonl` 里摘要脚本用的键不改名。

## Review Focus

1. 到了上限但临终的调用失败（大脑不可用）：这条命不能卡在“dying”和“还活着”之间反复花钱（Task 2 的 `test_cap_ends_the_life_once_even_if_the_brain_dies_with_it`）。
2. 一批里有一个个体的进程崩了：别的个体照常跑完，汇总里写明它没跑完（Task 3 的 `test_one_crashed_individual_does_not_sink_the_cohort`）。
3. 批次跑到一半被打断后再跑一次：已经死了的不重生，活着的接着活，花费不清零（Task 3 的 `test_rerun_resumes_and_never_rebirths`）。
4. 旧的基因文件和存档没有新字段（Task 1 的 `test_old_genomes_get_middle_values`）。
5. 配置写了 `clock.simulated: true`、真的大脑、但 `world.mode: real`：必须拒绝启动，而且提示里说清楚原因（Task 2 的 `test_fast_clock_with_a_real_brain_is_sandbox_only`）。

---

### Task 1: 五个新的个体特质

**Files:**
- Modify: `adam/genome.py`、`genomes/gen1.yaml`、`adam/needs.py`、`adam/affect.py`、`adam/intuition.py`、`adam/sleep.py`、`adam/life.py`
- Test: `tests/test_foundation.py`、`tests/test_needs.py`、`tests/test_affect.py`、`tests/test_sleep.py`、`tests/test_life.py`

**Interfaces:**
- Produces:
  - `DEFAULT_TRAITS` 加 `security / ambition / independence / resilience / stamina = 0.5`；`Genome.world_seed: int | None = None`
  - `needs.horizon(g) -> float`（天）；`needs.survival_gap(runway_days, g=None)`
  - `sleep.body_of(g, body: BodyConfig) -> BodyConfig`
  - `intuition.felt_value(sign, strength, mood, pushed=False, weight=1.0)`

- [ ] **Step 1: 写失败的测试**

```python
# test_foundation.py
def test_old_genomes_get_middle_values():
    g = Genome(id="old", traits={"curiosity": 0.9})
    for name in ("security", "ambition", "independence", "resilience", "stamina"):
        assert g.t(name) == 0.5
    assert g.world_seed is None and load_genome(GEN1).world_seed is None and load_genome(GEN1).t("stamina") == 0.5

# test_needs.py
def who(**traits): return Genome(id="p", traits=traits)

def test_security_sets_how_early_money_worries():
    assert [N.horizon(who(security=s)) for s in (0.0, 0.5, 1.0)] == [7.0, 14.0, 21.0]
    assert N.survival_gap(10.0, who(security=0.0)) == 0.0 < N.survival_gap(10.0) < N.survival_gap(10.0, who(security=1.0))
    needs = fresh(); N.passive(needs, who(security=1.0), 1.0, 10.0, 0.2)
    assert needs["survival"] == pytest.approx(11 / 21)

def test_ambition_and_independence_scale_their_gaps():
    def after(g, **kw):
        needs = fresh(); N.passive(needs, g, 10.0, None, 0.2)
        N.on_outcome(needs, g, ok=False, expected=0.5, novelty=0.0, repeated=0, self_initiated=False, **kw)
        return needs
    low, mid, high = (after(who(ambition=a), blocked=False)["competence"] for a in (0.0, 0.5, 1.0))
    assert low == pytest.approx(0.5 * mid) and high == pytest.approx(1.5 * mid)
    low, mid, high = (after(who(independence=a), blocked=True)["autonomy"] for a in (0.0, 0.5, 1.0))
    assert low == pytest.approx(0.5 * mid) and high == pytest.approx(1.5 * mid)

# test_affect.py
def test_resilience_bounces_back_faster_and_takes_less_damage():
    def hit(r):
        inner = Inner.fresh(G); inner.affect.valence = -0.8
        A.settle(inner, Genome(id="p", traits={"resilience": r}), 1.0)
        return inner.affect.valence
    assert hit(0.0) < hit(0.5) < hit(1.0)
    def worn(r):
        inner = Inner.fresh(G); inner.affect.strain = 1.0
        inner.affect.valence, inner.affect.arousal = -0.6, 0.7
        A.settle(inner, Genome(id="p", traits={"resilience": r}), 0.25)
        return 1.0 - inner.vitals.health
    assert worn(0.0) == pytest.approx(1.5 * worn(0.5)) and worn(1.0) == pytest.approx(0.5 * worn(0.5))

def test_being_pushed_hurts_the_freedom_loving_more():
    def ground(i):
        g = Genome(id="p", traits={"independence": i}); inner = Inner.fresh(g)
        A.engage(inner, g, -0.8, pushed=True); A.settle(inner, g, 1.0)
        return inner.needs["autonomy"]
    assert ground(0.0) == pytest.approx(0.5 * ground(0.5)) and ground(1.0) == pytest.approx(1.5 * ground(0.5))
    assert felt_value(1, 0.06, 0.0, pushed=True, weight=1.5) == pytest.approx(0.042 - 0.225)

# test_sleep.py
def test_stamina_sets_the_length_of_a_day():
    body = BodyConfig()
    for s, awake, sleep in ((0.0, 12.0, 10.0), (0.5, 16.0, 8.0), (1.0, 20.0, 6.0)):
        b = S.body_of(Genome(id="p", traits={"stamina": s}), body)
        assert (b.awake_hours_to_full, b.sleep_hours_to_clear) == (awake, sleep) and b.collapse_after_hours == 4.0

# test_life.py
def test_individual_traits_change_how_a_life_goes(tmp_path):
    def live(name, **traits):
        life = Life.birth(Genome(id=name, traits=traits, world_seed=7), sim_cfg(tmp_path / name),
                          client=Script(["等一等。\n→ 歇：等 600 分钟", "嗯。"]), life_id=name, transport=PAGE)
        life.wallet.runway_days = lambda: 10.0
        life.run(max_steps=2)
        return decisions(life)[1], life
    tired, _ = live("weak", stamina=0.0); fresh_, _ = live("strong", stamina=1.0)
    assert tired["needs"]["rest"] > fresh_["needs"]["rest"] + 0.2            # 同样醒了十小时
    calm, _ = live("calm", security=0.0); worried, life = live("worried", security=1.0)
    assert calm["needs"]["survival"] == 0.0 < worried["needs"]["survival"]   # 同样还能撑十天
    assert life.world.seed == 7                                              # 这个个体自己的世界
```

- [ ] **Step 2: 跑测试，确认失败** — `timeout 110 python -m pytest tests/ -q`，新测试 FAIL。
- [ ] **Step 3: 实现**
  - `horizon = 14 × (0.5 + security)`；`passive` 和 `life._consequence` 用它。
  - `passive`：胜任 `× (0.5 + ambition)`，自主 `× (0.5 + independence)`；`on_outcome`：失败对胜任的增量 `× (0.5 + ambition)`，被拦下对自主的增量 `× (0.5 + independence)`。
  - `affect._settle`：`k × (0.5 + resilience)`；健康损耗 `× (1.5 − resilience)`；磨对自主的增量 `× (0.5 + independence)`。`life` 调 `felt_value(..., pushed, weight=0.5 + independence)`。
  - `body_of`：`awake × (0.75 + 0.5 × stamina)`，`sleep × (1.25 − 0.5 × stamina)`；`life` 里所有 `self.cfg.body` 换成 `self.body`。
  - `Life.birth`：`World(genome.world_seed if genome.world_seed is not None else cfg.world.seed, …)`。
- [ ] **Step 4: 跑测试，确认通过** — 全部 PASS。
- [ ] **Step 5: Commit** `个体特征：求稳、好胜、要自由、韧性、精力；每个个体可以有自己的世界`

---

### Task 2: 加速的沙盒和每条命的花费上限

**Files:**
- Modify: `adam/config.py`、`adam/wallet.py`、`adam/mind.py`、`adam/life.py`、`adam/cli.py`（`status` 的上限那一行）
- Test: `tests/test_foundation.py`、`tests/test_wallet.py`、`tests/test_brain.py`、`tests/test_life.py`

**Interfaces:**
- Produces:
  - `WalletConfig.life_cap_usd: float = 0.0`（0 = 不设）；`ClockConfig.min_real_gap_seconds: float = 1.0`
  - `effective_wallet(cfg)`：模拟时钟下 `monthly_cap_usd = inf`
  - `Wallet.spend(usd, what, self_share=0.0, brain=False)`；`Wallet.overhead` 也记进 `spent_brain`；`Wallet.spent_brain -> float`；`Wallet.life_capped() -> bool`
  - `wallet.LifeCapReached(Exception)`；`Mind.say` 在不是临终时先查 `life_capped()`
  - `Mind.gap_s: float = 0.0`，`Mind._sleep = time.sleep`，`Mind._now = time.monotonic`（测试可换）
  - `life.CAP_CAUSE = "实验额度用完（不是它自己造成的）"`

- [ ] **Step 1: 写失败的测试**

```python
# test_foundation.py
def test_simulated_clock_drops_the_monthly_cap_and_keeps_the_life_cap():
    cfg = Config(); cfg.world.mode = "sandbox"; cfg.wallet.life_cap_usd = 5.0
    assert effective_wallet(cfg).monthly_cap_usd == 30.0
    cfg.clock.simulated = True
    w = effective_wallet(cfg)
    assert w.monthly_cap_usd == float("inf") and w.life_cap_usd == 5.0 and cfg.clock.min_real_gap_seconds == 1.0

# test_wallet.py
def test_life_cap_counts_only_what_the_brain_cost(tmp_path):
    w = Wallet(tmp_path / "wallet.json", WalletConfig(seed_usd=100, life_cap_usd=1.0), FakeClock())
    w.spend(0.6, "thought", brain=True); w.spend(5.0, "sandbox:business"); w.earn(50, "x")
    assert w.spent_brain == pytest.approx(0.6) and not w.life_capped()
    w.overhead(0.4, "judge_world")
    assert w.spent_brain == pytest.approx(1.0) and w.life_capped()
    again = Wallet(tmp_path / "wallet.json", WalletConfig(seed_usd=100, life_cap_usd=1.0), FakeClock())
    assert again.spent_brain == pytest.approx(1.0)                      # 重启不清零
    assert not Wallet(tmp_path / "b.json", WalletConfig(), FakeClock()).life_capped()   # 没设上限

# test_brain.py
def test_mind_waits_between_calls_only_when_told(tmp_path):
    waits, t = [], [100.0]
    mind = Mind(MockClient(1), Wallet(tmp_path / "w.json", WalletConfig(), FakeClock()), Config())
    mind._now, mind._sleep = (lambda: t[0]), (lambda s: (waits.append(round(s, 3)), t.__setitem__(0, t[0] + s)))
    req = LLMRequest("thought", "s", "p", 100, {"tools": []})
    mind.say(req); mind.say(req)
    assert waits == []
    mind.gap_s = 1.0
    mind.say(req); t[0] += 0.3; mind.say(req); t[0] += 5.0; mind.say(req)
    assert waits == [0.7]

# test_life.py
def fast_cfg(tmp_path, cap=0.0):
    cfg = sim_cfg(tmp_path)
    cfg.llm = LLMConfig(provider="openai", model="m", base_url="https://real.example/v1", api_key_env="KEY_FAST",
                        price_in_per_mtok=1000.0, price_out_per_mtok=1000.0)
    cfg.wallet.life_cap_usd = cap
    return cfg

def test_fast_clock_with_a_real_brain_is_sandbox_only(tmp_path, monkeypatch):
    monkeypatch.setenv("KEY_FAST", "k")
    cfg = fast_cfg(tmp_path)
    life = Life.birth(Genome(id="g1"), cfg, life_id="F1", transport=PAGE)     # 沙盒：可以
    assert life.mind.gap_s == 1.0 and life.wallet_cfg.monthly_cap_usd == float("inf")
    cfg.world.mode = "real"
    with pytest.raises(ValueError) as err:
        Life.birth(Genome(id="g1"), cfg, life_id="F2", transport=PAGE)
    assert "沙盒" in str(err.value)
    slow = sim_cfg(tmp_path / "mock")
    assert Life.birth(Genome(id="g1"), slow, life_id="F3", transport=PAGE).mind.gap_s == 0.0   # 模拟大脑不用等

def test_reaching_the_cap_ends_the_life_with_its_reports(tmp_path, notes):
    cfg = fast_cfg(tmp_path, cap=0.05)                    # 每个念头 $0.02
    client = Script(["嗯。"] * 50, other={"life_review": {"ending": "到这里了", "regrets": []}, "letter": {"letter": "信"}})
    life = Life.birth(Genome(id="g1"), cfg, client=client, life_id="F4", transport=PAGE, notifier=notes)
    assert life.run(max_steps=50) == "dead"
    assert life.meta["death"]["cause"] == CAP_CAUSE and len(thoughts(client)) == 3
    assert 0.05 <= life.wallet.spent_brain < 0.05 + 0.02 * 4          # 只多出临终那几次
    out = tmp_path / "logs" / "lives" / "F4"
    assert (out / "走马灯.md").exists() and "实验额度用完" in (out / "尸检.md").read_text(encoding="utf-8")
    assert events(life, "life_cap") and any("额度" in n.title + n.body for n in notes.sent)

def test_cap_ends_the_life_once_even_if_the_brain_dies_with_it(tmp_path):
    from adam.llm import LLMUnavailable
    cfg = fast_cfg(tmp_path, cap=0.05)
    client = Flaky(["嗯。"] * 50, fail={"life_review": LLMUnavailable("503"), "letter": LLMUnavailable("503")}, times=99)
    life = Life.birth(Genome(id="g1"), cfg, client=client, life_id="F5", transport=PAGE)
    assert life.run(max_steps=50) == "dead" and life.meta["death"]["cause"] == CAP_CAUSE
    spent = life.wallet.spent_brain
    again = Life.resume("F5", cfg, client=Script(["嗯。"]))
    assert again.run(max_steps=5) == "dead" and again.wallet.spent_brain == spent

def test_the_fast_flag_changes_nothing_it_lives_through(tmp_path):
    def live(name, simulated):
        cfg = sim_cfg(tmp_path / name); cfg.clock.simulated = simulated
        life = Life.birth(load_genome(GEN1), cfg, client=MockClient(4), life_id=name, clock=FakeClock(SIM_START),
                          transport=PAGE)
        life.run(max_steps=80)
        keep = ("thought", "act", "tool", "args", "depth", "needs", "affect", "mind", "balance_after")
        return [{k: d[k] for k in keep} for d in decisions(life)]
    assert live("fast", True) == live("slow", False)
```

- [ ] **Step 2: 跑测试，确认失败**
- [ ] **Step 3: 实现**
  - `Life.__init__`：模拟时钟 + 不是模拟大脑 + 不是沙盒 → `ValueError`（话里写“只能在沙盒里加速”）；是沙盒 → 放行，`mind.gap_s = cfg.clock.min_real_gap_seconds`。换脑时同样处理。
  - `Mind.say / judge`：调用前按 `gap_s` 等够；`say` 里 `wallet.spend(..., brain=True)`。
  - `Life.run`：接住 `LifeCapReached` → 记 `life_cap` 事件、通知 Kris、`self._die(CAP_CAUSE)`，返回 `"dead"`。
  - 钱包文件多存一个 `spent_brain`（旧文件没有就按 0）。
  - `adam status`：上限是无穷大时写“不设每月上限”；有每条命的上限时多写一句“这条命已花 $x / 上限 $y”。
- [ ] **Step 4: 跑测试，确认通过**
- [ ] **Step 5: Commit** `沙盒里可以用真的大脑加速跑；每条命花的真钱有上限，到了就结束并留下报告`

---

### Task 3: 一批个体

**Files:**
- Create: `adam/cohort.py`
- Modify: `adam/cli.py`（`cohort new / run / status`）、`adam/life.py`（`Life.birth(..., make_current=True)`）
- Test: `tests/test_cohort.py`

**Interfaces:**
- Consumes: Task 1 的特质和 `world_seed`；Task 2 的上限。
- Produces:
  - `cohort.VARY = 0.3`、`cohort.MOOD_VARY = 0.15`、`cohort.DEFAULT_CAP = 5.0`
  - `cohort.spawn(base: Genome, name: str, n: int) -> list[Genome]`（id = `<name>-a`、`-b`…；同名同结果）
  - `cohort.write(genomes, root: Path) -> list[Path]`（`<root>/<name>/<id>.yaml`，已存在的不覆盖）
  - `cohort.prepare(cfg, cap) -> Config`（副本：模拟时钟、沙盒、`life_cap_usd = cap`）
  - `cohort.live_one(cfg, genome_path, max_steps=None) -> str`（没有就出生，有就接着活，跑到死或步数用完）
  - `cohort.run(cfg, name, genomes_root, cap=DEFAULT_CAP, jobs=None, max_steps=None, config_path=None) -> dict`（`jobs=0` 在本进程里一个个跑，否则每个个体一个子进程）
  - `cohort.summarize(cfg, name, genomes_root) -> dict`，并写 `logs/cohorts/<name>/汇总.md` 和 `summary.json`

- [ ] **Step 1: 写失败的测试**

```python
def test_a_cohort_shares_a_draft_and_differs_in_person(tmp_path):
    base = load_genome(GEN1)
    kids = cohort.spawn(base, "c1", 4)
    assert [g.id for g in kids] == ["c1-a", "c1-b", "c1-c", "c1-d"]
    assert all(g.loop_gains == base.loop_gains and g.red_lines == base.red_lines for g in kids)   # 底稿相同
    assert len({json.dumps(g.traits, sort_keys=True) for g in kids}) == 4 and len({g.world_seed for g in kids}) == 4
    for g in kids:
        for k, v in g.traits.items():
            lo, hi = (-1.0, 1.0) if k == "desperation" else (0.0, 1.0)
            assert lo <= v <= hi and abs(v - base.traits[k]) <= cohort.VARY + 1e-9
        assert abs(g.emotion_baseline["joy"] - base.emotion_baseline["joy"]) <= cohort.MOOD_VARY + 1e-9
    assert [g.traits for g in cohort.spawn(base, "c1", 4)] == [g.traits for g in kids]             # 同名同结果
    assert cohort.spawn(base, "c2", 4)[0].traits != kids[0].traits
    paths = cohort.write(kids, tmp_path / "genomes")
    assert load_genome(paths[0]).traits == kids[0].traits and load_genome(paths[0]).world_seed == kids[0].world_seed
    paths[0].write_text(paths[0].read_text(encoding="utf-8").replace("id: c1-a", "id: c1-a\nnotes: 我手改过"), encoding="utf-8")
    cohort.write(kids, tmp_path / "genomes")
    assert "我手改过" in paths[0].read_text(encoding="utf-8")                                        # 不覆盖手改过的

def test_a_cohort_runs_side_by_side_and_reports(tmp_path):      # 用子进程
    cfg_path = write_cfg(tmp_path)
    assert main(["--config", cfg_path, "cohort", "new", "c1", "--base", GEN1, "--n", "2"]) == 0
    assert main(["--config", cfg_path, "cohort", "run", "c1", "--max-steps", "40"]) == 0
    cfg = load_config(cfg_path)
    s = json.loads((Path(cfg.paths.logs_dir) / "cohorts" / "c1" / "summary.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in s["individuals"]] == ["c1-a", "c1-b"] and s["version"] == adam.__version__
    assert all(r["thoughts"] == 40 and r["status"] == "alive" and "traits" in r and "spent_brain" in r for r in s["individuals"])
    assert not (Path(cfg.paths.data_dir) / "current").exists()                  # 不动“当前这条命”
    text = (Path(cfg.paths.logs_dir) / "cohorts" / "c1" / "汇总.md").read_text(encoding="utf-8")
    assert "c1-a" in text and "c1-b" in text
    assert main(["--config", cfg_path, "cohort", "status", "c1"]) == 0

def test_rerun_resumes_and_never_rebirths(tmp_path):
    cfg, root = ..., ...
    cohort.write(cohort.spawn(load_genome(GEN1), "c3", 2), root)
    first = cohort.run(cfg, "c3", root, jobs=0, max_steps=30)
    second = cohort.run(cfg, "c3", root, jobs=0, max_steps=30)
    assert [r["thoughts"] for r in second["individuals"]] == [60, 60]
    born = [e for r in ("c3-a", "c3-b") for e in EventLog(Path(cfg.paths.logs_dir) / "lives" / r, r).read("events.jsonl") if e["kind"] == "birth"]
    assert len(born) == 2

def test_one_crashed_individual_does_not_sink_the_cohort(tmp_path):
    ... 把 c4-b 的基因文件写坏 ...
    s = cohort.run(cfg, "c4", root, jobs=0, max_steps=20)
    rows = {r["id"]: r for r in s["individuals"]}
    assert rows["c4-a"]["thoughts"] == 20 and rows["c4-b"]["status"] == "没跑完" and rows["c4-b"]["error"]

def test_summary_tells_how_each_one_lived(tmp_path):
    ... 跑一个 seed 很小的批次到死 ...
    r = s["individuals"][0]
    assert r["status"] == "dead" and r["cause"] and r["days"] >= 1
    assert set(r["depth"]) <= {"flash", "normal", "deep"} and abs(sum(r["depth"].values()) - 1.0) < 0.01
    for key in ("panics", "truncated", "tastes", "grind_acts", "absorbed_acts", "sleeps", "earned", "strain_max"):
        assert key in r
```

- [ ] **Step 2: 跑测试，确认失败**
- [ ] **Step 3: 实现**
  - `spawn`：`random.Random(f"{name}-{i}")`；每个特质 `clamp(base + uniform(−VARY, VARY))`；`joy`、`anxiety` 同理 ±`MOOD_VARY`；`world_seed = rng.randrange(1, 10**6)`；`notes` 写明“从 <base.id> 生成的个体”。
  - `run`：子进程命令 `[sys.executable, "-m", "adam.cli", "--config", config_path, "cohort", "_one", name, <基因文件>, "--cap", cap, "--max-steps", n]`；等全部结束；任何一个非零退出都记进汇总，不抛。
  - `summarize`：只读日志和 `life.json`，不调用模型。
  - 结束时用 notifier 发一条整批的汇总。
- [ ] **Step 4: 跑测试，确认通过**
- [ ] **Step 5: Commit** `adam cohort：从底稿生成一批各不相同的个体，并排跑完，出一份对照汇总`

---

### Task 4: 文档和版本

**Files:**
- Modify: `adam/__init__.py`、`pyproject.toml`（0.3.1）、`README.md`、`CLAUDE.md`、`config.example.yaml`、`genomes/gen1.yaml`、`logs/README.md`、`docker-compose.yml`（注释里给出跑一批的命令）
- Test: `tests/test_cli.py`（版本号；`adam status` 的上限那一行）

- [ ] **Step 1–4:** 版本测试先失败再通过；README 加“加速的沙盒和一批个体”一节（怎么生成、怎么看基因、怎么在 NAS 上跑、汇总在哪、每条命 $5 是什么意思）；`gen1.yaml` 写上五个新特质（0.5）和说明。
- [ ] **Step 5: Commit** `0.3.1：文档——加速的沙盒、一批个体、五个新的个体特质`

模拟（写在 `/tmp/`，不进仓库）：用模拟大脑跑一批 4 个到死，看四个个体的活法是不是不一样（活的天数、睡眠、把时间花在哪），记进账本。

---

## 执行中的改动

照计划做的过程中，下面这些地方和上面写的不一样（每一条的理由和代价都记在了 PR 说明里）：

- **提示词版本也升了（p4 → p5）。** 上面写“没有改给大脑的文字”，不对：临终的回顾需要一句第一人称的话来说这个新的死因，
  否则大脑会被告知“我的钱即将用完（实验额度用完（不是它自己造成的））”。现在是“我的生命将要结束（给这一世的额度用完了，不是我自己造成的）”。
- **模拟时钟下一律不用每月上限**（模拟大脑也一样），因为模拟时钟下“休眠到下个月”自己永远醒不来。原来测每月上限的那个测试改成在真实时钟的规则下跑。
- **不另发“到上限了”的通知**：死亡通知里已经带着死因。`events.jsonl` 里有 `life_cap`。
- **两次调用之间的 1 秒，从上一次调用结束算起。**
- Task 3 的 `jobs=0` 改成 `serial=True`（命令行 `--serial`）；`run()` 多了 `child=[...]`（启动一个个体的命令，测试里换成不上网的入口）；
  `write(genomes, folder)` 的第二个参数是这一批的文件夹。
- **个体的编号是基因文件的名字**（`c1-a.yaml` → `c1-a`），不看文件里的 `id:`。
- **`cohort new` 遇到已有的批次会拒绝**（提示换个名字），不是悄悄跳过。
- 计划之外加的：`cohort run` 被停掉（SIGTERM）时把每个个体的进程也停下；全都已经死了的批次再跑一次不重复通知；
  大脑暂时出不来时等 60 秒再试（连着 30 次不行就先停下）；汇总里用“每天睡几小时”代替“睡了几觉”；
  读日志时跳过别的进程写到一半的行；`docker-compose.yml` 里专门的 `cohort` 服务（跑完不重启）；`adam status` 写出实际起作用的上限。
- 多写的测试：更看重自由的个体被钱逼着干活时更觉得没劲；同一笔钱对更早开始慌的个体分量更重；模拟时钟下换成真的大脑；睡着时到了上限。

## 独立审查之后的改动

审查者（没看过实现过程的另一个会话）读了整个分支，结论是“修正后可以合并”：1 处必须修、7 处应该修。都修了，每一处先写出能重现它的测试、看着它失败、再改到通过：

- **加速必须有每条命的花费上限。** 之前在 `adam cohort run` 之外手动配出“沙盒 + 模拟时钟 + 真的大脑”时，每月上限被去掉了，而每条命的上限默认是 0——等于没有任何上限。现在出生、接着跑、换脑时都查：没有上限就拒绝，并说明缺什么。`--cap` 不能小于等于 0。
- **时钟、世界、上限、账号窗口、够不够得着外面，出生时定下**（记在 `life.json` 的 `own` 里），之后改配置对已经出生的命不起作用，只记一条 `config_ignored`。之前这道检查看的是配置：把一条真实世界里的命的配置改成“沙盒 + 模拟时钟”，它就会被加速。
- **一批个体有自己的账号窗口**（`data/cohorts/<批次名>/accounts/`）。之前它们会拿走留给按真实时间活着的那条命的消息。当时我还把它们的读网页和通用 HTTP 接口关掉了（`tools.offline`）；这一条 Kris 后来改了，见下面。
- **同一批不能同时跑两遍**（`run.lock`）。
- **汇总写明还活着的个体为什么停下**；密钥不对、账户没钱这类等也没用的错误不再干等半小时。
- **汇总里每个数都有测试钉住**（手写一份日志，逐项核对）；`--cap` 从命令行到每个个体进程的整条路有测试。
- **临终的调用不管出什么错都走完**（之前只接住“大脑出不来”，别的错会让它卡在临终、每次重试再付一遍钱）。
- 心情的底色整个只挪 ±0.15（之前 joy 和 anxiety 各挪 ±0.15，合起来最多 ±0.30）；汇总表头的版本和大脑取自这一批自己记下的；文档里的 Docker 接着跑的步骤、升级前先结束正在活着的那条命。

## Kris 看过之后定的（2026-12-04）

- **一批个体可以读网页、用通用 HTTP 接口。** `cohort.prepare()` 不再把 `tools.offline` 设成 true，照 `config.yaml` 来（默认够得着）。
  随之而来：登记过、有钥匙的服务，一批里的每个个体都能用。所以这一批自己的账号窗口挂在主窗口下面，`adam revoke` 收回的钥匙对它们也算收回。
- **一批个体的账号申请不再通知**（太多了）。申请照样记在这一批自己的窗口里，每个个体递过哪些写进汇总。按真实时间活着的那条命的申请照旧通知。
