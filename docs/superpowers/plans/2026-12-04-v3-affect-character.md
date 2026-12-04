# v3 补充：情绪、性格与热爱 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 情绪真的改变它的脑子怎么转（想得了多久、心里装得下什么、快慢、事情在心里的感觉），鲁莽 = 情绪 × 性格，每类事“带不带劲”由它自己活出来。

**Architecture:** 全部在心智层里做，不调用模型、不碰钱包、不替它选行动。`affect.py` 算出清醒程度、热度、此刻的滋味、快慢；`mind.py` 和 `workspace.py` 用它们决定能想多深、谁上台；`intuition.py` 的账本用上“当时的感受”变成带劲 / 没劲；`life.py` 把它们接进一个念头的回路并记日志。

**Tech Stack:** Python 3.11，pytest，模拟大脑和模拟时钟。

**Spec:** Claude Docs《数字生命框架 · 设计文档 v0.2》「v3 设计」标签页的“情绪、性格与热爱”一节（Kris 2026-12-04 批准）。

## Global Constraints

- 两条硬规则不动；框架不替它选行动；给大脑的文字全部第一人称，不出现“我很冲动”“我现在很慌，所以……”这类描述。
- 需要、情感、预感、想起都不调用模型；心智层模块不碰钱包；不依赖任何一家模型的功能（不用采样温度）。
- 不按名字模拟激素。新增的内部量只有两个：`Affect.felt`（此刻这种滋味有多强）、`Affect.absorbed`（此刻有多投入，负数 = 被磨着），都会自己退，大约一小时退掉一半。
- 临界点：`impulsive` 0.5 → 0.7；1.0 → 0.55；0.0 → 0.85。过了临界点再高 0.2，清醒程度降到底。
- 热度满时（居中的个体）：冲动、外面刚发生的事 +40%；教训、心事、走神想起的旧事 −50%。幅度随 `impulsive` 在 0.5 倍到 1.5 倍之间。消息和预感不变。
- 染色：怕 / 气最多 ∓0.15；蔫 / 顺是一半。只改“感觉到”的把握，不改账本。
- 长期紧张最高时：清醒程度 ×0.6，热度 +0.3，好的感受 ×0.6。有感觉的好事、带劲的事让长期紧张消退（基因的 `undo`）。
- 快慢：做完一件事后的间隔 60 秒最多缩到 30 秒；低落时最多 ×1.5。
- 投入满时：“想歇”的冲动减半，困对“能想多长”的折扣减半；身体的困意照常累积。
- `decisions.jsonl` 里 `ntfy_digest.py` 用的键不改名。版本仍是 0.3.0 / p4（还没有一条命在这个版本上出生）。
- 第一代基因 `impulsive: 0.5`【Kris】。

## Review Focus

1. 向下的螺旋：紧张 → 想不清 → 做砸 → 更紧张。要有出路：睡眠、有感觉的好事、带劲的事都让长期紧张下降（Task 1 的 `test_good_things_undo_strain`，Task 5 的模拟）。
2. 慌的时候念头只有 120 个 token，真的大脑可能写不到“→”那一行就被截断。模拟大脑测不出来；`truncated` 已经记进日志，上线后看。
3. 钱紧的命：念头更密又更常“认真想”，花得更快。Task 5 的模拟里对比花费。
4. 心情差的时候所有事都变成“没劲”，于是做什么都算磨。一类平平常常做成的事，在坏心情里做，不该变成没劲（Task 3 的 `test_routine_work_in_a_bad_mood_is_not_dull`）。
5. 旧的存档和基因文件没有新字段：要能照常加载（Task 1 的 `test_old_saves_and_genomes_still_load`）。

---

### Task 1: 冲动特质与情感核心

**Files:**
- Modify: `adam/genome.py`（`DEFAULT_TRAITS`）、`genomes/gen1.yaml`、`adam/state.py`（`Affect`）、`adam/affect.py`
- Test: `tests/test_foundation.py`、`tests/test_affect.py`

**Interfaces:**
- Produces:
  - `DEFAULT_TRAITS["impulsive"] = 0.5`；`Affect.felt: float = 0.0`；`Affect.absorbed: float = 0.0`
  - `affect.knee(g) -> float`
  - `affect.clarity(inner, g, sleepiness: float) -> float`（0.12…1）
  - `affect.heat(inner, g) -> float`（0…1.5）
  - `affect.stance(a) -> tuple[str, float]`（`"怕" | "气" | "蔫" | "顺" | ""`，强度 0…1）
  - `affect.tilt(a) -> float`（−0.15…0.15）
  - `affect.tempo(inner, g) -> float`（0.5…1.5）
  - `affect.appraise(..., strain: float = 0.0)`；`affect.apply(a, ap, g=None)`；`affect.settle` 让 `felt`、`absorbed` 退掉

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_foundation.py
def test_old_saves_and_genomes_still_load():
    g = Genome(id="old", traits={"curiosity": 0.9})
    assert g.t("impulsive") == 0.5
    inner = Inner.from_dict({"vitals": {}, "affect": {"valence": -0.2, "arousal": 0.4, "strain": 0.1, "word": "失望"},
                             "needs": {}})
    assert inner.affect.felt == 0.0 and inner.affect.absorbed == 0.0
    assert load_genome("genomes/gen1.yaml").t("impulsive") == 0.5

# tests/test_affect.py
def person(impulsive=0.5): return Genome(id="p", traits={"impulsive": impulsive})
def state(**kw):
    inner = Inner.fresh(G)
    for k, v in kw.items(): setattr(inner.affect if hasattr(inner.affect, k) else inner.vitals, k, v)
    return inner

def test_clarity_holds_until_the_knee_then_collapses():
    assert A.knee(person(0.5)) == pytest.approx(0.7) and A.knee(person(1.0)) == pytest.approx(0.55)
    assert A.knee(person(0.0)) == pytest.approx(0.85)
    assert A.clarity(state(arousal=0.3), G, 0.2) == A.clarity(state(arousal=0.69), G, 0.2) == 1.0
    assert 0.4 < A.clarity(state(arousal=0.8), G, 0.2) < 0.7
    assert A.clarity(state(arousal=0.9), G, 0.2) == A.clarity(state(arousal=1.0), G, 0.2) == pytest.approx(0.2)
    # 同样的慌：沉得住气的还清醒，冲动的已经不行了
    assert A.clarity(state(arousal=0.75), person(0.0), 0.2) == 1.0 > A.clarity(state(arousal=0.75), person(1.0), 0.2)

def test_tiredness_strain_and_health_cloud_the_mind():
    clear = A.clarity(state(), G, 0.2)
    assert A.clarity(state(), G, 1.0) == pytest.approx(0.5 * clear)
    assert A.clarity(state(strain=1.0), G, 0.2) == pytest.approx(0.6 * clear)
    assert A.clarity(state(health=0.0), G, 0.2) == pytest.approx(0.6 * clear)
    assert A.clarity(state(absorbed=1.0), G, 1.0) == pytest.approx(0.75 * clear)   # 投入时困的折扣减半
    assert A.clarity(state(absorbed=-1.0), G, 0.8) < A.clarity(state(), G, 0.8)    # 被磨着的时候更累

def test_heat_comes_from_tension_strain_and_temperament():
    assert A.heat(state(arousal=0.5), G) == 0.0 and A.heat(state(arousal=0.9), G) == pytest.approx(1.0)
    assert A.heat(state(arousal=0.5, strain=1.0), G) == pytest.approx(0.3)
    assert A.heat(state(arousal=0.9), person(1.0)) == pytest.approx(1.5)
    assert A.heat(state(arousal=0.9), person(0.0)) == pytest.approx(0.5)

def test_stance_tells_fear_from_anger_and_tints_expectations():
    assert A.stance(Affect(valence=-0.5, arousal=0.7)) == ("怕", 0.5)
    assert A.stance(Affect(valence=-0.5, arousal=0.3)) == ("蔫", 0.5)
    assert A.stance(Affect(valence=0.5, arousal=0.3)) == ("顺", 0.5)
    assert A.stance(Affect(valence=0.0, arousal=0.3)) == ("", 0.0)
    assert A.stance(Affect(valence=-0.5, arousal=0.7, word="憋屈", felt=0.5))[0] == "气"   # 有具体的滋味时，看滋味
    assert A.stance(Affect(valence=0.3, arousal=0.3, word="发慌", felt=0.3))[0] == "怕"
    assert A.stance(Affect(valence=0.0, arousal=0.3, word="憋屈", felt=0.05)) == ("", 0.0)  # 退到感觉不到
    assert A.tilt(Affect(valence=-1.0, arousal=0.8)) == pytest.approx(-0.15)
    assert A.tilt(Affect(word="憋屈", felt=0.5)) == pytest.approx(0.15)
    assert A.tilt(Affect(valence=-1.0, arousal=0.3)) == pytest.approx(-0.075)
    assert A.tilt(Affect(valence=1.0, arousal=0.3)) == pytest.approx(0.075)

def test_tempo_quick_when_wound_up_slow_when_low():
    assert A.tempo(state(arousal=0.3), G) == 1.0
    assert A.tempo(state(arousal=0.9), G) == pytest.approx(0.5)
    assert A.tempo(state(arousal=0.9), person(0.0)) == pytest.approx(0.75)
    assert A.tempo(state(valence=-1.0, arousal=0.3), G) == pytest.approx(1.5)

def test_a_feeling_fades_in_about_an_hour():
    inner = Inner.fresh(G)
    A.apply(inner.affect, Appraisal(0.6, -1, "憋屈"))
    assert inner.affect.felt == pytest.approx(0.6)
    A.settle(inner, G, 1.0)
    assert inner.affect.felt == pytest.approx(0.3) and inner.affect.word == "憋屈"
    for _ in range(3): A.settle(inner, G, 1.0)
    assert inner.affect.word == "" and inner.affect.felt == 0.0
    inner.affect.absorbed = 0.8
    A.settle(inner, G, 1.0)
    assert inner.affect.absorbed == pytest.approx(0.4)

def test_strain_blunts_joy():
    kw = dict(g=G, ok=True, usd=1.0, burn_per_day=0.3, survival_gap=0.5, touched_gap=0.8, value_stake=0.0,
              expected=0.2, novelty=0.0, blocked=False, sleepiness=0.2)
    fresh, worn = A.appraise(**kw), A.appraise(**kw, strain=1.0)
    assert worn.strength == pytest.approx(0.6 * fresh.strength)
    bad = dict(kw, ok=False, expected=0.9)
    assert A.appraise(**bad, strain=1.0).strength == A.appraise(**bad).strength   # 坏事不打折

def test_good_things_undo_strain():
    a = Affect(valence=-0.4, arousal=0.6, strain=0.8)
    A.apply(a, Appraisal(0.5, 1, "得意"), G)
    assert a.strain == pytest.approx(0.8 - G.gain("undo") * 0.2 * 0.5)
    b = Affect(strain=0.8)
    A.apply(b, Appraisal(0.5, -1, "失望"), G)
    assert b.strain == 0.8
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `timeout 60 python -m pytest tests/test_affect.py tests/test_foundation.py -q`
Expected: 新测试 FAIL（`AttributeError: knee` / `felt`）。

- [ ] **Step 3: 实现**

- `knee = 0.7 + 0.3 * (0.5 - impulsive)`；清醒程度的唤起部分：临界点以前 1.0，到 `knee + 0.2` 线性降到 0.2。
- `clarity = 唤起部分 × (1 − 0.5 × 疲劳) × (0.6 + 0.4 × health) × (1 − 0.4 × strain)`；疲劳 = `clamp((sleepiness − 0.5) / 0.5) × clamp(1 − 0.5 × absorbed, 0.5, 1.5)`，再 clamp 到 0…1。
- `heat = clamp((arousal − 0.5) / 0.4 + 0.3 × strain) × (0.5 + impulsive)`。
- `stance`：`felt ≥ FELT` 且感觉词属于某一族时看感觉词（怕：发慌；气：憋屈；蔫：泄气、失望；顺：得意、踏实、松了口气），强度 `clamp(felt × 2)`；否则看心情：`valence < −0.3 且 arousal > 0.55` → 怕；`valence < −0.3` → 蔫；`valence > 0.25` → 顺；强度 `clamp(|valence|)`。
- `tilt`：怕 −0.15、气 +0.15、蔫 −0.075、顺 +0.075，乘强度。
- `tempo`：`arousal > 0.5` → `1 − 0.5 × clamp((arousal − 0.5) / 0.4) × min(1, 0.5 + impulsive)`；蔫 → `1 + 0.5 × 强度`；否则 1。
- `apply`：有感觉的评价把 `felt` 设成 `max(felt, strength)`；好的而且给了 `g`：`strain −= undo × 0.2 × strength`。
- `settle`：`felt`、`absorbed` 乘 `0.5 ** hours`；`felt < 0.06` 时清掉感觉词（替换原来“一次过了两小时才清”的规则）。
- `appraise(strain)`：好事的强度 × `(1 − 0.4 × strain)`。

- [ ] **Step 4: 跑测试，确认通过**

Run: `timeout 110 python -m pytest -q`
Expected: 全部 PASS。

- [ ] **Step 5: Commit** `v3: 冲动特质；清醒程度、热度、此刻的滋味、快慢`

---

### Task 2: 想多深与舞台

**Files:**
- Modify: `adam/mind.py`（`depth_of`、`tokens_for`）、`adam/workspace.py`（`bias`）、`adam/life.py`（只改 `tokens_for` 的调用，保持套件通过）
- Test: `tests/test_thought.py`、`tests/test_workspace.py`

**Interfaces:**
- Consumes: `affect.clarity`
- Produces:
  - `mind.depth_of(*, arousal, survival_gap, has_message, unfamiliar, quiet, clarity: float = 1.0) -> str`
  - `mind.tokens_for(depth: str, cfg: MindConfig, clarity: float) -> int`；`mind.MIN_TOKENS = 120`；`mind.CLEAR = 0.6`；`mind.FOGGY = 0.35`
  - `workspace.bias(cands: list[Candidate], heat: float) -> None`；`workspace.NEAR = ("impulse", "world")`；`workspace.FAR = ("lesson", "concern", "wander")`

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_thought.py
def test_depth_needs_a_reason_and_a_clear_head():
    base = dict(arousal=0.5, survival_gap=0.2, has_message=False, unfamiliar=False, quiet=False)
    assert depth_of(**base) == "normal" and depth_of(**{**base, "quiet": True, "arousal": 0.3}) == "flash"
    for why in ({"has_message": True}, {"arousal": 0.75}, {"survival_gap": 0.8}, {"unfamiliar": True}):
        assert depth_of(**{**base, **why}, clarity=1.0) == "deep"
        assert depth_of(**{**base, **why}, clarity=0.5) == "normal"     # 不够清醒：值得认真想也只能平常想
        assert depth_of(**{**base, **why}, clarity=0.2) == "flash"      # 慌到头：只剩一闪念
    assert depth_of(**base, clarity=0.2) == "flash"

def test_length_follows_clarity_but_never_too_short_to_act():
    cfg = MindConfig()
    assert tokens_for("flash", cfg, 1.0) == 200 and tokens_for("deep", cfg, 1.0) == 1500
    assert tokens_for("normal", cfg, 0.5) == 300
    assert tokens_for("flash", cfg, 0.2) == MIN_TOKENS == 120 < tokens_for("flash", cfg, 1.0)

# tests/test_workspace.py
def test_when_hot_the_near_gets_louder_and_the_far_fades():
    def cands():
        return [Candidate("impulse", "想挣点钱", 0.5), Candidate("world", "外面有变化", 0.5),
                Candidate("lesson", "我知道：别急", 0.6), Candidate("concern", "那个项目", 0.6),
                Candidate("wander", "很久以前", 0.3), Candidate("message", "消息", 1.0), Candidate("gut", "没底", 0.5),
                Candidate("memory", "上次", 0.5)]
    cool, hot, wild = cands(), cands(), cands()
    bias(cool, 0.0); bias(hot, 1.0); bias(wild, 1.5)
    sal = lambda cs: {c.src: round(c.salience, 3) for c in cs}
    assert sal(cool) == sal(cands())
    assert sal(hot) == {"impulse": 0.7, "world": 0.7, "lesson": 0.3, "concern": 0.3, "wander": 0.15,
                        "message": 1.0, "gut": 0.5, "memory": 0.5}
    assert sal(wild)["impulse"] == 0.8 and sal(wild)["lesson"] == 0.15
    stage = [c.src for c in compete(hot, 4) if c.on]
    assert "lesson" not in stage and "concern" not in stage and "impulse" in stage   # 克制靠的东西不在场了
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `timeout 60 python -m pytest tests/test_thought.py tests/test_workspace.py -q`
Expected: FAIL（`clarity` 参数不存在、`bias` 不存在）。

- [ ] **Step 3: 实现**

- `depth_of`：`clarity < FOGGY` → `flash`；值得认真想（原来四个条件不变）→ `clarity ≥ CLEAR` 时 `deep`，否则 `normal`；`quiet 且 arousal < 0.4` → `flash`；否则 `normal`。
- `tokens_for = max(MIN_TOKENS, round(base × clamp(clarity, 0.0, 1.0)))`。
- `bias`：近的 `× (1 + 0.4 × heat)`，远的 `× (1 − 0.5 × heat)`，结果 clamp 到 0…1；别的不动。
- `life.py`：调用改成 `tokens_for(depth, self.cfg.mind, A.clarity(self.inner, g, sleepy))`（完整接线在 Task 4）。
- 旧测试 `test_depth_*`、`test_tokens_*` 里和新规则冲突的断言，改成上面的。

- [ ] **Step 4: 跑测试，确认通过**

Run: `timeout 110 python -m pytest -q`
Expected: 全部 PASS。

- [ ] **Step 5: Commit** `v3: 想多深由值不值得和清不清醒两样决定；心里热的时候眼前压过长远`

---

### Task 3: 带劲与投入

**Files:**
- Modify: `adam/intuition.py`（`Gut`）、`adam/needs.py`（`impulses`）、`adam/affect.py`（`engage`）
- Test: `tests/test_intuition.py`、`tests/test_needs.py`、`tests/test_affect.py`

**Interfaces:**
- Produces:
  - `Gut.liking(kind) -> float`（−1…1；经验不到 1.5 次算 0）
  - `Gut.engagement(kind, stake: float = 0.0) -> float`（`liking + 0.3 × stake`，−1…1）
  - `Gut.taste(kind, stake: float = 0.0) -> str | None`（`≥ 0.2` → “这类事我做着带劲”；`≤ −0.15` → “这类事做着没劲”）
  - `Gut.feeling(kind, g, tilt: float = 0.0) -> str | None`
  - `intuition.felt_value(sign: int, strength: float, mood: float) -> float`（`0.7 × sign × strength + 0.3 × mood`，记进账本的“当时的感受”）
  - `needs.impulses(needs, g, absorbed: float = 0.0, anger: float = 0.0) -> list[Impulse]`
  - `affect.engage(inner, g, e: float, pushed: bool) -> str`（`"absorbed" | "grind" | ""`）

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_intuition.py
def lived(kind, feelings, ok=True):
    gut = Gut()
    for f in feelings: gut.observe(kind, ok, 0.0, f, G, 1)
    return gut

def test_liking_grows_out_of_how_things_felt():
    assert lived("project", [0.4, 0.4, 0.4]).taste("project") == "这类事我做着带劲"
    assert lived("sandbox:business", [-0.3, -0.3, -0.3], ok=False).taste("sandbox:business") == "这类事做着没劲"
    assert lived("diary", [0.4]).taste("diary") is None                    # 只做过一次：还说不上
    assert Gut().taste("never") is None and Gut().liking("never") == 0.0
    assert lived("project", [0.1, 0.1, 0.1]).taste("project") is None
    assert lived("project", [0.1, 0.1, 0.1]).taste("project", stake=0.6) == "这类事我做着带劲"   # 和在乎的东西有关

def test_routine_work_in_a_bad_mood_is_not_dull():
    v = felt_value(1, 0.05, -0.4)          # 平平常常做成了，当时心情很差
    assert lived("sandbox:business", [v] * 8).taste("sandbox:business") is None

def test_felt_value_is_mostly_the_thing_itself():
    assert felt_value(1, 0.5, 0.0) == pytest.approx(0.35) and felt_value(-1, 0.5, 0.2) == pytest.approx(-0.29)

def test_mood_tints_the_feeling_but_not_the_ledger():
    gut = lived("sandbox:academic", [0.0] * 4)                 # 四次都成了：心里有数
    assert gut.feeling("sandbox:academic", G) == "这类事我心里有数"
    assert gut.feeling("sandbox:academic", G, tilt=-0.15) is None          # 怕的时候没那么有数了
    shaky = Gut(); [shaky.observe("x", i % 2 == 0, 0.0, 0.0, G, i) for i in range(6)]
    before = shaky.expect("x", G)
    assert shaky.feeling("x", G) is None and shaky.feeling("x", G, tilt=-0.15) == "这类事最近不太顺"
    assert shaky.expect("x", G) == before

# tests/test_needs.py
def test_absorbed_feels_less_tired_and_anger_wants_its_own_way():
    needs = {"survival": 0.0, "rest": 0.6, "competence": 0.0, "autonomy": 0.5, "novelty": 0.0}
    plain = {i.need: i.strength for i in N.impulses(needs, G)}
    deep_in = {i.need: i.strength for i in N.impulses(needs, G, absorbed=1.0)}
    assert plain["rest"] == 0.6 and "rest" not in deep_in                  # 0.3，不到变成冲动的程度
    worn = {i.need: i.strength for i in N.impulses(needs, G, absorbed=-1.0)}
    assert worn["rest"] == pytest.approx(0.9)
    angry = {i.need: i.strength for i in N.impulses(needs, G, anger=1.0)}
    assert angry["autonomy"] == pytest.approx(0.65) and angry["rest"] == 0.6

# tests/test_affect.py
def test_engaging_work_absorbs_and_eases_strain():
    inner = Inner.fresh(G); inner.affect.strain = 0.5
    assert A.engage(inner, G, 0.6, pushed=True) == "absorbed"
    assert inner.affect.absorbed == pytest.approx(0.6) and inner.affect.strain < 0.5 and inner.needs["autonomy"] == 0.0

def test_dull_work_done_for_money_grinds():
    inner = Inner.fresh(G)
    assert A.engage(inner, G, -0.4, pushed=True) == "grind"
    assert inner.affect.absorbed == pytest.approx(-0.4) and inner.affect.strain == pytest.approx(0.016)
    assert inner.needs["autonomy"] == pytest.approx(0.04)
    free = Inner.fresh(G)
    assert A.engage(free, G, -0.4, pushed=False) == "" and free.affect.absorbed == 0.0     # 没人逼着：不算磨
    assert A.engage(Inner.fresh(G), G, 0.05, pushed=True) == ""
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `timeout 60 python -m pytest tests/test_intuition.py tests/test_needs.py tests/test_affect.py -q`
Expected: FAIL（`taste`、`felt_value`、`engage` 不存在；`impulses` 不接受 `absorbed`）。

- [ ] **Step 3: 实现**

- `liking = clamp(mood / n, −1, 1)`，`n < 1.5` 时为 0。`feeling` 用 `clamp(expect + tilt)` 判断，账本不动。
- `impulses`：休息的强度 `× clamp(1 − 0.5 × absorbed, 0.5, 1.5)`，自主的强度 `× (1 + 0.3 × anger)`，都在和 `IMPULSE_AT` 比之前算，再 clamp 到 0…1。
- `engage`：`e ≥ 0.2` → `absorbed = max(absorbed, e)`（原来是负的就直接设成 `e`），`strain −= undo × 0.1 × e`，返回 `"absorbed"`；`e ≤ −0.15 且 pushed` → `absorbed = min(absorbed, e)`，`strain += 0.04 × |e|`，`needs["autonomy"] += 0.1 × |e|`，返回 `"grind"`；否则 `""`。

- [ ] **Step 4: 跑测试，确认通过**

Run: `timeout 110 python -m pytest -q`
Expected: 全部 PASS。

- [ ] **Step 5: Commit** `v3: 每类事带不带劲由经历长出来；投入时不觉得累，被磨着更累`

---

### Task 4: 接进一个念头的回路，记日志

**Files:**
- Modify: `adam/life.py`（`_moment`、`_consequence`、`_rest`、`_log_moment`、`_log_state`）、`adam/sleep.py`（睡后清掉 `felt`、`absorbed`）
- Test: `tests/test_life.py`、`tests/test_whole_life.py`

**Interfaces:**
- Consumes: Task 1–3 的全部。
- Produces: `decisions.jsonl` 新键 `mind = {clarity, heat, stance, stance_strength, tilt, tempo}`、`engage = {liking, engagement, absorbed, how}`（没做事时 `engage` 为 `None`）；`state.jsonl` 新键 `absorbed`。`_consequence(..., pushed: bool = False)`。

- [ ] **Step 1: 写失败的测试**（`tests/test_life.py`，用已有的 `Script`、`born`、`decisions`、`thoughts`）

```python
def test_panic_leaves_only_a_flash_even_for_a_message(tmp_path):
    life = born(tmp_path, Script(["嗯。", "嗯。"]), "L40")
    life.desk.tell("L40", "有件急事")
    life.inner.affect.arousal, life.inner.affect.valence = 0.95, -0.6
    life.run(max_steps=1)
    d = decisions(life)[0]
    assert d["depth"] == "flash" and d["params"]["max_tokens"] == 120 and d["params"]["thinking"] is False
    assert d["mind"]["clarity"] < 0.35 and d["mind"]["stance"] == "怕" and d["slots"] == 4

def test_same_fright_different_temperaments(tmp_path):
    def run(name, impulsive):
        life = Life.birth(Genome(id=name, traits={"impulsive": impulsive}), sim_cfg(tmp_path / name),
                          client=Script(["嗯。"]), life_id=name, transport=PAGE)
        life.desk.tell(name, "有件急事")
        life.inner.affect.arousal = 0.78
        life.run(max_steps=1)
        return decisions(life)[0]
    steady, rash = run("steady", 0.0), run("rash", 1.0)
    assert steady["depth"] == "deep" and rash["depth"] == "flash"
    assert steady["mind"]["clarity"] == 1.0 > rash["mind"]["clarity"] and rash["mind"]["heat"] > steady["mind"]["heat"]

def test_when_hot_lessons_and_concerns_leave_the_stage(tmp_path):
    def stage(arousal):
        life = born(tmp_path / str(arousal), Script(["嗯。"]), f"L41{int(arousal * 10)}")
        life.inner.needs.update(survival=0.6, novelty=0.6, competence=0.5)
        life.self_.open_concern("答应过要写完的那篇东西", "project", 0.62, "carried", 0)
        life.inner.affect.arousal = arousal
        life.run(max_steps=1)
        return {c["src"] for c in decisions(life)[0]["stage"] if c["on"]}
    assert "concern" in stage(0.3) and "concern" not in stage(0.95) and "impulse" in stage(0.95)

def test_thoughts_come_faster_when_wound_up(tmp_path):
    def gap(arousal):
        clock = FakeClock(SIM_START)
        client = Script(["写点东西。\\n→ 做：diary 记一笔", "嗯。"], clock=clock)
        life = born(tmp_path / str(arousal), client, f"L42{int(arousal * 10)}", clock=clock)
        life.inner.affect.arousal = arousal
        life.run(max_steps=2)
        return client.times[1] - client.times[0]
    assert gap(0.3) == 60 and gap(0.95) == 30

def test_what_it_enjoys_shows_up_as_a_feeling_and_keeps_it_going(tmp_path):
    client = Script(["写点东西。\\n→ 做：diary 记一笔"] * 3 + ["嗯。"])
    life = born(tmp_path, client, "L43")
    for i in range(3):
        life.gut.observe("diary", True, 0.0, 0.5, life.genome, i)
    life.inner.vitals.sleep_pressure = 0.85
    life.run(max_steps=2)
    d = decisions(life)
    assert d[0]["engage"]["how"] == "absorbed" and d[0]["engage"]["liking"] > 0.2
    assert "写日记：这类事我做着带劲" in thoughts(client)[1].prompt
    assert all(i["need"] != "rest" or i["strength"] < 0.6 for i in d[1]["impulses"])    # 感觉不到那么累
    assert d[1]["needs"]["rest"] > 0.8                                                 # 身体的困照常在

def test_a_job_done_only_for_money_wears_it_down_even_when_it_pays(tmp_path):
    cfg = sim_cfg(tmp_path, seed_usd=1.0)
    client = Script(['干活。\\n→ 做：sandbox {"op": "look"}', "嗯。"])
    life = born(tmp_path, client, "L44", cfg)
    for i in range(4):
        life.gut.observe("sandbox:look", True, 0.0, -0.4, life.genome, i)
    life.inner.needs["survival"] = 0.8
    before = life.inner.needs["autonomy"]
    life.run(max_steps=1)
    d = decisions(life)[0]
    assert d["strongest_need"] == "survival" and d["result"]["ok"] and d["engage"]["how"] == "grind"
    assert d["needs"]["autonomy"] > before and life.inner.affect.absorbed < 0 and life.inner.affect.strain > 0

def test_sleep_clears_the_passing_feeling(tmp_path):
    client = Script(["困了。\\n→ 歇：睡", "醒了。"], other={"consolidate": DAY_JSON})
    life = born(tmp_path, client, "L45")
    life.inner.vitals.sleep_pressure = 0.9
    life.inner.affect.word, life.inner.affect.felt, life.inner.affect.absorbed = "憋屈", 0.6, 0.7
    life.run(max_steps=2)
    assert life.inner.affect.word == "" and life.inner.affect.felt == 0.0 and life.inner.affect.absorbed == 0.0
```

`tests/test_whole_life.py`：每一行决定都有 `mind`；做了事的行都有 `engage`；整条命里出现过 `depth == "flash"`、`"normal"`、`"deep"` 三种。

- [ ] **Step 2: 跑测试，确认失败**

Run: `timeout 110 python -m pytest tests/test_life.py tests/test_whole_life.py -q`
Expected: 新测试 FAIL（`KeyError: 'mind'` 等）。

- [ ] **Step 3: 实现**

`_moment`（在 `A.settle` 之后）：

1. `clear = A.clarity(inner, g, sleepy)`，`hot = A.heat(inner, g)`，`who, how = A.stance(a)`，`tint = A.tilt(a)`。
2. `imps = N.impulses(needs, g, absorbed=a.absorbed, anger=how if who == "气" else 0.0)`。
3. 预感的候选：`gut.feeling(k, g, tint)` 和 `gut.taste(k, self_.stake(kind_name(k)))` 各自成一句，都以“`kind_name(k)`：”开头，`src="gut"`。
4. 走神：原来的条件，或者 `who == "顺" 且 a.arousal ≤ 0.5`。
5. `bias(cands, hot)` 之后再 `compete`。位置数：`slots(...)`，`顺` 且不绷紧且 `g.gain("mood_breadth") > 0` 时 +1；`怕` 且强度 ≥ 0.5 时 −1；原有的绝境规则不动；最少 4。
6. `depth_of(..., clarity=clear)`；`tokens_for(depth, cfg.mind, clear)`。
7. `pushed = bool(imps) and imps[0].need == "survival"`，传给 `_consequence`。

`_consequence`：`appraise(..., strain=a.strain)`；`A.apply(a, ap, g)`；`gut.observe(kind, ok, net, felt_value(ap.sign, ap.strength, a.valence), g, t)`；`th is not None` 时 `e = gut.engagement(kind, stake)`，`how = A.engage(inner, g, e, pushed)`，放进返回的 `info["engage"]`（`liking`、`engagement`、`absorbed`、`how`）。

`_rest`：做完事后的间隔和没事时的间隔都乘 `A.tempo(inner, g)`；它自己说“等 N 分钟”的不乘。

`_log_moment`：加 `mind`、`engage`；`_log_state` 加 `absorbed`。`sleep.consolidate` 末尾：`a.felt = 0.0`、`a.absorbed = 0.0`。

- [ ] **Step 4: 跑测试，确认通过**

Run: `timeout 115 python -m pytest -q`
Expected: 全部 PASS。

- [ ] **Step 5: Commit** `v3: 情绪、性格和带不带劲接进一个念头的回路；每一刻记下清醒程度、热度、滋味、投入`

---

### Task 5: 文档与模拟

**Files:**
- Modify: `README.md`、`CLAUDE.md`、`logs/README.md`、`genomes/gen1.yaml`（注释）、`adam/cli.py`（`status` 加一行）
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: Task 4 的日志键。

- [ ] **Step 1: 写失败的测试**

```python
# tests/test_cli.py：test_birth_run_status_in_simulation 的词表里加上 "清醒" 和 "投入"
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `timeout 60 python -m pytest tests/test_cli.py -q`
Expected: FAIL（`清醒` 不在输出里）。

- [ ] **Step 3: 实现**

- `adam status` 的心情那一行后面加一行：`脑子：清醒 0.xx  热度 0.xx  此刻的滋味 X  投入 ±0.xx`。
- `README.md` 的 v3 介绍表加一行（情绪怎么改变它想事情、性格、带不带劲）；`CLAUDE.md` 结构里 `affect.py`、`intuition.py` 两行补上；规矩里加一条“不按名字模拟激素，不加给人看的数值条”。
- `logs/README.md`：`mind`、`engage`、`absorbed` 三个键。
- `genomes/gen1.yaml`：`impulsive: 0.5` 的注释；`mood_breadth`、`undo` 从“v3 不用”改成现在的用途。

- [ ] **Step 4: 跑测试并做模拟**

Run: `timeout 115 python -m pytest -q`
Expected: 全部 PASS。

模拟（写在 `/tmp/soak/`，不进仓库）：三条 1200 个念头的命（宽裕、钱紧、冲动 1.0 且钱紧），看：三档深度的比例、长期紧张有没有下得来、带劲 / 没劲各出现在哪几类事上、算“磨”的比例、每天的花费。结果记进账本。

- [ ] **Step 5: Commit** `v3: 情绪、性格与热爱的文档；adam status 显示脑子的状态`

---

## 执行中的改动（和上面的步骤不一样的地方）

- **投入和磨按时间算，不按做了几件事算。** `affect.engage` 只记下 `Affect.absorbed`；对长期紧张和“自主”缺口的影响放在 `affect.settle` 里按小时算（投入：紧张每小时多退 `undo × 0.1 × absorbed`；磨：紧张每小时多涨 `0.15 × |absorbed|`，“自主”每小时多涨同样多）。按件算的话，念头越密影响越大。
- **长期紧张按“有多紧张”来攒**（`affect.tension`：有多绷 × 心情有多差），不再是过了一条线才攒。一条快饿死的命在线附近晃了几天，到死紧张只有 0.3，这一节给长期紧张加的那些作用就成了摆设。
- **带不带劲记的是这件事本身好受不好受**（`Appraisal.taste`，不乘“有多意外”）。按情感强度记的话，做熟了的事再也没有感觉，谈不上带劲或没劲。
- 有感觉的好事让长期紧张消退的幅度是 `undo × 0.1 × strength`。

独立审查之后又改的：

- `Appraisal.taste` 不算钱（只看和在乎的东西有多相关）；`felt_value(..., pushed)`：被钱逼着做的事本身难受 0.15。带劲 / 没劲只看 `Gut.liking`，不再另加一遍“和在乎的东西有多相关”。
- “被钱逼着” = 生存缺口 ≥ 0.6，而且这件事本身是为了钱（`serves == "survival"` 或者挣到了钱）。不再看“生存是不是最响的冲动”：重复干同一份活会闷，“新奇”一成了最响的声音就不算被逼着了。
- `affect.settle` 把长的间隔按一刻钟一段地过，投入 / 磨按它们一边退一边起作用来积分。
- `parse_thought(raw, specs, truncated)`：被截断的回复里，最后一行如果是“→”那一行，不照着做。下一刻的“刚才我在想”后面带“……（没想完就断了）”。`mind.min_tokens`（默认 120）进了配置。
- 基因 `loop_gains` 里六个开关：`wound_clarity`、`heat`、`tint`、`tempo`、`strain_mind`、`passion`（1 = 照设计，0 = 关掉）。
- 没改、留给 Kris 定的：心里热的时候最热的三件心事仍在不变的那一段里；大脑不被告知这一刻能写多长。
