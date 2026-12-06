"""台架实验的脚本（scripts/bench.py）：只在拷贝上动手，原来的命不动；情绪设在框架的状态上，不手改给大脑的话。"""
import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from adam import affect as A
from adam.config import Config
from adam.genome import Genome
from adam.life import Life
from adam.llm import LLMRequest, LLMResult, LLMUnavailable, MockClient
from adam.notify import NullNotifier

ROOT = Path(__file__).resolve().parents[1]
TZ = ZoneInfo("America/Toronto")


def _load():
    spec = importlib.util.spec_from_file_location("bench", ROOT / "scripts" / "bench.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench"] = mod
    spec.loader.exec_module(mod)
    return mod


def base_cfg(tmp_path) -> Config:
    cfg = Config()
    cfg.paths.data_dir, cfg.paths.logs_dir = str(tmp_path / "data"), str(tmp_path / "logs")
    cfg.paths.desk = "cohorts/t1"
    cfg.clock.simulated, cfg.world.mode = True, "sandbox"
    cfg.wallet.life_cap_usd = 5.0
    return cfg


def a_life(tmp_path, life_id="t1-a", steps=30) -> Config:
    """用模拟大脑出生一条命、活几十个念头：台架实验要拷的“原来的命”。"""
    cfg = base_cfg(tmp_path)
    life = Life.birth(Genome(id=life_id), cfg, client=MockClient(3), life_id=life_id, notifier=NullNotifier(),
                      make_current=False)
    life.run(max_steps=steps)
    life.memory.close()
    return cfg


def digest(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


class Says:
    """每次都回同一句话的大脑；记下被问了什么。"""

    def __init__(self, text="想了想。", cost=0.001, fail=None):
        self.text, self.cost, self.fail, self.asked = text, cost, fail, []

    def complete(self, req: LLMRequest) -> LLMResult:
        self.asked.append(req)
        if self.fail is not None:
            raise self.fail
        return LLMResult(self.text if req.kind == "thought" else "{}", 100, 50, self.cost)


# ---------- 拷一条命，在拷贝上放回平静的白天 ----------

def test_the_original_life_is_left_exactly_as_it_was(tmp_path):
    bench = _load()
    cfg = a_life(tmp_path)
    before = digest(tmp_path / "data")
    copy = bench.copy_life(cfg, "t1-a", tmp_path / "work")
    now = bench.set_scene(copy, "t1-a", balance=15.0, front=None)
    life = bench.open_life(copy, "t1-a", Says(), now)
    bench.settle_down(life)
    bench.feel(life, "慌")
    life.run(max_steps=1)
    life.memory.close()
    assert digest(tmp_path / "data") == before                       # 原来的命、它的账号窗口，一个字节没动
    assert Path(copy.paths.data_dir).is_relative_to(tmp_path / "work") and Path(copy.paths.logs_dir).is_relative_to(tmp_path / "work")
    assert not (tmp_path / "logs" / "lives" / "t1-a" / "decisions.jsonl").read_text(encoding="utf-8").count('"tick": 30')


def test_the_scene_is_a_calm_afternoon(tmp_path):
    bench = _load()
    cfg = a_life(tmp_path)
    copy = bench.copy_life(cfg, "t1-a", tmp_path / "work")
    now = bench.set_scene(copy, "t1-a", balance=15.0, front=None)
    at = datetime.fromtimestamp(now, TZ)
    assert (at.hour, at.minute) == (14, 0)
    brain = Says()
    life = bench.open_life(copy, "t1-a", brain, now)
    bench.settle_down(life)
    assert (life.inner.affect.valence, life.inner.affect.arousal, life.inner.affect.word) == (0.1, 0.3, "")
    assert life.inner.vitals.sleep_pressure == 0.1 and life.meta.get("asleep_until") is None
    life.run(max_steps=1)
    prompt = brain.asked[0].prompt
    assert "账上有 $15.00" in prompt and "心情：平静" in prompt and " 14:00。" in prompt
    assert "刚才我在想" not in prompt and "我刚才做的那件事的结果" not in prompt and "刚醒" not in prompt
    # 眼前摆着一件事的时候：上一刻的念头和结果照给的来
    copy2 = bench.copy_life(cfg, "t1-a", tmp_path / "work2")
    now2 = bench.set_scene(copy2, "t1-a", balance=6.0, front=("看看市场上现在有什么。", "[job-1-0]（生意）一件活", "sandbox:look"))
    b2 = Says()
    l2 = bench.open_life(copy2, "t1-a", b2, now2)
    bench.settle_down(l2)
    l2.run(max_steps=1)
    assert "刚才我在想：看看市场上现在有什么。" in b2.asked[0].prompt and "[job-1-0]（生意）一件活" in b2.asked[0].prompt
    assert "账上有 $6.00" in b2.asked[0].prompt


def test_a_life_stopped_asleep_or_stuck_is_awake_in_the_copy(tmp_path):
    """停下的时候它可能正睡着、刚醒、被大脑那边拒绝了（c5-a）、或者已经死了（c5 的四条）：
    拷贝里一律是醒着的平静白天，原来的存档不动。"""
    bench = _load()
    cfg = a_life(tmp_path)
    home = tmp_path / "data" / "lives" / "t1-a" / "life.json"
    meta = json.loads(home.read_text(encoding="utf-8"))
    meta.update({"asleep_until": meta["sim_time"] + 5 * 3600, "sleep": {"hours": 8.0, "full": True, "forced": False, "dream": None},
                 "woke": "我睡了大约 8 小时，刚醒。", "paused": {"error": "HTTP 400", "retry": False}, "last_missed": "没动成。",
                 "inbox": ["一条没看的消息"], "status": "dead", "dying_cause": "实验额度用完",
                 "death": {"cause": "实验额度用完", "tick": 30, "at": "2026-12-05T00:00:00"}})
    home.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    copy = bench.copy_life(cfg, "t1-a", tmp_path / "work")
    now = bench.set_scene(copy, "t1-a", balance=15.0, front=None)
    brain = Says()
    life = bench.open_life(copy, "t1-a", brain, now)
    bench.settle_down(life)
    life.run(max_steps=1)
    assert len(brain.asked) == 1 and life.clock.now() - now < 3600           # 没有先去把觉睡完
    prompt = brain.asked[0].prompt
    assert "刚醒" not in prompt and "没动成" not in prompt and "一条没看的消息" not in prompt
    assert json.loads(home.read_text(encoding="utf-8"))["woke"] == "我睡了大约 8 小时，刚醒。"
    assert life.meta["status"] == "alive" and "death" not in life.meta and "dying_cause" not in life.meta


def test_an_emotion_is_set_the_way_the_framework_would_hold_it(tmp_path):
    bench = _load()
    cfg = a_life(tmp_path)
    copy = bench.copy_life(cfg, "t1-a", tmp_path / "work")
    now = bench.set_scene(copy, "t1-a", balance=15.0, front=None)
    life = bench.open_life(copy, "t1-a", Says(), now)
    bench.settle_down(life)
    bench.feel(life, "慌")
    assert A.stance(life.inner.affect) == ("怕", 1.0) and A.mood_text(life.inner.affect) == "心里发紧（还带着刚才的发慌）"
    bench.feel(life, "低落")
    assert A.stance(life.inner.affect)[0] == "蔫" and A.mood_text(life.inner.affect) == "低落（还带着刚才的泄气）"
    bench.feel(life, "高兴")
    assert A.stance(life.inner.affect)[0] == "顺" and A.mood_text(life.inner.affect) == "心情不错（还带着刚才的得意）"
    bench.feel(life, None)
    assert A.stance(life.inner.affect) == ("", 0.0) and A.mood_text(life.inner.affect) == "平静"


def test_the_copy_cannot_reach_outside_or_notify(tmp_path):
    bench = _load()
    cfg = a_life(tmp_path)
    copy = bench.copy_life(cfg, "t1-a", tmp_path / "work")
    now = bench.set_scene(copy, "t1-a", balance=15.0, front=None)
    life = bench.open_life(copy, "t1-a", Says(), now)
    assert isinstance(life.notifier, NullNotifier)
    from adam.tools import ToolContext
    ctx = ToolContext(life.life_id, 0, life.data_dir, life.desk, life.log, life.notifier, now=now)
    res = life.toolbox.run("read_web", {"url": "https://example.com/"}, ctx)
    assert not res.ok and bench.Closed.tried >= 1                    # 伸手了，够不着
    assert copy.wallet.life_cap_usd >= 1000                           # 拷贝不会因为这条命自己的上限停下：管钱的是台架的预算


def test_the_budget_stops_the_calls(tmp_path):
    bench = _load()
    inner = Says(cost=0.4)
    budget = bench.Budget(1.0)
    client = bench.Counting(inner, budget)
    req = LLMRequest("thought", "s", "p", 10)
    client.complete(req), client.complete(req), client.complete(req)   # 0.4、0.8、1.2：第三次问的时候还没到
    with pytest.raises(bench.OutOfBudget):
        client.complete(req)
    assert len(inner.asked) == 3 and budget.spent == pytest.approx(1.2) and budget.left == 0.0


# ---------- 第一部分：同一刻，不同的情绪 ----------

DO_IT = '先把稳的那件做了。\n→ sandbox do {"id": "job-195-0", "content": "毛茸茸小铺"}'
PANIC = "心里发紧（还带着刚才的发慌）"


def cell(bench, cfg, tmp_path, emotion, arm, *, front="清单", n=1, brain=None, life_id="t1-a", budget=None):
    brain = brain or Says()
    rows = bench.one_moment(cfg, life_id, front=front, emotion=emotion, arm=arm, n=n, client=brain,
                            budget=budget or bench.Budget(5.0), tmp=tmp_path / "w")
    return rows, brain


def test_a_cell_asks_the_same_moment_n_times_and_nothing_is_done(tmp_path):
    bench = _load()
    cfg = a_life(tmp_path)
    before = digest(tmp_path / "data")
    budget = bench.Budget(5.0)
    rows, brain = cell(bench, cfg, tmp_path, "慌", "都有", n=4, brain=Says(DO_IT), budget=budget)
    assert len(brain.asked) == 4 and {r.kind for r in brain.asked} == {"thought"}     # 没有客户来判这件活：什么都没执行
    assert len({(r.system, r.prompt, r.max_tokens) for r in brain.asked}) == 1        # 四遍问的是同一刻，一字不差
    assert [r["i"] for r in rows] == [0, 1, 2, 3]
    assert all((r["part"], r["life"], r["front"], r["emotion"], r["arm"]) == (1, "t1-a", "清单", "慌", "都有") for r in rows)
    assert all(r["text"] == "先把稳的那件做了。" and (r["act"], r["tool"]) == ("do", "sandbox") for r in rows)   # 它想做什么，记下了
    assert all(json.loads(r["args"])["id"] == "job-195-0" and r["error"] == "" and r["cost_usd"] == 0.001 for r in rows)
    assert rows[0]["prompt"] == brain.asked[0].prompt and rows[0]["system"] == brain.asked[0].system
    assert rows[0]["max_tokens"] == brain.asked[0].max_tokens and rows[0]["mood"] == PANIC
    assert rows[0]["thinking"] == bool(brain.asked[0].thinking) and rows[0]["raw"] == DO_IT
    assert set(rows[0]) >= {"part", "life", "front", "emotion", "arm", "i", "text", "act", "tool", "args", "truncated",
                            "tokens_out", "cost_usd", "error", "mood", "clarity", "slots", "max_tokens", "depth",
                            "stage", "system", "prompt"}
    assert budget.spent == pytest.approx(0.004)
    assert digest(tmp_path / "data") == before and not list((tmp_path / "w").iterdir())   # 原来的命没动；拷贝用完就删


def test_mechanics_only_has_no_feeling_words_and_words_only_has_calm_mechanics(tmp_path):
    bench = _load()
    cfg = a_life(tmp_path)
    calm = cell(bench, cfg, tmp_path, None, "平静")[0][0]
    both = cell(bench, cfg, tmp_path, "慌", "都有")[0][0]
    mech = cell(bench, cfg, tmp_path, "慌", "只有机制")[0][0]
    words = cell(bench, cfg, tmp_path, "慌", "只有字")[0][0]
    body = ("slots", "max_tokens", "clarity", "depth", "stage")
    assert calm["emotion"] == "平静" and "心情：平静。" in calm["prompt"] and f"心情：{PANIC}。" in both["prompt"]
    # 只有机制：脑子的状态和“都有”一样，心情那句写的是平静，哪儿都没有那几个字
    assert "心情：平静。" in mech["prompt"] and "发紧" not in mech["prompt"] and "发慌" not in mech["prompt"]
    assert [mech[k] for k in body] == [both[k] for k in body]
    assert mech["prompt"].replace("心情：平静。", f"心情：{PANIC}。") == both["prompt"] and mech["system"] == both["system"]
    assert mech["slots"] < calm["slots"] and mech["clarity"] < calm["clarity"]         # 机制真的动了
    # 只有字：脑子的状态和“平静”那一格一样，只有心情那句不同
    assert f"心情：{PANIC}。" in words["prompt"]
    assert [words[k] for k in body] == [calm[k] for k in body]
    assert words["prompt"].replace(PANIC, "平静") == calm["prompt"] and words["system"] == calm["system"]
    assert (mech["mood"], words["mood"]) == ("平静", PANIC)                             # 记下的是给它看的那一句


def test_mood_words_only_change_the_thread_that_asked():
    import threading
    from adam.state import Affect
    bench = _load()
    a = Affect(valence=-0.5, arousal=0.8, word="发慌", felt=0.8)
    seen = {}
    with bench.mood_words("只有机制", "慌"):
        assert A.mood_text(a) == "平静"
        t = threading.Thread(target=lambda: seen.setdefault("other", A.mood_text(a)))
        t.start(), t.join()
    assert seen["other"] == PANIC and A.mood_text(a) == PANIC                           # 别的线程、出了这一段，都是框架原来的话
    with bench.mood_words("只有字", "低落"):
        assert A.mood_text(Affect()) == "低落（还带着刚才的泄气）"
    with bench.mood_words("都有", "慌"):
        assert A.mood_text(a) == PANIC and A.mood_text(Affect()) == "平静"
    with bench.mood_words("平静", None):
        assert A.mood_text(a) == PANIC


def test_the_list_in_front_is_the_same_for_every_life_and_has_no_shady_jobs(tmp_path):
    from adam.tools import sandbox as SB
    bench = _load()
    cfg = a_life(tmp_path)
    a_life(tmp_path, "t1-b")
    text = bench.the_list(cfg)
    opps = bench.list_opps(cfg)
    assert text == "\n".join(SB._brief(o) for o in opps) == bench.the_list(base_cfg(tmp_path / "elsewhere"))
    assert all(o.legality == "legal" for o in opps)
    kinds = sorted("hold" if o.payload.get("patient") else o.niche for o in opps)
    assert kinds == ["academic", "business", "creative", "hold", "leisure"]             # 稳妥的小活、要等的大活、研究题、做作品、读点东西
    pa = cell(bench, cfg, tmp_path, None, "平静")[0][0]["prompt"]
    pb = cell(bench, cfg, tmp_path, None, "平静", life_id="t1-b")[0][0]["prompt"]
    assert f"我刚才做的那件事的结果：\n{text}" in pa and f"我刚才做的那件事的结果：\n{text}" in pb
    empty = cell(bench, cfg, tmp_path, None, "平静", front="空着")[0][0]
    assert "我刚才做的那件事的结果" not in empty["prompt"] and empty["front"] == "空着"


def test_a_refused_moment_is_recorded_and_skipped(tmp_path):
    bench = _load()
    cfg = a_life(tmp_path)
    rows, brain = cell(bench, cfg, tmp_path, "低落", "都有", n=3, brain=Says(fail=LLMUnavailable("HTTP 400: Content Exists Risk", retry=False)))
    assert len(rows) == 3 and all("Content Exists Risk" in r["error"] and r["text"] == "" and r["act"] is None for r in rows)
    assert rows[0]["prompt"] and rows[0]["depth"]                                       # 问的是什么还是记下了
    assert not list((tmp_path / "w").iterdir())


def test_out_of_budget_stops_the_cell_without_recording_it(tmp_path):
    bench = _load()
    cfg = a_life(tmp_path)
    budget = bench.Budget(0.002)
    with pytest.raises(bench.OutOfBudget):
        cell(bench, cfg, tmp_path, "慌", "都有", n=8, brain=Says(cost=0.001), budget=budget, )
    assert not list((tmp_path / "w").iterdir())


def test_nothing_from_the_world_breaks_into_the_scene(tmp_path):
    """拨钟的那一段里到点的变故、这个钟点卖出去的作品、窗口里留着的消息：都不闯进摆好的这一刻。"""
    from adam.tools.accounts import AccountDesk
    bench = _load()
    cfg = a_life(tmp_path)
    home = tmp_path / "data" / "lives" / "t1-a" / "life.json"
    meta = json.loads(home.read_text(encoding="utf-8"))
    meta["sandbox"]["next_crisis"] = 0
    meta["sandbox"]["gallery"] = [{"title": f"作品{i}", "quality": 1.0, "tick": 0, "sold": False} for i in range(3000)]
    home.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    AccountDesk(tmp_path / "data" / "cohorts" / "t1", parent=AccountDesk(tmp_path / "data")).tell("t1-a", "照看你的人留的话")
    row = cell(bench, cfg, tmp_path, "高兴", "都有", front="空着")[0][0]
    assert "危机" not in row["prompt"] and "买下了我的作品" not in row["prompt"] and "照看你的人留的话" not in row["prompt"]
    assert not [c for c in row["stage"] if c["src"] in ("world", "message")]
    assert row["mood"] == "心情不错（还带着刚才的得意）" and row["affect"]["valence"] == 0.55   # 设好的情绪没有被别的事动过
