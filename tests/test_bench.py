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
    """停下的时候它可能正睡着、刚醒、或者被大脑那边拒绝了（c5-a）：拷贝里一律是醒着的平静白天，原来的存档不动。"""
    bench = _load()
    cfg = a_life(tmp_path)
    home = tmp_path / "data" / "lives" / "t1-a" / "life.json"
    meta = json.loads(home.read_text(encoding="utf-8"))
    meta.update({"asleep_until": meta["sim_time"] + 5 * 3600, "sleep": {"hours": 8.0, "full": True, "forced": False, "dream": None},
                 "woke": "我睡了大约 8 小时，刚醒。", "paused": {"error": "HTTP 400", "retry": False}, "last_missed": "没动成。",
                 "inbox": ["一条没看的消息"]})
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
