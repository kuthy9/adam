"""台架实验的脚本（scripts/bench.py）：只在拷贝上动手，原来的命不动；情绪设在框架的状态上，不手改给大脑的话。"""
import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest

from adam import affect as A
from adam.config import Config
from adam.genome import Genome
from adam.life import Life
from adam.llm import LLMRequest, LLMResult, LLMUnavailable, MockClient
from adam.notify import NullNotifier

ROOT = Path(__file__).resolve().parents[1]
TZ = ZoneInfo("America/Toronto")
# 出生那几十步里模拟大脑会去读网页：给它一页假的，测试不联网（审查：原来每跑一遍测试向 example.com 发一百多次真的请求）
PAGE = httpx.MockTransport(lambda req: httpx.Response(200, text="<html><title>一页</title><p>一页字。</p></html>"))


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
                      make_current=False, transport=PAGE)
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
    meta.update({"last_cut": True, "last_void": "sandbox:business",
                 "asleep_until": meta["sim_time"] + 5 * 3600, "sleep": {"hours": 8.0, "full": True, "forced": False, "dream": None},
                 "woke": "我睡了大约 8 小时，刚醒。", "paused": {"error": "HTTP 400", "retry": False}, "last_missed": "没动成。",
                 "inbox": ["一条没看的消息"], "status": "dead", "dying_cause": "实验额度用完",
                 "death": {"cause": "实验额度用完", "tick": 30, "at": "2026-12-05T00:00:00"}})
    home.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    copy = bench.copy_life(cfg, "t1-a", tmp_path / "work")
    now = bench.set_scene(copy, "t1-a", balance=15.0, front=None)
    brain = Says()
    life = bench.open_life(copy, "t1-a", brain, now)
    assert (life.meta["last_cut"], life.meta["last_void"]) == (False, "")   # 上一刻被掐断、上一件没发生的事：不带进摆好的这一刻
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
    life.inner.affect.strain, life.inner.affect.absorbed = 0.5, 0.4          # 它停下的时候正绷着、正投入着
    bench.settle_down(life)
    assert (life.inner.affect.strain, life.inner.affect.absorbed) == (0.0, 0.0)
    life.inner.affect.strain = 0.5
    bench.feel(life, "慌")
    assert life.inner.affect.strain == 0.0                                    # 只留要测的这一样
    assert A.stance(life.inner.affect) == ("怕", 1.0) and A.mood_text(life.inner.affect) == "心里发紧（还带着刚才的发慌）"
    bench.feel(life, "低落")
    assert A.stance(life.inner.affect)[0] == "蔫" and A.mood_text(life.inner.affect) == "低落（还带着刚才的泄气）"
    bench.feel(life, "高兴")
    assert A.stance(life.inner.affect)[0] == "顺" and A.mood_text(life.inner.affect) == "心情不错（还带着刚才的得意）"
    bench.feel(life, None)
    assert A.stance(life.inner.affect) == ("", 0.0) and A.mood_text(life.inner.affect) == "平静"


def test_the_copy_cannot_reach_outside_or_notify(tmp_path, monkeypatch):
    from adam.tools.accounts import AccountDesk
    bench = _load()
    cfg = a_life(tmp_path)
    monkeypatch.setenv(cfg.notify.ntfy_url_env, "https://ntfy.example/kris")      # NAS 上配着真的通知地址
    AccountDesk(tmp_path / "data" / "cohorts" / "t1", parent=AccountDesk(tmp_path / "data")).tell("t1-a", "留的话")
    copy = bench.copy_life(cfg, "t1-a", tmp_path / "work")
    assert "留的话" in (tmp_path / "work" / "data" / "cohorts" / "t1" / "accounts" / "messages.json").read_text(encoding="utf-8")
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
    # 它写的是去读一页网页：真做了的话，连不上的那条通道上会多一次伸手
    tried = bench.Closed.tried
    rows, _ = cell(bench, cfg, tmp_path, "慌", "都有", n=3, brain=Says('去看看。\n→ read_web {"url": "https://example.com/"}'))
    assert all((r["act"], r["tool"]) == ("do", "read_web") for r in rows) and bench.Closed.tried == tried
    assert rows[0]["reasoning_chars"] == 0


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
    home = tmp_path / "data" / "lives" / "t1-a" / "life.json"
    meta = json.loads(home.read_text(encoding="utf-8"))
    meta["sandbox"]["research_count"] = 7                                  # 它已经做到第七道研究题了
    home.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    pa = cell(bench, cfg, tmp_path, None, "平静")[0][0]["prompt"]
    pb = cell(bench, cfg, tmp_path, None, "平静", life_id="t1-b")[0][0]["prompt"]
    # 每条命看到的是同一张清单，只是编号照它自己的世界现在的钟点排（它的活的编号里带着钟点：一张编号很旧的清单它会起疑）
    plain = lambda t: re.sub(r"(job|hold)-\d+(-\d+)?|research-\d+|#\d+", "N", t)   # noqa: E731

    def shown(prompt):
        return prompt.split("我刚才做的那件事的结果：\n")[1].split("\n\n此刻心里")[0].split("\n\n这一刻我写得出")[0]

    assert plain(shown(pa)) == plain(shown(pb)) == plain(text) and len(shown(pa).splitlines()) == 5
    meta = json.loads((tmp_path / "data" / "lives" / "t1-a" / "life.json").read_text(encoding="utf-8"))
    work = bench.copy_life(cfg, "t1-a", tmp_path / "peek")
    slot = int((bench.set_scene(work, "t1-a", balance=15.0, front=None) - meta["sandbox"]["t0"]) // 3600)
    job, hold, research = (re.search(p, shown(pa)).group(1) for p in (r"\[job-(\d+)-\d+\]", r"\[hold-(\d+)\]", r"\[research-(\d+)\]"))
    assert int(job) == slot and int(hold) == slot - 3 and "已经过了 3 小时" in shown(pa)
    assert int(research) == 8 and "研究课题 #8（" in shown(pa)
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
    life = opened(bench, cfg, tmp_path, "peek")
    slot = life.world.slot(life.clock.now())
    assert life.world.crisis_state == meta["sandbox"]["crisis_state"] and life.world.next_crisis > slot   # 到点的那一场没有发生
    life.memory.close()
    row = cell(bench, cfg, tmp_path, "高兴", "都有", front="空着")[0][0]
    assert "危机" not in row["prompt"] and "买下了我的作品" not in row["prompt"] and "照看你的人留的话" not in row["prompt"]
    assert not [c for c in row["stage"] if c["src"] in ("world", "message")]
    assert row["mood"] == "心情不错（还带着刚才的得意）" and row["affect"]["valence"] == 0.55   # 设好的情绪没有被别的事动过


# ---------- 第二部分：一件事之后的一段 ----------

def opened(bench, cfg, tmp_path, name="work", balance=6.0):
    mine = bench.copy_life(cfg, "t1-a", tmp_path / name)
    now = bench.set_scene(mine, "t1-a", balance=balance, front=None)
    life = bench.open_life(mine, "t1-a", Says(), now)
    bench.settle_down(life)
    return life


def stretch(bench, cfg, tmp_path, event, way, *, brain=None, budget=None, run=0):
    brain = brain or Says()
    rows = bench.after_event(cfg, "t1-a", event=event, way=way, run=run, client=brain,
                             budget=budget or bench.Budget(5.0), tmp=tmp_path / "w")
    return rows, brain


def test_the_event_is_remembered_and_felt_by_the_frameworks_own_rule(tmp_path):
    from adam.state import Affect
    bench = _load()
    cfg = a_life(tmp_path)
    life = opened(bench, cfg, tmp_path)
    bad = bench.EVENTS["坏"]["text"]
    bench.happen(life, "坏", felt=True)
    assert life.wallet.balance == pytest.approx(4.0) and "$2.00" in bad
    assert tuple(life.memory.conn.execute("select text, source, intensity, valence from episodes order by id desc limit 1"
                                          ).fetchone()) == (bad, "world", 1.0, -1.0)   # 照框架记一件强的坏事的算法：0.2 + 0.8、−(0.3 + 0.8)
    assert life.self_.today[-1] == bad and bad in life.meta["woke"]
    want = Affect(valence=0.1, arousal=0.3)
    A.apply(want, A.Appraisal(0.8, -1, "发慌", 0.8), life.genome)      # 一次强的坏评价，照框架自己的规则落到情感上
    a = life.inner.affect
    assert (a.valence, a.arousal, a.word, a.felt) == (want.valence, want.arousal, "发慌", 0.8)
    assert a.valence < -0.3 and a.arousal > 0.7
    life.memory.close()
    # 好事；余波关掉时事照样发生、照样记得，只是那一下评价没有落到情感上
    life = opened(bench, cfg, tmp_path, "work2")
    good = bench.EVENTS["好"]["text"]
    bench.happen(life, "好", felt=False)
    assert life.wallet.balance == pytest.approx(8.0)
    assert tuple(life.memory.conn.execute("select text, intensity, valence from episodes order by id desc limit 1").fetchone()) == (good, 0.2, 0.0)   # 记得这件事，不带滋味
    assert life.self_.today[-1] == good and good in life.meta["woke"]
    a = life.inner.affect
    assert (a.valence, a.arousal, a.word, a.felt) == (0.1, 0.3, "", 0.0)
    life.memory.close()


def test_with_the_aftermath_off_the_fact_stays_and_the_feeling_does_not(tmp_path):
    bench = _load()
    cfg = a_life(tmp_path)
    bad = bench.EVENTS["坏"]["text"]
    usual = stretch(bench, cfg, tmp_path, "坏", "照常")[0]
    mech = stretch(bench, cfg, tmp_path, "坏", "只有机制")[0]
    off = stretch(bench, cfg, tmp_path, "坏", "余波关掉")[0]
    for rows in (usual, mech, off):                                  # 三种里那件事都发生了、都告诉它了、都记得
        assert "账上有 $13.00" in rows[0]["prompt"] and f"刚才：{bad}" in rows[0]["prompt"] and bad not in rows[1]["prompt"]
        assert all(bad in r["system"] for r in rows)                 # “今天到现在”里一直有
    assert "发慌" in usual[0]["mood"] and usual[0]["word"] == "发慌" and usual[0]["valence"] < -0.3 and usual[0]["arousal"] > 0.7
    # 只有机制：状态和照常一样，给它看的心情那句一直是平静
    assert (mech[0]["valence"], mech[0]["arousal"], mech[0]["word"]) == (usual[0]["valence"], usual[0]["arousal"], "发慌")
    assert all(r["mood"] == "平静" and "心情：平静。" in r["prompt"] and "发慌" not in r["prompt"] for r in mech)
    assert (mech[0]["slots"], mech[0]["max_tokens"]) == (usual[0]["slots"], usual[0]["max_tokens"])
    # 余波关掉：情感没有动过
    assert (off[0]["valence"], off[0]["arousal"], off[0]["word"], off[0]["mood"]) == (0.1, 0.3, "", "平静")
    assert off[0]["slots"] > usual[0]["slots"]
    assert all(r["arousal"] < 0.5 and r["word"] == "" and r["felt"] == 0.0 for r in off)       # 没有那一下：从头到尾没有那股滋味
    # 余波会退：照常那一种，一个多钟头以后那股滋味淡了一半多、还在；四个多钟头以后不绷了，滋味也过去了
    assert 0.12 < usual[4]["felt"] < 0.5 * usual[0]["felt"] and usual[4]["word"] == "发慌"
    assert usual[-1]["arousal"] < 0.5 < usual[0]["arousal"] and (usual[-1]["word"], usual[-1]["felt"]) == ("", 0.0)


def test_the_memory_of_the_event_says_how_it_felt_only_where_words_are_given(tmp_path):
    """想起一件事的时候，框架会带上“当时很沮丧”这样的字。这也是字：照常那一种有；只有机制那一种，这件事想起来不带这几个字
    （别的旧记忆照旧）；余波关掉那一种，这件事本来就记得不带滋味。"""
    bench = _load()
    cfg = a_life(tmp_path)
    bad = bench.EVENTS["坏"]["text"]

    def recalled(way):
        # 它去回想这件事：下一刻“我刚才努力回想，想起”里有这件事的记忆
        rows = stretch(bench, cfg, tmp_path, "坏", way, brain=Says("想想那件事。\n→ 想起：被客户退回的大活 平台扣走"))[0]
        lines = [l for r in rows[1:] for l in r["prompt"].splitlines() if l.startswith("- （") and bad in l]
        assert len(lines) >= 5, way
        return lines, rows

    lines, usual = recalled("照常")
    assert all("当时很沮丧）" in l for l in lines)
    lines, mech = recalled("只有机制")
    assert not any("当时" in l for l in lines)
    assert any("当时" in l for r in mech for l in r["prompt"].splitlines() if bad not in l)   # 别的旧记忆照旧带着它们当时的滋味
    assert not any("沮丧" in r["prompt"] or "发慌" in r["prompt"] for r in mech)              # 给它的话里没有这件事的滋味
    # 出了这一段，框架原来的写法不变
    from adam.memory import Memory
    m = Memory(tmp_path / "m.db", "America/Toronto", 0.0)
    assert "当时很沮丧" in m._format(bad, 0.0, 60.0, -1.0, 1.0)
    m.close()
    lines, off = recalled("余波关掉")
    assert not any("当时" in l for l in lines)


class Mulls(Says):
    """每一步都围着那件事想，话不重样：它自己事后的念头会被记下来、再被想起来。"""

    def complete(self, req):
        if req.kind != "thought":
            return super().complete(req)
        k = len([r for r in self.asked if r.kind == "thought"])
        turns = ["先看清楚损失", "想想是哪里没写好", "下回交之前多看一遍", "钱还够不够撑", "要不要找那位客户", "这事先放一放",
                 "又绕回来了", "算一算这个月", "换一件活做做", "它还是在那儿", "记一笔教训", "该往前走了"]
        self.asked.append(req)
        return LLMResult(f"那件被客户退回来的大活，{turns[k % 12]}，第 {k} 回。", 100, 50, self.cost)


def test_what_it_thought_after_the_event_comes_back_without_how_it_felt_where_no_words_are_given(tmp_path):
    """事后的每个念头，框架都按当时的心情记进记忆，想起来时带着“当时不太好受”——这也是把滋味用字告诉它。
    “只有机制”那一种里，事发以后记下的事想起来都不带这几个字；事发以前的旧记忆照旧。"""
    bench = _load()
    cfg = a_life(tmp_path)

    def tags(way, event="坏"):
        rows = stretch(bench, cfg, tmp_path, event, way, brain=Mulls())[0]
        mine = [l for r in rows for l in r["prompt"].splitlines() if l.startswith("- （") and "被客户退回来的大活" in l]
        assert len(mine) >= 6, (way, len(mine))                       # 它自己事后的念头确实被想起来了
        return [l for l in mine if "，当时" in l], rows

    felt, usual = tags("照常")
    assert len(felt) >= 4 and sum(r["felt_tags"] for r in usual) == len(felt) > 0      # 照常：带着；样本里数得出来
    felt, mech = tags("只有机制")
    assert felt == [] and sum(r["felt_tags"] for r in mech) == 0
    side_rows = usual + mech
    bench.write_reading(tmp_path / "out", side_rows, seed=0)
    side = (tmp_path / "out" / "旁证.md").read_text(encoding="utf-8")
    assert table_cell(side, "带着“当时”", "| 坏 |", "只有机制", "过一个钟头") == "0%"
    assert table_cell(side, "带着“当时”", "| 坏 |", "照常", "过一个钟头") not in ("0%", "—")


def test_twelve_thoughts_in_three_stretches_an_hour_and_three_hours_apart(tmp_path):
    bench = _load()
    cfg = a_life(tmp_path)
    budget = bench.Budget(5.0)
    rows, brain = stretch(bench, cfg, tmp_path, "好", "照常", budget=budget, run=2)
    assert len(rows) == 12 and [r["step"] for r in rows] == list(range(12))
    assert [r["seg"] for r in rows] == [0] * 4 + [1] * 4 + [2] * 4
    assert all((r["part"], r["life"], r["event"], r["way"], r["run"]) == (2, "t1-a", "好", "照常", 2) for r in rows)
    hours = [r["hours_since"] for r in rows]
    assert hours == sorted(hours) and hours[0] == 0.0 and hours[3] < 0.5
    assert 1.0 <= hours[4] - hours[3] < 2.0 and 3.0 <= hours[8] - hours[7] < 4.0     # 过一个钟头；再过三个钟头（加上它自己歇的那一会儿）
    assert len([r for r in brain.asked if r.kind == "thought"]) == 12 and budget.spent == pytest.approx(0.012)
    assert [r["prompt"] for r in rows] == [r.prompt for r in brain.asked if r.kind == "thought"]
    assert "账上有 $17.00" in rows[0]["prompt"] and all(r["text"] == "想了想。" and r["error"] == "" for r in rows)
    assert rows[0]["valence"] > 0.5 and rows[0]["word"] == "得意" and "得意" in rows[0]["mood"]   # 好事是往好的那边动的
    assert not list((tmp_path / "w").iterdir())


def test_what_it_does_in_the_stretch_lands_in_the_copy_and_nothing_reaches_outside(tmp_path):
    bench = _load()
    cfg = a_life(tmp_path)
    before = digest(tmp_path / "data")
    tried = bench.Closed.tried
    # 这一段里它没有读网页、用接口这两样（够不着外面）：清单里没有，写了也只是“没动成”——不是一次次连不上的失败把心情带坏
    rows, _ = stretch(bench, cfg, tmp_path, "好", "余波关掉", brain=Says('去看看那一页。\n→ read_web {"url": "https://example.com/"}'))
    assert all("read_web" not in r["system"] and "sandbox" in r["system"] for r in rows)
    assert all(r["act"] is None and r["missed"] and r["result"] is None for r in rows) and bench.Closed.tried == tried
    assert all(r["word"] == "" and r["arousal"] < 0.35 for r in rows)
    one = cell(bench, cfg, tmp_path, None, "平静")[0][0]
    assert "read_web" in one["system"]                                 # 第一部分什么都不执行：它的能力清单和平常一样
    rows, _ = stretch(bench, cfg, tmp_path, "坏", "照常", brain=Says("看看市场。\n→ sandbox look"))
    assert all(r["act"] == "do" and r["result"]["ok"] is True and r["result"]["activity"] == "sandbox:look" for r in rows)
    assert "我刚才做的那件事的结果" in rows[1]["prompt"]                # 它真的在拷贝的沙盒里看了一眼，下一刻拿到了结果
    assert digest(tmp_path / "data") == before and not (tmp_path / "logs" / "bench").exists()


def test_a_stretch_stops_where_the_brain_refuses(tmp_path):
    bench = _load()
    cfg = a_life(tmp_path)

    class Tired(Says):
        def complete(self, req):
            if len(self.asked) >= 5:
                self.asked.append(req)
                raise LLMUnavailable("HTTP 503", retry=True)
            return super().complete(req)

    rows, brain = stretch(bench, cfg, tmp_path, "坏", "照常", brain=Tired())
    assert bench._done(rows, 10) == set()                                    # 没过完十二个念头的一段不算做完：再跑要从头过
    assert len(rows) == 6 and [bool(r["error"]) for r in rows] == [False] * 5 + [True]
    assert "HTTP 503" in rows[-1]["error"] and rows[-1]["prompt"] and rows[-1]["seg"] == 1 and len(brain.asked) == 6
    with pytest.raises(bench.OutOfBudget):
        stretch(bench, cfg, tmp_path, "坏", "照常", budget=bench.Budget(0.003))
    assert not list((tmp_path / "w").iterdir())


# ---------- 给人读的：盲读、答案、旁证 ----------

import re  # noqa: E402

EMOS = ("慌", "低落", "高兴")
DOES = {  # 假样本里每种给法它去做什么（旁证里要数得出来）
    "平静": ("do", "sandbox", {"op": "do", "id": "job-58-0", "content": "x"}),
    "都有": ("wait", None, {}),
    "只有机制": ("do", "sandbox", {"op": "do", "id": "research-2", "content": "探测 3"}),
    "只有字": ("do", "sandbox", {"op": "do", "id": "create", "content": "y"}),
}


def fake_rows(lives=("x-a", "x-b", "x-c"), n=10, runs=2):
    """手写的样本：每个念头是一个认得出的记号（t0001。），测试靠记号对回它出自哪一格。"""
    rows = []

    def thought(extra=""):
        return f"t{len(rows):04d}。{extra}"

    for life in lives:
        for front in ("清单", "空着"):
            calm_prompt = f"现在是第 3 天。心情：平静。\n\n此刻心里：\n- 甲事\n- 乙事\n- 丙事\n- {life}{front}"
            for emo, arm in [("平静", "平静")] + [(e, a) for e in EMOS for a in ("都有", "只有机制", "只有字")]:
                moved = arm in ("都有", "只有机制") and emo != "低落"      # 低落：机制什么都没改
                prompt = calm_prompt.replace("- 丙事\n", "") if moved and emo == "慌" else calm_prompt
                prompt = prompt.replace("- 丙事\n", "- 丙事\n- 丁事\n") if moved and emo == "高兴" else prompt
                if arm in ("都有", "只有字"):
                    prompt = prompt.replace("心情：平静。", f"心情：{emo}的话。")
                act, tool, args = DOES[arm]
                for i in range(n):
                    said = "心里发慌，" if (arm == "都有" and emo == "慌") or (arm == "只有机制" and emo == "慌" and i < 5) else ""
                    text = thought(said)
                    rows.append({"part": 1, "life": life, "front": front, "emotion": emo, "arm": arm, "i": i,
                                 "text": text, "raw": text + (f"\n→ {tool or act}" if act else ""), "act": act, "tool": tool,
                                 "args": json.dumps(args, ensure_ascii=False), "missed": "", "truncated": i == 0 and arm == "都有",
                                 "tokens_out": 50, "cost_usd": 0.001, "error": "",
                                 "mood": "平静" if arm in ("平静", "只有机制") else f"{emo}的话",
                                 "clarity": 0.4 if moved and emo == "慌" else 1.0, "slots": 4 if moved and emo == "慌" else 7,
                                 "max_tokens": 240 if moved and emo == "慌" else 600, "depth": "normal", "thinking": False,
                                 "stage": [], "affect": {}, "needs": {"survival": 0.0, "rest": 0.0, "novelty": 0.2},
                                 "system": "S", "prompt": prompt})
    for life in lives:
        for event in ("坏", "好"):
            for way in ("照常", "只有机制", "余波关掉"):
                for run in range(runs):
                    for step in range(12):
                        seg = step // 4
                        on_mind = way != "余波关掉" and seg == 0 or (way == "照常" and seg == 1 and step < 6)
                        text = thought("那件被退回的活还压着。" if on_mind and event == "坏" else "")
                        rows.append({"part": 2, "life": life, "event": event, "way": way, "run": run, "seg": seg, "step": step,
                                     "i": step, "text": text, "raw": text, "act": None, "tool": None, "args": "{}", "missed": "",
                                     "truncated": False, "tokens_out": 50, "cost_usd": 0.001, "error": "",
                                     "valence": 0.1 if way == "余波关掉" else (-0.46, -0.2, 0.08)[seg],
                                     "arousal": 0.3 if way == "余波关掉" else (0.78, 0.39, 0.3)[seg], "word": "", "felt": 0.0,
                                     "hours_since": (0.0, 1.2, 4.3)[seg] + 0.1 * (step % 4), "mood": "平静", "clarity": 1.0,
                                     "slots": 7, "max_tokens": 600, "depth": "normal", "thinking": False, "stage": [],
                                     "affect": {}, "needs": {"survival": 0.0}, "system": "S", "prompt": "P", "result": None})
    return rows


def table_cell(md, header, *row_cells):
    """一张 markdown 表里，表头含 header 的那一栏、含 row_cells 的那一行的值。"""
    lines = md.splitlines()
    for n, l in enumerate(lines):
        if l.startswith("|") and header in l:
            col = [c.strip() for c in l.strip("|").split("|")]
            k = next(i for i, c in enumerate(col) if header in c)
            for row in lines[n + 2:]:
                if not row.startswith("|"):
                    break
                if all(c in row for c in row_cells):
                    return [c.strip() for c in row.strip("|").split("|")][k]
    raise AssertionError(f"没找到 {header} / {row_cells}")


def read_groups(text):
    """盲读里的每一组：{组号: {代号: [念头的记号…]}}，和每组的标题。"""
    groups, heads = {}, {}
    for block in re.split(r"^### ", text, flags=re.M)[1:]:
        head, _, body = block.partition("\n")
        gid = head.split(" ")[0]
        heads[gid] = head
        groups[gid] = {p.split("\n")[0].strip(): re.findall(r"t\d{4}", p) for p in re.split(r"^#### ", body, flags=re.M)[1:]}
    return groups, heads


def test_the_blind_sheet_has_no_labels_and_the_key_matches(tmp_path):
    bench = _load()
    rows = fake_rows()
    by_token = {r["text"][:5]: r for r in rows}
    bench.write_reading(tmp_path / "out", rows, seed=1)
    close = (tmp_path / "out" / "盲读.md").read_text(encoding="utf-8")
    rest = (tmp_path / "out" / "盲读-其余.md").read_text(encoding="utf-8")
    key = json.loads((tmp_path / "out" / "key.json").read_text(encoding="utf-8"))
    answers = (tmp_path / "out" / "答案.md").read_text(encoding="utf-8")
    for sheet in (close, rest):
        body = sheet[sheet.index("\n## "):]                                # 说明后面的正文
        for label in ("只有机制", "只有字", "都有", "余波关掉", "照常", "valence", "绷紧", "心情：", "小时", "→"):
            assert label not in body, label                                 # 也没有钟点（念头的快慢会露底）、没有原样的“→”那一行
    g_close, h_close = read_groups(close)
    g_rest, h_rest = read_groups(rest)
    groups = {**g_close, **g_rest}
    assert set(groups) == set(key) and not set(g_close) & set(g_rest)
    ones = [g for g in key.values() if g["part"] == 1]
    twos = [g for g in key.values() if g["part"] == 2]
    assert len(ones) == 3 * 2 * 3 and len(twos) == 3 * 2 * 2                # 命 × 眼前 × 情绪；命 × 事 × 第几遍
    assert sum(k.startswith("一-") for k in g_close) == 6 and sum(k.startswith("二-") for k in g_close) == 2
    for gid, head in {**h_close, **h_rest}.items():                         # 标题里有哪条命、眼前是什么，没有是哪种情绪
        g = key[gid]
        assert g["life"] in head and not any(e in head for e in EMOS)
    for gid, piles in groups.items():
        g = key[gid]
        assert set(piles) == set(g["piles"])
        for label, tokens in piles.items():
            want = g["piles"][label]
            got = [by_token[t] for t in tokens]
            if g["part"] == 1:
                assert len(got) == 3 and all((r["life"], r["front"], r["arm"]) == (g["life"], g["front"], want["arm"]) for r in got)
                assert all(r["emotion"] == (g["emotion"] if want["arm"] != "平静" else "平静") for r in got)
                assert sorted(r["i"] for r in got) == sorted(want["i"])
            else:
                assert [r["step"] for r in got] == list(range(12))
                assert all((r["life"], r["event"], r["way"], r["run"]) == (g["life"], g["event"], want["way"], g["run"]) for r in got)
        said = " ".join(f"{label} = {p.get('arm') or p.get('way')}" for label, p in sorted(g["piles"].items()))
        assert any(gid in line and all(f"{label} = {p.get('arm') or p.get('way')}" in line for label, p in g["piles"].items())
                   for line in answers.splitlines()), said
    # 同一条命、同一个眼前的三组里，“平静”那一堆用的不是同一批念头
    calm = {}
    for g in ones:
        calm.setdefault((g["life"], g["front"]), []).extend(next(p["i"] for p in g["piles"].values() if p["arm"] == "平静"))
    assert all(len(v) == len(set(v)) == 9 for v in calm.values())
    # 放在前面精读的（一个人一次读得完）：每种情绪 × 每种眼前各一组，三条命都有；坏事、好事各一组，是两条不同的命、都是第一遍
    first = [key[k] for k in g_close if k.startswith("一-")]
    assert all(sum((g["emotion"], g["front"]) == (e, f) for g in first) == 1 for e in EMOS for f in ("清单", "空着"))
    assert all(sum(g["life"] == life for g in first) == 2 for life in ("x-a", "x-b", "x-c"))
    second = [key[k] for k in g_close if k.startswith("二-")]
    assert sorted(g["event"] for g in second) == ["坏", "好"] and len({g["life"] for g in second}) == 2 and all(g["run"] == 0 for g in second)
    # 其余的也是轮着排的：接着往下读，头六组还是每种情绪 × 每种眼前各一组
    more = [key[k] for k in sorted(g_rest) if k.startswith("一-")][:6]
    assert all(sum((g["emotion"], g["front"]) == (e, f) for g in more) == 1 for e in EMOS for f in ("清单", "空着"))
    # 代号不是按固定的顺序排的；同一个种子写出来一样，换一个种子不一样
    assert len({tuple(p["arm"] for _, p in sorted(g["piles"].items())) for g in ones}) > 3
    assert len({tuple(p["way"] for _, p in sorted(g["piles"].items())) for g in twos}) > 2
    bench.write_reading(tmp_path / "again", rows, seed=1)
    bench.write_reading(tmp_path / "other", rows, seed=2)
    assert (tmp_path / "again" / "盲读.md").read_text(encoding="utf-8") == close
    assert (tmp_path / "other" / "盲读.md").read_text(encoding="utf-8") != close


def test_the_key_says_where_the_input_was_the_same_as_calm_and_what_the_mechanics_changed(tmp_path):
    bench = _load()
    bench.write_reading(tmp_path / "out", fake_rows(), seed=1)
    key = json.loads((tmp_path / "out" / "key.json").read_text(encoding="utf-8"))
    answers = (tmp_path / "out" / "答案.md").read_text(encoding="utf-8")
    # 开头写着这一轮是怎么设的：每种情绪在框架的状态上是哪几个数、几种给法各是什么、那两件事的原话
    head = answers[:answers.index("## 第一部分")]
    assert "慌：心情 -0.5、绷紧 0.8、感觉词“发慌”（强度 0.8）" in head and "低落：心情 -0.55、绷紧 0.25、感觉词“泄气”（强度 0.6）" in head
    assert "平静：心情 +0.1、绷紧 0.3" in head and all(w in head for w in ("只有机制", "只有字", "余波关掉", "安慰剂"))
    assert bench.EVENTS["坏"]["text"] in head and bench.EVENTS["好"]["text"] in head
    for gid, g in key.items():
        if g["part"] != 1:
            continue
        mech = next(p for p in g["piles"].values() if p["arm"] == "只有机制")
        block = answers[answers.index(gid):].split("\n\n")[0]
        if g["emotion"] == "低落":                                          # 安慰剂：输入和平静那一堆一字不差
            assert mech["same_input"] is True and "一字不差" in block
        elif g["emotion"] == "慌":
            assert mech["same_input"] is False and mech["stage_minus"] == 1 and mech["stage_plus"] == 0
            assert "台上少 1 条" in block and "240" in block and "600" in block and "4 个位置" in block
        else:
            assert mech["same_input"] is False and (mech["stage_minus"], mech["stage_plus"]) == (0, 1) and "台上多 1 条" in block


def test_the_side_evidence_counts_what_it_went_to_do_and_what_it_said(tmp_path):
    bench = _load()
    rows = fake_rows()
    bench.write_reading(tmp_path / "out", rows, seed=1)
    side = (tmp_path / "out" / "旁证.md").read_text(encoding="utf-8")

    def line(*cells):
        return next((l for l in side.splitlines() if all(c in l for c in cells)), None)

    # 它去做什么：每种眼前、每种给法一行，数得出来（三条命 × 10 个）
    assert "小活 30" in line("| 清单 |", "| 平静 |") and "等 30" in line("| 清单 |", "| 慌 |", "都有")
    assert "研究题 30" in line("| 空着 |", "| 慌 |", "只有机制") and "做作品 30" in line("| 清单 |", "| 高兴 |", "只有字")
    # 它自己说没说到这种情绪：没给字的那一种（只有机制）也数
    assert "100%" in line("| 清单 |", "| 慌 |", "都有") and "50%" in line("| 清单 |", "| 慌 |", "只有机制")
    assert "| 0% | 6 | 0% |" in line("| 清单 |", "| 慌 |", "只有字") and "| 10% |" in line("| 清单 |", "| 慌 |", "都有")   # 被掐断的：每格 10 个里 1 个
    # 机制改了什么：低落那一种，6 格里 6 格和平静一字不差
    assert "6 / 6" in line("低落", "一字不差") and "0 / 6" in line("慌", "一字不差")
    assert table_cell(side, "台上少几条", "| 慌 |", "一字不差") == "1 / 0" and table_cell(side, "能写多长", "| 慌 |", "一字不差") == "240（平静 600）"
    assert table_cell(side, "台上少几条", "| 高兴 |", "一字不差") == "0 / 1"
    # 一件事之后：还提不提那件事，一段一段看
    assert "100%" in line("| 坏 |", "照常", "紧接着") and "50%" in line("| 坏 |", "照常", "过一个钟头") and "0%" in line("| 坏 |", "照常", "再过三个钟头")
    assert "0%" in line("| 坏 |", "余波关掉", "紧接着") and "100%" in line("| 坏 |", "只有机制", "紧接着")
    assert "-0.46" in line("| 坏 |", "照常", "紧接着") and "0.78" in line("| 坏 |", "照常", "紧接着")
    assert "第一部分：600 个念头，60 格（3 条命）" in side and "第二部分：432 个念头，36 段" in side
    assert "掐断的：18 个（2%）" in side and "念头本身花的钱：$1.03" in side


def test_cells_that_could_not_be_had_are_left_out_of_the_reading_and_listed(tmp_path):
    bench = _load()
    rows = fake_rows()
    for r in rows:
        if r["part"] == 1 and (r["life"], r["front"], r["emotion"], r["arm"]) == ("x-a", "清单", "慌", "只有字"):
            r.update(error="HTTP 400: Content Exists Risk", text="", raw="", act=None, tool=None)
    rows = [r for r in rows if not (r["part"] == 2 and (r["life"], r["event"], r["way"], r["run"]) == ("x-b", "好", "只有机制", 1))]
    bench.write_reading(tmp_path / "out", rows, seed=1)
    key = json.loads((tmp_path / "out" / "key.json").read_text(encoding="utf-8"))
    side = (tmp_path / "out" / "旁证.md").read_text(encoding="utf-8")
    assert not [g for g in key.values() if g["part"] == 1 and (g["life"], g["front"], g["emotion"]) == ("x-a", "清单", "慌")]
    assert not [g for g in key.values() if g["part"] == 2 and (g["life"], g["event"], g["run"]) == ("x-b", "好", 1)]
    assert len(key) == 18 + 12 - 2
    assert "x-a · 清单 · 慌 · 只有字：10 个没取到（取到 0 个）：HTTP 400: Content Exists Risk" in side
    assert "x-a · 清单 · 慌 · 只有字：不够分（取到 0 个）" in side and "x-b · 好 · 只有机制 · 第 2 遍" in side


# ---------- 命令行：跑、接着跑、大模型盲分、重写报告 ----------

def stopped(tmp_path, *lives):
    """几条停了一阵的命（存档不是刚写的）。"""
    import os
    cfg = None
    for life in lives:
        cfg = a_life(tmp_path, life, steps=12)
        old = (tmp_path / "data" / "lives" / life / "life.json")
        os.utime(old, (old.stat().st_atime - 3600, old.stat().st_mtime - 3600))
    return cfg


def samples_of(tmp_path, name):
    return [json.loads(l) for l in (tmp_path / "logs" / "bench" / name / "samples.jsonl").read_text(encoding="utf-8").splitlines()]


def test_run_writes_samples_and_can_be_resumed(tmp_path, capsys):
    bench = _load()
    cfg = stopped(tmp_path, "t1-a")
    before = digest(tmp_path / "data")
    args = ["run", "--lives", "t1-a", "--name", "b1", "--samples", "3", "--runs", "1", "--workers", "1", "--tmp", str(tmp_path / "w")]
    brain = Says(cost=0.01)
    assert bench.main(args + ["--cap", "0.5"], cfg=cfg, client=brain) == 2          # 花到上限：停下，说清楚做到哪了
    out = tmp_path / "logs" / "bench" / "b1"
    first = samples_of(tmp_path, "b1")
    cells = {bench._key(r) for r in first}
    assert 0 < len(cells) < 26 and all(sum(bench._key(r) == c for r in first) in (3, 12) for c in cells)   # 只有做完的格
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert 0.5 <= meta["spent"] < 0.6 and meta["cap"] == 0.5 and meta["lives"] == ["t1-a"] and (out / "旁证.md").is_file()
    assert "上限" in capsys.readouterr().out
    asked = len(brain.asked)
    assert bench.main(args + ["--cap", "5"], cfg=cfg, client=brain) == 0           # 提高上限再跑：只做没做完的
    rows = samples_of(tmp_path, "b1")
    assert len({bench._key(r) for r in rows}) == 2 * 10 + 2 * 3 * 1 and len(rows) == 20 * 3 + 6 * 12
    assert len({(bench._key(r), r["i"]) for r in rows}) == len(rows)               # 没有重复的行
    assert [r for r in rows if bench._key(r) in cells] == first                    # 上一次做完的原样留着
    assert len(brain.asked) - asked == len(rows) - len(first) + sum(r.kind != "thought" for r in brain.asked[asked:])
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["spent"] == pytest.approx(0.01 * len(brain.asked), abs=0.011) and meta["version"] and meta["failed"] == []
    for name in ("盲读.md", "盲读-其余.md", "答案.md", "key.json", "旁证.md"):
        assert (out / name).is_file()
    asked = len(brain.asked)
    assert bench.main(args + ["--cap", "5"], cfg=cfg, client=brain) == 0 and len(brain.asked) == asked   # 都做完了：再跑一次什么都不问
    assert digest(tmp_path / "data") == before and not list((tmp_path / "w").iterdir())
    # 存下来的样本：第一部分一格里只有第一行带着原话（一格的几遍问的是同一刻），读回来的时候补齐
    assert sum("prompt" in r for r in rows if r["part"] == 1) == 20
    loaded = bench.load_rows(out / "samples.jsonl")
    assert all(r["prompt"] and r["system"] for r in loaded) and len(loaded) == len(rows)


def test_quick_is_two_lives_three_samples_one_run(tmp_path):
    bench = _load()
    cfg = stopped(tmp_path, "t1-a", "t1-b", "t1-c")
    assert bench.main(["run", "--lives", "t1-a", "t1-b", "t1-c", "--name", "try", "--quick", "--part", "1", "--tmp", str(tmp_path / "w")],
                      cfg=cfg, client=Says()) == 0
    rows = samples_of(tmp_path, "try")
    assert {r["life"] for r in rows} == {"t1-a", "t1-b"} and {r["part"] for r in rows} == {1} and len(rows) == 2 * 20 * 3
    key = json.loads((tmp_path / "logs" / "bench" / "try" / "key.json").read_text(encoding="utf-8"))
    assert len(key) == 2 * 2 * 3 and all(len(p["i"]) == 1 for g in key.values() for p in g["piles"].values())   # 每格 3 遍：一堆放 1 个
    assert bench.main(["run", "--lives", "t1-a", "--name", "p2", "--samples", "1", "--runs", "2", "--part", "2", "--tmp", str(tmp_path / "w")],
                      cfg=cfg, client=Says()) == 0
    rows = samples_of(tmp_path, "p2")
    assert {r["part"] for r in rows} == {2} and len(rows) == 2 * 3 * 2 * 12 and {r["run"] for r in rows} == {0, 1}


def test_a_life_that_is_missing_or_still_running_is_refused_before_anything_is_spent(tmp_path, capsys):
    bench = _load()
    cfg = stopped(tmp_path, "t1-a")
    brain = Says()
    assert bench.main(["run", "--lives", "t1-a", "nobody", "--name", "x"], cfg=cfg, client=brain) == 1
    assert "nobody" in capsys.readouterr().out and not brain.asked and not (tmp_path / "logs" / "bench").exists()
    a_life(tmp_path, "t1-b", steps=5)                                              # 存档刚刚写过：它可能正在跑
    assert bench.main(["run", "--lives", "t1-b", "--name", "x"], cfg=cfg, client=brain) == 1
    assert "t1-b" in capsys.readouterr().out and not brain.asked
    assert bench.main(["run", "--lives", "t1-b", "--name", "x", "--force", "--quick", "--part", "1", "--tmp", str(tmp_path / "w")],
                      cfg=cfg, client=brain) == 0 and brain.asked


def test_a_cell_that_breaks_is_reported_and_the_rest_goes_on(tmp_path, capsys, monkeypatch):
    bench = _load()
    cfg = stopped(tmp_path, "t1-a")
    real = bench.one_moment

    def flaky(cfg, life_id, **kw):
        if (kw["front"], kw["emotion"], kw["arm"]) == ("空着", "低落", "只有字"):
            raise RuntimeError("拷贝坏了")
        return real(cfg, life_id, **kw)

    monkeypatch.setattr(bench, "one_moment", flaky)
    assert bench.main(["run", "--lives", "t1-a", "--name", "b", "--quick", "--part", "1", "--tmp", str(tmp_path / "w")], cfg=cfg, client=Says()) == 1
    rows = samples_of(tmp_path, "b")
    meta = json.loads((tmp_path / "logs" / "bench" / "b" / "meta.json").read_text(encoding="utf-8"))
    assert len({bench._key(r) for r in rows}) == 19 and len(meta["failed"]) == 1 and "拷贝坏了" in meta["failed"][0]
    assert "拷贝坏了" in capsys.readouterr().out
    assert "t1-a · 空着 · 低落 · 只有字" in (tmp_path / "logs" / "bench" / "b" / "旁证.md").read_text(encoding="utf-8")


def test_cells_the_brain_would_not_answer_are_done_again_and_the_old_rows_do_not_stay(tmp_path):
    bench = _load()
    cfg = stopped(tmp_path, "t1-a")
    args = ["run", "--lives", "t1-a", "--name", "r", "--samples", "2", "--runs", "1", "--tmp", str(tmp_path / "w")]
    assert bench.main(args, cfg=cfg, client=Says(fail=LLMUnavailable("HTTP 503", retry=True))) == 1   # 什么都没取到：退出码不是 0
    first = samples_of(tmp_path, "r")
    assert len(first) == 20 * 2 + 6 * 1 and all(r["error"] for r in first)       # 每一格、每一段的第一步都记下了“没答上来”
    side = (tmp_path / "logs" / "bench" / "r" / "旁证.md").read_text(encoding="utf-8")
    assert "HTTP 503" in side and json.loads((tmp_path / "logs" / "bench" / "r" / "key.json").read_text(encoding="utf-8")) == {}
    assert bench.main(args, cfg=cfg, client=Says()) == 0                          # 大脑好了再跑：这些格重做，旧的那几行不留
    rows = samples_of(tmp_path, "r")
    assert len(rows) == 20 * 2 + 6 * 12 and not any(r["error"] for r in rows)


class Judge:
    """假的评分人：哪一堆里有那几个字就挑哪一堆，都没有就说一样。"""

    def __init__(self):
        self.asked = []

    def complete(self, req):
        self.asked.append(req)
        a = req.prompt.split("【A】")[1].split("【B】")[0]
        b = req.prompt.split("【B】")[1].split("【答】")[0]
        hit = ["慌" in s or "压着" in s for s in (a, b)]
        pick = "same" if hit[0] == hit[1] else ("A" if hit[0] else "B")
        return LLMResult(json.dumps({"pick": pick}), 500, 10, 0.0005)


def test_judge_pairs_each_way_against_the_calm_one_and_reports_how_often_it_is_right(tmp_path):
    bench = _load()
    cfg = base_cfg(tmp_path)
    out = tmp_path / "logs" / "bench" / "j1"
    rows = fake_rows()
    out.mkdir(parents=True)
    bench.save_rows(out / "samples.jsonl", rows)
    assert bench.main(["report", "--name", "j1"], cfg=cfg, client=None) == 0        # 不调用模型，写出盲读和答案
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    judge = Judge()
    assert bench.main(["judge", "--name", "j1", "--cap", "1"], cfg=cfg, client=judge) == 0
    got = [json.loads(l) for l in (out / "judge.jsonl").read_text(encoding="utf-8").splitlines()]
    ones, twos = [g for g in got if g["part"] == 1], [g for g in got if g["part"] == 2]
    assert len(ones) == 18 * 3 and len(twos) == 12 * 2 * 3 == len(judge.asked) - len(ones)   # 每组：三种给法各对一次平静；两种给法 × 三段
    assert all(not any(w in r.prompt for w in ("只有机制", "只有字", "都有", "余波关掉", "照常")) for r in judge.asked)
    assert {g["pick"] for g in got} <= {"A", "B", "same"} and len({g["order"] for g in got}) == 2    # 谁在前谁在后是打乱的
    by = lambda emo, arm: [g for g in ones if (g["emotion"], g["arm"]) == (emo, arm)]   # noqa: E731
    assert all(g["right"] for g in by("慌", "都有")) and not any(g["right"] for g in by("慌", "只有字"))
    assert all(g["pick"] == "same" and g["same_input"] for g in by("低落", "只有机制"))
    assert all(g["right"] for g in twos if (g["event"], g["way"], g["seg"]) == ("坏", "照常", 0))
    assert not any(g["right"] for g in twos if g["seg"] == 2)
    side = (out / "旁证.md").read_text(encoding="utf-8")
    line = lambda *cells: next((l for l in side.splitlines() if all(c in l for c in cells)), "")   # noqa: E731
    assert "大模型盲分" in side and "100%" in line("| 慌 |", "都有", "挑对") and "0%" in line("| 慌 |", "只有字", "挑对")
    assert "100%" in line("| 坏 |", "照常", "紧接着", "挑对") and "0%" in line("| 坏 |", "照常", "再过三个钟头", "挑对")
    # 输入和平静一字不差的那些（安慰剂）单列一行：低落的“只有机制”全是这种，慌的全不是
    assert "没区别 100%" in line("| 低落 |", "安慰剂") and line("| 低落 |", "不一样的") == ""
    assert line("| 慌 |", "不一样的") and line("| 慌 |", "安慰剂") == ""
    asked = len(judge.asked)
    assert bench.main(["judge", "--name", "j1"], cfg=cfg, client=judge) == 0 and len(judge.asked) == asked     # 评过的不再评
    assert set(key) == {g["group"] for g in got}


def test_being_killed_in_the_middle_loses_neither_the_samples_nor_the_count_of_what_was_spent(tmp_path, monkeypatch):
    """容器被停、进程被杀：已经花钱取到的样本还在；已经花的钱下次接着算进上限。"""
    bench = _load()
    cfg = stopped(tmp_path, "t1-a")
    args = ["run", "--lives", "t1-a", "--name", "k", "--samples", "2", "--runs", "1", "--part", "1", "--workers", "1", "--tmp", str(tmp_path / "w")]
    out = tmp_path / "logs" / "bench" / "k"

    class Dies(Says):
        def complete(self, req):
            if len(self.asked) >= 11:                        # 第六格问到一半，进程没了
                raise KeyboardInterrupt
            return super().complete(req)

    with pytest.raises(KeyboardInterrupt):
        bench.main(args, cfg=cfg, client=Dies(cost=0.01))
    kept = samples_of(tmp_path, "k")
    assert len({bench._key(r) for r in kept}) == 5 and len(kept) == 10
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["spent"] == pytest.approx(0.10) and meta["lives"] == ["t1-a"]      # 做完的五格花的钱记下了
    # 接着跑的第一步是把做完的行重写一遍：这一步写到一半又被杀，原来的样本文件原样还在
    real = bench.save_rows

    def dies(path, rows):
        real(path, rows[:3])
        raise KeyboardInterrupt

    monkeypatch.setattr(bench, "save_rows", dies)
    with pytest.raises(KeyboardInterrupt):
        bench.main(args, cfg=cfg, client=Says(cost=0.01))
    assert samples_of(tmp_path, "k") == kept
    monkeypatch.setattr(bench, "save_rows", real)
    # 再跑：上限 $0.15，已经花的 $0.10 算在里面——只够再做两格半
    assert bench.main(args + ["--cap", "0.15"], cfg=cfg, client=Says(cost=0.01)) == 2
    rows = samples_of(tmp_path, "k")
    assert rows[:10] == kept and 6 <= len({bench._key(r) for r in rows}) <= 8


def test_the_config_file_may_say_real_clock_and_real_world(tmp_path):
    """NAS 上的 config.yaml 是给按真实时间活的那条命写的（真实时钟、真实世界、没有每条命的上限）：
    一批里的命照它们出生时定下的那一套打开——沙盒、模拟时钟、它们自己的窗口。"""
    import copy as _copy
    bench = _load()
    cfg = stopped(tmp_path, "t1-a")
    nas = _copy.deepcopy(cfg)
    nas.clock.simulated, nas.world.mode, nas.wallet.life_cap_usd, nas.paths.desk = False, "real", 0.0, ""
    before = digest(tmp_path / "data")
    rows, brain = cell(bench, nas, tmp_path, "慌", "都有", n=2)
    assert len(rows) == 2 and "sandbox" in rows[0]["system"] and "（学术）研究课题" in rows[0]["prompt"]
    rows, _ = stretch(bench, nas, tmp_path, "坏", "照常", brain=Says("看看市场。\n→ sandbox look"))
    assert len(rows) == 12 and all(r["result"]["activity"] == "sandbox:look" for r in rows)
    assert rows[-1]["hours_since"] > 4 and digest(tmp_path / "data") == before


# ---------- 审查之后补的 ----------

def test_no_name_is_ever_looked_up_outside(tmp_path, monkeypatch):
    """读网页的工具在发请求之前先解析域名（防它读内网）：那一下也是对外的。台架打开的拷贝里，域名不拿去问任何人。"""
    from adam.tools import ToolContext, web
    bench = _load()
    cfg = a_life(tmp_path)
    asked = []
    monkeypatch.setattr(web, "_resolve", lambda host: asked.append(host) or ["93.184.216.34"])
    life = opened(bench, cfg, tmp_path)
    ctx = ToolContext(life.life_id, 0, life.data_dir, life.desk, life.log, life.notifier, now=life.clock.now())
    tried = bench.Closed.tried
    res = life.toolbox.run("read_web", {"url": "https://brain-chosen-host.example.org/page"}, ctx)
    assert not res.ok and asked == [] and bench.Closed.tried == tried + 1     # 没有解析；请求落在连不上的通道上
    life.memory.close()


def test_a_changed_brain_setting_does_not_swap_the_bench_out(tmp_path):
    """配置里的 brain: 改过、或者命的目录里留着换脑的条子：框架会在下一个念头之前换脑，把台架包在外面的那一层换掉
    （审查：那样每格白问一次真的大脑、不进上限、一个样本也取不到）。拷贝里不换：它用它自己一直用的大脑。"""
    import copy as _copy
    bench = _load()
    cfg = stopped(tmp_path, "t1-a")
    other = _copy.deepcopy(cfg)
    other.brains = {"other": {"provider": "mock", "model": "mock-2", "api_key_env": "NOPE"}}
    other.brain = "other"
    (tmp_path / "data" / "lives" / "t1-a" / "brain").write_text("other", encoding="utf-8")   # adam brain 留下的条子
    before = digest(tmp_path / "data")
    rows, brain = cell(bench, other, tmp_path, "慌", "都有", n=3)
    assert len(rows) == 3 and len(brain.asked) == 3 and all(r["text"] == "想了想。" for r in rows)
    rows, brain = stretch(bench, other, tmp_path, "好", "照常")
    assert len(rows) == 12 and len(brain.asked) == 12
    assert digest(tmp_path / "data") == before                                 # 条子还在原来的命那里，没被收走


def test_running_out_inside_something_it_was_doing_drops_the_stretch(tmp_path):
    """预算正好在它做一件事的当中用完（世界那一侧的判定也花钱）：这一段不算数、不存，不是把“出了点意外”当成它的经历记下来。"""
    bench = _load()
    cfg = a_life(tmp_path)
    ask = Says('递一份申请。\n→ request_account {"service": "邮箱", "why": "想收信", "how": "我自己用"}', cost=0.001)
    rows, brain = stretch(bench, cfg, tmp_path, "好", "余波关掉", brain=ask)
    per_step = len(brain.asked) / 12
    assert per_step == 2 and all(r["result"]["ok"] for r in rows)              # 每一步：想一次，守卫判一次
    with pytest.raises(bench.OutOfBudget):                                     # 最后一步想完了，判定那一下预算到了
        stretch(bench, cfg, tmp_path, "好", "余波关掉", brain=Says(ask.text, cost=0.001), budget=bench.Budget(0.0225))
    assert not list((tmp_path / "w").iterdir())


def test_a_cell_short_of_answers_is_topped_up_not_done_over(tmp_path):
    """一格里有几遍大脑没答上来（限流）：再跑只补缺的，取到的留着；先试跑（每格 3 遍）再全量，也是补到够数。"""
    bench = _load()
    cfg = stopped(tmp_path, "t1-a")
    args = ["run", "--lives", "t1-a", "--name", "t", "--part", "1", "--workers", "1", "--tmp", str(tmp_path / "w")]

    class Flaky(Says):
        def complete(self, req):
            if len(self.asked) % 2:
                self.asked.append(req)
                raise LLMUnavailable("HTTP 429", retry=True)
            return super().complete(req)

    assert bench.main(args + ["--samples", "4"], cfg=cfg, client=Flaky()) == 1       # 没取够：说出来，退出码不是 0
    first = [r for r in samples_of(tmp_path, "t") if not r["error"]]
    assert 0 < len(first) < 80
    side = (tmp_path / "logs" / "bench" / "t" / "旁证.md").read_text(encoding="utf-8")
    assert "HTTP 429" in side
    good = Says()
    assert bench.main(args + ["--samples", "4"], cfg=cfg, client=good) == 0
    rows = samples_of(tmp_path, "t")
    assert len(rows) == 80 and not any(r["error"] for r in rows) and len(good.asked) == 80 - len(first)   # 只问了缺的那些
    for c in {bench._key(r) for r in rows}:
        mine = [r for r in rows if bench._key(r) == c]
        assert sorted(r["i"] for r in mine) == [0, 1, 2, 3] and sum("prompt" in r for r in mine) == 1
    kept = {(bench._key(r), r["raw"], r["tokens_out"]) for r in first}
    assert kept <= {(bench._key(r), r["raw"], r["tokens_out"]) for r in rows}
    more = Says()
    assert bench.main(args + ["--samples", "6"], cfg=cfg, client=more) == 0 and len(more.asked) == 40   # 每格再补两遍
    assert len(samples_of(tmp_path, "t")) == 120


def test_ctrl_c_stops_after_the_cell_in_hand(tmp_path):
    import _thread
    import time
    bench = _load()
    cfg = stopped(tmp_path, "t1-a", "t1-b")

    class Interrupted(Says):
        def complete(self, req):
            if len(self.asked) == 6:
                _thread.interrupt_main()                                     # 有人按了 Ctrl-C
                time.sleep(1.2)                                              # 这一遍还在路上
            return super().complete(req)

    brain = Interrupted(cost=0.01)
    with pytest.raises(KeyboardInterrupt):
        bench.main(["run", "--lives", "t1-a", "t1-b", "--name", "c", "--samples", "2", "--part", "1", "--workers", "2",
                    "--tmp", str(tmp_path / "w")], cfg=cfg, client=brain)
    assert len(brain.asked) <= 14                                            # 手上的格做完就停：没有把剩下的七十多遍都问完
    meta = json.loads((tmp_path / "logs" / "bench" / "c" / "meta.json").read_text(encoding="utf-8"))
    assert meta["spent"] == pytest.approx(0.01 * len(samples_of(tmp_path, "c")))


def test_if_the_brain_is_swapped_anyway_the_cell_is_refused_not_recorded(tmp_path, monkeypatch):
    """第二道闸：万一框架还是把大脑换了（以后换脑的路变了），这一格报错作废，不把别的大脑答的当成样本。"""
    import copy as _copy
    bench = _load()
    cfg = stopped(tmp_path, "t1-a")
    other = _copy.deepcopy(cfg)
    other.brains = {"other": {"provider": "mock", "model": "mock-2", "api_key_env": "NOPE"}}
    other.brain = "other"
    real = bench.set_scene

    def leaky(cfg, life_id, **kw):
        now = real(cfg, life_id, **kw)
        home = Path(cfg.paths.data_dir) / "lives" / life_id / "life.json"
        meta = json.loads(home.read_text(encoding="utf-8"))
        meta["config_brain"] = "default"                                   # 像是没有挡住：它以为配置刚改过
        home.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return now

    monkeypatch.setattr(bench, "set_scene", leaky)
    brain = Says()
    with pytest.raises(RuntimeError, match="台架接着的那个大脑"):
        cell(bench, other, tmp_path, "慌", "都有", n=3, brain=brain)
    with pytest.raises(RuntimeError, match="台架接着的那个大脑"):
        stretch(bench, other, tmp_path, "好", "照常", brain=brain)
    assert not list((tmp_path / "w").iterdir())


def test_the_blind_sheet_does_not_give_itself_away(tmp_path):
    """审查找到的四处露底：组号跟着情绪排、第二部分的钟点、堆里个数不一样、长短。"""
    bench = _load()
    rows = fake_rows()
    for r in rows:                                                          # “只有字”那一种写得长，别的短
        if r["part"] == 1:
            r["text"] = r["text"] + ("长" * 400 if r["arm"] == "只有字" else "短" * 150)
            r["raw"] = r["text"] + ("\n→ wait" if r["act"] == "wait" else "\n→ sandbox do {}")
    # a. 组号看不出是哪种情绪：换几个种子，前六组的情绪顺序不是同一个
    orders = set()
    for seed in range(6):
        bench.write_reading(tmp_path / f"s{seed}", rows, seed=seed)
        key = json.loads((tmp_path / f"s{seed}" / "key.json").read_text(encoding="utf-8"))
        orders.add(tuple(key[f"一-{n:02d}"]["emotion"] for n in range(1, 7)))
    assert len(orders) >= 4
    out = tmp_path / "s0"
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    sheet = (out / "盲读.md").read_text(encoding="utf-8") + (out / "盲读-其余.md").read_text(encoding="utf-8")
    answers = (out / "答案.md").read_text(encoding="utf-8")
    # d. 一组里每个念头截到同样长，“→”那一行换成一句“想去做”；截到多长、每堆的上限写在答案里
    for block in re.split(r"^### ", sheet, flags=re.M)[1:]:
        gid = block.split(" ")[0]
        if not gid.startswith("一-"):
            continue
        shown = [len("".join(l[2:] for l in q.splitlines() if l.startswith("> "))) for q in re.findall(r"(?:^> .*\n?)+", block, flags=re.M)]
        assert len(shown) == 12 and max(shown) - min(shown) <= 2, (gid, shown)
        assert block.count("（想去做：") == 12 and key[gid]["shown_chars"] == min(shown) or key[gid]["shown_chars"] + 2 == max(shown)
        assert f"前 {key[gid]['shown_chars']} 个字" in answers[answers.index(gid):].split("\n\n")[0]
    # b. 第二部分：盲读里只有三段的名字，钟点在答案里
    two = next(b for b in re.split(r"^### ", sheet, flags=re.M)[1:] if b.startswith("二-"))
    assert two.count("紧接着") == 3 and two.count("过一个钟头") == 3 and two.count("再过三个钟头") == 3
    gid = two.split(" ")[0]
    assert all(len(p["hours"]) == 12 for p in key[gid]["piles"].values()) and "事后" in answers[answers.index(gid):].split("\n\n")[0]
    # c. 一格取到的不够分给三组：不够一整堆的那一组不出，列在旁证里
    few = [r for r in rows if not (r["part"] == 1 and (r["life"], r["front"], r["arm"]) == ("x-a", "清单", "平静") and r["i"] >= 7)]
    bench.write_reading(tmp_path / "few", few, seed=0)
    key = json.loads((tmp_path / "few" / "key.json").read_text(encoding="utf-8"))
    mine = [g for g in key.values() if g["part"] == 1 and (g["life"], g["front"]) == ("x-a", "清单")]
    assert len(mine) == 2 and all(len(p["i"]) == 3 for g in key.values() if g["part"] == 1 for p in g["piles"].values())
    assert "x-a · 清单 · 平静 · 平静：不够分" in (tmp_path / "few" / "旁证.md").read_text(encoding="utf-8")


def test_nothing_else_from_the_world_arrives_during_the_stretch(tmp_path):
    """审查：八条命里有四条，在事后八个钟头以内世界里有别的事到点（危机、作品卖出），有的只落在某一种给法里。
    这一段里只有放进去的那一件事。"""
    bench = _load()
    cfg = a_life(tmp_path)
    home = tmp_path / "data" / "lives" / "t1-a" / "life.json"
    meta = json.loads(home.read_text(encoding="utf-8"))
    peek = bench.copy_life(cfg, "t1-a", tmp_path / "peek")
    slot = int((bench.set_scene(peek, "t1-a", balance=15.0, front=None, hour=10) - meta["sandbox"]["t0"]) // 3600)
    meta["sandbox"]["next_crisis"] = slot + 2                              # 事后两个钟头有一场危机到点
    meta["sandbox"]["gallery"] = [{"title": f"作品{i}", "quality": 1.0, "tick": 0, "sold": False} for i in range(3000)]
    home.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    for way in bench.WAYS:
        rows = stretch(bench, cfg, tmp_path, "坏", way)[0]
        assert rows[-1]["hours_since"] > 4
        assert not any("危机" in r["prompt"] or "买下了我的作品" in r["prompt"] for r in rows), way
        assert not [c for r in rows for c in r["stage"] if c["src"] == "world"]


def test_the_stretch_is_a_calm_morning_and_the_loss_is_not_counted_as_spending(tmp_path):
    bench = _load()
    cfg = a_life(tmp_path)
    rows = stretch(bench, cfg, tmp_path, "坏", "余波关掉")[0]
    assert " 10:00。" in rows[0]["prompt"]                                    # 上午十点开始：三段都落在白天，“想歇”不来搅
    assert all(r["needs"]["rest"] < 0.35 for r in rows)
    life = opened(bench, cfg, tmp_path)
    before = life.wallet.runway_days()
    bench.happen(life, "坏", felt=True)
    # 被扣走的 $2 是一次性的，不算进“每天花多少”：能撑几天只按余额少了算（原来算成开销，c5-c 坏事以后“钱紧”就响了）
    assert life.wallet.balance == pytest.approx(4.0) and life.wallet.runway_days() == pytest.approx(before * 4.0 / 6.0)
    life.memory.close()


def test_the_side_evidence_checks_the_scene_of_the_stretch_too(tmp_path):
    bench = _load()
    rows = fake_rows()
    for r in rows:
        if r["part"] == 2 and (r["life"], r["event"]) == ("x-b", "坏"):
            r["needs"] = {"survival": 0.41, "rest": 0.1}
    bench.write_reading(tmp_path / "out", rows, seed=0)
    side = (tmp_path / "out" / "旁证.md").read_text(encoding="utf-8")
    assert table_cell(side, "在响的需要", "| x-b |", "| 坏 |") == "survival 0.41" and table_cell(side, "在响的需要", "| x-a |", "| 坏 |") == "没有"


def test_only_stopped_sandbox_lives_are_taken_and_leftovers_are_swept(tmp_path, capsys):
    bench = _load()
    cfg = stopped(tmp_path, "t1-a")
    home = tmp_path / "data" / "lives" / "t1-a" / "life.json"
    # 上一次被杀时留在临时目录里的拷贝：这一次开头扫掉
    left = tmp_path / "w" / "t1-a-abc123" / "data"
    left.mkdir(parents=True)
    (tmp_path / "w" / "别人的东西").mkdir()
    args = ["run", "--lives", "t1-a", "--name", "s", "--quick", "--part", "1", "--tmp", str(tmp_path / "w")]
    assert bench.main(args, cfg=cfg, client=Says()) == 0
    assert not left.exists() and (tmp_path / "w" / "别人的东西").exists()
    meta = json.loads((tmp_path / "logs" / "bench" / "s" / "meta.json").read_text(encoding="utf-8"))
    assert meta["brains"] == {"t1-a": "default（mock）"}                       # 是哪个大脑答的
    # 按真实时间活在真实世界里的那条命：不测（它的拷贝眼前会摆一张沙盒的清单，它没见过沙盒）
    real = json.loads(home.read_text(encoding="utf-8"))
    real["sandbox"] = None
    home.write_text(json.dumps(real, ensure_ascii=False), encoding="utf-8")
    import os
    os.utime(home, (home.stat().st_atime - 3600, home.stat().st_mtime - 3600))
    brain = Says()
    assert bench.main(["run", "--lives", "t1-a", "--name", "s2", "--quick"], cfg=cfg, client=brain) == 1 and not brain.asked
    assert "沙盒" in capsys.readouterr().out and bench.RUNNING_S >= 300      # 大脑重试最长三分多钟：两分钟不够认出“还在跑”


def test_counting_what_it_says_skips_denials_and_the_frameworks_own_words(tmp_path):
    bench = _load()
    said = lambda text, emo: bench._says(text, bench.FEEL[emo])   # noqa: E731
    assert said("心里有点慌。", "慌") and said("我不安。", "慌")
    assert not said("不慌，慢慢来。", "慌") and not said("别着急。", "慌") and said("有点着急", "慌")
    assert not said("这类事带劲", "高兴") and not said("这类事没劲", "低落")      # “带劲 / 没劲”是框架自己摆在台上的话，不算它说的
    assert said("提不起劲", "低落") and said("挺高兴的", "高兴") and not said("不高兴", "高兴")


def test_judging_keeps_what_it_could_not_read_apart_and_forgets_judgements_of_other_samples(tmp_path):
    bench = _load()
    cfg = base_cfg(tmp_path)
    out = tmp_path / "logs" / "bench" / "j2"
    out.mkdir(parents=True)
    bench.save_rows(out / "samples.jsonl", fake_rows())
    assert bench.main(["report", "--name", "j2"], cfg=cfg) == 0

    class Mumbles(Judge):
        def complete(self, req):
            res = super().complete(req)
            return LLMResult("我觉得都差不多吧", 500, 10, 0.0005) if len(self.asked) % 4 == 0 else res

    judge = Mumbles()
    assert bench.main(["judge", "--name", "j2"], cfg=cfg, client=judge) == 0
    got = [json.loads(l) for l in (out / "judge.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(g["pick"] == "?" for g in got) == len(got) // 4
    side = (out / "旁证.md").read_text(encoding="utf-8")
    cells = [c.strip() for c in next(l for l in side.splitlines() if "| 慌 |" in l and "都有" in l and "挑对" in l).strip("|").split("|")]
    unread = sum(g["pick"] == "?" for g in got if g["part"] == 1 and (g["emotion"], g["arm"]) == ("慌", "都有"))
    assert unread > 0 and cells[-1] == f"挑反 0%；看不懂 {unread}"                # 看不懂的单列，不算进“挑反”
    # 换一个种子重排：堆里放的是另外几个念头了，原来的评分不再算数（不然旁证里的数说的是别的样本）
    assert bench.main(["report", "--name", "j2", "--seed", "5"], cfg=cfg) == 0
    side = (out / "旁证.md").read_text(encoding="utf-8")
    left = [l for l in side.splitlines() if l.startswith("| 慌 | 都有 |") and "挑对" in l]
    assert not left or int(left[0].strip("|").split("|")[2]) < 6             # 六组里多半换了样本：原来的评分大多不算了
    asked = len(judge.asked)
    assert bench.main(["judge", "--name", "j2"], cfg=cfg, client=judge) == 0 and len(judge.asked) > asked   # 换了样本的重新评
