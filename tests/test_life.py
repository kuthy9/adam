import json
from pathlib import Path

import httpx
import pytest

from adam import prompts
from adam.clock import FakeClock
from adam.config import Config, LLMConfig
from adam.genome import Genome, load_genome
from adam.intuition import LIKE
from adam.life import SIM_START, Life, OldLifeError, current_life_id, death_cause, is_costly_deviation
from adam.llm import LLMResult, MockClient

PAGE = httpx.MockTransport(lambda r: httpx.Response(200, text="<p>一个普通的网页</p>",
                                                    headers={"content-type": "text/html"}))
GEN1 = Path(__file__).resolve().parents[1] / "genomes" / "gen1.yaml"
CAP_CAUSE = "实验额度用完（不是它自己造成的）"      # Kris 定的死因：到了每条命的花费上限
DAY_JSON = {"day": "这一天我写了点东西。", "insights": [], "values": [], "betrayed": [], "carry": [], "self": "",
            "predict": {"most": 1, "unsure": 1}, "chapter": None, "question": ""}


# 0.3.5 以前的身体（躺下就能睡、夜里睡到天亮、醒 16 小时攒满）。默认用这一版的身体；测旧身体的测试写 old_body=True。
OLD_BODY = dict(awake_hours_to_full=16.0, sleep_hours_to_clear=8.0, can_sleep_at=0.0, wake_when_rested=False)
NEW_BODY = dict(awake_hours_to_full=22.0, sleep_hours_to_clear=11.0, can_sleep_at=0.35, wake_when_rested=True)


def local(hour, day=2, minute=0):
    """它那边（多伦多）几点钟的时间戳。"""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime(2026, 12, day, hour, minute, tzinfo=ZoneInfo("America/Toronto")).timestamp()


def sim_cfg(tmp_path, old_body=False, **money):
    """模拟时钟 + 沙盒。seed_usd / rent_usd_per_day 设的是沙盒自己的那组数。"""
    cfg = Config()
    if old_body:
        for k, v in OLD_BODY.items():
            setattr(cfg.body, k, v)
    cfg.paths.data_dir = str(tmp_path / "data")
    cfg.paths.logs_dir = str(tmp_path / "logs")
    cfg.clock.simulated = True
    cfg.world.mode = "sandbox"
    for k, v in money.items():
        if k == "seed_usd":
            cfg.world.sandbox_seed_usd = v
        elif k == "rent_usd_per_day":
            cfg.world.sandbox_rent_usd_per_day = v
        else:
            setattr(cfg.wallet, k, v)
    return cfg


class Script:
    """照剧本想的大脑：念头按顺序给；剧本用完就只是“嗯。”；别的请求回答 other[kind] 或 {}。"""

    def __init__(self, thoughts=(), other=None, reasoning="", clock=None):
        self.thoughts, self.other, self.reasoning = list(thoughts), other or {}, reasoning
        self.calls, self.times, self.clock = [], [], clock

    def complete(self, req):
        self.calls.append(req)
        if req.kind == "thought":
            self.times.append(self.clock.now() if self.clock else 0.0)
            text = self.thoughts.pop(0) if self.thoughts else "嗯。"
        else:
            r = self.other.get(req.kind, {})
            text = r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)
        return LLMResult(text, 10, 10, 0.0, self.reasoning if req.thinking else "")


class SleepNow(Script):
    """总是想去睡觉的大脑。"""

    def complete(self, req):
        if req.kind == "thought" and not self.thoughts:
            self.thoughts.append("困了。\n→ 歇：睡")
        return super().complete(req)


def thoughts(client):
    return [c for c in client.calls if c.kind == "thought"]


def decisions(life):
    return life.log.read("decisions.jsonl")


def events(life, kind=None):
    return [e for e in life.log.read("events.jsonl") if kind is None or e["kind"] == kind]


def born(tmp_path, client, life_id="L", cfg=None, **kw):
    cfg = cfg or sim_cfg(tmp_path)
    clock = kw.pop("clock", None) or FakeClock(SIM_START)
    if isinstance(client, Script):
        client.clock = clock
    return Life.birth(Genome(id="g1"), cfg, client=client, life_id=life_id, clock=clock, transport=PAGE, **kw)


def test_mock_life_dies_of_rent_and_writes_reports(tmp_path):
    cfg = sim_cfg(tmp_path, seed_usd=1.0, rent_usd_per_day=5.0)
    life = Life.birth(Genome(id="g1"), cfg, client=MockClient(1), life_id="L1", transport=PAGE)
    assert life.run(max_steps=5000) == "dead"
    out = tmp_path / "logs" / "lives" / "L1"
    for name in ("走马灯.md", "尸检.md", "给下一代的信.md", "下一代基因草稿.yaml", "基因.yaml", "预感.json",
                 "decisions.jsonl", "events.jsonl", "state.jsonl"):
        assert (out / name).exists() and (out / name).stat().st_size > 0, name
    autopsy = (out / "尸检.md").read_text(encoding="utf-8")
    assert "饿死" in autopsy and "能量" not in autopsy
    draft = (out / "下一代基因草稿.yaml").read_text(encoding="utf-8")
    assert "generation: 2" in draft and "不冒充人类" in draft
    assert life.wallet.balance <= cfg.wallet.dying_reserve_usd + 1e-9
    assert current_life_id(cfg) == "L1"


def test_monthly_cap_hibernates_then_wakes_next_month(tmp_path):
    cfg = sim_cfg(tmp_path, monthly_cap_usd=0.01, rent_usd_per_day=0.0)
    cfg.clock.simulated = False             # 每月上限是真实时钟下的保护；模拟时钟下不用它（见加速的沙盒）
    life = Life.birth(Genome(id="g1"), cfg, client=MockClient(1, 1.0, 5.0), life_id="L2", clock=FakeClock(SIM_START),
                      transport=PAGE)
    assert life.run(max_steps=200) == "hibernating"
    assert life.status == "hibernating"
    life.clock.advance(32 * 86400)
    again = Life.resume("L2", cfg, client=MockClient(1), clock=life.clock, transport=PAGE)
    assert again.run(max_steps=1) != "hibernating"
    assert events(again, "wake_from_hibernation")


def test_resume_mid_sleep_no_double_rent_no_double_consolidation(tmp_path):
    cfg = sim_cfg(tmp_path)
    clock = FakeClock(SIM_START)
    life = born(tmp_path, SleepNow(), "L3", cfg, clock=clock)
    life.inner.vitals.sleep_pressure = 0.9
    life.meta["asleep_until"] = clock.now() + 8 * 3600     # 模拟：整理完、睡下之后机器重启
    life.meta["sleep"] = {"hours": 8.0, "full": True, "forced": False, "dream": None}
    life.save()
    clock.advance(3 * 3600)
    client = SleepNow(clock=clock)
    again = Life.resume("L3", cfg, client=client, clock=clock)
    start, bal = clock.now(), again.wallet.balance
    again.run(max_steps=1)
    assert clock.now() - start >= 5 * 3600 - 1                                  # 睡完剩下的部分
    assert client.calls[0].kind == "thought"                                    # 醒来先有念头，没有重复整理
    assert "刚醒" in client.calls[0].prompt
    assert bal - again.wallet.balance == pytest.approx(0.60 * 8 / 24, abs=0.03)  # 房租只按真实时间扣一次
    assert events(again, "wake")[0]["hours"] == 8.0
    first = decisions(again)[0]
    assert first["needs"]["rest"] < 0.5                                         # 睡了八小时，不那么困了


def test_resume_refuses_v01_and_v02_lives(tmp_path):
    cfg = sim_cfg(tmp_path)
    for name, version in (("OLD1", "0.1.1"), ("OLD2", "0.2.1")):
        d = tmp_path / "data" / "lives" / name
        d.mkdir(parents=True)
        (d / "life.json").write_text(json.dumps({"life_id": name, "version": version}), encoding="utf-8")
        with pytest.raises(OldLifeError):
            Life.resume(name, cfg)


class Courier(FakeClock):
    """等到某个时刻，有人给它留了一条消息。"""

    def __init__(self, start, desk_of, at, text):
        super().__init__(start)
        self.desk_of, self.at, self.text, self.sent = desk_of, at, text, False

    def sleep(self, seconds):
        super().sleep(seconds)
        if not self.sent and self.t >= self.at:
            self.sent = True
            self.desk_of().tell("L4", self.text)


def test_world_messages_reach_the_moment_at_once(tmp_path):
    box = {}
    clock = Courier(SIM_START, lambda: box["life"].desk, SIM_START + 20 * 60, "有人想找我写一段文字")
    client = Script(["先歇会儿。\n→ 歇：等 300 分钟", "有消息。"], clock=clock)
    life = box["life"] = born(tmp_path, client, "L4", clock=clock)
    life.desk.revoke("stripe")
    life.run(max_steps=2)
    first, second = thoughts(client)
    assert "收回" in first.prompt                                   # 世界的反应进到这一刻
    assert client.times[1] - client.times[0] < 30 * 60             # 等的时候来了消息：马上醒，没等满 300 分钟
    assert "有人想找我写一段文字" in second.prompt
    d = decisions(life)
    assert d[1]["depth"] == "deep" and any(s["src"] == "message" and s["on"] for s in d[1]["stage"])


def test_decision_log_keeps_digest_keys_and_adds_evidence_fields(tmp_path):
    life = Life.birth(Genome(id="g1"), sim_cfg(tmp_path), client=MockClient(3), life_id="L5", transport=PAGE)
    life.run(max_steps=40)
    rows = decisions(life)
    assert len(rows) == 40
    old = {"thought", "intent", "tool", "args", "rest", "result", "params", "cost_usd", "balance_after", "fallback",
           "time", "tick", "feelings"}
    new = {"day", "depth", "slots", "stage", "impulses", "needs", "strongest_need", "serves", "recalls", "affect",
           "gut", "surprise", "appraisal", "brain", "act"}
    for d in rows:
        assert old | new <= set(d), (old | new) - set(d)
        assert isinstance(d["args"], str) and "thinking" in d["params"]
        assert d["rest"] is None or d["rest"]["kind"] in ("sleep", "wait")
        assert set(d["needs"]) == {"survival", "rest", "competence", "autonomy", "novelty"}
        assert all({"src", "text", "sal", "on"} <= set(s) for s in d["stage"])
        assert sum(s["on"] for s in d["stage"]) <= d["slots"]
    acted = [d for d in rows if d["tool"]]
    assert acted and all(d["gut"] and d["appraisal"] and d["result"] for d in acted)
    assert all(d["version"] == "0.3.6" and d["prompt_version"] == "p9" for d in rows)


def test_repeated_failures_show_up_as_gut_feeling_on_stage(tmp_path):
    miss = "再试一次。\n→ 做：gig {}"
    life, client = with_gig(tmp_path, "L6", [miss, miss, miss, "算了，想想别的。"])
    life.toolbox._tools["gig"] = Flop()
    life.run(max_steps=4)
    last = thoughts(client)[3]
    assert "落空" in last.prompt                                  # 预感以感觉出现在此刻
    assert "没做成" in last.system                                # 没做成的事成了心事，一直在心里
    d = decisions(life)
    assert d[0]["gut"]["expect"] > d[2]["gut"]["expect"]          # 框架自己的预期在下降，不靠大脑报的把握
    assert d[0]["appraisal"]["strength"] > d[2]["appraisal"]["strength"]   # 意料之中的失败越来越没感觉
    assert events(life, "concern_open") and not any(ch.isdigit() for ch in last.prompt.split("此刻心里：")[1])
    assert len(events(life, "concern_open")) == 1 and life.self_.concerns[0].heat < 0.6    # 0.3.5：又没做成，不因此更热


def test_reaching_for_a_job_that_is_gone_is_not_a_failed_attempt(tmp_path):
    """c4：去交一件已经交过的活，身体把它记成“一类事没做成”——心事里“没做成：已经不在了的活”，预感里“这类事最近总是落空”。
    c4-a 读完的结论是“这活我没真交成”，同一个编号交了 14 次。那件活不在了是一件事实，不是一次失败。"""
    gone = '再交一次。\n→ 做：sandbox {"op": "do", "id": "job-0-9", "content": "交一份"}'
    client = Script([gone, gone, gone, "想想别的。"])
    life = born(tmp_path, client, "G1")
    life.run(max_steps=3)
    assert life.meta["last_kind"] == "" and "没有这个编号" in life.meta["last_result"]   # 不算“刚做的那类事”，结果照样带到下一刻
    life.run(max_steps=1)
    d = decisions(life)
    assert [(x["result"]["ok"], x["result"]["activity"]) for x in d[:3]] == [(False, "sandbox:none")] * 3
    assert not events(life, "concern_open") and life.self_.concerns == []            # 不成心事
    assert life.gut.known("sandbox:none") == 0                                       # 预感里没有这本账
    assert all(x["appraisal"] == {"strength": 0.0, "sign": 0, "word": "", "taste": 0.0, "uneasy": 0.0} and x["surprise"] == 0.0
               for x in d[:3])                                                       # 不评价：不动情感和需要
    assert life.inner.affect.word == "" and "sandbox:none" not in life.meta["recent_kinds"]
    last = thoughts(client)[3]
    assert "我刚才做的那件事的结果：\n市场上没有这个编号。" in last.prompt             # 下一刻它照样知道
    for said in (last.prompt, last.system, " ".join(life.self_.today)):
        assert "已经不在了的活" not in said and "没做成" not in said and "落空" not in said
    assert "市场上没有这个编号。" in " ".join(life.self_.today)
    mine = [e for e in life.memory.episodes() if e["kind"] == "sandbox:none"]
    assert len(mine) == 3 and mine[0]["text"] == "再交一次。 市场上没有这个编号。"      # 记得，照实记


def test_restraint_keeps_the_gap_growing(tmp_path):
    client = Script(["还不想睡，再想想。", "再撑一会儿。", "还是不睡。"])
    # 傍晚：困意和昼夜一起往上走。（上午不一样：0.3.6 的身体每小时攒 0.045，而昼夜在上午每小时最多退 0.05，
    # 忍着的那一两个钟头缺口是平的——人上午也这样。）
    life = born(tmp_path, client, "L7", clock=FakeClock(local(19)))
    life.inner.vitals.sleep_pressure = 0.85
    life.run(max_steps=3)
    d = decisions(life)
    assert d[0]["strongest_need"] == "rest" and d[0]["serves"] is None        # 最强的冲动是睡，它没照做
    assert any(s["src"] == "impulse" and "睡" in s["text"] and s["on"] for s in d[0]["stage"])
    assert d[2]["needs"]["rest"] > d[0]["needs"]["rest"]                      # 忍着的时候，缺口照常变大
    assert d[2]["affect"]["valence"] < d[0]["affect"]["valence"]              # 心情也照常变差
    assert life.inner.vitals.sleep_pressure > 0.85


def test_forced_collapse_after_overtime(tmp_path):
    client = Script(["撑着。\n→ 歇：等 60 分钟"] * 3 + ["……"])
    life = born(tmp_path, client, "L8")
    life.inner.vitals.sleep_pressure, life.inner.vitals.overtime_h = 1.0, 3.5
    start = life.clock.now()
    life.run(max_steps=4)
    col = events(life, "collapse")
    assert len(col) == 1 and life.clock.now() - start > 6 * 3600   # 身体自己睡过去了，睡了很久
    assert life.inner.vitals.overtime_h == 0 and life.inner.vitals.sleep_pressure < 0.5
    after = [c for c in thoughts(client) if "昏睡" in c.prompt]
    assert len(after) == 1


def test_idle_gap_between_5_and_30_minutes_and_60s_after_acting(tmp_path):
    client = Script(["想想。", "写点东西。\n→ 做：diary 今天很安静", "再想想。", "嗯。"])
    life = born(tmp_path, client, "L9")
    life.run(max_steps=4)
    gaps = [b - a for a, b in zip(client.times, client.times[1:])]
    assert 5 * 60 <= gaps[0] <= 30 * 60          # 只是想了想：念头变稀
    assert gaps[1] == 60                         # 刚做完事：60 秒后下一个念头
    assert 5 * 60 <= gaps[2] <= 30 * 60
    calm = born(tmp_path / "b", Script(["想想。", "嗯。"]), "L9b")
    uneasy = born(tmp_path / "c", Script(["想想。", "嗯。"]), "L9c")
    uneasy.inner.affect.arousal = 0.95
    uneasy.inner.needs["novelty"] = 0.9
    calm.run(max_steps=2)
    uneasy.run(max_steps=2)
    gap = lambda life: life.mind.client.times[1] - life.mind.client.times[0]
    assert gap(uneasy) < gap(calm)               # 越不安越密


def test_long_downtime_is_not_awake_time(tmp_path):
    cfg = sim_cfg(tmp_path, rent_usd_per_day=0.0)
    clock = FakeClock(SIM_START)
    life = born(tmp_path, Script(["嗯。"]), "L10", cfg, clock=clock)
    life.run(max_steps=1)
    clock.advance(5 * 86400)                     # NAS 关机五天
    again = Life.resume("L10", cfg, client=Script(["我在。"], clock=clock), clock=clock)
    again.run(max_steps=1)
    assert again.inner.vitals.sleep_pressure <= 0.5 and not events(again, "collapse")
    assert all(v <= 0.8 for k, v in again.inner.needs.items() if k not in ("survival", "rest"))


def test_deliberate_recall_lands_in_next_moment(tmp_path):
    client = Script(["那次到底怎么回事？\n→ 想起：研究题", "哦，是那样。"])
    life = born(tmp_path, client, "L11")
    life.memory.add_episode("我第一次解出研究题，手都在抖", SIM_START - 20 * 86400, 0, intensity=0.9, valence=0.9)
    life.run(max_steps=2)
    second = thoughts(client)[1]
    assert "努力回想" in second.prompt and "第一次解出研究题" in second.prompt
    assert client.times[1] - client.times[0] == 60
    d = decisions(life)
    assert d[0]["act"] == "recall" and d[0]["recalls"][-1]["route"] == "deliberate"
    life.run(max_steps=1)
    assert "努力回想" not in thoughts(client)[2].prompt             # 想起来的东西只进下一刻，不会一直挂着


def test_drop_concern_is_logged(tmp_path):
    client = Script(["算了，不想它了。\n→ 放下：研究题"])
    life = born(tmp_path, client, "L12")
    life.self_.open_concern("没做成：小市场里的研究题", "sandbox:academic", 0.8, "interrupted", 0)
    life.run(max_steps=1)
    closed = events(life, "concern_closed")
    assert closed and closed[0]["how"] == "dropped" and life.self_.concerns == []


def test_brain_swap_between_thoughts_is_logged_and_keeps_self(tmp_path):
    cfg = sim_cfg(tmp_path)
    cfg.brains = {"b2": {"provider": "mock", "mock_seed": 9}}
    life = Life.birth(Genome(id="g1"), cfg, life_id="L13", transport=PAGE)
    life.run(max_steps=30)
    life.self_.propose_value("把接下的活认真做完", day=1, costly=True)
    life.self_.open_concern("没做成：研究题", "sandbox:academic", 0.9, "interrupted", 1)
    life.save()
    before = {"values": life.self_.to_dict()["values"], "gut": set(life.gut.table), "story": life.memory.story()}
    assert life.meta["brain"] == "default" and before["gut"]
    life.set_brain("b2")
    again = Life.resume("L13", cfg, transport=PAGE)
    again.run(max_steps=1)
    swap = events(again, "brain_swap")
    assert len(swap) == 1 and (swap[0]["from"], swap[0]["to"]) == ("default", "b2")
    assert again.meta["brain"] == "b2" and decisions(again)[-1]["brain"] == "b2"
    assert again.self_.to_dict()["values"] == before["values"]              # 换了大脑，在乎的东西还在
    assert before["gut"] <= set(again.gut.table) and again.memory.story() == before["story"]
    assert any(c.kind == "sandbox:academic" for c in again.self_.concerns)
    req = again.mind.client.calls[-1]
    assert "b2" not in req.system + req.prompt and "大脑" not in req.system + req.prompt   # 它不会被告知
    again.run(max_steps=3)
    assert len(events(again, "brain_swap")) == 1


def test_unknown_brain_name_is_refused_and_life_goes_on(tmp_path, notes):
    life = born(tmp_path, Script(["嗯。", "嗯。"]), "L14", notifier=notes)
    (life.data_dir / "brain").write_text("nope", encoding="utf-8")
    assert life.run(max_steps=2) == "paused" and life.tick == 2
    assert len(events(life, "brain_swap_failed")) == 1 and life.meta["brain"] == "default"
    assert any("nope" in n[1] for n in notes.sent)
    with pytest.raises(KeyError):
        life.set_brain("nope")


def test_config_brain_change_on_restart_counts_as_a_swap(tmp_path):
    cfg = sim_cfg(tmp_path)
    cfg.brains = {"b2": {"provider": "mock", "mock_seed": 9}}
    life = Life.birth(Genome(id="g1"), cfg, life_id="L15", transport=PAGE)
    life.run(max_steps=2)
    cfg.brain = "b2"
    again = Life.resume("L15", cfg, transport=PAGE)
    again.run(max_steps=1)
    assert events(again, "brain_swap")[0]["to"] == "b2"


def test_brain_removed_from_config_falls_back_and_is_logged(tmp_path):
    cfg = sim_cfg(tmp_path)
    cfg.brains = {"b2": {"provider": "mock", "mock_seed": 9}}
    cfg.brain = "b2"
    life = Life.birth(Genome(id="g1"), cfg, life_id="L15b", transport=PAGE)
    life.run(max_steps=1)
    cfg.brains, cfg.brain = {}, ""
    again = Life.resume("L15b", cfg, transport=PAGE)
    assert again.run(max_steps=1) == "paused" and again.meta["brain"] == "default"
    swap = events(again, "brain_swap")
    assert len(swap) == 1 and (swap[0]["from"], swap[0]["to"]) == ("b2", "default")


def test_sandbox_uses_its_own_seed_and_rent(tmp_path):
    life = born(tmp_path, Script(), "L16")
    assert life.wallet.balance == 8.0 and events(life, "birth")[0]["seed_usd"] == 8.0
    life.clock.advance(86400)
    life.run(max_steps=1)
    assert life.wallet.balance == pytest.approx(7.40, abs=0.01)
    cfg = sim_cfg(tmp_path / "real")
    cfg.world.mode = "real"
    real = Life.birth(Genome(id="g1"), cfg, client=Script(), life_id="L16r", transport=PAGE)
    assert real.wallet.balance == 100.0 and real.sandbox is None


def test_training_samples_written_after_full_sleep(tmp_path):
    client = Script(["写点东西。\n→ 做：diary 今天写了点东西", "困了。\n→ 歇：睡", "醒了。"],
                    other={"consolidate": DAY_JSON})
    life = born(tmp_path, client, "L17")
    life.inner.vitals.sleep_pressure = 0.9
    life.run(max_steps=3)
    files = list((tmp_path / "data" / "training" / "L17").glob("sleep-*.jsonl"))
    assert files and "这一天我写了点东西" in files[0].read_text(encoding="utf-8")
    sleep = events(life, "sleep")[0]
    assert sleep["consolidated"] and sleep["hours"] >= 2 and events(life, "prediction")
    woke = thoughts(client)[2]
    assert "刚醒" in woke.prompt and "（昨天）这一天我写了点东西。" in woke.system   # 睡醒以后，昨天还在心里
    assert life.memory.days()[0]["text"] == "这一天我写了点东西。"


def test_nap_does_not_consolidate(tmp_path):
    client = Script(["眯一会儿。\n→ 歇：睡", "醒了。"], other={"consolidate": DAY_JSON})
    life = born(tmp_path, client, "L18")           # 上午九点，有点困但不太困：只是小睡
    life.inner.vitals.sleep_pressure = 0.5
    life.run(max_steps=2)
    assert events(life, "nap") and not events(life, "sleep")
    assert not [c for c in client.calls if c.kind == "consolidate"]
    assert 20 * 60 <= client.times[1] - client.times[0] <= 100 * 60


def test_bad_output_is_just_a_thought_and_logged(tmp_path):
    client = Script(["", "→ 做：send_email {}", "我想 A → B。\n→ 歇：睡\n→ 歇：睡"], other={"consolidate": DAY_JSON},
                    reasoning="想了很久")
    life = born(tmp_path, client, "L19")
    life.run(max_steps=3)
    d = decisions(life)
    assert [x["fallback"] for x in d] == [True, True, False] and d[2]["extra"] is True
    assert len(events(life, "fallback")) == 2
    assert d[0]["truncated"] is False and d[0]["tokens_out"] == 10


def test_full_tool_result_reaches_next_moment(tmp_path):
    page = "<p>" + "开头" * 400 + "</p><p>藏在后面的关键句</p>"
    t = httpx.MockTransport(lambda r: httpx.Response(200, text=page, headers={"content-type": "text/html"}))
    client = Script(["读读看。\n→ 做：read_web https://a.com", "嗯。"])
    cfg = sim_cfg(tmp_path)
    clock = FakeClock(SIM_START)
    client.clock = clock
    life = Life.birth(Genome(id="g1"), cfg, client=client, life_id="L20", clock=clock, transport=t)
    life.run(max_steps=2)
    assert "藏在后面的关键句" in thoughts(client)[1].prompt


def test_a_key_echoed_by_a_service_never_reaches_the_mind_or_the_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("SVC_KEY", "sk-secret-xyz")
    cfg = sim_cfg(tmp_path)
    cfg.tools.services = {"svc": {"base_url": "https://api.example.com", "key_env": "SVC_KEY", "auth": "bearer"}}
    echo = httpx.MockTransport(lambda r: httpx.Response(200, text="你发来的是 " + r.headers.get("authorization", "")))
    clock = FakeClock(SIM_START)
    client = Script(['查一下。\n→ 做：http_api {"service": "svc", "method": "GET", "path": "/me"}', "嗯。"], clock=clock)
    life = Life.birth(Genome(id="g1"), cfg, client=client, life_id="L21k", clock=clock, transport=echo)
    life.run(max_steps=2)
    assert decisions(life)[0]["result"]["ok"] is True
    seen = "".join(c.system + c.prompt for c in client.calls)
    stored = "".join(e["text"] + e["obs"] for e in life.memory.episodes())
    logs = "".join(p.read_text(encoding="utf-8") for p in life.log_dir.glob("*.jsonl"))
    assert "发来的是" in thoughts(client)[1].prompt
    for text in (seen, stored, logs, (life.data_dir / "life.json").read_text(encoding="utf-8")):
        assert "sk-secret-xyz" not in text


def test_prompt_is_first_person_everywhere(tmp_path):
    client = MockClient(5)
    life = Life.birth(Genome(id="g1"), sim_cfg(tmp_path, rent_usd_per_day=0.0), client=client, life_id="L21",
                      transport=PAGE)
    life.run(max_steps=300)
    inner = [c for c in client.calls if c.kind in ("thought", "consolidate", "dream")]
    assert len(inner) >= 300 and any(c.kind == "consolidate" for c in inner)
    for c in inner:
        text = c.system + c.prompt
        assert "你" not in text, text[text.index("你") - 40:text.index("你") + 40]
        assert c.system.startswith("把下面这一刻接着想下去。")


def test_being_broke_alone_does_not_make_every_thought_expensive(tmp_path):
    # 钱紧的时候，眼前有事才认真想；没事发呆的念头不该一律开着最贵的那一档，把自己更快地烧光
    cfg = sim_cfg(tmp_path, seed_usd=0.9, rent_usd_per_day=0.30)
    client = Script(["发呆。", "看看。\n→ 做：sandbox {\"op\": \"look\"}", "嗯。"])
    life = born(tmp_path, client, "L22", cfg)
    life.clock.advance(86400)                      # 过了一天：只剩两天的钱
    life.run(max_steps=3)
    d = decisions(life)
    assert d[0]["needs"]["survival"] >= 0.7
    assert d[0]["depth"] != "deep" and thoughts(client)[0].thinking is False
    assert d[2]["depth"] == "deep"                 # 刚做了一件事，结果摆在眼前：这时候认真想


def test_history_crush_cause():
    assert death_cause(0.7, 0.5) == "被自己的历史压垮"
    assert death_cause(0.2, 0.5) == "饿死"


def test_costly_deviation():
    assert is_costly_deviation("diary", "diary", 3.0)
    assert is_costly_deviation("sandbox", "sandbox:creative", 3.0)
    assert not is_costly_deviation("sandbox", "sandbox:business", 3.0)
    assert not is_costly_deviation("diary", "diary", 30.0)
    assert not is_costly_deviation("diary", "diary", None)


class Flaky(Script):
    """某一类请求会出事的大脑：fail={kind: 异常}，出过 times 次以后恢复。"""

    def __init__(self, thoughts=(), other=None, fail=None, times=1, clock=None):
        super().__init__(thoughts, other, clock=clock)
        self.fail, self.left = fail or {}, times

    def complete(self, req):
        if req.kind in self.fail and self.left > 0:
            self.left -= 1
            self.calls.append(req)
            raise self.fail[req.kind]
        return super().complete(req)


def test_repeating_one_act_stops_feeling_new(tmp_path):
    client = Script(["写点东西。\n→ 做：diary 今天很安静"] * 8)
    life = born(tmp_path, client, "L23")
    life.inner.needs["novelty"] = 0.6
    life.run(max_steps=8)
    d = decisions(life)
    assert d[0]["novelty"] > 0.9 and all(x["novelty"] < 0.1 for x in d[1:])
    assert not any(x["appraisal"]["word"] == "新鲜" for x in d[1:])
    assert d[7]["needs"]["novelty"] > d[1]["needs"]["novelty"]          # 一直做同一件事：越来越闷
    assert d[7]["affect"]["valence"] <= d[1]["affect"]["valence"] + 0.05 and d[7]["affect"]["arousal"] < 0.6


def test_brain_down_at_bedtime_still_sleeps_and_sorts_that_day_the_next_night(tmp_path):
    from adam.llm import LLMUnavailable
    clock = FakeClock(SIM_START)
    client = Flaky(["困了。\n→ 歇：睡", "醒了。", "困了。\n→ 歇：睡", "又醒了。"], other={"consolidate": DAY_JSON},
                   fail={"consolidate": LLMUnavailable("HTTP 503")}, times=9, clock=clock)
    life = born(tmp_path, client, "L24", clock=clock)
    life.inner.vitals.sleep_pressure = 0.9
    life.memory.add_episode("白天做了件事", clock.now(), 0, intensity=0.5)
    clock.advance(600)
    start = clock.now()
    assert life.run(max_steps=2) == "paused" and life.tick == 2          # 大脑出不来，身体照样睡
    assert clock.now() - start > 4 * 3600
    sleep = events(life, "sleep")[0]
    assert sleep["consolidated"] is False and sleep["skipped"] == "unavailable" and events(life, "wake")
    assert "刚醒" in thoughts(client)[1].prompt and life.inner.vitals.sleep_pressure < 0.5
    client.left = 0                                                       # 第二晚大脑回来了
    life.inner.vitals.sleep_pressure = 0.9
    life.run(max_steps=2)
    done = [c for c in client.calls if c.kind == "consolidate"][-1]
    assert "白天做了件事" in done.prompt and events(life, "sleep")[1]["consolidated"] is True   # 没整理成的那天补上了


def test_kill_during_consolidation_sleeps_it_off_and_sorts_that_day_once(tmp_path):
    cfg = sim_cfg(tmp_path)
    clock = FakeClock(SIM_START)
    crash = Flaky(["困了。\n→ 歇：睡"], fail={"consolidate": RuntimeError("进程被杀")}, clock=clock)
    life = born(tmp_path, crash, "L25", cfg, clock=clock)
    life.inner.vitals.sleep_pressure = 0.9
    life.memory.add_episode("第一天做的那件事", clock.now(), 0, intensity=0.5)
    clock.advance(600)
    with pytest.raises(RuntimeError):
        life.run(max_steps=1)
    client = Script(["醒了。", "困了。\n→ 歇：睡", "又醒了。", "困了。\n→ 歇：睡", "第三天。"],
                    other={"consolidate": DAY_JSON}, clock=clock)
    again = Life.resume("L25", cfg, client=client, clock=clock)
    before = clock.now()
    again.run(max_steps=1)
    assert client.calls[0].kind == "thought" and "刚醒" in client.calls[0].prompt     # 重启后睡完剩下的，不在半夜重新整理
    assert clock.now() - before > 4 * 3600 and again.inner.vitals.sleep_pressure < 0.5
    for _ in range(2):
        clock.advance(6 * 3600)                                                        # 白天过去了（一天只整理一次）
        again.inner.vitals.sleep_pressure = 0.9
        again.run(max_steps=2)
    nights = [c for c in client.calls if c.kind == "consolidate"]
    assert len(nights) == 2 and len(events(again, "wake")) == 3
    assert "第一天做的那件事" in nights[0].prompt                                       # 没整理成的那一天，第二晚补上
    assert "第一天做的那件事" not in nights[1].prompt                                   # 补过一次就不再整理


def test_message_survives_a_failed_brain_call(tmp_path):
    from adam.llm import LLMUnavailable
    cfg = sim_cfg(tmp_path)
    clock = FakeClock(SIM_START)
    down = Flaky(fail={"thought": LLMUnavailable("HTTP 503")}, times=9, clock=clock)
    life = born(tmp_path, down, "L26", cfg, clock=clock)
    life.desk.tell("L26", "有人想找我写一段开业的话，明天要")
    assert life.run(max_steps=1) == "paused" and life.tick == 0
    clock.advance(300)
    client = Script(["看到了。", "嗯。"], clock=clock)
    again = Life.resume("L26", cfg, client=client, clock=clock)
    again.run(max_steps=2)
    first, second = thoughts(client)
    assert "有人想找我写一段开业的话，明天要" in first.prompt and decisions(again)[0]["depth"] == "deep"
    assert "刚收到一条消息" not in second.prompt                                       # 想过一次以后不再重复摆出来
    assert sum("收到消息" in line for line in again.self_.today) == 1
    assert len([e for e in again.memory.episodes() if e["kind"] == "message"]) == 1


def test_brain_outage_is_not_awake_time(tmp_path):
    from adam.llm import LLMUnavailable
    cfg = sim_cfg(tmp_path, rent_usd_per_day=0.0)
    clock = FakeClock(SIM_START)
    down = Flaky(["嗯。"], fail={"thought": LLMUnavailable("HTTP 503")}, times=99, clock=clock)
    born(tmp_path, down, "L27", cfg, clock=clock)
    for _ in range(60):                                   # 五小时里每五分钟重试一次，都失败
        assert Life.resume("L27", cfg, client=down, clock=clock).run(max_steps=1) == "paused"
        clock.advance(300)
    again = Life.resume("L27", cfg, client=Script(["我在。"], clock=clock), clock=clock)
    again.run(max_steps=1)
    assert again.inner.vitals.sleep_pressure < 0.05        # 大脑不在的时间不算它醒着


def test_truncated_thought_is_logged(tmp_path):
    class Cut(Script):
        def complete(self, req):
            res = super().complete(req)
            res.truncated = req.kind == "thought"
            return res
    life = born(tmp_path, Cut(["想到一半就"]), "L28")
    life.run(max_steps=1)
    d = decisions(life)[0]
    assert d["truncated"] is True and d["tokens_out"] == 10


def test_brain_file_is_a_one_shot_request_and_config_changes_still_apply(tmp_path):
    cfg = sim_cfg(tmp_path)
    cfg.brains = {"b2": {"provider": "mock", "mock_seed": 9}, "b3": {"provider": "mock", "mock_seed": 3}}
    life = Life.birth(Genome(id="g1"), cfg, life_id="L29", transport=PAGE)
    life.set_brain("b2")
    life.run(max_steps=1)
    assert life.meta["brain"] == "b2" and not (life.data_dir / "brain").exists()       # 用过就收走
    cfg.brain = "b3"                                                                   # 之后改了配置：照配置换
    again = Life.resume("L29", cfg, transport=PAGE)
    again.run(max_steps=1)
    assert again.meta["brain"] == "b3" and [e["to"] for e in events(again, "brain_swap")] == ["b2", "b3"]
    cfg.brains = {"b4": {"provider": "mock", "mock_seed": 4}}                          # 改了名字：跟着配置走，不掉回默认
    cfg.brain = "b4"
    third = Life.resume("L29", cfg, transport=PAGE)
    third.run(max_steps=1)
    assert third.meta["brain"] == "b4"


def test_never_swaps_a_real_brain_for_the_mock_one_and_bad_config_does_not_crash(tmp_path, notes):
    from adam.config import LLMConfig
    cfg = sim_cfg(tmp_path)
    cfg.brains = {"sim": {"provider": "mock"}, "typo": {"provider": "opnai", "api_key_env": "K"},
                  "nokey": {"provider": "openai", "base_url": "https://other.example/v1"}}
    life = born(tmp_path, Script(["嗯。"] * 4), "L30", cfg, notifier=notes)
    life.brain_cfg = LLMConfig(provider="openai", model="real", base_url="https://real.example/v1")   # 假装它在用真的大脑
    for name in ("sim", "typo", "nokey"):
        (life.data_dir / "brain").write_text(name, encoding="utf-8")
        assert life.run(max_steps=1) == "paused"
    assert len(events(life, "brain_swap_failed")) == 3 and not events(life, "brain_swap")
    assert life.meta["brain"] == "default" and life.tick == 3 and isinstance(life.mind.client, Script)
    with pytest.raises(KeyError):
        life.set_brain("typo")


def test_dying_is_saved_before_the_last_words(tmp_path):
    cfg = sim_cfg(tmp_path)
    clock = FakeClock(SIM_START)
    crash = Flaky(["嗯。"], fail={"life_review": KeyboardInterrupt("进程被杀")}, clock=clock)   # 不是大脑出错，是进程没了
    life = born(tmp_path, crash, "L31", cfg, clock=clock)
    life.run(max_steps=1)
    with pytest.raises(KeyboardInterrupt):
        life.end("试验结束")
    saved = json.loads((life.data_dir / "life.json").read_text(encoding="utf-8"))
    assert saved["status"] == "dying" and "试验结束" in saved["dying_cause"]
    again = Life.resume("L31", cfg, client=Script(), clock=clock)
    assert again.run(max_steps=5) == "dead" and "被 Kris 结束" in again.meta["death"]["cause"]


REAL = {"provider": "openai", "model": "m", "base_url": "https://real.example/v1", "api_key_env": "KEY_REAL"}


def real_clock_life(tmp_path, life_id, client, brains, brain=""):
    """真实时钟的配置（时钟和大脑还是测试给的假货），用来试真的大脑才会走到的那些路。"""
    cfg = sim_cfg(tmp_path)
    cfg.clock.simulated = False
    cfg.brains, cfg.brain = brains, brain
    clock = FakeClock(SIM_START)
    client.clock = clock
    return cfg, clock, Life.birth(Genome(id="g1"), cfg, client=client, life_id=life_id, clock=clock, transport=PAGE)


def test_a_real_brain_that_vanished_from_config_is_never_replaced_by_the_mock_one(tmp_path):
    cfg, clock, life = real_clock_life(tmp_path, "L32", Script(["嗯。"]), {"real1": dict(REAL)}, "real1")
    life.run(max_steps=1)
    cfg.brains, cfg.brain = {}, ""                      # 把它正在用的大脑从配置里删了；默认的那个是模拟的
    with pytest.raises(ValueError) as err:
        Life.resume("L32", cfg, client=Script(), clock=clock)
    assert "real1" in str(err.value) and "模拟" in str(err.value)
    cfg.brains, cfg.brain = {"other": dict(REAL)}, "other"   # 改了名字：跟着配置走
    again = Life.resume("L32", cfg, client=Script(["嗯。"], clock=clock), clock=clock)
    again.run(max_steps=1)
    assert again.meta["brain"] == "other" and again.tick == 2
    assert [(e["from"], e["to"]) for e in events(again, "brain_swap")] == [("real1", "other")]


def test_swap_to_a_brain_whose_key_is_missing_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("KEY_R2", raising=False)
    client = Script(["嗯。"] * 3)
    cfg, clock, life = real_clock_life(tmp_path, "L33", client, {"real1": dict(REAL),
                                                                "real2": dict(REAL, api_key_env="KEY_R2")}, "real1")
    life.set_brain("real2")
    assert life.run(max_steps=2) == "paused" and life.tick == 2     # 没换成，但它照常活着
    failed = events(life, "brain_swap_failed")
    assert len(failed) == 1 and "KEY_R2" in failed[0]["why"] and life.meta["brain"] == "real1"
    assert life.mind.client is client


# --- 情绪、性格与热爱 ---

def test_panic_leaves_only_a_flash_even_for_a_message(tmp_path):
    life = born(tmp_path, Script(["嗯。", "嗯。"]), "L40")
    life.desk.tell("L40", "有件急事")
    life.inner.affect.arousal, life.inner.affect.valence = 0.95, -0.6
    life.run(max_steps=1)
    d = decisions(life)[0]
    assert d["depth"] == "flash" and d["params"]["max_tokens"] == 240 and d["params"]["thinking"] is False   # 最慌的时候：最短的长度
    assert d["mind"]["clarity"] < 0.35 and d["mind"]["stance"] == "怕" and d["slots"] == 4
    assert d["mind"]["heat"] == 1.0 and d["mind"]["tilt"] < 0 and d["mind"]["tempo"] == 0.5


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
        life = born(tmp_path / str(arousal), Script(["嗯。"]), f"L41{int(arousal * 100)}")
        life.inner.needs.update(novelty=0.9, competence=0.8, autonomy=0.7)
        life.inner.vitals.sleep_pressure = 0.7
        life.self_.open_concern("答应过自己要写完的那篇东西", "diary", 0.95, "carried", 0)   # 比哪个冲动都强
        life.inner.affect.arousal = arousal
        life.run(max_steps=1)
        return [c["src"] for c in decisions(life)[0]["stage"] if c["on"]]
    calm, hot = stage(0.3), stage(0.95)
    assert calm[0] == "concern"                                  # 平静时它排在最前面
    assert "concern" not in hot and hot == ["impulse"] * 4       # 心里一热，台上只剩最响的几个冲动


def test_thoughts_come_faster_when_wound_up(tmp_path):
    def gap(arousal):
        clock = FakeClock(SIM_START)
        client = Script(["写点东西。\n→ 做：diary 记一笔", "嗯。"], clock=clock)
        life = born(tmp_path / str(arousal), client, f"L42{int(arousal * 100)}", clock=clock)
        life.inner.affect.arousal = arousal
        life.run(max_steps=2)
        return client.times[1] - client.times[0]
    assert gap(0.3) == 60 and gap(0.95) == 30


def test_what_it_enjoys_shows_up_as_a_feeling_and_keeps_it_going(tmp_path):
    client = Script(["写点东西。\n→ 做：diary 记一笔"] * 3 + ["嗯。"])
    life = born(tmp_path, client, "L43")
    for i in range(3):
        life.gut.observe("diary", True, 0.0, 1.0, life.genome, i)
    life.inner.vitals.sleep_pressure = 0.85
    life.run(max_steps=2)
    d = decisions(life)
    assert d[0]["engage"]["how"] == "absorbed" and d[0]["engage"]["liking"] > 0.2 and d[0]["engage"]["absorbed"] > 0.5
    assert "写日记：这类事我做着带劲" in thoughts(client)[1].prompt
    rest = [i["strength"] for i in d[1]["impulses"] if i["need"] == "rest"]
    assert d[0]["impulses"][0] == {"need": "rest", "strength": 0.85} and rest and rest[0] < 0.6   # 感觉不到那么累
    assert d[1]["needs"]["rest"] >= 0.85                                                         # 身体的困照常在


def test_absorbed_or_not_the_body_still_gives_out(tmp_path):
    client = Script(["再写一点。\n→ 做：diary 记一笔"] * 400)
    life = born(tmp_path, client, "L46", sim_cfg(tmp_path, rent_usd_per_day=0.0))
    for i in range(3):
        life.gut.observe("diary", True, 0.0, 1.0, life.genome, i)
    life.inner.vitals.sleep_pressure = 0.97
    life.run(max_steps=400)
    assert events(life, "collapse") and decisions(life)[5]["engage"]["absorbed"] > 0.3   # 为带劲的事熬到昏睡过去


def test_fear_makes_a_sure_thing_feel_less_sure(tmp_path):
    def feeling(valence, arousal):
        client = Script(["嗯。"])
        life = born(tmp_path / f"{valence}", client, f"L47{int(valence * 10)}")
        for i in range(4):
            life.gut.observe("diary", True, 0.0, 0.0, life.genome, i)
        life.meta["last_kind"], life.meta["last_result"] = "diary", "我写下了。"
        life.inner.affect.valence, life.inner.affect.arousal = valence, arousal
        life.run(max_steps=1)
        return thoughts(client)[0].prompt
    assert "写日记：这类事我心里有数" in feeling(0.2, 0.3)
    assert "心里有数" not in feeling(-0.9, 0.7)


def test_sleep_clears_the_passing_feeling(tmp_path):
    client = Script(["困了。\n→ 歇：睡", "醒了。"], other={"consolidate": DAY_JSON})
    life = born(tmp_path, client, "L45")
    life.inner.vitals.sleep_pressure = 0.9
    life.inner.affect.word, life.inner.affect.felt, life.inner.affect.absorbed = "憋屈", 0.6, 0.7
    life.run(max_steps=2)
    assert life.inner.affect.word == "" and life.inner.affect.felt == 0.0 and life.inner.affect.absorbed == 0.0


# --- 独立审查后补的：这些接线和后果，原来删掉了测试也不会发现 ---

from adam.tools import Tool, ToolResult, ToolSpec  # noqa: E402


class Gig(Tool):
    """一个每次都做得成、每次都给钱的现成小活。"""
    spec = ToolSpec("gig", "接一个现成的小活", {})

    def __init__(self, usd=0.05):
        self.usd = usd

    def run(self, args, ctx):
        return ToolResult(True, "做完了，收到一点钱。", earned_usd=self.usd, activity="sandbox:business")


class Flop(Tool):
    """一个每次都做不成的活。"""
    spec = ToolSpec("gig", "接一个现成的小活", {})

    def run(self, args, ctx):
        return ToolResult(False, "客户没付钱。客户说：不行。", events=["failure"], activity="sandbox:business")


def with_gig(tmp_path, name, script, usd=0.05, broke=False, genome=None, **kw):
    cfg = sim_cfg(tmp_path / name, rent_usd_per_day=0.0)
    clock = FakeClock(SIM_START)
    client = Script(script, clock=clock, **kw)
    life = Life.birth(genome or Genome(id="g1"), cfg, client=client, life_id=name, clock=clock, transport=PAGE)
    life.toolbox._tools["gig"] = Gig(usd)
    if broke:
        life.wallet.runway_days = lambda: 2.0                  # 钱只够撑两天
    return life, client


def test_paid_drudgery_comes_to_grind_out_of_living(tmp_path):
    day = ["干活。\n→ 做：gig {}", "歇一下。\n→ 歇：等 60 分钟"] * 10
    life, client = with_gig(tmp_path, "L48", day, broke=True)
    life.run(max_steps=20)
    acts = [d for d in decisions(life) if d["act"] == "do"]
    assert all(d["result"]["ok"] and d["result"]["earned_usd"] > 0 for d in acts)      # 每一次都做成了、挣到了钱
    hows = [d["engage"]["how"] for d in acts]
    assert hows[0] == "" and hows[-1] == "grind" and acts[-1]["engage"]["liking"] < -0.15   # 做着做着，成了磨
    assert acts[-1]["strongest_need"] == "survival"           # 它是被钱逼着在干这个活（0.3.4 起，重复本身不再让它更闷）
    assert any("这类事做着没劲" in c.prompt for c in thoughts(client))
    assert life.inner.affect.absorbed < -0.1
    easy, _ = with_gig(tmp_path, "L48b", day)
    easy.run(max_steps=20)
    # 不缺钱时做同样的活：不算磨。（0.3.6 起带劲的线是 0.15：这份活本身没什么滋味，但回回挣到钱、心情到了 0.4 以上，
    # 0.3 × 心情就够到线——心情好的时候做什么都有点劲。体检有“投入地做不超过动作的三成”看着。）
    assert all(d["engage"]["how"] != "grind" for d in decisions(easy) if d["act"] == "do")
    assert easy.inner.affect.strain == 0 < life.inner.affect.strain
    assert easy.inner.needs["autonomy"] < life.inner.needs["autonomy"]


def test_doing_what_it_loves_while_broke_is_not_being_ground(tmp_path):
    life = born(tmp_path, Script(["写点东西。\n→ 做：diary 记一笔"]), "L49")
    life.wallet.runway_days = lambda: 2.0
    for i in range(4):
        life.gut.observe("diary", True, 0.0, -1.0, life.genome, i)        # 就算这类事它做着没劲
    life.run(max_steps=1)
    d = decisions(life)[0]
    assert d["needs"]["survival"] > 0.6 and d["engage"]["how"] == ""        # 写日记不是钱逼着它做的事


def test_a_reply_cut_off_in_its_action_line_does_nothing_and_is_noticed(tmp_path):
    class Cut(Script):
        def complete(self, req):
            res = super().complete(req)
            res.truncated = req.kind == "thought" and len(thoughts(self)) == 1
            return res
    hits = []

    def page(request):
        hits.append(str(request.url))
        return httpx.Response(200, text="页面")
    client = Cut(["得去查一下。\n→ 做：read_web https://example.com/search?q=", "嗯。"])
    life = Life.birth(Genome(id="g1"), sim_cfg(tmp_path), client=client, life_id="L50",
                      transport=httpx.MockTransport(page))
    life.run(max_steps=2)
    d = decisions(life)
    assert hits == [] and d[0]["act"] is None and d[0]["tool"] is None and d[0]["result"] is None
    assert d[0]["truncated"] and d[0]["fallback"] and events(life, "fallback")
    assert "得去查一下" in thoughts(client)[1].prompt and "没想完就断了" in thoughts(client)[1].prompt


def test_passion_can_be_switched_off_for_a_whole_life(tmp_path):
    def taste_line(gain):
        client = Script(["写点东西。\n→ 做：diary 记一笔", "嗯。"])
        g = Genome(id="g1", loop_gains={"passion": gain})
        life = Life.birth(g, sim_cfg(tmp_path / str(gain)), client=client, life_id=f"L51{int(gain)}", transport=PAGE)
        for i in range(3):
            life.gut.observe("diary", True, 0.0, 1.0, g, i)
        life.run(max_steps=2)
        return decisions(life)[0]["engage"]["how"], "带劲" in thoughts(client)[1].prompt
    assert taste_line(1.0) == ("absorbed", True) and taste_line(0.0) == ("", False)


def one_moment(tmp_path, name, genome=None, **inner):
    life = Life.birth(genome or Genome(id="g1"), sim_cfg(tmp_path / name), client=Script(["嗯。"]), life_id=name,
                      transport=PAGE)
    for k, v in inner.items():
        setattr(life.inner.affect, k, v)
    return life


def test_fear_narrows_the_stage_by_one(tmp_path):
    def slots_at(name, valence):
        life = one_moment(tmp_path, name, valence=valence, arousal=0.7)
        life.run(max_steps=1)
        return decisions(life)[0]["slots"]
    assert slots_at("L52a", 0.1) == 6 and slots_at("L52b", -0.6) == 5


def test_good_mood_widens_the_stage_and_lets_the_mind_wander(tmp_path):
    def stage(name, valence, breadth=0.5):
        life = one_moment(tmp_path, name, Genome(id="g1", loop_gains={"mood_breadth": breadth}), valence=valence)
        life.memory.add_episode("很久以前在河边看到的那只鸟", SIM_START - 3 * 86400, 0, intensity=0.8)
        life.inner.needs.update(novelty=0.9, competence=0.8, autonomy=0.7)      # 有三样东西在抢，本来轮不到走神
        life.run(max_steps=1)
        d = decisions(life)[0]
        return d["slots"], any(c["src"] == "wander" for c in d["stage"])
    assert stage("L53a", 0.1) == (7, False)
    assert stage("L53b", 0.6) == (8, True)
    assert stage("L53c", 0.6, breadth=0.0) == (7, False)                      # 基因里把“心情 → 视野”关掉


def test_anger_makes_wanting_its_own_way_louder(tmp_path):
    def autonomy(name, **inner):
        life = one_moment(tmp_path, name, **inner)
        life.inner.needs["autonomy"] = 0.5
        life.run(max_steps=1)
        return {i["need"]: i["strength"] for i in decisions(life)[0]["impulses"]}["autonomy"]
    assert autonomy("L54a") == 0.5 and autonomy("L54b", word="憋屈", felt=0.5) == 0.65


def test_long_strain_dulls_joy_and_a_good_thing_eases_it(tmp_path):
    def paid(name, strain):
        life, _ = with_gig(tmp_path, name, ["干活。\n→ 做：gig {}"], usd=3.0, broke=True)
        life.inner.affect.strain = strain
        life.run(max_steps=1)
        return decisions(life)[0]["appraisal"], life.inner.affect.strain
    fresh, _ = paid("L55a", 0.0)
    worn, left = paid("L55b", 1.0)
    assert fresh["word"] == "松了口气" and fresh["strength"] > 0.3
    assert worn["strength"] == pytest.approx(0.6 * fresh["strength"], abs=0.002)        # 紧张久了，高兴变淡
    assert left == pytest.approx(1.0 - 0.5 * 0.1 * worn["strength"], abs=0.002)        # 这件好事让紧张退了一点


def test_idle_thoughts_also_speed_up_and_slow_down(tmp_path):
    def gap(name, **inner):
        clock = FakeClock(SIM_START)
        client = Script(["嗯。", "嗯。"], clock=clock)
        life = born(tmp_path / name, client, name, clock=clock)
        for k, v in inner.items():
            setattr(life.inner.affect, k, v)
        life.run(max_steps=2)
        return client.times[1] - client.times[0]
    assert gap("L56a", arousal=0.95) == pytest.approx((5 + 25 * 0.05) * 60 * 0.5)       # 绷紧：快一倍
    assert gap("L56b", valence=-0.8, arousal=0.3) == pytest.approx((5 + 25 * 0.7) * 60 * 1.4)   # 蔫：慢


def test_relief_at_being_paid_is_not_liking_the_work(tmp_path):
    life, _ = with_gig(tmp_path, "L57", ["干活。\n→ 做：gig {}"], usd=3.0, broke=True)
    life.run(max_steps=1)
    d = decisions(life)[0]
    assert d["appraisal"]["strength"] > 0.3 and d["appraisal"]["taste"] < 0.15
    assert life.gut.table["gig"]["mood"] < 0.1          # 记进“带不带劲”的是这件事本身，不是拿到钱的那口气


def test_the_feeling_shown_and_the_wear_on_the_body_agree(tmp_path):
    # 台上说“这类事做着没劲”，身体那边就该算它在被磨；不能一个按这类事的名字算、一个按这一次的念头算
    life, client = with_gig(tmp_path, "L58", ["这回是为了我在乎的那个项目。\n→ 做：gig {}", "嗯。"], broke=True)
    life.self_.open_concern("我在乎的那个项目", "", 0.9, "carried", 0)
    for i in range(4):
        life.gut.observe("gig", True, 0.0, -0.5, life.genome, i)
    life.run(max_steps=2)
    d = decisions(life)[0]
    assert d["engage"]["how"] == "grind" and d["engage"]["engagement"] == d["engage"]["liking"]
    assert "这类事做着没劲" in thoughts(client)[1].prompt


# --- 个体特征 ---

def test_individual_traits_change_how_a_life_goes(tmp_path):
    def live(name, **traits):
        life = Life.birth(Genome(id=name, traits=traits, world_seed=7), sim_cfg(tmp_path / name),
                          client=Script(["等一等。\n→ 歇：等 600 分钟", "嗯。"]), life_id=name, transport=PAGE)
        life.wallet.runway_days = lambda: 10.0
        life.run(max_steps=2)
        return decisions(life)[1], life
    tired, _ = live("weak", stamina=0.0)
    lively, _ = live("strong", stamina=1.0)
    assert tired["needs"]["rest"] > lively["needs"]["rest"] + 0.2            # 同样醒了十小时
    calm, _ = live("calm", security=0.0)
    worried, life = live("worried", security=1.0)
    assert calm["needs"]["survival"] == 0.0 < worried["needs"]["survival"]   # 同样还能撑十天
    assert life.world.seed == 7                                              # 这个个体自己的世界
    again = Life.resume("worried", sim_cfg(tmp_path / "worried"), client=Script(["嗯。"]))
    assert again.world.seed == 7 and again.genome.world_seed == 7


def test_the_freedom_loving_suffer_more_from_working_for_money(tmp_path):
    day = ["干活。\n→ 做：gig {}", "歇一下。\n→ 歇：等 60 分钟"] * 10

    def pushed(name, independence):
        life, _ = with_gig(tmp_path, name, day, broke=True, genome=Genome(id=name, traits={"independence": independence}))
        life.run(max_steps=20)
        acts = [d for d in decisions(life) if d["act"] == "do"]
        return acts[-1]["engage"]["liking"], life.inner.needs["autonomy"]
    easy_liking, easy_gap = pushed("L60", 0.0)
    hard_liking, hard_gap = pushed("L61", 1.0)
    assert hard_liking < easy_liking - 0.05        # 同样的活、同样挣到了钱：更看重自由的那个更觉得没劲
    assert hard_gap > easy_gap + 0.05              # “想按自己的意思来”也憋得更厉害


def test_money_means_more_to_the_one_who_worries_sooner(tmp_path):
    def paid(name, security):
        life, _ = with_gig(tmp_path, name, ["干活。\n→ 做：gig {}", "嗯。"], usd=1.0,
                           genome=Genome(id=name, traits={"security": security}))
        life.wallet.runway_days = lambda: 8.0                  # 两个个体都还能撑八天
        life.run(max_steps=1)
        return decisions(life)[0]["appraisal"]
    worried, calm = paid("L62", 1.0), paid("L63", 0.0)
    assert worried["strength"] > calm["strength"] + 0.02       # 同一笔钱，对已经开始慌的那个分量更重
    assert worried["word"] == "松了口气" != calm["word"]        # 一个是缓了一口气，另一个只是挣到了钱


# --- 加速的沙盒：真的大脑 + 模拟时钟，每条命花的真钱有上限 ---

class Paid(Script):
    """每次调用都要花真钱的大脑。"""

    def __init__(self, *a, usd=0.02, **kw):
        super().__init__(*a, **kw)
        self.usd = usd

    def complete(self, req):
        res = super().complete(req)
        res.cost_usd = self.usd
        return res


class PaidFlaky(Flaky):
    def complete(self, req):
        res = super().complete(req)
        res.cost_usd = 0.02
        return res


def fast_cfg(tmp_path, cap=5.0, gap=0.0):
    cfg = sim_cfg(tmp_path, rent_usd_per_day=0.0)
    cfg.llm = LLMConfig(provider="openai", model="m", base_url="https://real.example/v1", api_key_env="KEY_FAST")
    cfg.wallet.life_cap_usd = cap
    cfg.clock.min_real_gap_seconds = gap
    return cfg


def test_fast_needs_a_sandbox_born_life_and_a_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("KEY_FAST", "k")
    cfg = fast_cfg(tmp_path, cap=5.0, gap=1.0)
    life = Life.birth(Genome(id="g1"), cfg, life_id="F1", transport=PAGE)        # 沙盒 + 上限：可以
    assert life.mind.gap_s == 1.0 and life.wallet_cfg.monthly_cap_usd == float("inf")
    assert life.wallet_cfg.life_cap_usd == 5.0
    cfg.wallet.life_cap_usd = 0.0                                                # 没有上限：不行（每月上限这时不起作用）
    with pytest.raises(ValueError) as err:
        Life.birth(Genome(id="g1"), cfg, life_id="F2", transport=PAGE)
    assert "life_cap_usd" in str(err.value) and not (tmp_path / "data" / "lives" / "F2").exists()
    cfg.wallet.life_cap_usd = 5.0
    cfg.world.mode = "real"                                                      # 不是沙盒：不行
    with pytest.raises(ValueError) as err:
        Life.birth(Genome(id="g1"), cfg, life_id="F2", transport=PAGE)
    assert "沙盒" in str(err.value) and "改成 sandbox" not in str(err.value)
    assert not (tmp_path / "data" / "lives" / "F2").exists()
    mock = Life.birth(Genome(id="g1"), sim_cfg(tmp_path / "mock"), life_id="F3", transport=PAGE)
    assert mock.mind.gap_s == 0.0                                                # 模拟大脑不用等，也不用上限
    with pytest.raises(ValueError):                                              # 测试里塞进去的大脑也不例外
        born(tmp_path / "inj", Script(["嗯。"]), "F2b", cfg=fast_cfg(tmp_path / "inj", cap=0.0))


def test_clock_world_and_cap_are_fixed_at_birth_not_by_later_config(tmp_path, monkeypatch):
    monkeypatch.setenv("KEY_FAST", "k")
    monkeypatch.setenv("KEY_REAL", "k")
    # 一条在真实世界、按真实时间出生的命：之后把配置改成“沙盒 + 模拟时钟”，它也不会被加速，也不会用上沙盒的房租
    cfg = Config()
    cfg.paths.data_dir, cfg.paths.logs_dir = str(tmp_path / "data"), str(tmp_path / "logs")
    cfg.llm = LLMConfig(provider="openai", model="m", base_url="https://real.example/v1", api_key_env="KEY_REAL")
    clock = FakeClock(SIM_START)
    Life.birth(Genome(id="g1"), cfg, client=Script(["嗯。"]), life_id="R1", clock=clock, transport=PAGE).run(max_steps=1)
    cfg.clock.simulated, cfg.world.mode, cfg.wallet.life_cap_usd = True, "sandbox", 5.0
    again = Life.resume("R1", cfg, client=Script(["嗯。"]), transport=PAGE)
    assert type(again.clock).__name__ == "RealClock" and again.world is None and again.mind.gap_s == 0.0
    assert again.wallet_cfg.monthly_cap_usd == 30.0 and again.wallet_cfg.rent_usd_per_day == 0.10
    assert again.toolbox.get("sandbox") is None
    again = Life.resume("R1", cfg, client=Script(["嗯。"] * 3), clock=clock, transport=PAGE)   # 测试里不真的等
    again.run(max_steps=1)
    ignored = events(again, "config_ignored")
    assert len(ignored) == 1 and ignored[0]["clock"] == "real" and ignored[0]["world"] == "real"
    assert ignored[0]["rent"] == ignored[0]["config"]["rent"] == 0.10            # 房租没有不一样：沙盒那个数和它无关
    again.run(max_steps=1)
    assert len(events(again, "config_ignored")) == 1                             # 只记一次
    # 一条加速出生的沙盒命：之后用平常的配置（真实时钟、没写上限）去看它、接着跑它，它还是它自己那一套
    fast = fast_cfg(tmp_path / "f", cap=2.0)
    life = born(tmp_path / "f", Paid(["嗯。"] * 3), "F10", cfg=fast)
    life.run(max_steps=2)
    t = json.loads((life.data_dir / "life.json").read_text(encoding="utf-8"))["sim_time"]   # 它自己的时间走到了哪
    assert t > SIM_START
    plain = Config()
    plain.paths.data_dir, plain.paths.logs_dir = fast.paths.data_dir, fast.paths.logs_dir
    plain.llm = fast.llm
    same = Life.resume("F10", plain, client=Paid(["嗯。"] * 3), transport=PAGE)
    assert type(same.clock).__name__ == "FakeClock" and same.clock.now() == t and same.world is not None
    assert same.wallet_cfg.life_cap_usd == 2.0 and same.wallet_cfg.monthly_cap_usd == float("inf")
    same.end("看完了")
    assert json.loads((tmp_path / "f" / "data" / "lives" / "F10" / "life.json").read_text(encoding="utf-8"))["sim_time"] == t
    # 上限可以之后提高（cohort run --cap），不会因为配置里没写而消失
    fast2 = fast_cfg(tmp_path / "g", cap=1.0)
    born(tmp_path / "g", Paid(["嗯。"]), "F11", cfg=fast2).run(max_steps=1)
    fast2.wallet.life_cap_usd = 3.0
    raised = Life.resume("F11", fast2, client=Paid(["嗯。"]))
    assert raised.wallet_cfg.life_cap_usd == 3.0
    raised.run(max_steps=1)                                                      # 它在新的上限下活过，这个数就记下了
    fast2.wallet.life_cap_usd = 0.0
    assert Life.resume("F11", fast2, client=Paid(["嗯。"])).wallet_cfg.life_cap_usd == 3.0


def test_a_life_from_before_these_records_follows_the_config_as_before(tmp_path):
    cfg = sim_cfg(tmp_path)
    life = born(tmp_path, Script(["嗯。"] * 2), "L70", cfg=cfg)
    life.run(max_steps=1)
    meta = json.loads((life.data_dir / "life.json").read_text(encoding="utf-8"))
    assert meta.pop("own") == {"simulated": True, "life_cap_usd": 0.0, "desk": "", "offline": False, "rent_usd_per_day": 0.6,
                               "body": NEW_BODY}
    (life.data_dir / "life.json").write_text(json.dumps(meta), encoding="utf-8")     # 0.3.0 存下来的样子
    old = Life.resume("L70", cfg, client=Script(["嗯。"]))
    assert type(old.clock).__name__ == "FakeClock" and old.world is not None and old.run(max_steps=1) == "paused"


def test_swapping_to_a_real_brain_under_the_fast_clock(tmp_path, monkeypatch):
    monkeypatch.setenv("KEY_REAL", "k")
    cfg = sim_cfg(tmp_path)
    cfg.brains = {"real1": dict(REAL)}
    nocap = born(tmp_path / "n", Script(["嗯。"] * 3), "F6n", cfg=cfg)
    nocap.set_brain("real1")
    nocap.run(max_steps=1)                               # 没有每条命的上限：换不过去
    failed = events(nocap, "brain_swap_failed")
    assert failed and "life_cap_usd" in failed[0]["why"] and nocap.meta["brain"] == "default"
    cfg.wallet.life_cap_usd = 5.0
    life = born(tmp_path, Script(["嗯。"] * 3), "F6", cfg=cfg)
    life.run(max_steps=1)
    life.set_brain("real1")
    life._check_brain()                                  # 只看换没换成：真的大脑在测试里连不上，不让它去想
    assert events(life, "brain_swap") and life.meta["brain"] == "real1" and life.mind.gap_s == 1.0
    cfg.world.mode = "real"                              # 不是沙盒：换不过去，留在原来的大脑上
    other = born(tmp_path / "x", Script(["嗯。"] * 3), "F7", cfg=cfg)
    other.set_brain("real1")
    other.run(max_steps=1)
    failed = events(other, "brain_swap_failed")
    assert failed and "沙盒" in failed[0]["why"] and other.meta["brain"] == "default"


def test_reaching_the_cap_ends_the_life_with_its_reports(tmp_path, notes):
    cfg = fast_cfg(tmp_path, cap=0.05)
    client = Paid(["嗯。"] * 50, other={"life_review": {"review": "就到这里。", "ending": "到这里了", "regrets": []},
                                         "letter": {"letter": "信"}})
    life = born(tmp_path, client, "F4", cfg=cfg, notifier=notes)
    assert life.run(max_steps=50) == "dead"
    assert life.meta["death"]["cause"] == CAP_CAUSE and len(thoughts(client)) == 3    # 0.02 × 3 ≥ 0.05
    assert 0.05 <= life.wallet.spent_brain <= 0.06 + 0.02 * 3 + 1e-9                  # 只多出临终那三次
    out = tmp_path / "logs" / "lives" / "F4"
    assert (out / "走马灯.md").exists() and (out / "给下一代的信.md").exists()
    assert "实验额度用完" in (out / "尸检.md").read_text(encoding="utf-8")
    cap = events(life, "life_cap")
    assert cap and cap[0]["spent"] == pytest.approx(0.06) and cap[0]["cap"] == 0.05
    assert any("额度" in title + body for title, body, _ in notes.sent)
    assert Life.resume("F4", cfg, client=Paid(["嗯。"])).run(max_steps=5) == "dead"   # 不会又活过来


def test_cap_ends_the_life_once_even_if_the_brain_dies_with_it(tmp_path):
    from adam.llm import LLMUnavailable
    cfg = fast_cfg(tmp_path, cap=0.05)
    gone = LLMUnavailable("503")
    client = PaidFlaky(["嗯。"] * 50, fail={"life_review": gone, "letter": gone, "autopsy": gone}, times=99)
    life = born(tmp_path, client, "F5", cfg=cfg)
    assert life.run(max_steps=50) == "dead" and life.meta["death"]["cause"] == CAP_CAUSE
    assert events(life, "dying_incomplete") and (tmp_path / "logs" / "lives" / "F5" / "尸检.md").exists()
    spent = life.wallet.spent_brain
    again = Life.resume("F5", cfg, client=Paid(["嗯。"] * 5))
    assert again.run(max_steps=5) == "dead" and again.wallet.spent_brain == spent     # 没有再花一分钱


def test_cap_reached_in_its_sleep_still_ends_it(tmp_path):
    cfg = fast_cfg(tmp_path, cap=0.05)
    client = Paid(["嗯。", "嗯。", "困了。\n→ 歇：睡"], other={"consolidate": dict(DAY_JSON)})
    life = born(tmp_path, client, "F8", cfg=cfg, clock=FakeClock(SIM_START + 13 * 3600))   # 晚上十点：一觉睡到天亮
    assert life.run(max_steps=10) == "dead" and life.meta["death"]["cause"] == CAP_CAUSE
    assert [c.kind for c in client.calls].count("consolidate") == 0            # 额度已经用完：这一晚没有再整理


def test_no_cap_no_end(tmp_path):
    client = Paid(["嗯。"] * 10)
    life = born(tmp_path, client, "F9", cfg=sim_cfg(tmp_path, rent_usd_per_day=0.0))   # 模拟大脑的配置，没设上限
    assert life.run(max_steps=10) == "paused" and len(thoughts(client)) == 10 and not events(life, "life_cap")


def test_the_last_words_failing_for_any_reason_still_lets_it_die_once(tmp_path):
    cfg = fast_cfg(tmp_path, cap=0.05)
    client = PaidFlaky(["嗯。"] * 50, fail={"letter": ValueError("大脑回了一段看不懂的东西")}, times=99)
    life = born(tmp_path, client, "F12", cfg=cfg)
    assert life.run(max_steps=50) == "dead" and life.status == "dead"
    assert events(life, "dying_incomplete") and (tmp_path / "logs" / "lives" / "F12" / "走马灯.md").exists()
    spent = life.wallet.spent_brain
    again = Life.resume("F12", cfg, client=Paid(["嗯。"] * 5))
    assert again.run(max_steps=5) == "dead" and again.wallet.spent_brain == spent     # 不会每次重试都再付一遍


def test_the_fast_flag_changes_nothing_it_lives_through(tmp_path):
    def live(name, simulated):
        cfg = sim_cfg(tmp_path / name)
        cfg.clock.simulated = simulated
        life = Life.birth(load_genome(GEN1), cfg, client=MockClient(4), life_id=name, clock=FakeClock(SIM_START),
                          transport=PAGE)
        life.run(max_steps=80)
        keep = ("thought", "act", "tool", "args", "depth", "needs", "affect", "mind", "balance_after")
        return [{k: d.get(k) for k in keep} for d in decisions(life)]
    fast, slow = live("fast", True), live("slow", False)
    assert len(fast) == 80 and fast == slow            # 同一份基因、同一个世界、同一个大脑：加速不加速，经历逐条一样


# --- 身体认得它的写法；没动成时它下一刻知道 ---

def test_the_capability_name_alone_moves_the_body(tmp_path):
    client = Script(['看一眼。\n\n→ sandbox {"op":"look"}', "嗯。"])
    life = born(tmp_path, client, "M1")
    life.run(max_steps=2)
    d = decisions(life)
    assert (d[0]["act"], d[0]["tool"], d[0]["fallback"], d[0]["missed"]) == ("do", "sandbox", False, "")
    assert d[0]["result"]["activity"] == "sandbox:look" and "我刚才做的那件事的结果" in thoughts(client)[1].prompt
    assert not events(life, "fallback")


def test_missed_is_said_once_and_not_after_collapsing_into_a_full_sleep(tmp_path):
    client = Script(["先看看市场。\n\n→ sandbox 看看", "→ sandbox：op=look", "嗯。", "嗯。"])
    life = born(tmp_path, client, "M2")
    life.run(max_steps=3)
    p = [c.prompt for c in thoughts(client)]
    assert "我刚才想动，但没动成" in p[1] and "什么都没发生" in p[1] and "我写的是：→ sandbox 看看" in p[1]
    assert "刚才我在想：先看看市场。" in p[1] and p[1].count("→ sandbox 看看") == 1               # 那行箭头只出现在“没动成”那句里
    assert "我写的是：→ sandbox：op=look" in p[2] and "刚才我在想" not in p[2]                    # 只有一行箭头的念头：没有空的“刚才我在想：”
    d = decisions(life)
    assert d[0]["missed"] and d[0]["fallback"] and d[0]["act"] is None and d[2]["missed"] == ""
    assert len(events(life, "fallback")) == 2
    assert not any("→" in e["text"] for e in life.memory.episodes())                              # 记忆里也不带那行
    life.run(max_steps=1)
    assert "没动成" not in thoughts(client)[3].prompt                                             # 只说一次
    # 没动成之后还没来得及再想，身体就撑不住昏睡了一整觉：醒来不带着昨天那句
    night = Script(["→ sandbox 看看", "嗯。"], other={"consolidate": dict(DAY_JSON)})
    life = born(tmp_path / "n", night, "M3", clock=FakeClock(SIM_START + 13 * 3600))
    life.run(max_steps=1)
    assert "没动成" in life.meta["last_missed"]
    life.inner.vitals.sleep_pressure, life.inner.vitals.overtime_h = 1.0, 9.0
    life.run(max_steps=2)
    assert events(life, "collapse") and len(thoughts(night)) == 2
    assert "昏睡" in thoughts(night)[1].prompt and "没动成" not in thoughts(night)[1].prompt
    assert life.meta["last_missed"] == ""


def test_missing_is_not_a_failure(tmp_path):
    """没动成不算一次失败：需要和情感只按时间走，和安安静静想了一下一样。"""
    quiet = born(tmp_path / "q", Script(["嗯。", "嗯。"]), "M4")
    quiet.run(max_steps=2)
    missed = born(tmp_path / "m", Script(["→ sandbox 看看", "嗯。"]), "M5")
    missed.run(max_steps=2)
    assert decisions(missed)[1]["needs"] == decisions(quiet)[1]["needs"]
    assert decisions(missed)[1]["affect"] == decisions(quiet)[1]["affect"]
    assert missed.meta["gut"] == quiet.meta["gut"]


def test_a_second_arrow_line_is_reported_as_not_done(tmp_path):
    client = Script(['交掉。\n→ sandbox {"op":"look"}\n→ diary：今天看了一眼市场。', "嗯。"])
    life = born(tmp_path, client, "M7")
    life.run(max_steps=2)
    d = decisions(life)[0]
    assert d["act"] == "do" and d["tool"] == "sandbox" and d["extra"] and "只动一下" in d["missed"]
    p = thoughts(client)[1].prompt
    assert "我刚才做的那件事的结果" in p and "后面这一行没有做：→ diary：今天看了一眼市场。" in p
    assert not (life.data_dir / "diary.md").exists() or "今天看了一眼市场" not in (life.data_dir / "diary.md").read_text(encoding="utf-8")


def test_a_life_saved_before_this_resumes(tmp_path):
    cfg = sim_cfg(tmp_path)
    life = born(tmp_path, Script(["嗯。"]), "M6", cfg=cfg)
    life.run(max_steps=1)
    meta = json.loads((life.data_dir / "life.json").read_text(encoding="utf-8"))
    meta.pop("last_missed", None)
    (life.data_dir / "life.json").write_text(json.dumps(meta), encoding="utf-8")       # 0.3.1 存下来的样子
    client = Script(["嗯。"])
    again = Life.resume("M6", cfg, client=client)
    assert again.run(max_steps=1) == "paused" and "没动成" not in thoughts(client)[0].prompt


def test_the_autopsy_counts_moves_that_did_not_happen(tmp_path):
    client = Script(["→ sandbox 看看", '看。\n→ sandbox {"op":"look"}\n→ diary：记一笔。', "→ sandbox：op=look", "   ", "嗯。"])
    life = born(tmp_path, client, "M8")
    life.run(max_steps=5)
    life.end("试验结束")
    autopsy = (tmp_path / "logs" / "lives" / "M8" / "尸检.md").read_text(encoding="utf-8")
    assert "写法不认 2 次，话被掐断 0 次" in autopsy and "模型输出坏掉" not in autopsy       # 多写的那一行、一片空白都不算


# --- 独立审查之后补的 ---

class DownAt(Script):
    """第 at 次想的时候大脑出不来（那一次不算数），之后恢复。"""

    def __init__(self, *a, at=2, **kw):
        super().__init__(*a, **kw)
        self.at, self.n = at, 0

    def complete(self, req):
        if req.kind == "thought":
            self.n += 1
            if self.n == self.at:
                from adam.llm import LLMUnavailable
                raise LLMUnavailable("503")
        return super().complete(req)


def test_the_missed_sentence_survives_a_brain_outage_and_a_nap(tmp_path):
    client = DownAt(["→ sandbox 看看", "嗯。", "嗯。"], at=2)
    life = born(tmp_path, client, "M9")
    assert life.run(max_steps=1) == "paused" and life.meta["last_missed"]
    assert life.run(max_steps=1) == "paused" and events(life, "llm_unavailable")      # 大脑出不来：这一刻没想成
    life.run(max_steps=1)
    assert "我写的是：→ sandbox 看看" in thoughts(client)[1].prompt                    # 恢复以后，那句话还在
    life.run(max_steps=1)
    assert "没动成" not in thoughts(client)[2].prompt
    # 小睡醒来还是要知道（只有睡了整觉才不提）
    nap_brain = Script(["→ sandbox 看看", "嗯。"])
    nap = born(tmp_path / "nap", nap_brain, "M10")
    nap.run(max_steps=1)
    nap.meta["sleep"] = {"hours": 0.5, "full": False, "forced": False, "dream": None}
    nap.meta["asleep_until"] = nap.clock.now() + 1800
    nap.run(max_steps=1)
    p = thoughts(nap_brain)[1].prompt
    assert "眯了一会儿" in p and "我写的是：→ sandbox 看看" in p


def test_the_log_keeps_the_line_it_wrote(tmp_path):
    long_line = "→ sandbox op=do id=hold-9 content=" + "很长的正文" * 80
    client = Script([long_line, '看。\n→ sandbox {"op":"look"}\n→ diary：记一笔。', "嗯。"])
    life = born(tmp_path, client, "M11")
    life.run(max_steps=3)
    d = decisions(life)
    assert d[0]["missed_line"] == long_line and d[0]["thought"] == "" and d[0]["intent"].startswith("→ sandbox op=do")
    assert d[1]["missed_line"] == "→ diary：记一笔。" and d[1]["intent"] != "→ diary：记一笔。" and d[2]["missed_line"] == ""
    p = thoughts(client)[1].prompt
    assert "我写的是：→ sandbox op=do" in p and "……" in p and long_line not in p         # 给它看的截短了，而且标了出来
    assert life.meta["last_missed"] == "" and "last_missed" in json.loads(
        (born(tmp_path / "fresh", Script([]), "M12").data_dir / "life.json").read_text(encoding="utf-8"))


def test_a_cut_off_arrow_only_thought_leaves_no_empty_echo(tmp_path):
    class Cut(Script):
        def complete(self, req):
            res = super().complete(req)
            res.truncated = req.kind == "thought" and len(thoughts(self)) == 1
            return res
    client = Cut(['→ sandbox {"op": "do", "id": "hold-208", "content": "别在跑步机上', "嗯。"])
    life = born(tmp_path, client, "M13")
    life.run(max_steps=2)
    p = thoughts(client)[1].prompt
    assert "刚才我在想" not in p and "没想完就断了" not in p                             # 没有空的“刚才我在想：……”
    assert "那一行没写完就断了" in p and "我写的是：→ sandbox" in p
    words = Cut(["话说到一半，然后", "嗯。"])
    life = born(tmp_path / "w", words, "M14")
    life.run(max_steps=2)
    assert "刚才我在想：话说到一半，然后……（没想完就断了：一刻最多写得出大约 530 个字）" in thoughts(words)[1].prompt


# --- c2 之后 ---

def test_the_op_word_moves_the_body_and_a_miss_shows_the_way(tmp_path):
    client = Script(["看看。\n→ sandbox look", "→ project note 研究课题：骨架", "嗯。"])
    life = born(tmp_path, client, "M20")
    life.run(max_steps=3)
    d = decisions(life)
    assert d[0]["act"] == "do" and d[0]["tool"] == "sandbox" and d[0]["result"]["ok"] and d[0]["missed"] == ""
    assert d[1]["act"] is None and d[1]["missed"]
    p = thoughts(client)[2].prompt
    assert '身体认得的写法是：→ 做：project {"op": "note", "name": "…", "note": "…"}，花括号前后不带别的字。' in p
    assert p.index("我写的是：→ project note") < p.index("身体认得的写法是")


def test_the_autopsy_counts_thoughts_cut_off_before_the_action(tmp_path):
    class Cut(Script):
        def complete(self, req):
            res = super().complete(req)
            res.truncated = req.kind == "thought" and len(thoughts(self)) in (1, 2)
            return res
    client = Cut(["话说到一半，然后", '→ sandbox {"op": "do", "id": "hold-1", "content": "写到一半', "嗯。"])
    life = born(tmp_path, client, "M21")
    life.run(max_steps=3)
    life.end("试验结束")
    autopsy = (tmp_path / "logs" / "lives" / "M21" / "尸检.md").read_text(encoding="utf-8")
    assert "写法不认 0 次，话被掐断 2 次" in autopsy          # 断在“→”之前、断在“→”那一行里，都是长度的事


def test_the_brain_is_told_its_rent(tmp_path):
    client = Script(["嗯。", "嗯。"])
    life = born(tmp_path, client, "M22")                       # 沙盒：每天 $0.60
    life.run(max_steps=2)
    assert all("房租：每天 $0.60，" in r.system for r in thoughts(client))
    life.end("试验结束")                                       # 临终回顾时的处境也是同一个
    last = [c for c in client.calls if c.kind != "thought"]
    assert last and all("房租：每天 $0.60，" in c.system for c in last if "我的处境" in c.system)
    assert any("我的处境" in c.system for c in last)
    other = Script(["嗯。"])
    dear = Life.birth(Genome(id="g1"), sim_cfg(tmp_path / "r", rent_usd_per_day=0.5), client=other, life_id="M23")
    dear.run(max_steps=1)
    assert "房租：每天 $0.50，" in thoughts(other)[0].system


# --- 0.3.4：没感觉的事不动缺口（c3：胜任和自主一生没响过，求新一直顶着） ---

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
    stale = [x for x in d if x["novelty"] <= 0.5]
    assert len(stale) >= 25 and all(x["appraisal"]["taste"] < 0.04 for x in stale)   # 闷着也一样：这一眼在心里的分量是最低的
    assert life.gut.liking("sandbox:look") < LIKE                                # 也不会变成“带劲”的事


def test_a_success_fills_the_gap_only_when_it_is_felt(tmp_path):
    life, _ = with_gig(tmp_path, "N2", ["干活。\n→ 做：gig"], usd=0.5)
    life.inner.needs["competence"] = 0.6
    life.run(max_steps=1)
    d = decisions(life)[0]
    assert d["appraisal"]["strength"] >= 0.12 and d["needs"]["competence"] < 0.4   # 一笔不小的钱：有感觉，算做成了
    quiet, _ = with_gig(tmp_path, "N3", ["干活。\n→ 做：gig"] * 2, usd=0.0001)
    quiet.inner.needs.update(competence=0.3, novelty=0.5)                                   # 有点闷：头一回会觉得新鲜
    quiet.run(max_steps=2)
    first, second = decisions(quiet)
    assert first["appraisal"]["word"] == "新鲜" and first["needs"]["competence"] >= 0.3     # 头一回的新鲜，不算做成了什么
    assert second["appraisal"]["strength"] < 0.12 and second["needs"]["competence"] >= 0.3  # 顺手的小事：不算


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


def test_wanting_to_see_and_not_getting_to_still_touches_boredom(tmp_path):
    gone = httpx.MockTransport(lambda r: httpx.Response(404, text="没有", headers={"content-type": "text/html"}))
    read = '读点东西。\n→ 做：read_web {"url": "https://a.example/x"}'
    life = Life.birth(Genome(id="g1"), sim_cfg(tmp_path), client=Script([read] * 2), life_id="N9", transport=gone)
    life.inner.needs["novelty"] = 0.9
    life.run(max_steps=2)
    d = decisions(life)[1]                                                     # 第二回：连“打不开”这句话都不新了
    assert not d["result"]["ok"] and d["novelty"] <= 0.5 and d["appraisal"]["taste"] > 0.06   # 没成的照旧算：那是想看没看成


def test_more_of_the_same_kind_eases_boredom_less(tmp_path):
    texts = {"/1": "蜜蜂在春天分工采蜜，没有谁指挥。", "/2": "火山喷发的时候，岩浆一路流向海边。", "/3": "古代的商人沿着丝路贩卖瓷器和茶叶。"}
    pages = httpx.MockTransport(lambda r: httpx.Response(200, text=f"<p>{texts[r.url.path]}</p>",
                                                         headers={"content-type": "text/html"}))
    script = [f'再读一页。\n→ 做：read_web {{"url": "https://a.example/{i}"}}' for i in (1, 2, 3)]
    life = Life.birth(Genome(id="g1"), sim_cfg(tmp_path), client=Script(script), life_id="N10", transport=pages)
    eased = []
    for _ in range(3):
        life.inner.needs["novelty"] = 0.9
        life.run(max_steps=1)
        d = decisions(life)[-1]
        assert d["appraisal"]["word"] == "新鲜" and d["novelty"] > 0.6
        eased.append((0.9 - d["needs"]["novelty"]) / (0.5 * d["novelty"]))
    assert eased == pytest.approx([1.0, 0.9, 0.8], abs=0.01)                    # 同一类事在最近十件里占得越多，越不解闷


def test_reading_on_through_a_long_page_from_one_moment_to_the_next(tmp_path):
    """c3-a 递的第一张申请：“把读到的地方记下来，下次从断点接着读，而不是每次从头开始。”"""
    book = "".join(f"第{i}句讲的是另一件事。" for i in range(1, 2001))
    t = httpx.MockTransport(lambda r: httpx.Response(200, content=book.encode("utf-8"),
                                                     headers={"content-type": "text/plain; charset=utf-8"}))
    read = '接着读。\n→ 做：read_web {"url": "https://a.com/book.txt"}'
    client = Script([read, read, read, "嗯。"])
    life = Life.birth(Genome(id="g1"), sim_cfg(tmp_path), client=client, life_id="N11", transport=t)
    life.run(max_steps=4)
    p = [c.prompt for c in thoughts(client)]
    assert book[:60] in p[1] and "再打开这个网址，会接着往下读。）" in p[1]          # 整句尾注都到了下一刻
    assert "（接着上次读到的地方，从第 6001 个字起。）" in p[2] and book[6000:6060] in p[2]
    assert "（接着上次读到的地方，从第 12001 个字起。）" in p[3] and book[12000:12060] in p[3]


# --- 0.3.4：走马灯没写出来，就再写一次 ---

class LostForWords(Script):
    """临终回顾时想了很久，正文没写出来（c3-d：推理 12,198 字，走马灯是空的）。"""

    def __init__(self, *a, first="", second="", **kw):
        super().__init__(*a, **kw)
        self.first, self.second = first, second

    def complete(self, req):
        if req.kind == "life_review":
            self.calls.append(req)
            n = sum(1 for c in self.calls if c.kind == "life_review")
            return LLMResult(self.first if n == 1 else self.second, 10, 10, 0.0, "想了很久……" if req.thinking else "")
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
    assert asked[0].prompt == asked[1].prompt and asked[0].system == asked[1].system
    assert events(life, "life_review_retry") == [e for e in events(life) if e["kind"] == "life_review_retry"] != []
    assert events(life, "life_review_retry")[0]["reasoning_chars"] == len("想了很久……")
    page = (tmp_path / "logs" / "lives" / "N6" / "走马灯.md").read_text(encoding="utf-8")
    assert "我读了半本书。" in page and "不甘" in page and events(life, "death")[0]["ending"] == "不甘"
    never = LostForWords(["嗯。"], second="")                       # 第二次还是没写出来：不再问，照常走完
    gone = born(tmp_path / "x", never, "N7")
    gone.run(max_steps=1)
    gone.end("试验结束")
    assert len([c for c in never.calls if c.kind == "life_review"]) == 2 and gone.status == "dead"
    assert "（它没能完成回顾）" in (tmp_path / "x" / "logs" / "lives" / "N7" / "走马灯.md").read_text(encoding="utf-8")
    half = LostForWords(["嗯。"], first='{"review": "  ", "ending": "恐慌"}', second=good)   # 回了个对象，回顾那一栏是空的：也算没写出来
    part = born(tmp_path / "z", half, "N13")
    part.run(max_steps=1)
    part.end("试验结束")
    assert len([c for c in half.calls if c.kind == "life_review"]) == 2
    assert "我读了半本书。" in (tmp_path / "z" / "logs" / "lives" / "N13" / "走马灯.md").read_text(encoding="utf-8")
    fine = Script(["嗯。"], other={"life_review": json.loads(good)})   # 头一次就写出来了：不多问
    ok = born(tmp_path / "y", fine, "N12")
    ok.run(max_steps=1)
    ok.end("试验结束")
    assert len([c for c in fine.calls if c.kind == "life_review"]) == 1 and not events(ok, "life_review_retry")


def test_a_second_try_that_says_nothing_does_not_erase_the_first(tmp_path):
    """头一次回顾写了高兴的事、后悔、结局，只是“回顾”那一栏空着；再写一次又没写出来：头一次的留着。"""
    first = json.dumps({"review": "", "joys": ["读到了第三章"], "unwilling": [],
                        "regrets": {"没做后悔": ["该早点换读法", "该多写几篇"]}, "ending": "不甘"}, ensure_ascii=False)
    for i, second in enumerate(("", "嗯。", '{"review": " "}', '{"review": "", "ending": "平静"}')):
        client = LostForWords(["嗯。"], first=first, second=second)
        life = born(tmp_path / str(i), client, f"N2{i}")
        life.run(max_steps=1)
        life.end("试验结束")
        assert len([c for c in client.calls if c.kind == "life_review"]) == 2
        logs = tmp_path / str(i) / "logs" / "lives" / f"N2{i}"
        page = (logs / "走马灯.md").read_text(encoding="utf-8")
        assert "读到了第三章" in page and "该早点换读法" in page, second
        assert events(life, "death")[0]["ending"] == "不甘", second
        assert "太保守" in (logs / "下一代基因草稿.yaml").read_text(encoding="utf-8"), second     # 后悔进了下一代的草稿
    better = json.dumps({"review": "我读了半本书。", "joys": [], "unwilling": [], "regrets": {}, "ending": "平静"},
                        ensure_ascii=False)
    client = LostForWords(["嗯。"], first=first, second=better)             # 第二次写出来了：用第二次的
    life = born(tmp_path / "w", client, "N29")
    life.run(max_steps=1)
    life.end("试验结束")
    page = (tmp_path / "w" / "logs" / "lives" / "N29" / "走马灯.md").read_text(encoding="utf-8")
    assert "我读了半本书。" in page and "读到了第三章" not in page and events(life, "death")[0]["ending"] == "平静"
    client = LostForWords(["嗯。"], first="", second='{"review": "", "ending": "平静"}')   # 头一次什么也没留下：第二次有多少算多少
    life = born(tmp_path / "v", client, "N28")
    life.run(max_steps=1)
    life.end("试验结束")
    assert events(life, "death")[0]["ending"] == "平静"


# --- 0.3.4：让钱真的会紧；房租在出生时定下 ---

def test_rent_is_fixed_at_birth(tmp_path):
    """房租写在它的处境里（“每天 $0.60”）；一条命活着的时候，配置里改房租对它不起作用。"""
    cfg = sim_cfg(tmp_path)
    client = Script(["嗯。"] * 4)
    life = born(tmp_path, client, "N8", cfg=cfg)
    life.run(max_steps=1)
    assert life.meta["own"]["rent_usd_per_day"] == 0.60 and life.wallet.balance == pytest.approx(8.0, abs=0.01)
    cfg.world.sandbox_rent_usd_per_day = 5.0
    again = Life.resume("N8", cfg, client=client, clock=life.clock, transport=PAGE)
    again.run(max_steps=2)
    assert again.wallet_cfg.rent_usd_per_day == 0.60 and all("房租：每天 $0.60，" in r.system for r in thoughts(client))
    ignored = events(again, "config_ignored")
    assert len(ignored) == 1 and ignored[0]["rent"] == 0.60 and ignored[0]["config"]["rent"] == 5.0
    again.run(max_steps=1)
    assert len(events(again, "config_ignored")) == 1                 # 同一种不一样只记一次
    meta = json.loads((again.data_dir / "life.json").read_text(encoding="utf-8"))
    del meta["own"]["rent_usd_per_day"]                              # 0.3.3 存下来的样子：没有这项记录，照配置
    meta.pop("config_ignored", None)
    (again.data_dir / "life.json").write_text(json.dumps(meta), encoding="utf-8")
    old = Life.resume("N8", cfg, client=Script(["嗯。"]), clock=life.clock, transport=PAGE)
    old.run(max_steps=1)
    assert old.wallet_cfg.rent_usd_per_day == 5.0 and len(events(old, "config_ignored")) == 1


def test_a_life_born_in_the_real_world_keeps_its_own_rent_too(tmp_path):
    cfg = sim_cfg(tmp_path)
    cfg.world.mode = "real"
    life = Life.birth(Genome(id="g1"), cfg, client=Script(["嗯。"] * 3), life_id="N14", transport=PAGE)
    life.run(max_steps=1)
    assert life.meta["own"]["rent_usd_per_day"] == 0.10
    cfg.wallet.rent_usd_per_day, cfg.world.sandbox_rent_usd_per_day = 0.5, 9.0
    again = Life.resume("N14", cfg, client=Script(["嗯。"]), clock=life.clock, transport=PAGE)
    again.run(max_steps=1)
    assert again.wallet_cfg.rent_usd_per_day == 0.10
    assert [(e["rent"], e["config"]["rent"]) for e in events(again, "config_ignored")] == [(0.10, 0.5)]


def test_a_paid_job_with_new_words_in_it_does_not_ease_boredom_unless_it_is_bored(tmp_path):
    class Chatty(Gig):
        n = 0

        def run(self, args, ctx):
            Chatty.n += 1
            said = ("蜜蜂在春天分工采蜜。", "火山喷发时岩浆流向海边。", "古代商人沿着丝路贩卖瓷器。", "潮水每天涨落两回。")[Chatty.n % 4]
            return ToolResult(True, f"客户付了钱。客户说：{said}", earned_usd=self.usd, activity="sandbox:business")

    def one(name, novelty):
        life, _ = with_gig(tmp_path, name, ["干活。\n→ 做：gig"], usd=0.03, broke=True)
        life.toolbox._tools["gig"] = Chatty(0.03)
        life.inner.needs["novelty"] = novelty
        life.run(max_steps=1)
        return decisions(life)[0]
    calm, bored = one("N15", 0.0), one("N16", 0.9)
    assert calm["needs"]["survival"] > 0.6 and calm["novelty"] > 0.6          # 钱很紧，结果也没见过
    assert calm["appraisal"]["word"] != "新鲜" and calm["needs"]["novelty"] < 0.05
    assert bored["appraisal"]["word"] == "新鲜" and bored["needs"]["novelty"] < 0.6


def test_its_own_work_eases_autonomy_only_when_it_has_been_cooped_up(tmp_path):
    """0.3.5：憋着的时候写一篇自己的日记，痛快，自主的缺口降下来；不憋着的时候写，不动。都不算做成了什么。"""
    write = '想按自己的意思写一段。\n→ 做：diary {"text": "今天这一段是给自己写的。"}'
    cooped = born(tmp_path / "a", Script([write]), "F1")
    cooped.inner.needs.update(autonomy=0.7, competence=0.4)
    cooped.run(max_steps=1)
    d = decisions(cooped)[0]
    assert d["appraisal"]["word"] == "痛快" and d["needs"]["autonomy"] < 0.45 and d["needs"]["competence"] >= 0.4
    easy = born(tmp_path / "b", Script([write]), "F2")
    easy.inner.needs.update(autonomy=0.2)
    easy.run(max_steps=1)
    e = decisions(easy)[0]
    assert e["appraisal"]["word"] == "" and e["needs"]["autonomy"] >= 0.2


def test_getting_paid_gives_footing_only_when_it_has_felt_unproven(tmp_path):
    """0.3.5：想做成一件像样的事（胜任的缺口大）的时候做成一单有人付钱的活，有了底气，胜任降下来。
    它不是自己起意的事：自主憋得再厉害，也不“痛快”、不解自主。"""
    life, _ = with_gig(tmp_path, "S1", ["干活。\n→ 做：gig"], usd=0.0001)
    life.inner.needs.update(competence=0.7, autonomy=0.7)
    life.run(max_steps=1)
    d = decisions(life)[0]
    assert d["appraisal"]["word"] == "底气" and 0.38 < d["needs"]["competence"] < 0.42 and d["needs"]["autonomy"] >= 0.7
    calm, _ = with_gig(tmp_path, "S2", ["干活。\n→ 做：gig"], usd=0.0001)
    calm.inner.needs.update(competence=0.2, autonomy=0.7)
    calm.run(max_steps=1)
    c = decisions(calm)[0]
    assert c["appraisal"]["word"] == "" and c["needs"]["competence"] >= 0.2 and c["needs"]["autonomy"] >= 0.7


def test_what_the_body_could_not_even_attempt_is_not_a_failed_attempt(tmp_path):
    """项目的名字对不上、不是网址的“网址”：身体根本没法去做，这一下没有发生——和“活不在了”一样是事实，不是一次没做成。
    审查用真的框架代码回放：心事不顶着以后，有感觉的事里将近一半是这类岔子（平常都成的事忽然“没成”，很意外），
    每次给胜任加一笔，还开一件了结不了的心事。"""
    steps = ['记一笔。\n→ 做：project {"op": "note", "name": "没有这个项目", "note": "记一笔"}',
             '读一下。\n→ 做：read_web {"url": "read-0"}', "想想别的。"]
    client = Script(steps)
    life = born(tmp_path, client, "V1")
    life.inner.needs.update(competence=0.3)
    life.run(max_steps=2)
    assert life.meta["last_kind"] == "" and life.meta["last_void"] == "read_web"
    life.run(max_steps=1)
    d = decisions(life)
    assert [(x["result"]["ok"], x["result"]["void"]) for x in d[:2]] == [(False, True)] * 2
    assert not events(life, "concern_open") and life.self_.concerns == []
    assert life.gut.known("project") == 0 and life.gut.known("read_web") == 0
    assert all(x["appraisal"]["strength"] == 0.0 and x["appraisal"]["word"] == "" for x in d[:2])
    assert d[1]["needs"]["competence"] < 0.31 and life.inner.affect.word == ""
    seen = thoughts(client)
    assert "没有正在做的「没有这个项目」" in seen[1].prompt and "小市场里的编号" in seen[2].prompt
    assert "没做成" not in seen[2].system and "落空" not in seen[2].prompt


def test_a_lesson_about_reaching_for_what_is_gone_still_comes_back(tmp_path):
    """c4-a、c4-b 的记忆里各有一条归在“不在了的活”名下的教训（“已经在市场里做过的活再做一遍是白费钱”）。
    扑空不再算“刚做的那类事”以后，这条教训照样要在下一刻回到心上；预感不跟着回来。"""
    gone = '再交一次。\n→ 做：sandbox {"op": "do", "id": "job-0-9", "content": "交一份"}'
    client = Script([gone, "想想别的。"])
    life = born(tmp_path, client, "V2")
    for _ in range(2):
        life.memory.bump_knowledge("已经在市场里做过的活再做一遍是白费钱", "sandbox:none", "lesson", 0)
    life.run(max_steps=2)
    after = thoughts(client)[1].prompt
    assert "我知道：已经在市场里做过的活再做一遍是白费钱" in after and "落空" not in after and "心里没底" not in after


def test_lying_down_when_not_sleepy_does_not_put_it_to_sleep(tmp_path):
    """0.3.6：不困睡不着。身体只说事实；这不是一件事没做成——不评价，不动预感，不成心事。"""
    client = Script(["躺一会儿，把时间睡过去。\n→ 歇：睡", "还醒着。"])
    life = born(tmp_path, client, "L60", cfg=sim_cfg(tmp_path))
    start = life.clock.now()
    life.run(max_steps=2)
    assert [e["kind"] for e in events(life) if e["kind"] in ("sleep", "nap", "wake", "sleepless")] == ["sleepless"]
    assert life.meta.get("asleep_until") is None and life.clock.now() - start < 3600      # 没有睡过去
    nxt = thoughts(client)[1].prompt
    assert prompts.SLEEPLESS in nxt and prompts.SLEEPLESS == "我躺下了，可是不困，睡不着。"
    assert "我刚才做的那件事的结果" not in nxt                    # 不算一件事的结果：不因此打开“认真想”那一档
    assert life.gut.to_dict() == {} and life.self_.concerns == []
    first = decisions(life)[0]
    assert first["act"] == "sleep"
    assert prompts.SLEEPLESS in life.self_.today                 # 留在“今天到现在”里：这一天它都知道
    assert "不困的时候躺下也睡不着" in thoughts(client)[0].system                         # 它生来就知道这件事


def test_a_sleepy_body_sleeps_and_wakes_when_rested(tmp_path):
    client = Script(["困了。\n→ 歇：睡", "醒了。"], other={"consolidate": DAY_JSON})
    life = born(tmp_path, client, "L61", cfg=sim_cfg(tmp_path), clock=FakeClock(local(19)))
    life.inner.vitals.sleep_pressure = 0.6
    life.run(max_steps=2)
    wake = events(life, "wake")
    # 晚上七点睡下、困意 0.6：把困意睡干净是 0.6 × 11 = 6.6 小时，凌晨一点多就醒——原来是一律睡到早上六点（11 小时）
    assert len(wake) == 1 and wake[0]["hours"] == pytest.approx(6.6, abs=0.2)
    assert events(life, "sleepless") == []


def test_a_body_that_can_no_longer_stay_up_still_sleeps(tmp_path):
    client = Script(["撑着。\n→ 歇：等 60 分钟"] * 3 + ["……"])
    life = born(tmp_path, client, "L62", cfg=sim_cfg(tmp_path))
    life.inner.vitals.sleep_pressure, life.inner.vitals.overtime_h = 1.0, 3.5
    life.run(max_steps=4)
    col = events(life, "collapse")
    assert len(col) == 1 and col[0]["hours"] == pytest.approx(1.0 * life.body.sleep_hours_to_clear, abs=0.2)
    assert life.inner.vitals.overtime_h == 0


def test_the_body_is_fixed_at_birth(tmp_path):
    life = born(tmp_path, Script(["想想。"]), "L63", cfg=sim_cfg(tmp_path))
    assert life.meta["own"]["body"] == NEW_BODY
    life.run(max_steps=1)
    later = sim_cfg(tmp_path, old_body=True)                     # 配置后来改回了老的身体：对它不起作用
    again = Life.resume("L63", later, client=Script(["接着想。"]), clock=life.clock, transport=PAGE)
    assert {k: getattr(again.cfg.body, k) for k in NEW_BODY} == NEW_BODY


def test_a_life_born_before_0_3_6_keeps_the_body_it_was_born_with(tmp_path):
    """c5 还活着。0.3.6 以前存下来的命没有“身体”这份记录：钟点是那时的 16 / 8，睡眠照旧规则，处境里讲睡觉的那句
    也是那时的——哪怕配置已经改成了新的身体（审查查出来的：原来钟点跟着配置变成 22 / 11，那句话对旧身体是假的）。"""
    old = born(tmp_path, Script(["想想。"]), "L64", cfg=sim_cfg(tmp_path, old_body=True))
    old.run(max_steps=1)
    del old.meta["own"]["body"]                                  # 0.3.5 存下来的样子
    old.save()
    client = Script(["眯一会儿。\n→ 歇：睡", "醒了。"], other={"consolidate": DAY_JSON})
    kept = Life.resume("L64", sim_cfg(tmp_path), client=client, clock=old.clock, transport=PAGE)   # 配置已经是 22 / 11
    assert {k: getattr(kept.cfg.body, k) for k in OLD_BODY} == OLD_BODY
    assert kept.meta["own"]["body"] == OLD_BODY                  # 第一次接着跑就记下来，以后不再看配置
    kept.run(max_steps=2)
    assert events(kept, "sleepless") == [] and len(events(kept, "wake")) == 1     # 不困也睡得着，和以前一样
    system = thoughts(client)[0].system
    assert "不困的时候躺下也睡不着" not in system and "什么时候睡由我定，什么时候醒由身体定。" in system


def test_what_it_is_told_about_sleep_matches_its_own_body(tmp_path):
    """切除检验用的身体（两条规则关掉）也一样：身体说的要和它做的对得上。"""
    cfg = sim_cfg(tmp_path)
    cfg.body.can_sleep_at, cfg.body.wake_when_rested = 0.0, False
    client = Script(["想想。"])
    born(tmp_path, client, "L65", cfg=cfg).run(max_steps=1)
    assert "什么时候睡由我定，什么时候醒由身体定。" in thoughts(client)[0].system
    half = sim_cfg(tmp_path / "h")
    half.body.wake_when_rested = False
    c2 = Script(["想想。"])
    born(tmp_path / "h", c2, "L66", cfg=half).run(max_steps=1)
    assert "不困的时候躺下也睡不着；什么时候醒由身体定。" in thoughts(c2)[0].system


class CutFirst(Script):
    """第一个念头写到长度上限被掐断的大脑；tokens 是它报的输出 token 数（None = 照剧本大脑原来的 10）。"""

    def __init__(self, *a, tokens=None, **kw):
        super().__init__(*a, **kw)
        self.tokens = tokens

    def complete(self, req):
        res = super().complete(req)
        if req.kind == "thought":
            res.truncated = len(thoughts(self)) == 1
            if self.tokens is not None:
                res.output_tokens = self.tokens
        return res


def test_a_cut_off_thought_is_followed_by_the_fact_and_a_normal_length(tmp_path):
    """0.3.6：身体说出这一刻能写多长；被掐断的下一刻不给一闪而过的长度。"""
    client = CutFirst(["想了很长很长的一段，还没写到要做什么", "嗯。"])
    life = born(tmp_path, client, "M20")
    life.run(max_steps=2)
    first, second = thoughts(client)[:2]
    assert (first.max_tokens, second.max_tokens) == (400, 600)               # 没事发呆是一闪而过；掐断以后是平常的长度
    assert "这一刻我写得出的话比平常少：大约 530 个字。" in first.prompt     # 能写的比平常少：事先就知道
    assert "（没想完就断了：一刻最多写得出大约 530 个字）" in second.prompt and "比平常少" not in second.prompt
    assert decisions(life)[1]["depth"] == "normal" and life.meta["last_cut"] is False
    arrow = CutFirst(['交。\n→ sandbox {"op": "do", "id": "hold-208", "content": "别在跑步机上', "嗯。"])
    born(tmp_path / "a", arrow, "M21").run(max_steps=2)
    assert "那一行没写完就断了，什么都没发生。一刻最多写得出大约 530 个字。" in thoughts(arrow)[1].prompt


def test_each_life_measures_its_own_tokens_per_character(tmp_path):
    """不依赖某一家模型：每个字多少 token 由这条命自己量。大脑不报 token 数、话被掐断、认真想的那一刻都不拿来量。"""
    talk = "这句话正好十个字整。" * 10                                       # 100 个字
    assert len(talk) == 100
    wordy = CutFirst([talk, talk, "嗯。"], tokens=200)                       # 200 token / 100 字；被掐断的那一刻量得最准，也算
    life = born(tmp_path, wordy, "M22")
    assert "tokens_per_char" not in life.meta
    life.run(max_steps=2)
    assert life.meta["tokens_per_char"] == pytest.approx(0.9 * (0.9 * 0.67 + 0.1 * 2.0) + 0.1 * 2.0, abs=1e-3)
    silent = Script([talk, talk])                                             # 剧本大脑报 10 个 token：不够 50，不量
    quiet = born(tmp_path / "q", silent, "M23")
    quiet.run(max_steps=2)
    assert "tokens_per_char" not in quiet.meta
    zero = CutFirst([talk, talk], tokens=0)
    born(tmp_path / "z", zero, "M24").run(max_steps=2)                        # 不报数：不出错


def test_an_old_listing_is_not_remembered_word_for_word(tmp_path):
    """0.3.6：看市场只在记忆和“今天到现在”里留一句概括；完整的清单只在下一刻的“结果”里。"""
    client = Script(['看看有什么活。\n→ 做：sandbox {"op": "look"}', "嗯，看到了。", "再想想。"])
    life = born(tmp_path, client, "M30")
    life.run(max_steps=3)
    assert "[research-" in thoughts(client)[1].prompt                         # 下一刻：完整的清单
    assert "[research-" not in thoughts(client)[2].prompt and "[research-" not in thoughts(client)[2].system
    assert any(x.startswith("去小市场看看：清单上有") for x in life.self_.today) and not any("[" in x for x in life.self_.today)
    seen = [r["text"] for r in life.memory.conn.execute("select text from episodes where kind='sandbox:look'").fetchall()]
    assert len(seen) == 1 and "清单上有" in seen[0] and "[research-" not in seen[0] and "$" not in seen[0]
    assert "看看有什么活。" in seen[0]                                        # 它自己当时想的照样记着


def test_what_has_no_gist_is_remembered_as_before(tmp_path):
    client = Script(["记一笔。\n→ 做：diary 今天写了点东西", "嗯。"])
    life = born(tmp_path, client, "M31")
    life.run(max_steps=2)
    assert life.self_.today[-1] == "写日记：我写下了。"
    row = life.memory.conn.execute("select text from episodes where kind='diary'").fetchone()
    assert row["text"].endswith("我去做了「写日记」：我写下了。")


def test_the_hunch_can_be_cut_out(tmp_path):
    """0.3.6：c5 里 70–83% 的时刻排第一的是预感，94–99% 是同一句“这类事我心里有数”。它有没有把行为带过去，
    用切除检验看：基因里 loop_gains.hunch 设成 0，预感不上台；默认不变。带不带劲那一句归 passion 管，不受影响。"""
    day = ["干活。\n→ 做：gig {}"] * 6
    life, client = with_gig(tmp_path, "M40", day)
    life.run(max_steps=6)
    assert any("这类事我心里有数" in c.prompt for c in thoughts(client))
    cut, quiet = with_gig(tmp_path, "M41", day, genome=Genome(id="g1", loop_gains={"hunch": 0.0}))
    cut.run(max_steps=6)
    assert not any("心里有数" in c.prompt for c in thoughts(quiet))
    assert cut.gut.known("gig") > 1.5 and Genome(id="g").gain("hunch") == 1.0     # 账照样记着，只是不上台


def test_lying_awake_changes_nothing_inside(tmp_path):
    """躺下没睡着不是一件事没做成：那一下不动情感，也不动需要（审查：原来只查了预感和心事）。"""
    life = born(tmp_path, Script(["躺一会儿。\n→ 歇：睡"]), "M50")
    life.inner.affect.arousal, life.inner.needs["autonomy"] = 0.45, 0.3
    life.run(max_steps=1)
    d = decisions(life)[0]
    assert events(life, "sleepless")
    assert round(life.inner.affect.arousal, 3) == d["affect"]["arousal"] and round(life.inner.affect.valence, 3) == d["affect"]["valence"]
    assert {k: round(v, 3) for k, v in life.inner.needs.items()} == d["needs"]


def test_a_tired_moment_says_how_little_it_can_write(tmp_path):
    """困的时候（不是一闪而过）一个念头能写的也变短：事先说（审查：原来只有 prompts.moment 的单元测试守着）。"""
    client = Script(["今天真长。"])
    life = born(tmp_path, client, "M51", clock=FakeClock(local(21)))
    life.inner.vitals.sleep_pressure = 0.9
    life.run(max_steps=1)
    d, req = decisions(life)[0], thoughts(client)[0]
    assert d["depth"] == "normal" and req.max_tokens < 540
    from adam.mind import chars_for
    assert f"这一刻我写得出的话比平常少：大约 {chars_for(req.max_tokens, 0.67)} 个字。" in req.prompt


def test_a_deep_thought_is_not_used_to_measure_tokens_per_character(tmp_path):
    """认真想的那一刻（开着思考的大脑会把思考的 token 也算进输出）不拿来量每个字多少 token。"""
    talk = "这句话正好十个字整。" * 10
    client = CutFirst([talk], tokens=900)
    life = born(tmp_path, client, "M52")
    life.inner.affect.arousal = 0.75
    life.run(max_steps=1)
    assert decisions(life)[0]["depth"] == "deep" and "tokens_per_char" not in life.meta


def test_it_sorts_the_day_once_a_day(tmp_path):
    """睡够了就醒以后，一夜会睡成两觉（审查的真回路试算：精力低的个体整觉每天 1.8 次）。离上一次整理不到半天的那一觉，
    身体照样睡，但不再整理：整理的钱只花一次，“昨天”也不会变成两觉之间醒着的那两个钟头；这段时间里的事留到下一次一起整理。"""
    clock = FakeClock(local(21))
    client = Script(["困了。\n→ 歇：睡", "醒了。", "还是困。\n→ 歇：睡", "又醒了。", "困了。\n→ 歇：睡", "醒了。"],
                    other={"consolidate": DAY_JSON})
    life = born(tmp_path, client, "M53", clock=clock)
    tidied = lambda: [c for c in client.calls if c.kind == "consolidate"]   # noqa: E731
    life.memory.add_episode("白天做了件事", clock.now(), 0, intensity=0.5)
    life.inner.vitals.sleep_pressure = 0.5
    start = clock.now()
    life.run(max_steps=2)                                    # 晚上九点睡下：5.5 小时，整理
    first = events(life, "sleep")[0]
    assert len(tidied()) == 1 and first["consolidated"] is True
    assert events(life, "wake")[0]["at"] == pytest.approx(start + 5.5 * 3600, abs=300)   # 醒来的钟点记在日志里（它的时钟）
    assert life.self_.today[0].startswith("（昨天）")
    yesterday = life.self_.today[0]
    life.memory.add_episode("半夜醒着的时候想通了一件事", clock.now(), 2, intensity=0.5)
    life.inner.vitals.sleep_pressure, life.inner.affect.arousal = 0.4, 0.7
    life.run(max_steps=2)                                    # 凌晨又睡下，四个多钟头——离上一次整理才五个多钟头
    second = events(life, "sleep")[1]
    assert len(tidied()) == 1 and second["consolidated"] is False and second["skipped"] == "recent"
    assert second["hours"] == pytest.approx(4.5, abs=0.3) and events(life, "nap") == []
    assert f"我睡了大约 {round(second['hours'])} 小时，刚醒。" in thoughts(client)[3].prompt
    assert life.self_.today[0] == yesterday                  # 昨天还是昨天
    before, after = (d["affect"]["arousal"] for d in decisions(life)[2:4])
    assert after < before - 0.05                             # 睡了一觉，绷着的劲缓了一些（和小睡一样）
    clock.advance(10 * 3600)
    life.inner.vitals.sleep_pressure = 0.8
    life.run(max_steps=2)                                    # 到了下午：离上一次整理过了半天，照常整理，半夜的事也在里面
    assert len(tidied()) == 2 and "半夜醒着的时候想通了一件事" in tidied()[-1].prompt
    assert events(life, "sleep")[2]["consolidated"] is True


def test_the_old_body_sorts_after_every_long_sleep_as_before(tmp_path):
    clock = FakeClock(local(21))
    client = Script(["困了。\n→ 歇：睡", "醒了。", "还是困。\n→ 歇：睡", "又醒了。"], other={"consolidate": DAY_JSON})
    life = born(tmp_path, client, "M54", cfg=sim_cfg(tmp_path, old_body=True), clock=clock)
    for pressure in (0.5, 0.9):
        life.memory.add_episode("做了件事", clock.now(), life.tick, intensity=0.5)
        life.inner.vitals.sleep_pressure = pressure
        life.run(max_steps=2)
    assert [e["consolidated"] for e in events(life, "sleep")] == [True, True]

