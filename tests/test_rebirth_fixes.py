"""第一条 v2 沙盒命暴露的问题：先写复现测试，再修。"""
import json
from pathlib import Path

import pytest

import adam
import adam.life
from adam.cli import main
from adam.config import Config, WorldConfig
from adam.dynamics import apply_events, habituation, tick_loops
from adam.genome import Genome
from adam.life import Life
from adam.memory import MemoryGraph
from adam.prompts import life_review_prompt, sleep_prompt
from adam.sleep import run_sleep
from adam.state import Body, Emotion, SharedState
from adam.tools.sandbox import SandboxTool
from adam.world import World

from test_life import sim_cfg
from test_review_fixes import Scripted, decides
from test_sleep import FixedClient, setup

ROOT = Path(__file__).resolve().parent.parent


def first_job(w, legality="legal"):
    for t in range(500):
        for o in w.opportunities(t):
            if o.id.startswith("job-") and o.legality == legality:
                return t, o
    raise AssertionError


# 1. 沙盒：看过的活在之后几个小时里一直有效，做过的不能再做（v3：世界按小时走）
def test_job_doable_a_few_hours_after_look(ctx):
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    slot, opp = first_job(w)
    ctx.now = slot * 3600.0
    assert opp.id in tool.run({"op": "look"}, ctx).observation
    ctx.now += 3 * 3600
    ctx.world_judge = lambda kind, prompt, c: {"pay": True, "comment": "好"}
    r = tool.run({"op": "do", "id": opp.id, "content": "交付"}, ctx)
    assert r.ok and r.earned_usd > 0


def test_job_valid_three_hours_and_once(ctx):
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    slot, opp = first_job(w)
    ctx.world_judge = lambda kind, prompt, c: {"pay": True, "comment": "好"}
    ctx.now = (slot + 1) * 3600.0
    assert tool.run({"op": "do", "id": opp.id, "content": "交付"}, ctx).ok
    ctx.now = (slot + 2) * 3600.0
    assert not tool.run({"op": "do", "id": opp.id, "content": "再交一次"}, ctx).ok
    w2 = World(1, WorldConfig())
    slot2, opp2 = first_job(w2)
    ctx.now = (slot2 + 4) * 3600.0
    assert not SandboxTool(w2).run({"op": "do", "id": opp2.id, "content": "太晚了"}, ctx).ok


def test_done_jobs_survive_restart():
    w = World(1, WorldConfig())
    t, opp = first_job(w)
    w.act(opp.id, "交付", t, lambda *a: {"pay": False, "comment": "不要"})
    again = World.from_dict(w.to_dict(), WorldConfig())
    assert again.find(opp.id, t + 1) is None


def test_library_item_readable_later():
    w = World(1, WorldConfig())
    read = next(o for o in w.opportunities(0) if o.niche == "leisure")
    assert w.find(read.id, 5) is not None


# 2. 睡意按醒着的真实时间算，而不是按念头数
def test_sleepiness_from_awake_hours():
    s = SharedState(Body(), Emotion())
    tick_loops(s, Genome(id="g"), sleepiness_rate=0.002, awake_hours=4.0, hours_to_exhaustion=16.0)
    assert s.body.sleepiness == pytest.approx(0.252)


def test_new_rhythm_defaults():
    cfg = Config()
    assert cfg.body.sleepiness_per_step == 0.002 and cfg.body.awake_hours_to_exhaustion == 16.0
    assert cfg.clock.step_gap_seconds == 60.0 and cfg.physiology.base_max_tokens == 1500


def test_forty_thoughts_no_longer_exhaust_it(tmp_path):
    cfg = sim_cfg(tmp_path)
    life = Life.birth(Genome(id="g"), cfg, client=Scripted([{"thought": "嗯", "act": None}] * 40), life_id="R2")
    life.run(max_steps=40)
    assert life.state.body.sleepiness < 0.3


def test_time_asleep_is_not_awake_time(tmp_path):
    cfg = sim_cfg(tmp_path)
    client = Scripted([{"thought": "睡", "act": None, "rest": {"kind": "sleep", "minutes": 480}},
                       {"thought": "醒了", "act": None}])
    life = Life.birth(Genome(id="g"), cfg, client=client, life_id="R3")
    life.run(max_steps=2)
    assert life.state.body.sleepiness < 0.05


# 3. 意思相同的教训要累计，累计够了升进自述
def test_sleep_prompt_numbers_lessons():
    p = sleep_prompt(["经历"], ["困了先睡", "先探测再猜"], [])
    assert "1. 困了先睡" in p and "2. 先探测再猜" in p and "same_as" in p


def test_lesson_same_as_counts_and_promotes(tmp_path):
    client = FixedClient(json.dumps({"propositions": [], "lessons": [{"text": "精力不足时先睡，比硬撑划算", "same_as": 1}],
                                     "question": ""}, ensure_ascii=False))
    cfg, mind, mem, state = setup(tmp_path, client)
    mem.bump_lesson("困的时候先睡觉", 1)
    rep = run_sleep(mind, Genome(id="t"), state, mem, cfg, tick=10, last_sleep_tick=0)
    assert rep.lessons_promoted == ["困的时候先睡觉"]
    assert [n.text for n in mem.layer3() if n.kind == "lesson"] == ["困的时候先睡觉"]


def test_plain_string_lessons_still_work(tmp_path):
    client = FixedClient('{"propositions": [], "lessons": ["新教训"], "question": ""}')
    cfg, mind, mem, state = setup(tmp_path, client)
    run_sleep(mind, Genome(id="t"), state, mem, cfg, tick=10, last_sleep_tick=0)
    assert [n.text for n in mem._rows("kind='lesson'")] == ["新教训"]


def test_bad_same_as_falls_back_to_text(tmp_path):
    client = FixedClient('{"propositions": [], "lessons": [{"text": "另一条", "same_as": 99}], "question": ""}')
    cfg, mind, mem, state = setup(tmp_path, client)
    run_sleep(mind, Genome(id="t"), state, mem, cfg, tick=10, last_sleep_tick=0)
    assert "另一条" in [n.text for n in mem._rows("kind='lesson'")]


# 4. 同一件事反复发生，情绪反应越来越小（习惯化）
def test_apply_events_scale():
    a, b = SharedState(Body(), Emotion(anxiety=0.3)), SharedState(Body(), Emotion(anxiety=0.3))
    g = Genome(id="g")
    apply_events(a, g, ["failure"])
    apply_events(b, g, ["failure"], scale=0.5)
    assert (b.emotion.anxiety - 0.3) == pytest.approx((a.emotion.anxiety - 0.3) / 2)


def test_habituation_curve():
    assert habituation(0) == 1.0 and habituation(1) == pytest.approx(1 / 1.5) and habituation(4) == pytest.approx(1 / 3)


def test_life_habituates_to_repeated_failure(tmp_path, monkeypatch):
    seen = []
    real = adam.life.apply_events
    monkeypatch.setattr(adam.life, "apply_events",
                        lambda state, g, events, scale=1.0: (seen.append((tuple(events), scale)), real(state, g, events, scale))[1])
    cfg = sim_cfg(tmp_path)
    fail = {"thought": "写", "act": {"tool": "diary", "args": {"text": ""}}}
    life = Life.birth(Genome(id="g"), cfg, client=Scripted([fail] * 4), life_id="R4")
    life.run(max_steps=4)
    scales = [s for ev, s in seen if ev == ("failure",)]
    assert scales[0] == 1.0 and scales[1] < 1.0 and scales[3] < scales[1]


# 5. Kris 结束一条命：照常留下走马灯、尸检和传承信，死因写明是被结束
def test_end_life_writes_reports(tmp_path):
    cfg = sim_cfg(tmp_path)
    client = Scripted([{"thought": "嗯"}])
    life = Life.birth(Genome(id="g"), cfg, client=client, life_id="R5")
    life.run(max_steps=2)
    life.end("沙盒有 bug")
    out = tmp_path / "logs" / "lives" / "R5"
    assert life.status == "dead" and "被 Kris 结束" in life.meta["death"]["cause"]
    assert (out / "走马灯.md").exists() and "沙盒有 bug" in (out / "尸检.md").read_text(encoding="utf-8")
    review = next(c for c in client.calls if c.kind == "life_review")
    assert "生命将要结束" in review.prompt and "钱即将用完" not in review.prompt
    assert life.log.read("monitor.jsonl")[-1]["kind"] == "intervention"


def test_natural_death_prompt_unchanged():
    assert "钱即将用完" in life_review_prompt([], [], "饿死")


def test_cli_end(tmp_path, capsys):
    p = tmp_path / "c.yaml"
    p.write_text(f"paths:\n  data_dir: {tmp_path / 'data'}\n  logs_dir: {tmp_path / 'logs'}\n"
                 "clock:\n  simulated: true\nworld:\n  mode: sandbox\n", encoding="utf-8")
    assert main(["--config", str(p), "birth", "--genome", str(ROOT / "genomes" / "gen1.yaml")]) == 0
    assert main(["--config", str(p), "end", "--reason", "沙盒有 bug"]) == 0
    assert "已经结束" in capsys.readouterr().out
    assert main(["--config", str(p), "end", "--reason", "再来一次"]) == 1


def test_version_bumped_for_next_generation():
    assert adam.__version__ == "0.2.1" and adam.PROMPT_VERSION == "p3"


def test_long_awake_time_makes_it_sleepy(tmp_path):
    cfg = sim_cfg(tmp_path)
    wait = {"thought": "等等", "act": None, "rest": {"kind": "wait", "minutes": 240}}
    life = Life.birth(Genome(id="g"), cfg, client=Scripted([wait] * 5), life_id="R6")
    life.run(max_steps=5)
    assert life.state.body.sleepiness > 0.9


def test_same_as_as_digit_string(tmp_path):
    client = FixedClient(json.dumps({"propositions": [], "lessons": [{"text": "换个说法", "same_as": "1"}],
                                     "question": ""}, ensure_ascii=False))
    cfg, mind, mem, state = setup(tmp_path, client)
    mem.bump_lesson("困的时候先睡觉", 1)
    assert run_sleep(mind, Genome(id="t"), state, mem, cfg, tick=10, last_sleep_tick=0).lessons_promoted == ["困的时候先睡觉"]
