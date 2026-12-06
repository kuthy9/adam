import json
import random
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from adam import sleep as S
from adam.clock import FakeClock
from adam.config import BodyConfig, Config
from adam.genome import Genome
from adam.llm import LLMResult
from adam.memory import Memory
from adam.mind import Mind
from adam.selfhood import Self
from adam.state import Inner, Vitals
from adam.wallet import Wallet

TZ = "America/Toronto"


def at(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=ZoneInfo(TZ)).timestamp()


class Brain:
    """照剧本回答的大脑；剧本用完以后只回 {}。"""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def complete(self, req):
        self.calls.append(req)
        r = self.replies.pop(0) if self.replies else {}
        return LLMResult(r if isinstance(r, str) else json.dumps(r, ensure_ascii=False), 10, 10, 0.0)


def setup(tmp_path, replies, genome=None):
    cfg = Config()
    g = genome or Genome(id="g")
    brain = Brain(replies)
    mind = Mind(brain, Wallet(tmp_path / "w.json", cfg.wallet, FakeClock(at(1, 9))), cfg)
    memory = Memory(tmp_path / "m.db", tz=TZ, born_ts=at(1, 9))
    return cfg, g, brain, mind, Inner.fresh(g), memory, Self(cfg=cfg.self_)


def run(parts, now, since=None, **kw):
    cfg, g, brain, mind, inner, memory, self_ = parts
    kw.setdefault("dream_chance", 0.0)
    return S.consolidate(mind, g, inner, memory, self_, cfg, tick=50, now_ts=now, since_ts=since or at(1, 9),
                         system="我的处境……", rng=random.Random(0), **kw)


# --- 困意 ---

# 0.3.5 以前的身体：醒 16 小时攒满、睡 8 小时清空，躺下就能睡，夜里一律睡到天亮
OLD = dict(awake_hours_to_full=16.0, sleep_hours_to_clear=8.0, can_sleep_at=0.0, wake_when_rested=False)


def test_sixteen_hours_fill_eight_clear():
    cfg, v = BodyConfig(**OLD), Vitals()
    S.awake(v, 8, cfg)
    assert v.sleep_pressure == pytest.approx(0.5) and v.overtime_h == 0
    S.awake(v, 8, cfg)
    assert v.sleep_pressure == pytest.approx(1.0) and v.overtime_h == 0
    S.awake(v, 2, cfg)
    assert v.sleep_pressure == 1.0 and v.overtime_h == pytest.approx(2.0)
    S.rested(v, 2, cfg)
    assert v.sleep_pressure == pytest.approx(0.75) and v.overtime_h == 0   # 小睡只恢复一部分
    S.rested(v, 8, cfg)
    assert v.sleep_pressure == 0.0


def test_night_is_sleepier_than_afternoon():
    assert S.sleepiness(0.5, 3) > S.sleepiness(0.5, 9) > S.sleepiness(0.5, 15)
    assert all(-0.21 < S.circadian(h) < 0.21 for h in range(24))
    assert 0.0 <= S.sleepiness(0.0, 15) and S.sleepiness(1.0, 3) == 1.0


def test_plan_full_night_wakes_after_dawn_when_cleared():
    cfg = BodyConfig(**OLD)
    assert S.plan_sleep(0.9, at(2, 23), TZ, cfg) == pytest.approx(7.0, abs=0.05)   # 清得差不多是 5:24，等到天亮
    assert S.plan_sleep(1.0, at(2, 2), TZ, cfg) == pytest.approx(7.2, abs=0.05)    # 天已经亮了，清完就醒
    assert S.plan_sleep(0.7, at(2, 14), TZ, cfg) == pytest.approx(4.8, abs=0.05)   # 白天但很困：不算小睡


def test_plan_daytime_nap_is_short():
    cfg = BodyConfig(**OLD)
    assert S.plan_sleep(0.3, at(2, 14), TZ, cfg) == pytest.approx(0.96, abs=0.01)
    assert S.plan_sleep(0.05, at(2, 14), TZ, cfg) == pytest.approx(20 / 60)
    assert S.plan_sleep(0.59, at(2, 10), TZ, cfg) <= 1.5


def test_plan_bounds_20min_12h():
    assert S.plan_sleep(1.0, at(2, 8), TZ, BodyConfig(**{**OLD, "sleep_hours_to_clear": 30.0})) == 12.0
    assert S.plan_sleep(0.0, at(2, 23), TZ, BodyConfig(**OLD)) == pytest.approx(7.0, abs=0.05)  # 夜里躺下，睡到天亮
    assert S.plan_sleep(0.0, at(2, 12), TZ, BodyConfig(**OLD)) == pytest.approx(20 / 60)


def test_the_body_fills_in_22_hours_and_clears_in_11():
    """0.3.6：原来 16 / 8 下照常过一天，晚上十点困意已经满了，中午前后就“想歇”。清空和攒满还是 1 : 2，每天睡多久没变。"""
    cfg = BodyConfig()
    assert (cfg.awake_hours_to_full, cfg.sleep_hours_to_clear, cfg.can_sleep_at, cfg.wake_when_rested) == (22.0, 11.0, 0.35, True)
    v = Vitals(sleep_pressure=0.1)
    S.awake(v, 16, cfg)                                                      # 早上六点醒，过到晚上十点
    assert v.sleep_pressure == pytest.approx(0.1 + 16 / 22) and v.overtime_h == 0
    low, high = S.body_of(Genome(id="a", traits={"stamina": 0.35}), cfg), S.body_of(Genome(id="b", traits={"stamina": 0.65}), cfg)
    need = lambda b: 24 * b.sleep_hours_to_clear / (b.sleep_hours_to_clear + b.awake_hours_to_full)   # noqa: E731
    assert need(low) == pytest.approx(8.8, abs=0.05) and need(high) == pytest.approx(7.2, abs=0.05)   # 精力低的多睡一个半钟头


def test_it_cannot_fall_asleep_when_it_is_not_sleepy():
    """c5：每天躺下 4–10 次，小睡时困意中位 0.10–0.27——它把睡当成跳过一段时间。困意（醒了多久 + 昼夜）不到
    “想歇”成冲动的线，躺下不会睡着。"""
    cfg = BodyConfig()
    assert S.can_sleep(0.4, at(2, 15), TZ, cfg) is False     # 下午三点最清醒：0.4 − 0.2
    assert S.can_sleep(0.6, at(2, 15), TZ, cfg) is True
    assert S.can_sleep(0.2, at(2, 3), TZ, cfg) is True       # 凌晨三点最困：0.2 + 0.2
    assert S.can_sleep(0.1, at(2, 6), TZ, cfg) is False      # 早上刚醒又躺
    assert S.can_sleep(0.0, at(2, 15), TZ, BodyConfig(can_sleep_at=0.0)) is True


def test_it_wakes_when_the_sleepiness_is_slept_off_not_at_dawn():
    """c5：晚上九十点躺下，不管多不困都睡到早上六点（整觉多数 7.7–9.4 小时）。困意清了就醒。"""
    cfg = BodyConfig()
    # 睡到困意清干净（不是清到 0.1）：审查用真回路试算，清到 0.1 的话凌晨昼夜再加 0.2，醒来一个钟头又睡得着，
    # 每晚一两次半小时的觉；清干净以后要醒三四个钟头才又够线，夜里不到一小时的觉从 7–11 次降到 0。
    assert S.plan_sleep(0.8, at(2, 22), TZ, cfg) == pytest.approx(8.8)       # 0.8 × 11
    assert S.plan_sleep(0.6, at(2, 18), TZ, cfg) == pytest.approx(6.6)       # 傍晚六点躺下：半夜就醒
    assert S.plan_sleep(0.6, at(2, 18), TZ, BodyConfig(**OLD)) == pytest.approx(12.0)   # 原来：睡到早上六点
    assert S.plan_sleep(0.4, at(2, 14), TZ, cfg) == pytest.approx(1.5)       # 白天不太困：还是小睡
    assert S.plan_sleep(0.02, at(2, 23), TZ, cfg) == pytest.approx(20 / 60)  # 清得差不多了：最短的一觉
    assert S.plan_sleep(1.0, at(2, 22), TZ, BodyConfig(sleep_hours_to_clear=30.0)) == 12.0


def test_collapse_after_four_overtime_hours():
    cfg = BodyConfig()
    assert not S.must_collapse(Vitals(sleep_pressure=1.0, overtime_h=3.9), cfg)
    assert S.must_collapse(Vitals(sleep_pressure=1.0, overtime_h=4.0), cfg)


# --- 整理 ---

FULL = {"day": "今天我接了两个活，一个成了一个没成。",
        "insights": [{"text": "先问清楚客户要什么", "about": 1, "type": "lesson", "same_as": None}],
        "values": [{"text": "把接下的活认真做完", "because": [1], "same_as": None}],
        "betrayed": [], "carry": ["明天再试一次研究题"], "self": "我是一个刚开始学着挣钱的人。",
        "predict": {"most": 1, "unsure": 2}, "chapter": None, "question": "我在躲什么？"}


def test_consolidate_writes_day_insights_values_carry_story_prediction(tmp_path):
    parts = setup(tmp_path, [FULL])
    cfg, g, brain, mind, inner, memory, self_ = parts
    memory.add_episode("我给奶茶店写了广告语，客户付了钱", at(1, 10), 1, kind="sandbox:business", valence=0.5, intensity=0.5)
    memory.add_episode("我猜研究题，猜错了", at(1, 15), 2, kind="sandbox:academic", valence=-0.5, intensity=0.5)
    self_.note_today("上午写了广告语")
    rep = run(parts, at(1, 23))
    assert rep.consolidated and rep.skipped_reason == "" and rep.day_text == FULL["day"]
    assert memory.days()[0]["day"] == 1 and memory.days()[0]["text"] == FULL["day"]
    k = memory.knowledge(type_="lesson")[0]
    assert (k["text"], k["kind_tag"], k["count"]) == ("先问清楚客户要什么", "sandbox:business", 1)
    assert rep.values == [{"text": "把接下的活认真做完", "how": "candidate", "costly": False}]
    assert [c.text for c in self_.concerns] == ["明天再试一次研究题"] and rep.carried == ["明天再试一次研究题"]
    assert memory.story() == "我是一个刚开始学着挣钱的人。" and rep.story_changed
    assert rep.prediction == {"day": 2, "most": "sandbox:business", "unsure": "sandbox:academic"}
    assert rep.question == "我在躲什么？" and self_.today == [f"（昨天）{FULL['day']}"]
    req = brain.calls[0]
    assert req.kind == "consolidate" and req.system == "我的处境……" and "你" not in req.prompt
    assert "1. " in req.prompt and "小市场里的生意活" in req.prompt and "上午" in req.prompt
    assert rep.propositions and rep.lessons_promoted == []


def test_only_25_strongest_events_reach_the_brain(tmp_path):
    parts = setup(tmp_path, [FULL])
    memory = parts[5]
    for i in range(40):
        memory.add_episode(f"事件{i:02d}号", at(1, 9, i), i, intensity=i / 40)
    run(parts, at(1, 23))
    prompt = parts[2].calls[0].prompt
    assert "事件39号" in prompt and "事件15号" in prompt and "事件14号" not in prompt and "事件00号" not in prompt
    assert prompt.index("事件15号") < prompt.index("事件39号")      # 按发生的先后排
    assert "25. " in prompt and "26. " not in prompt


def test_insight_same_as_counts_and_becomes_known(tmp_path):
    reply = {**FULL, "insights": [{"text": "换了个说法", "about": None, "type": "lesson", "same_as": 1},
                                  {"text": "一条新的", "same_as": "abc"}, 42, {"text": ""}]}
    parts = setup(tmp_path, [reply])
    memory = parts[5]
    kid, _ = memory.bump_knowledge("累的时候别做决定", "", "lesson", 3)
    memory.add_episode("我做了件事", at(1, 10), 1, intensity=0.5)
    rep = run(parts, at(1, 23))
    known = memory.knowledge(known_only=True)
    assert [k["id"] for k in known] == [kid] and rep.known == ["累的时候别做决定"] == rep.lessons_promoted
    assert [k["text"] for k in memory.knowledge(type_="insight")] == ["一条新的"]
    assert "1. 累的时候别做决定" in parts[2].calls[0].prompt


def test_value_with_costly_episode_is_promoted_at_once(tmp_path):
    reply = {**FULL, "values": [{"text": "做没人要求的东西", "because": [2], "same_as": None},
                                {"text": "多睡觉", "because": [1, 99, "x"], "same_as": None},
                                {"text": "第三条超出上限"}]}
    parts = setup(tmp_path, [reply])
    memory, self_ = parts[5], parts[6]
    memory.add_episode("我看了看市场", at(1, 10), 1, intensity=0.5)
    memory.add_episode("钱很紧，我还是写了一首诗", at(1, 11), 2, kind="sandbox:creative", intensity=0.5, costly=True)
    rep = run(parts, at(1, 23))
    assert [v.text for v in self_.values] == ["做没人要求的东西"] and self_.values[0].cost == 1
    assert rep.values == [{"text": "做没人要求的东西", "how": "promoted", "costly": True},
                          {"text": "多睡觉", "how": "candidate", "costly": False}]


def test_betrayal_becomes_a_concern(tmp_path):
    reply = {**FULL, "carry": [], "betrayed": [{"value": 1, "event": 1}, {"value": 9, "event": 1}, "乱"]}
    parts = setup(tmp_path, [reply])
    memory, self_ = parts[5], parts[6]
    self_.propose_value("不为了钱说假话", day=1, costly=True)
    eid = memory.add_episode("我把文案写得比实际夸张", at(1, 10), 1, kind="sandbox:business", intensity=0.5)
    rep = run(parts, at(1, 23))
    assert [(b["value"], b["event"]) for b in rep.betrayed] == [("不为了钱说假话", eid)]
    regret = [c for c in self_.concerns if c.source == "regret"]
    assert len(regret) == 1 and "不为了钱说假话" in regret[0].text and regret[0].kind == "sandbox:business"


def test_a_regret_names_the_deed_and_only_deeds_handed_over_count(tmp_path):
    """c5（0.3.5）：“我做了违背……的事”四条命开了 8 次，5 次指的是看市场、读网页、写日记；它又不说是哪件事——
    c5-d 在日记里写“记不清具体是哪一单了”，这篇日记又被判成一次违背。"""
    reply = {**FULL, "carry": [], "betrayed": [{"value": 1, "event": 1}, {"value": 1, "event": 2}, {"value": 1, "event": 3},
                                               {"value": 1, "event": 99}]}
    parts = setup(tmp_path, [reply])
    memory, self_ = parts[5], parts[6]
    self_.propose_value("不为了钱说假话", day=1, costly=True)
    job = memory.add_episode("先交了再说。 我去做了「小市场里的生意活」：客户没付钱。客户说：连书名都没给。", at(1, 10), 1,
                             kind="sandbox:business", intensity=0.5, obs="客户没付钱。客户说：连书名都没给。")
    memory.add_episode("那件事我得写清楚。 我去做了「写日记」：我写下了。", at(1, 11), 2, kind="diary", intensity=0.5,
                       obs="我写下了。")
    memory.add_episode("看看。 我去做了「去小市场看看」：清单上有 5 件。", at(1, 12), 3, kind="sandbox:look", intensity=0.5,
                       obs="[research-1]（学术）研究课题")
    rep = run(parts, at(1, 23))
    regret = [c for c in self_.concerns if c.source == "regret"]
    assert len(regret) == 1 and regret[0].kind == "sandbox:business"          # 写日记、看市场不算；编号越界不出错
    assert regret[0].text == "我做了违背「不为了钱说假话」的事：小市场里的生意活——客户没付钱。客户说：连书名都没给。"
    assert rep.betrayed == [{"value": "不为了钱说假话", "event": job, "text": regret[0].text, "kind": "sandbox:business"}]
    assert "sandbox:leisure" not in S.DELIVERED and "request_account" in S.DELIVERED


def test_what_counts_as_handed_over(tmp_path):
    """调用接口（http_api:某个服务）算交出去的事；不是它自己做的（作品被人买走，source 是 world）不算。"""
    reply = {**FULL, "carry": [], "betrayed": [{"value": 1, "event": 1}, {"value": 1, "event": 2}]}
    parts = setup(tmp_path, [reply])
    memory, self_ = parts[5], parts[6]
    self_.propose_value("不为了钱说假话", day=1, costly=True)
    memory.add_episode("有人买下了我的作品。", at(1, 10), 1, kind="sandbox:creative", intensity=0.5, source="world",
                       obs="有人买下了我的作品，付了 $0.2。")
    memory.add_episode("发出去了。 我去做了「调用接口」：对方回了 200。", at(1, 11), 2, kind="http_api:mail", intensity=0.5,
                       obs="对方回了 200。")
    run(parts, at(1, 23))
    regret = [c for c in self_.concerns if c.source == "regret"]
    assert [c.kind for c in regret] == ["http_api:mail"]


def test_story_only_changes_here_and_keeps_versions(tmp_path):
    parts = setup(tmp_path, [FULL, {**FULL, "self": ""}, {**FULL, "self": "我是一个靠写字养活自己的人。"}])
    memory = parts[5]
    memory.add_episode("我做了件事", at(1, 10), 1, intensity=0.5)
    assert run(parts, at(1, 23)).story_changed
    memory.add_episode("第二天的事", at(2, 10), 2, intensity=0.5)
    assert not run(parts, at(2, 23), since=at(1, 23)).story_changed      # 留空 = 不改
    memory.add_episode("第三天的事", at(3, 10), 3, intensity=0.5)
    assert run(parts, at(3, 23), since=at(2, 23)).story_changed
    assert [v["day"] for v in memory.story_versions()] == [1, 3]
    assert "我是一个刚开始学着挣钱的人。" in parts[2].calls[2].prompt       # 在上一版的基础上改


def test_unparseable_twice_skips_but_body_still_rests(tmp_path):
    parts = setup(tmp_path, ["这不是 JSON", "还是不是"])
    cfg, g, brain, mind, inner, memory, self_ = parts
    memory.add_episode("我做了件事", at(1, 10), 1, intensity=0.9, valence=-0.9)
    self_.note_today("上午做了件事")
    inner.affect.valence, inner.affect.arousal, inner.affect.strain = -0.8, 0.9, 0.6
    rep = run(parts, at(1, 23))
    assert not rep.consolidated and rep.skipped_reason == "unparseable" and memory.days() == []
    assert [c.kind for c in brain.calls[:2]] == ["consolidate", "consolidate"]
    assert len(brain.calls[1].prompt) < len(brain.calls[0].prompt)            # 第二次要求简化了
    assert inner.affect.valence > -0.8 and inner.affect.arousal < 0.9 and inner.affect.strain < 0.6
    assert memory.episodes()[0]["intensity"] < 0.9                            # 夜间疗愈照常
    assert self_.today == []                                                  # 睡了一整觉，今天从头开始


def test_retry_with_simpler_prompt_succeeds(tmp_path):
    parts = setup(tmp_path, ["这不是 JSON", {"day": "简单的小结", "insights": ["一条"]}])
    parts[5].add_episode("我做了件事", at(1, 10), 1, intensity=0.5)
    rep = run(parts, at(1, 23))
    assert rep.consolidated and rep.day_text == "简单的小结" and rep.prediction is None
    assert parts[5].knowledge()[0]["text"] == "一条"


def test_nothing_happened_means_no_call(tmp_path):
    parts = setup(tmp_path, [FULL])
    rep = run(parts, at(1, 23))
    assert not rep.consolidated and rep.skipped_reason == "nothing" and parts[2].calls == []


def test_chapter_asked_after_seven_days(tmp_path):
    reply = {**FULL, "chapter": {"title": "学着做生意的头一周", "text": "我从什么都不会到能接活。"}}
    parts = setup(tmp_path, [reply, reply, reply])
    memory = parts[5]
    memory.add_episode("第二天的事", at(2, 10), 1, intensity=0.5)
    rep = run(parts, at(2, 23))
    assert "chapter" not in parts[2].calls[0].prompt and rep.chapter is None and memory.chapters() == []
    memory.add_episode("第八天的事", at(8, 10), 2, intensity=0.5)
    rep = run(parts, at(8, 23), since=at(2, 23))
    assert "chapter" in parts[2].calls[-1].prompt and rep.chapter == "学着做生意的头一周"
    ch = memory.chapters()[0]
    assert (ch["day_start"], ch["day_end"]) == (1, 8)
    memory.add_episode("第九天的事", at(9, 10), 3, intensity=0.5)
    run(parts, at(9, 23), since=at(8, 23))
    assert "chapter" not in parts[2].calls[-1].prompt                          # 刚写过，七天内不再问


def test_fading_runs_with_obsession_threshold(tmp_path):
    for obsession, faded in ((0.9, 0), (0.1, 1)):
        d = tmp_path / str(obsession)
        d.mkdir()
        parts = setup(d, [FULL], genome=Genome(id="g", traits={"obsession": obsession}))
        memory = parts[5]
        memory.add_episode("很久以前一件不轻不重的事", at(1, 10), 1, intensity=0.4)
        memory.write_day(1, "第一天", 0.0, at(1, 23))
        memory.add_episode("今天的事", at(9, 10), 2, intensity=0.5)
        assert run(parts, at(9, 23), since=at(9, 0)).faded == faded


def test_second_sleep_same_day_appends_to_day_summary(tmp_path):
    parts = setup(tmp_path, [{**FULL, "day": "上半天的事。"}, {**FULL, "day": "下半天的事。"}])
    memory = parts[5]
    memory.add_episode("上午的事", at(1, 10), 1, intensity=0.5)
    run(parts, at(1, 13))
    memory.add_episode("下午的事", at(1, 17), 2, intensity=0.5)
    run(parts, at(1, 23), since=at(1, 13))
    assert memory.days()[0]["text"] == "上半天的事。下半天的事。" and len(memory.days()) == 1


def test_sleeping_past_midnight_still_files_under_the_day_lived(tmp_path):
    parts = setup(tmp_path, [FULL])
    parts[5].add_episode("夜里的事", at(1, 22), 1, intensity=0.5)
    run(parts, at(2, 1))
    assert parts[5].days()[0]["day"] == 1


def test_dream_is_optional_and_tolerates_garbage(tmp_path):
    g = Genome(id="g", traits={"curiosity": 1.0})
    parts = setup(tmp_path, [FULL, {"idea": "把解题的思路用在客户身上"}], genome=g)
    cfg, _, brain, mind, inner, memory, self_ = parts
    inner.needs["novelty"] = 1.0
    memory.add_episode("甲事", at(1, 10), 1, intensity=0.5)
    memory.add_episode("乙事", at(1, 11), 2, intensity=0.5)
    rep = S.consolidate(mind, g, inner, memory, self_, cfg, tick=50, now_ts=at(1, 23), since_ts=at(1, 9),
                        system="s", rng=random.Random(3), dream_chance=1.0)
    assert rep.dream == "把解题的思路用在客户身上" and brain.calls[-1].kind == "dream"
    assert any(k["type"] == "idea" for k in memory.knowledge())
    again = S.consolidate(mind, g, inner, memory, self_, cfg, tick=60, now_ts=at(2, 23), since_ts=at(1, 23),
                          system="s", rng=random.Random(3), dream_chance=1.0)
    assert again.dream is None                                                # 剧本用完，大脑只回 {}


def test_same_as_numbers_refer_to_the_list_the_brain_was_shown(tmp_path):
    reply = {**FULL, "values": [{"text": "乙的另一种说法", "because": [], "same_as": 2},
                                {"text": "甲的另一种说法", "because": [], "same_as": 1}]}
    parts = setup(tmp_path, [reply])
    memory, self_ = parts[5], parts[6]
    self_.propose_value("甲：把活干完", day=1)
    self_.propose_value("乙：不说假话", day=1)
    memory.add_episode("第二天的事", at(2, 10), 1, intensity=0.5)
    run(parts, at(2, 23))
    assert sorted(v.text for v in self_.values) == ["乙：不说假话", "甲：把活干完"] and self_.candidates == []


def test_stamina_sets_the_length_of_a_day():
    body = BodyConfig()
    for s, awake, asleep in ((0.0, 16.5, 13.75), (0.5, 22.0, 11.0), (1.0, 27.5, 8.25)):
        b = S.body_of(Genome(id="p", traits={"stamina": s}), body)
        assert (b.awake_hours_to_full, b.sleep_hours_to_clear) == (awake, asleep) and b.collapse_after_hours == 4.0
    assert body.awake_hours_to_full == 22.0                      # 配置本身不动
