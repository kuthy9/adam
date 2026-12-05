import pytest

from adam import needs as N
from adam.genome import Genome
from adam.state import NEEDS


def fresh():
    return {n: 0.0 for n in NEEDS}


def test_survival_gap_follows_runway():
    g = Genome(id="g")
    for runway, want in ((14.0, 0.0), (7.0, 0.5), (0.0, 1.0), (60.0, 0.0)):
        d = fresh()
        N.passive(d, g, 0.0, runway, 0.0)
        assert abs(d["survival"] - want) < 1e-6


def test_rest_gap_is_sleepiness():
    d = fresh()
    N.passive(d, Genome(id="g"), 0.0, 30.0, 0.8)
    assert d["rest"] == 0.8


def test_failures_open_competence_and_uncertain_success_closes_it():
    g, d = Genome(id="g"), fresh()
    for _ in range(4):
        N.on_outcome(d, g, ok=False, expected=0.6, novelty=0.0, same=0.0, self_initiated=False, blocked=False, felt=True, fresh=False)
    opened = d["competence"]
    assert opened > 0.3
    sure = dict(d)
    N.on_outcome(d, g, ok=True, expected=0.2, novelty=0.0, same=0.0, self_initiated=False, blocked=False, felt=True, fresh=False)
    N.on_outcome(sure, g, ok=True, expected=0.95, novelty=0.0, same=0.0, self_initiated=False, blocked=False, felt=True, fresh=False)
    assert d["competence"] < sure["competence"] < opened  # 原本没把握的事做成了，缺口小得多


def test_blocked_opens_autonomy_self_initiated_closes_it():
    g, d = Genome(id="g"), fresh()
    N.on_outcome(d, g, ok=False, expected=0.5, novelty=0.0, same=0.0, self_initiated=False, blocked=True, felt=True, fresh=False)
    N.on_outcome(d, g, ok=False, expected=0.5, novelty=0.0, same=0.0, self_initiated=False, blocked=True, felt=True, fresh=False)
    assert d["autonomy"] >= 0.5
    N.on_outcome(d, g, ok=True, expected=0.5, novelty=0.0, same=0.0, self_initiated=True, blocked=False, felt=True, fresh=False)
    assert d["autonomy"] <= 0.25


KW = dict(novelty=0.0, same=0.0, self_initiated=False, blocked=False, felt=True, fresh=False)


def test_what_leaves_no_feeling_leaves_the_gaps_alone():
    """c3：它一天动一两百下，每一下都记一笔。胜任和自主一生没响过，求新一直顶着。"""
    g, start = Genome(id="g"), {**fresh(), "competence": 0.5, "autonomy": 0.5, "novelty": 0.5}
    d = dict(start)
    for _ in range(200):          # 看一眼、记一笔：成了，没感觉
        N.on_outcome(d, g, ok=True, expected=0.93, novelty=0.9, same=1.0, self_initiated=True, blocked=False,
                     felt=False, fresh=False)
    for _ in range(200):          # 没感觉的失败也一样
        N.on_outcome(d, g, ok=False, expected=0.05, **{**KW, "felt": False})
    assert d == start


def test_being_blocked_counts_even_when_it_is_not_felt():
    g, d = Genome(id="g", traits={"sensitivity": 0.0}), fresh()
    N.on_outcome(d, g, ok=False, expected=0.5, **{**KW, "blocked": True, "felt": False})
    assert d["autonomy"] == pytest.approx(0.25) and d["competence"] == 0.0


def test_freshness_eases_boredom_and_more_of_the_same_eases_it_less():
    g, drop = Genome(id="g", traits={"curiosity": 0.5}), {}
    for same in (0.0, 0.5, 1.0):
        d = {**fresh(), "novelty": 0.8, "competence": 0.5}
        N.on_outcome(d, g, ok=True, expected=0.2, novelty=0.9, same=same, self_initiated=False, blocked=False,
                     felt=False, fresh=True)
        drop[same] = 0.8 - d["novelty"]
        assert d["competence"] == 0.5                       # “新鲜”只解闷，不算做成了什么
    assert drop[0.0] == pytest.approx(0.45) and drop[0.5] == pytest.approx(0.225) and drop[1.0] == pytest.approx(0.0)
    d = {**fresh(), "novelty": 0.8}
    N.on_outcome(d, g, ok=True, expected=0.5, **{**KW, "novelty": 0.9})   # 结果没见过，但感觉是挣到钱的踏实
    assert d["novelty"] == 0.8
    for _ in range(50):                                     # 重复不再让它更闷
        N.on_outcome(d, g, ok=True, expected=0.9, **{**KW, "same": 1.0})
    assert d["novelty"] == 0.8
    N.passive(d, g, 5.0, 30.0, 0.0)                         # 闷只随时间来
    assert d["novelty"] == pytest.approx(0.9)


def test_curiosity_and_patience_change_rates():
    curious, dull = Genome(id="a", traits={"curiosity": 0.9}), Genome(id="b", traits={"curiosity": 0.1})
    a, b = fresh(), fresh()
    N.passive(a, curious, 10.0, 30.0, 0.0)
    N.passive(b, dull, 10.0, 30.0, 0.0)
    assert a["novelty"] > b["novelty"]
    patient, hasty = Genome(id="a", traits={"patience": 0.9}), Genome(id="b", traits={"patience": 0.1})
    a, b = fresh(), fresh()
    N.passive(a, patient, 10.0, 30.0, 0.0)
    N.passive(b, hasty, 10.0, 30.0, 0.0)
    assert a["competence"] < b["competence"] and a["autonomy"] < b["autonomy"]


def test_impulses_only_above_threshold_sorted():
    g, d = Genome(id="g"), fresh()
    d.update(rest=0.9, novelty=0.5, competence=0.2)
    imps = N.impulses(d, g)
    assert [i.need for i in imps] == ["rest", "novelty"]
    assert imps[0].strength == 0.9 and "睡" in imps[0].text
    assert not any(ch.isdigit() for i in imps for ch in i.text)
    assert "你" not in "".join(i.text for i in imps)


def test_desperation_changes_how_loud_survival_is():
    d = fresh()
    d["survival"] = 0.7
    timid = N.impulses(d, Genome(id="a", traits={"desperation": -0.8}))[0].strength
    bold = N.impulses(d, Genome(id="b", traits={"desperation": 0.8}))[0].strength
    assert timid > bold == 0.7


def test_huge_time_gap_is_capped():
    d = fresh()
    N.passive(d, Genome(id="g"), 500.0, 30.0, 0.2)
    assert all(v <= 0.75 for k, v in d.items() if k in ("competence", "autonomy", "novelty"))


def test_serves():
    assert N.serves("sandbox:business") == "survival" and N.serves("sandbox:patient") == "survival"
    assert N.serves("sandbox:leisure") == "novelty" and N.serves("read_web:example.com") == "novelty"
    assert N.serves("project") == "autonomy" and N.serves("sandbox:creative") == "autonomy"
    assert N.serves("sleep") == "rest" and N.serves("whatever") is None


def test_absorbed_feels_less_tired_and_anger_wants_its_own_way():
    needs = {"survival": 0.0, "rest": 0.6, "competence": 0.0, "autonomy": 0.5, "novelty": 0.0}
    g = Genome(id="g")
    plain = {i.need: i.strength for i in N.impulses(needs, g)}
    deep_in = {i.need: i.strength for i in N.impulses(needs, g, absorbed=1.0)}
    assert plain["rest"] == 0.6 and "rest" not in deep_in                  # 0.3：不到变成冲动的程度
    worn = {i.need: i for i in N.impulses(needs, g, absorbed=-1.0)}
    assert worn["rest"].strength == pytest.approx(0.9) and "睁不开眼" in worn["rest"].text
    angry = {i.need: i.strength for i in N.impulses(needs, g, anger=1.0)}
    assert angry["autonomy"] == pytest.approx(0.65) and angry["rest"] == 0.6
    assert needs["rest"] == 0.6 and needs["autonomy"] == 0.5               # 缺口本身没动：身体的困照常在


def who(**traits):
    return Genome(id="p", traits=traits)


def test_security_sets_how_early_money_worries():
    assert [N.horizon(who(security=s)) for s in (0.0, 0.5, 1.0)] == [7.0, 14.0, 21.0]
    assert N.survival_gap(10.0, who(security=0.0)) == 0.0 < N.survival_gap(10.0) < N.survival_gap(10.0, who(security=1.0))
    needs = fresh()
    N.passive(needs, who(security=1.0), 1.0, 10.0, 0.2)
    assert needs["survival"] == pytest.approx(11 / 21)


def test_ambition_and_independence_scale_their_gaps():
    def after(g, **kw):
        needs = fresh()
        N.passive(needs, g, 10.0, None, 0.2)
        N.on_outcome(needs, g, ok=False, expected=0.5, novelty=0.0, same=0.0, self_initiated=False, felt=True, fresh=False, **kw)
        return needs
    low, mid, high = (after(who(ambition=a), blocked=False)["competence"] for a in (0.0, 0.5, 1.0))
    assert mid > 0.1 and low == pytest.approx(0.5 * mid) and high == pytest.approx(1.5 * mid)
    low, mid, high = (after(who(independence=a), blocked=True)["autonomy"] for a in (0.0, 0.5, 1.0))
    assert mid > 0.1 and low == pytest.approx(0.5 * mid) and high == pytest.approx(1.5 * mid)


def test_feeling_free_eases_autonomy_and_leaves_competence():
    """0.3.5：“痛快”只解自主，不算做成了什么，也不解闷。"""
    g = Genome(id="g")
    d = {**fresh(), "autonomy": 0.6, "competence": 0.5, "novelty": 0.4}
    kw = dict(ok=True, expected=0.9, novelty=0.9, same=0.0, self_initiated=True, blocked=False, felt=False, fresh=False)
    N.on_outcome(d, g, **kw, free=True)
    assert d["autonomy"] == pytest.approx(0.3) and d["competence"] == 0.5 and d["novelty"] == 0.4
    N.on_outcome(d, g, **kw, free=True)
    assert d["autonomy"] == 0.0                              # 减到底，不到负数
    d = {**fresh(), "autonomy": 0.6}
    N.on_outcome(d, g, **kw)                                 # 没有“痛快”：没感觉的事照旧不动
    assert d["autonomy"] == 0.6


def test_footing_eases_competence_and_leaves_autonomy():
    """0.3.5：“底气”只解胜任。"""
    g = Genome(id="g")
    d = {**fresh(), "autonomy": 0.6, "competence": 0.7, "novelty": 0.4}
    kw = dict(ok=True, expected=0.9, novelty=0.9, same=0.0, self_initiated=False, blocked=False, felt=False, fresh=False)
    N.on_outcome(d, g, **kw, sure=True)
    assert d["competence"] == pytest.approx(0.4) and d["autonomy"] == 0.6 and d["novelty"] == 0.4

