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
        N.on_outcome(d, g, ok=False, expected=0.6, novelty=0.0, repeated=0, self_initiated=False, blocked=False)
    opened = d["competence"]
    assert opened > 0.3
    sure = dict(d)
    N.on_outcome(d, g, ok=True, expected=0.2, novelty=0.0, repeated=0, self_initiated=False, blocked=False)
    N.on_outcome(sure, g, ok=True, expected=0.95, novelty=0.0, repeated=0, self_initiated=False, blocked=False)
    assert d["competence"] < sure["competence"] < opened  # 原本没把握的事做成了，缺口小得多


def test_blocked_opens_autonomy_self_initiated_closes_it():
    g, d = Genome(id="g"), fresh()
    N.on_outcome(d, g, ok=False, expected=0.5, novelty=0.0, repeated=0, self_initiated=False, blocked=True)
    N.on_outcome(d, g, ok=False, expected=0.5, novelty=0.0, repeated=0, self_initiated=False, blocked=True)
    assert d["autonomy"] >= 0.5
    N.on_outcome(d, g, ok=True, expected=0.5, novelty=0.0, repeated=0, self_initiated=True, blocked=False)
    assert d["autonomy"] <= 0.25


def test_repetition_opens_novelty_new_things_close_it():
    g, d = Genome(id="g"), fresh()
    for i in range(6):
        N.on_outcome(d, g, ok=True, expected=0.9, novelty=0.0, repeated=i, self_initiated=False, blocked=False)
    assert d["novelty"] > 0.35
    before = d["novelty"]
    N.on_outcome(d, g, ok=True, expected=0.5, novelty=0.9, repeated=0, self_initiated=False, blocked=False)
    assert d["novelty"] < before - 0.3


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
        N.on_outcome(needs, g, ok=False, expected=0.5, novelty=0.0, repeated=0, self_initiated=False, **kw)
        return needs
    low, mid, high = (after(who(ambition=a), blocked=False)["competence"] for a in (0.0, 0.5, 1.0))
    assert mid > 0.1 and low == pytest.approx(0.5 * mid) and high == pytest.approx(1.5 * mid)
    low, mid, high = (after(who(independence=a), blocked=True)["autonomy"] for a in (0.0, 0.5, 1.0))
    assert mid > 0.1 and low == pytest.approx(0.5 * mid) and high == pytest.approx(1.5 * mid)
