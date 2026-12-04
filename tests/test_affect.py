from adam import affect as A
from adam.genome import Genome
from adam.state import Affect, Inner

G = Genome(id="g")


def ap(**kw):
    base = dict(g=G, ok=False, usd=0.0, burn_per_day=0.3, survival_gap=0.0, touched_gap=0.2, value_stake=0.0,
                expected=0.5, novelty=0.0, blocked=False, sleepiness=0.2)
    base.update(kw)
    return A.appraise(**base)


def test_small_loss_when_rich_is_nothing():
    a = ap(ok=False, usd=0.04)
    assert a.strength < 0.1 and a.sign == -1


def test_surprising_win_when_starving_is_strong():
    a = ap(ok=True, usd=0.25, burn_per_day=0.35, survival_gap=0.8, touched_gap=0.8, expected=0.3)
    assert a.strength > 0.5 and a.sign == 1 and a.word in ("得意", "松了口气")


def test_expected_failure_barely_moves():
    kw = dict(ok=False, usd=0.2, survival_gap=0.5, touched_gap=0.5)
    assert ap(expected=0.9, **kw).strength > 4 * ap(expected=0.1, **kw).strength


def test_sensitivity_scales():
    kw = dict(ok=False, usd=0.2, survival_gap=0.5, touched_gap=0.5, expected=0.8)
    hi = ap(g=Genome(id="a", traits={"sensitivity": 0.9}), **kw).strength
    lo = ap(g=Genome(id="b", traits={"sensitivity": 0.1}), **kw).strength
    assert hi > lo * 1.5


def test_what_i_care_about_raises_the_stakes():
    assert ap(ok=False, usd=0.0, value_stake=0.8, expected=0.8).strength > 3 * ap(ok=False, usd=0.0, expected=0.8).strength


def test_blocked_feels_stifled():
    a = ap(ok=False, blocked=True, touched_gap=0.4)
    assert a.word == "憋屈" and a.sign == -1 and a.strength >= 0.2


def test_unease_scales_with_rule_sense():
    strict = A.unease(Genome(id="a", traits={"rule_bending": 0.0}), 0.2)
    loose = A.unease(Genome(id="b", traits={"rule_bending": 0.9}), 0.2)
    assert strict.strength > 2 * loose.strength and strict.word == "别扭" and strict.sign == -1


def test_apply_moves_mood_and_arousal():
    a = Affect(valence=0.0, arousal=0.3)
    A.apply(a, A.Appraisal(0.6, -1, "失望"))
    assert a.valence < -0.3 and a.arousal > 0.5 and a.word == "失望"
    A.apply(a, A.Appraisal(0.05, 1, "还行"))
    assert a.word == "失望"  # 太弱的评价不改感觉词


def test_settle_returns_to_baseline_and_strain_costs_health():
    inner = Inner.fresh(G)
    base = inner.affect.valence
    inner.affect.valence, inner.affect.arousal = -0.8, 0.9
    A.settle(inner, G, 12.0)
    assert -0.8 < inner.affect.valence <= base and inner.affect.arousal < 0.6
    tense = Inner.fresh(G)
    for _ in range(40):
        tense.affect.valence, tense.affect.arousal = -0.7, 0.8
        A.settle(tense, G, 1.0)
    assert tense.vitals.health < 0.97 and tense.affect.strain > 0.3
    A.settle(tense, G, 5000.0)  # 机器停了很久：不会爆
    assert 0.0 <= tense.vitals.health <= 1.0 and -1.0 <= tense.affect.valence <= 1.0


def test_mood_text_has_no_digits():
    for v, a in ((0.6, 0.7), (0.3, 0.3), (-0.6, 0.8), (-0.6, 0.2), (0.0, 0.3), (0.0, 0.9)):
        t = A.mood_text(Affect(valence=v, arousal=a))
        assert t and not any(ch.isdigit() for ch in t)
    assert A.mood_text(Affect(valence=-0.6, arousal=0.8)) != A.mood_text(Affect(valence=0.6, arousal=0.7))


def test_many_tiny_events_do_not_wind_it_up():
    # 一连串不痛不痒的小事不该把它越绷越紧（否则它会一直处在“认真想”的最贵一档）
    a = Affect(valence=0.1, arousal=0.3)
    for _ in range(60):
        A.apply(a, A.Appraisal(0.04, 1, ""))
    assert a.arousal == 0.3 and a.valence < 1.0
    A.apply(a, A.Appraisal(0.5, -1, "失望"))
    assert a.arousal > 0.55


def test_arousal_settles_faster_than_mood():
    inner = Inner.fresh(G)
    base = inner.affect.valence
    inner.affect.valence, inner.affect.arousal = base - 0.6, 0.9
    A.settle(inner, G, 0.5)
    assert (0.9 - inner.affect.arousal) / 0.6 > 2 * (inner.affect.valence - (base - 0.6)) / 0.6


def test_novelty_matters_more_when_bored():
    bored = ap(ok=True, novelty=0.9, touched_gap=0.9, expected=0.9)
    sated = ap(ok=True, novelty=0.9, touched_gap=0.0, expected=0.9)
    assert bored.word == "新鲜" and bored.strength >= 0.12 > sated.strength


def after(need, gap, hours=8):
    inner = Inner.fresh(G)
    inner.needs[need] = gap
    for _ in range(hours):
        A.settle(inner, G, 1.0)
    return inner


def test_unmet_needs_drag_mood_down():
    # 忍着的时候缺口变大，心情也照常变差；不然冲动就是摆设
    calm = after("rest", 0.0)
    base = Inner.fresh(G).affect.valence
    assert abs(calm.affect.valence - base) < 0.02 and abs(calm.affect.arousal - A.BASELINE_AROUSAL) < 0.02
    low = {need: after(need, 0.95).affect.valence for need in ("survival", "rest", "competence", "autonomy", "novelty")}
    assert all(v < base - 0.25 for v in low.values()), low
    assert low["survival"] < low["competence"] < low["novelty"]      # 钱最要命，闷最轻
    assert abs(after("novelty", 0.3).affect.valence - base) < 0.02   # 还没到变成冲动的程度：不影响心情


def test_money_and_setbacks_wind_it_up_boredom_and_tiredness_do_not():
    # 每个需要缺着的滋味不一样：钱和碰壁让它绷紧；闷和困只让它蔫，不伤身体
    broke, stuck = after("survival", 1.0), after("competence", 1.0)
    assert 0.55 < broke.affect.arousal < 0.7                         # 光是缺着，不至于每个念头都到“认真想”那一档
    assert A.BASELINE_AROUSAL + 0.1 < stuck.affect.arousal < broke.affect.arousal
    assert A.mood_text(broke.affect) == "心里发紧"
    for need in ("novelty", "rest"):
        dull = after(need, 1.0, hours=72)
        assert abs(dull.affect.arousal - A.BASELINE_AROUSAL) < 0.02 and A.mood_text(dull.affect) == "有点闷"
        assert dull.affect.strain == 0.0 and dull.vitals.health == 1.0


def test_long_unmet_need_wears_health_down():
    starving = Inner.fresh(G)
    starving.needs["survival"] = 1.0
    for _ in range(72):
        A.settle(starving, G, 1.0)
    assert starving.affect.strain > 0.3 and starving.vitals.health < 0.95
