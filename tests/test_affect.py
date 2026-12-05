import math

import pytest

from adam import affect as A
from adam.affect import Appraisal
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


# --- 情绪怎么改变脑子怎么转 ---

def person(impulsive=0.5):
    return Genome(id="p", traits={"impulsive": impulsive})


def state(**kw):
    inner = Inner.fresh(G)
    for k, v in kw.items():
        setattr(inner.affect if hasattr(inner.affect, k) else inner.vitals, k, v)
    return inner


def test_clarity_holds_until_the_knee_then_collapses():
    assert A.knee(person(0.5)) == pytest.approx(0.7) and A.knee(person(1.0)) == pytest.approx(0.55)
    assert A.knee(person(0.0)) == pytest.approx(0.85)
    assert A.clarity(state(arousal=0.3), G, 0.2) == A.clarity(state(arousal=0.69), G, 0.2) == 1.0
    assert 0.4 < A.clarity(state(arousal=0.8), G, 0.2) < 0.7
    assert A.clarity(state(arousal=0.9), G, 0.2) == pytest.approx(0.2)
    assert A.clarity(state(arousal=1.0), G, 0.2) == pytest.approx(0.2)
    # 同样的慌：沉得住气的还清醒，冲动的已经不行了
    assert A.clarity(state(arousal=0.75), person(0.0), 0.2) == 1.0 > A.clarity(state(arousal=0.75), person(1.0), 0.2)


def test_tiredness_strain_and_health_cloud_the_mind():
    clear = A.clarity(state(), G, 0.2)
    assert clear == 1.0
    assert A.clarity(state(), G, 1.0) == pytest.approx(0.5)
    assert A.clarity(state(strain=1.0), G, 0.2) == pytest.approx(0.6)
    assert A.clarity(state(health=0.0), G, 0.2) == pytest.approx(0.6)
    assert A.clarity(state(absorbed=1.0), G, 1.0) == pytest.approx(0.75)           # 投入时困的折扣减半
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
    assert A.tilt(Affect(valence=0.0, arousal=0.3)) == 0.0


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
    for _ in range(3):
        A.settle(inner, G, 1.0)
    assert inner.affect.word == "" and inner.affect.felt == 0.0
    inner.affect.absorbed = 0.8
    A.settle(inner, G, 1.0)
    assert inner.affect.absorbed == pytest.approx(0.4)
    inner.affect.absorbed = -0.8                                   # 被磨着的劲儿也一样会退
    A.settle(inner, G, 1.0)
    assert inner.affect.absorbed == pytest.approx(-0.4)


def test_strain_blunts_joy():
    kw = dict(g=G, ok=True, usd=0.1, burn_per_day=0.3, survival_gap=0.5, touched_gap=0.8, value_stake=0.0,
              expected=0.2, novelty=0.0, blocked=False, sleepiness=0.2)
    fresh, worn = A.appraise(**kw), A.appraise(**kw, strain=1.0)
    assert 0.12 < fresh.strength < 1.0 and worn.strength == pytest.approx(0.6 * fresh.strength)
    bad = dict(kw, ok=False, expected=0.9)
    assert A.appraise(**bad, strain=1.0).strength == A.appraise(**bad).strength   # 坏事不打折


def test_good_things_undo_strain():
    a = Affect(valence=-0.4, arousal=0.6, strain=0.8)
    A.apply(a, Appraisal(0.5, 1, "得意"), G)
    assert a.strain == pytest.approx(0.8 - G.gain("undo") * 0.1 * 0.5)
    b = Affect(strain=0.8)
    A.apply(b, Appraisal(0.5, -1, "失望"), G)
    assert b.strain == 0.8
    c = Affect(strain=0.8)
    A.apply(c, Appraisal(0.05, 1, ""), G)                          # 没感觉的小事不算
    assert c.strain == 0.8


def test_engaging_work_absorbs_and_eases_strain():
    inner = Inner.fresh(G)
    inner.affect.strain = 0.5
    assert A.engage(inner, G, 0.6, pushed=True) == "absorbed"
    assert inner.affect.absorbed == pytest.approx(0.6) and inner.affect.strain == 0.5   # 见效在时间里，不在这一下
    plain = Inner.fresh(G)
    plain.affect.strain = 0.5
    A.settle(inner, G, 1.0)
    A.settle(plain, G, 1.0)
    hour = (1 - 0.5 ** 1.0) / math.log(2)      # 投入一小时里在退：这一小时合起来相当于 0.72 小时的满投入
    assert inner.affect.strain == pytest.approx(plain.affect.strain - G.gain("undo") * 0.1 * 0.6 * hour)
    assert inner.needs["autonomy"] == 0.0
    inner.affect.absorbed = 0.6
    assert A.engage(inner, G, 0.3, pushed=False) == "absorbed" and inner.affect.absorbed == pytest.approx(0.6)
    inner.affect.absorbed = -0.5                                    # 刚被磨过，换成带劲的事：马上投入进去
    A.engage(inner, G, 0.4, pushed=False)
    assert inner.affect.absorbed == pytest.approx(0.4)


def test_dull_work_done_for_money_grinds():
    inner = Inner.fresh(G)
    assert A.engage(inner, G, -0.8, pushed=True) == "grind"
    assert inner.affect.absorbed == pytest.approx(-0.8) and inner.affect.strain == 0.0
    A.settle(inner, G, 1.0)                                         # 磨是按时间算的，不是按做了几件事算的
    hour = (1 - 0.5 ** 1.0) / math.log(2)
    assert inner.affect.strain == pytest.approx(0.15 * 0.8 * hour - 0.05)
    assert inner.needs["autonomy"] == pytest.approx(0.15 * 0.8 * hour)
    free = Inner.fresh(G)
    assert A.engage(free, G, -0.8, pushed=False) == "" and free.affect.absorbed == 0.0     # 没人逼着：不算磨
    A.settle(free, G, 1.0)
    assert free.affect.strain == 0.0 and free.needs["autonomy"] == 0.0
    assert A.engage(Inner.fresh(G), G, 0.05, pushed=True) == ""


def test_strain_builds_with_how_tense_it_is_not_at_a_cliff():
    def after(valence, arousal, hours=10):
        inner = Inner.fresh(G)
        for _ in range(hours * 4):
            inner.affect.valence, inner.affect.arousal = valence, arousal      # 一直处在这个状态
            A.settle(inner, G, 0.25)
        return inner.affect.strain
    assert after(0.2, 0.3) == 0.0 and after(-0.2, 0.3) == 0.0          # 平静，或者只是闷：不攒
    assert after(-0.3, 0.6) == pytest.approx(0.4)                      # 紧张：攒
    assert after(-0.5, 0.7) == pytest.approx(1.0)                      # 很紧张：攒得快
    assert after(-0.2, 0.55) < 0.05                                    # 有点紧：差不多持平
    assert A.tension(Affect(valence=-0.4, arousal=0.65)) == 1.0 and A.tension(Affect(valence=0.3, arousal=0.9)) == 0.0


def test_how_a_thing_tastes_does_not_depend_on_surprise():
    # 意料之中的事几乎不起波澜，但它本身好受不好受还在：不然做熟了的事就再也谈不上带劲
    kw = dict(ok=True, usd=0.0, touched_gap=0.3, value_stake=0.6)
    sure, unsure = ap(expected=0.95, **kw), ap(expected=0.2, **kw)
    assert sure.strength < unsure.strength / 3 and sure.taste == unsure.taste > 0.3
    assert ap(ok=True, usd=0.04, expected=0.9).taste < 0.1                   # 无关紧要的小事：谈不上
    paid = ap(ok=True, usd=0.3, survival_gap=0.9, touched_gap=0.9, expected=0.3)
    assert paid.strength > 0.5 and paid.word == "松了口气" and paid.taste < 0.15   # 快饿死时挣到钱：松了口气，但这件事本身谈不上带劲
    assert ap(blocked=True).taste >= 0.15
    assert A.appraise(**dict(g=G, burn_per_day=0.3, survival_gap=0.0, expected=0.5, novelty=0.0, blocked=False,
                             sleepiness=0.2, strain=1.0, **kw)).taste == pytest.approx(0.6 * sure.taste)


def test_a_long_gap_is_lived_through_not_multiplied():
    def worn(steps):
        inner = Inner.fresh(G)
        A.engage(inner, G, -0.8, pushed=True)
        for h in steps:
            A.settle(inner, G, h)
        return inner
    one, many = worn([8.0]), worn([0.25] * 32)
    total = 0.15 * 0.8 * (1 - 0.5 ** 8) / math.log(2)                # 做了一件没劲的活，然后歇了一整晚
    assert one.needs["autonomy"] == pytest.approx(total) and total < 0.2
    assert one.needs["autonomy"] == pytest.approx(many.needs["autonomy"])
    assert one.affect.strain == pytest.approx(many.affect.strain)
    scared = Inner.fresh(G)
    scared.affect.valence, scared.affect.arousal = -0.6, 0.9         # 吓了一跳，然后等了 8 小时
    A.settle(scared, G, 8.0)
    assert scared.affect.strain < 0.1                                # 绷紧半小时就退了大半，不按 8 小时都绷着算


def test_every_new_lever_can_be_switched_off_in_the_genome():
    off = Genome(id="off", loop_gains={"wound_clarity": 0, "heat": 0, "tint": 0, "tempo": 0, "strain_mind": 0})
    s = state(arousal=0.95, valence=-0.8, strain=1.0)
    assert A.clarity(s, G, 0.2) < 0.2 and A.heat(s, G) == 1.0 and A.tilt(s.affect, G) < -0.1 and A.tempo(s, G) == 0.5
    assert A.clarity(s, off, 0.2) == 1.0 and A.heat(s, off) == 0.0 and A.tilt(s.affect, off) == 0.0
    assert A.tempo(s, off) == 1.0
    kw = dict(ok=True, usd=0.1, burn_per_day=0.3, survival_gap=0.5, touched_gap=0.8, value_stake=0.0,
              expected=0.2, novelty=0.0, blocked=False, sleepiness=0.2)
    assert A.appraise(g=off, strain=1.0, **kw).strength == A.appraise(g=off, **kw).strength   # 紧张不再让高兴变淡
    gone = Genome(id="np", loop_gains={"passion": 0})
    inner = Inner.fresh(gone)
    assert A.engage(inner, gone, 0.9, pushed=True) == "" and A.engage(inner, gone, -0.9, pushed=True) == ""
    assert inner.affect.absorbed == 0.0
    for name in ("wound_clarity", "heat", "tint", "tempo", "strain_mind", "passion"):
        assert G.gain(name) == 1.0


def test_resilience_bounces_back_faster_and_takes_less_damage():
    def hit(r):
        inner = Inner.fresh(G)
        inner.affect.valence = -0.8
        A.settle(inner, Genome(id="p", traits={"resilience": r}), 1.0)
        return inner.affect.valence
    assert hit(0.0) < hit(0.5) < hit(1.0)

    def worn(r):
        inner = Inner.fresh(G)
        inner.affect.strain, inner.affect.valence, inner.affect.arousal = 1.0, -0.6, 0.7
        A.settle(inner, Genome(id="p", traits={"resilience": r}), 0.25)
        return 1.0 - inner.vitals.health
    assert worn(0.5) > 0 and worn(0.0) == pytest.approx(1.5 * worn(0.5)) and worn(1.0) == pytest.approx(0.5 * worn(0.5))


def test_being_pushed_hurts_the_freedom_loving_more():
    from adam.intuition import felt_value

    def ground(i):
        g = Genome(id="p", traits={"independence": i})
        inner = Inner.fresh(g)
        A.engage(inner, g, -0.8, pushed=True)
        A.settle(inner, g, 1.0)
        return inner.needs["autonomy"]
    assert ground(0.5) > 0 and ground(0.0) == pytest.approx(0.5 * ground(0.5))
    assert ground(1.0) == pytest.approx(1.5 * ground(0.5))
    assert felt_value(1, 0.06, 0.0, pushed=True, weight=1.5) == pytest.approx(0.042 - 0.225)
    assert felt_value(1, 0.06, 0.0, weight=1.5) == pytest.approx(0.042)


# --- 0.3.4：新鲜看的是闷不闷，不是这件事碰到了哪个需要 ---

def test_freshness_depends_on_how_bored_it_is_not_on_which_need_the_act_touched():
    """按 c3 的做法回放：钱越紧，一单小生意的新评语越“新鲜”，于是越解闷——求新从一直顶着变成从不响。"""
    job = dict(ok=True, usd=0.04, burn_per_day=0.8, survival_gap=0.7, touched_gap=0.7, expected=0.9, novelty=0.9)
    tight_not_bored, tight_and_bored = ap(**job, bored=0.0), ap(**job, bored=0.9)
    assert tight_not_bored.word != "新鲜" and tight_and_bored.word == "新鲜"
    assert tight_and_bored.strength == pytest.approx(0.25 * 0.9 * 0.9)         # 0.3.5：只看有多闷，没有底，也不乘敏感
    assert ap(**job).word == "新鲜"                                        # 不说闷不闷的旧调用：照它碰到的那个缺口算，和原来一样
    seen = dict(ok=True, novelty=0.9, expected=0.9)                        # 去看了新东西：两个数本来就是同一个
    assert ap(**seen, touched_gap=0.8, bored=0.8).strength == ap(**seen, touched_gap=0.8).strength


# --- 0.3.5：一个需要响着的时候，回应它的事才有感觉、才解它 ---

def test_nothing_is_fresh_when_it_is_not_bored():
    """c4：0.4 的底让不闷的时候也够得上“新鲜”，一新鲜求新就清零（c4-a 14 次，那一刻缺口中位 0.03），求新 0 / 8 / 0 / 0% 的时刻在响。"""
    seen = dict(ok=True, novelty=1.0, expected=0.9)
    assert ap(**seen, bored=0.0).word == "" and ap(**seen, bored=0.0).strength < A.FELT
    hit = ap(**seen, bored=0.6)
    assert hit.word == "新鲜" and hit.strength == pytest.approx(0.25 * 1.0 * 0.6)
    # 缺口过了成冲动的线（0.35）还不够，到 0.48 才够得上——先闷成冲动，再被新东西解
    assert ap(**seen, bored=0.45).word == "" and ap(**seen, bored=0.5).word == "新鲜"


def test_doing_its_own_thing_while_cooped_up_feels_free():
    """心事不顶着以后，自己起意的事基本没有感觉，自主只涨不解（按 c4 回放，c4-b 第 9–10 天顶满）。
    和“新鲜”对称：憋着（自主的缺口大）的时候按自己的意思做成一件事，才有感觉。"""
    own = dict(ok=True, expected=0.9, own=True)
    free = ap(**own, cooped=0.6)
    assert (free.word, free.sign) == ("痛快", 1) and free.strength == pytest.approx(0.25 * 0.6)
    assert free.taste >= free.strength and A.FAMILY["痛快"] == "顺"
    assert ap(**own, cooped=0.2).word == ""                                 # 不憋着：做了也没什么感觉
    assert ap(**own, cooped=0.45).word == "" and ap(**own, cooped=0.5).word == "痛快"   # 线在 0.48
    assert ap(ok=True, expected=0.9, cooped=0.9).word == ""                 # 不是它自己起意的
    assert ap(ok=False, expected=0.9, own=True, cooped=0.9).word != "痛快"    # 没做成
    assert ap(**own, cooped=0.9, blocked=True).word == "憋屈"
    # 成败本身就有感觉（没想到能成，又和在乎的东西有关）：还是成败的感觉
    assert ap(ok=True, expected=0.1, own=True, cooped=0.5, value_stake=0.9).word == "得意"


def test_getting_paid_for_something_while_feeling_unproven_gives_it_footing():
    """独立审查用真的框架代码回放 c4：心事不顶着以后胜任只涨不落（c4-c 两天半到 0.99）——做成挣钱的活碰到的是“生存”，
    胜任的缺口不进任何评价。第三条对称的：憋着想做成一件像样的事的时候，做成了一件有人认的事（拿到了钱），有了底气。"""
    paid = dict(ok=True, expected=0.9, earned=True)
    sure = ap(**paid, unproven=0.6)
    assert (sure.word, sure.sign) == ("底气", 1) and sure.strength == pytest.approx(0.25 * 0.6)
    assert A.FAMILY["底气"] == "顺" and "底气" in A.SETTLED               # 安稳的感觉：不让它绷紧
    assert ap(**paid, unproven=0.45).word == "" and ap(**paid, unproven=0.5).word == "底气"
    assert ap(ok=True, expected=0.9, unproven=0.9).word == ""               # 没拿到钱的事（看一眼、记一笔）不算
    assert ap(ok=False, expected=0.9, earned=True, unproven=0.9).word != "底气"


def test_the_three_answers_do_not_depend_on_sensitivity_sleep_or_strain():
    """够得上的线是 0.48，对谁都一样（审查：原来乘着敏感，线是 0.48 ÷ 敏感——敏感 0.2 的个体要闷到 0.69，
    敏感 1.0 的 0.32 就够，落在成冲动的线下面；困和长期紧张还会再挪它）。个体的差别在缺口涨得多快。"""
    for sens in (0.0, 0.2, 0.5, 0.8, 1.0):
        g = Genome(id="g", traits={"sensitivity": sens})
        for tired, strain in ((0.2, 0.0), (0.95, 0.0), (0.2, 1.0)):
            kw = dict(g=g, ok=True, expected=0.9, sleepiness=tired, strain=strain)
            for extra, gap, word in ((dict(novelty=1.0), "bored", "新鲜"), (dict(own=True), "cooped", "痛快"),
                                     (dict(earned=True), "unproven", "底气")):
                below, above = ap(**kw, **extra, **{gap: 0.45}), ap(**kw, **extra, **{gap: 0.5})
                assert (below.word, above.word) == ("", word), (sens, tired, strain, word)
                assert above.strength == pytest.approx(0.125)
    # 几样同时够得上：只算最强的那一种
    both = dict(ok=True, expected=0.9, own=True, novelty=1.0)
    assert ap(**both, bored=0.9, cooped=0.5).word == "新鲜" and ap(**both, bored=0.5, cooped=0.9).word == "痛快"
    assert ap(ok=True, expected=0.9, earned=True, novelty=1.0, bored=0.5, unproven=0.9).word == "底气"


def test_settled_feelings_do_not_wind_it_up():
    """每件有感觉的事都让它绷紧一下，是按次数的：c3 里让它绷紧的量 21–54% 来自“踏实”，一连串做成的小事把它堆到想不清。
    0.3.5：安稳的感觉（踏实、松了口气）照样让心情变好、留下感觉词，但不让它绷紧。"""
    for word in ("踏实", "松了口气", "底气"):
        a = Affect(valence=0.0, arousal=0.3)
        for _ in range(10):
            A.apply(a, A.Appraisal(0.4, 1, word))
        assert a.arousal == 0.3 and a.valence > 0.5 and (a.word, a.felt) == (word, 0.4), word
    for word, sign in (("得意", 1), ("新鲜", 1), ("痛快", 1), ("失望", -1), ("泄气", -1), ("发慌", -1), ("憋屈", -1), ("", 1)):
        a = Affect(valence=0.0, arousal=0.3)
        A.apply(a, A.Appraisal(0.4, sign, word))
        assert a.arousal == pytest.approx(0.54), word


def test_settled_feelings_can_be_cut_out_to_see_what_they_do():
    """切除检验用的开关：loop_gains.settle 设成 0，安稳的感觉照 0.3.4 那样让它绷紧。"""
    a, b = Affect(valence=0.0, arousal=0.3), Affect(valence=0.0, arousal=0.3)
    A.apply(a, A.Appraisal(0.4, 1, "踏实"), Genome(id="g"))
    A.apply(b, A.Appraisal(0.4, 1, "踏实"), Genome(id="g", loop_gains={"settle": 0.0}))
    assert a.arousal == 0.3 and b.arousal == pytest.approx(0.54) and Genome(id="g").gain("settle") == 0.5

