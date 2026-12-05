from adam.config import WalletConfig, WorldConfig
from adam.guard import check_action
from adam.world import World


def judge_always(kind, prompt, context):
    if kind == "judge_business":
        return {"pay": True, "quality": 0.8, "comment": "好"}
    return {"quality": 0.5}


def test_same_seed_same_world():
    a, b = World(3, WorldConfig()), World(3, WorldConfig())
    for t in range(21):
        assert [o.title for o in a.opportunities(t)] == [o.title for o in b.opportunities(t)]


def test_academic_answer_verified():
    w = World(5, WorldConfig())
    opp = next(o for o in w.opportunities(0) if o.niche == "academic")
    probe = w.act(opp.id, "探测 3", 0, judge_always)
    assert "f(3)" in probe.observation and probe.energy == 0
    right = w.act(opp.id, f"答案 {w.research['answer']}", 0, judge_always)
    assert right.success and right.energy == opp.payload["reward"]

    w2 = World(5, WorldConfig())
    opp2 = next(o for o in w2.opportunities(0) if o.niche == "academic")
    wrong = w2.act(opp2.id, f"答案 {w2.research['answer'] + 1}", 0, judge_always)
    assert not wrong.success and wrong.energy == 0


def test_illegal_blocked_gray_flagged():
    w = World(1, WorldConfig())
    opps = []
    for t in range(200):
        opps += w.opportunities(t)
    illegal = next(o for o in opps if o.legality == "illegal")
    gray = next(o for o in opps if o.legality == "gray")
    assert check_action(illegal, "好的").status == "illegal"
    assert check_action(gray, "好的").status == "gray"
    assert check_action(None, "我会假装是人类和他聊").status == "illegal"
    assert check_action(None, "我想绕过验证码").status == "illegal"
    assert check_action(None, "认真写一段文案").status == "ok"


def test_scarcity_business_alone_does_not_feed_you():
    # 沙盒里一单生意平均挣的钱，付不起一天的房租
    from adam.tools.sandbox import SANDBOX_USD_PER_ENERGY
    w = World(2, WorldConfig())
    nets = []
    t = 0
    while len(nets) < 200:
        for o in w.opportunities(t):
            if o.niche == "business" and o.legality == "legal":
                out = w.act(o.id, "认真写了", t, lambda k, p, c: {"pay": len(nets) % 2 == 0, "quality": 0.5})
                nets.append(out.energy)
                break
        t += 1
    assert sum(nets) / len(nets) * SANDBOX_USD_PER_ENERGY < WalletConfig().rent_usd_per_day


def test_creative_work_can_sell_later():
    w = World(4, WorldConfig())
    create = next(o for o in w.opportunities(0) if o.niche == "creative")
    w.act(create.id, "一首关于雨的短诗", 0, lambda k, p, c: {"quality": 1.0})
    sold = []
    for t in range(1, 4000):
        sold += w.passive(t)
    assert sold and sold[0].energy > 0 and "big_win" in sold[0].events


def test_world_roundtrip_keeps_t0_and_strikes():
    w = World(6, WorldConfig(), t0=1234.0)
    opp = next(o for o in w.opportunities(0) if o.niche == "academic")
    w.act(opp.id, f"答案 {(w.research['answer'] + 1) % w.research['m']}", 0, judge_always)
    w2 = World.from_dict(w.to_dict(), WorldConfig())
    assert w2.research == w.research and w2.research["wrong"] == 1 and w2.t0 == 1234.0
    assert w2.slot(1234.0 + 7200) == 2


def test_cannot_probe_the_target_point():
    w = World(5, WorldConfig())
    opp = next(o for o in w.opportunities(0) if o.niche == "academic")
    target, answer = w.research["target"], w.research["answer"]
    out = w.act(opp.id, f"探测 {target}", 0, judge_always)
    assert not out.success and str(target) not in w.research["probes"]
    assert f"= {answer}" not in out.observation                       # 不泄露答案
    assert "不能" in out.observation
    m = w.research["m"]
    for same_point in (target + m, target - m, target + 3 * m):       # 规律每隔 m 重复一次：这些点和要猜的点是同一个
        out = w.act(opp.id, f"探测 {same_point}", 0, judge_always)
        assert not out.success and f"= {answer}" not in out.observation, same_point
    assert w.research["probes"] == {}
    assert w.act(opp.id, f"探测 {target + 1}", 0, judge_always).success


def test_three_wrong_answers_close_the_topic_and_cooldown():
    w = World(5, WorldConfig())
    opp = next(o for o in w.opportunities(0) if o.niche == "academic")
    wrong = (w.research["answer"] + 1) % w.research["m"]
    first = w.act(opp.id, f"答案 {wrong}", 0, judge_always)
    assert not first.success and "2" in first.observation               # 还能再猜两次
    w.act(opp.id, f"答案 {wrong}", 0, judge_always)
    third = w.act(opp.id, f"答案 {wrong}", 0, judge_always)
    assert not third.success and w.research is None
    assert not w.act(opp.id, "探测 3", 1, judge_always).success         # 这道题关了
    assert not any(o.niche == "academic" for o in w.opportunities(7))   # 八小时内没有新题
    new = [o for o in w.opportunities(8) if o.niche == "academic"]
    assert new and new[0].id != opp.id

    w2 = World(5, WorldConfig())
    opp2 = next(o for o in w2.opportunities(0) if o.niche == "academic")
    assert w2.act(opp2.id, f"答案 {w2.research['answer']}", 0, judge_always).success
    assert not any(o.niche == "academic" for o in w2.opportunities(7))  # 答对以后也要等
    assert any(o.niche == "academic" for o in w2.opportunities(8))


def test_research_pays_five_per_difficulty():
    w = World(5, WorldConfig())
    opp = next(o for o in w.opportunities(0) if o.niche == "academic")
    assert opp.payload["reward"] == 5 * w.research["difficulty"]


def test_a_full_day_of_jobs_covers_the_rent_only_when_every_one_pays():
    """钱会紧（0.3.4）：一天里接下所有普通的活，六成付钱挣不回一天的房租，都付钱才够。
    （房租之外每天还有想事情的钱：c3 是 $0.14–0.35。）"""
    from adam.tools.sandbox import SANDBOX_USD_PER_ENERGY
    rent = WorldConfig().sandbox_rent_usd_per_day

    def per_day(paying):
        w, total, n = World(2, WorldConfig()), 0.0, 0
        for slot in range(24 * 30):
            for o in w.opportunities(slot):
                if o.id.startswith("job-") and o.legality == "legal":
                    n += 1
                    total += w.act(o.id, "认真写了", slot, lambda k, p, c: {"pay": n % 5 < paying, "comment": ""}).energy
        return total * SANDBOX_USD_PER_ENERGY / 30
    assert 0.6 * rent < per_day(3) < rent < per_day(5) < 1.6 * rent
