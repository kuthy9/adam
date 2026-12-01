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


def test_world_roundtrip():
    w = World(6, WorldConfig())
    w.opportunities(0)
    w2 = World.from_dict(w.to_dict(), WorldConfig())
    assert w2.research == w.research
