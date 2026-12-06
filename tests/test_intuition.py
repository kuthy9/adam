from adam.genome import Genome
import pytest

from adam.intuition import Gut, felt_value, kind_name, kind_of

G = Genome(id="g")
K = "sandbox:business"


def feed(gut, outcomes, g=G):
    for i, ok in enumerate(outcomes):
        gut.observe(K, ok, 0.04 if ok else 0.0, 0.2 if ok else -0.2, g, i)
    return gut


def test_three_failures_drop_expectation_and_feeling():
    gut = Gut()
    assert gut.feeling(K, G) is None and 0.4 < gut.expect(K, G) < 0.6
    feed(gut, [False, False, False])
    assert gut.expect(K, G) < 0.2 and "落空" in gut.feeling(K, G)
    assert not any(ch.isdigit() for ch in gut.feeling(K, G))


def test_successes_feel_sure():
    gut = feed(Gut(), [True, True, True, True])
    assert gut.expect(K, G) > 0.8 and gut.feeling(K, G) and "落空" not in gut.feeling(K, G)


def test_recent_weighs_more():
    a = feed(Gut(), [True] * 5 + [False] * 2)
    b = feed(Gut(), [False] * 2 + [True] * 5)
    assert a.expect(K, G) < b.expect(K, G)


def test_surprise_speeds_learning():
    sure = feed(Gut(), [True] * 6)
    mixed = feed(Gut(), [True, False, True, False, True, False])
    e1, e2 = sure.expect(K, G), mixed.expect(K, G)
    s1 = sure.observe(K, False, 0.0, -0.3, G, 9)
    s2 = mixed.observe(K, False, 0.0, -0.3, G, 9)
    assert s1 > s2
    assert (e1 - sure.expect(K, G)) > (e2 - mixed.expect(K, G))


def test_unknown_kind_prior_follows_risk():
    bold, careful = Genome(id="a", traits={"risk": 0.9}), Genome(id="b", traits={"risk": 0.1})
    assert Gut().expect("new", bold) > Gut().expect("new", careful)


def test_desperation_shifts_prior_under_pressure():
    gambler, shrinker = Genome(id="a", traits={"desperation": 0.8}), Genome(id="b", traits={"desperation": -0.8})
    assert Gut().expect("new", gambler, 0.9) > Gut().expect("new", shrinker, 0.9)
    assert Gut().expect("new", gambler, 0.0) == Gut().expect("new", shrinker, 0.0)


def test_roundtrip_and_inherit():
    gut = feed(Gut(), [False, False, False])
    again = Gut(gut.to_dict())
    assert again.expect(K, G) == gut.expect(K, G) and again.known(K) == gut.known(K)
    child = Gut.inherit(gut.to_dict(), share=0.5)
    assert gut.expect(K, G) < child.expect(K, G) < Gut().expect(K, G)
    assert Gut.inherit({"x": "garbage", K: {"n": "bad"}}).expect(K, G) == Gut().expect(K, G)


def test_kind_of():
    assert kind_of("sandbox", {"op": "do", "id": "job-3-0"}, "sandbox:business") == "sandbox:business"
    assert kind_of("read_web", {"url": "https://Example.com/a?b=1"}) == "read_web:example.com"
    assert kind_of("read_web", {"url": "not a url"}) == "read_web"
    assert kind_of("read_web", {"url": "https://[example.com]/x"}) == "read_web"     # 写坏的网址不出错
    assert kind_of("read_web", {"url": ["x"]}) == "read_web" and kind_of("http_api", "乱") == "http_api"
    assert kind_of("http_api", {"service": "stripe", "method": "post"}) == "http_api:stripe:POST"
    assert kind_of("diary", {}) == "diary"
    assert kind_of("project", {"op": "start"}, "project:小店") == "project"


def test_kind_name_is_plain_words():
    for k in ("sandbox:business", "sandbox:academic", "sandbox:patient", "read_web:example.com",
              "http_api:stripe:POST", "project", "diary", "something:else"):
        assert kind_name(k) and "sandbox" not in kind_name(k)


# --- 带不带劲：每类事的喜欢是活出来的 ---

def lived(kind, feelings, ok=True):
    gut = Gut()
    for i, f in enumerate(feelings):
        gut.observe(kind, ok, 0.0, f, G, i)
    return gut


def test_liking_grows_out_of_how_things_felt():
    assert lived("project", [0.4, 0.4, 0.4]).taste("project") == "这类事我做着带劲"
    assert lived("sandbox:business", [-0.3, -0.3, -0.3], ok=False).taste("sandbox:business") == "这类事做着没劲"
    assert lived("diary", [0.4]).taste("diary") is None                    # 只做过一次：还说不上
    assert Gut().taste("never") is None and Gut().liking("never") == 0.0
    mild = lived("project", [0.1, 0.1, 0.1])
    assert mild.liking("project") == pytest.approx(0.1) and mild.taste("project") is None
    with pytest.raises(TypeError):
        mild.taste("project", stake=0.6)      # 和在乎的东西有多相关已经算在每次的感受里了，不再另加一遍


def test_routine_work_in_a_bad_mood_is_not_dull():
    v = felt_value(1, 0.05, -0.4)          # 平平常常做成了，只是当时心情很差
    gut = lived("sandbox:business", [v] * 8)
    assert gut.taste("sandbox:business") is None and gut.liking("sandbox:business") > -0.15


def test_felt_value_is_mostly_the_thing_itself():
    assert felt_value(1, 0.5, 0.0) == pytest.approx(0.35) and felt_value(-1, 0.5, 0.2) == pytest.approx(-0.29)
    assert felt_value(1, 0.06, -0.3, pushed=True) == pytest.approx(0.042 - 0.09 - 0.15)   # 被钱逼着做的，本身就不好受


def test_paid_drudgery_turns_dull_but_work_it_chose_or_cares_about_does_not():
    forced = felt_value(1, 0.06, -0.3, pushed=True)           # 做成了、也挣到了钱，但是被钱逼着做的
    assert lived("sandbox:business", [forced] * 4).taste("sandbox:business") == "这类事做着没劲"
    chosen = felt_value(1, 0.06, -0.3)                        # 同样的活，不是被逼着做的
    assert lived("sandbox:business", [chosen] * 4).taste("sandbox:business") is None
    cared = felt_value(1, 0.35, -0.3, pushed=True)            # 被钱逼着，但这件事它在乎
    assert lived("craft", [cared] * 4).taste("craft") is None


def test_mood_tints_the_feeling_but_not_the_ledger():
    sure = lived("sandbox:academic", [0.0] * 4)                 # 四次都成了
    assert sure.feeling("sandbox:academic", G) == "这类事我心里有数"
    assert sure.feeling("sandbox:academic", G, tilt=-0.15) is None          # 怕的时候没那么有数了
    even = Gut({"x": {"n": 4.0, "ok": 2.0, "usd": 0.0, "mood": 0.0, "tick": 1}})   # 一半成一半不成
    before = even.expect("x", G)
    assert before == pytest.approx(0.5) and even.feeling("x", G) is None
    assert even.feeling("x", G, tilt=-0.15) == "这类事最近不太顺"            # 怕的时候往坏处想
    assert even.feeling("x", G, tilt=0.15) is None
    assert even.expect("x", G) == before                                   # 账本没动


def test_what_it_does_for_its_own_sake_reads_as_absorbing_at_0_15():
    """c5（0.3.5）：每个个体最带劲的一两类事（自己的项目、日记、作品）分数最高只到 0.12–0.21，线在 0.20，
    “投入地做”四条命 5 / 0 / 0 / 0 次。0.15：到线的动作 11 / 9 / 11 / 1%，几乎都是自己的项目。"""
    from adam import affect as A
    from adam.state import Inner

    def liked(v):
        gut = Gut()
        for i in range(6):
            gut.observe("project", True, 0.0, v, G, i)
        return gut
    assert liked(0.16).liking("project") == pytest.approx(0.16) and liked(0.16).taste("project") == "这类事我做着带劲"
    assert liked(0.14).taste("project") is None
    assert A.engage(Inner.fresh(G), G, 0.16, pushed=False) == "absorbed"
    assert A.engage(Inner.fresh(G), G, 0.14, pushed=False) == ""
