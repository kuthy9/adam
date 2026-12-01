from adam.interest import InterestTracker


def test_learning_progress_raises_interest():
    t = InterestTracker()
    for i, err in enumerate([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]):
        t.observe("academic", err, tick=i)
    assert t.value("academic") > 0.5
    assert t.phase("academic") >= 3


def test_flat_error_bores():
    t = InterestTracker()
    t.observe("business", 0.5, tick=0)
    first = t.value("business")
    for i in range(1, 20):
        t.observe("business", 0.5, tick=i)
    assert t.value("business") < first


def test_unused_interest_decays():
    t = InterestTracker()
    for i, err in enumerate([0.9, 0.7, 0.5, 0.3]):
        t.observe("creative", err, tick=i)
    before = t.value("creative")
    for tick in range(5, 205):
        t.decay(tick)
    assert t.value("creative") < before


def test_roundtrip_and_top():
    t = InterestTracker()
    t.observe("a", 0.9, 0)
    t.observe("a", 0.2, 1)
    t.observe("b", 0.5, 0)
    t2 = InterestTracker.from_dict(t.to_dict())
    assert t2.top(1)[0][0] == "a"
