from adam.workspace import Candidate, bias, compete, slots


def test_slots_shrink_with_arousal_grow_when_calm():
    assert slots(0.1) == 9 and slots(0.3) == 7 and slots(0.5) == 7
    assert 4 <= slots(1.0) < slots(0.75) < 7
    assert slots(0.1, base=5) == 7
    assert all(slots(a / 20) >= slots((a + 1) / 20) for a in range(20))


def test_strongest_win_and_rest_are_off():
    cands = [Candidate("impulse", f"冲动{i}", i / 10) for i in range(1, 10)]
    out = compete(cands, 4)
    assert len(out) == 9
    assert [c.text for c in out if c.on] == ["冲动9", "冲动8", "冲动7", "冲动6"]
    assert all(not c.on for c in out[4:])


def test_message_always_on():
    cands = [Candidate("impulse", f"冲动{i}", 0.9) for i in range(6)] + [Candidate("message", "有人来信", 0.1)]
    out = compete(cands, 3)
    on = [c for c in out if c.on]
    assert len(on) == 3 and on[0].src == "message"


def test_at_most_three_memories():
    cands = [Candidate("memory", f"记忆{i}", 0.9 - i / 100) for i in range(6)] + [Candidate("concern", "心事", 0.2)]
    on = [c for c in compete(cands, 7) if c.on]
    assert sum(c.src == "memory" for c in on) == 3 and any(c.src == "concern" for c in on)
    wander = [Candidate("memory", f"记忆{i}", 0.9) for i in range(3)] + [Candidate("wander", "走神", 0.95)]
    assert sum(c.on for c in compete(wander, 7)) == 3      # 走神想起的也算记忆


def test_idle_stage_is_memory_concern_self():
    cands = [Candidate("wander", "很久以前的一件事", 0.25), Candidate("concern", "挂着的事", 0.3)]
    assert all(c.on for c in compete(cands, 7))
    assert compete([], 7) == []


def test_when_hot_the_near_gets_louder_and_the_far_fades():
    def cands():
        return [Candidate("impulse", "想挣点钱", 0.5), Candidate("world", "外面有变化", 0.5),
                Candidate("lesson", "我知道：别急", 0.6), Candidate("concern", "那个项目", 0.6),
                Candidate("wander", "很久以前", 0.3), Candidate("message", "消息", 1.0), Candidate("gut", "没底", 0.5),
                Candidate("memory", "上次", 0.5)]

    def sal(cs):
        return {c.src: round(c.salience, 3) for c in cs}

    cool, hot, wild = cands(), cands(), cands()
    bias(cool, 0.0)
    bias(hot, 1.0)
    bias(wild, 1.5)
    assert sal(cool) == sal(cands())
    assert sal(hot) == {"impulse": 0.7, "world": 0.7, "lesson": 0.3, "concern": 0.3, "wander": 0.15,
                        "message": 1.0, "gut": 0.5, "memory": 0.5}
    assert sal(wild)["impulse"] == 0.8 and sal(wild)["lesson"] == 0.15
    stage = [c.src for c in compete(hot, 4) if c.on]
    assert "lesson" not in stage and "concern" not in stage and "impulse" in stage   # 克制靠的东西不在场了
    loud = [Candidate("impulse", "得马上弄到钱", 0.9)]
    bias(loud, 1.5)
    assert loud[0].salience == 1.0                                                   # 再响也不超过 1
