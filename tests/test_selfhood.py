from adam.config import SelfConfig
from adam.genome import Genome
from adam.selfhood import Self

G = Genome(id="g")


def test_value_needs_two_sleeps_or_a_verified_cost():
    s = Self()
    assert s.propose_value("不骗人", day=1) == "candidate" and s.values == []
    assert s.propose_value("不骗人", day=1) == "candidate"      # 同一次睡眠里说两遍不算两次
    assert s.propose_value("不骗人。", day=2) == "promoted"      # 第二次睡眠又出现
    assert [v.text for v in s.values] == ["不骗人"] and s.candidates == []
    assert s.propose_value("做自己的作品", day=2, costly=True) == "promoted"  # 为它付过代价：一次就算
    assert s.propose_value("不骗人", day=3) == "reinforced"


def test_values_capped_at_five_weakest_out():
    s = Self(cfg=SelfConfig(max_values=5))
    for text in ("不骗人", "做自己的作品", "把接下的活干完", "留够钱再冒险", "多看没见过的东西"):
        s.propose_value(text, day=1, costly=True)
    for i in (0, 1, 2, 3):
        s.propose_value(s.values[i].text, day=2)
    weakest = s.values[4].text
    assert s.propose_value("累了就睡", day=3, costly=True) == "promoted"
    assert len(s.values) == 5 and weakest not in [v.text for v in s.values]


def test_value_fades_when_not_lived():
    s = Self()
    s.propose_value("不骗人", day=1, costly=True)
    gone = []
    for day in range(2, 40):
        gone += s.fade_values(day)
    assert gone == ["不骗人"] and s.values == []
    keep = Self()
    keep.propose_value("不骗人", day=1, costly=True)
    for day in range(2, 40):
        keep.propose_value("不骗人", day=day)
        assert keep.fade_values(day) == []
    assert keep.values[0].weight <= 1.0


def test_cost_adds_weight():
    s = Self()
    s.propose_value("甲这件事", day=1, costly=True)
    s.propose_value("乙那件事完全不同", day=1, costly=True)
    s.propose_value("甲这件事", day=2, costly=True)
    s.propose_value("乙那件事完全不同", day=2)
    a, b = s.values
    assert a.weight > b.weight and a.cost == 2 and b.cost == 1


def test_same_as_points_at_numbered_item():
    s = Self()
    s.propose_value("不骗人", day=1)
    assert s.numbered() == ["不骗人"]
    assert s.propose_value("对客户说实话", day=2, same_as=1) == "promoted"
    assert s.values[0].text == "不骗人"
    assert s.propose_value("换个编号", day=3, same_as=99) == "candidate"


def test_failed_act_becomes_concern_and_success_resolves_it():
    s = Self()
    c = s.open_concern("没做成：给奶茶店写广告语", "sandbox:business", 0.5, "interrupted", 3)
    assert s.hot()[0] is c and c.status == "open"
    closed = s.resolve("sandbox:business")
    assert closed == [c] and c.status == "done" and s.hot() == []
    assert s.resolve("sandbox:business") == []


def test_same_kind_reheats_not_duplicates():
    s = Self()
    s.open_concern("没做成：研究题", "sandbox:academic", 0.4, "interrupted", 1)
    c = s.open_concern("没做成：研究题，又猜错了", "sandbox:academic", 0.4, "interrupted", 2)
    assert len(s.concerns) == 1 and c.heat == 0.4 and "又猜错" in c.text    # 0.3.5：又没做成，不因此更热
    s.open_concern("想给明天留的话", "", 0.6, "carried", 3)
    s.open_concern("另一件要带到明天的事", "", 0.6, "carried", 3)
    assert len(s.concerns) == 3                     # 没有类别的心事按文字分


def test_obsession_slows_cooling_and_cold_ones_fade():
    stubborn, loose = Genome(id="a", traits={"obsession": 0.9}), Genome(id="b", traits={"obsession": 0.1})
    a, b = Self(), Self()
    for s in (a, b):
        s.open_concern("没做成：研究题", "sandbox:academic", 0.6, "interrupted", 1)
    assert a.cool(5.0, stubborn) == [] and b.cool(5.0, loose) == []
    assert a.concerns[0].heat > b.concerns[0].heat
    faded = []
    for _ in range(40):
        faded += b.cool(6.0, loose)
    assert [c.status for c in faded] == ["faded"] and b.concerns == []
    huge = Self()
    huge.open_concern("x", "k", 0.9, "interrupted", 1)
    huge.cool(10_000.0, stubborn)                   # 机器停了很久：一次最多按一天算
    assert huge.concerns and huge.concerns[0].heat > 0.08


def test_drop_by_cue():
    s = Self()
    s.open_concern("没做成：研究题", "sandbox:academic", 0.7, "interrupted", 1)
    c = s.open_concern("没做成：给奶茶店写广告语", "sandbox:business", 0.5, "interrupted", 2)
    assert s.drop("毫不相干的东西") is None
    assert s.drop("奶茶店的广告语") is c and c.status == "dropped" and len(s.concerns) == 1
    assert s.drop("②") is None and s.drop("99") is None and s.drop("0") is None   # 奇怪的编号不出错
    assert s.drop("1").kind == "sandbox:academic"   # 也可以说第几件


def test_failing_the_same_kind_again_takes_the_larger_heat():
    """心事的热度看这件事有多大感觉，不看它发生了几次（c4：按次数加的热度把心事顶在 1.0）。"""
    s = Self()
    for tick, heat in enumerate((0.36, 0.36, 0.6, 0.36, 0.36), 1):
        c = s.open_concern(f"没做成：读网页（第 {tick} 回）", "read_web", heat, "interrupted", tick)
    assert len(s.concerns) == 1 and c.heat == 0.6 and "第 5 回" in c.text
    for tick in range(6, 40):                       # 没感觉的失败再来多少回，也不会更热
        s.open_concern("没做成：读网页", "read_web", 0.357, "interrupted", tick)
    assert s.concerns[0].heat == 0.6


def test_a_project_touched_many_times_does_not_keep_heating_up():
    """c4：项目每动一次热度加 0.1，一小时只退 4–6%，它一小时动几十下——55–86% 的时刻顶在 0.95 以上。
    动一下回到 0.6：比上台的线（0.5）高一点，刚动过的项目在心上留几个钟头，再退下去。"""
    s = Self()
    proj = [{"name": "小店", "goal": "卖手写卡片", "status": "open", "updated_tick": 1, "notes": []}]
    s.sync_projects(proj, 1)
    for tick in range(2, 22):                       # 连着二十个念头都在动它
        proj[0]["updated_tick"] = tick
        s.sync_projects(proj, tick)
    c = s.concerns[0]
    assert c.heat == 0.6
    s.cool(1.0, G)
    assert 0.5 < c.heat < 0.6                       # 一个钟头以后还在心上
    for _ in range(50):
        s.cool(6.0, G)
    assert c.heat == 0.3                            # 很久没动：淡到底
    proj[0]["updated_tick"] = 30
    s.sync_projects(proj, 30)
    assert c.heat == 0.6                            # 动一下，回到 0.6
    c.heat = 0.8                                    # 别的缘故更热的时候，动一下不会把它降下来
    proj[0]["updated_tick"] = 31
    s.sync_projects(proj, 31)
    assert c.heat == 0.8


def test_projects_are_long_concerns():
    s = Self()
    proj = [{"name": "小店", "goal": "卖手写卡片", "status": "open", "updated_tick": 1, "notes": []}]
    assert s.sync_projects(proj, 1) == []
    c = s.concerns[0]
    assert c.source == "project" and "小店" in c.text
    for _ in range(50):
        s.cool(6.0, G)
    assert s.concerns == [c] and c.heat >= 0.3      # 项目是长期的心事，不会自己淡掉
    s.sync_projects(proj, 5)
    assert len(s.concerns) == 1
    closed = s.sync_projects([], 9)
    assert closed == [c] and s.concerns == []


def test_stake_follows_values_and_hot_concerns():
    s = Self()
    assert s.stake("随便什么") == 0.0
    s.propose_value("做自己的作品", day=1, costly=True)
    s.propose_value("做自己的作品", day=2, costly=True)
    assert s.stake("我想做一件自己的作品") > 0.3 > 0.1 > s.stake("去读一篇网页")
    s.open_concern("没做成：研究题猜错了", "sandbox:academic", 0.9, "interrupted", 1)
    assert s.stake("再试一次研究题") > 0.2


def test_today_is_bounded_and_resets_with_yesterday_line():
    s = Self()
    for i in range(30):
        s.note_today(f"第{i}件事")
    assert len(s.today) <= 12 and s.today[-1] == "第29件事"
    s.new_day("昨天我一直在写东西")
    assert s.today == ["（昨天）昨天我一直在写东西"]
    for i in range(30):
        s.note_today(f"新{i}")
    assert s.today[0].startswith("（昨天）") and len(s.today) <= 12
    s.new_day("")
    assert s.today == []


def test_roundtrip():
    s = Self()
    s.propose_value("不骗人", day=1, costly=True)
    s.propose_value("候选的一条", day=1)
    s.open_concern("没做成：研究题", "sandbox:academic", 0.6, "interrupted", 4)
    s.note_today("上午做了件事")
    again = Self(s.to_dict())
    assert again.to_dict() == s.to_dict()
    c = again.open_concern("新的", "x", 0.5, "interrupted", 5)
    assert c.id not in [x.id for x in s.concerns]
    assert Self({"values": "garbage", "concerns": [{"bad": 1}]}).values == []


def test_the_same_line_twice_in_a_row_is_kept_once_with_a_count():
    """c5：一天看市场三四十次，“今天到现在”的 12 条里好几条是同一句。连着一样的只留一条，标上次数。"""
    s = Self()
    s.note_today("去小市场看看：清单上有 5 件，和上次看的时候一样。")
    s.note_today("去小市场看看：清单上有 5 件，和上次看的时候一样。")
    assert s.today == ["去小市场看看：清单上有 5 件，和上次看的时候一样。（2 次）"]
    s.note_today("去小市场看看：清单上有 5 件，和上次看的时候一样。")
    assert s.today == ["去小市场看看：清单上有 5 件，和上次看的时候一样。（3 次）"]
    s.note_today("写日记：我写下了。")
    s.note_today("去小市场看看：清单上有 5 件，和上次看的时候一样。")       # 中间隔了别的事：另起一条
    assert len(s.today) == 3 and s.today[-1].endswith("一样。")
    assert Self(s.to_dict()).today == s.today

