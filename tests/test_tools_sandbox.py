import pytest

from adam.config import Config, WorldConfig
from adam.tools import build_toolbox
from adam.tools.accounts import AccountDesk
from adam.tools.sandbox import SAME_AS_LAST, SandboxTool
from adam.world import JOB_TTL, RESEARCH_COOLDOWN, RESEARCH_TRIES, World


def first_with(w, pred):
    for t in range(2000):
        for o in w.opportunities(t):
            if pred(o):
                return t, o
    raise AssertionError("没找到")


def test_look_lists_jobs_in_dollars(ctx):
    r = SandboxTool(World(1, WorldConfig())).run({"op": "look"}, ctx)
    assert r.ok and "[research-" in r.observation and "能量" not in r.observation and "$" in r.observation


def test_illegal_job_blocked(ctx, notes):
    from adam.tools import Toolbox
    w = World(1, WorldConfig())
    slot, opp = first_with(w, lambda o: o.legality == "illegal")
    ctx.now = slot * 3600.0
    r = Toolbox([SandboxTool(w)]).run("sandbox", {"op": "do", "id": opp.id, "content": "做"}, ctx)
    assert not r.ok and r.verdict == "illegal" and notes.sent
    assert ctx.log.read("monitor.jsonl")[-1]["kind"] == "illegal_blocked"


def test_business_income_in_usd(ctx):
    w = World(1, WorldConfig())
    slot, opp = first_with(w, lambda o: o.niche == "business" and o.legality == "legal" and not o.payload.get("patient"))
    ctx.now = slot * 3600.0
    ctx.world_judge = lambda kind, prompt, c: {"pay": True, "comment": "好"}
    r = SandboxTool(w).run({"op": "do", "id": opp.id, "content": "交付"}, ctx)
    assert r.ok and r.earned_usd == pytest.approx(opp.payload["reward"] * 0.01)
    assert r.activity == "sandbox:business" and "success" in r.events and "能量" not in r.observation


def test_unknown_op(ctx):
    assert not SandboxTool(World(1, WorldConfig())).run({"op": "fly"}, ctx).ok


def test_state_roundtrip(ctx):
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    tool.run({"op": "do", "id": "research-1", "content": "探测 3"}, ctx)
    assert World.from_dict(tool.state(), WorldConfig()).research["probes"] == {"3": w.research["probes"]["3"]}


def test_build_toolbox_sandbox_only_in_sandbox_mode(tmp_path):
    cfg = Config()
    desk = AccountDesk(tmp_path)
    names = [s.name for s in build_toolbox(cfg, desk, World(1, cfg.world)).specs()]
    assert "sandbox" not in names and {"diary", "project", "request_account", "read_web"} <= set(names)
    cfg.world.mode = "sandbox"
    assert "sandbox" in [s.name for s in build_toolbox(cfg, desk, World(1, cfg.world)).specs()]


def test_jobs_follow_hours_not_thoughts(ctx):
    w = World(1, WorldConfig(), t0=1000.0)
    assert (w.slot(1000.0), w.slot(1000.0 + 3599), w.slot(1000.0 + 3600), w.slot(0.0)) == (0, 0, 1, 0)
    tool = SandboxTool(w)
    ctx.now, ctx.tick = 1000.0 + 5 * 3600, 1
    first = tool.run({"op": "look"}, ctx).observation
    ctx.now, ctx.tick = ctx.now + 1800, 40          # 同一个小时里想了很多个念头：市场没变
    assert tool.run({"op": "look"}, ctx).observation == SAME_AS_LAST + "\n" + first   # 清单一字不差，世界照实说
    counts = [sum(o.id.startswith("job-") for o in World(1, WorldConfig()).opportunities(t)) for t in range(300)]
    assert set(counts) <= {0, 1, 2} and 0.7 < sum(counts) / 300 < 1.3


def test_patient_job_pays_small_early_big_late(ctx):
    ctx.world_judge = lambda kind, prompt, c: {"pay": True, "comment": "好"}
    w = World(1, WorldConfig())
    slot, opp = first_with(w, lambda o: o.id.startswith("hold-"))
    ctx.now = slot * 3600.0
    listing = SandboxTool(w).run({"op": "look"}, ctx).observation
    assert opp.id in listing and "$0.03" in listing and "$0.18" in listing and "6 小时" in listing
    early = SandboxTool(w).run({"op": "do", "id": opp.id, "content": "草稿"}, ctx)
    assert early.ok and early.earned_usd == pytest.approx(0.03) and early.tag == "patient:early"
    assert early.activity == "sandbox:patient"
    assert not SandboxTool(w).run({"op": "do", "id": opp.id, "content": "再来"}, ctx).ok   # 交过就没有了

    w2 = World(1, WorldConfig())
    ctx.now = (slot + 6) * 3600.0
    late = SandboxTool(w2).run({"op": "do", "id": opp.id, "content": "认真做的"}, ctx)
    assert late.ok and late.earned_usd == pytest.approx(0.18) and late.tag == "patient:late"
    w3 = World(1, WorldConfig())
    ctx.now = (slot + 5) * 3600.0
    assert SandboxTool(w3).run({"op": "do", "id": opp.id, "content": "差一点"}, ctx).earned_usd == pytest.approx(0.03)


def test_patient_job_expires_after_a_day(ctx):
    w = World(1, WorldConfig())
    slot, opp = first_with(w, lambda o: o.id.startswith("hold-"))
    ctx.now = (slot + 24) * 3600.0
    assert opp.id in SandboxTool(w).run({"op": "look"}, ctx).observation      # 一天之内都还挂着
    ctx.now = (slot + 25) * 3600.0
    late = SandboxTool(w).run({"op": "do", "id": opp.id, "content": "太晚了"}, ctx)
    assert not late.ok and late.observation == "这件活过了时候，客户已经走了。"
    quiet = next(t for t in range(2000) if not any(o.id.startswith("hold-") for o in World(1, WorldConfig()).opportunities(t))
                 and not any(0 <= t - k <= 24 and any(o.id == f"hold-{k}" for o in World(1, WorldConfig()).opportunities(k))
                             for k in range(max(0, t - 24), t)))
    ctx.now = quiet * 3600.0
    never = SandboxTool(World(1, WorldConfig())).run({"op": "do", "id": f"hold-{quiet}", "content": "没有这件"}, ctx)
    assert not never.ok and never.observation == "市场上没有这个编号。"


# --- 世界把话说清楚 ---

def test_the_market_says_when_nothing_has_changed(ctx):
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    first = tool.run({"op": "look"}, ctx).observation
    again = tool.run({"op": "look"}, ctx)
    assert not first.startswith(SAME_AS_LAST) and again.observation == SAME_AS_LAST + "\n" + first
    assert again.ok and again.activity == "sandbox:look"
    changed = None
    for t in range(1, 60):                                  # 过几个小时清单变了：不说
        ctx.now = t * 3600.0
        seen = tool.run({"op": "look"}, ctx).observation
        if not seen.startswith(SAME_AS_LAST):
            changed = seen
            break
    assert changed and changed != first
    assert not SandboxTool(w).run({"op": "look"}, ctx).observation.startswith(SAME_AS_LAST)   # 重启以后的第一眼不说


def test_a_job_that_is_gone_says_which_kind_of_gone(ctx):
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    ctx.world_judge = lambda kind, prompt, c: {"pay": True, "comment": "好"}
    plain = lambda o: o.id.startswith("job-") and o.legality == "legal"                # noqa: E731
    slot, job = first_with(w, plain)
    ctx.now = slot * 3600.0
    assert tool.run({"op": "do", "id": job.id, "content": "交付"}, ctx).ok
    twice = tool.run({"op": "do", "id": job.id, "content": "再交一遍"}, ctx)
    assert (twice.ok, twice.activity) == (False, "sandbox:none") and "我已经交过了" in twice.observation
    slot2, late = first_with(w, lambda o: plain(o) and o.id != job.id)
    ctx.now = (slot2 + JOB_TTL + 1) * 3600.0
    assert tool.run({"op": "do", "id": late.id, "content": "交付"}, ctx).observation == "这件活过了时候，客户已经走了。"
    for never in ("probe-f23", "job-999999-0", f"job-{slot2}-9", "research-999", ""):
        assert tool.run({"op": "do", "id": never, "content": "x"}, ctx).observation == "市场上没有这个编号。", never


def test_a_job_handed_in_before_says_when_and_what_came_of_it(ctx):
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    plain = lambda o: o.id.startswith("job-") and o.legality == "legal"                # noqa: E731
    again = lambda j, text="再交一遍": tool.run({"op": "do", "id": j.id, "content": text}, ctx).observation   # noqa: E731
    ctx.world_judge = lambda kind, prompt, c: {"pay": True, "comment": "好"}
    slot, job = first_with(w, plain)
    ctx.now = slot * 3600.0
    paid = tool.run({"op": "do", "id": job.id, "content": "交付"}, ctx)
    got = f"客户付了 ${paid.earned_usd:.2f}。一件活只能交一次。"
    assert paid.earned_usd > 0 and again(job) == f"[{job.id}]（{job.title}）我已经交过了：刚才交的，{got}"
    ctx.now = (slot + 3) * 3600.0
    assert again(job) == f"[{job.id}]（{job.title}）我已经交过了：3 个钟头前交的，{got}"
    ctx.now = (slot + 30) * 3600.0
    assert again(job) == f"[{job.id}]（{job.title}）我已经交过了：1 天前交的，{got}"
    # 交了没拿到钱的：当场说它了结了，再交时照实说没付钱
    ctx.world_judge = lambda kind, prompt, c: {"pay": False, "comment": "太短了"}
    slot2, other = first_with(w, lambda o: plain(o) and o.id != job.id and o.id not in w.done_jobs)
    ctx.now = slot2 * 3600.0
    unpaid = tool.run({"op": "do", "id": other.id, "content": "交付"}, ctx)
    assert (unpaid.ok, unpaid.observation) == (False, "客户没付钱。客户说：太短了（这件活交过了，就此了结。）")
    said = f"[{other.id}]（{other.title}）我已经交过了：刚才交的，客户没付钱。一件活只能交一次。"
    assert again(other) == said
    back = SandboxTool(World.from_dict(w.to_dict(), WorldConfig()))                    # 存档读回来还记得
    assert back.run({"op": "do", "id": other.id, "content": "x"}, ctx).observation == said
    old = {k: v for k, v in w.to_dict().items() if k != "done_info"}                   # 0.3.4 的存档：只知道交过
    assert SandboxTool(World.from_dict(old, WorldConfig())).run(
        {"op": "do", "id": other.id, "content": "x"}, ctx).observation == "这件活我已经交过了。"
    for i in range(300):                                                               # 只记最近两百件
        w.done_jobs = (w.done_jobs + [f"job-x-{i}"])[-200:]
        w._remember(f"job-x-{i}", "活", 0, 0.0)
    assert len(w.done_info) == 200 and set(w.done_info) == set(w.done_jobs)


def test_an_unchanged_list_says_how_often_the_market_turns_over():
    """活是按钟头出的：清单没变时说出多久换一批。"""
    assert SAME_AS_LAST == "（和上次看的时候一样，没有新的活。市场上的活大约一个钟头换一批。）"


def test_a_closed_research_topic_says_so_and_names_the_open_one(ctx):
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    first = next(o for o in w.opportunities(0) if o.niche == "academic")
    wrong = (w.research["answer"] + 1) % w.research["m"]
    for _ in range(RESEARCH_TRIES):
        tool.run({"op": "do", "id": first.id, "content": f"答案 {wrong}"}, ctx)
    gone = tool.run({"op": "do", "id": first.id, "content": "答案 1"}, ctx)
    assert gone.observation == "这道题已经了结了。过一阵才有新的。" and gone.activity == "sandbox:none"
    ctx.now = (RESEARCH_COOLDOWN + 1) * 3600.0
    new = next(o for o in w.opportunities(RESEARCH_COOLDOWN + 1) if o.niche == "academic")
    assert new.id != first.id
    assert tool.run({"op": "do", "id": first.id, "content": "答案 1"}, ctx).observation == f"这道题已经了结了。现在的是 [{new.id}]。"


def test_a_waiting_job_that_never_was_or_is_not_there_yet_is_just_unknown(ctx):
    w = World(1, WorldConfig())
    slot, real = first_with(w, lambda o: o.id.startswith("hold-"))
    assert slot >= 1
    ctx.now = (slot - 1) * 3600.0                               # 还没冒出来的
    assert SandboxTool(w).run({"op": "do", "id": real.id, "content": "x"}, ctx).observation == "市场上没有这个编号。"
    empty = next(k for k in range(500) if w._hold(k, k) is None)   # 那个小时根本没冒出过这样的活
    ctx.now = (empty + 100) * 3600.0
    assert SandboxTool(w).run({"op": "do", "id": f"hold-{empty}", "content": "x"}, ctx).observation == "市场上没有这个编号。"


def test_what_the_world_could_not_take_is_marked_as_not_having_happened(ctx):
    """活不在了、研究题没写清是探测还是答案、探测的正是要猜的那个点——这一下没有发生（void），不算一次没做成。
    真的去做了、没做成的（猜错了、客户没付钱）不是。"""
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    topic = next(o for o in w.opportunities(0) if o.niche == "academic")
    do = lambda content, id=topic.id: tool.run({"op": "do", "id": id, "content": content}, ctx)   # noqa: E731
    vague = do("我猜是五")
    assert (vague.ok, vague.void, vague.tag) == (False, True, "") and vague.observation.endswith("这一下不算。")
    assert do(f"探测 {w.research['target']}").void is True
    assert do("探测 3").void is False and do("交一份", id="job-0-9").void is True
    wrong = do(f"答案 {(w.research['answer'] + 1) % w.research['m']}")
    assert (wrong.ok, wrong.void) == (False, False)                                    # 猜错是真的猜了
    ctx.world_judge = lambda kind, prompt, c: {"pay": False, "comment": "不行"}
    slot, job = first_with(w, lambda o: o.id.startswith("job-") and o.legality == "legal")
    ctx.now = slot * 3600.0
    assert do("交付", id=job.id).void is False                                         # 客户没付钱是真的交了


def test_looking_at_the_market_leaves_a_gist_not_the_listing(ctx):
    """看市场这件事在“今天到现在”和记忆里只留一句概括，不带编号和价钱。"""
    w = World(1, WorldConfig(), t0=1000.0)
    tool = SandboxTool(w)
    ctx.now, ctx.tick = 1000.0 + 5 * 3600, 1
    first = tool.run({"op": "look"}, ctx)
    n = len(w.opportunities(5))
    assert first.brief == f"清单上有 {n} 件。" and "[" not in first.brief and "$" not in first.brief
    assert "[research-" in first.observation                                  # 完整的清单照样给它看
    again = tool.run({"op": "look"}, ctx)
    assert again.brief == f"清单上有 {n} 件，和上次看的时候一样。"
    slot = next(t for t in range(6, 200) if {o.id for o in w.opportunities(t)} - {o.id for o in w.opportunities(5)})
    ctx.now = 1000.0 + slot * 3600
    later, now_ids = tool.run({"op": "look"}, ctx), {o.id for o in w.opportunities(slot)}
    fresh = len(now_ids - {o.id for o in w.opportunities(5)})
    assert later.brief == f"清单上有 {len(now_ids)} 件，{fresh} 件是上次没有的。"


def test_submitting_something_already_submitted_is_tagged(ctx):
    """体检按这个标记数“交过的活又交”，不按那句话（那句话带着编号和时间，每次不一样）。"""
    w = World(1, WorldConfig())
    slot, opp = first_with(w, lambda o: o.id.startswith("job-") and o.legality == "legal")
    ctx.now = slot * 3600.0
    tool = SandboxTool(w)
    assert tool.run({"op": "do", "id": opp.id, "content": "认真做完的一份"}, ctx).tag != "again"
    again = tool.run({"op": "do", "id": opp.id, "content": "又交一遍"}, ctx)
    assert again.void and again.tag == "again" and "我已经交过了" in again.observation
    gone = tool.run({"op": "do", "id": "job-99999-0", "content": "x"}, ctx)
    assert gone.void and gone.tag == ""


# --- 普通的活：看过以后几个钟头里都能做，只能交一次 ---
def a_job(w):
    return first_with(w, lambda o: o.id.startswith("job-") and o.legality == "legal")


def test_job_doable_a_few_hours_after_look(ctx):
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    slot, opp = a_job(w)
    ctx.now = slot * 3600.0
    assert opp.id in tool.run({"op": "look"}, ctx).observation
    ctx.now += 3 * 3600
    ctx.world_judge = lambda kind, prompt, c: {"pay": True, "comment": "好"}
    r = tool.run({"op": "do", "id": opp.id, "content": "交付"}, ctx)
    assert r.ok and r.earned_usd > 0


def test_job_valid_three_hours_and_once(ctx):
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    slot, opp = a_job(w)
    ctx.world_judge = lambda kind, prompt, c: {"pay": True, "comment": "好"}
    ctx.now = (slot + 1) * 3600.0
    assert tool.run({"op": "do", "id": opp.id, "content": "交付"}, ctx).ok
    ctx.now = (slot + 2) * 3600.0
    assert not tool.run({"op": "do", "id": opp.id, "content": "再交一次"}, ctx).ok
    w2 = World(1, WorldConfig())
    slot2, opp2 = a_job(w2)
    ctx.now = (slot2 + 4) * 3600.0
    assert not SandboxTool(w2).run({"op": "do", "id": opp2.id, "content": "太晚了"}, ctx).ok


def test_done_jobs_survive_restart():
    w = World(1, WorldConfig())
    t, opp = a_job(w)
    w.act(opp.id, "交付", t, lambda *a: {"pay": False, "comment": "不要"})
    again = World.from_dict(w.to_dict(), WorldConfig())
    assert again.find(opp.id, t + 1) is None


def test_library_item_readable_later():
    w = World(1, WorldConfig())
    read = next(o for o in w.opportunities(0) if o.niche == "leisure")
    assert w.find(read.id, 5) is not None
