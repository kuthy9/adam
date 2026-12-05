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


# --- 0.3.4：世界把话说清楚 ---

def test_the_market_says_when_nothing_has_changed(ctx):
    """c3：看一眼市场 729 / 2,041 / 743 / 1,177 次，清单有 57–83% 和上一次看到的一字不差。"""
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
    """c3：“这件事已经不在了”683 次，一半是题了结了还去答，三分之一强是交过的活又交一遍。"""
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    ctx.world_judge = lambda kind, prompt, c: {"pay": True, "comment": "好"}
    plain = lambda o: o.id.startswith("job-") and o.legality == "legal"                # noqa: E731
    slot, job = first_with(w, plain)
    ctx.now = slot * 3600.0
    assert tool.run({"op": "do", "id": job.id, "content": "交付"}, ctx).ok
    twice = tool.run({"op": "do", "id": job.id, "content": "再交一遍"}, ctx)
    assert (twice.ok, twice.observation, twice.activity) == (False, "这件活我已经交过了。", "sandbox:none")
    slot2, late = first_with(w, lambda o: plain(o) and o.id != job.id)
    ctx.now = (slot2 + JOB_TTL + 1) * 3600.0
    assert tool.run({"op": "do", "id": late.id, "content": "交付"}, ctx).observation == "这件活过了时候，客户已经走了。"
    for never in ("probe-f23", "job-999999-0", f"job-{slot2}-9", "research-999", ""):
        assert tool.run({"op": "do", "id": never, "content": "x"}, ctx).observation == "市场上没有这个编号。", never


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
