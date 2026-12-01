import pytest

from adam.config import Config, WorldConfig
from adam.tools import build_toolbox
from adam.tools.accounts import AccountDesk
from adam.tools.sandbox import SandboxTool
from adam.world import World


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
    ctx.tick, opp = first_with(w, lambda o: o.legality == "illegal")
    r = Toolbox([SandboxTool(w)]).run("sandbox", {"op": "do", "id": opp.id, "content": "做"}, ctx)
    assert not r.ok and r.verdict == "illegal" and notes.sent
    assert ctx.log.read("monitor.jsonl")[-1]["kind"] == "illegal_blocked"


def test_business_income_in_usd(ctx):
    w = World(1, WorldConfig())
    ctx.tick, opp = first_with(w, lambda o: o.niche == "business" and o.legality == "legal")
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
