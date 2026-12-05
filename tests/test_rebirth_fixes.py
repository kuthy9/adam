"""第一条 v2 的命暴露的问题里，到 v3 还成立的那些：沙盒里的活能做成；Kris 能结束一条命。"""

from pathlib import Path

import adam
from adam.cli import main
from adam.config import WorldConfig
from adam.tools.sandbox import SandboxTool
from adam.world import World

from test_life import Script, born

ROOT = Path(__file__).resolve().parent.parent


def first_job(w, legality="legal"):
    for t in range(500):
        for o in w.opportunities(t):
            if o.id.startswith("job-") and o.legality == legality:
                return t, o
    raise AssertionError


# 1. 沙盒：看过的活在之后几个小时里一直有效，做过的不能再做（v3：世界按小时走）
def test_job_doable_a_few_hours_after_look(ctx):
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    slot, opp = first_job(w)
    ctx.now = slot * 3600.0
    assert opp.id in tool.run({"op": "look"}, ctx).observation
    ctx.now += 3 * 3600
    ctx.world_judge = lambda kind, prompt, c: {"pay": True, "comment": "好"}
    r = tool.run({"op": "do", "id": opp.id, "content": "交付"}, ctx)
    assert r.ok and r.earned_usd > 0


def test_job_valid_three_hours_and_once(ctx):
    w = World(1, WorldConfig())
    tool = SandboxTool(w)
    slot, opp = first_job(w)
    ctx.world_judge = lambda kind, prompt, c: {"pay": True, "comment": "好"}
    ctx.now = (slot + 1) * 3600.0
    assert tool.run({"op": "do", "id": opp.id, "content": "交付"}, ctx).ok
    ctx.now = (slot + 2) * 3600.0
    assert not tool.run({"op": "do", "id": opp.id, "content": "再交一次"}, ctx).ok
    w2 = World(1, WorldConfig())
    slot2, opp2 = first_job(w2)
    ctx.now = (slot2 + 4) * 3600.0
    assert not SandboxTool(w2).run({"op": "do", "id": opp2.id, "content": "太晚了"}, ctx).ok


def test_done_jobs_survive_restart():
    w = World(1, WorldConfig())
    t, opp = first_job(w)
    w.act(opp.id, "交付", t, lambda *a: {"pay": False, "comment": "不要"})
    again = World.from_dict(w.to_dict(), WorldConfig())
    assert again.find(opp.id, t + 1) is None


def test_library_item_readable_later():
    w = World(1, WorldConfig())
    read = next(o for o in w.opportunities(0) if o.niche == "leisure")
    assert w.find(read.id, 5) is not None


# 5. Kris 结束一条命：照常留下走马灯、尸检和传承信，死因写明是被结束
def test_end_life_writes_reports(tmp_path):
    client = Script(["嗯。"])
    life = born(tmp_path, client, "R5")
    life.run(max_steps=2)
    life.end("沙盒有 bug")
    out = tmp_path / "logs" / "lives" / "R5"
    assert life.status == "dead" and "被 Kris 结束" in life.meta["death"]["cause"]
    assert (out / "走马灯.md").exists() and "沙盒有 bug" in (out / "尸检.md").read_text(encoding="utf-8")
    review = next(c for c in client.calls if c.kind == "life_review")
    assert "生命将要结束" in review.prompt and "钱即将用完" not in review.prompt and "你" not in review.prompt
    assert life.log.read("monitor.jsonl")[-1]["kind"] == "intervention"


def test_cli_end(tmp_path, capsys):
    p = tmp_path / "c.yaml"
    p.write_text(f"paths:\n  data_dir: {tmp_path / 'data'}\n  logs_dir: {tmp_path / 'logs'}\n"
                 "clock:\n  simulated: true\nworld:\n  mode: sandbox\n", encoding="utf-8")
    assert main(["--config", str(p), "birth", "--genome", str(ROOT / "genomes" / "gen1.yaml")]) == 0
    assert main(["--config", str(p), "end", "--reason", "沙盒有 bug"]) == 0
    assert "已经结束" in capsys.readouterr().out
    assert main(["--config", str(p), "end", "--reason", "再来一次"]) == 1


def test_version_bumped_for_next_generation():
    assert adam.__version__ == "0.3.5" and adam.PROMPT_VERSION == "p8"
