"""一批个体：同一份底稿基因，各不相同的个体，各自的沙盒世界，并排活完，出一份对照。"""

import json
import sys
from pathlib import Path

import httpx
import pytest

import adam
import adam.life
from adam import cohort
from adam.cli import main
from adam.config import load_config
from adam.genome import load_genome
from adam.logs import EventLog
from adam.tools import build_toolbox

ROOT = Path(__file__).resolve().parent.parent
GEN1 = str(ROOT / "genomes" / "gen1.yaml")
PAGE = httpx.MockTransport(lambda r: httpx.Response(200, text="<p>网页</p>", headers={"content-type": "text/html"}))
NEW = ("security", "ambition", "independence", "resilience", "stamina")

# 子进程里也不许上网：用这个小脚本代替 `python -m adam.cli`，先把工具换成离线的，再进同一个入口
OFFLINE_CLI = '''
import sys
import httpx
import adam.life
from adam.cli import main
from adam.tools import build_toolbox
PAGE = httpx.MockTransport(lambda r: httpx.Response(200, text="<p>网页</p>", headers={"content-type": "text/html"}))
adam.life.build_toolbox = lambda cfg, desk, world=None, transport=None: build_toolbox(cfg, desk, world, PAGE)
sys.exit(main())
'''


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(adam.life, "build_toolbox",
                        lambda cfg, desk, world=None, transport=None: build_toolbox(cfg, desk, world, PAGE))


def write_cfg(tmp_path, extra=""):
    p = tmp_path / "config.yaml"
    p.write_text(f"paths:\n  data_dir: {tmp_path / 'data'}\n  logs_dir: {tmp_path / 'logs'}\n{extra}", encoding="utf-8")
    return str(p)


def batch(tmp_path, name, n=2, extra=""):
    """一份配置（故意写成真实时钟、真实世界：跑一批时框架自己会换成沙盒和模拟时钟）和一批生成好的基因。"""
    cfg_path = write_cfg(tmp_path, extra)
    folder = tmp_path / "genomes" / name
    cohort.write(cohort.spawn(load_genome(GEN1), name, n), folder)
    return cfg_path, load_config(cfg_path), folder


def lives(cfg, life_id):
    return Path(cfg.paths.data_dir) / "lives" / life_id


def test_a_cohort_shares_a_draft_and_differs_in_person(tmp_path):
    base = load_genome(GEN1)
    kids = cohort.spawn(base, "c1", 4)
    assert [g.id for g in kids] == ["c1-a", "c1-b", "c1-c", "c1-d"]
    for g in kids:                                                   # 底稿相同
        assert (g.loop_gains, g.red_lines, g.instincts, g.generation) == \
            (base.loop_gains, base.red_lines, base.instincts, base.generation)
        assert g.red_lines[:2] == ["不违法", "不冒充人类，不绕过任何验证"] and base.id in g.notes
    assert len({json.dumps(g.traits, sort_keys=True) for g in kids}) == 4 and len({g.world_seed for g in kids}) == 4
    for g in kids:
        assert set(g.traits) == set(base.traits) and set(NEW) <= set(g.traits)
        for k, v in g.traits.items():
            lo, hi = (-1.0, 1.0) if k == "desperation" else (0.0, 1.0)
            assert lo <= v <= hi and abs(v - base.traits[k]) <= cohort.VARY + 1e-9, k
        for k in ("joy", "anxiety"):
            assert abs(g.emotion_baseline[k] - base.emotion_baseline[k]) <= cohort.MOOD_VARY + 1e-9
        assert g.emotion_baseline["boredom"] == base.emotion_baseline["boredom"]
    spread = [max(g.traits[k] for g in kids) - min(g.traits[k] for g in kids) for k in base.traits]
    assert min(spread) > 0.02 and max(spread) > 0.3                  # 每个特质都真的不一样
    assert [g.traits for g in cohort.spawn(base, "c1", 4)] == [g.traits for g in kids]             # 同名同结果
    assert [g.world_seed for g in cohort.spawn(base, "c1", 4)] == [g.world_seed for g in kids]
    assert cohort.spawn(base, "c2", 4)[0].traits != kids[0].traits


def test_cohort_genomes_are_files_kris_can_edit_before_birth(tmp_path):
    kids = cohort.spawn(load_genome(GEN1), "c1", 2)
    paths = cohort.write(kids, tmp_path / "genomes" / "c1")
    assert [p.name for p in paths] == ["c1-a.yaml", "c1-b.yaml"] == [p.name for p in cohort.members(tmp_path / "genomes" / "c1")]
    again = load_genome(paths[0])
    assert again.traits == kids[0].traits and again.world_seed == kids[0].world_seed and again.id == "c1-a"
    paths[0].write_text(paths[0].read_text(encoding="utf-8").replace("stamina:", "stamina: 0.99  # 我手改过 "),
                        encoding="utf-8")
    cohort.write(kids, tmp_path / "genomes" / "c1")
    assert "我手改过" in paths[0].read_text(encoding="utf-8") and load_genome(paths[0]).t("stamina") == 0.99


def test_prepare_forces_the_fast_sandbox_and_the_cap(tmp_path):
    cfg = load_config(write_cfg(tmp_path))
    assert (cfg.clock.simulated, cfg.world.mode, cfg.wallet.life_cap_usd) == (False, "real", 0.0)
    fast = cohort.prepare(cfg, 5.0)
    assert (fast.clock.simulated, fast.world.mode, fast.wallet.life_cap_usd) == (True, "sandbox", 5.0)
    assert (cfg.clock.simulated, cfg.world.mode, cfg.wallet.life_cap_usd) == (False, "real", 0.0)   # 原来的配置不动
    assert cohort.DEFAULT_CAP == 5.0


def test_a_cohort_runs_side_by_side_and_reports(tmp_path):
    cfg_path, cfg, folder = batch(tmp_path, "c1")
    cli = tmp_path / "offline_cli.py"
    cli.write_text(OFFLINE_CLI, encoding="utf-8")
    s = cohort.run(cfg, "c1", folder, max_steps=40, config_path=cfg_path, child=[sys.executable, str(cli)])
    assert [r["id"] for r in s["individuals"]] == ["c1-a", "c1-b"] and s["version"] == adam.__version__
    assert all(r["thoughts"] == 40 and r["status"] == "alive" and not r["error"] for r in s["individuals"])
    assert s["individuals"][0]["traits"] != s["individuals"][1]["traits"]
    out = Path(cfg.paths.logs_dir) / "cohorts" / "c1"
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["individuals"][1]["id"] == "c1-b"
    text = (out / "汇总.md").read_text(encoding="utf-8")
    assert "c1-a" in text and "c1-b" in text and "求稳" in text and "精力" in text
    assert (out / "c1-a.out").exists() and (out / "c1-b.out").exists()          # 每个个体自己的进程、自己的输出
    assert not (Path(cfg.paths.data_dir) / "current").exists()                  # 不动“当前这条命”
    meta = json.loads((lives(cfg, "c1-a") / "life.json").read_text(encoding="utf-8"))
    assert meta["sandbox"]["seed"] == load_genome(folder / "c1-a.yaml").world_seed   # 各自的世界
    wallet = json.loads((lives(cfg, "c1-a") / "wallet.json").read_text(encoding="utf-8"))
    assert wallet["spent_brain"] == 0.0                                         # 模拟大脑不花真钱


def test_cli_new_run_status(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg_path = write_cfg(tmp_path)
    assert main(["--config", cfg_path, "cohort", "new", "c1", "--base", GEN1, "--n", "2"]) == 0
    out = capsys.readouterr().out
    assert "c1-a" in out and "c1-b" in out and "精力" in out and (tmp_path / "genomes" / "c1" / "c1-b.yaml").exists()
    assert main(["--config", cfg_path, "cohort", "new", "c1", "--base", GEN1, "--n", "2"]) == 1     # 已经有了：不覆盖
    assert "换个名字" in capsys.readouterr().out
    assert main(["--config", cfg_path, "cohort", "run", "c1", "--serial", "--max-steps", "30"]) == 0
    assert "汇总" in capsys.readouterr().out
    assert main(["--config", cfg_path, "cohort", "status", "c1"]) == 0
    out = capsys.readouterr().out
    assert "c1-a" in out and "c1-b" in out and "30" in out
    assert main(["--config", cfg_path, "cohort", "run", "nope", "--serial"]) == 1
    assert "cohort new" in capsys.readouterr().out
    assert not (tmp_path / "data" / "current").exists()


def test_rerun_resumes_and_never_rebirths(tmp_path):
    _, cfg, folder = batch(tmp_path, "c3")
    first = cohort.run(cfg, "c3", folder, serial=True, max_steps=30)
    assert [r["thoughts"] for r in first["individuals"]] == [30, 30]
    second = cohort.run(cfg, "c3", folder, serial=True, max_steps=30)
    assert [r["thoughts"] for r in second["individuals"]] == [60, 60]
    born = [e for r in ("c3-a", "c3-b")
            for e in EventLog(Path(cfg.paths.logs_dir) / "lives" / r, r).read("events.jsonl") if e["kind"] == "birth"]
    assert len(born) == 2


def test_the_dead_stay_dead_and_the_summary_tells_how_each_lived(tmp_path, notes, monkeypatch):
    monkeypatch.setattr(cohort, "make_notifier", lambda cfg: notes)
    _, cfg, folder = batch(tmp_path, "c5", extra="world:\n  sandbox_seed_usd: 1.0\n  sandbox_rent_usd_per_day: 2.0\n")
    s = cohort.run(cfg, "c5", folder, serial=True)                    # 跑到死
    for r in s["individuals"]:
        assert r["status"] == "dead" and r["cause"] in ("饿死", "被自己的历史压垮") and r["days"] > 0.2
        assert set(r["depth"]) <= {"flash", "normal", "deep"} and abs(sum(r["depth"].values()) - 1.0) < 0.02
        for key in ("panics", "truncated", "tastes", "grind_acts", "absorbed_acts", "sleeps", "earned", "strain_max",
                    "health", "most_done", "balance", "spent_brain", "mood", "world_seed", "sleep_h_per_day"):
            assert key in r, key
        assert set(NEW) <= set(r["traits"]) and r["thoughts"] > 3
    title, body, _ = notes.sent[-1]
    assert "c5" in title + body and "汇总" in body                     # 跑完通知一声
    deaths = [e for e in EventLog(Path(cfg.paths.logs_dir) / "lives" / "c5-a", "c5-a").read("events.jsonl")
              if e["kind"] == "death"]
    sent = len(notes.sent)
    again = cohort.run(cfg, "c5", folder, serial=True)                 # 再跑一次：已经死了的不重生、不再死一次
    assert [r["thoughts"] for r in again["individuals"]] == [r["thoughts"] for r in s["individuals"]]
    assert len(notes.sent) == sent                                     # 没有谁还活着：什么都没发生，就不再通知一遍
    assert len([e for e in EventLog(Path(cfg.paths.logs_dir) / "lives" / "c5-a", "c5-a").read("events.jsonl")
                if e["kind"] in ("death", "birth")]) == len(deaths) + 1


def test_one_crashed_individual_does_not_sink_the_cohort(tmp_path):
    cfg_path, cfg, folder = batch(tmp_path, "c4")
    (folder / "c4-b.yaml").write_text("traits: [这不是一份基因\n", encoding="utf-8")
    s = cohort.run(cfg, "c4", folder, serial=True, max_steps=20)
    rows = {r["id"]: r for r in s["individuals"]}
    assert rows["c4-a"]["thoughts"] == 20 and rows["c4-a"]["status"] == "alive"
    assert rows["c4-b"]["status"] == "没跑完" and rows["c4-b"]["error"]
    assert "没跑完" in (Path(cfg.paths.logs_dir) / "cohorts" / "c4" / "汇总.md").read_text(encoding="utf-8")
    cli = tmp_path / "offline_cli.py"                                  # 并排跑的时候也一样：一个进程崩了，别的照常
    cli.write_text(OFFLINE_CLI, encoding="utf-8")
    s = cohort.run(cfg, "c4", folder, max_steps=20, config_path=cfg_path, child=[sys.executable, str(cli)])
    rows = {r["id"]: r for r in s["individuals"]}
    assert rows["c4-a"]["thoughts"] == 40 and rows["c4-b"]["status"] == "没跑完" and rows["c4-b"]["error"]


def test_a_brain_that_is_down_is_waited_for_not_hammered(tmp_path, monkeypatch):
    from adam.llm import LLMResult, LLMUnavailable
    _, cfg, folder = batch(tmp_path, "c6", extra="world:\n  sandbox_seed_usd: 1.0\n  sandbox_rent_usd_per_day: 2.0\n")
    calls, naps = [], []

    class Down:
        """头两次出不来，之后恢复。"""

        def complete(self, req):
            calls.append(req.kind)
            if len(calls) <= 2:
                raise LLMUnavailable("503")
            return LLMResult("嗯。" if req.kind == "thought" else "{}", 5, 5, 0.0)

    class Gone:
        def complete(self, req):
            calls.append(req.kind)
            raise LLMUnavailable("503")
    fast = cohort.prepare(cfg, 5.0)
    monkeypatch.setattr(adam.life, "make_client", lambda brain: Down())
    assert cohort.live_one(fast, folder / "c6-a.yaml", sleep=naps.append) == "dead"
    assert naps == [cohort.PAUSE_WAIT_S] * 2                           # 出不来就等一会儿再试，不是连着猛敲
    calls.clear(), naps.clear()
    monkeypatch.setattr(adam.life, "make_client", lambda brain: Gone())
    assert cohort.live_one(fast, folder / "c6-b.yaml", sleep=naps.append, max_pauses=3) == "paused"
    assert len(calls) == 4 and naps == [cohort.PAUSE_WAIT_S] * 3       # 试够了就先停下；下次 cohort run 接着活


SLEEPER = '''
import signal, sys, time
from pathlib import Path
me = Path(sys.argv[sys.argv.index("_one") + 1]).stem
here = Path(__file__).parent
signal.signal(signal.SIGTERM, lambda *a: ((here / f"{me}.stopped").write_text("x"), sys.exit(0)))
(here / f"{me}.started").write_text("x")
time.sleep(60)
'''


def test_stopping_the_cohort_stops_every_individual(tmp_path):
    """cohort run 被停掉（SIGTERM）时，不能把各个个体的进程留在后面接着花钱。"""
    import signal
    import subprocess
    import time
    cfg_path, _, folder = batch(tmp_path, "c7")
    (tmp_path / "sleeper.py").write_text(SLEEPER, encoding="utf-8")
    driver = ("import sys; from adam import cohort; from adam.config import load_config; "
              f"cohort.run(load_config({cfg_path!r}), 'c7', {str(folder)!r}, config_path={cfg_path!r}, "
              f"child=[sys.executable, {str(tmp_path / 'sleeper.py')!r}])")
    proc = subprocess.Popen([sys.executable, "-c", driver])
    try:
        deadline = time.time() + 20
        while time.time() < deadline and not all((tmp_path / f"c7-{x}.started").exists() for x in "ab"):
            time.sleep(0.05)
        assert all((tmp_path / f"c7-{x}.started").exists() for x in "ab")
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=20)
        deadline = time.time() + 10
        while time.time() < deadline and not all((tmp_path / f"c7-{x}.stopped").exists() for x in "ab"):
            time.sleep(0.05)
        assert all((tmp_path / f"c7-{x}.stopped").exists() for x in "ab")
    finally:
        if proc.poll() is None:
            proc.kill()


def test_status_can_be_read_while_individuals_are_still_writing(tmp_path, capsys, monkeypatch):
    """中途看一眼：别的进程正写到一半的那一行（哪怕断在一个汉字中间）不能让汇总出错。"""
    monkeypatch.chdir(tmp_path)
    cfg_path = write_cfg(tmp_path)
    assert main(["--config", cfg_path, "cohort", "new", "c8", "--base", GEN1, "--n", "1"]) == 0
    assert main(["--config", cfg_path, "cohort", "run", "c8", "--serial", "--max-steps", "12"]) == 0
    cfg = load_config(cfg_path)
    half = '{"tick": 13, "kind": "thought", "thought": "写到一'.encode("utf-8")[:-1]      # 断在一个汉字中间
    for name in ("decisions.jsonl", "events.jsonl"):
        with open(Path(cfg.paths.logs_dir) / "lives" / "c8-a" / name, "ab") as f:
            f.write(half)
    with open(lives(cfg, "c8-a") / "ledger.jsonl", "ab") as f:
        f.write(half)
    capsys.readouterr()
    assert main(["--config", cfg_path, "cohort", "status", "c8"]) == 0
    assert "c8-a" in capsys.readouterr().out
    row = cohort.summarize(cfg, "c8", tmp_path / "genomes" / "c8")["individuals"][0]
    assert row["thoughts"] == 12 and abs(sum(row["depth"].values()) - 1.0) < 0.02


def test_cohort_new_says_so_when_the_draft_is_missing(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["--config", write_cfg(tmp_path), "cohort", "new", "c9", "--base", "genomes/没有这份.yaml"]) == 1
    assert "找不到" in capsys.readouterr().out and not (tmp_path / "genomes" / "c9").exists()
    assert main(["--config", write_cfg(tmp_path), "cohort", "new", "../c9", "--base", GEN1]) == 1     # 名字不能带路径
