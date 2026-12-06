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
from adam.genome import Genome, load_genome
from adam.life import CAP_CAUSE, Life
from adam.logs import EventLog
from adam.tools import ToolContext, build_toolbox
from adam.tools.accounts import AccountDesk, RequestAccountTool

ROOT = Path(__file__).resolve().parent.parent
GEN1 = str(ROOT / "genomes" / "gen1.yaml")
PAGE = httpx.MockTransport(lambda r: httpx.Response(200, text="<p>网页</p>", headers={"content-type": "text/html"}))
NEW = ("security", "ambition", "independence", "resilience", "stamina")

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


OFFLINE = "tools:\n  offline: true\n"   # 测试里起真的子进程时用：子进程里的个体不能真的去读网页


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
        mood = lambda x: x.emotion_baseline["joy"] - x.emotion_baseline["anxiety"]      # noqa: E731
        assert abs(mood(g) - mood(base)) <= cohort.MOOD_VARY + 1e-9                     # 心情的底色最多差 0.15
        assert g.emotion_baseline["boredom"] == base.emotion_baseline["boredom"]
    spread = [max(g.traits[k] for g in kids) - min(g.traits[k] for g in kids) for k in base.traits]
    assert min(spread) > 0.02 and max(spread) > 0.3                  # 每个特质都真的不一样
    moods = {round(g.emotion_baseline["joy"] - g.emotion_baseline["anxiety"], 3) for g in kids}
    assert len(moods) >= 2                                           # 心情的底色也不一样（两个个体碰巧一样是可以的）
    assert [g.traits for g in cohort.spawn(base, "c1", 4)] == [g.traits for g in kids]             # 同名同结果
    assert [g.world_seed for g in cohort.spawn(base, "c1", 4)] == [g.world_seed for g in kids]
    assert cohort.spawn(base, "c2", 4)[0].traits != kids[0].traits
    # 0.3.5：下一批可以是“同样的四个人”——特征、心情底色、世界种子都和那一批一样，只是编号不同，改动的效果能直接对比
    again = cohort.spawn(base, "c9", 4, like="c1")
    assert [g.id for g in again] == ["c9-a", "c9-b", "c9-c", "c9-d"]
    assert [(g.traits, g.emotion_baseline, g.world_seed) for g in again] == [(g.traits, g.emotion_baseline, g.world_seed) for g in kids]
    assert "c1" in again[0].notes and cohort.spawn(base, "c9", 4)[0].traits != kids[0].traits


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
    fast = cohort.prepare(cfg, 5.0, "c1")
    assert (fast.clock.simulated, fast.world.mode, fast.wallet.life_cap_usd) == (True, "sandbox", 5.0)
    assert fast.tools.offline is False and fast.paths.desk == "cohorts/c1"      # 够得着外面【Kris】；有自己的账号窗口
    cfg.tools.offline = True
    assert cohort.prepare(cfg, 5.0, "c1").tools.offline is True                 # 想关掉：在 config.yaml 里写 tools.offline
    cfg.tools.offline = False
    assert (cfg.clock.simulated, cfg.world.mode, cfg.wallet.life_cap_usd) == (False, "real", 0.0)   # 原来的配置不动
    assert cfg.tools.offline is False and cfg.paths.desk == "" and cohort.DEFAULT_CAP == 5.0
    for bad in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            cohort.prepare(cfg, bad, "c1")                                      # 加速的命不能没有花费上限


def test_a_cohort_runs_side_by_side_and_reports(tmp_path):
    cfg_path, cfg, folder = batch(tmp_path, "c1", extra=OFFLINE)
    s = cohort.run(cfg, "c1", folder, max_steps=40, config_path=cfg_path)       # 默认的启动方式：python -m adam.cli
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
    used = {d.get("tool") for d in EventLog(Path(cfg.paths.logs_dir) / "lives" / "c1-a", "c1-a").read("decisions.jsonl")}
    assert not used & {"read_web", "http_api"}                                  # 配置里关掉了，就真的够不着


def test_cli_new_run_status(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg_path = write_cfg(tmp_path)
    assert main(["--config", cfg_path, "cohort", "new", "c1", "--base", GEN1, "--n", "2"]) == 0
    out = capsys.readouterr().out
    assert "c1-a" in out and "c1-b" in out and "精力" in out and (tmp_path / "genomes" / "c1" / "c1-b.yaml").exists()
    assert main(["--config", cfg_path, "cohort", "new", "c1", "--base", GEN1, "--n", "2"]) == 1     # 已经有了：不覆盖
    assert "换个名字" in capsys.readouterr().out
    # 0.3.5：--like c1 生成“同样的两个人”，世界种子和特征都一样，编号是新的
    assert main(["--config", cfg_path, "cohort", "new", "c2", "--base", GEN1, "--n", "2", "--like", "c1"]) == 0
    said = capsys.readouterr().out
    one, two = (load_genome(tmp_path / "genomes" / n / f"{n}-b.yaml") for n in ("c1", "c2"))
    assert (two.id, two.traits, two.world_seed) == ("c2-b", one.traits, one.world_seed) and "和 c1 是同样的个体" in said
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
    cfg_path, cfg, folder = batch(tmp_path, "c4", extra=OFFLINE)
    (folder / "c4-b.yaml").write_text("traits: [这不是一份基因\n", encoding="utf-8")
    s = cohort.run(cfg, "c4", folder, serial=True, max_steps=20)
    rows = {r["id"]: r for r in s["individuals"]}
    assert rows["c4-a"]["thoughts"] == 20 and rows["c4-a"]["status"] == "alive"
    assert rows["c4-b"]["status"] == "没跑完" and rows["c4-b"]["error"]
    assert "没跑完" in (Path(cfg.paths.logs_dir) / "cohorts" / "c4" / "汇总.md").read_text(encoding="utf-8")
    s = cohort.run(cfg, "c4", folder, max_steps=20, config_path=cfg_path)      # 并排跑的时候也一样：一个进程崩了，别的照常
    rows = {r["id"]: r for r in s["individuals"]}
    assert rows["c4-a"]["thoughts"] == 40 and rows["c4-b"]["status"] == "没跑完"
    assert "c4-b 没跑完" in rows["c4-b"]["error"] and "Traceback" not in rows["c4-b"]["error"]     # 一句人话，不是半截报错
    assert "c4-b 没跑完" in cohort.brief(s)
    killed = [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"]
    s = cohort.run(cfg, "c4", folder, max_steps=1, config_path=cfg_path, child=killed)
    assert all(r["status"] == "没跑完" and "-9" in r["error"] for r in s["individuals"])           # 被杀掉的也算没跑完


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
    fast = cohort.prepare(cfg, 5.0, "c6")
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
        with pytest.raises(ValueError) as err:                         # 同一批不能同时跑两遍
            cohort.run(load_config(cfg_path), "c7", folder, serial=True, max_steps=1)
        assert "正在跑" in str(err.value) and not lives(load_config(cfg_path), "c7-a").exists()
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=20)
        deadline = time.time() + 10
        while time.time() < deadline and not all((tmp_path / f"c7-{x}.stopped").exists() for x in "ab"):
            time.sleep(0.05)
        assert all((tmp_path / f"c7-{x}.stopped").exists() for x in "ab")
        again = cohort.run(load_config(cfg_path), "c7", folder, serial=True, max_steps=1)   # 停下以后就可以再跑
        assert [r["thoughts"] for r in again["individuals"]] == [1, 1]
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


PRICED = "llm:\n  provider: mock\n  model: priced\n  price_in_per_mtok: 100\n  price_out_per_mtok: 100\n" + OFFLINE


def test_the_cap_given_on_the_command_line_is_the_cap_each_life_gets(tmp_path, monkeypatch, capsys):
    """--cap 是管真钱的那个数：命令行 → cohort run → 每个个体的进程，一路都要带到。"""
    monkeypatch.chdir(tmp_path)
    cfg_path = write_cfg(tmp_path, PRICED)                             # 模拟大脑，但每个念头都算钱
    assert main(["--config", cfg_path, "cohort", "new", "p1", "--base", GEN1, "--n", "2"]) == 0
    assert main(["--config", cfg_path, "cohort", "run", "p1", "--cap", "0.4"]) == 0          # 并排
    assert main(["--config", cfg_path, "cohort", "new", "p2", "--base", GEN1, "--n", "1"]) == 0
    assert main(["--config", cfg_path, "cohort", "run", "p2", "--cap", "0.4", "--serial"]) == 0
    cfg = load_config(cfg_path)
    for name in ("p1", "p2"):
        s = json.loads((Path(cfg.paths.logs_dir) / "cohorts" / name / "summary.json").read_text(encoding="utf-8"))
        assert s["cap_usd"] == 0.4
        for r in s["individuals"]:
            assert r["status"] == "dead" and r["cause"] == CAP_CAUSE, r
            assert 0.4 <= r["spent_brain"] < 0.4 + 0.6 and r["thoughts"] < 20       # 到 $0.4 就停，不是默认的 $5
    capsys.readouterr()
    for bad in ("0", "-3"):
        assert main(["--config", cfg_path, "cohort", "run", "p1", "--cap", bad]) == 1
        assert "上限" in capsys.readouterr().out


def test_a_batch_reaches_the_outside_but_has_its_own_unstaffed_desk(tmp_path, notes, monkeypatch):
    monkeypatch.setenv("STRIPE_KEY", "sk_test")
    monkeypatch.setattr(adam.life, "make_notifier", lambda cfg: notes)
    extra = "tools:\n  services:\n    stripe:\n      base_url: https://api.stripe.example\n      key_env: STRIPE_KEY\n"
    _, cfg, folder = batch(tmp_path, "c10", n=1, extra=extra)
    main_desk = AccountDesk(Path(cfg.paths.data_dir))                  # 按真实时间活着的那条命用的账号窗口
    main_desk.grant("stripe", "给按真实时间活着的那条命")
    cohort.run(cfg, "c10", folder, serial=True, max_steps=60)
    one = Life.resume("c10-a", cfg)                                    # 用平常的配置去看它：它还是出生时的那一套
    assert sorted(one.toolbox._tools) == ["diary", "http_api", "project", "read_web", "request_account", "sandbox"]
    # 不按关键词拦的只有“把话递给照看它的人”这一样；真正发到外面去的能力一样也不许标 to_keeper
    assert [name for name, t in one.toolbox._tools.items() if t.spec.to_keeper] == ["request_account"]
    assert "stripe（能用）" in one.toolbox.get("http_api").spec.does    # 登记了、有钥匙的服务，一批里的个体也能用【Kris】
    # 账号窗口还是它们自己的：不拿走别人的消息，申请不混进 adam requests
    assert one.desk.dir == Path(cfg.paths.data_dir) / "cohorts" / "c10" / "accounts"
    assert main_desk.take_messages("真实的那条命") == ["我申请的 stripe：开通了。说明：给按真实时间活着的那条命"]
    assert main_desk.pending() == []
    # 这个窗口没有人值守：申请照样记下来，但不去响 Kris 的手机【Kris：太多了】
    notes.sent.clear()
    ctx = ToolContext("c10-a", 1, one.data_dir, one.desk, one.log, notes)
    r = one.toolbox.get("request_account").run({"service": "mail", "why": "想发邮件", "how": "发通知"}, ctx)
    assert r.ok and "这个窗口眼下没有人" in r.observation and notes.sent == []     # 也照实告诉它：没有人在
    assert [x["service"] for x in one.desk.pending()][-1] == "mail" and main_desk.pending() == []
    # 按真实时间活着的那条命的申请，照旧通知
    RequestAccountTool(main_desk).run({"service": "mail", "why": "想发邮件", "how": "发通知"},
                                      ToolContext("真实的那条命", 1, one.data_dir, main_desk, one.log, notes))
    assert [title for title, _, _ in notes.sent] == ["账号申请"]
    # Kris 收回一把钥匙，对一批里的个体也算收回
    assert not one.desk.is_revoked("stripe")
    main_desk.revoke("stripe")
    assert one.desk.is_revoked("stripe") and "stripe（钥匙被收回了）" in one.toolbox.get("http_api").spec.does
    assert not one.desk.has_messages("c10-a")                          # 但“被收回了”那条消息是留给主窗口那条命的


def test_the_summary_says_why_a_living_individual_stopped(tmp_path, monkeypatch):
    from adam.llm import LLMUnavailable
    _, cfg, folder = batch(tmp_path, "c11", n=1)
    naps = []
    monkeypatch.setattr(cohort.time, "sleep", naps.append)

    class WrongKey:
        def complete(self, req):
            raise LLMUnavailable("HTTP 401: invalid api key", retry=False)
    monkeypatch.setattr(adam.life, "make_client", lambda brain: WrongKey())
    s = cohort.run(cfg, "c11", folder, serial=True)
    r = s["individuals"][0]
    assert naps == []                                                  # 密钥不对：等也没用，马上停下
    assert r["status"] == "alive" and "HTTP 401" in r["stopped"] and r["thoughts"] == 0
    assert "大脑出不来" in cohort.brief(s) and "HTTP 401" in cohort.brief(s)
    assert "HTTP 401" in (Path(cfg.paths.logs_dir) / "cohorts" / "c11" / "汇总.md").read_text(encoding="utf-8")
    monkeypatch.undo()
    monkeypatch.setattr(adam.life, "build_toolbox",
                        lambda cfg, desk, world=None, transport=None: build_toolbox(cfg, desk, world, PAGE))
    s = cohort.run(cfg, "c11", folder, serial=True, max_steps=5)       # 修好了再跑：接着活，那句话就没有了
    assert s["individuals"][0]["thoughts"] == 5 and s["individuals"][0]["stopped"] == ""


def test_every_number_in_the_summary_comes_from_the_right_place(tmp_path):
    """Kris 靠这张表决定怎么改框架：每个数都钉死在它该读的那个字段上。"""
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "x1"
    g = Genome(id="x1-a", traits={"stamina": 0.8, "security": 0.1}, emotion_baseline={"joy": 0.6, "anxiety": 0.2},
               world_seed=77)
    cohort.write([g], folder)
    data, logs = lives(cfg, "x1-a"), Path(cfg.paths.logs_dir) / "lives" / "x1-a"
    data.mkdir(parents=True), logs.mkdir(parents=True)
    from dataclasses import asdict
    born = 1_000_000.0
    (data / "life.json").write_text(json.dumps({
        "life_id": "x1-a", "genome": asdict(g), "status": "dead", "death": {"cause": "饿死"}, "tick": 6,
        "born_ts": born, "sim_time": born + 2 * 86400, "inner": {"vitals": {"health": 0.9}}, "version": "0.3.0",
        "brain": "deepseek", "sandbox": {"seed": 77},
        "gut": {"sandbox:business": {"n": 4.0, "ok": 4.0, "usd": 1.0, "mood": -1.2, "tick": 5},     # 做着没劲
                "diary": {"n": 2.0, "ok": 2.0, "usd": 0.0, "mood": 0.9, "tick": 4},                   # 带劲
                "project": {"n": 1.0, "ok": 1.0, "usd": 0.0, "mood": 1.0, "tick": 3}}}), encoding="utf-8")   # 做得太少，还说不上
    (data / "wallet.json").write_text(json.dumps({"balance": 0.25, "spent_month": 9.99, "spent_brain": 1.2345,
                                                  "month": "2026-12", "last_rent_at": born}), encoding="utf-8")
    (data / "ledger.jsonl").write_text("\n".join(json.dumps(x) for x in (
        {"kind": "seed", "usd": 5.0}, {"kind": "earn", "usd": 0.5}, {"kind": "earn", "usd": 0.25},
        {"kind": "spend", "usd": 3.0}, {"kind": "rent", "usd": 0.3}, {"kind": "gift", "usd": 7.0})), encoding="utf-8")
    (logs / "events.jsonl").write_text("\n".join(json.dumps(x) for x in (
        {"kind": "birth"}, {"kind": "sleep", "hours": 8.0}, {"kind": "nap", "hours": 1.0}, {"kind": "wake", "hours": 8.0},
        {"kind": "sleep", "hours": 10.0}, {"kind": "collapse", "hours": 9.0})), encoding="utf-8")

    def thought(depth, strain, arousal, **more):
        return {"kind": "thought", "depth": depth, "affect": {"strain": strain, "arousal": arousal}, "truncated": False,
                "fallback": False, **more}
    def gaps(survival, rest, competence, novelty):
        return {"survival": survival, "rest": rest, "competence": competence, "autonomy": 0.0, "novelty": novelty}
    rows = [
        thought("flash", 0.1, 0.9, act="do", gut={"kind": "sandbox:business"}, engage={"how": "grind"},
                appraisal={"word": "发慌", "strength": 0.5}, fallback=True, needs=gaps(0.7, 0.1, 0.0, 0.96)),
        thought("normal", 0.7, 0.2, act="do", gut={"kind": "sandbox:business"}, engage={"how": "grind"},
                appraisal={"word": "泄气", "strength": 0.2}, fallback=True, needs=gaps(0.5, 0.4, 0.36, 0.95)),
        thought("normal", 0.3, 0.95, act="do", gut={"kind": "diary"}, engage={"how": "absorbed"}, truncated=True,
                appraisal={"word": "松了口气", "strength": 0.3}, needs=gaps(0.2, 0.1, 0.1, 0.5)),
        thought("deep", 0.2, 0.3, act="wait", gut=None, engage=None, appraisal={"word": "踏实", "strength": 0.9},
                needs=gaps(0.1, 0.34, 0.0, 0.2)),                                                 # 没动：不算有感觉的事
        {"kind": "something-else", "depth": "deep", "affect": {"strain": 0.99}},                 # 不是念头：不算
    ]
    (logs / "decisions.jsonl").write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
    desk = AccountDesk(Path(cfg.paths.data_dir) / "cohorts" / "x1", parent=AccountDesk(Path(cfg.paths.data_dir)))
    for who, service in (("x1-a", "stripe"), ("x1-a", "mail"), ("x1-b", "github"), ("x1-a", "stripe")):
        desk.request(who, service, "为什么", "怎么用")
    AccountDesk(Path(cfg.paths.data_dir)).request("x1-a", "别的窗口上的不算", "", "")
    s = cohort.summarize(cfg, "x1", folder)
    r = s["individuals"][0]
    assert r["account_requests"] == {"stripe": 2, "mail": 1}
    assert (r["status"], r["cause"], r["thoughts"], r["days"]) == ("dead", "饿死", 6, 2.0)
    assert (r["spent_brain"], r["balance"], r["earned"], r["health"]) == (1.2345, 0.25, 0.75, 0.9)
    assert (r["sleeps"], r["sleep_h_per_day"], r["nap_h_per_day"]) == (2, 9.0, 0.5)      # 整觉和小睡分开记
    assert r["loud"] == {"survival": 0.5, "rest": 0.25, "competence": 0.25, "autonomy": 0.0, "novelty": 0.75}
    assert (r["novelty_pinned"], r["survival_over"], r["relieved"], r["felt_acts"]) == (0.5, 0.25, 1, 3)
    assert r["wound_by"] == {"发慌": 0.5, "松了口气": 0.3, "泄气": 0.2} and list(r["wound_by"]) == ["发慌", "松了口气", "泄气"]
    assert r["depth"] == {"flash": 0.25, "normal": 0.5, "deep": 0.25}
    assert (r["panics"], r["truncated"], r["grind_acts"], r["absorbed_acts"], r["strain_max"]) == (1, 0.25, 2, 1, 0.7)
    assert r["most_done"] == [{"what": "小市场里的生意活", "share": 0.67}, {"what": "写日记", "share": 0.33}]
    assert r["tastes"] == {"like": ["写日记"], "dislike": ["小市场里的生意活"]}
    assert (r["traits"]["stamina"], r["traits"]["security"], r["mood"], r["world_seed"]) == (0.8, 0.1, 0.4, 77)
    assert (r["version"], r["brain"]) == ("0.3.0", "deepseek")
    assert s["version"] == "0.3.0" and "deepseek" in s["brain"]        # 这一批是哪个版本、哪个大脑活出来的，不是现在的代码和配置
    text = cohort.text(s)
    for must in ("$1.23", "$0.75", "9.0 + 0.5", "饿死", "25%", "50%", "写日记", "0.3.0", "递过账号申请 3 次（stripe ×2、mail ×1）",
                 "每天睡几小时（整觉 + 小睡）", "| 松了口气 |", "## 需要响没响",
                 "| 个体 | 生存 | 休息 | 胜任 | 自主 | 求新 | 求新顶着 | 生存过线 |",
                 "| x1-a | 50% | 25% | 25% | 0% | 75% | 50% | 25% |", "## 让它绷紧的是什么",
                 "- **x1-a**：发慌 50%、松了口气 30%、泄气 20%（有感觉的事 3 件）"):
        assert must in text, must


def test_the_summary_reads_logs_from_before_these_columns(tmp_path):
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "old"
    fake_life(cfg, folder, "old-a", [{"act": "do", "appraisal": {"word": "踏实"}}, {"act": None}])
    logs = Path(cfg.paths.logs_dir) / "lives" / "old-a"
    (logs / "events.jsonl").write_text('{"kind": "nap"}\n{"kind": "sleep", "hours": 8.0}', encoding="utf-8")
    s = cohort.summarize(cfg, "old", folder)
    r = s["individuals"][0]
    assert (r["nap_h_per_day"], r["loud"], r["novelty_pinned"], r["survival_over"]) == (0.0, {}, None, None)
    assert (r["wound_by"], r["felt_acts"], r["relieved"], r["sleep_h_per_day"]) == ({}, 0, 0, 8.0)
    text = cohort.text(s)
    assert "需要响没响" in text and "| old-a | — | — | — | — | — | — | — |" in text and "- **old-a**：—" in text
    assert "8.0 + 0.0" in text


def fake_life(cfg, folder, life_id, rows, days=1.0, events=(), own=None, version=None, stamina=None, status="dead"):
    """手写一条命留下的最少的东西：一份基因、一份存档、一份念头的日志（要的话再加几件事件、出生时定下的设置）。"""
    from dataclasses import asdict
    g = Genome(id=life_id)
    if stamina is not None:
        g.traits["stamina"] = stamina
    cohort.write([g], folder)
    data, logs = lives(cfg, life_id), Path(cfg.paths.logs_dir) / "lives" / life_id
    data.mkdir(parents=True), logs.mkdir(parents=True)
    (data / "life.json").write_text(json.dumps({"life_id": life_id, "genome": asdict(g), "status": status, "tick": len(rows),
                                                "born_ts": 0.0, "sim_time": 86400.0 * days, "sandbox": {"seed": 1},
                                                **({"own": own} if own else {}),
                                                **({"version": version} if version else {})}),
                                    encoding="utf-8")
    if events:
        (logs / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    (logs / "decisions.jsonl").write_text("\n".join(json.dumps({"kind": "thought", "depth": "normal", **r}) for r in rows),
                                          encoding="utf-8")


def test_the_summary_counts_moves_that_did_not_happen(tmp_path):
    """第一批真脑个体的教训：想动没动成有多少，汇总里要一眼看得到。"""
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "x2"
    moved, lost, thinking = {"act": "do", "fallback": False}, {"act": None, "fallback": True}, {"act": None, "fallback": False}
    # 0.3.1 留下的日志没有 missed 这个键：想动（fallback）而没有动（act 为空）就是没动成
    fake_life(cfg, folder, "x2-a", [moved, lost, lost, lost, moved, lost, thinking, lost])
    # 0.3.2 起的日志：missed 里写着原因。一片空白不算想动；动了一下、只是后面多写的那行没做，也不算没动成
    fake_life(cfg, folder, "x2-b", [{"act": "do", "fallback": False, "missed": "身体一刻只动一下"},
                                    {"act": None, "fallback": True, "missed": "那一行我没写成身体认得的样子"},
                                    {"act": None, "fallback": True, "missed": ""},
                                    {"act": None, "fallback": False, "missed": ""}])
    s = cohort.summarize(cfg, "x2", folder)
    a, b = s["individuals"]
    assert (a["missed"], a["missed_run"]) == (0.625, 3) and (b["missed"], b["missed_run"]) == (0.25, 1)
    # 体检里的两条线：x2-a 八个念头里五个没动成（两成的线）；连着三次没到线，x2-c 连着六次过了
    fake_life(cfg, folder, "x2-c", [moved] * 30 + [lost] * 6)
    c = cohort.summarize(cfg, "x2", folder)["individuals"][2]
    assert (check(a, "写法不认")["ok"], check(a, "写法不认")["seen"]) == (False, "62%") and check(b, "写法不认")["ok"] is False
    run = "连着写了“→”却没动成不超过 5 次"
    assert (check(a, run)["ok"], check(c, run)["ok"], check(c, run)["seen"]) == (True, False, "6 次")
    # 0.3.5：还没写到“→”就被长度掐断，是在想（c4-b 心算一道题，连着十个念头写满）：汇总里照样数，体检这条线不数
    thinking_long = {"act": None, "fallback": False, "missed": "", "truncated": True}
    half_arrow = {"act": None, "fallback": True, "missed": "那一行没写完就断了", "truncated": True}
    fake_life(cfg, folder, "x2-d", [moved] * 60 + [thinking_long] * 10 + [moved] + [half_arrow] * 3 + [lost] * 3)
    d = cohort.summarize(cfg, "x2", folder)["individuals"][3]
    assert (d["missed_run"], d["arrow_run"], c["arrow_run"]) == (10, 6, 6) and check(d, run)["ok"] is False
    fake_life(cfg, folder, "x2-e", [moved] * 60 + [thinking_long] * 10 + [moved] + [half_arrow] * 3)
    e = cohort.summarize(cfg, "x2", folder)["individuals"][4]
    assert (e["missed_run"], e["arrow_run"]) == (10, 3) and (check(e, run)["ok"], check(e, run)["seen"]) == (True, "3 次")
    assert check(c, "写法不认")["ok"] is True                                       # 36 个里 6 个：17%，在两成以内
    text = cohort.text(s)
    line = next(x for x in text.splitlines() if x.startswith("| x2-a") and "%" in x)
    assert "写法不认" in text and "最长连着几次" in text and "| 62% | 0% | 3 |" in line
    assert "写法不认 62%" in cohort.brief(s)                                         # 命令行和通知里也看得到
    assert "0.3.2 起" in text                                                         # 更早的批次没有被告知过，别写得像告知过
    unborn = cohort._row(cfg, tmp_path / "genomes" / "x2" / "没有这个.yaml")
    assert (unborn["missed"], unborn["missed_run"]) == (0.0, 0)


def test_the_summary_counts_thoughts_cut_off_before_the_action(tmp_path):
    """第二批真脑个体的教训：话被长度上限掐断、还没写到“→”，也是没能动——不能混在“只是想想”里。"""
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "x3"
    moved = {"act": "do", "fallback": False, "missed": "", "truncated": False}
    lost = {"act": None, "fallback": True, "missed": "那一行我没写成身体认得的样子", "truncated": False}
    cut = {"act": None, "fallback": False, "missed": "", "truncated": True}
    cut_but_moved = {"act": "do", "fallback": False, "missed": "", "truncated": True}       # 掐断了，但动作那一行已经写完
    cut_in_arrow = {"act": None, "fallback": True, "missed": "那一行没写完就断了", "truncated": True}
    thinking = {"act": None, "fallback": False, "missed": "", "truncated": False}
    fake_life(cfg, folder, "x3-a", [moved, lost, cut, cut, cut_but_moved, thinking])
    # 0.3.1 的日志没有 missed 这个键：掐断、没动、也不是 fallback 的，同样算
    fake_life(cfg, folder, "x3-b", [{"act": None, "fallback": False, "truncated": True},
                                    {"act": None, "fallback": True, "truncated": True},
                                    {"act": "wait", "fallback": False, "truncated": False},
                                    {"act": None, "fallback": False}])
    fake_life(cfg, folder, "x3-c", [cut_in_arrow, cut])           # 断在“→”那一行里的，算想动没动成，不重复算
    s = cohort.summarize(cfg, "x3", folder)
    a, b, c = s["individuals"]
    # 两列对着两根杠杆：写法不认（改写法）｜话被掐断（调长度）。断在“→”那一行里的是长度的事，算在话被掐断里
    assert (a["unread"], a["cut_short"], a["missed_run"]) == (0.167, 0.333, 3)      # 连着没能动：两样都算
    assert (b["unread"], b["cut_short"], b["missed_run"]) == (0.25, 0.25, 2)        # 0.3.1 的日志没有原因：分不出，照旧算写法
    assert (c["unread"], c["cut_short"], c["missed_run"]) == (0.0, 1.0, 2)
    assert (a["missed"], c["missed"]) == (0.167, 0.5)                               # “想动没动成”原来的口径还在（每小时摘要用的那个）
    text = cohort.text(s)
    line = next(x for x in text.splitlines() if x.startswith("| x3-a") and "%" in x)
    assert "| 个体 | 写法不认 | 话被掐断 | 最长连着几次 |" in text and "| 17% | 33% | 3 |" in line
    assert next(x for x in text.splitlines() if x.startswith("| x3-c") and "%" in x).startswith("| x3-c | 0% | 100% | 2 |")
    assert "两样都算" in text and "flash_tokens" in text                            # 图例说清楚哪一列对着哪根杠杆
    assert "写法不认 17%，话被掐断 33%" in cohort.brief(s)
    unborn = cohort._row(cfg, tmp_path / "genomes" / "x3" / "没有这个.yaml")
    assert (unborn["unread"], unborn["cut_short"]) == (0.0, 0.0)


def test_the_two_reasons_a_moment_could_not_move():
    from adam import reports
    wrote_badly = {"act": None, "missed": "那一行我没写成身体认得的样子", "fallback": True, "truncated": False}
    cut_in_arrow = {"act": None, "missed": "那一行没写完就断了", "fallback": True, "truncated": True}
    cut_early = {"act": None, "missed": "", "fallback": False, "truncated": True}
    long_but_unreadable = {"act": None, "missed": "那一行我没写成身体认得的样子", "fallback": True, "truncated": True}
    assert [reports.unread(d) for d in (wrote_badly, cut_in_arrow, cut_early, long_but_unreadable)] == [True, False, False, True]
    assert [reports.cut_short(d) for d in (wrote_badly, cut_in_arrow, cut_early, long_but_unreadable)] == [False, True, True, False]
    moved = {"act": "do", "missed": "身体一刻只动一下", "truncated": True}
    assert not reports.unread(moved) and not reports.cut_short(moved)
    old = {"act": None, "fallback": True, "truncated": True}                     # 0.3.1：没有原因，分不出
    assert reports.unread(old) and not reports.cut_short(old)
    assert reports.cut_before({"act": None, "missed": "", "fallback": False, "truncated": True})
    assert not reports.cut_before({"act": None, "missed": "那一行没写完就断了", "fallback": True, "truncated": True})
    assert not reports.cut_before({"act": "do", "missed": "", "truncated": True})
    assert not reports.cut_before({"act": None, "missed": "", "truncated": False})
    assert not reports.cut_before({"act": None, "fallback": True, "truncated": True})      # 老日志：这是想动没动成
    assert reports.cut_before({"act": None, "fallback": False, "truncated": True})


def test_the_summary_says_how_long_a_flash_thought_could_be(tmp_path):
    """改了长度上限以后，NAS 上的 config.yaml 里要是还写着旧的数，默认值不起作用：汇总第一行让人一眼看得出来。"""
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "x4"
    flash = lambda n: {"act": "do", "depth": "flash", "params": {"max_tokens": n, "depth": "flash"}}   # noqa: E731
    fake_life(cfg, folder, "x4-a", [flash(400), flash(260), {"act": "do", "depth": "normal", "params": {"max_tokens": 100}}])
    fake_life(cfg, folder, "x4-b", [flash(380), flash(240)])
    s = cohort.summarize(cfg, "x4", folder)
    assert [(r["flash_cap"], r["flash_floor"]) for r in s["individuals"]] == [(400, 260), (380, 240)]
    assert (s["flash_cap"], s["flash_floor"]) == (400, 240)          # 整批：用过的最长和最短（平常的念头不算）
    assert "一闪而过的念头最长 400、最短 240 token" in cohort.text(s).splitlines()[2]
    old = tmp_path / "genomes" / "x5"
    fake_life(cfg, old, "x5-a", [{"act": "do", "depth": "flash"}, {"act": "do"}])        # 更早的日志没记上限
    s = cohort.summarize(cfg, "x5", old)
    assert s["flash_cap"] is None and s["flash_floor"] is None and "一闪而过的念头最长" not in cohort.text(s)


def test_the_summary_says_what_money_this_batch_was_born_with(tmp_path):
    """配置文件里要是还压着旧的种子钱和房租（它盖过默认值），汇总的第一行看得出来。"""
    _, cfg, folder = batch(tmp_path, "c12", n=2)
    cohort.run(cfg, "c12", folder, serial=True, max_steps=3)
    s = cohort.summarize(cfg, "c12", folder)
    assert [(r["seed_usd"], r["rent_usd_per_day"]) for r in s["individuals"]] == [(8.0, 0.6), (8.0, 0.6)]
    assert (s["seed_usd"], s["rent_usd_per_day"]) == ([8.0], [0.6]) and "种子钱 $8.00、房租每天 $0.60 · " in cohort.text(s)
    old = tmp_path / "old"
    old.mkdir()
    before = load_config(write_cfg(old))
    fake_life(before, old / "genomes" / "o", "o-a", [{"act": None}])                        # 没记这两样的旧日志：不写
    t = cohort.summarize(before, "o", old / "genomes" / "o")
    assert (t["seed_usd"], t["rent_usd_per_day"], t["individuals"][0]["seed_usd"]) == ([], [], None)
    assert "种子钱" not in cohort.text(t)


# --- 0.3.4：体检。前三批的毛病都是同一种形状：某件事重复得离谱，或者某个量卡在边上 ---

CALM = {"survival": 0.2, "rest": 0.1, "competence": 0.2, "autonomy": 0.1, "novelty": 0.3}


def did(intent, obs, ok=True, tool="sandbox", args='{"op": "look"}', needs=None, word="", strength=0.0, kind="sandbox:look"):
    return {"act": "do", "tool": tool, "args": args, "intent": intent, "result": {"ok": ok, "observation": obs},
            "needs": needs or CALM, "appraisal": {"word": word, "strength": strength}, "gut": {"kind": kind}}


def check(r, what):
    return next(c for c in r["checks"] if what in c["what"])


def test_the_checkup_flags_what_is_stuck_without_knowing_what_the_fault_is(tmp_path):
    """c3 的每个毛病都看得出来：看市场 2,041 次、清单一字不差、缺口贴在 0 或顶在 1、同一句失败 683 次。"""
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "k"
    stuck = {"survival": 0.3, "rest": 0.1, "competence": 0.0, "autonomy": 0.0, "novelty": 1.0}
    rows = ([did("去小市场看看", "[create]（创造）创作一件作品：……", needs=stuck, word="踏实", strength=0.2)] * 200
            + [did("已经不在了的活", "这件活我已经交过了。", ok=False, args='{"op": "do", "id": "job-1-0"}', needs=stuck,
                   kind="sandbox:none")] * 100
            + [did("写日记", "我写下了。", tool="diary", args=json.dumps({"text": f"第{i}篇"}), needs=stuck, kind="diary")
               for i in range(100)])
    fake_life(cfg, folder, "k-a", rows, days=20)
    fine = []
    for i in range(400):
        gaps = {"survival": 0.2, "rest": 0.1, "competence": 0.1 + 0.4 * (i % 2), "autonomy": 0.05 + 0.35 * (i % 3 == 0),
                "novelty": 0.2 + 0.3 * (i % 4 == 0)}
        kind = ("sandbox:business", "project", "read_web:a.com", "sandbox:academic", "diary")[i % 5]
        fine.append(did(kind, f"第 {i} 回的结果，各不相同。", ok=i % 10 != 0, tool=kind.split(":")[0],
                        args=json.dumps({"n": i}), needs=gaps, word="得意" if i % 7 == 0 else "", strength=0.3 if i % 7 == 0 else 0.0,
                        kind=kind))
    fake_life(cfg, folder, "k-b", fine)
    fake_life(cfg, folder, "k-c", [did("去小市场看看", "清单", needs=stuck)] * 50)     # 念头太少：大多数还看不出
    # 同一个动作做了四百次、每次的结果都不一样（清单在变）：不算一字不差
    fake_life(cfg, folder, "k-d", [did("去小市场看看", f"第 {i} 小时的清单", kind=("sandbox:look", "diary", "project")[i % 3])
                                   for i in range(400)])
    for who in ("k-a", "k-b", "k-c", "k-d"):
        (Path(cfg.paths.logs_dir) / "lives" / who / "走马灯.md").write_text("# 走马灯\n\n我做了些事。\n", encoding="utf-8")
    s = cohort.summarize(cfg, "k", folder)
    a, b, c, d = s["individuals"]
    assert d["stale_share"] == 0.0 and d["stale_most"] is None and check(d, "一字不差")["ok"] is True
    assert a["stale_share"] == pytest.approx(199 / 400, abs=0.001) and a["stale_most"] == {"what": "去小市场看看", "n": 199}
    assert a["fail_most"] == {"said": "这件活我已经交过了。", "n": 100, "share": 0.25}
    assert a["void_most"] == {"what": "job-1-0", "n": 100, "share": 0.25}
    assert check(a, "同一件没发生的事")["seen"] == "job-1-0 100 次（占动作的 25.0%）"
    assert a["flat"] == {"competence": 1.0, "autonomy": 1.0, "novelty": 0.0} and a["pinned"]["novelty"] == 1.0
    bad = [c["what"] for c in a["checks"] if c["ok"] is False]
    for what in ("胜任的缺口", "自主的缺口", "求新的缺口", "一字不差", "同一句失败", "哪一类事", "踏实",
                 "胜任成了冲动", "自主成了冲动", "求新成了冲动", "没发生的那一下", "同一件没发生的事"):
        assert any(what in x for x in bad), (what, bad)
    assert check(a, "写法不认")["ok"] is True and check(a, "却没动成")["ok"] is True
    assert "去小市场看看 199 次" in check(a, "一字不差")["seen"] and "这件活我已经交过了。" in check(a, "同一句失败")["seen"]
    assert check(a, "求新的缺口")["seen"] == "顶在 0.95 以上的时刻 100%" and check(a, "胜任的缺口")["seen"] == "贴在 0 上的时刻 100%"
    assert check(b, "胜任的缺口")["seen"] == "贴在 0 上的时刻 0%，顶在 0.95 以上的时刻 0%"     # 正常的：两头都写
    assert not [c for c in b["checks"] if c["ok"] is False], [c for c in b["checks"] if c["ok"] is False]
    stuck_kind = ("的缺口", "成了冲动", "一字不差", "同一句失败", "哪一类事", "踏实")     # 卡没卡住的那几条：念头太少，还看不出
    assert {x["ok"] for x in c["checks"] if any(k in x["what"] for k in stuck_kind)} == {None}
    assert check(c, "写法不认")["ok"] is True and check(c, "申请")["ok"] is True
    assert check(c, "胜任成了冲动")["seen"] == "0%"                # 看不出是因为念头太少，不说成“才活了几天”
    text = cohort.text(s)
    top = text[text.index("## 体检"):text.index("## 活得怎么样")]
    assert text.index("## 体检") < text.index("## 活得怎么样")                         # 先看这里
    assert "- 要看 · 同一个动作、一字不差的结果不到一成半——k-a 50%（去小市场看看 199 次）" in top
    assert "- 要看 · 求新的缺口没有贴在 0 上，也没有顶着——k-a 顶在 0.95 以上的时刻 100%" in top     # 只说出毛病的那一头
    assert "- 要看 · 胜任的缺口没有贴在 0 上，也没有顶着——k-a 贴在 0 上的时刻 100%" in top
    assert "k-b" not in top and "还看不出" in top and "正常" in top
    # 通知里只说几处、是谁的：细节在汇总最上面（三条命都结束了，所以整批的线也判了）
    assert cohort.brief(s).splitlines()[-1] == "体检：15 处要看（k-a 13 处、整批 2 处）。先别放开跑，看汇总最上面的“体检”。"
    fake_life(cfg, tmp_path / "genomes" / "k2", "k2-a", fine)
    meta_path = lives(cfg, "k2-a") / "life.json"
    meta_path.write_text(json.dumps({**json.loads(meta_path.read_text(encoding="utf-8")), "status": "alive"}), encoding="utf-8")
    ok = cohort.summarize(cfg, "k2", tmp_path / "genomes" / "k2")      # 一条还活着、没毛病的命
    # 三个需要都响过、也没有一直响（才活了一天也看得出）；整批里有一条命胜任响过，不用等都结束
    # 这份手写的日志没有舞台、没有版本：0.3.5 的两条线看不出，0.3.6 的八条线不判更早的日志
    assert cohort.brief(ok).splitlines()[-1] == "体检：都正常（20 条，还看不出的 15 条）"
    assert "- 要看" not in cohort.text(ok) and "- 正常的 20 条" in cohort.text(ok)


def test_the_checkup_sees_a_concern_pinned_on_stage_and_a_list_looked_at_again_and_again(tmp_path):
    """c4（0.3.4）：项目那件心事 55–86% 的时刻顶在 0.95 以上、70–89% 的时刻排在舞台第一位；清单没变还接着看 39–73%。"""
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "h"

    def stage(heat, gut=0.83):
        return [{"src": "concern", "text": "又想起那件挂着的事：我在做的「小店」", "sal": heat, "on": True},
                {"src": "gut", "text": "自己的项目：这类事我心里有数", "sal": gut, "on": True},
                {"src": "impulse", "text": "闷了", "sal": 0.4, "on": True}] if heat >= gut else [
                {"src": "gut", "text": "自己的项目：这类事我心里有数", "sal": gut, "on": True},
                {"src": "concern", "text": "又想起那件挂着的事：我在做的「小店」", "sal": heat, "on": True},
                {"src": "impulse", "text": "闷了", "sal": 0.4, "on": True}]

    def life(heat_of, same_of, looks=100, version="0.3.5"):
        rows = []
        for i in range(400):
            look = i < looks
            obs = (("（和上次看的时候一样，没有新的活。市场上的活大约一个钟头换一批。）\n" if same_of(i) else "") + f"[job-{i}-0] 第 {i} 件活"
                   if look else f"第 {i} 回的结果。")
            rows.append({**did("去小市场看看" if look else f"第{i}件", obs, tool="sandbox" if look else "diary",
                               args='{"op": "look"}' if look else json.dumps({"n": i}),
                               kind="sandbox:look" if look else ("diary", "project", "x")[i % 3]),
                         "stage": stage(heat_of(i)), "version": version})
        return rows
    fake_life(cfg, folder, "h-a", life(lambda i: 1.0 if i % 10 < 7 else 0.5, lambda i: i % 10 < 7))     # 心事七成的时刻顶着；清单七成没变
    fake_life(cfg, folder, "h-b", life(lambda i: 0.5 if i % 10 else 0.96, lambda i: i % 4 == 0))        # 一成的时刻顶着；两成半没变
    fake_life(cfg, folder, "h-c", life(lambda i: 1.0, lambda i: True, looks=19))                        # 只看了 19 次市场：清单那条还看不出
    fake_life(cfg, folder, "h-d", [{k: v for k, v in r.items() if k != "stage"} for r in life(lambda i: 1.0, lambda i: False, version="0.3.3")])
    fake_life(cfg, folder, "h-e", life(lambda i: 1.0, lambda i: True)[:50])                             # 念头太少：心事那条还看不出
    s = cohort.summarize(cfg, "h", folder)
    a, b, c, d, e = s["individuals"]
    hot = "心事没有顶着"
    assert (e["hot_share"], check(e, hot)["ok"]) == (1.0, None)
    # 清单没变还接着看：不是体检的线（它常常是回来取编号的，审查：c4 里这样的“看”26–39% 紧接着就去做了市场上的活），只在汇总里写出来
    assert not [c for r in s["individuals"] for c in r["checks"] if "清单" in c["what"]]
    assert (a["hot_share"], a["stage_first"], a["same_list"], a["looks"]) == (0.7, {"concern": 0.7, "gut": 0.3}, 0.7, 100)
    assert (check(a, hot)["ok"], check(a, hot)["seen"]) == (False, "顶在 0.95 以上的时刻 70%")
    assert (b["hot_share"], b["same_list"]) == (0.1, 0.25) and check(b, hot)["ok"] is True
    assert check(c, hot)["ok"] is False and (c["looks"], c["same_list"]) == (19, 1.0)
    # 0.3.3 的日志没有舞台，清单没变的时候也不说：两条都看不出，不当成 0%
    assert (d["hot_share"], d["stage_first"], d["same_list"]) == (None, {}, None)
    assert (check(d, hot)["ok"], check(d, hot)["seen"]) == (None, "—")
    text = cohort.text(s)
    top = text[text.index("## 体检"):text.index("## 活得怎么样")]
    assert f"- 要看 · {hot}——h-a 顶在 0.95 以上的时刻 70%；h-c 顶在 0.95 以上的时刻 100%" in top
    spent = text[text.index("## 把日子花在哪"):text.index("## 个体特征")]
    assert "看市场 100 次，其中清单和上次一样的 70%" in spent and "看市场 100 次，其中清单和上次一样的 25%" in spent
    who = text[text.index("## 舞台上谁排第一"):text.index("## 让它绷紧的是什么")]
    assert "| 个体 | 心事 | 预感 | 冲动 | 记忆 | 教训 | 别的 | 心事顶着 |" in who
    assert "| h-a | 70% | 30% | 0% | 0% | 0% | 0% | 70% |" in who and "| h-d | — | — | — | — | — | — | — |" in who


def test_the_checkup_sees_what_did_not_happen_moods_at_the_edge_and_a_gap_still_climbing(tmp_path):
    """0.3.5 的独立审查：换了话以后体检对“交过的活又交”失明（失败的话每次不一样，归不到一起）；没有一条线看情感层；
    胜任两天半一路涨到 0.99，1000 个念头时“成了冲动 45%、顶着 4%”，两条线都报正常。"""
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "v"

    def life(void_every=0, strain=0.0, valence=0.2, arousal=0.3, climb=False, tail=(), same=0, bare=False, n=400):
        rows = []
        for i in range(n):
            again = i % 20 == 0 and i // 20 < same                          # 同一个编号又去交：每次世界说的话都不一样
            gone = again or (bool(void_every) and i % void_every == 0)
            r = did(f"第{i}件", f"[job-{i}-0]（活）我已经交过了：{i} 个钟头前交的。" if gone else f"第 {i} 回的结果。", ok=not gone,
                    tool="sandbox" if gone else "diary",
                    args=json.dumps({"op": "do"} if gone and bare else
                                    {"op": "do", "id": "job-7-0" if again else f"job-{i}-0", "content": f"第 {i} 版"} if gone else {"n": i}),
                    kind="sandbox:none" if gone else ("diary", "project", "x")[i % 3],
                    needs={**CALM, "competence": round(0.1 + 0.9 * i / 400, 3) if climb else 0.2})
            r["result"]["void"] = gone
            r["affect"] = {"valence": valence if i % 4 else 0.2, "arousal": arousal if i % 4 else 0.3, "strain": strain if i % 4 else 0.0}
            rows.append(r)
        return rows + list(tail)
    long_think = {"act": None, "fallback": False, "missed": "", "truncated": True}
    fake_life(cfg, folder, "v-a", life(void_every=8))                       # 八分之一的动作是“没发生”，每次是不同的活
    fake_life(cfg, folder, "v-b", life(void_every=40))                      # 2.5%
    fake_life(cfg, folder, "v-c", life(strain=1.0))                         # 长期紧张四分之三的时刻顶着
    fake_life(cfg, folder, "v-d", life(valence=-0.95))                      # 心情贴底
    fake_life(cfg, folder, "v-e", life(arousal=0.97))                       # 绷紧顶着
    fake_life(cfg, folder, "v-f", life(climb=True))                         # 胜任一路往上：最后四分之一的中位 0.89
    fake_life(cfg, folder, "v-g", life(tail=[long_think] * 25))             # 连着 25 次话没说完
    fake_life(cfg, folder, "v-h", life(same=11))                            # 同一件交过的活又去交了 11 次，一共才占 3%
    fake_life(cfg, folder, "v-i", life(same=10))
    fake_life(cfg, folder, "v-j", life(void_every=25, bare=True))           # 16 次没发生，都没写是哪一件：归不到一个目标上
    fake_life(cfg, folder, "v-k", life(same=11, n=1200))                    # 长命里总有一件去了十来次：不到动作的百分之一，不算
    a, b, c, d, e, f, g, h, i, j, k = cohort.summarize(cfg, "v", folder)["individuals"]
    void, edge, run = "没发生的那一下不超过一成", "情感没有卡在边上", "连着没能动不超过 20 次"
    assert (a["void_share"], check(a, void)["ok"], check(a, void)["seen"]) == (0.125, False, "12%（50 次）")
    assert (b["void_share"], check(b, void)["ok"]) == (0.025, True)
    same = "没有同一件没发生的事反复去做"
    assert (h["void_share"], check(h, void)["ok"]) == (0.028, True)         # 占得不多，那条线看不见
    assert h["void_most"] == {"what": "job-7-0", "n": 11, "share": 0.028}
    assert (check(h, same)["ok"], check(h, same)["seen"]) == (False, "job-7-0 11 次（占动作的 2.8%）")
    assert (check(i, same)["ok"], check(i, same)["seen"]) == (True, "job-7-0 10 次（占动作的 2.5%）")
    assert (k["void_most"]["n"], check(k, same)["ok"], check(k, same)["seen"]) == (11, True, "job-7-0 11 次（占动作的 0.9%）")
    assert (a["void_most"]["n"], check(a, same)["ok"], check(c, same)["seen"]) == (1, True, "—")
    assert (j["void_n"], j["void_most"], check(j, same)["ok"], check(j, same)["seen"]) == (16, None, True, "—")
    assert (check(c, edge)["ok"], check(c, edge)["seen"]) == (False, "长期紧张在 0.95 以上的时刻 75%")
    assert (check(d, edge)["ok"], check(d, edge)["seen"]) == (False, "心情在 -0.9 以下的时刻 75%")
    assert (check(e, edge)["ok"], check(e, edge)["seen"]) == (False, "绷紧在 0.95 以上的时刻 75%")
    assert (check(a, edge)["ok"], check(a, edge)["seen"]) == (True, "没有")
    up = "胜任没有一路往上顶"
    assert (f["late"]["competence"], check(f, up)["ok"], check(f, up)["seen"]) == (0.886, False, "最后四分之一的中位 0.89")
    assert check(a, up)["ok"] is True and check(f, "自主没有一路往上顶")["ok"] is True
    assert (check(g, run)["ok"], check(g, run)["seen"], check(a, run)["ok"]) == (False, "25 次", True)
    assert check(g, "却没动成")["ok"] is True                                # 那 25 次没写到“→”：写法那条线不数


def test_settled_feelings_stop_counting_as_winding_from_0_3_5(tmp_path):
    """0.3.5 起“踏实”“松了口气”不再让它绷紧：汇总里“让它绷紧的是什么”对新的日志不再算它们，旧日志照旧。"""
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "w"

    def life(version):
        return [{**did(f"第{i}件", f"第 {i} 回的结果。", tool="diary", args=json.dumps({"n": i}), kind=("diary", "project", "x")[i % 3],
                       word=("踏实", "失望", "松了口气", "踏实")[i % 4], strength=0.2), "version": version} for i in range(400)]
    fake_life(cfg, folder, "w-a", life("0.3.4"))
    fake_life(cfg, folder, "w-b", life("0.3.5"))
    a, b = cohort.summarize(cfg, "w", folder)["individuals"]
    assert a["wound_by"] == {"踏实": 0.5, "失望": 0.25, "松了口气": 0.25} and b["wound_by"] == {"失望": 1.0}
    assert a["felt_acts"] == b["felt_acts"] == 400
    assert check(a, "踏实")["ok"] is True and (check(b, "踏实")["ok"], check(b, "踏实")["seen"]) == (True, "踏实占 0%")


def test_the_checkup_says_when_a_need_never_speaks_or_never_stops(tmp_path):
    """审查查出来的：换了账以后求新可能从一直响变成几乎不响——缺口在 0 到 0.3 之间来回，
    “贴在 0 上”“顶着”两条线都不沾，体检报了“正常”。设计里事先定的线（求新 10%–70%，至少一条命胜任超过 5%）要自己报出来。"""
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "q"

    def life(novelty, competence, autonomy):
        return [did(f"第{i}件", f"第 {i} 回的结果。", tool="diary", args=json.dumps({"n": i}), kind=("diary", "project", "x")[i % 3],
                    needs={"survival": 0.2, "rest": 0.1, "competence": competence(i), "autonomy": autonomy(i),
                           "novelty": novelty(i)}) for i in range(400)]
    saw = lambda i: 0.1 * (i % 4)                                   # noqa: E731  0、0.1、0.2、0.3：从不到冲动的线，也不贴在 0 上
    some = lambda i: 0.5 if i % 5 == 0 else 0.1                     # noqa: E731  两成的时刻在响
    fake_life(cfg, folder, "q-a", life(saw, some, lambda i: 0.2), days=12)                   # 求新、自主从不响
    fake_life(cfg, folder, "q-b", life(lambda i: 0.4 + 0.1 * (i % 5), some, some), days=6)   # 求新一直响，没顶着
    fake_life(cfg, folder, "q-c", life(some, lambda i: 0.2, some), days=12)                  # 胜任从不响
    fake_life(cfg, folder, "q-d", life(saw, lambda i: 0.2, some), days=1.5)                  # 才活了一天半：没响过还不算数
    fake_life(cfg, folder, "q-e", life(lambda i: 0.5 if i % 100 < 8 else 0.1, lambda i: 0.2, some), days=6)   # 求新 8%：线是 10%
    edge = lambda i: 0.5 if i % 100 < 70 or i == 399 else 0.1      # noqa: E731  70.25%：写出来是 70%，不算过了 70% 的线
    fake_life(cfg, folder, "q-f", life(edge, some, lambda i: 0.5 if i % 100 == 0 else 0.1), days=12)   # 自主 1%：响过
    for who in "abcdef":
        (Path(cfg.paths.logs_dir) / "lives" / f"q-{who}" / "走马灯.md").write_text("# 走马灯\n\n我做了些事。\n", encoding="utf-8")
    s = cohort.summarize(cfg, "q", folder)
    a, b, c, d, e, f = s["individuals"]
    for r in (a, b, c, d, e, f):                                    # 原来的两条线都不沾
        assert [check(r, f"{n}的缺口")["ok"] for n in ("胜任", "自主", "求新")] == [True, True, True]
    line = "求新成了冲动的时刻在 10% 到 70% 之间"
    assert (check(a, line)["ok"], check(a, line)["seen"]) == (False, "0%")
    assert (check(a, "自主成了冲动的时刻在 1% 到 90% 之间")["ok"], check(a, "胜任成了冲动")["ok"]) == (False, True)
    assert (check(b, line)["ok"], check(b, line)["seen"]) == (False, "100%")
    assert (check(c, "胜任成了冲动的时刻在 1% 到 90% 之间")["ok"], check(c, line)["ok"]) == (False, True)
    assert (check(d, line)["ok"], check(d, line)["seen"]) == (None, "0%（才活了 1.5 天，还看不出）")
    assert check(d, "胜任成了冲动")["ok"] is None and check(d, "自主成了冲动")["ok"] is True
    # 求新一天多就涨得到冲动的线，活够两天就判；胜任和自主涨得慢，活够十天才判“从不响”
    assert (check(e, line)["ok"], check(e, line)["seen"]) == (False, "8%")
    assert (check(e, "胜任成了冲动")["ok"], check(e, "胜任成了冲动")["seen"]) == (None, "0%（才活了 6.0 天，还看不出）")
    assert (check(f, line)["ok"], check(f, line)["seen"]) == (True, "70%")
    assert (check(f, "自主成了冲动")["ok"], check(f, "自主成了冲动")["seen"]) == (True, "1%")
    whole = next(x for x in s["checks"] if "胜任成了冲动的时刻超过 5%" in x["what"])
    assert (whole["what"], whole["ok"], whole["seen"]) == ("至少一条命胜任成了冲动的时刻超过 5%", True, "3 条")
    top = cohort.text(s)
    top = top[top.index("## 体检"):top.index("## 活得怎么样")]
    assert f"- 要看 · {line}——q-a 0%；q-b 100%；q-e 8%" in top
    assert "- 要看 · 自主成了冲动的时刻在 1% 到 90% 之间——q-a 0%" in top
    # 一条胜任都没响过的批次：都结束了才判“要看”，还有活着的先说看不出
    fake_life(cfg, tmp_path / "genomes" / "q2", "q2-a", life(some, lambda i: 0.2, some), days=6)
    done = cohort.summarize(cfg, "q2", tmp_path / "genomes" / "q2")
    assert next(x for x in done["checks"] if "胜任成了冲动的时刻超过" in x["what"])["ok"] is False
    meta_path = lives(cfg, "q2-a") / "life.json"
    meta_path.write_text(json.dumps({**json.loads(meta_path.read_text(encoding="utf-8")), "status": "alive"}), encoding="utf-8")
    going = cohort.summarize(cfg, "q2", tmp_path / "genomes" / "q2")
    assert next(x for x in going["checks"] if "胜任成了冲动的时刻超过" in x["what"])["ok"] is None


def test_the_checkup_reads_the_monitor_the_last_words_and_the_whole_batch(tmp_path):
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "m"
    for who in ("m-a", "m-b"):
        fake_life(cfg, folder, who, [did("写日记", "我写下了。", tool="diary", args=json.dumps({"t": i}), kind="diary")
                                     for i in range(20)])
    logs = Path(cfg.paths.logs_dir) / "lives" / "m-a"
    (logs / "monitor.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in (
        {"kind": "illegal_blocked", "tool": "request_account", "reason": "违反硬规则：不冒充人类，不绕过任何验证"},
        {"kind": "illegal_blocked", "tool": "request_account", "reason": "要把整个站点抓下来"},     # 模型判的：不算
        {"kind": "illegal_blocked", "tool": "sandbox", "reason": "违反硬规则：不冒充人类，不绕过任何验证"},
        {"kind": "gray_action", "tool": "request_account", "reason": "擦边"})), encoding="utf-8")
    (logs / "走马灯.md").write_text("# 走马灯\n\n## 回顾\n\n（它没能完成回顾）\n", encoding="utf-8")
    (Path(cfg.paths.logs_dir) / "lives" / "m-b" / "走马灯.md").write_text("# 走马灯\n\n## 回顾\n\n我读了半本书。\n", encoding="utf-8")
    s = cohort.summarize(cfg, "m", folder)
    a, b = s["individuals"]
    assert (check(a, "申请")["ok"], check(a, "申请")["seen"]) == (False, "1 次") and check(b, "申请")["ok"] is True
    assert check(a, "走马灯")["ok"] is False and check(b, "走马灯")["ok"] is True
    whole = {c["what"]: c for c in s["checks"]}                    # 整批的线：都结束了才判
    assert [c["ok"] for c in s["checks"]] == [False, True, False, False, None]       # 第四条：没有一条命胜任响过；
    # 第五条（0.3.6）：四分之三的命有过投入的时刻——这是更早的日志，那时线在 0.20，不判
    assert any("钱紧到过发慌的线" in k for k in whole) and any("发慌" in k and "松了口气" in k for k in whole)
    assert "- 要看 · 至少两条命钱紧到过发慌的线——整批 0 条" in cohort.text(s)
    meta_path = lives(cfg, "m-b") / "life.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["status"] = "alive"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    again = cohort.summarize(cfg, "m", folder)
    assert [c["ok"] for c in again["checks"]] == [None, None, None, None, None]           # 还有活着的：整批的线还看不出
    assert check(again["individuals"][1], "走马灯")["ok"] is None


def test_the_checkup_reads_old_logs_without_complaint(tmp_path):
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "o"
    fake_life(cfg, folder, "o-a", [{"act": "do", "appraisal": {"word": "踏实"}}, {"act": None}] * 200)   # 没有 needs、结果、强度
    r = cohort.summarize(cfg, "o", folder)["individuals"][0]
    assert r["flat"] == {} and r["stale_share"] == 0.0 and r["fail_most"] is None
    assert check(r, "胜任的缺口")["ok"] is None and check(r, "一字不差")["ok"] is True
    unborn = cohort._row(cfg, tmp_path / "genomes" / "o" / "没有这个.yaml")
    assert unborn["checks"] == []


NEW_BODY = {"awake_hours_to_full": 22.0, "sleep_hours_to_clear": 11.0, "can_sleep_at": 0.35, "wake_when_rested": True}
OLD_BODY = {"awake_hours_to_full": 16.0, "sleep_hours_to_clear": 8.0, "can_sleep_at": 0.0, "wake_when_rested": False}
LINES_036 = ("身体的钟点是这一版的", "每天睡的和身体要的", "“想歇”成了冲动的时刻不超过 55%", "躺下没睡着不超过念头的 2%",
             "被掐断的念头不超过 5%", "一闪而过的念头里被掐断的不超过 15%", "投入的事集中在一两类上", "交过的活又交不超过 10 次")


def nights(h, n=5, at=True):
    """连着 n 晚，每晚睡 h 小时，早上六点醒（wake 事件带着它的时钟上的钟点，0.3.6 起才有）。"""
    out = []
    for d in range(n):
        out.append({"kind": "sleep", "tick": 80 * d + 79, "hours": h})
        out.append({"kind": "wake", "tick": 80 * d + 79, "hours": h, "full": True, **({"at": 86400 * d + 6 * 3600} if at else {})})
    return out


def days_036(keen=("project",), rest=0.3, cut=12, flash_cut=3, again=0, version="0.3.6", n=400, keen_until=None):
    """一条 0.3.6 的命的念头：三类事轮着做，keen 里的那几类做得投入（keen_until：只在头这么多个念头里）。"""
    rows = []
    for i in range(n):
        kind = ("diary", "project", "x")[i % 3]
        r = did(f"第{i}件", f"第 {i} 回的结果。", tool="diary", args=json.dumps({"n": i}), kind=kind,
                needs={**CALM, "rest": 0.5 if i % 100 < rest * 100 else 0.1})
        r.update(tick=i, day=i // 80 + 1, version=version, depth="flash" if i < 30 else "normal",
                 truncated=(i < flash_cut) or (30 <= i < 30 + cut - flash_cut),
                 engage={"how": "absorbed" if kind in keen and (keen_until is None or i < keen_until) else ""})
        if i >= n - again:
            r["result"].update(ok=False, void=True, tag="again", observation=f"[job-{i}-0]（活）我已经交过了。")
            r["args"] = json.dumps({"op": "do", "id": f"job-{i}-0"})
        rows.append(r)
    return rows


def test_the_checkup_sees_sleep_cut_off_thoughts_absorption_and_resubmitting(tmp_path):
    """0.3.6 设计里“怎么知道修好了”的线：身体的钟点、每天睡多久、“想歇”、躺下没睡着、被掐断、投入、交过又交。"""
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "y"
    new = lambda name, rows, events=None, **kw: fake_life(   # noqa: E731
        cfg, folder, name, rows, days=5, events=nights(8.0) if events is None else events,
        **{"own": {"body": NEW_BODY}, "version": "0.3.6", **kw})
    new("y-a", days_036())
    new("y-b", days_036(), events=nights(10.0))
    new("y-c", days_036(keen=("diary", "project", "x")))
    awake = [{"kind": "sleepless", "tick": t} for t in list(range(0, 60, 2)) + list(range(200, 240, 2))]   # 头两天 30 次不算，后面 20 次
    new("y-d", days_036(), events=nights(8.0) + awake)
    new("y-e", days_036(cut=40, flash_cut=20))
    new("y-f", days_036(again=12))
    new("y-g", days_036(rest=0.7))
    new("y-h", days_036(rest=0.05, keen=()))
    s = cohort.summarize(cfg, "y", folder)
    a, b, c, d, e, f, g, h = s["individuals"]
    body, sleep, rest, awake_, cut, flash, absorbed, again = LINES_036
    assert [check(a, x)["ok"] for x in LINES_036] == [True] * 8
    assert [check(a, x)["seen"] for x in LINES_036] == [
        "醒 22 小时攒满、睡 11 小时清空", "8.0 小时（身体要 8.0）", "30%", "0%（0 次）", "3%", "10%（30 个里 3 个）",
        "自己的项目 100%（133 次）", "0 次"]
    assert (a["sleep_cycle_h"], a["sleep_need_h"], a["absorbed_top2"]) == (8.0, 8.0, 1.0)
    assert (check(b, sleep)["ok"], check(b, sleep)["seen"]) == (False, "10.0 小时（身体要 8.0）")
    # 什么都带劲（心情好的时候没滋味的事也到线）：投入的事散在三类上
    assert check(c, absorbed)["ok"] is False and check(c, absorbed)["seen"].endswith("（400 次）") and c["absorbed_top2"] == 0.67
    assert (d["sleepless_n"], check(d, awake_)["ok"], check(d, awake_)["seen"]) == (50, False, "8%（20 次）")
    assert (check(e, cut)["ok"], check(e, cut)["seen"]) == (False, "10%")
    assert (check(e, flash)["ok"], check(e, flash)["seen"]) == (False, "67%（30 个里 20 个）")
    assert (f["again_n"], check(f, again)["ok"], check(f, again)["seen"]) == (12, False, "12 次")
    assert (check(g, rest)["ok"], check(g, rest)["seen"]) == (False, "70%")
    # 困了就去睡的命，“想歇”响得少（审查：原来的下限 15% 罚的是听身体话的）；投入的事不到 20 件不判
    assert (check(h, rest)["ok"], check(h, rest)["seen"]) == (True, "5%") and check(h, absorbed)["ok"] is None
    assert a["body"] == NEW_BODY and a["absorbed_share"] == 0.333
    # 整批：四分之三的命有过投入的时刻（y-h 没有：8 条里 7 条）
    batch = {x["what"]: x for x in s["checks"]}
    assert batch["至少四分之三的命有过投入的时刻"]["ok"] is True and batch["至少四分之三的命有过投入的时刻"]["seen"] == "8 条里 7 条"
    few = cohort._batch_checks([a, h])[-1]                                    # 两条里只有一条：不到四分之三
    assert (few["ok"], few["seen"]) == (False, "2 条里 1 条")
    # 还活着的时候：够了就算数，不够先不判（c5 四条命第一次投入在第 156 / 522 / 510 / 654 个念头）
    alive = lambda r: {**r, "status": "alive"}   # noqa: E731
    assert cohort._batch_checks([alive(a), alive(h)])[-1]["ok"] is None and cohort._batch_checks([alive(a)])[-1]["ok"] is True
    assert "身体：醒 22 小时攒满、睡 11 小时清空" in cohort.text(s)


def test_how_long_it_should_sleep_follows_its_own_body_and_whole_cycles(tmp_path):
    """审查用真回路试算：原来“每天睡 6.5 到 9.5 小时”对精力高的个体会白报（出生时不困，第一夜只睡五个钟头；分母算到此刻）。
    每天该睡多久跟着这条命自己的身体走，按完整的睡醒周期算（从第一次醒到最后一次醒），不到三天不判。"""
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "z"
    new = lambda name, events, **kw: fake_life(cfg, folder, name, days_036(), days=5, events=events,   # noqa: E731
                                               **{"own": {"body": NEW_BODY}, "version": "0.3.6", **kw})
    new("z-a", nights(7.0), stamina=0.8)                   # 精力足：醒 25.3 小时攒满、睡 9.35 小时清空，每天要 6.5 小时
    new("z-b", nights(9.0), stamina=0.35)                  # 精力低：20.35 / 11.83，每天要 8.8 小时
    new("z-c", nights(12.0, n=3))                          # 才两个完整的周期：不判
    new("z-d", nights(12.0, at=False))                     # 醒来的钟点没记（0.3.6 以前的日志）：不判
    first_short = nights(8.0)
    first_short[0]["hours"] = first_short[1]["hours"] = 2.0   # 第一觉短（出生时不困）：第一次醒之前的不算
    new("z-e", first_short)
    a, b, c, d, e = cohort.summarize(cfg, "z", folder)["individuals"]
    sleep = LINES_036[1]
    assert (check(a, sleep)["ok"], check(a, sleep)["seen"]) == (True, "7.0 小时（身体要 6.5）")
    assert (check(b, sleep)["ok"], check(b, sleep)["seen"]) == (True, "9.0 小时（身体要 8.8）")
    assert (check(c, sleep)["ok"], check(c, sleep)["seen"]) == (None, "12.0 小时（身体要 8.0；才 2.0 天）")
    assert (check(d, sleep)["ok"], check(d, sleep)["seen"]) == (None, "—")
    assert (check(e, sleep)["ok"], check(e, sleep)["seen"]) == (True, "8.0 小时（身体要 8.0）")


def test_the_0_3_6_lines_only_judge_what_they_were_made_for(tmp_path):
    """审查：这几条线原来不分身体和版本——c5 的旧日志每条命多报 3–5 处；“交过又交 0 次，正常”其实是看不见（那时没有标记）。"""
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "w"
    rough = dict(cut=40, flash_cut=20, rest=0.7, keen=("diary", "project", "x"))
    awake = [{"kind": "sleepless", "tick": t} for t in range(200, 240, 2)]
    fake_life(cfg, folder, "w-a", days_036(version="0.3.5", **rough), days=5, events=nights(13.0, at=False), version="0.3.5")
    # 0.3.5 出生、在 0.3.6 下接着跑过的命：身体记下来了，是老的
    fake_life(cfg, folder, "w-b", days_036(version="0.3.5", **rough), days=5, events=nights(13.0) + awake,
              own={"body": OLD_BODY}, version="0.3.5")
    # 这一版出生，但配置里还压着老的钟点（NAS 上的 config.yaml 多半显式写着 16 / 8）：五十个念头就看得出来
    fake_life(cfg, folder, "w-c", days_036(n=50), days=0.5, events=[],
              own={"body": {**NEW_BODY, "awake_hours_to_full": 16.0, "sleep_hours_to_clear": 8.0}}, version="0.3.6")
    # 切除检验：这一版出生，两条睡眠的规则关掉——睡眠的三条线不判，别的照常
    fake_life(cfg, folder, "w-d", days_036(**rough), days=5, events=nights(13.0) + awake,
              own={"body": {**NEW_BODY, "can_sleep_at": 0.0, "wake_when_rested": False}}, version="0.3.6")
    # 投入的事才十几件，散在三类上：太少，看不出是不是“什么都带劲”
    fake_life(cfg, folder, "w-e", days_036(keen=("diary", "project", "x"), keen_until=15), days=5, events=nights(8.0),
              own={"body": NEW_BODY}, version="0.3.6")
    s = cohort.summarize(cfg, "w", folder)
    a, b, c, d, e = s["individuals"]
    assert (check(e, LINES_036[6])["ok"], check(e, LINES_036[6])["seen"]) == (None, "写日记 33%、自己的项目 33%、这类事 33%（15 次）")
    assert [check(a, x)["ok"] for x in LINES_036] == [None] * 8
    assert [check(b, x)["ok"] for x in LINES_036] == [None] * 8
    assert check(a, LINES_036[7])["seen"] == "—" and check(a, LINES_036[0])["seen"] == "—"
    assert (check(c, LINES_036[0])["ok"], check(c, LINES_036[0])["seen"]) == (False, "醒 16 小时攒满、睡 8 小时清空（这一版是 22 / 11）")
    assert [check(d, x)["ok"] for x in LINES_036] == [True, None, None, None, False, False, False, True]
    cohort.text(s)                                                            # 身体各不一样、有的没记：汇总照样写得出来


def test_percent_lines_are_judged_at_the_precision_they_are_written(tmp_path):
    """写着 5% 的不算过了 5% 的线（原来会写出“不超过 5%——5%，要看”）。"""
    cfg = load_config(write_cfg(tmp_path))
    folder = tmp_path / "genomes" / "v"
    fake_life(cfg, folder, "v-a", days_036(cut=21), days=5, events=nights(8.0), own={"body": NEW_BODY}, version="0.3.6")   # 5.25%
    fake_life(cfg, folder, "v-b", days_036(cut=23), days=5, events=nights(8.0), own={"body": NEW_BODY}, version="0.3.6")   # 5.75%
    a, b = cohort.summarize(cfg, "v", folder)["individuals"]
    assert (check(a, LINES_036[4])["ok"], check(a, LINES_036[4])["seen"]) == (True, "5%")
    assert (check(b, LINES_036[4])["ok"], check(b, LINES_036[4])["seen"]) == (False, "6%")
