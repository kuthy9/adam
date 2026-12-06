from pathlib import Path

import httpx
import pytest

import adam.life
from adam.cli import main
from adam.config import load_config
from adam.life import Life, current_life_id
from adam.tools import build_toolbox
from adam.tools.accounts import AccountDesk

ROOT = Path(__file__).resolve().parent.parent
GEN1 = str(ROOT / "genomes" / "gen1.yaml")
PAGE = httpx.MockTransport(lambda r: httpx.Response(200, text="<p>网页</p>", headers={"content-type": "text/html"}))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(adam.life, "build_toolbox",
                        lambda cfg, desk, world=None, transport=None: build_toolbox(cfg, desk, world, PAGE))


def write_cfg(tmp_path, extra=""):
    p = tmp_path / "config.yaml"
    p.write_text(f"paths:\n  data_dir: {tmp_path / 'data'}\n  logs_dir: {tmp_path / 'logs'}\n{extra}",
                 encoding="utf-8")
    return str(p)


SIM = "clock:\n  simulated: true\nworld:\n  mode: sandbox\n"


def born(tmp_path):
    cfg_path = write_cfg(tmp_path, SIM)
    assert main(["--config", cfg_path, "birth", "--genome", GEN1]) == 0
    return cfg_path


def current_life(cfg_path):
    cfg = load_config(cfg_path)
    return Life.resume(current_life_id(cfg), cfg)


def test_birth_run_status_in_simulation(tmp_path, capsys):
    cfg_path = born(tmp_path)
    life_id = current_life_id(load_config(cfg_path))
    assert life_id and life_id.startswith("gen1-a")
    assert main(["--config", cfg_path, "run", "--max-steps", "5"]) == 0
    assert main(["--config", cfg_path, "status"]) == 0
    out = capsys.readouterr().out
    assert "余额" in out and "$" in out and life_id in out and "能量" not in out
    for word in ("大脑：default", "活着的第", "需要的缺口", "挂在心上的事", "在乎的东西", "预感", "我是谁",
                 "脑子：清醒", "热度", "投入", "长期紧张"):
        assert word in out, word


def test_cli_brain_lists_and_switches(tmp_path, capsys):
    cfg_path = write_cfg(tmp_path, SIM + "brains:\n  b2:\n    provider: mock\n    mock_seed: 9\n")
    assert main(["--config", cfg_path, "birth", "--genome", GEN1]) == 0
    assert main(["--config", cfg_path, "run", "--max-steps", "2"]) == 0
    assert main(["--config", cfg_path, "brain"]) == 0
    out = capsys.readouterr().out
    assert "default" in out and "b2" in out
    assert main(["--config", cfg_path, "brain", "nope"]) == 1
    assert main(["--config", cfg_path, "brain", "b2"]) == 0
    assert main(["--config", cfg_path, "run", "--max-steps", "2"]) == 0
    life = current_life(cfg_path)
    assert life.meta["brain"] == "b2"
    assert [e["to"] for e in life.log.read("events.jsonl") if e["kind"] == "brain_swap"] == ["b2"]
    assert any(m["kind"] == "intervention" and m.get("how") == "brain" for m in life.log.read("monitor.jsonl"))


def test_run_without_life_and_without_auto_birth_fails(tmp_path):
    assert main(["--config", write_cfg(tmp_path), "run", "--once"]) == 1


def test_run_refuses_v01_life(tmp_path, capsys):
    cfg_path = write_cfg(tmp_path, SIM)
    d = tmp_path / "data" / "lives" / "OLD"
    d.mkdir(parents=True)
    (d / "life.json").write_text('{"life_id": "OLD", "version": "0.1.1"}', encoding="utf-8")
    (tmp_path / "data" / "current").write_text("OLD", encoding="utf-8")
    assert main(["--config", cfg_path, "run", "--once"]) == 1
    assert "v0.1" in capsys.readouterr().out


def test_run_auto_births_v3_after_the_old_life_has_died(tmp_path, capsys):
    # 升级的路：旧的那条命用旧代码走完临终以后，v3 的容器一启动就自己诞生第一条 v3 的命
    cfg_path = write_cfg(tmp_path, SIM)
    d = tmp_path / "data" / "lives" / "OLD"
    d.mkdir(parents=True)
    (d / "life.json").write_text('{"life_id": "OLD", "version": "0.2.1", "status": "dead"}', encoding="utf-8")
    (tmp_path / "data" / "current").write_text("OLD", encoding="utf-8")
    assert main(["--config", cfg_path, "run", "--max-steps", "2", "--auto-birth", GEN1]) == 0
    new_id = current_life_id(load_config(cfg_path))
    assert new_id != "OLD" and new_id.startswith("gen1-a") and current_life(cfg_path).tick == 2
    (d / "life.json").write_text('{"life_id": "OLD2", "version": "0.2.1", "status": "alive"}', encoding="utf-8")
    (tmp_path / "data" / "current").write_text("OLD", encoding="utf-8")
    assert main(["--config", cfg_path, "run", "--max-steps", "2", "--auto-birth", GEN1]) == 1   # 还活着的旧命不动它
    assert current_life_id(load_config(cfg_path)) == "OLD"


def test_give_adds_money_and_message(tmp_path):
    cfg_path = born(tmp_path)
    assert main(["--config", cfg_path, "give", "20", "--note", "撑住"]) == 0
    life = current_life(cfg_path)
    assert life.wallet.balance == pytest.approx(28.0)   # 沙盒的种子钱是 $8
    msg = life.desk.take_messages(life.life_id)[0]
    assert "Kris" in msg and "20.00" in msg and "撑住" in msg
    assert life.log.read("monitor.jsonl")[-1]["kind"] == "intervention"


def test_earn_and_spend_record_real_money(tmp_path):
    cfg_path = born(tmp_path)
    assert main(["--config", cfg_path, "earn", "12.5", "--source", "Stripe 付款"]) == 0
    assert main(["--config", cfg_path, "spend", "2.5", "--what", "域名"]) == 0
    life = current_life(cfg_path)
    assert life.wallet.balance == pytest.approx(18.0)
    msgs = life.desk.take_messages(life.life_id)
    assert any("Stripe 付款" in m for m in msgs) and any("域名" in m for m in msgs)


def test_requests_grant_deny_revoke(tmp_path, capsys):
    cfg_path = born(tmp_path)
    desk = AccountDesk(Path(load_config(cfg_path).paths.data_dir))
    desk.request("L", "stripe", "收款", "付款链接")
    rid = desk.request("L", "github", "放网站", "Pages")
    main(["--config", cfg_path, "requests"])
    out = capsys.readouterr().out
    assert "stripe" in out and rid in out
    assert main(["--config", cfg_path, "grant", "stripe", "--note", "只能收款"]) == 0
    assert main(["--config", cfg_path, "deny", rid, "--reason", "还不需要"]) == 0
    assert desk.pending() == []
    assert main(["--config", cfg_path, "revoke", "stripe"]) == 0
    assert desk.is_revoked("stripe")


def test_example_config_loads():
    from adam.genome import HARD_RULES, load_genome
    cfg = load_config(ROOT / "config.example.yaml")
    assert cfg.llm.provider == "mock" and cfg.wallet.seed_usd == 100.0 and cfg.wallet.monthly_cap_usd == 30.0
    assert cfg.world.mode == "real" and cfg.clock.simulated is False and cfg.tools.services == {}
    g = load_genome(ROOT / "genomes" / "gen1.yaml")
    assert g.id == "gen1-a" and all(r in g.red_lines for r in HARD_RULES)


def test_cli_brain_explains_an_incomplete_entry(tmp_path, capsys):
    cfg_path = write_cfg(tmp_path, SIM + "brains:\n  typo:\n    provider: opnai\n    api_key_env: K\n")
    assert main(["--config", cfg_path, "birth", "--genome", GEN1]) == 0
    capsys.readouterr()
    assert main(["--config", cfg_path, "brain", "typo"]) == 1
    assert "provider" in capsys.readouterr().out


def test_status_shows_the_caps_that_apply(tmp_path, capsys):
    cfg_path = write_cfg(tmp_path, SIM + "wallet:\n  life_cap_usd: 5\n")
    assert main(["--config", cfg_path, "birth", "--genome", GEN1]) == 0
    capsys.readouterr()
    assert main(["--config", cfg_path, "status"]) == 0
    out = capsys.readouterr().out
    assert "不设每月上限" in out and "上限 $30" not in out             # 模拟时钟：每月上限不起作用，就不要写得像起作用
    assert "时钟：模拟" in out and "世界：沙盒" in out                   # 出生时定下的，写出来免得猜
    assert "这条命调用大脑已花：$0.00 / 上限 $5.00" in out
    (tmp_path / "r").mkdir()
    real = write_cfg(tmp_path / "r", "world:\n  mode: sandbox\n")      # 真实时钟、没设每条命的上限
    assert main(["--config", real, "birth", "--genome", GEN1]) == 0
    capsys.readouterr()
    assert main(["--config", real, "status"]) == 0
    out = capsys.readouterr().out
    assert "/ 上限 $30.00" in out and "这条命调用大脑已花" not in out


def test_the_package_and_the_framework_agree_on_the_version():
    import tomllib

    import adam as pkg
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert meta["project"]["version"] == pkg.__version__ == "0.3.6"


def test_docs_tell_kris_how_to_run_a_cohort():
    readme = (ROOT / "docs" / "MANUAL.zh.md").read_text(encoding="utf-8")
    for must in ("adam cohort new", "adam cohort run", "adam cohort status", "life_cap_usd", "实验额度用完",
                 "汇总.md", "求稳", "好胜", "要自由", "韧性", "精力"):
        assert must in readme, must
    example = (ROOT / "config.example.yaml").read_text(encoding="utf-8")
    assert "life_cap_usd" in example and "min_real_gap_seconds" in example
    assert load_config(str(ROOT / "config.example.yaml")).wallet.life_cap_usd == 0.0     # 例子里默认不设
    logs = (ROOT / "logs" / "README.md").read_text(encoding="utf-8")
    assert "life_cap" in logs and "cohorts/" in logs
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert "adam/cohort.py" in claude and "沙盒" in claude and "life_cap_usd" in claude
    assert claude.index("一批个体（0.3.1 加的）") < claude.index("`adam/cohort.py`") < claude.index("心智层（v3）")
    # 审查之后补上的：这些都是 Kris 真的会照着做的话
    for must in ("docker start adam-c1", "docker compose build", "升级到 0.3.1", "出生时定下",
                 "data/cohorts/", "正在跑", "config_ignored"):
        assert must in readme + logs, must
    assert "互不相干" not in readme
    # Kris 2026-12-04 定的：一批个体可以读网页、用 HTTP 接口；账号申请不再通知
    for must in ("tools.offline", "adam revoke", "不再通知"):
        assert must in readme, must
    for gone in ("一批里的个体没有“读网页”", "一批个体够不着外面的世界", "一批里的个体够不着外面", "每递一次你的手机会收到"):
        assert gone not in readme + logs + claude, gone          # 文档不能还说它们够不着、还说每次申请都通知
    assert "offline" in example and "一律是 true" not in example
    # 第一批真脑个体之后（0.3.2）：换大脑或改提示词后先跑一小段，看它能不能动
    # （0.3.3 起汇总按原因分成“写法不认”“话被掐断”两列；“想动没动成”是日志里 missed 这个键的老口径）
    assert "--max-steps 50" in readme and "--max-steps 50" in claude and "写法不认" in readme and "写法不认" in claude
    assert "`missed`" in logs and "想动没动成" in logs


def test_compose_runs_cohorts_in_a_service_that_never_restarts():
    import yaml
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    life, batch = compose["adam"], compose["cohort"]
    assert life["restart"] == "unless-stopped"                 # 按真实时间活着的那条命：容器挂了要自己起来
    assert batch["restart"] == "no" and "container_name" not in batch and batch["profiles"] == ["cohort"]
    assert batch["volumes"] == life["volumes"] and batch["image"] == life["image"]    # 同一个镜像、同一份数据
    readme = (ROOT / "docs" / "MANUAL.zh.md").read_text(encoding="utf-8")
    assert "docker compose run -d --name adam-c1 cohort adam cohort run c1" in readme


def test_docs_say_what_the_log_keeps_when_a_move_does_not_happen():
    """0.3.2：日志里看得到它写的那一行；规矩里写清楚身体不猜到什么程度。"""
    logs = (ROOT / "logs" / "README.md").read_text(encoding="utf-8")
    for must in ("`missed_line`", "不带“→”那一行", "`fallback`（事件）"):
        assert must in logs, must
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    for must in ("紧跟在能力名后面的一个 JSON 对象", "missed_line", "act / missed"):
        assert must in claude, must
    readme = (ROOT / "docs" / "MANUAL.zh.md").read_text(encoding="utf-8")
    assert "最长连着几次" in readme


def test_docs_after_the_second_real_batch():
    """0.3.3：op 写在能力名后面也认；话被长度上限掐断单独算。"""
    readme = (ROOT / "docs" / "MANUAL.zh.md").read_text(encoding="utf-8")
    logs = (ROOT / "logs" / "README.md").read_text(encoding="utf-8")
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    for must in ("写法不认", "话被掐断", "最长连着几次"):
        assert must in readme and must in claude and must in logs, must
    for must in ("`unread`", "`cut_short`", "`flash_cap`", "`flash_floor`"):
        assert must in logs, must
    for must in ("ToolSpec.ops", "bare_ops", "→ project start {…}"):
        assert must in claude, must
    for gone in ("话没说完就断了", "cut_before"):
        assert gone not in readme + claude + logs, gone          # 一个意思只用一个词


def test_the_example_config_and_readme_carry_the_longer_flash_thought():
    mind = load_config(str(ROOT / "config.example.yaml")).mind
    assert (mind.flash_tokens, mind.min_tokens, mind.normal_tokens) == (400, 240, 600)
    readme = (ROOT / "docs" / "MANUAL.zh.md").read_text(encoding="utf-8")
    for must in ("一闪而过的念头最长 400、最短 240 token", "mind.flash_tokens", "mind.min_tokens", "低于 240"):
        assert must in readme, must          # 告诉 Kris 怎么看出 NAS 上的旧配置还压着新的数


def test_docs_after_the_third_real_batch():
    """0.3.4：没感觉的事不动缺口；世界把话说清楚；读网页接着读；沙盒的钱会紧。"""
    readme = (ROOT / "docs" / "MANUAL.zh.md").read_text(encoding="utf-8")
    logs = (ROOT / "logs" / "README.md").read_text(encoding="utf-8")
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    example = (ROOT / "config.example.yaml").read_text(encoding="utf-8")
    for must in ("需要响没响", "$0.60", "$8", "接着往下读", "--max-steps 1000", "这个窗口眼下没有人", "让它绷紧的是什么",
                 "体检", "不要用 `--cap 1`"):
        assert must in readme, must
    for must in ("没感觉的事不动缺口", "按次数", "to_keeper", "房租", "需要响没响", "--max-steps 1000", "prompts.shapes",
                 "体检", "cohort._checks"):
        assert must in claude, must
    for must in ("`nap_h_per_day`", "`loud`", "`wound_by`", "`life_review_retry`", "reading.json", "`seed_usd`", "`checks`",
                 "`stale_share`", "`fail_most`", "`flat`", "`pinned`"):
        assert must in logs, must
    assert "--max-steps 500" not in readme + claude
    for gone in ("什么都不做大约能活两周", "认真做大致收支相抵", "默认 $5；", "默认 $0.30"):
        assert gone not in readme + example, gone
