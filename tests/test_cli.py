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


def test_give_adds_money_and_message(tmp_path):
    cfg_path = born(tmp_path)
    assert main(["--config", cfg_path, "give", "20", "--note", "撑住"]) == 0
    life = current_life(cfg_path)
    assert life.wallet.balance == pytest.approx(120.0)
    msg = life.desk.take_messages(life.life_id)[0]
    assert "Kris" in msg and "20.00" in msg and "撑住" in msg
    assert life.log.read("monitor.jsonl")[-1]["kind"] == "intervention"


def test_earn_and_spend_record_real_money(tmp_path):
    cfg_path = born(tmp_path)
    assert main(["--config", cfg_path, "earn", "12.5", "--source", "Stripe 付款"]) == 0
    assert main(["--config", cfg_path, "spend", "2.5", "--what", "域名"]) == 0
    life = current_life(cfg_path)
    assert life.wallet.balance == pytest.approx(110.0)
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
