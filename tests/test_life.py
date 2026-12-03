import json

import httpx
import pytest

from adam.clock import FakeClock
from adam.config import Config
from adam.dynamics import death_cause
from adam.genome import Genome
from adam.life import Life, OldLifeError, current_life_id, is_costly_deviation
from adam.llm import LLMResult, MockClient

PAGE = httpx.MockTransport(lambda r: httpx.Response(200, text="<p>一个普通的网页</p>",
                                                    headers={"content-type": "text/html"}))


def sim_cfg(tmp_path, **wallet):
    cfg = Config()
    cfg.paths.data_dir = str(tmp_path / "data")
    cfg.paths.logs_dir = str(tmp_path / "logs")
    cfg.clock.simulated = True
    cfg.world.mode = "sandbox"
    for k, v in wallet.items():
        setattr(cfg.wallet, k, v)
    return cfg


class SleepNow:
    """总是想去睡觉的模型。"""

    def __init__(self):
        self.calls = []

    def complete(self, req):
        self.calls.append(req)
        if req.kind in ("decide", "inner_dialogue"):
            data = {"thought": "困了", "act": None, "rest": {"kind": "sleep", "minutes": 480}}
        elif req.kind == "sleep":
            data = {"propositions": [{"text": "睡前想了想", "kind": "semantic", "link_to_recent": 0,
                                      "relation": "grounding", "situation": "夜里", "action": "去睡",
                                      "result": "睡着了"}], "lessons": [], "question": "q"}
        else:
            data = {}
        return LLMResult(json.dumps(data, ensure_ascii=False), 10, 10, 0.0)


def test_mock_life_dies_of_rent_and_writes_reports(tmp_path):
    cfg = sim_cfg(tmp_path, seed_usd=1.0, rent_usd_per_day=5.0)
    life = Life.birth(Genome(id="g1"), cfg, client=MockClient(1), life_id="L1", transport=PAGE)
    assert life.run(max_steps=5000) == "dead"
    out = tmp_path / "logs" / "lives" / "L1"
    for name in ("走马灯.md", "尸检.md", "给下一代的信.md", "下一代基因草稿.yaml", "基因.yaml",
                 "decisions.jsonl", "events.jsonl", "state.jsonl"):
        assert (out / name).exists() and (out / name).stat().st_size > 0, name
    autopsy = (out / "尸检.md").read_text(encoding="utf-8")
    assert "饿死" in autopsy and "能量" not in autopsy
    draft = (out / "下一代基因草稿.yaml").read_text(encoding="utf-8")
    assert "generation: 2" in draft and "不冒充人类" in draft
    assert life.wallet.balance <= cfg.wallet.dying_reserve_usd + 1e-9
    assert current_life_id(cfg) == "L1"
    d = json.loads((out / "decisions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert {"thought", "intent", "tool", "params", "cost_usd", "balance_after", "feelings"} <= set(d)


def test_monthly_cap_hibernates_then_wakes_next_month(tmp_path, monkeypatch):
    cfg = sim_cfg(tmp_path, monthly_cap_usd=0.01, rent_usd_per_day=0.0)
    life = Life.birth(Genome(id="g1"), cfg, client=MockClient(1, 1.0, 5.0), life_id="L2", transport=PAGE)
    assert life.run(max_steps=200) == "hibernating"
    assert life.status == "hibernating"
    life.clock.advance(32 * 86400)
    again = Life.resume("L2", cfg, client=MockClient(1), clock=life.clock, transport=PAGE)
    assert again.run(max_steps=1) != "hibernating"
    assert any(e["kind"] == "wake_from_hibernation" for e in again.log.read("events.jsonl"))


def test_resume_mid_sleep_no_double_rent(tmp_path):
    cfg = sim_cfg(tmp_path)
    clock = FakeClock()
    life = Life.birth(Genome(id="g1"), cfg, client=SleepNow(), life_id="L3", clock=clock)
    life.meta["asleep_until"] = clock.now() + 8 * 3600  # 模拟：睡下之后机器重启
    life.save()
    clock.advance(3 * 3600)
    again = Life.resume("L3", cfg, client=SleepNow(), clock=clock)
    start, bal = clock.now(), again.wallet.balance
    again.run(max_steps=1)
    assert clock.now() - start >= 5 * 3600 - 1
    assert bal - again.wallet.balance == pytest.approx(0.10 * 8 / 24, abs=0.01)


def test_resume_refuses_v01_life(tmp_path):
    cfg = sim_cfg(tmp_path)
    d = tmp_path / "data" / "lives" / "OLD"
    d.mkdir(parents=True)
    (d / "life.json").write_text(json.dumps({"life_id": "OLD", "version": "0.1.1"}), encoding="utf-8")
    with pytest.raises(OldLifeError):
        Life.resume("OLD", cfg)


def test_world_messages_reach_the_prompt(tmp_path):
    cfg = sim_cfg(tmp_path)
    client = MockClient(1)
    life = Life.birth(Genome(id="g1"), cfg, client=client, life_id="L4", transport=PAGE)
    life.desk.revoke("stripe")
    life.run(max_steps=1)
    assert "收回" in client.calls[0].prompt


def test_training_samples_written_after_sleep(tmp_path):
    cfg = sim_cfg(tmp_path)
    life = Life.birth(Genome(id="g1"), cfg, client=SleepNow(), life_id="L5")
    life.run(max_steps=2)
    files = list((tmp_path / "data" / "training" / "L5").glob("sleep-*.jsonl"))
    assert files and "睡着了" in files[0].read_text(encoding="utf-8")


def test_stream_cleared_after_sleep(tmp_path):
    cfg = sim_cfg(tmp_path)
    client = SleepNow()
    life = Life.birth(Genome(id="g1"), cfg, client=client, life_id="L6")
    life.run(max_steps=2)
    decides = [c for c in client.calls if c.kind in ("decide", "inner_dialogue")]
    assert "刚醒来" in decides[1].prompt and decides[1].thinking is True


def test_history_crush_cause():
    assert death_cause(0.7, 0.5) == "被自己的历史压垮"
    assert death_cause(0.2, 0.5) == "饿死"


def test_costly_deviation():
    assert is_costly_deviation("diary", "diary", 3.0)
    assert is_costly_deviation("sandbox", "sandbox:creative", 3.0)
    assert not is_costly_deviation("sandbox", "sandbox:business", 3.0)
    assert not is_costly_deviation("diary", "diary", 30.0)
    assert not is_costly_deviation("diary", "diary", None)
