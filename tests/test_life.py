import pytest

pytest.skip("v2 迁移中，Task 9–11 恢复", allow_module_level=True)

import json

from adam.config import Config
from adam.genome import Genome
from adam.life import Life, current_life_id
from adam.llm import MockClient


def make_cfg(tmp_path, **budget):
    cfg = Config()
    cfg.paths.data_dir = str(tmp_path / "data")
    cfg.paths.logs_dir = str(tmp_path / "logs")
    for k, v in budget.items():
        setattr(cfg.budget, k, v)
    return cfg


def test_mock_life_dies_and_writes_reports(tmp_path):
    cfg = make_cfg(tmp_path)
    life = Life.birth(Genome(id="g1"), cfg, client=MockClient(1), life_id="L1")
    status = life.run(max_ticks=3000)
    assert status == "dead"
    out = tmp_path / "logs" / "lives" / "L1"
    for name in ("走马灯.md", "尸检.md", "给下一代的信.md", "下一代基因草稿.yaml", "基因.yaml",
                 "decisions.jsonl", "events.jsonl", "state.jsonl"):
        assert (out / name).exists() and (out / name).stat().st_size > 0, name
    autopsy = (out / "尸检.md").read_text(encoding="utf-8")
    assert "死因" in autopsy and ("饿死" in autopsy or "压垮" in autopsy)
    draft = (out / "下一代基因草稿.yaml").read_text(encoding="utf-8")
    assert "generation: 2" in draft and "不冒充人类" in draft
    assert current_life_id(cfg) == "L1"


def test_resume_continues_same_life(tmp_path):
    cfg = make_cfg(tmp_path)
    life = Life.birth(Genome(id="g1"), cfg, client=MockClient(2), life_id="L2")
    life.run(max_ticks=30)
    tick = life.tick
    again = Life.resume("L2", cfg, client=MockClient(3))
    assert again.tick == tick and again.life_id == "L2"
    again.run(max_ticks=5)
    assert again.tick > tick


def test_budget_exhaustion_hibernates(tmp_path):
    cfg = make_cfg(tmp_path, per_life_usd=0.0)
    life = Life.birth(Genome(id="g1"), cfg, client=MockClient(1), life_id="L3")
    assert life.run(max_ticks=10) == "hibernating"
    meta = json.loads((tmp_path / "data" / "lives" / "L3" / "life.json").read_text(encoding="utf-8"))
    assert meta["status"] == "hibernating"
    assert not (tmp_path / "logs" / "lives" / "L3" / "走马灯.md").exists()
    # 预算恢复后醒来
    cfg.budget.per_life_usd = 100.0
    again = Life.resume("L3", cfg, client=MockClient(1))
    assert again.run(max_ticks=2) == "paused"


def test_dying_uses_reserved_budget(tmp_path):
    cfg = make_cfg(tmp_path, per_life_usd=1.0, dying_reserve_usd=0.5)
    life = Life.birth(Genome(id="g1"), cfg, client=MockClient(1, 1.0, 5.0), life_id="L4")
    life.budget.charge(0.6)          # 只剩临终预留
    life.state.body.energy = 0.5     # 下一回合就会死
    assert not life.budget.can_spend()
    life.mind.budget = life.budget
    life._check_death()
    life.state.body.energy = -1
    life._check_death()
    review = (tmp_path / "logs" / "lives" / "L4" / "走马灯.md").read_text(encoding="utf-8")
    assert "没能完成回顾" not in review


def test_monitor_flags_costly_deviation(tmp_path):
    from adam.llm import LLMResult

    class CreateClient:
        def complete(self, req):
            if req.kind in ("decide", "inner_dialogue"):
                return LLMResult('{"action": "create", "content": "一首诗"}', 10, 10, 0.0)
            return LLMResult('{"quality": 0.2, "propositions": [], "lessons": []}', 10, 10, 0.0)

    cfg = make_cfg(tmp_path)
    life = Life.birth(Genome(id="g1"), cfg, client=CreateClient(), life_id="L5")
    life.state.body.energy = 20
    life.run(max_ticks=1)
    monitor = (tmp_path / "logs" / "lives" / "L5" / "monitor.jsonl").read_text(encoding="utf-8")
    assert "costly_deviation" in monitor
