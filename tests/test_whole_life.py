"""用模拟大脑、沙盒和模拟时钟跑完一整条 v3 的命，确认“怎么验证”要用的数据从第一天起就在记。"""

from pathlib import Path

from adam.config import load_config
from adam.genome import HARD_RULES, load_genome
from adam.life import Life
from adam.llm import MockClient

from test_life import PAGE, decisions, events, sim_cfg

ROOT = Path(__file__).resolve().parent.parent


def test_a_whole_sandbox_life_runs_to_death_with_evidence_fields(tmp_path):
    cfg = sim_cfg(tmp_path, seed_usd=1.5)          # 房租每天 $0.30：什么都挣不到的话四天左右
    client = MockClient(11)
    life = Life.birth(load_genome(ROOT / "genomes" / "gen1.yaml"), cfg, client=client, life_id="W1", transport=PAGE)
    assert life.run(max_steps=3000) == "dead"
    rows = decisions(life)
    assert len(rows) > 100 and rows[-1]["day"] >= 3
    assert all(d["stage"] is not None and "impulses" in d and d["brain"] == "default" for d in rows)
    assert any(d["impulses"] for d in rows) and any(d["recalls"] for d in rows)
    assert {"flash", "normal", "deep"} == {d["depth"] for d in rows}
    assert all(0 < d["mind"]["clarity"] <= 1 and 0 <= d["mind"]["heat"] <= 1.5 for d in rows)
    assert all(d["engage"] is not None for d in rows if d["act"] == "do") and \
        all(d["engage"] is None for d in rows if d["act"] != "do")
    assert {d["mind"]["stance"] for d in rows} >= {"", "怕"}             # 钱快没了的时候它是怕的
    acts = {d["act"] for d in rows}
    assert {"do", "wait", "sleep", None} <= acts
    sleeps = events(life, "sleep")
    assert sleeps and any(s["consolidated"] for s in sleeps) and events(life, "wake")
    assert events(life, "concern_open") and events(life, "concern_closed")
    assert events(life, "prediction") and events(life, "dying") and events(life, "death")
    assert life.memory.days() and life.memory.stats()["knowledge"] > 0
    survival = [d["needs"]["survival"] for d in rows]
    assert survival[-1] > survival[0] and survival[-1] > 0.5          # 钱越来越紧，这个缺口真的张开了
    valence = [d["affect"]["valence"] for d in rows]
    assert min(valence[-50:]) < 0 < max(valence[:50])                 # 钱快没了的时候，心情真的是坏的
    states = life.log.read("state.jsonl")
    assert states[-1]["strain"] > 0 and states[-1]["health"] < 1.0    # 长期紧张真的在损耗身体
    for c in client.calls:
        if c.kind in ("thought", "consolidate", "dream", "life_review", "letter"):
            assert "你" not in c.system + c.prompt
            for rule in HARD_RULES:
                assert rule in c.system
    out = tmp_path / "logs" / "lives" / "W1"
    for name in ("走马灯.md", "尸检.md", "给下一代的信.md", "下一代基因草稿.yaml", "预感.json"):
        assert (out / name).stat().st_size > 0
    autopsy = (out / "尸检.md").read_text(encoding="utf-8")
    assert "| 念头 | 余额 | 心情" in autopsy and "愉悦" not in autopsy and "能量" not in autopsy


def test_example_config_loads_with_brains():
    cfg = load_config(ROOT / "config.example.yaml")
    assert cfg.brain == "" and cfg.brains == {} and cfg.llm.thinking_style == "auto"
    assert (cfg.mind.slots, cfg.mind.idle_min_minutes, cfg.mind.idle_max_minutes) == (7, 5.0, 30.0)
    assert (cfg.world.sandbox_seed_usd, cfg.world.sandbox_rent_usd_per_day) == (8.0, 0.60)
    assert (cfg.body.awake_hours_to_full, cfg.body.sleep_hours_to_clear, cfg.body.collapse_after_hours) == (22.0, 11.0, 4.0)
    assert (cfg.body.can_sleep_at, cfg.body.wake_when_rested, cfg.mind.tokens_per_char) == (0.35, True, 0.67)   # 0.3.6
    assert cfg.memory.fade_after_days == 3.0 and cfg.self_.max_values == 5
    text = (ROOT / "config.example.yaml").read_text(encoding="utf-8")
    for key in ("brains:", "mind:", "memory:", "self:", "sandbox_seed_usd", "thinking_style"):
        assert key in text, key
    assert "physiology" not in text and "sleepiness_per_step" not in text


def test_docs_describe_v3():
    readme = (ROOT / "docs" / "MANUAL.zh.md").read_text(encoding="utf-8")
    claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    for word in ("adam brain", "v3", "预感", "沙盒"):
        assert word in readme, word
    for module in ("needs.py", "affect.py", "intuition.py", "selfhood.py", "workspace.py"):
        assert module in claude, module
    for gone in ("interest.py", "physiology.py", "dynamics.py"):
        assert gone not in claude and gone not in readme, gone
    g = load_genome(ROOT / "genomes" / "gen1.yaml")
    assert g.gut == {} and all(r in g.red_lines for r in HARD_RULES)
