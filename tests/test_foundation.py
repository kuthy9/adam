from pathlib import Path

import pytest

from adam.config import (Config, MindConfig, brain_config, brain_names, effective_wallet, load_config)
from adam.genome import Genome, load_genome
from adam.state import NEEDS, Affect, Inner, Vitals


def test_new_config_defaults():
    c = Config()
    assert (c.body.awake_hours_to_full, c.body.sleep_hours_to_clear, c.body.collapse_after_hours) == (22.0, 11.0, 4.0)
    assert (c.body.can_sleep_at, c.body.wake_when_rested) == (0.35, True)          # 不困睡不着，睡够了就醒
    assert (c.body.min_sleep_minutes, c.body.max_sleep_hours, c.body.consolidate_after_hours) == (20.0, 12.0, 2.0)
    assert (c.mind.slots, c.mind.idle_min_minutes, c.mind.idle_max_minutes) == (7, 5.0, 30.0)
    assert (c.memory.fade_after_days, c.memory.max_day_events, c.memory.chapter_every_days) == (3.0, 25, 7)
    assert (c.self_.max_values, c.self_.top_concerns) == (5, 3)
    assert (c.world.sandbox_seed_usd, c.world.sandbox_rent_usd_per_day) == (8.0, 0.60)
    assert c.llm.thinking_style == "auto" and c.brain == "" and c.brains == {}


def test_the_example_config_is_the_defaults_written_out():
    assert load_config(Path(__file__).parent.parent / "config.example.yaml") == Config()


def test_yaml_self_key_maps_to_self_(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("self:\n  max_values: 3\nmind:\n  slots: 5\n", encoding="utf-8")
    c = load_config(p)
    assert c.self_.max_values == 3 and c.mind.slots == 5


def test_effective_wallet_sandbox_vs_real():
    c = Config()
    assert (effective_wallet(c).seed_usd, effective_wallet(c).rent_usd_per_day) == (100.0, 0.10)
    c.world.mode = "sandbox"
    w = effective_wallet(c)
    assert (w.seed_usd, w.rent_usd_per_day) == (8.0, 0.60)
    assert w.monthly_cap_usd == c.wallet.monthly_cap_usd and w.dying_reserve_usd == c.wallet.dying_reserve_usd
    assert c.wallet.seed_usd == 100.0  # 原来的配置不被改动


def test_brain_config_default_named_unknown(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("llm:\n  provider: mock\nbrain: b2\nbrains:\n  b2:\n    provider: openai\n    model: m2\n"
                 "    base_url: https://example.com/v1\n    api_key_env: KEY_B2\n    price_in_per_mtok: 0.5\n", encoding="utf-8")
    c = load_config(p)
    assert brain_config(c, "").provider == "mock" and brain_config(c, "default").provider == "mock"
    b2 = brain_config(c)  # 没给名字：用 cfg.brain
    assert (b2.provider, b2.model, b2.price_in_per_mtok) == ("openai", "m2", 0.5)
    assert b2.timeout_s == c.llm.timeout_s  # 没写的项用默认值
    assert brain_names(c) == ["default", "b2"]
    with pytest.raises(KeyError):
        brain_config(c, "nope")


def test_inner_roundtrip_and_fresh():
    g = Genome(id="g")
    inner = Inner.fresh(g)
    assert set(inner.needs) == set(NEEDS) and all(0.0 <= v <= 1.0 for v in inner.needs.values())
    assert isinstance(inner.vitals, Vitals) and isinstance(inner.affect, Affect)
    inner.affect.valence, inner.vitals.sleep_pressure, inner.needs["novelty"] = -0.4, 0.7, 0.6
    again = Inner.from_dict(inner.to_dict())
    assert again.to_dict() == inner.to_dict()
    assert Inner.from_dict({"vitals": {"health": 0.5, "old_field": 1}, "affect": {}, "needs": {"novelty": 0.9}}
                           ).needs["survival"] == 0.0


def test_genome_gut_defaults_empty_and_loads(tmp_path):
    assert Genome(id="g").gut == {}
    p = tmp_path / "g.yaml"
    p.write_text("id: g2\ngut:\n  'sandbox:business': {n: 2.0, ok: 0.5}\n", encoding="utf-8")
    assert load_genome(p).gut["sandbox:business"]["n"] == 2.0


def test_named_brains_must_say_who_they_are_and_which_key(tmp_path):
    # 另外登记的大脑不能靠默认值：没写提供方会悄悄变成模拟大脑；没写密钥变量会把默认的密钥发到别人的地址
    c = Config()
    c.brains = {"no_provider": {"model": "m"},
                "no_key": {"provider": "openai", "model": "m", "base_url": "https://other.example/v1"},
                "typo": {"provider": "opnai", "model": "m", "api_key_env": "K"},
                "not_a_dict": "x",
                "ok": {"provider": "openai", "model": "m", "base_url": "https://other.example/v1", "api_key_env": "K2"},
                "sim": {"provider": "mock"}}
    for bad in ("no_provider", "no_key", "typo", "not_a_dict", "missing"):
        with pytest.raises(KeyError):
            brain_config(c, bad)
    assert brain_config(c, "ok").api_key_env == "K2" and brain_config(c, "sim").provider == "mock"


def test_old_saves_and_genomes_still_load():
    g = Genome(id="old", traits={"curiosity": 0.9})
    assert g.t("impulsive") == 0.5
    inner = Inner.from_dict({"vitals": {}, "affect": {"valence": -0.2, "arousal": 0.4, "strain": 0.1, "word": "失望"},
                             "needs": {}})
    assert inner.affect.felt == 0.0 and inner.affect.absorbed == 0.0
    gen1 = Path(__file__).resolve().parents[1] / "genomes" / "gen1.yaml"
    assert load_genome(gen1).t("impulsive") == 0.5 and "impulsive: 0.5" in gen1.read_text(encoding="utf-8")
    assert MindConfig().min_tokens == 240 and MindConfig().flash_tokens == 400


GEN1 = Path(__file__).resolve().parents[1] / "genomes" / "gen1.yaml"


def test_old_genomes_get_middle_values():
    g = Genome(id="old", traits={"curiosity": 0.9})
    for name in ("security", "ambition", "independence", "resilience", "stamina"):
        assert g.t(name) == 0.5
    assert g.world_seed is None and load_genome(GEN1).world_seed is None
    text = GEN1.read_text(encoding="utf-8")
    for name in ("security", "ambition", "independence", "resilience", "stamina"):
        assert load_genome(GEN1).t(name) == 0.5 and f"{name}: 0.5" in text


def test_simulated_clock_drops_the_monthly_cap_and_keeps_the_life_cap():
    cfg = Config()
    cfg.world.mode = "sandbox"
    cfg.wallet.life_cap_usd = 5.0
    assert Config().wallet.life_cap_usd == 0.0 and cfg.clock.min_real_gap_seconds == 1.0
    assert effective_wallet(cfg).monthly_cap_usd == 30.0           # 真实时钟：每月上限照旧
    cfg.clock.simulated = True
    w = effective_wallet(cfg)
    assert w.monthly_cap_usd == float("inf") and w.life_cap_usd == 5.0   # 模拟的一个月几分钟就过完，换成每条命的上限
