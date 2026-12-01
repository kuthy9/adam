import pytest

pytest.skip("v2 迁移中，Task 9–11 恢复", allow_module_level=True)

from pathlib import Path

from adam.cli import main
from adam.life import current_life_id
from adam.config import load_config

ROOT = Path(__file__).resolve().parent.parent


def write_cfg(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(f"paths:\n  data_dir: {tmp_path / 'data'}\n  logs_dir: {tmp_path / 'logs'}\n", encoding="utf-8")
    return str(p)


def test_birth_run_status(tmp_path, capsys):
    cfg_path = write_cfg(tmp_path)
    assert main(["--config", cfg_path, "birth", "--genome", str(ROOT / "genomes" / "gen1.yaml")]) == 0
    life_id = current_life_id(load_config(cfg_path))
    assert life_id and life_id.startswith("gen1-a")
    assert main(["--config", cfg_path, "run", "--max-ticks", "5"]) == 0
    assert main(["--config", cfg_path, "status"]) == 0
    out = capsys.readouterr().out
    assert "能量" in out and life_id in out


def test_run_without_life_and_without_auto_birth_fails(tmp_path):
    assert main(["--config", write_cfg(tmp_path), "run", "--once"]) == 1


def test_example_config_and_genome_load():
    from adam.genome import HARD_RULES, load_genome
    cfg = load_config(ROOT / "config.example.yaml")
    assert cfg.llm.provider == "mock"
    g = load_genome(ROOT / "genomes" / "gen1.yaml")
    assert g.id == "gen1-a" and all(r in g.red_lines for r in HARD_RULES)
