import json

import pytest

from adam.clock import FakeClock, describe_time, month_of
from adam.config import Config, WalletConfig
from adam.wallet import Wallet


def kinds(tmp_path):
    return [json.loads(line)["kind"] for line in (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]


def test_new_wallet_has_seed(tmp_path):
    w = Wallet(tmp_path / "w.json", WalletConfig(), FakeClock())
    assert w.balance == 100.0
    assert kinds(tmp_path) == ["seed"]


def test_spend_earn_gift_overhead(tmp_path):
    w = Wallet(tmp_path / "w.json", WalletConfig(), FakeClock())
    w.spend(1.5, "decide")
    w.earn(10, "sandbox")
    w.gift(5)
    w.overhead(0.2, "judge_outward")
    assert w.balance == pytest.approx(113.5)
    assert w.spent_month == pytest.approx(1.7)
    assert kinds(tmp_path) == ["seed", "spend", "earn", "gift", "overhead"]
    gift = json.loads((tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()[3])
    assert gift["what"] == "Kris"


def test_rent_by_wall_clock(tmp_path):
    c = FakeClock()
    w = Wallet(tmp_path / "w.json", WalletConfig(), c)
    c.advance(2 * 86400)
    assert w.pay_rent() == pytest.approx(0.20)
    assert w.pay_rent() == 0.0
    assert w.balance == pytest.approx(99.8)


def test_monthly_cap_resets_next_month(tmp_path):
    c = FakeClock()
    w = Wallet(tmp_path / "w.json", WalletConfig(monthly_cap_usd=2.0, rent_usd_per_day=0.0), c)
    w.spend(2.0, "decide")
    assert w.month_capped()
    c.advance(32 * 86400)
    w.pay_rent()
    assert not w.month_capped()


def test_broke_at_reserve(tmp_path):
    w = Wallet(tmp_path / "w.json", WalletConfig(seed_usd=1.0, dying_reserve_usd=0.3), FakeClock())
    assert not w.is_broke()
    w.spend(0.7, "decide")
    assert w.is_broke()


def test_wallet_persists(tmp_path):
    c = FakeClock()
    w = Wallet(tmp_path / "w.json", WalletConfig(), c)
    w.spend(3, "x")
    again = Wallet(tmp_path / "w.json", WalletConfig(), c)
    assert again.balance == pytest.approx(97.0)
    assert again.last_rent_at == w.last_rent_at
    assert again.spent_month == pytest.approx(3.0)
    assert kinds(tmp_path) == ["seed", "spend"]


def test_self_share(tmp_path):
    w = Wallet(tmp_path / "w.json", WalletConfig(), FakeClock())
    w.spend(1.0, "decide", self_share=0.6)
    w.spend(1.0, "decide", self_share=0.6)
    assert w.self_share() == pytest.approx(0.6)


def test_runway_days(tmp_path):
    c = FakeClock()
    w = Wallet(tmp_path / "w.json", WalletConfig(seed_usd=10.0), c)
    assert w.runway_days() is None
    w.spend(1.0, "decide")
    c.advance(86400)
    w.pay_rent()
    assert 8.0 < w.runway_days() < 9.5


def test_clock_helpers():
    c = FakeClock(1_796_000_000.0)
    c.sleep(60)
    assert c.now() == 1_796_000_060.0
    assert month_of(c.now()) == "2026-11"
    text = describe_time(c.now(), "America/Toronto")
    assert "月" in text and "星期" in text


def test_config_has_v2_sections():
    cfg = Config()
    assert cfg.wallet.seed_usd == 100.0 and cfg.wallet.monthly_cap_usd == 30.0
    assert cfg.wallet.dying_reserve_usd == 0.3 and cfg.wallet.rent_usd_per_day == 0.10
    assert cfg.clock.step_gap_seconds == 60.0 and cfg.world.mode == "real"
    assert cfg.mind.thinking_extra_tokens == 4000 and cfg.tools.services == {}


def test_version_bumped():
    import adam
    assert adam.__version__ == "0.3.5" and adam.PROMPT_VERSION == "p8"


def test_life_cap_counts_only_what_the_brain_cost(tmp_path):
    cfg = WalletConfig(seed_usd=100, life_cap_usd=1.0, rent_usd_per_day=0.0)
    w = Wallet(tmp_path / "wallet.json", cfg, FakeClock(0))
    w.spend(0.6, "thought", brain=True)
    w.spend(5.0, "sandbox:business")          # 沙盒里花的不是真钱
    w.earn(50, "x")
    assert w.spent_brain == pytest.approx(0.6) and not w.life_capped()
    w.overhead(0.4, "judge_world")            # 世界那一侧的判定也是真的在调用大脑
    assert w.spent_brain == pytest.approx(1.0) and w.life_capped()
    again = Wallet(tmp_path / "wallet.json", cfg, FakeClock(0))
    assert again.spent_brain == pytest.approx(1.0) and again.life_capped()     # 重启不清零
    free = Wallet(tmp_path / "b.json", WalletConfig(), FakeClock(0))
    free.spend(99.0, "thought", brain=True)
    assert not free.life_capped()             # 没设上限


def test_old_wallet_files_load_without_the_new_count(tmp_path):
    w = Wallet(tmp_path / "wallet.json", WalletConfig(life_cap_usd=1.0), FakeClock(0))
    d = json.loads((tmp_path / "wallet.json").read_text(encoding="utf-8"))
    d.pop("spent_brain")
    (tmp_path / "wallet.json").write_text(json.dumps(d), encoding="utf-8")
    assert Wallet(tmp_path / "wallet.json", WalletConfig(life_cap_usd=1.0), FakeClock(0)).spent_brain == 0.0
