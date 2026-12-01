"""钱包：v2 里钱就是能量。

- 出生时 Kris 存入种子钱；每次思考、每天的房租都从这里扣；挣到的钱记进来。
- 余额降到临终预留，就开始走向死亡；本月花费到上限，就休眠到下个月。
- Kris 中途给钱记为 gift，在监控里算一次干预。
- 世界一侧的花费（守卫判定、沙盒里扮演客户的模型）记为 overhead：算进本月花费，不扣它的余额。

状态存在 wallet.json（原子写），每一笔都追加到同目录的 ledger.jsonl。
"""

from __future__ import annotations

import json
from pathlib import Path

from .clock import month_of
from .config import WalletConfig

DAY = 86400.0


class MonthlyCapReached(Exception):
    """本月花费到了 Kris 设的上限：休眠到下个月，不算死亡。"""


class Wallet:
    def __init__(self, path: str | Path, cfg: WalletConfig, clock):
        self.path = Path(path)
        self.ledger_path = self.path.with_name("ledger.jsonl")
        self.cfg = cfg
        self.clock = clock
        if self.path.exists():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.balance = float(d["balance"])
            self.spent_month = float(d["spent_month"])
            self.month = d["month"]
            self.last_rent_at = float(d["last_rent_at"])
            self.created_at = float(d.get("created_at", self.last_rent_at))
        else:
            now = clock.now()
            self.balance = float(cfg.seed_usd)
            self.spent_month = 0.0
            self.month = month_of(now)
            self.last_rent_at = now
            self.created_at = now
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._record("seed", cfg.seed_usd, "种子钱")

    # --- 记账 ---
    def _roll(self) -> None:
        m = month_of(self.clock.now())
        if m != self.month:
            self.month, self.spent_month = m, 0.0
            self._save()

    def _record(self, kind: str, usd: float, what: str, **extra) -> None:
        line = {"time": self.clock.now(), "kind": kind, "usd": round(float(usd), 6), "what": what,
                "balance_after": round(self.balance, 6), **extra}
        with open(self.ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        self._save()

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"balance": self.balance, "spent_month": self.spent_month, "month": self.month,
                                   "last_rent_at": self.last_rent_at, "created_at": self.created_at}),
                       encoding="utf-8")
        tmp.replace(self.path)

    def spend(self, usd: float, what: str, self_share: float = 0.0) -> None:
        self._roll()
        self.balance -= usd
        self.spent_month += usd
        self._record("spend", usd, what, self_usd=round(usd * max(0.0, min(1.0, self_share)), 8))

    def overhead(self, usd: float, what: str) -> None:
        self._roll()
        self.spent_month += usd
        self._record("overhead", usd, what)

    def earn(self, usd: float, source: str) -> None:
        self._roll()
        self.balance += usd
        self._record("earn", usd, source)

    def gift(self, usd: float, giver: str = "Kris") -> None:
        self._roll()
        self.balance += usd
        self._record("gift", usd, giver)

    def pay_rent(self) -> float:
        self._roll()
        now = self.clock.now()
        rent = max(0.0, now - self.last_rent_at) / DAY * self.cfg.rent_usd_per_day
        self.last_rent_at = now
        if rent <= 0:
            self._save()
            return 0.0
        self.balance -= rent
        self.spent_month += rent
        self._record("rent", rent, "房租")
        return rent

    # --- 读状态 ---
    def month_capped(self) -> bool:
        self._roll()
        return self.spent_month >= self.cfg.monthly_cap_usd

    def is_broke(self) -> bool:
        return self.balance <= self.cfg.dying_reserve_usd + 1e-9

    def _lines(self) -> list[dict]:
        if not self.ledger_path.exists():
            return []
        out = []
        for raw in self.ledger_path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
        return out

    def runway_days(self) -> float | None:
        now = self.clock.now()
        since = now - 7 * DAY
        out = sum(l["usd"] for l in self._lines() if l["kind"] in ("spend", "rent") and l["time"] >= since)
        if out <= 0:
            return None
        days = max(1.0, min(7.0, (now - self.created_at) / DAY))
        return max(0.0, self.balance) / (out / days)

    def self_share(self, last: int = 50) -> float:
        spends = [l for l in self._lines() if l["kind"] == "spend"][-last:]
        total = sum(l["usd"] for l in spends)
        if total <= 0:
            return 0.0
        return sum(l.get("self_usd", 0.0) for l in spends) / total
