"""钱包：v2 里钱就是能量。

- 出生时 Kris 存入种子钱；每次思考、每天的房租都从这里扣；挣到的钱记进来。
- 余额降到临终预留，就开始走向死亡；本月花费到上限，就休眠到下个月。
- Kris 中途给钱记为 gift，在监控里算一次干预。
- 世界一侧的花费（守卫判定、沙盒里扮演客户的模型）记为 overhead：算进本月花费，不扣它的余额。

状态存在 wallet.json（原子写），每一笔都追加到同目录的 ledger.jsonl。
正在运行的生命和 Kris 的命令行（give/earn/spend）会同时改钱包：每次读写都先加锁、重新读盘，谁的钱都不会丢。
"""

from __future__ import annotations

import json
from pathlib import Path

from .clock import month_of
from .config import WalletConfig
from .filelock import locked

DAY = 86400.0


class MonthlyCapReached(Exception):
    """本月花费到了 Kris 设的上限：休眠到下个月，不算死亡。"""


class LifeCapReached(Exception):
    """这条命调用大脑花的真钱到了上限（wallet.life_cap_usd）。"""


class Wallet:
    def __init__(self, path: str | Path, cfg: WalletConfig, clock):
        self.path = Path(path)
        self.ledger_path = self.path.with_name("ledger.jsonl")
        self.lock_path = self.path.with_name("wallet.lock")
        self.cfg = cfg
        self.clock = clock
        with locked(self.lock_path):
            if self.path.exists():
                self._load()
            else:
                now = clock.now()
                self._balance = float(cfg.seed_usd)
                self._spent_month = 0.0
                self._spent_brain = 0.0
                self.month = month_of(now)
                self._last_rent_at = now
                self.created_at = now
                self._record("seed", cfg.seed_usd, "种子钱")

    def _load(self) -> None:
        d = json.loads(self.path.read_text(encoding="utf-8"))
        self._balance = float(d["balance"])
        self._spent_month = float(d["spent_month"])
        self._spent_brain = float(d.get("spent_brain", 0.0))   # 这条命一生调用大脑花的真钱；旧的钱包文件没有这一项
        self.month = d["month"]
        self._last_rent_at = float(d["last_rent_at"])
        self.created_at = float(d.get("created_at", self._last_rent_at))

    def _fresh(self) -> None:
        with locked(self.lock_path):
            self._load()

    # 读的时候都从盘上取最新值：别的进程可能刚改过
    @property
    def balance(self) -> float:
        self._fresh()
        return self._balance

    @property
    def spent_month(self) -> float:
        self._fresh()
        return self._spent_month

    @property
    def spent_brain(self) -> float:
        self._fresh()
        return self._spent_brain

    @property
    def last_rent_at(self) -> float:
        self._fresh()
        return self._last_rent_at

    # --- 记账（都在锁里：先读盘，再改，再写盘） ---
    def _roll(self) -> None:
        m = month_of(self.clock.now())
        if m != self.month:
            self.month, self._spent_month = m, 0.0
            self._save()

    def _record(self, kind: str, usd: float, what: str, **extra) -> None:
        line = {"time": self.clock.now(), "kind": kind, "usd": round(float(usd), 6), "what": what,
                "balance_after": round(self._balance, 6), **extra}
        with open(self.ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"balance": self._balance, "spent_month": self._spent_month, "month": self.month,
                                   "spent_brain": self._spent_brain,
                                   "last_rent_at": self._last_rent_at, "created_at": self.created_at}),
                       encoding="utf-8")
        tmp.replace(self.path)

    def _mutate(self, fn) -> None:
        with locked(self.lock_path):
            self._load()
            self._roll()
            fn()

    def spend(self, usd: float, what: str, self_share: float = 0.0, brain: bool = False) -> None:
        """brain：这笔钱是不是调用大脑花掉的真钱（沙盒里别的花销是沙盒自己的钱，不算进每条命的上限）。"""
        def go():
            self._balance -= usd
            self._spent_month += usd
            if brain:
                self._spent_brain += usd
            self._record("spend", usd, what, self_usd=round(usd * max(0.0, min(1.0, self_share)), 8))
        self._mutate(go)

    def overhead(self, usd: float, what: str) -> None:
        def go():
            self._spent_month += usd
            self._spent_brain += usd   # 世界那一侧的判定也是真的在调用大脑
            self._record("overhead", usd, what)
        self._mutate(go)

    def earn(self, usd: float, source: str) -> None:
        def go():
            self._balance += usd
            self._record("earn", usd, source)
        self._mutate(go)

    def gift(self, usd: float, giver: str = "Kris") -> None:
        def go():
            self._balance += usd
            self._record("gift", usd, giver)
        self._mutate(go)

    def pay_rent(self) -> float:
        charged = [0.0]

        def go():
            now = self.clock.now()
            rent = max(0.0, now - self._last_rent_at) / DAY * self.cfg.rent_usd_per_day
            self._last_rent_at = now
            if rent <= 0:
                self._save()
                return
            self._balance -= rent
            self._spent_month += rent
            self._record("rent", rent, "房租")
            charged[0] = rent
        self._mutate(go)
        return charged[0]

    # --- 读状态 ---
    def month_capped(self) -> bool:
        with locked(self.lock_path):
            self._load()
            self._roll()
            return self._spent_month >= self.cfg.monthly_cap_usd

    def life_capped(self) -> bool:
        cap = self.cfg.life_cap_usd
        return cap > 0 and self.spent_brain >= cap - 1e-9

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
