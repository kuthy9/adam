"""时钟：真实时间，或测试和试跑用的模拟时间。

v2 里它按真实时间醒和睡；模拟时钟的 sleep 会立刻把时间往前拨，一条命几秒钟就能跑完。
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

WEEKDAYS = "一二三四五六日"


class RealClock:
    def now(self) -> float:
        return time.time()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


class FakeClock:
    def __init__(self, start: float = 1_796_000_000.0):
        self.t = float(start)

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.advance(seconds)

    def advance(self, seconds: float) -> None:
        self.t += max(0.0, float(seconds))


def month_of(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m")


def describe_time(ts: float, tz: str) -> str:
    d = datetime.fromtimestamp(ts, ZoneInfo(tz))
    return f"{d.month}月{d.day}日 星期{WEEKDAYS[d.weekday()]} {d:%H:%M}"
