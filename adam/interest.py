"""兴趣：在基因给的大方向上，靠经历长出来。

- 兴趣的燃料是"进步的速度"（预测误差在变小），不是成功率。
- 四个阶段（Hidi & Renninger）：1 被触发 → 2 被维持 → 3 开始变成自己的 → 4 稳定的个人兴趣。
- 兴趣和能量分开记账：这里永远不碰能量。
"""

from __future__ import annotations

from .state import clamp

WINDOW = 4
THRESHOLDS = {2: 0.25, 3: 0.5, 4: 0.75}
PHASE4_MIN_OBS = 10


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


class InterestTracker:
    def __init__(self) -> None:
        self.items: dict[str, dict] = {}

    def _new(self, tick: int) -> dict:
        return {"value": 0.15, "phase": 1, "errors": [], "count": 0, "last_tick": tick, "above": 0}

    def observe(self, activity: str, prediction_error: float, tick: int) -> float:
        it = self.items.setdefault(activity, self._new(tick))
        errs = it["errors"]
        errs.append(clamp(prediction_error))
        del errs[:-2 * WINDOW]
        it["count"] += 1
        it["last_tick"] = tick
        lp = 0.0
        if len(errs) >= 2:
            half = len(errs) // 2
            lp = _mean(errs[:half]) - _mean(errs[half:])
        trigger = 0.05 if it["count"] <= 2 else 0.0
        repetition = 0.03 if (abs(lp) < 0.02 and it["count"] > 2) else 0.0
        it["value"] = clamp(it["value"] + 0.6 * lp + trigger - repetition)
        self._update_phase(it)
        return lp

    def _update_phase(self, it: dict) -> None:
        nxt = it["phase"] + 1
        if nxt in THRESHOLDS and it["value"] >= THRESHOLDS[nxt]:
            it["above"] += 1
            enough_obs = nxt < 4 or it["count"] >= PHASE4_MIN_OBS
            if it["above"] >= 2 and enough_obs:
                it["phase"], it["above"] = nxt, 0
        else:
            it["above"] = 0
        cur = it["phase"]
        if cur in THRESHOLDS and it["value"] < THRESHOLDS[cur] - 0.15:
            it["phase"] = cur - 1

    def decay(self, tick: int) -> None:
        for it in self.items.values():
            if tick - it["last_tick"] > 20:
                it["value"] = clamp(it["value"] - 0.002)
                self._update_phase(it)

    def value(self, activity: str) -> float:
        return self.items.get(activity, {}).get("value", 0.0)

    def phase(self, activity: str) -> int:
        return self.items.get(activity, {}).get("phase", 0)

    def top(self, n: int = 3) -> list[tuple[str, float, int]]:
        ranked = sorted(self.items.items(), key=lambda kv: kv[1]["value"], reverse=True)
        return [(k, round(v["value"], 3), v["phase"]) for k, v in ranked[:n]]

    def describe(self) -> str:
        names = {1: "刚被触发", 2: "被维持", 3: "开始变成自己的", 4: "稳定的兴趣"}
        top = self.top(3)
        if not top:
            return "你还没有特别感兴趣的事。"
        return "你的兴趣：" + "；".join(f"{a}（{v:.2f}，{names[p]}）" for a, v, p in top) + "。"

    def to_dict(self) -> dict:
        return {"items": self.items}

    @classmethod
    def from_dict(cls, d: dict) -> "InterestTracker":
        t = cls()
        t.items = d.get("items", {})
        return t
