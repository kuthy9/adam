"""预感：经验沉淀成的直觉。

框架给每一类事记一本账：做过几次、成了几次、得失多少、当时什么心情。近的比远的算得重。
预感只以感觉出现（“这类事最近总是落空，心里没底”），不给数字。
同一本账里还记着每次做这类事是什么感受：攒够了，就是“这类事我做着带劲 / 没劲”。带不带劲不是框架规定的，
是它自己活出来的。
学习用的是框架自己的预期和实际结果之间的差，不依赖模型报的把握。
这本账不靠模型，换脑以后原样保留。
"""

from __future__ import annotations

from urllib.parse import urlparse

from .genome import Genome
from .state import clamp

PRIOR_WEIGHT = 1.0   # 先验相当于几次经验
DECAY = 0.85         # 每来一次新经验，旧的打几折
SURPRISE_DECAY = 0.3  # 越意外，旧的打折越狠（预感改得越快）
SEASONED = 1.5       # 一类事做过这么多次（近的算得重），才说得上有把握、带不带劲
# 带劲 / 没劲的门槛。带劲的线原来是 0.2，定的时候没有数据：一件事的分 = 0.7 × 它本身的滋味 + 0.3 × 当时的心情，滋味是三样相乘
# （敏感 × 碰到的缺口 × 和在乎的东西有多像），做自己的项目平均每次只有 0.11–0.13。c5（0.3.5）四条命各类事的分最高 0.12–0.21，
# “投入地做”5 / 0 / 0 / 0 次。0.15：照 c5 的日志到线的动作 11 / 9 / 11 / 1%，几乎都是自己的项目（0.12 是 19–36%，连看市场都算）。
# 没劲的线和被钱逼着的那一截没动：钱紧以后才有数据。
LIKE, DISLIKE = 0.15, -0.15
COMPELLED = 0.15     # 被钱逼着去做的事，做起来本身就不好受这么多

_NAMES = {
    "sandbox:business": "小市场里的生意活", "sandbox:academic": "小市场里的研究题",
    "sandbox:creative": "做自己的作品", "sandbox:leisure": "去资料库读东西",
    "sandbox:look": "去小市场看看", "sandbox:patient": "要等一等的大活", "sandbox:none": "已经不在了的活",
    "project": "自己的项目", "diary": "写日记", "request_account": "申请账号",
    "read_web": "读网页", "http_api": "调用接口",
}


def kind_of(tool: str, args: dict | None, activity: str = "") -> str:
    """一件事属于“哪一类”：先按工具和对象分。"""
    args = args if isinstance(args, dict) else {}
    if tool == "sandbox":
        return activity if activity.startswith("sandbox:") else "sandbox:look"
    if tool == "read_web":
        try:
            host = (urlparse(str(args.get("url") or "")).hostname or "").lower()
        except ValueError:   # 写坏的网址
            host = ""
        return f"read_web:{host}" if host else "read_web"
    if tool == "http_api":
        service = str(args.get("service") or "").strip().lower()
        method = str(args.get("method") or "GET").strip().upper()
        return f"http_api:{service}:{method}" if service else "http_api"
    return str(tool or "")


def kind_name(kind: str) -> str:
    if kind in _NAMES:
        return _NAMES[kind]
    head, _, rest = (kind or "").partition(":")
    if head == "read_web":
        return f"读 {rest} 的网页"
    if head == "http_api":
        service, _, method = rest.partition(":")
        return f"{service} 的 {method} 请求" if method else f"{service} 的接口"
    return _NAMES.get(head) or "这类事"


def felt_value(sign: int, strength: float, mood: float, pushed: bool = False, weight: float = 1.0) -> float:
    """记进账本的“当时的感受”：这件事做起来本身有多好受或难受（strength 用评价里的 taste：不看意外不意外，
    也不算拿到钱的那口气），加上一部分做它时的心情；被钱逼着去做的（pushed），再难受一截。
    所以一件挣钱的活，只要是被逼着做的，做熟了、回回挣到钱，也会变成没劲；它自己在乎的事不会。
    weight：这个个体有多看重按自己的意思来（“要自由”），被逼着做就有多难受。"""
    return clamp(0.7 * sign * clamp(strength) + 0.3 * clamp(mood, -1.0, 1.0)
                 - (COMPELLED * weight if pushed else 0.0), -1.0, 1.0)


def _num(x, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


class Gut:
    def __init__(self, table: dict | None = None):
        self.table: dict[str, dict] = {}
        for kind, row in (table or {}).items():
            if isinstance(row, dict) and _num(row.get("n"), -1.0) >= 0:
                self.table[str(kind)] = {"n": _num(row.get("n")), "ok": _num(row.get("ok")),
                                         "usd": _num(row.get("usd")), "mood": _num(row.get("mood")),
                                         "tick": int(_num(row.get("tick")))}

    @classmethod
    def inherit(cls, table: dict | None, share: float = 0.5) -> "Gut":
        """从上一代继承一部分：方向留着，分量打折。"""
        gut = cls(table)
        for row in gut.table.values():
            for k in ("n", "ok", "usd", "mood"):
                row[k] *= share
        return gut

    def to_dict(self) -> dict:
        return {k: dict(v) for k, v in self.table.items()}

    def known(self, kind: str) -> float:
        return self.table.get(kind, {}).get("n", 0.0)

    def typical(self, kind: str) -> float:
        """这类事平均一次能挣多少（没挣到的时候，用它来估计失去了什么）。"""
        row = self.table.get(kind)
        return row["usd"] / row["n"] if row and row["n"] > 0 else 0.0

    @staticmethod
    def _prior(g: Genome, survival_gap: float = 0.0) -> float:
        # 没做过的事偏乐观还是偏悲观，看冒险；生存吃紧时，“绝境反应”决定更敢赌还是更缩
        return clamp(0.35 + 0.3 * g.t("risk") + 0.15 * g.t("desperation") * clamp(survival_gap), 0.05, 0.95)

    def expect(self, kind: str, g: Genome, survival_gap: float = 0.0) -> float:
        row = self.table.get(kind)
        prior = self._prior(g, survival_gap)
        if not row:
            return prior
        return clamp((row["ok"] + prior * PRIOR_WEIGHT) / (row["n"] + PRIOR_WEIGHT))

    def observe(self, kind: str, ok: bool, usd: float, valence: float, g: Genome, tick: int) -> float:
        """记下一次结果，返回有多意外（0…1）。"""
        actual = 1.0 if ok else 0.0
        surprise = abs(self.expect(kind, g) - actual)
        decay = max(0.5, DECAY - SURPRISE_DECAY * surprise)
        row = self.table.setdefault(kind, {"n": 0.0, "ok": 0.0, "usd": 0.0, "mood": 0.0, "tick": tick})
        row["n"] = row["n"] * decay + 1.0
        row["ok"] = row["ok"] * decay + actual
        row["usd"] = row["usd"] * decay + _num(usd)
        row["mood"] = row["mood"] * decay + _num(valence)
        row["tick"] = int(tick)
        return surprise

    def liking(self, kind: str) -> float:
        """这类事做起来的感受（-1…1）。做得太少还说不上。"""
        row = self.table.get(kind)
        if not row or row["n"] < SEASONED:
            return 0.0
        return clamp(row["mood"] / row["n"], -1.0, 1.0)

    def taste(self, kind: str) -> str | None:
        """带不带劲，说成感觉。不好不坏就没有特别的感觉。
        和它在乎的东西有多相关，已经算在每一次的感受里（评价里的 taste），这里不再另加。"""
        e = self.liking(kind)
        if e >= LIKE:
            return "这类事我做着带劲"
        if e <= DISLIKE:
            return "这类事做着没劲"
        return None

    def feeling(self, kind: str, g: Genome, tilt: float = 0.0) -> str | None:
        """这类事在心里是什么感觉。经验太少或不好不坏，就没有特别的感觉。
        tilt：此刻的滋味把感觉偏多少（怕的时候往坏处想，气的时候往好处想）；账本本身不动。"""
        n = self.known(kind)
        if n < 0.5:
            return None
        e = clamp(self.expect(kind, g) + tilt)
        if e < 0.25 and n >= 1.5:
            return "这类事最近总是落空，心里没底"
        if e < 0.4:
            return "这类事最近不太顺"
        if e > 0.75 and n >= 1.5:
            return "这类事我心里有数"
        return None
