"""自我：在乎的东西、心事、今天。越往后越是它自己活出来的。

- 在乎的东西：由它在睡眠时自己提出。付过代价才算数：在两次睡眠里都出现，或者框架能核实它为此
  放弃过收入、花过钱和时间，才记下来。代价付得越多分量越重；长期不照着做会淡。最多同时 5 条。
- 心事：想做的事被打断或没做成，自动成为心事；项目是长期的心事；睡前它可以说哪些事要带到明天。
  心事有热度，会慢慢淡，执念越强淡得越慢。了结有三种：做成、它自己放下、淡到不了了之。
- 今天：今天到现在发生了什么，一直在心里。
“我是谁”那段话和每一版的存档在记忆里（memory.story），只有睡眠能改。
这个模块不调用模型，也不碰钱包。
"""

from __future__ import annotations

import re

from dataclasses import asdict, dataclass

from .config import SelfConfig
from .genome import Genome
from .memory import _norm, lexical_similarity
from .state import clamp

SAME_VALUE = 0.8     # 两句话像到这个程度，算同一条在乎的东西
TODAY_KEEP = 12
_TIMES = re.compile(r"^(.*)（(\d+) 次）$", re.S)   # “今天到现在”里连着一样的话：只留一条，标次数
MAX_HOURS = 24.0


@dataclass
class Value:
    text: str
    weight: float = 0.4
    born_day: int = 1
    seen_day: int = 1
    mentions: int = 1
    cost: int = 0        # 核实过的代价付了几次


@dataclass
class Concern:
    id: int
    text: str
    kind: str
    heat: float
    source: str          # interrupted | project | carried | regret（后悔的事不会因为别的事做成就了结）
    born_tick: int
    status: str = "open"  # open | done | dropped | faded


def _load(cls, rows) -> list:
    out = []
    for r in rows if isinstance(rows, list) else []:
        try:
            out.append(cls(**{k: v for k, v in r.items() if k in cls.__dataclass_fields__}))
        except (TypeError, AttributeError):
            continue
    return out


class Self:
    def __init__(self, data: dict | None = None, cfg: SelfConfig | None = None):
        data = data if isinstance(data, dict) else {}
        self.cfg = cfg or SelfConfig()
        self.values: list[Value] = _load(Value, data.get("values"))
        self.candidates: list[dict] = [c for c in data.get("candidates") or [] if isinstance(c, dict) and c.get("text")] \
            if isinstance(data.get("candidates"), list) else []
        self.concerns: list[Concern] = [c for c in _load(Concern, data.get("concerns")) if c.status == "open"]
        self.today: list[str] = [str(x) for x in data.get("today") or []] if isinstance(data.get("today"), list) else []
        self._next = int(data.get("next_id") or 1)
        self._synced = int(data.get("synced_tick") or 0)

    def to_dict(self) -> dict:
        return {"values": [asdict(v) for v in self.values], "candidates": [dict(c) for c in self.candidates],
                "concerns": [asdict(c) for c in self.concerns], "today": list(self.today),
                "next_id": self._next, "synced_tick": self._synced}

    # --- 在乎的东西 ---
    def numbered(self) -> list[str]:
        """给大脑看的编号顺序：已经算数的在前，候选在后。"""
        return [v.text for v in self.values] + [c["text"] for c in self.candidates]

    @staticmethod
    def _same(a: str, b: str) -> bool:
        return _norm(a) == _norm(b) or lexical_similarity(a, [b])[0] >= SAME_VALUE

    def propose_value(self, text: str, day: int, costly: bool = False, same_as: int | None = None) -> str:
        """它在睡眠时说“我在乎这个”。返回 candidate（还不算数）/ promoted（记下了）/ reinforced（又一次）。"""
        text = (text or "").strip()
        value = cand = None
        if isinstance(same_as, int) and not isinstance(same_as, bool) and 1 <= same_as <= len(self.values):
            value = self.values[same_as - 1]
        elif isinstance(same_as, int) and not isinstance(same_as, bool) \
                and len(self.values) < same_as <= len(self.values) + len(self.candidates):
            cand = self.candidates[same_as - len(self.values) - 1]
        else:
            value = next((v for v in self.values if self._same(v.text, text)), None)
            cand = None if value else next((c for c in self.candidates if self._same(c["text"], text)), None)
        if value is not None:
            if value.seen_day != day:
                value.mentions += 1
                value.weight = clamp(value.weight + 0.15)
            if costly:
                value.cost += 1
                value.weight = clamp(value.weight + 0.2)
            value.seen_day = day
            return "reinforced"
        if not text and cand is None:
            return "candidate"
        if cand is None:
            cand = {"text": text, "mentions": 1, "first_day": day, "seen_day": day}
            self.candidates.append(cand)
        elif cand.get("seen_day") != day:
            cand["mentions"] = int(cand.get("mentions", 1)) + 1
            cand["seen_day"] = day
        if not costly and int(cand.get("mentions", 1)) < 2:
            return "candidate"
        self.candidates.remove(cand)
        new = Value(cand["text"], 0.6 if costly else 0.4, day, day, int(cand.get("mentions", 1)), 1 if costly else 0)
        if len(self.values) >= self.cfg.max_values:
            self.values.remove(min(self.values, key=lambda v: v.weight))
        self.values.append(new)
        return "promoted"

    def fade_values(self, day: int) -> list[str]:
        """每次睡眠跑一次：三天以上没再提起、也没为它做过什么的，分量变轻；轻到一定程度就不算了。"""
        gone = []
        for v in list(self.values):
            if day - v.seen_day >= 3:
                v.weight -= 0.03
                if v.weight < 0.15:
                    self.values.remove(v)
                    gone.append(v.text)
        self.candidates = [c for c in self.candidates if day - int(c.get("seen_day", day)) <= 7]
        return gone

    def stake(self, text: str, skip_kind: str = "") -> float:
        """一件事和它在乎的东西、挂着的心事有多相关（0…1）。只用来算利害，不替它判断对错。

        skip_kind：这件事自己的类别。同一类事没做成留下的心事不算进来——否则失败一次就更在意、
        再失败就更难受，意料之中的失败反而越来越痛，和“习惯化”正相反。"""
        best = 0.0
        if self.values:
            sims = lexical_similarity(text, [v.text for v in self.values])
            best = max([v.weight * min(1.0, s * 2.5) for v, s in zip(self.values, sims) if s >= 0.1] + [best])
        others = [c for c in self.concerns if not (skip_kind and c.kind == skip_kind and c.source == "interrupted")]
        if others:
            sims = lexical_similarity(text, [c.text for c in others])
            best = max([c.heat * 0.8 * min(1.0, s * 2.5) for c, s in zip(others, sims) if s >= 0.1] + [best])
        return clamp(best)

    # --- 心事 ---
    def open_concern(self, text: str, kind: str, heat: float, source: str, tick: int) -> Concern:
        text = (text or "").strip()[:200]
        for c in self.concerns:
            same = (c.kind == kind and c.source == source and source != "project") if kind \
                else (not c.kind and _norm(c.text) == _norm(text))
            if same:
                # 同一类事又没做成：不重复开。热度看这一次有多大感觉，取大的，不按次数往上加——
                # 它一天动一两百下，按次数加的热度会把一件心事顶在 1.0（c4：55–86% 的时刻）
                c.heat = clamp(max(c.heat, heat))
                c.text = text or c.text
                return c
        c = Concern(self._next, text, kind or "", clamp(heat), source, int(tick))
        self._next += 1
        self.concerns.append(c)
        return c

    def _close(self, c: Concern, how: str) -> Concern:
        c.status = how
        self.concerns.remove(c)
        return c

    def resolve(self, kind: str, how: str = "done") -> list[Concern]:
        """这类事做成了：挂着的同类心事了结。"""
        return [self._close(c, how) for c in list(self.concerns)
                if kind and c.kind == kind and c.source not in ("project", "regret")]

    def drop(self, cue: str) -> Concern | None:
        """它自己说放下：按它的说法找最像的一件（也可以说第几件）。"""
        cue = (cue or "").strip()
        order = self.hot(len(self.concerns))
        if not cue or not order:
            return None
        if cue.isascii() and cue.isdigit():
            return self._close(order[int(cue) - 1], "dropped") if 1 <= int(cue) <= len(order) else None
        sims = lexical_similarity(cue, [c.text for c in order])
        best = max(range(len(order)), key=lambda i: sims[i])
        return self._close(order[best], "dropped") if sims[best] >= 0.15 else None

    def cool(self, hours: float, g: Genome) -> list[Concern]:
        """时间流逝：心事慢慢淡，执念越强淡得越慢。返回这一次淡到不了了之的。"""
        hours = max(0.0, min(float(hours), MAX_HOURS))
        keep = (1.0 - 0.06 * (1.5 - g.t("obsession"))) ** hours
        faded = []
        for c in list(self.concerns):
            c.heat *= keep
            if c.source == "project":
                c.heat = max(c.heat, 0.3)     # 项目是长期的心事，不会自己淡掉
            elif c.heat < 0.08:
                faded.append(self._close(c, "faded"))
        return faded

    def hot(self, n: int | None = None) -> list[Concern]:
        n = self.cfg.top_concerns if n is None else n
        return sorted(self.concerns, key=lambda c: c.heat, reverse=True)[:n]

    def sync_projects(self, projects: list[dict], tick: int) -> list[Concern]:
        """项目是长期的心事：开着的项目各挂一件；项目结束了，那件心事也了结（返回它们）。"""
        open_kinds = {}
        for p in projects or []:
            if isinstance(p, dict) and p.get("name"):
                open_kinds[f"project:{p['name']}"] = p
        closed = [self._close(c, "done") for c in list(self.concerns)
                  if c.source == "project" and c.kind not in open_kinds]
        mine = {c.kind: c for c in self.concerns if c.source == "project"}
        for kind, p in open_kinds.items():
            text = f"我在做的「{p['name']}」" + (f"：{p['goal']}" if p.get("goal") else "")
            c = mine.get(kind)
            if c is None:
                c = Concern(self._next, text[:200], kind, 0.5, "project", int(tick))
                self._next += 1
                self.concerns.append(c)
            elif int(p.get("updated_tick") or 0) >= self._synced:
                # 刚动过它：回到心上。动一下是 0.6，动几十下也是 0.6——比上台的线（0.5）高一点，留几个钟头再退下去
                c.heat = max(c.heat, 0.6)
        self._synced = int(tick)
        return closed

    # --- 今天 ---
    def note_today(self, line: str) -> None:
        """今天到现在又多了一件事。和上一条一样的不另起一条，标上次数（c5：一天看市场三四十次，12 条里好几条是同一句）。"""
        line = (line or "").strip()[:200]
        if self.today and line:
            last = self.today[-1]
            m = _TIMES.match(last)
            base, k = (m.group(1), int(m.group(2))) if m else (last, 1)
            if base == line:
                self.today[-1] = f"{line}（{k + 1} 次）"
                return
        self.today.append(line)
        if len(self.today) > TODAY_KEEP:
            head = self.today[:1] if self.today[0].startswith("（昨天）") else []
            self.today = head + self.today[-(TODAY_KEEP - len(head)):]

    def new_day(self, yesterday_summary: str) -> None:
        """睡了一整觉：今天从头开始，只带着对昨天的一句印象。"""
        summary = (yesterday_summary or "").strip()
        self.today = [f"（昨天）{summary[:200]}"] if summary else []
