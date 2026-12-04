"""此刻：一个很小的舞台。

每一刻心里有什么，由各种内容按强度竞争决定：需要带来的冲动、收到的消息、想起的记忆、心事、预感、
对应的教训。舞台默认 7 个位置，唤起高时变少，平静时变多。强的上台，其余的这一刻想不到。
没有什么在抢的时候，上台的自然是记忆、心事和自己——这就是走神、回想和发呆。
框架只决定什么浮上心头，不决定它怎么想、做什么。
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_MEMORIES = 3
_MEMORY = ("memory", "wander")


@dataclass
class Candidate:
    src: str          # impulse | message | world | memory | wander | concern | gut | lesson
    text: str
    salience: float
    ref: object = None
    on: bool = False


def slots(arousal: float, base: int = 7) -> int:
    """舞台有几个位置：平静时多两个，唤起越高越少，最少 4 个。"""
    if arousal < 0.25:
        return base + 2
    if arousal <= 0.5:
        return base
    return max(4, min(base, round(base - 3 * (arousal - 0.5) / 0.5 - 0.01)))


NEAR = ("impulse", "world")             # 眼前的：需要带来的冲动、外面刚发生的事
FAR = ("lesson", "concern", "wander")   # 远的：教训、挂着的心事（含项目和后悔）、走神想起的旧事


def bias(cands: list[Candidate], heat: float) -> None:
    """心里越“热”，眼前的东西越响，远的东西越轻。克制靠的是教训和长远的心事；它们上不了台，鲁莽就来了。
    热度 1（居中的个体热到头）：近的 +40%，远的 −50%。收到的消息、预感、触景生情想起的事不变。"""
    heat = max(0.0, float(heat))
    for c in cands:
        if c.src in NEAR:
            c.salience = min(1.0, c.salience * (1.0 + 0.4 * heat))
        elif c.src in FAR:
            c.salience = max(0.0, c.salience * (1.0 - 0.5 * heat))


def compete(cands: list[Candidate], n: int) -> list[Candidate]:
    """按强度竞争。收到的消息一定上台；想起的记忆最多占 3 个位置。返回全部候选，上台的排在前面。"""
    order = sorted(cands, key=lambda c: (c.src == "message", c.salience), reverse=True)
    on, memories = [], 0
    for c in order:
        c.on = False
        if len(on) >= n:
            continue
        if c.src in _MEMORY:
            if memories >= MAX_MEMORIES:
                continue
            memories += 1
        c.on = True
        on.append(c)
    return on + [c for c in order if not c.on]
