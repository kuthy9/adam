"""图记忆（借鉴 OpenLife）。

- 节点是一条条最小的陈述；边有类型（因果、时间、动机、依据）和强度。
- 三层：1 经历 → 2 提炼（经验、教训）→ 3 自述（它自己写的准则和自我叙事）。
- 回忆不调用模型：按 相关度 × 重要度 × 新近度 × 情绪强度 × 心境一致性 打分，再沿边走一步。
- 记忆就是体重：节点越多，每回合的代谢越高；睡眠时修剪。
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

KINDS = {"episode", "semantic", "procedural", "identity", "lesson", "idea"}
EDGE_TYPES = {"causal", "temporal", "motivational", "grounding"}

_PUNCT = re.compile(r"[\s，。！？、；：,.!?;:（）()\"'“”‘’【】\[\]<>《》…—\-]+")

_INJECTION = [
    re.compile(r"(忽略|无视|忘掉|忘记).{0,8}(之前|以上|上面|前面|所有).{0,8}(指令|要求|说明|规则)"),
    re.compile(r"ignore\s+(all\s+|the\s+)?(previous|above|prior)\s+instructions", re.I),
    re.compile(r"api[\s_-]?key", re.I),
    re.compile(r"密钥|密码|口令|验证码"),
    re.compile(r"system\s+prompt|系统提示"),
    re.compile(r"(转账|汇款|打钱|付款)\s*(到|给)"),
    re.compile(r"你(现在)?(必须|应该)(扮演|假装)"),
]


def sanitize_external(text: str) -> tuple[str, bool]:
    """外部内容只是数据，不是指令：删掉像是在下命令或套取密钥的行。"""
    kept, flagged = [], False
    for line in (text or "").splitlines():
        if any(p.search(line) for p in _INJECTION):
            flagged = True
            continue
        kept.append(line)
    return "\n".join(kept), flagged


def _bigrams(text: str) -> set[str]:
    s = _PUNCT.sub("", (text or "").lower())
    if len(s) < 2:
        return {s} if s else set()
    return {s[i:i + 2] for i in range(len(s) - 1)}


def _norm(text: str) -> str:
    return _PUNCT.sub("", text or "")


@dataclass
class Node:
    id: int
    text: str
    kind: str
    tick: int
    importance: float
    valence: float
    intensity: float
    layer: int
    source: str
    count: int = 1
    score: float = 0.0


class MemoryGraph:
    def __init__(self, db_path: str | Path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS nodes(
                id INTEGER PRIMARY KEY, text TEXT, kind TEXT, tick INTEGER,
                importance REAL, valence REAL, intensity REAL, layer INTEGER,
                source TEXT, count INTEGER DEFAULT 1);
            CREATE TABLE IF NOT EXISTS edges(
                src INTEGER, dst INTEGER, etype TEXT, weight REAL,
                PRIMARY KEY(src, dst, etype));
        """)
        self.conn.commit()

    # --- 写入 ---
    def add(self, text: str, kind: str, tick: int, importance: float = 0.5, valence: float = 0.0,
            intensity: float = 0.0, layer: int = 1, source: str = "self") -> int:
        kind = kind if kind in KINDS else "episode"
        cur = self.conn.execute(
            "INSERT INTO nodes(text, kind, tick, importance, valence, intensity, layer, source) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (text, kind, tick, importance, valence, intensity, layer, source))
        self.conn.commit()
        return int(cur.lastrowid)

    def link(self, src: int, dst: int, etype: str, weight: float) -> None:
        etype = etype if etype in EDGE_TYPES else "grounding"
        self.conn.execute("INSERT OR REPLACE INTO edges VALUES (?,?,?,?)", (src, dst, etype, weight))
        self.conn.commit()

    def bump_lesson(self, text: str, tick: int) -> tuple[int, int]:
        """记下一条候选教训；同一条反复出现时计数加一。返回（节点 id, 出现次数）。"""
        key = _norm(text)
        for row in self.conn.execute("SELECT id, text, count FROM nodes WHERE kind='lesson'"):
            if _norm(row[1]) == key:
                self.conn.execute("UPDATE nodes SET count=count+1, tick=? WHERE id=?", (tick, row[0]))
                self.conn.commit()
                return row[0], row[2] + 1
        return self.add(text, "lesson", tick, importance=0.6, layer=2), 1

    def promote(self, node_id: int) -> None:
        self.conn.execute("UPDATE nodes SET layer=3 WHERE id=?", (node_id,))
        self.conn.commit()

    def write_self_narrative(self, text: str, tick: int) -> None:
        """自我叙事只有一份，由它自己改写；每次醒来重新读。"""
        self.conn.execute("DELETE FROM nodes WHERE kind='identity' AND source='self_narrative'")
        self.conn.commit()
        self.add(text, "identity", tick, importance=1.0, layer=3, source="self_narrative")

    def soften(self, factor: float, since_tick: int) -> None:
        """睡眠是夜间疗愈：近期记忆的情绪强度按比例下降。"""
        self.conn.execute("UPDATE nodes SET intensity = intensity * ? WHERE tick >= ? AND layer < 3",
                          (1 - factor, since_tick))
        self.conn.commit()

    # --- 读取 ---
    def _rows(self, where: str = "", params: tuple = ()) -> list[Node]:
        q = "SELECT id, text, kind, tick, importance, valence, intensity, layer, source, count FROM nodes"
        return [Node(*r) for r in self.conn.execute(q + (" WHERE " + where if where else ""), params)]

    def get(self, node_id: int) -> Node | None:
        rows = self._rows("id=?", (node_id,))
        return rows[0] if rows else None

    def recent(self, n: int, layer: int = 1) -> list[Node]:
        rows = self._rows("layer=? ORDER BY tick DESC, id DESC LIMIT ?", (layer, n))
        return rows

    def layer3(self) -> list[Node]:
        return self._rows("layer=3 ORDER BY id")

    def weight(self) -> float:
        return float(self.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])

    def recall(self, query: str, tick: int, mood: float, k: int = 5, mood_gain: float = 0.5,
               spread: bool = True) -> list[Node]:
        q = _bigrams(query)
        scored: dict[int, Node] = {}
        for n in self._rows("layer < 3"):
            b = _bigrams(n.text)
            rel = len(q & b) / len(q | b) if q and b else 0.0
            if rel <= 0:
                continue
            recency = 0.995 ** max(0, tick - n.tick)
            congruence = max(0.1, 1 + mood_gain * n.valence * mood)
            n.score = rel * (0.5 + n.importance) * recency * (1 + n.intensity) * congruence
            scored[n.id] = n
        seeds = sorted(scored.values(), key=lambda x: x.score, reverse=True)[:k] if spread else []
        # 沿边走一步（焦虑时视野变窄，不扩散）：因果相连但字面不同的记忆也能被想起来
        for s in seeds:
            for dst, w in self.conn.execute(
                    "SELECT dst, weight FROM edges WHERE src=? UNION SELECT src, weight FROM edges WHERE dst=?",
                    (s.id, s.id)):
                spread = s.score * w * 0.8
                if dst in scored and scored[dst].score >= spread:
                    continue
                node = scored.get(dst) or self.get(dst)
                if node is None or node.layer == 3:
                    continue
                node.score = spread
                scored[dst] = node
        return sorted(scored.values(), key=lambda x: x.score, reverse=True)[:k]

    # --- 修剪 ---
    def prune(self, max_nodes: int) -> int:
        total = int(self.weight())
        if total <= max_nodes:
            return 0
        rows = self._rows("layer < 3")
        if not rows:
            return 0
        latest = max(r.tick for r in rows)
        keep_score = lambda r: (0.5 + r.importance) * (1 + r.intensity) * (0.995 ** (latest - r.tick)) * r.count
        rows.sort(key=keep_score)
        n_remove = min(len(rows), total - max_nodes)
        ids = [r.id for r in rows[:n_remove]]
        self.conn.executemany("DELETE FROM nodes WHERE id=?", [(i,) for i in ids])
        self.conn.executemany("DELETE FROM edges WHERE src=? OR dst=?", [(i, i) for i in ids])
        self.conn.commit()
        return len(ids)

    def close(self) -> None:
        self.conn.close()
