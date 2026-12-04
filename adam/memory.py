"""自传体记忆：人生阶段 ← 日子 ← 事件。

- 每条经历用第一人称写，带着发生的时刻、属于哪一类事、当时的感觉。
- 细节会淡：够久以前、感觉不强烈的事件丢掉原文，只留在“这一天”的小结里；强烈的留着。
- 想起有四条路，都不调用模型：触景生情、按事找、主动回想、走神。
- 相似度的算法可以替换；默认用不依赖任何模型的字面算法，给少见的字组更高的权重。
外部内容进入此刻和记忆之前，先过 sanitize_external。
"""

from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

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


@lru_cache(maxsize=2048)   # 每条几十 KB，只留最近常用的
def _bigrams(text: str) -> frozenset:
    s = _PUNCT.sub("", (text or "").lower())
    if len(s) < 2:
        return frozenset({s}) if s else frozenset()
    return frozenset(s[i:i + 2] for i in range(len(s) - 1))


def _norm(text: str) -> str:
    return _PUNCT.sub("", text or "")


# 自传体记忆：人生阶段 ← 日子 ← 事件。细节会淡，要旨留在“这一天”里。
# 想起有四条路，都不调用模型：触景生情、按事找、主动回想、走神。

_PARTS = ((5, "凌晨"), (9, "早上"), (12, "上午"), (14, "中午"), (18, "下午"), (24, "晚上"))
SAME = 0.6        # 相似到这个程度算“同一件事”
RELEVANT = 0.08   # 低于它算不相干


def when_text(ts: float, now_ts: float, tz: str) -> str:
    """把一个时刻说成离现在多远：刚才、今天早上、昨天下午、4 天前……"""
    zone = ZoneInfo(tz)
    then, now = datetime.fromtimestamp(ts, zone), datetime.fromtimestamp(now_ts, zone)
    if 0 <= now_ts - ts < 15 * 60:
        return "刚才"
    days = (now.date() - then.date()).days
    part = next(name for limit, name in _PARTS if then.hour < limit)
    if days <= 0:
        return f"今天{part}"
    if days == 1:
        return f"昨天{part}"
    if days == 2:
        return f"前天{part}"
    if days < 14:
        return f"{days} 天前"
    if days < 60:
        return f"{days // 7} 周前"
    return f"{days // 30} 个月前"


def _mood_then(valence: float, intensity: float) -> str:
    if valence <= -0.5 and intensity >= 0.4:
        return "当时很沮丧"
    if valence < -0.15:
        return "当时不太好受"
    if valence >= 0.5 and intensity >= 0.4:
        return "当时很高兴"
    if valence > 0.15:
        return "当时挺顺心"
    return ""


def lexical_similarity(query: str, texts: list[str], idf: dict | None = None, default: float = 1.0,
                       norms: dict | None = None) -> list[float]:
    """字面相似度，不依赖任何模型：按二元字切分，少见的字组权重高（idf），余弦式归一。
    norms：同一份 idf 下每段文字的模长可以记下来重复用。"""
    q = _bigrams(query)
    if not q:
        return [0.0] * len(texts)
    if idf is None:
        return [len(q & b) / math.sqrt(len(q) * len(b)) if b else 0.0 for b in map(_bigrams, texts)]
    w2 = {g: idf.get(g, default) ** 2 for g in q}
    qn = math.sqrt(sum(w2.values()))
    out = []
    for t in texts:
        b = _bigrams(t)
        vn = norms.get(t) if norms is not None else None
        if vn is None:
            vn = math.sqrt(sum(idf.get(g, default) ** 2 for g in b))
            if norms is not None:
                norms[t] = vn
        out.append(sum(w2[g] for g in q & b) / (qn * vn) if qn and vn else 0.0)
    return out


@dataclass
class Recall:
    route: str      # associate | kind | deliberate | wander
    table: str      # episodes | days | chapters | knowledge
    id: int
    raw: str        # 记忆本身
    text: str       # 带着时间感和心情的说法
    ts: float = 0.0
    valence: float = 0.0
    intensity: float = 0.0
    score: float = 0.0


class Memory:
    def __init__(self, db_path: str | Path, tz: str = "America/Toronto", born_ts: float = 0.0, similarity=None):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.tz = tz
        self.born_ts = float(born_ts)
        self._similarity = similarity  # 可替换：(query, texts) -> [0…1]；默认用字面算法
        self._idf_cache: tuple | None = None
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS episodes(
                id INTEGER PRIMARY KEY, tick INTEGER, ts REAL, day INTEGER, kind TEXT, text TEXT,
                valence REAL, intensity REAL, novelty REAL, source TEXT,
                costly INTEGER DEFAULT 0, faded INTEGER DEFAULT 0, obs TEXT DEFAULT '');
            CREATE TABLE IF NOT EXISTS days(day INTEGER PRIMARY KEY, ts REAL, text TEXT, valence REAL);
            CREATE TABLE IF NOT EXISTS chapters(
                id INTEGER PRIMARY KEY, title TEXT, text TEXT, day_start INTEGER, day_end INTEGER);
            CREATE TABLE IF NOT EXISTS knowledge(
                id INTEGER PRIMARY KEY, text TEXT, kind_tag TEXT, type TEXT, count INTEGER DEFAULT 1, tick INTEGER);
            CREATE TABLE IF NOT EXISTS story(id INTEGER PRIMARY KEY, tick INTEGER, day INTEGER, text TEXT);
        """)
        if "obs" not in [r[1] for r in self.conn.execute("PRAGMA table_info(episodes)")]:
            self.conn.execute("ALTER TABLE episodes ADD COLUMN obs TEXT DEFAULT ''")
        self.conn.commit()

    # --- 时间 ---
    def day_of(self, ts: float) -> int:
        """活着的第几天：出生那天是第 1 天，按当地日期算。"""
        zone = ZoneInfo(self.tz)
        born = datetime.fromtimestamp(self.born_ts, zone).date()
        return max(1, (datetime.fromtimestamp(ts, zone).date() - born).days + 1)

    # --- 写入 ---
    def add_episode(self, text: str, ts: float, tick: int, kind: str = "", valence: float = 0.0,
                    intensity: float = 0.0, novelty: float = 0.0, source: str = "act", costly: bool = False,
                    obs: str = "") -> int:
        """obs：这件事的结果本身（不带当时的念头）。新不新奇只拿结果和以前的结果比。"""
        cur = self.conn.execute(
            "INSERT INTO episodes(tick, ts, day, kind, text, valence, intensity, novelty, source, costly, obs) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (int(tick), float(ts), self.day_of(ts), kind, text, float(valence), float(intensity), float(novelty),
             source, 1 if costly else 0, obs))
        self.conn.commit()
        return int(cur.lastrowid)

    def write_day(self, day: int, text: str, valence: float, ts: float) -> None:
        self.conn.execute("INSERT OR REPLACE INTO days(day, ts, text, valence) VALUES (?,?,?,?)",
                          (int(day), float(ts), text, float(valence)))
        self.conn.commit()

    def write_chapter(self, title: str, text: str, day_start: int, day_end: int) -> int:
        cur = self.conn.execute("INSERT INTO chapters(title, text, day_start, day_end) VALUES (?,?,?,?)",
                                (title, text, int(day_start), int(day_end)))
        self.conn.commit()
        return int(cur.lastrowid)

    def bump_knowledge(self, text: str, kind_tag: str, type_: str, tick: int,
                       same_id: int | None = None) -> tuple[int, int]:
        """记下一条认识或教训；意思相同的累计。返回（编号, 累计次数）。累计两次成为“我知道的事”。"""
        row = None
        if same_id is not None:
            row = self.conn.execute("SELECT id, count FROM knowledge WHERE id=?", (same_id,)).fetchone()
        if row is None:
            key = _norm(text)
            row = next((r for r in self.conn.execute("SELECT id, text, count FROM knowledge")
                        if _norm(r["text"]) == key), None)
        if row is not None:
            self.conn.execute("UPDATE knowledge SET count=count+1, tick=? WHERE id=?", (int(tick), row["id"]))
            self.conn.commit()
            return int(row["id"]), int(row["count"]) + 1
        cur = self.conn.execute("INSERT INTO knowledge(text, kind_tag, type, tick) VALUES (?,?,?,?)",
                                (text, kind_tag or "", type_, int(tick)))
        self.conn.commit()
        return int(cur.lastrowid), 1

    def write_story(self, text: str, tick: int, day: int) -> None:
        """“我是谁”：每一版都留档。只有睡眠会调用它。"""
        self.conn.execute("INSERT INTO story(tick, day, text) VALUES (?,?,?)", (int(tick), int(day), text))
        self.conn.commit()

    # --- 读取 ---
    def episodes(self, day: int | None = None, since_ts: float | None = None,
                 include_faded: bool = False) -> list[dict]:
        where, params = [], []
        if day is not None:
            where.append("day=?")
            params.append(int(day))
        if since_ts is not None:
            where.append("ts>=?")
            params.append(float(since_ts))
        if not include_faded:
            where.append("faded=0")
        q = "SELECT * FROM episodes" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts, id"
        return [dict(r) for r in self.conn.execute(q, params)]

    def days(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM days ORDER BY day")]

    def chapters(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM chapters ORDER BY id")]

    def knowledge(self, type_: str | None = None, known_only: bool = False) -> list[dict]:
        rows = [dict(r) for r in self.conn.execute("SELECT * FROM knowledge ORDER BY id")]
        for r in rows:
            r["known"] = r["count"] >= 2
        return [r for r in rows if (type_ is None or r["type"] == type_) and (r["known"] or not known_only)]

    def story(self) -> str:
        row = self.conn.execute("SELECT text FROM story ORDER BY id DESC LIMIT 1").fetchone()
        return row["text"] if row else ""

    def story_versions(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM story ORDER BY id")]

    def stats(self) -> dict:
        one = lambda q: int(self.conn.execute(q).fetchone()[0])
        return {"episodes": one("SELECT COUNT(*) FROM episodes"),
                "faded": one("SELECT COUNT(*) FROM episodes WHERE faded=1"),
                "days": one("SELECT COUNT(*) FROM days"), "chapters": one("SELECT COUNT(*) FROM chapters"),
                "knowledge": one("SELECT COUNT(*) FROM knowledge"),
                "known": one("SELECT COUNT(*) FROM knowledge WHERE count>=2")}

    # --- 相似度 ---
    def _idf(self) -> tuple[dict, float, dict]:
        """每个字组有多少见。语料每多出一成（至少十条）才重算一次：少见程度不会因为一两条新经历就变。"""
        n = int(self.conn.execute("SELECT (SELECT COUNT(*) FROM episodes WHERE faded=0) + "
                                  "(SELECT COUNT(*) FROM days)").fetchone()[0])
        if self._idf_cache is not None:
            n0 = self._idf_cache[0]
            if n0 <= n < n0 + max(10, n0 // 10):
                return self._idf_cache[1:]
        df: dict[str, int] = {}
        for r in self.conn.execute("SELECT text FROM episodes WHERE faded=0 UNION ALL SELECT text FROM days"):
            for g in _bigrams(r[0]):
                df[g] = df.get(g, 0) + 1
        idf = {g: math.log(1.0 + n / (1.0 + c)) for g, c in df.items()}
        default = math.log(1.0 + n) if n else 1.0
        self._idf_cache = (n, idf, default, {})
        return idf, default, self._idf_cache[3]

    def _sim(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        if self._similarity is not None:
            return [float(x) for x in self._similarity(query, texts)]
        return lexical_similarity(query, texts, *self._idf())

    def novelty(self, text: str) -> float:
        """这件事的结果和以前见过的结果有多不像：1 = 从没见过。只比结果本身，不比当时的念头。"""
        rows = [r[0] for r in self.conn.execute(
            "SELECT obs FROM episodes WHERE faded=0 AND obs != '' ORDER BY ts DESC LIMIT 500")]
        if not rows:
            return 1.0
        return max(0.0, 1.0 - max(lexical_similarity(text, rows, *self._idf())))

    def _format(self, raw: str, ts: float, now_ts: float, valence: float, intensity: float) -> str:
        mood = _mood_then(valence, intensity)
        return f"（{when_text(ts, now_ts, self.tz)}{'，' + mood if mood else ''}）{raw}"

    def _pool(self) -> list[tuple]:
        """能被想起的东西：没淡掉的事件，加上每一天的小结。"""
        rows = [("episodes", r["id"], r["text"], r["ts"], r["valence"], r["intensity"])
                for r in self.conn.execute("SELECT id, text, ts, valence, intensity FROM episodes WHERE faded=0")]
        rows += [("days", r["day"], r["text"], r["ts"], r["valence"], 0.3)
                 for r in self.conn.execute("SELECT day, text, ts, valence FROM days")]
        return rows

    def _pick(self, route: str, scored: list[tuple], now_ts: float, k: int, exclude: list[str]) -> list[Recall]:
        out: list[Recall] = []
        front = [x for x in exclude if x]
        for score, (table, id_, raw, ts, valence, intensity) in sorted(scored, key=lambda x: x[0], reverse=True):
            if len(out) >= k:
                break
            others = front + [r.raw for r in out]
            if others and max(lexical_similarity(raw, others)) > SAME:
                continue  # 和眼前的东西重复，或者和已经想起的重复
            text = raw if table in ("chapters", "knowledge") else self._format(raw, ts, now_ts, valence, intensity)
            out.append(Recall(route, table, int(id_), raw, text, ts, valence, intensity, score))
        return out

    # --- 想起 ---
    def associate(self, cues: list[str], now_ts: float, mood: float = 0.0, k: int = 3,
                  exclude: list[str] | tuple = (), mood_gain: float = 0.5) -> list[Recall]:
        """触景生情：按眼前的事和刚才的念头去联想。心情会偏向和它同色的记忆。"""
        query = " ".join(c for c in cues if c)
        pool = self._pool()
        if not query.strip() or not pool:
            return []
        scored = []
        for rel, row in zip(self._sim(query, [r[2] for r in pool]), pool):
            if rel < RELEVANT:
                continue
            _, _, _, ts, valence, intensity = row
            congruence = max(0.2, 1.0 + mood_gain * valence * mood)
            age_days = max(0.0, now_ts - ts) / 86400
            scored.append((rel * (1.0 + intensity) * congruence / (1.0 + 0.05 * age_days), row))
        return self._pick("associate", scored, now_ts, k, list(exclude))

    def by_kind(self, kinds: list[str], k: int = 2, cues: list[str] | tuple = ()) -> list[Recall]:
        """按事找：眼前或心里挂着哪类事，就取那一类的教训和认识；已经成为“我知道的事”的优先。
        没有归到哪一类的教训（比如简化整理时留下的）靠联想回来：位置有剩，就给和眼前的事最像的。"""
        kinds = [x for x in kinds if x]
        pool = [r for r in self.knowledge() if r["type"] in ("lesson", "insight")]
        rows = sorted((r for r in pool if r["kind_tag"] in kinds),
                      key=lambda r: (r["known"], r["count"], r["tick"]), reverse=True)[:k] if kinds else []
        loose = [r for r in pool if not r["kind_tag"]]
        query = " ".join(c for c in cues if c)
        if len(rows) < k and loose and query.strip():
            sims = lexical_similarity(query, [r["text"] for r in loose])
            ranked = sorted(zip(sims, loose), key=lambda x: (x[0], x[1]["known"]), reverse=True)
            rows += [r for sim, r in ranked if sim >= RELEVANT * 2][:k - len(rows)]
        return [Recall("kind", "knowledge", r["id"], r["text"],
                       ("我知道：" if r["known"] else "我好像学到过：") + r["text"]) for r in rows]

    def deliberate(self, cue: str, now_ts: float, k: int = 4) -> list[Recall]:
        """主动回想：在整个一生里找，不看远近。"""
        if not (cue or "").strip():
            return []
        pool = self._pool()
        pool += [("chapters", r["id"], f"那段日子（{r['title']}）：{r['text']}", 0.0, 0.0, 0.3) for r in self.chapters()]
        pool += [("knowledge", r["id"], r["text"], 0.0, 0.0, 0.3) for r in self.knowledge()]
        scored = [(rel * (1.0 + row[5]), row) for rel, row in zip(self._sim(cue, [r[2] for r in pool]), pool)
                  if rel >= RELEVANT * 0.6]
        return self._pick("deliberate", scored, now_ts, k, [])

    def wander(self, now_ts: float, rng) -> Recall | None:
        """走神：很久以前、感觉强烈的记忆自己浮上来。"""
        pool = [r for r in self._pool()
                if (r[0] == "episodes" and now_ts - r[3] > 86400 and r[5] >= 0.4)
                or (r[0] == "days" and now_ts - r[3] > 2 * 86400 and abs(r[4]) >= 0.3)]
        if not pool:
            return None
        weights = [(0.2 + r[5]) * min(3.0, 1.0 + (now_ts - r[3]) / (7 * 86400)) for r in pool]
        table, id_, raw, ts, valence, intensity = rng.choices(pool, weights=weights, k=1)[0]
        return Recall("wander", table, int(id_), raw, self._format(raw, ts, now_ts, valence, intensity),
                      ts, valence, intensity)

    # --- 遗忘 ---
    def fade(self, now_ts: float, after_days: float, keep_intensity: float) -> int:
        """细节会淡：够久以前、感觉不强烈的事件丢掉原文，只留在“这一天”的小结里。没有小结的日子先不丢。"""
        cur = self.conn.execute(
            "UPDATE episodes SET text='', obs='', faded=1 WHERE faded=0 AND ts < ? AND intensity < ? "
            "AND day IN (SELECT day FROM days)", (now_ts - after_days * 86400, keep_intensity))
        self.conn.commit()
        return cur.rowcount

    def soften(self, factor: float, since_ts: float) -> None:
        """夜间疗愈：近期记忆的情绪强度下降。"""
        self.conn.execute("UPDATE episodes SET intensity = intensity * ? WHERE ts >= ?", (1.0 - factor, since_ts))
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
