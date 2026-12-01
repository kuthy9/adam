"""融合第二层的准备：每次睡眠后，把提炼过的经历存成以后能直接拿来训练的格式。

v2 不训练任何模型，只攒数据。等一条命结束，再用它的数据做离线对照实验。
- 只存睡眠里提炼过的东西：经历（第 2 层）、升进自述的教训（第 3 层）、它自己写的自述。原始日志不进。
- 外部内容照样先过 sanitize_external。
- 文件：data/training/<life_id>/sleep-<tick>.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

from . import PROMPT_VERSION, __version__
from .memory import sanitize_external


def _clean(text) -> str:
    return sanitize_external(str(text or ""))[0].strip()


def write_sleep_samples(root: str | Path, life_id: str, tick: int, report, self_texts: list[str]) -> Path | None:
    base = {"life_id": life_id, "tick": tick, "version": __version__, "prompt_version": PROMPT_VERSION}
    rows = []
    for p in getattr(report, "propositions", None) or []:
        rows.append({**base, "kind": "experience", "situation": _clean(p.get("situation")),
                     "action": _clean(p.get("action")), "result": _clean(p.get("result")), "lesson": "",
                     "text": _clean(p.get("text"))})
    for lesson in getattr(report, "lessons_promoted", None) or []:
        rows.append({**base, "kind": "lesson", "situation": "", "action": "", "result": "",
                     "lesson": _clean(lesson), "text": _clean(lesson)})
    for t in self_texts or []:
        rows.append({**base, "kind": "self", "situation": "", "action": "", "result": "", "lesson": "",
                     "text": _clean(t)})
    rows = [r for r in rows if r["text"] or r["lesson"]]
    if not rows:
        return None
    path = Path(root) / life_id / f"sleep-{tick:06d}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path
