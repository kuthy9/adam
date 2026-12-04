"""日志：每一行都带回合数、生命编号、框架版本和提示词版本。

- decisions.jsonl：每个决定（当时的状态、调出的记忆、内心对话、选择、理由、预测、结果、代价）
- events.jsonl：出生、睡眠、危机、作品卖出、休眠、死亡等
- monitor.jsonl：给 Kris 看的监控标记（违法拦截、灰色行动、注入被过滤、饿着肚子去做不挣钱的事）
- state.jsonl：每 10 回合一次的状态快照
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from . import PROMPT_VERSION, __version__


class EventLog:
    def __init__(self, directory: str | Path, life_id: str):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.life_id = life_id

    def _write(self, name: str, tick: int, payload: dict) -> None:
        line = {"tick": tick, "life_id": self.life_id, "version": __version__,
                "prompt_version": PROMPT_VERSION, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                **payload}
        with open(self.dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    def decision(self, tick: int, payload: dict) -> None:
        self._write("decisions.jsonl", tick, payload)

    def event(self, tick: int, kind: str, payload: dict | None = None) -> None:
        self._write("events.jsonl", tick, {"kind": kind, **(payload or {})})

    def monitor(self, tick: int, kind: str, payload: dict | None = None) -> None:
        self._write("monitor.jsonl", tick, {"kind": kind, **(payload or {})})

    def state(self, tick: int, payload: dict) -> None:
        self._write("state.jsonl", tick, payload)

    def read(self, name: str) -> list[dict]:
        path = self.dir / name
        if not path.exists():
            return []
        out = []
        # 别的进程可能正写到一半（甚至断在一个字中间）：读不成的那一行跳过，不让整个文件读不出来
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out
