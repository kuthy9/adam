"""不出门的工具：日记和项目。"""

from __future__ import annotations

import json
from pathlib import Path

from . import Tool, ToolResult, ToolSpec


class DiaryTool(Tool):
    spec = ToolSpec("diary", "写日记。写下的东西不会发到外面去。", {"text": "想写下的话"})

    def run(self, args, ctx):
        text = str(args.get("text") or "").strip()
        if not text:
            return ToolResult(False, "我没写什么。")
        with open(ctx.data_dir / "diary.md", "a", encoding="utf-8") as f:
            f.write(f"## 第 {ctx.tick} 步\n\n{text[:4000]}\n\n")
        return ToolResult(True, "我写下了。")


def _load(data_dir: Path) -> dict:
    p = Path(data_dir) / "projects.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save(data_dir: Path, projects: dict) -> None:
    p = Path(data_dir) / "projects.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(projects, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def open_projects(data_dir: Path) -> list[dict]:
    return [p for p in _load(data_dir).values() if p.get("status") == "open"]


class ProjectTool(Tool):
    spec = ToolSpec("project", "开始、记录、完成或放弃一个我自己的项目。项目会一直挂在心上，直到我完成或放弃它。",
                    {"op": "start / note / done / abandon", "name": "项目名", "note": "目标或进展（可选）"},
                    ops=("start", "note", "done", "abandon"))

    def run(self, args, ctx):
        op = str(args.get("op") or "").strip()
        name = str(args.get("name") or "").strip()[:80]
        note = str(args.get("note") or "").strip()[:500]
        if not name:
            return ToolResult(False, "项目得有个名字。")
        projects = _load(ctx.data_dir)
        p = projects.get(name)
        if op == "start":
            if p and p["status"] == "open":
                return ToolResult(False, f"「{name}」已经在做了。", void=True)
            projects[name] = {"name": name, "goal": note, "notes": [], "status": "open",
                              "started_tick": ctx.tick, "updated_tick": ctx.tick}
            msg = f"我开始了一个项目：「{name}」。"
        elif op in ("note", "done", "abandon"):
            if not p or p["status"] != "open":
                return ToolResult(False, f"没有正在做的「{name}」。", void=True)
            if note:
                p["notes"] = (p["notes"] + [f"第{ctx.tick}步：{note}"])[-30:]
            p["updated_tick"] = ctx.tick
            if op == "done":
                p["status"] = "done"
                msg = f"我完成了「{name}」。"
            elif op == "abandon":
                p["status"] = "abandoned"
                msg = f"我放下了「{name}」。"
            else:
                msg = f"我记下了「{name}」的进展。"
        else:
            return ToolResult(False, "项目只能 start、note、done 或 abandon。")
        _save(ctx.data_dir, projects)
        return ToolResult(True, msg, activity=f"project:{name}")
