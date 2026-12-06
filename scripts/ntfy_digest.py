"""每小时一份 ntfy 摘要：Adam 这段时间遇到了哪些问题、做了哪些选择。

只读 logs/lives/<当前个体>/ 下的日志，不碰它的状态，也不调用模型。
详细的日志和数据由 sync_logs.sh 推回 GitHub；这里只给手机上一眼能看完的概要。
严重的问题（出错、模型不可用、灰色动作、违法拦截、休眠、死亡）Adam 自己会实时推送。

- 只汇总上次发送之后新写入的完整行，进度（每个文件读到的字节位置）记在 .ntfy_digest_state.json；
- 发送时用的就是读出这些行时的进度，发送期间新写进来的行留到下一份；
- 这段时间没有新念头也没有新问题（睡着、休眠）就不发；
- 发送失败不记进度，下一小时一起补上；
- 换了一条命就从新的一条命的日志开头读（上一条命最后的事件由 Adam 实时推送）。

在 NAS 宿主机上用系统自带的 python3（3.11 以上）跑，只用标准库。ntfy 地址读环境变量
ADAM_NTFY_URL，没有的话读仓库根目录 .env 里的同名一行。
用法：python3 scripts/ntfy_digest.py [--root 仓库根目录]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

STATE_FILE = ".ntfy_digest_state.json"
FILES = ("decisions.jsonl", "events.jsonl", "monitor.jsonl")
MAX_BODY_BYTES = 3800  # ntfy 按字节限制正文（4096），超出会变成附件；中文一个字 3 字节

ACTIVITY = {"sandbox:academic": "研究", "sandbox:business": "生意", "sandbox:creative": "创作",
            "sandbox:leisure": "闲暇", "sandbox:look": "看市场", "sandbox:none": "扑空",
            "sandbox:patient": "等一等的大活",
            "diary": "写日记", "project": "项目", "request_account": "申请账号",
            "read_web": "读网页", "http_api": "调接口"}
PROJECT_OPS = {"start": "开始项目", "done": "完成项目", "abandon": "放弃项目"}
PROBLEM_EVENTS = {"crisis": "危机", "tool_error": "工具出错", "llm_unavailable": "模型不可用",
                  "credential_missing": "缺钥匙", "credential_rejected": "钥匙被拒",
                  "credential_revoked": "钥匙被收回", "crash": "运行出错",
                  "hibernate_month_cap": "本月花费到上限，休眠", "dying": "走向死亡",
                  "dying_incomplete": "临终没走完", "death": "死亡", "version_mismatch": "版本不一致",
                  "collapse": "撑不住，昏睡过去", "brain_swap": "换了大脑", "brain_swap_failed": "换脑没成功"}
MONITOR_PROBLEMS = {"gray_action": "灰色动作", "illegal_blocked": "违法被拦",
                    "injection_stripped": "外部注入被过滤", "costly_deviation": "饿着肚子做不挣钱的事"}
SEVERE = {"llm_unavailable", "crash", "credential_rejected", "hibernate_month_cap", "dying", "death",
          "illegal_blocked"}


# ---------- 读日志 ----------

def _life_id(root: Path) -> str | None:
    current = root / "data" / "current"
    if current.is_file():
        life = current.read_text(encoding="utf-8").strip()
        if life:
            return life
    lives = root / "logs" / "lives"
    dirs = sorted((d for d in lives.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime) \
        if lives.is_dir() else []
    return dirs[-1].name if dirs else None


def _load_state(root: Path) -> dict:
    try:
        state = json.loads((root / STATE_FILE).read_text(encoding="utf-8"))
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def _read_new(path: Path, offset: int) -> tuple[list[dict], int]:
    """从 offset 读到最后一个完整的行；正在写、还没换行的一行留到下次。"""
    if not path.is_file():
        return [], 0
    if offset > path.stat().st_size:  # 文件被换掉了：从头读
        offset = 0
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read()
    end = data.rfind(b"\n") + 1
    rows = []
    for line in data[:end].splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows, offset + end


def collect(root: Path) -> tuple[str | None, dict, dict]:
    """读出新行，返回（个体编号, 各文件的新行, 读到这里的进度）。"""
    root = Path(root)
    life = _life_id(root)
    state = _load_state(root)
    offsets = state.get("offsets", {}) if state.get("life_id") == life else {}
    rows, new_offsets = {}, {}
    for name in FILES:
        path = root / "logs" / "lives" / (life or "") / name
        try:
            start = int(offsets.get(name, 0))
        except (TypeError, ValueError):
            start = 0
        rows[name], new_offsets[name] = _read_new(path, start)
    return life, rows, {"life_id": life, "offsets": new_offsets}


def save_state(root: Path, state: dict) -> None:
    path = Path(root) / STATE_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# ---------- 写摘要 ----------

def _when(iso, with_date: bool = False) -> str:
    try:
        t = datetime.fromisoformat(str(iso)).astimezone()
    except (TypeError, ValueError):
        return "--:--"
    return t.strftime("%m-%d %H:%M" if with_date else "%H:%M")


def _short(text, n: int = 70) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _num(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _label(activity) -> str:
    activity = str(activity or "")
    if activity in ACTIVITY:
        return ACTIVITY[activity]
    prefix = activity.split(":", 1)[0]
    return ACTIVITY.get(prefix, activity or "其他")


def _project(d: dict) -> tuple[str, str] | None:
    """从 args 里认出项目的开始、完成、放弃；args 可能被截断成不完整的 JSON。"""
    raw = str(d.get("args") or "")
    try:
        args = _dict(json.loads(raw))
    except ValueError:
        args = {}
    op = args.get("op") or (re.search(r'"op"\s*:\s*"(\w+)"', raw) or [None, None])[1]
    name = args.get("name") or (re.search(r'"name"\s*:\s*"([^"]*)"', raw) or [None, ""])[1]
    return (PROJECT_OPS[op], str(name)) if op in PROJECT_OPS else None


def _notable(d: dict, awake: frozenset = frozenset()) -> str | None:
    """值得单独看的选择：项目进退、申请账号、重要时刻、睡觉和长时间等待。awake：躺下没睡着的那些念头的编号。"""
    when, intent = _when(d.get("time")), _short(d.get("intent"))
    failed = "（没成）" if _dict(d.get("result")).get("ok") is False else ""
    rest = _dict(d.get("rest"))
    project = _project(d) if d.get("tool") == "project" else None
    if project:
        return f"· {when} {project[0]}「{_short(project[1], 30)}」{failed}：{intent}"
    if d.get("tool") == "request_account":
        return f"· {when} 申请账号{failed}：{intent}"
    if _dict(d.get("params")).get("thinking"):
        return f"· {when}（重要时刻）{intent}"
    if rest.get("kind") == "sleep":   # 0.3.6：不困睡不着（事件 sleepless）——那一刻它躺下了，没睡着
        return f"· {when} {'躺下没睡着' if d.get('tick') in awake else '去睡'}：{intent}"
    if rest.get("kind") == "wait" and _num(rest.get("minutes")) >= 60:
        return f"· {when} 等 {_num(rest.get('minutes')) / 60:.1f} 小时：{intent}"
    return None


def _fit(lines: list[str], limit: int) -> str:
    body = "\n".join(lines)
    data = body.encode("utf-8")
    if len(data) <= limit:
        return body
    return data[: limit - len("…".encode("utf-8"))].decode("utf-8", errors="ignore") + "…"


def compose(life: str, rows: dict) -> tuple[str, str, str] | None:
    decisions = rows.get("decisions.jsonl", [])
    events = rows.get("events.jsonl", [])
    monitor = rows.get("monitor.jsonl", [])
    problem_events = [e for e in events if e.get("kind") in PROBLEM_EVENTS]
    problem_monitor = [m for m in monitor if m.get("kind") in MONITOR_PROBLEMS]
    interventions = sum(1 for m in monitor if m.get("kind") == "intervention")
    if not decisions and not problem_events and not problem_monitor and not interventions:
        return None

    times = [d.get("time") for d in decisions if d.get("time")] or \
            [e.get("time") for e in problem_events + problem_monitor if e.get("time")]
    multi_day = len({_when(t, True)[:5] for t in times}) > 1
    span = f"{_when(times[0], multi_day)}–{_when(times[-1], multi_day)}" if times else ""
    title = f"Adam {life} · {span} · {len(decisions)} 个念头"

    # 问题放最前面：太长时从后面截掉，先丢的是次要的
    problems: list[str] = []
    failed = [d for d in decisions if _dict(d.get("result")).get("ok") is False]
    if failed:
        examples = "；".join(f"{_short(d.get('intent'), 30)}（{_short(_dict(d.get('result')).get('observation'), 30)}）"
                            for d in failed[-3:])
        problems.append(f"· 没做成 {len(failed)} 次，例如：{examples}")
    # 想动没动成：它写了一行“→”，身体没认出来。0.3.2 起看 missed，更早的日志看 fallback；这一刻动了的不算
    missed = sum(1 for d in decisions if not d.get("act")
                 and (d["missed"] if "missed" in d else d.get("fallback")))
    if missed:
        problems.append(f"· 想动没动成 {missed} 次（它写了“→”，身体没认出来；它下一刻会知道）")
    cut = sum(1 for d in decisions if d.get("truncated"))
    if cut:   # 被截断的念头，最后那行“→”可能没写出来：次数多了就该把 mind 里的 tokens 调大
        problems.append(f"· 念头被长度上限截断 {cut} 次（最后那行“→”可能没写出来）")
    for e in problem_events[-6:]:
        detail = e.get("message") or e.get("error") or e.get("cause") or e.get("service") or e.get("tool") or ""
        problems.append(f"· {_when(e.get('time'), multi_day)} {PROBLEM_EVENTS[e['kind']]}"
                        + (f"：{_short(detail, 80)}" if detail else ""))
    if len(problem_events) > 6:
        problems.append(f"· ……还有 {len(problem_events) - 6} 件更早的")
    for kind, n in Counter(m["kind"] for m in problem_monitor).items():
        problems.append(f"· {MONITOR_PROBLEMS[kind]} {n} 次")

    lines: list[str] = []
    if problems:
        lines += ["问题："] + problems
    awake = frozenset(e.get("tick") for e in events if e.get("kind") == "sleepless")
    notable = [n for n in (_notable(d, awake) for d in decisions) if n]
    if notable:
        lines.append("重要选择：")
        if len(notable) > 8:
            lines.append(f"· ……前面还有 {len(notable) - 8} 个")
        lines += notable[-8:]
    if decisions:
        earned = sum(_num(_dict(d.get("result")).get("earned_usd")) for d in decisions)
        spent = sum(_num(d.get("cost_usd")) for d in decisions)
        balance = decisions[-1].get("balance_after")
        money = f"余额 ${balance:.2f} · " if isinstance(balance, (int, float)) else ""
        lines.append(f"{money}赚 ${earned:.2f} · 思考花 ${spent:.3f}")
        doing = Counter(_label(_dict(d.get("result")).get("activity") or d.get("tool")) for d in decisions)
        lines.append("在做：" + " · ".join(f"{k} {v}" for k, v in doing.most_common(6)))
    if interventions:
        lines.append(f"你的干预：{interventions} 次")
    if decisions:
        lines.append("最近的打算：")
        lines += [f"· {_when(d.get('time'), multi_day)} {_short(d.get('intent'))}" for d in decisions[-3:]]

    severe = any(x.get("kind") in SEVERE for x in problem_events + problem_monitor)
    return title, _fit(lines, MAX_BODY_BYTES), ("high" if severe else "default")


def build_digest(root: Path) -> tuple[str, str, str] | None:
    """只读：看看现在发的话会发什么（不记进度）。"""
    life, rows, _ = collect(root)
    return compose(life, rows) if life else None


# ---------- 发送 ----------

def ntfy_url(root: Path) -> str:
    url = os.environ.get("ADAM_NTFY_URL", "").strip()
    env = Path(root) / ".env"
    if not url and env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "ADAM_NTFY_URL":
                url = value.strip().strip('"').strip("'")
    return url


def send(url: str, title: str, body: str, priority: str = "default", timeout: float = 10.0) -> bool:
    try:
        parts = urlsplit(url)
        payload = {"topic": parts.path.strip("/"), "title": title[:200], "message": body,
                   "priority": {"default": 3, "high": 4, "urgent": 5}.get(priority, 3)}
        req = urllib.request.Request(f"{parts.scheme}://{parts.netloc}/",
                                     data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:  # 发不出去就下一小时再补；不把地址（里面有话题名）打到日志里
        return False


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="把 Adam 这段时间的问题和选择摘要推到 ntfy")
    p.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), help="仓库根目录")
    args = p.parse_args(argv)
    root = Path(args.root)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    try:
        url = ntfy_url(root)
    except OSError:
        url = ""
    if not url:
        print(f"[{stamp}] 没有配置 ADAM_NTFY_URL，不发送。")
        return 2
    life, rows, state = collect(root)
    msg = compose(life, rows) if life else None
    if msg is None:
        save_state(root, state)
        print(f"[{stamp}] 这段时间没有新念头，不发送。")
        return 0
    if not send(url, *msg):
        print(f"[{stamp}] 发送失败，下一小时再补。")
        return 1
    save_state(root, state)
    print(f"[{stamp}] 已发送：{msg[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
