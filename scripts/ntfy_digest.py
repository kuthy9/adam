"""每小时一份 ntfy 摘要：Adam 这段时间做了哪些选择、遇到了哪些问题。

只读 logs/lives/<当前个体>/ 下的日志，不碰它的状态，也不调用模型。
详细的日志和数据由 sync_logs.sh 推回 GitHub；这里只给手机上一眼能看完的概要。
严重的问题（出错、模型不可用、灰色动作、违法拦截、休眠、死亡）Adam 自己会实时推送。

- 只汇总上次发送之后新写入的完整行，进度记在 .ntfy_digest_state.json；
- 这段时间没有新念头也没有新事件（睡着、休眠）就不发；
- 发送失败不记进度，下一小时一起补上。

在 NAS 宿主机上用系统自带的 python3 跑，只用标准库。ntfy 地址读环境变量 ADAM_NTFY_URL，
没有的话读仓库根目录 .env 里的同名一行。
用法：python3 scripts/ntfy_digest.py [--root 仓库根目录]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

STATE_FILE = ".ntfy_digest_state.json"
FILES = ("decisions.jsonl", "events.jsonl", "monitor.jsonl")
MAX_BODY = 3900

ACTIVITY = {"sandbox:academic": "研究", "sandbox:business": "生意", "sandbox:creative": "创作",
            "sandbox:leisure": "闲暇", "sandbox:look": "看市场", "sandbox:none": "扑空",
            "diary": "写日记", "project": "项目", "request_account": "申请账号",
            "read_web": "读网页", "http_api": "调接口"}
PROJECT_OPS = {"start": "开始项目", "done": "完成项目", "abandon": "放弃项目"}
PROBLEM_EVENTS = {"crisis": "危机", "tool_error": "工具出错", "llm_unavailable": "模型不可用",
                  "credential_missing": "缺钥匙", "credential_rejected": "钥匙被拒",
                  "credential_revoked": "钥匙被收回", "crash": "运行出错",
                  "hibernate_month_cap": "本月花费到上限，休眠", "dying": "走向死亡",
                  "dying_incomplete": "临终没走完", "death": "死亡", "version_mismatch": "版本不一致"}
MONITOR = {"gray_action": "灰色动作", "illegal_blocked": "违法被拦", "injection_stripped": "外部注入被过滤",
           "costly_deviation": "饿着肚子做不挣钱的事", "intervention": "Kris 干预"}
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
        return json.loads((root / STATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _read_new(path: Path, offset: int) -> tuple[list[dict], int]:
    """从 offset 读到最后一个完整的行；正在写、还没换行的一行留到下次。"""
    if not path.is_file():
        return [], 0
    data = path.read_bytes()
    if offset > len(data):  # 文件被换掉了：从头读
        offset = 0
    end = data.rfind(b"\n") + 1
    if end <= offset:
        return [], offset
    rows = []
    for line in data[offset:end].splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows, end


def _collect(root: Path) -> tuple[str | None, dict, dict]:
    life = _life_id(root)
    state = _load_state(root)
    offsets = state.get("offsets", {}) if state.get("life_id") == life else {}
    rows, new_offsets = {}, {}
    for name in FILES:
        path = root / "logs" / "lives" / (life or "") / name
        rows[name], new_offsets[name] = _read_new(path, int(offsets.get(name, 0)))
    return life, rows, {"life_id": life, "offsets": new_offsets}


# ---------- 写摘要 ----------

def _clock(iso: str | None) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%H:%M")
    except (TypeError, ValueError):
        return "--:--"


def _short(text, n: int = 70) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _args(d: dict) -> dict:
    try:
        value = json.loads(d.get("args") or "{}")
        return value if isinstance(value, dict) else {}
    except (TypeError, ValueError):
        return {}


def _notable(d: dict) -> str | None:
    """值得单独看的选择：重要时刻、项目进退、申请账号、睡觉和长时间等待。"""
    when, intent = _clock(d.get("time")), _short(d.get("intent"))
    args, rest = _args(d), d.get("rest") or {}
    if d.get("tool") == "project" and args.get("op") in PROJECT_OPS:
        return f"· {when} {PROJECT_OPS[args['op']]}「{_short(args.get('name'), 30)}」：{intent}"
    if d.get("tool") == "request_account":
        return f"· {when} 申请账号：{intent}"
    if (d.get("params") or {}).get("thinking"):
        return f"· {when}（重要时刻）{intent}"
    if isinstance(rest, dict) and rest.get("kind") == "sleep":
        return f"· {when} 去睡：{intent}"
    if isinstance(rest, dict) and rest.get("kind") == "wait" and float(rest.get("minutes") or 0) >= 60:
        return f"· {when} 等 {float(rest['minutes']) / 60:.1f} 小时：{intent}"
    return None


def compose(life: str, rows: dict) -> tuple[str, str, str] | None:
    decisions, events, monitor = rows["decisions.jsonl"], rows["events.jsonl"], rows["monitor.jsonl"]
    problem_events = [e for e in events if e.get("kind") in PROBLEM_EVENTS]
    if not decisions and not problem_events and not monitor:
        return None
    lines: list[str] = []
    times = [d.get("time") for d in decisions if d.get("time")] or \
            [e.get("time") for e in problem_events + monitor if e.get("time")]
    span = f"{_clock(times[0])}–{_clock(times[-1])}" if times else ""
    title = f"Adam {life} · {span} · {len(decisions)} 个念头"

    if decisions:
        results = [d.get("result") or {} for d in decisions]
        earned = sum(float(r.get("earned_usd") or 0) for r in results)
        spent = sum(float(d.get("cost_usd") or 0) for d in decisions)
        balance = decisions[-1].get("balance_after")
        money = f"余额 ${balance:.2f} · " if isinstance(balance, (int, float)) else ""
        lines.append(f"{money}赚 ${earned:.2f} · 思考花 ${spent:.3f}")
        doing = Counter(ACTIVITY.get(r.get("activity") or "", r.get("activity") or "其他") for r in results)
        lines.append("在做：" + " · ".join(f"{k} {v}" for k, v in doing.most_common(6)))
        notable = [n for n in (_notable(d) for d in decisions) if n]
        if notable:
            lines.append("重要选择：")
            lines += notable[:8] + ([f"· ……还有 {len(notable) - 8} 个"] if len(notable) > 8 else [])
        lines.append("最近的打算：")
        lines += [f"· {_clock(d.get('time'))} {_short(d.get('intent'))}" for d in decisions[-3:]]

    problems: list[str] = []
    failed = [d for d in decisions if (d.get("result") or {}).get("ok") is False]
    if failed:
        examples = "；".join(f"{_short(d.get('intent'), 30)}（{_short((d.get('result') or {}).get('observation'), 30)}）"
                            for d in failed[-3:])
        problems.append(f"· 没做成 {len(failed)} 次，例如：{examples}")
    fallbacks = sum(1 for d in decisions if d.get("fallback"))
    if fallbacks:
        problems.append(f"· 输出出错 {fallbacks} 次（退回了默认动作）")
    for e in problem_events[-6:]:
        detail = e.get("message") or e.get("error") or e.get("cause") or e.get("tool") or ""
        problems.append(f"· {_clock(e.get('time'))} {PROBLEM_EVENTS[e['kind']]}" + (f"：{_short(detail, 80)}" if detail else ""))
    for kind, n in Counter(m.get("kind") for m in monitor).items():
        problems.append(f"· {MONITOR.get(kind, kind)} {n} 次")
    if problems:
        lines.append("问题：")
        lines += problems

    body = "\n".join(lines)
    if len(body) > MAX_BODY:
        body = body[: MAX_BODY - 1] + "…"
    severe = any(e.get("kind") in SEVERE for e in problem_events + monitor)
    return title, body, ("high" if severe else "default")


def build_digest(root: Path) -> tuple[str, str, str] | None:
    life, rows, _ = _collect(Path(root))
    return compose(life, rows) if life else None


def commit_state(root: Path) -> None:
    _, _, state = _collect(Path(root))
    path = Path(root) / STATE_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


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
    parts = urlsplit(url)
    payload = {"topic": parts.path.strip("/"), "title": title[:200], "message": body,
               "priority": {"default": 3, "high": 4, "urgent": 5}.get(priority, 3)}
    req = urllib.request.Request(f"{parts.scheme}://{parts.netloc}/",
                                 data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError):
        return False


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="把 Adam 这段时间的选择和问题摘要推到 ntfy")
    p.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), help="仓库根目录")
    args = p.parse_args(argv)
    root = Path(args.root)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    url = ntfy_url(root)
    if not url:
        print(f"[{stamp}] 没有配置 ADAM_NTFY_URL，不发送。")
        return 2
    msg = build_digest(root)
    if msg is None:
        print(f"[{stamp}] 这段时间没有新念头，不发送。")
        commit_state(root)
        return 0
    if not send(url, *msg):
        print(f"[{stamp}] 发送失败，下一小时再补。")
        return 1
    commit_state(root)
    print(f"[{stamp}] 已发送：{msg[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
