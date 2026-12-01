"""NAS 上的运维脚本：data/ 快照、每小时 ntfy 摘要、把日志和数据推回 GitHub。
这些脚本在 NAS 宿主机上用系统自带的 python3 跑，只用标准库。"""

import importlib.util
import json
import shutil
import sqlite3
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------- data/ 快照 ----------

def _make_data(src: Path) -> Path:
    life = src / "lives" / "L1"
    life.mkdir(parents=True)
    (src / "current").write_text("L1", encoding="utf-8")
    (life / "ledger.jsonl").write_text('{"kind": "seed", "usd": 100.0}\n', encoding="utf-8")
    (life / "wallet.json").write_text('{"balance": 100.0}', encoding="utf-8")
    (life / "wallet.lock").write_text("", encoding="utf-8")
    (life / "life.json.tmp").write_text("half", encoding="utf-8")
    db = sqlite3.connect(life / "memory.db")
    db.execute("CREATE TABLE nodes(id INTEGER PRIMARY KEY, text TEXT)")
    db.executemany("INSERT INTO nodes(text) VALUES (?)", [("第一条",), ("第二条",)])
    db.commit()
    db.close()
    return life


def test_snapshot_copies_data_but_not_locks_or_temp_files(tmp_path):
    snap = _load("snapshot_data")
    _make_data(tmp_path / "data")
    snap.snapshot(tmp_path / "data", tmp_path / "out")
    out = tmp_path / "out" / "lives" / "L1"
    assert sorted(p.name for p in out.iterdir()) == ["ledger.jsonl", "memory.db", "wallet.json"]
    assert (tmp_path / "out" / "current").read_text(encoding="utf-8") == "L1"
    rows = sqlite3.connect(out / "memory.db").execute("SELECT text FROM nodes ORDER BY id").fetchall()
    assert rows == [("第一条",), ("第二条",)]


def test_snapshot_mirrors_deletions_and_updates(tmp_path):
    snap = _load("snapshot_data")
    life = _make_data(tmp_path / "data")
    snap.snapshot(tmp_path / "data", tmp_path / "out")
    (life / "wallet.json").unlink()
    (life / "ledger.jsonl").write_text('{"kind": "seed"}\n{"kind": "spend"}\n', encoding="utf-8")
    snap.snapshot(tmp_path / "data", tmp_path / "out")
    out = tmp_path / "out" / "lives" / "L1"
    assert not (out / "wallet.json").exists()
    assert (out / "ledger.jsonl").read_text(encoding="utf-8").count("\n") == 2


# ---------- 每小时摘要 ----------

def _decision(tick, intent, *, ok=True, earned=0.0, activity="sandbox:academic", tool="sandbox",
              args=None, thinking=False, rest=None, fallback=False, balance=100.0, cost=0.001,
              time="2026-12-01T22:10:00+00:00", observation="好的。"):
    return {"tick": tick, "time": time, "kind": "decide", "thought": "……", "intent": intent, "tool": tool,
            "args": json.dumps(args or {}, ensure_ascii=False), "rest": rest, "fallback": fallback,
            "result": {"ok": ok, "observation": observation, "verdict": "ok", "earned_usd": earned,
                       "activity": activity},
            "params": {"thinking": thinking}, "cost_usd": cost, "balance_after": balance}


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _repo(tmp_path, ntfy_url="http://127.0.0.1:9/topic"):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "current").write_text("L1", encoding="utf-8")
    (tmp_path / ".env").write_text(f"ADAM_API_KEY=sk-x\nADAM_NTFY_URL={ntfy_url}\n", encoding="utf-8")
    return tmp_path / "logs" / "lives" / "L1"


def test_digest_summarizes_choices_and_problems(tmp_path):
    dg = _load("ntfy_digest")
    logs = _repo(tmp_path)
    _write_jsonl(logs / "decisions.jsonl", [
        _decision(0, "醒来先看看市场", activity="sandbox:look", thinking=True, balance=99.99),
        _decision(1, "答 f(43)=92", earned=0.20, balance=100.19),
        _decision(2, "写问候卡", ok=False, activity="sandbox:business", observation="客户不满意，没付钱。",
                  balance=100.18),
        _decision(3, "开始一个咖啡文案项目", tool="project", activity="project",
                  args={"op": "start", "name": "咖啡文案"}, balance=100.17),
        _decision(4, "困了，去睡", rest={"kind": "sleep", "hours": 6}, fallback=True, balance=100.16),
    ])
    _write_jsonl(logs / "events.jsonl", [
        {"tick": 2, "time": "2026-12-01T22:12:00+00:00", "kind": "crisis", "message": "生意的回报减半。"},
        {"tick": 3, "time": "2026-12-01T22:13:00+00:00", "kind": "self_narrative", "text": "我是第一代。"},
    ])
    msg = dg.build_digest(tmp_path)
    assert msg is not None
    title, body, priority = msg
    assert "5 个念头" in title
    assert "赚 $0.20" in body
    assert "研究 2" in body and "看市场 1" in body
    assert "醒来先看看市场" in body          # 开思考模式的重要时刻
    assert "咖啡文案" in body               # 开始项目
    assert "去睡" in body                   # 睡觉的决定
    assert "写问候卡" in body and "客户不满意" in body   # 没做成的事
    assert "生意的回报减半" in body          # 危机
    assert "我是第一代" not in body          # 自我叙事不算问题
    assert "输出出错 1 次" in body
    assert len(body) <= 3900


def test_digest_only_covers_new_lines_and_skips_quiet_hours(tmp_path):
    dg = _load("ntfy_digest")
    logs = _repo(tmp_path)
    _write_jsonl(logs / "decisions.jsonl", [_decision(0, "第一件事")])
    assert "第一件事" in dg.build_digest(tmp_path)[1]
    dg.commit_state(tmp_path)
    assert dg.build_digest(tmp_path) is None          # 这一小时没有新念头：不发
    with open(logs / "decisions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(_decision(1, "第二件事"), ensure_ascii=False) + "\n")
        f.write('{"tick": 2, "intent": "写了一半')    # 正在写、还没换行的一行不算
    title, body, _ = dg.build_digest(tmp_path)
    assert "第二件事" in body and "第一件事" not in body and "1 个念头" in title


def test_digest_restarts_for_a_new_life(tmp_path):
    dg = _load("ntfy_digest")
    logs = _repo(tmp_path)
    _write_jsonl(logs / "decisions.jsonl", [_decision(0, "上一条命的事")])
    dg.build_digest(tmp_path)
    dg.commit_state(tmp_path)
    (tmp_path / "data" / "current").write_text("L2", encoding="utf-8")
    _write_jsonl(tmp_path / "logs" / "lives" / "L2" / "decisions.jsonl", [_decision(0, "新的一条命")])
    title, body, _ = dg.build_digest(tmp_path)
    assert "L2" in title and "新的一条命" in body


class _Capture(BaseHTTPRequestHandler):
    got: list = []

    def do_POST(self):
        _Capture.got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.end_headers()

    def log_message(self, *a):
        pass


def test_main_sends_to_ntfy_topic_from_env_file_and_advances_state(tmp_path):
    dg = _load("ntfy_digest")
    _Capture.got = []
    server = HTTPServer(("127.0.0.1", 0), _Capture)
    threading.Thread(target=server.handle_request, daemon=True).start()
    logs = _repo(tmp_path, ntfy_url=f"http://127.0.0.1:{server.server_port}/my-secret-topic")
    _write_jsonl(logs / "decisions.jsonl", [_decision(0, "第一件事")])
    assert dg.main(["--root", str(tmp_path)]) == 0
    server.server_close()
    assert _Capture.got and _Capture.got[0]["topic"] == "my-secret-topic"
    assert "第一件事" in _Capture.got[0]["message"]
    assert dg.build_digest(tmp_path) is None          # 发成功后才记进度


def test_main_keeps_state_when_sending_fails(tmp_path):
    dg = _load("ntfy_digest")
    logs = _repo(tmp_path, ntfy_url="http://127.0.0.1:9/topic")   # 没人监听
    _write_jsonl(logs / "decisions.jsonl", [_decision(0, "第一件事")])
    assert dg.main(["--root", str(tmp_path)]) == 1
    assert "第一件事" in dg.build_digest(tmp_path)[1]   # 下一小时重试


# ---------- 推回 GitHub ----------

def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.mark.skipif(shutil.which("git") is None or shutil.which("bash") is None, reason="需要 git 和 bash")
def test_sync_pushes_logs_and_data_snapshot(tmp_path):
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.test")
    _git(repo, "config", "user.name", "t")
    shutil.copytree(ROOT / "scripts", repo / "scripts")
    shutil.copy(ROOT / ".gitignore", repo / ".gitignore")
    (repo / "logs").mkdir()
    (repo / "logs" / "README.md").write_text("日志\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "-u", "origin", "main")

    _make_data(repo / "data")
    _write_jsonl(repo / "logs" / "lives" / "L1" / "decisions.jsonl", [_decision(0, "第一件事")])
    (repo / ".env").write_text("ADAM_API_KEY=sk-x\n", encoding="utf-8")
    run = subprocess.run(["bash", "scripts/sync_logs.sh"], cwd=repo, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr

    pushed = set(_git(remote, "ls-tree", "-r", "--name-only", "main").split())
    assert "logs/lives/L1/decisions.jsonl" in pushed
    assert {"snapshots/data/current", "snapshots/data/lives/L1/ledger.jsonl",
            "snapshots/data/lives/L1/memory.db", "snapshots/data/lives/L1/wallet.json"} <= pushed
    assert not any(p.startswith("data/") or p.endswith(".lock") or p.endswith(".tmp") for p in pushed)
    assert ".env" not in pushed

    run = subprocess.run(["bash", "scripts/sync_logs.sh"], cwd=repo, capture_output=True, text=True)
    assert run.returncode == 0 and "没有新" in run.stdout   # 没变化就不提交
