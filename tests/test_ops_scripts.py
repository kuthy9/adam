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


def test_snapshot_skips_files_too_big_for_github_but_keeps_the_old_copy(tmp_path):
    # GitHub 拒收 100MB 以上的文件；提交一次之后每次推送都会失败
    snap = _load("snapshot_data")
    life = _make_data(tmp_path / "data")
    snap.snapshot(tmp_path / "data", tmp_path / "out")
    snap.MAX_FILE_BYTES = 40
    (life / "ledger.jsonl").write_text("x" * 100, encoding="utf-8")
    warnings = snap.snapshot(tmp_path / "data", tmp_path / "out")
    assert any("ledger.jsonl" in w for w in warnings)
    assert (tmp_path / "out" / "lives" / "L1" / "ledger.jsonl").read_text(encoding="utf-8").startswith('{"kind"')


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


def _mark_read(dg, root):
    dg.save_state(root, dg.collect(root)[2])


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
        _decision(3, "开始一个咖啡文案项目", tool="project", activity="project:咖啡文案",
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
    assert "研究 2" in body and "看市场 1" in body and "项目 1" in body and "project:" not in body
    assert "醒来先看看市场" in body          # 开思考模式的重要时刻
    assert "咖啡文案" in body               # 开始项目
    assert "去睡" in body                   # 睡觉的决定
    assert "写问候卡" in body and "客户不满意" in body   # 没做成的事
    assert "生意的回报减半" in body          # 危机
    assert "我是第一代" not in body          # 自我叙事不算问题
    assert "想动没动成 1 次" in body and "输出出错" not in body
    assert len(body.encode("utf-8")) <= dg.MAX_BODY_BYTES
    assert body.index("问题") < body.index("在做")     # 问题放最前面，太长时先截掉次要的


def test_digest_does_not_call_lying_awake_going_to_sleep(tmp_path):
    """0.3.6：不困睡不着。躺下没睡着的那一刻（事件 sleepless）不报成“去睡”——照看它的人会以为它一天睡了十次。"""
    dg = _load("ntfy_digest")
    logs = _repo(tmp_path)
    _write_jsonl(logs / "decisions.jsonl", [
        _decision(0, "躺一会儿", rest={"kind": "sleep", "minutes": 0}),
        _decision(1, "困了，这回真睡", rest={"kind": "sleep", "minutes": 0}),
    ])
    _write_jsonl(logs / "events.jsonl", [
        {"tick": 0, "time": "2026-12-01T22:10:00+00:00", "kind": "sleepless", "sleepiness": 0.12},
        {"tick": 1, "time": "2026-12-01T22:11:00+00:00", "kind": "sleep", "hours": 7.5},
    ])
    _, body, _ = dg.build_digest(tmp_path)
    assert "躺下没睡着：躺一会儿" in body and "去睡：困了，这回真睡" in body and "去睡：躺一会儿" not in body


def test_digest_reports_thoughts_cut_off_by_the_length_limit(tmp_path):
    dg = _load("ntfy_digest")
    logs = _repo(tmp_path)
    rows = [_decision(i, f"第 {i} 件事") for i in range(3)]
    rows[1]["truncated"] = rows[2]["truncated"] = True
    _write_jsonl(logs / "decisions.jsonl", rows)
    body = dg.build_digest(tmp_path)[1]
    assert "被长度上限截断 2 次" in body and body.index("截断") < body.index("在做")


def test_digest_only_covers_new_lines_and_skips_quiet_hours(tmp_path):
    dg = _load("ntfy_digest")
    logs = _repo(tmp_path)
    _write_jsonl(logs / "decisions.jsonl", [_decision(0, "第一件事")])
    assert "第一件事" in dg.build_digest(tmp_path)[1]
    _mark_read(dg, tmp_path)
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
    _mark_read(dg, tmp_path)
    (tmp_path / "data" / "current").write_text("L2", encoding="utf-8")
    _write_jsonl(tmp_path / "logs" / "lives" / "L2" / "decisions.jsonl", [_decision(0, "新的一条命")])
    title, body, _ = dg.build_digest(tmp_path)
    assert "L2" in title and "新的一条命" in body


def test_lines_written_while_sending_are_not_lost(tmp_path, monkeypatch):
    # 发送要好几秒，这期间写进来的行必须留到下一份摘要，不能被标成已读
    dg = _load("ntfy_digest")
    logs = _repo(tmp_path)
    _write_jsonl(logs / "decisions.jsonl", [_decision(0, "第一件事")])

    def slow_send(url, title, body, priority="default", timeout=10.0):
        _write_jsonl(logs / "events.jsonl", [{"tick": 1, "time": "2026-12-01T22:11:00+00:00",
                                              "kind": "crash", "error": "发送时出的错"}])
        return True

    monkeypatch.setattr(dg, "send", slow_send)
    assert dg.main(["--root", str(tmp_path)]) == 0
    msg = dg.build_digest(tmp_path)
    assert msg is not None and "发送时出的错" in msg[1]


def test_busy_hour_stays_under_ntfy_byte_limit(tmp_path):
    # ntfy 按字节限制正文（4096），中文一个字 3 字节
    dg = _load("ntfy_digest")
    logs = _repo(tmp_path)
    long_intent = "认真想一个既有温度又不夸张的名字，" * 10
    _write_jsonl(logs / "decisions.jsonl",
                 [_decision(i, long_intent, ok=False, thinking=True, observation="这件事已经不在了。" * 5)
                  for i in range(200)])
    _write_jsonl(logs / "events.jsonl",
                 [{"tick": i, "time": "2026-12-01T22:11:00+00:00", "kind": "tool_error", "tool": "read_web",
                   "error": "超时" * 40} for i in range(50)])
    _, body, _ = dg.build_digest(tmp_path)
    assert len(body.encode("utf-8")) <= dg.MAX_BODY_BYTES
    assert body.startswith("问题")


def test_project_choice_survives_truncated_args(tmp_path):
    # Adam 把 args 截到 500 字，长 note 会让 JSON 不完整
    dg = _load("ntfy_digest")
    logs = _repo(tmp_path)
    row = _decision(0, "开个项目", tool="project", activity="project:咖啡文案")
    row["args"] = '{"op": "start", "name": "咖啡文案", "note": "' + "很长的目标" * 120
    _write_jsonl(logs / "decisions.jsonl", [row])
    assert "开始项目「咖啡文案」" in dg.build_digest(tmp_path)[1]


def test_credential_problem_names_the_service(tmp_path):
    dg = _load("ntfy_digest")
    logs = _repo(tmp_path)
    _write_jsonl(logs / "events.jsonl", [{"tick": 0, "time": "2026-12-01T22:11:00+00:00",
                                          "kind": "credential_rejected", "service": "stripe", "status": 401}])
    body = dg.build_digest(tmp_path)[1]
    assert "钥匙被拒" in body and "stripe" in body


def test_odd_lines_do_not_break_the_digest(tmp_path):
    dg = _load("ntfy_digest")
    logs = _repo(tmp_path)
    odd = _decision(1, "奇怪的一行", rest={"kind": "wait", "minutes": "很久"})
    odd["result"] = "不是字典"
    odd["balance_after"] = None
    logs.mkdir(parents=True)
    with open(logs / "decisions.jsonl", "w", encoding="utf-8") as f:
        f.write("null\n[1, 2]\n" + json.dumps(odd, ensure_ascii=False) + "\n"
                + json.dumps(_decision(2, "正常的一行"), ensure_ascii=False) + "\n")
    _write_jsonl(logs / "monitor.jsonl", [{"tick": 2, "time": "2026-12-01T22:11:00+00:00"}])
    title, body, _ = dg.build_digest(tmp_path)
    assert "正常的一行" in body and "2 个念头" in title and "None" not in body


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


needs_git = pytest.mark.skipif(shutil.which("git") is None or shutil.which("bash") is None,
                               reason="需要 git 和 bash")


def _sync_setup(tmp_path):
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
    return repo, remote


def _sync(repo):
    return subprocess.run(["bash", "scripts/sync_logs.sh"], cwd=repo, capture_output=True, text=True)


def _pushed(remote):
    return set(_git(remote, "ls-tree", "-r", "--name-only", "main").split())


@needs_git
def test_sync_pushes_logs_and_data_snapshot(tmp_path):
    repo, remote = _sync_setup(tmp_path)
    run = _sync(repo)
    assert run.returncode == 0, run.stdout + run.stderr
    pushed = _pushed(remote)
    assert "logs/lives/L1/decisions.jsonl" in pushed
    assert {"snapshots/data/current", "snapshots/data/lives/L1/ledger.jsonl",
            "snapshots/data/lives/L1/memory.db", "snapshots/data/lives/L1/wallet.json"} <= pushed
    assert not any(p.startswith("data/") or p.endswith(".lock") or p.endswith(".tmp") for p in pushed)
    assert ".env" not in pushed
    run = _sync(repo)
    assert run.returncode == 0 and "没有新" in run.stdout   # 没变化就不提交


@needs_git
def test_sync_survives_log_written_during_pull_after_upstream_moved(tmp_path):
    # 容器每 30 秒往日志里写；GitHub 上又有别处推来的提交时，pull 不能因为日志正在被写而失败
    repo, remote = _sync_setup(tmp_path)
    assert _sync(repo).returncode == 0
    other = tmp_path / "other"
    _git(tmp_path, "clone", "-q", str(remote), str(other))
    _git(other, "config", "user.email", "o@example.test")
    _git(other, "config", "user.name", "o")
    (other / "README.md").write_text("在 Mac 上改的\n", encoding="utf-8")
    _git(other, "add", ".")
    _git(other, "commit", "-q", "-m", "mac")
    _git(other, "push", "-q")
    log = repo / "logs" / "lives" / "L1" / "decisions.jsonl"
    hook = repo / ".git" / "hooks" / "post-commit"   # 提交之后、pull 之前，Adam 又写了一行
    hook.write_text(f"#!/bin/sh\necho '{{\"tick\": 9}}' >> '{log}'\n", encoding="utf-8")
    hook.chmod(0o755)
    _write_jsonl(log, [_decision(1, "第二件事")])
    run = _sync(repo)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "README.md" in _pushed(remote)
    assert "第二件事" in _git(remote, "show", "main:logs/lives/L1/decisions.jsonl")
    assert log.read_text(encoding="utf-8").rstrip().endswith('{"tick": 9}')   # 正在写的那行还在


@needs_git
def test_sync_pushes_a_commit_left_behind_by_a_failed_run(tmp_path):
    repo, remote = _sync_setup(tmp_path)
    assert _sync(repo).returncode == 0
    _write_jsonl(repo / "logs" / "lives" / "L1" / "decisions.jsonl", [_decision(1, "上次没推上去")])
    _git(repo, "add", "logs")
    _git(repo, "commit", "-q", "-m", "上次提交了但推送失败")
    run = _sync(repo)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "上次没推上去" in _git(remote, "show", "main:logs/lives/L1/decisions.jsonl")


@needs_git
def test_sync_still_pushes_logs_when_snapshot_fails(tmp_path):
    repo, remote = _sync_setup(tmp_path)
    (repo / "scripts" / "snapshot_data.py").write_text("import sys\nsys.exit(3)\n", encoding="utf-8")
    run = _sync(repo)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "logs/lives/L1/decisions.jsonl" in _pushed(remote)
    assert "快照" in run.stderr


def test_digest_counts_only_moves_that_did_not_happen(tmp_path):
    """0.3.2 起的日志：动了的（哪怕后面多写了一行）、一片空白的，都不算“想动没动成”。"""
    dg = _load("ntfy_digest")
    logs = _repo(tmp_path)
    moved = dict(_decision(0, "去做：看市场"), act="do", missed="身体一刻只动一下", missed_line="→ diary：记一笔。")
    blank = dict(_decision(1, "", tool=None), act=None, missed="", missed_line="", fallback=True, result=None)
    missed = dict(_decision(2, "→ sandbox look", tool=None), act=None, fallback=True, result=None, thought="",
                  missed="那一行我没写成身体认得的样子", missed_line="→ sandbox look")
    _write_jsonl(logs / "decisions.jsonl", [moved, blank, missed])
    _, body, _ = dg.build_digest(tmp_path)
    assert "想动没动成 1 次" in body
    assert "→ sandbox look" in body          # “最近的打算”里看得到它写的那一行，不是一片空白
