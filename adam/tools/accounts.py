"""账号：监护人模式。

它不能自己注册账号（硬规则二：不冒充人类，不绕过任何验证）。想要账号时，它递一份申请；
Kris 用命令行开通（grant）、拒绝（deny）或收回（revoke）。每个结果都变成它下次醒来时读到的消息，
它把这些当作世界的反应来经历。文件放在 data/accounts/，跨命共用。

一批加速的个体（adam cohort run）有自己的窗口，放在 data/cohorts/<批次名>/accounts/，挂在主窗口下面：
- 没有人值守：申请照样记下来，但不通知 Kris（太多了），也不出现在 adam requests 里；
- 不拿主窗口的消息（那是留给按真实时间活着的那条命的）；
- Kris 在主窗口收回的钥匙，在这里也算收回。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from ..filelock import locked
from . import Tool, ToolResult, ToolSpec

ANY = "*"  # 交给下一条来取消息的命：同一时间只有一条命活着，死去的命不会再来取
SENT = "申请递出去了，要等对方处理。"
NOBODY = "申请记下了。这个窗口眼下没有人，不知道什么时候会有人来看。"   # 没有人值守的窗口照实说（c3：34 张申请都在空等）


class AccountDesk:
    def __init__(self, data_root: str | Path, parent: "AccountDesk | None" = None):
        self.parent = parent   # 主窗口（只有一批个体自己的窗口才有）
        self.dir = Path(data_root) / "accounts"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = self.dir / "desk.lock"  # 生命和 Kris 的命令行会同时读写这些文件

    def _read(self, name: str, default):
        p = self.dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

    def _write(self, name: str, value) -> None:
        p = self.dir / name
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(p)

    def _tell(self, life_id: str, text: str) -> None:
        with locked(self.lock):
            msgs = self._read("messages.json", {})
            msgs.setdefault(life_id, []).append(text)
            self._write("messages.json", msgs)

    def tell(self, life_id: str, text: str) -> None:
        """给某条命留一条消息，它下次醒来时读到。"""
        self._tell(life_id, text)

    # --- 它这一侧 ---
    def request(self, life_id: str, service: str, why: str, how: str) -> str:
        with locked(self.lock):
            reqs = self._read("requests.json", [])
            rid = f"r{len(reqs) + 1:04d}"
            reqs.append({"id": rid, "life_id": life_id, "service": service, "why": why, "how": how,
                         "status": "pending", "time": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            self._write("requests.json", reqs)
        return rid

    def take_messages(self, life_id: str) -> list[str]:
        with locked(self.lock):
            msgs = self._read("messages.json", {})
            out = msgs.pop(life_id, []) + msgs.pop(ANY, [])
            if out:
                self._write("messages.json", msgs)
        return out

    def has_messages(self, life_id: str) -> bool:
        """有没有留给它的消息（只看，不取）。它在等的时候用来决定要不要马上醒。"""
        msgs = self._read("messages.json", {})
        return bool(msgs.get(life_id) or msgs.get(ANY))

    def waiting(self, life_id: str) -> int:
        """这条命递过、还没有人处理的申请有几份。"""
        return sum(1 for r in self._read("requests.json", []) if r.get("life_id") == life_id and r.get("status") == "pending")

    @property
    def staffed(self) -> bool:
        """有没有人会来处理递到这个窗口的申请。"""
        return self.parent is None

    def is_revoked(self, service: str) -> bool:
        if service in self._read("revoked.json", []):
            return True
        return self.parent is not None and self.parent.is_revoked(service)

    # --- Kris 这一侧：开通、拒绝、收回的消息都交给眼下活着的那条命（同一时间只有一条） ---
    def pending(self) -> list[dict]:
        return [r for r in self._read("requests.json", []) if r["status"] == "pending"]

    def grant(self, service: str, note: str = "") -> None:
        with locked(self.lock):
            self._write("revoked.json", [s for s in self._read("revoked.json", []) if s != service])
            reqs = self._read("requests.json", [])
            for r in reqs:
                if r["service"] == service and r["status"] == "pending":
                    r["status"] = "granted"
            self._write("requests.json", reqs)
            extra = f"说明：{note}" if note else ""
            self._tell(ANY, f"我申请的 {service}：开通了。{extra}".rstrip())

    def deny(self, request_id: str, reason: str) -> None:
        with locked(self.lock):
            reqs = self._read("requests.json", [])
            for r in reqs:
                if r["id"] == request_id and r["status"] == "pending":
                    r["status"] = "denied"
                    r["reason"] = reason
                    self._tell(ANY, f"我申请的 {r['service']} 没有开通：{reason}")
            self._write("requests.json", reqs)

    def revoke(self, service: str) -> None:
        with locked(self.lock):
            revoked = self._read("revoked.json", [])
            if service not in revoked:
                revoked.append(service)
            self._write("revoked.json", revoked)
            self._tell(ANY, f"{service} 的钥匙被收回了。")


class RequestAccountTool(Tool):
    spec = ToolSpec("request_account",
                    "向照看我的人申请一个账号或一把钥匙（例如收款、发邮件、放网站的服务）。账号要由人来开，"
                    "说清楚要什么、为什么、打算怎么用。",
                    {"service": "服务名", "why": "为什么需要", "how": "打算怎么用"}, outward=True, to_keeper=True)

    def __init__(self, desk: AccountDesk):
        self.desk = desk

    def run(self, args, ctx):
        service = str(args.get("service") or "").strip()[:60]
        if not service:
            return ToolResult(False, "我没说要哪个服务。")
        why = str(args.get("why") or "")[:500]
        how = str(args.get("how") or "")[:500]
        rid = self.desk.request(ctx.life_id, service, why, how)
        if self.desk.staffed:   # 没有人值守的窗口（一批加速的个体）：记下来就好，汇总里看得到
            ctx.notifier.send("账号申请", f"{ctx.life_id} 申请 {service}（编号 {rid}）\n为什么：{why}\n怎么用：{how}")
            return ToolResult(True, SENT)
        # 没有人值守的窗口：再多说一个事实——递过几份、都还没有人看（c5：c5-c 递了 15 次，换着说法接着问）
        return ToolResult(True, f"{NOBODY}这个窗口里我递过的 {self.desk.waiting(ctx.life_id)} 份申请都还没有人看。")
