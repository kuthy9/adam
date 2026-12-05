"""通用 HTTP 接口：Kris 开好账号、给了权限最小的钥匙之后，它就能调用那个服务的接口。

- 服务在 config.yaml 的 tools.services 里登记：地址、密钥的环境变量名、怎么带钥匙、一句说明。
- 密钥只放 .env；只会发往登记的那个地址（路径必须以 / 开头，写成完整网址的一律拒绝）。
- 不是 GET 的请求都算对外动作，要过守卫。
- 钥匙被 Kris 收回、或对方不认这把钥匙（401/403），它会把这当作世界的反应来经历。
"""

from __future__ import annotations

import json
import os

import httpx

from . import Tool, ToolResult, ToolSpec
from .web import USER_AGENT, truncate

__all__ = ["HttpApiTool", "USER_AGENT"]


class HttpApiTool(Tool):
    def __init__(self, cfg, desk, transport: httpx.BaseTransport | None = None, env=None):
        self.cfg = cfg
        self.desk = desk
        self._transport = transport
        self.env = os.environ if env is None else env

    def _key(self, svc: dict) -> str:
        return str(self.env.get(svc.get("key_env", ""), "")).strip()

    def _usable(self) -> dict:
        return {name: svc for name, svc in self.cfg.services.items()
                if self._key(svc) and not self.desk.is_revoked(name)}

    def _status(self, name: str, svc: dict) -> str:
        if self.desk.is_revoked(name):
            return "钥匙被收回了"
        return "能用" if self._key(svc) else "还没有钥匙"

    @property
    def spec(self) -> ToolSpec:
        lines = "\n".join(f"  - {name}（{self._status(name, svc)}）：{svc.get('note', '')}（{svc.get('base_url', '')}）"
                          for name, svc in self.cfg.services.items() if isinstance(svc, dict))
        return ToolSpec("http_api", f"调用我手里有钥匙的服务的接口。登记过的服务：\n{lines}",
                        {"service": "服务名", "method": "GET / POST / PUT / DELETE …", "path": "以 / 开头的路径",
                         "json": "JSON 请求体（可选）", "form": "表单请求体（可选，和 json 二选一）"}, outward=True,
                        shown=("service", "method", "path"))

    def available(self) -> bool:
        # 只要登记过服务就一直在：钥匙被收回或还没给时，用的时候会看到原因，而不是这件能力凭空消失
        return bool(self.cfg.services)

    def is_outward(self, args: dict) -> bool:
        has_body = args.get("json") is not None or args.get("form") is not None
        return str(args.get("method") or "").upper() != "GET" or has_body

    def describe(self, args: dict) -> str:
        body = args.get("json") if args.get("json") is not None else args.get("form")
        text = f"{str(args.get('method') or 'GET').upper()} {args.get('service')} {args.get('path')}"
        if body is not None:
            text += "\n" + json.dumps(body, ensure_ascii=False)
        return text[:2000]

    def run(self, args, ctx):
        name = str(args.get("service") or "")
        svc = self.cfg.services.get(name)
        if svc is None:
            return ToolResult(False, f"我没有 {name or '这个服务'} 的钥匙。", events=["failure"])
        if self.desk.is_revoked(name):
            ctx.log.event(ctx.tick, "credential_revoked", {"service": name})
            return ToolResult(False, f"{name} 的钥匙被收回了。", events=["failure"], tag="blocked")
        key = self._key(svc)
        if not key:
            ctx.log.event(ctx.tick, "credential_missing", {"service": name})
            return ToolResult(False, f"我没有 {name} 的钥匙。", events=["failure"])
        path = str(args.get("path") or "")
        if not path.startswith("/") or path.startswith("//") or "://" in path:
            return ToolResult(False, "路径要以 / 开头，只能是这个服务自己的地址。", events=["failure"])
        method = str(args.get("method") or "GET").upper()
        headers = {"user-agent": USER_AGENT}
        auth = str(svc.get("auth", "bearer"))
        if auth.startswith("header:"):
            headers[auth.split(":", 1)[1].strip()] = key
        else:
            headers["authorization"] = f"Bearer {key}"
        kwargs = {}
        if isinstance(args.get("json"), (dict, list)):
            kwargs["json"] = args["json"]
        elif isinstance(args.get("form"), dict):
            kwargs["data"] = {str(k): str(v) for k, v in args["form"].items()}
        url = str(svc["base_url"]).rstrip("/") + path
        try:
            with httpx.Client(timeout=self.cfg.http_timeout_s, transport=self._transport,
                              follow_redirects=False) as http:
                resp = http.request(method, url, headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            return ToolResult(False, f"打不开：{type(exc).__name__}。", events=["failure"])
        code = resp.status_code
        if code in (401, 403):
            ctx.log.event(ctx.tick, "credential_rejected", {"service": name, "status": code})
            ctx.notifier.send("钥匙被拒", f"{ctx.life_id} 调用 {name} 时对方回了 {code}", "high")
            return ToolResult(False, f"对方不认这把钥匙了（{code}）。", events=["failure"])
        text = truncate(resp.text.replace(key, "***"), self.cfg.read_web_max_chars)  # 对方回显钥匙时抹掉
        return ToolResult(200 <= code < 300, f"对方回了 {code}：\n{text}", external=True,
                          events=[] if code < 300 else ["failure"], activity=f"http_api:{name}")
