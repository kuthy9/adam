"""读网页：只读。读到的东西只是数据。

- 只读公网：本机、局域网、链路本地、运营商内网等地址一律拒绝（每一跳跳转都重新检查），
  它读不到 NAS 的管理页、路由器和别的容器。
- 有总时限，不读事件流：慢慢滴数据的页面不会把它卡死。
- 网址带查询参数时算对外动作（可能是在提交表单、调用接口），要过守卫。
"""

from __future__ import annotations

import html as htmllib
import ipaddress
import re
import socket
import time
from urllib.parse import urljoin, urlsplit

import httpx

from . import Tool, ToolResult, ToolSpec

USER_AGENT = "adam-digital-life/0.2 (AI agent; https://github.com/kuthy9/adam)"
MAX_BYTES = 2_000_000
MAX_REDIRECTS = 5
TEXT_TYPES = ("text/", "application/json", "application/xml", "application/rss", "application/atom")

_DROP = re.compile(r"<(script|style|noscript|svg)\b.*?</\1\s*>|<!--.*?-->", re.S | re.I)
_BREAK = re.compile(r"<\s*(br|/p|/div|/li|/h[1-6]|/tr|/section|/article)\b[^>]*>", re.I)
_TAG = re.compile(r"<[^>]+>")


def html_to_text(raw: str) -> str:
    s = _BREAK.sub("\n", _DROP.sub(" ", raw))
    s = htmllib.unescape(_TAG.sub(" ", s))
    lines = (re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in s.splitlines())
    return "\n".join(line for line in lines if line)


def truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "……（后面还有，没读完）"


def _resolve(host: str) -> list[str]:
    return [info[4][0] for info in socket.getaddrinfo(host, None)]


def _public(ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip.split("%")[0])
    except ValueError:
        return False
    return addr.is_global and not addr.is_multicast


def check_url(url: str) -> str | None:
    """能读就返回 None；不能读就返回原因。"""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return "这不是能打开的网址（只能是 http 或 https）。"
    host = parts.hostname
    try:
        ipaddress.ip_address(host)
        addrs = [host]
    except ValueError:
        try:
            addrs = _resolve(host)
        except OSError:
            return "打不开：找不到这个地址。"
    if not addrs or not all(_public(a) for a in addrs):
        return "这个地址在本机或局域网里，读不了。"
    return None


class ReadWebTool(Tool):
    spec = ToolSpec("read_web", "打开一个网址，读上面的文字。网址带查询参数时，算是往外发东西。",
                    {"url": "http 或 https 开头的网址"})

    def __init__(self, cfg, transport: httpx.BaseTransport | None = None):
        self.cfg = cfg
        self._transport = transport

    def is_outward(self, args: dict) -> bool:
        return bool(urlsplit(str(args.get("url") or "")).query)

    def describe(self, args: dict) -> str:
        return f"GET {str(args.get('url') or '')[:1900]}"

    def run(self, args, ctx):
        url = str(args.get("url") or "").strip()
        deadline = time.monotonic() + 2 * self.cfg.http_timeout_s
        try:
            with httpx.Client(timeout=self.cfg.http_timeout_s, transport=self._transport, follow_redirects=False,
                              headers={"user-agent": USER_AGENT}) as http:
                for _ in range(MAX_REDIRECTS + 1):
                    problem = check_url(url)
                    if problem:
                        return ToolResult(False, problem, events=["failure"])
                    with http.stream("GET", url) as resp:
                        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                            url = urljoin(url, resp.headers["location"])
                            continue
                        return self._read(resp, deadline)
                return ToolResult(False, "跳转太多次，没打开。", events=["failure"])
        except httpx.HTTPError as exc:
            return ToolResult(False, f"打不开：{type(exc).__name__}。", events=["failure"])

    def _read(self, resp, deadline: float) -> ToolResult:
        ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        if resp.status_code != 200:
            return ToolResult(False, f"对方回了 {resp.status_code}。", events=["failure"])
        if ctype == "text/event-stream" or (not ctype.startswith(TEXT_TYPES) and not ctype.endswith(("+json", "+xml"))):
            return ToolResult(False, f"这不是能读的文字（{ctype or '未知类型'}）。", events=["failure"])
        chunks, size, late = [], 0, False
        for chunk in resp.iter_bytes():
            chunks.append(chunk)
            size += len(chunk)
            if size >= MAX_BYTES:
                break
            if time.monotonic() > deadline:
                late = True
                break
        raw = b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
        text = html_to_text(raw) if "html" in ctype else raw.strip()
        text = truncate(text, self.cfg.read_web_max_chars) or "（页面上没有文字）"
        if late:
            text += "\n（页面太慢，只读到这些。）"
        return ToolResult(True, text, external=True)
