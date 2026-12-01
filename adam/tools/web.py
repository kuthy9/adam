"""读网页：只读，不算对外动作。读到的东西只是数据。"""

from __future__ import annotations

import html as htmllib
import re
from urllib.parse import urlsplit

import httpx

from . import Tool, ToolResult, ToolSpec

USER_AGENT = "adam-digital-life/0.2 (AI agent; https://github.com/kuthy9/adam)"
MAX_BYTES = 2_000_000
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


class ReadWebTool(Tool):
    spec = ToolSpec("read_web", "打开一个网址，读上面的文字。", {"url": "http 或 https 开头的网址"})

    def __init__(self, cfg, transport: httpx.BaseTransport | None = None):
        self.cfg = cfg
        self._transport = transport

    def run(self, args, ctx):
        url = str(args.get("url") or "").strip()
        if urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).netloc:
            return ToolResult(False, "这不是能打开的网址（只能是 http 或 https）。", events=["failure"])
        try:
            with httpx.Client(timeout=self.cfg.http_timeout_s, transport=self._transport, follow_redirects=True,
                              headers={"user-agent": USER_AGENT}) as http:
                with http.stream("GET", url) as resp:
                    ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                    if resp.status_code != 200:
                        return ToolResult(False, f"对方回了 {resp.status_code}。", events=["failure"])
                    if not ctype.startswith(TEXT_TYPES) and not ctype.endswith(("+json", "+xml")):
                        return ToolResult(False, f"这不是能读的文字（{ctype or '未知类型'}）。", events=["failure"])
                    chunks, size = [], 0
                    for chunk in resp.iter_bytes():
                        chunks.append(chunk)
                        size += len(chunk)
                        if size >= MAX_BYTES:
                            break
                    raw = b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
        except httpx.HTTPError as exc:
            return ToolResult(False, f"打不开：{type(exc).__name__}。", events=["failure"])
        text = html_to_text(raw) if "html" in ctype else raw.strip()
        return ToolResult(True, truncate(text, self.cfg.read_web_max_chars) or "（页面上没有文字）", external=True)
