"""读网页：只读。读到的东西只是数据。

- 只读公网：本机、局域网、链路本地、运营商内网等地址一律拒绝（每一跳跳转都重新检查），
  它读不到 NAS 的管理页、路由器和别的容器。
- 有总时限，不读事件流：慢慢滴数据的页面不会把它卡死。
- 网址带查询参数时算对外动作（可能是在提交表单、调用接口），要过守卫。
- 一次读一页（tools.read_web_max_chars 个字）。身体记住每个网址读到哪了：再打开同一个网址，接着往下读；
  读到头以后再打开，从头开始。c3-a 把《傲慢与偏见》的开头打开了 479 次，每次拿回同一段，
  它递的第一张申请要的就是“把读到的地方记下来，下次从断点接着读”。不能跳着读，也不能倒回去。
"""

from __future__ import annotations

import html as htmllib
import ipaddress
import json
import re
import socket
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

from . import Tool, ToolResult, ToolSpec

USER_AGENT = "adam-digital-life/0.2 (AI agent; https://github.com/kuthy9/adam)"
MAX_BYTES = 2_000_000
MAX_REDIRECTS = 5
TEXT_TYPES = ("text/", "application/json", "application/xml", "application/rss", "application/atom")
MARKS = "reading.json"   # 这条命自己的书签：{跳转之后的网址: 读到第几个字}
KEEP_MARKS = 50          # 最多记多少个网址的书签（最近用过的）
KEEP_PAGES = 8           # 取回来的正文在内存里留几个网址的
PAGE_TTL_S = 86400.0     # 留多久（按它自己的时间）：这段时间里再打开同一个网址，不重新下载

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


# 小市场里的编号被当成了网址（c4：read-0、sandbox://research-2、https://sandbox.local/market/research-4，每条命 5–18 次）
_SANDBOX_ID = re.compile(r"(?:^|[/:])(?:read|research|job|hold)-\d|^sandbox|//sandbox\.", re.I)
NOT_A_PAGE = "小市场里的编号（read-0、research-2 这类）不是网址。"
NOT_A_URL = "这不是能打开的网址（只能是 http 或 https）。"


def _hint(url: str) -> str:
    return NOT_A_PAGE if _SANDBOX_ID.search(url or "") else ""


def check_url(url: str) -> str | None:
    """能读就返回 None；不能读就返回原因。"""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return NOT_A_URL + _hint(url)
    host = parts.hostname
    try:
        ipaddress.ip_address(host)
        addrs = [host]
    except ValueError:
        try:
            addrs = _resolve(host)
        except OSError:
            return "打不开：找不到这个地址。" + _hint(url)
    if not addrs or not all(_public(a) for a in addrs):
        return "这个地址在本机或局域网里，读不了。"
    return None


class ReadWebTool(Tool):
    spec = ToolSpec("read_web", "打开一个网址，读上面的文字。长的页面一次读一段，再打开同一个网址会接着往下读。"
                                "网址带查询参数时，算是往外发东西。",
                    {"url": "http 或 https 开头的网址"})

    def __init__(self, cfg, transport: httpx.BaseTransport | None = None):
        self.cfg = cfg
        self._transport = transport
        self._pages: dict[str, tuple[float, str]] = {}   # 跳转之后的网址 → (取回来的时刻, 正文)

    def is_outward(self, args: dict) -> bool:
        return bool(urlsplit(str(args.get("url") or "")).query)

    def describe(self, args: dict) -> str:
        return f"GET {str(args.get('url') or '')[:1900]}"

    def run(self, args, ctx):
        url = asked = str(args.get("url") or "").strip()
        deadline = time.monotonic() + 2 * self.cfg.http_timeout_s
        try:
            with httpx.Client(timeout=self.cfg.http_timeout_s, transport=self._transport, follow_redirects=False,
                              headers={"user-agent": USER_AGENT}) as http:
                for _ in range(MAX_REDIRECTS + 1):
                    kept = self._kept(url, ctx.now)
                    if kept is not None:   # 不久前取回来过：接着读那一份，不重新下载
                        return self._page(kept, url, url != asked, ctx)
                    problem = check_url(url)
                    if problem:   # 不是网址的“网址”：身体没法去，这一下没有发生；找不到的地址是真的去了没成
                        return ToolResult(False, problem, events=["failure"], void=problem.startswith(NOT_A_URL))
                    with http.stream("GET", url) as resp:
                        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                            url = urljoin(url, resp.headers["location"])
                            continue
                        return self._read(resp, deadline, url, url != asked, ctx)
                return ToolResult(False, "跳转太多次，没打开。", events=["failure"])
        except httpx.HTTPError as exc:
            return ToolResult(False, f"打不开：{type(exc).__name__}。", events=["failure"])

    def _read(self, resp, deadline: float, url: str, moved: bool, ctx) -> ToolResult:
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
        if not text:
            return ToolResult(True, "（页面上没有文字）", external=True)
        if late:   # 只取回来一部分：不知道全文多长，不记书签，也不留这一份
            return ToolResult(True, truncate(text, self.cfg.read_web_max_chars) + "\n（页面太慢，只读到这些。）",
                              external=True)
        self._pages.pop(url, None)
        self._pages[url] = (float(ctx.now), text)
        for old in list(self._pages)[:-KEEP_PAGES]:
            del self._pages[old]
        return self._page(text, url, moved, ctx)

    def _kept(self, url: str, now: float) -> str | None:
        got = self._pages.get(url)
        return got[1] if got is not None and 0 <= float(now) - got[0] <= PAGE_TTL_S else None

    def _page(self, text: str, url: str, moved: bool, ctx) -> ToolResult:
        """从书签的地方起给一页，把书签挪到这一页的末尾。url 是跳转之后的网址；moved：跳转过没有。"""
        marks = _marks(ctx.data_dir)
        start = marks.get(url, 0)
        if not 0 < start < len(text):   # 没有书签；或者页面变短了，书签落在了外面：从头
            start = 0
        piece = text[start:start + self.cfg.read_web_max_chars]
        end = start + len(piece)
        head = f"（接着上次读到的地方，从第 {start + 1} 个字起。）\n" if start else ""
        had = marks.pop(url, None)
        if end < len(text):
            marks[url] = end
            where = f" {url}" if moved else "这个网址"   # 跳转过：它写的那个网址下次不一定还到这里（“随机一页”）
            tail = (f"\n……（这一页还没完：这次读的是第 {start + 1}–{end} 个字，全文大约 {len(text)} 个字。"
                    f"再打开{where}，会接着往下读。）")
        else:
            tail = "\n（读到头了。再打开这个网址，会从头开始。）" if start else ""
        if marks.get(url) != had:
            _save_marks(ctx.data_dir, marks)
        return ToolResult(True, head + piece + tail, external=True)


def _marks(data_dir) -> dict[str, int]:
    """读书签。文件没有、写坏了、不是一张表：当作没有书签。"""
    try:
        data = json.loads((Path(data_dir) / MARKS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): v for k, v in data.items() if isinstance(v, int) and not isinstance(v, bool) and v > 0}


def _save_marks(data_dir, marks: dict[str, int]) -> None:
    path = Path(data_dir) / MARKS
    keep = dict(list(marks.items())[-KEEP_MARKS:])
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(keep, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
