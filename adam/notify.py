"""实时通知 Kris：灰色动作、违法拦截、账号申请、凭证被拒、休眠、死亡。

用 ntfy（不用注册账号）：Kris 手机装 ntfy，订一个只有自己知道的长随机话题名，
把 https://ntfy.sh/<话题名> 写进 .env 的 ADAM_NTFY_URL。
通知发不出去不影响它活着：send 从不抛异常，只返回 False。
"""

from __future__ import annotations

import os
from urllib.parse import urlsplit

import httpx

from .config import NotifyConfig

PRIORITY = {"default": 3, "high": 4, "urgent": 5}


class NullNotifier:
    def send(self, title: str, body: str, priority: str = "default") -> bool:
        return False


class NtfyNotifier:
    def __init__(self, url: str, transport: httpx.BaseTransport | None = None, timeout_s: float = 10.0):
        parts = urlsplit(url.strip())
        self.server = f"{parts.scheme}://{parts.netloc}/"
        self.topic = parts.path.strip("/")
        self._transport = transport
        self.timeout_s = timeout_s

    def send(self, title: str, body: str, priority: str = "default") -> bool:
        # 用 JSON 发布：中文标题放在请求头里会出问题，放在 JSON 里没问题
        payload = {"topic": self.topic, "title": title[:200], "message": body[:4000],
                   "priority": PRIORITY.get(priority, 3)}
        try:
            with httpx.Client(timeout=self.timeout_s, transport=self._transport) as http:
                return http.post(self.server, json=payload).status_code == 200
        except httpx.HTTPError:
            return False


def make_notifier(cfg: NotifyConfig):
    url = os.environ.get(cfg.ntfy_url_env, "").strip()
    return NtfyNotifier(url) if url else NullNotifier()
