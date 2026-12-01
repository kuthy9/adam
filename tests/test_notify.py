import json

import httpx

from adam.config import NotifyConfig
from adam.notify import NtfyNotifier, NullNotifier, make_notifier


def test_ntfy_posts_json():
    seen = []

    def handler(r):
        seen.append(r)
        return httpx.Response(200)

    assert NtfyNotifier("https://ntfy.sh/abc", transport=httpx.MockTransport(handler)).send("灰色动作", "内容", "high")
    body = json.loads(seen[0].content)
    assert str(seen[0].url) == "https://ntfy.sh/"
    assert body == {"topic": "abc", "title": "灰色动作", "message": "内容", "priority": 4}


def test_ntfy_failure_returns_false():
    t = httpx.MockTransport(lambda r: httpx.Response(500))
    assert NtfyNotifier("https://ntfy.sh/abc", transport=t).send("a", "b") is False


def test_ntfy_network_error_returns_false():
    def boom(r):
        raise httpx.ConnectError("down")
    assert NtfyNotifier("https://ntfy.sh/abc", transport=httpx.MockTransport(boom)).send("a", "b") is False


def test_make_notifier_uses_env(monkeypatch):
    monkeypatch.delenv("ADAM_NTFY_URL", raising=False)
    assert isinstance(make_notifier(NotifyConfig()), NullNotifier)
    monkeypatch.setenv("ADAM_NTFY_URL", "https://ntfy.sh/xyz")
    assert isinstance(make_notifier(NotifyConfig()), NtfyNotifier)
