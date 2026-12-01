import httpx
import pytest

from adam.config import ToolsConfig
from adam.tools import Toolbox
from adam.tools.accounts import AccountDesk
from adam.tools.api import USER_AGENT, HttpApiTool
from adam.tools.web import ReadWebTool


def serve(status, body, ctype, seen=None):
    def handler(r):
        if seen is not None:
            seen.append(r)
        content = body if isinstance(body, bytes) else body.encode("utf-8")
        return httpx.Response(status, content=content, headers={"content-type": ctype})
    return httpx.MockTransport(handler)


def raising(exc):
    def handler(r):
        raise exc
    return httpx.MockTransport(handler)


def all_log_text(ctx):
    return "".join(p.read_text(encoding="utf-8") for p in ctx.log.dir.glob("*.jsonl"))


def test_read_web_strips_html_and_truncates(ctx):
    html = "<html><script>x()</script><style>p{}</style><p>你好&amp;世界</p>" + "<p>字</p>" * 9000 + "</html>"
    seen = []
    r = ReadWebTool(ToolsConfig(read_web_max_chars=100), transport=serve(200, html, "text/html; charset=utf-8", seen)).run(
        {"url": "https://a.com"}, ctx)
    assert r.ok and r.external and "你好&世界" in r.observation and "x()" not in r.observation
    assert "没读完" in r.observation and len(r.observation) < 140
    assert seen[0].headers["user-agent"] == USER_AGENT and "AI" in USER_AGENT


def test_read_web_plain_text_and_json(ctx):
    r = ReadWebTool(ToolsConfig(), transport=serve(200, '{"a": 1}', "application/json")).run({"url": "https://a.com/x"}, ctx)
    assert r.ok and '"a": 1' in r.observation


def test_read_web_binary_and_timeout(ctx):
    r = ReadWebTool(ToolsConfig(), transport=serve(200, b"\x89PNG", "image/png")).run({"url": "https://a.com/i.png"}, ctx)
    assert not r.ok and "image/png" in r.observation
    r = ReadWebTool(ToolsConfig(), transport=raising(httpx.ReadTimeout("slow"))).run({"url": "https://a.com"}, ctx)
    assert not r.ok and "打不开" in r.observation


def test_read_web_non_200(ctx):
    r = ReadWebTool(ToolsConfig(), transport=serve(404, "no", "text/plain")).run({"url": "https://a.com"}, ctx)
    assert not r.ok and "404" in r.observation


def test_read_web_rejects_other_schemes(ctx):
    assert not ReadWebTool(ToolsConfig()).run({"url": "file:///etc/passwd"}, ctx).ok
    assert not ReadWebTool(ToolsConfig()).run({"url": ""}, ctx).ok


SERVICES = {"stripe": {"base_url": "https://api.stripe.com", "key_env": "STRIPE_KEY", "auth": "bearer",
                       "note": "只能创建付款链接"},
            "mail": {"base_url": "https://api.mail.com/v1", "key_env": "MAIL_KEY", "auth": "header:X-Api-Key"}}


def test_available_and_spec_lists_services(ctx):
    tool = HttpApiTool(ToolsConfig(services=SERVICES), ctx.desk, env={"STRIPE_KEY": "k"})
    assert tool.available() and "stripe（能用）" in tool.spec.does and "只能创建付款链接" in tool.spec.does
    assert "mail（还没有钥匙）" in tool.spec.does
    # 登记过服务就一直可用：没钥匙时用了会看到原因（见 test_review_fixes）
    assert HttpApiTool(ToolsConfig(services=SERVICES), ctx.desk, env={}).available()
    assert not HttpApiTool(ToolsConfig(), ctx.desk, env={"STRIPE_KEY": "k"}).available()


def test_key_only_goes_to_base_url(ctx):
    seen = []
    tool = HttpApiTool(ToolsConfig(services=SERVICES), ctx.desk, transport=serve(200, "{}", "application/json", seen),
                       env={"STRIPE_KEY": "sk_secret", "MAIL_KEY": "mk"})
    r = tool.run({"service": "stripe", "method": "GET", "path": "https://evil.com/x"}, ctx)
    assert not r.ok and seen == []
    tool.run({"service": "stripe", "method": "GET", "path": "/v1/balance"}, ctx)
    assert seen[0].url.host == "api.stripe.com" and seen[0].headers["authorization"] == "Bearer sk_secret"
    tool.run({"service": "mail", "method": "POST", "path": "/send", "json": {"to": "a@b.c"}}, ctx)
    assert str(seen[1].url) == "https://api.mail.com/v1/send" and seen[1].headers["x-api-key"] == "mk"
    assert "authorization" not in seen[1].headers


def test_form_body(ctx):
    seen = []
    tool = HttpApiTool(ToolsConfig(services=SERVICES), ctx.desk, transport=serve(200, "{}", "application/json", seen),
                       env={"STRIPE_KEY": "k"})
    tool.run({"service": "stripe", "method": "POST", "path": "/v1/payment_links", "form": {"a": "1"}}, ctx)
    assert seen[0].content == b"a=1"


def test_post_is_outward_get_is_not(ctx):
    tool = HttpApiTool(ToolsConfig(services=SERVICES), ctx.desk, env={"STRIPE_KEY": "k"})
    assert tool.is_outward({"method": "POST"}) and not tool.is_outward({"method": "GET"})
    assert tool.is_outward({})  # 没写方法时按对外动作处理


def test_revoked_service(ctx, notes, tmp_path):
    env = {"STRIPE_KEY": "k"}
    ctx.desk.revoke("stripe")
    r = HttpApiTool(ToolsConfig(services=SERVICES), ctx.desk, env=env).run(
        {"service": "stripe", "method": "GET", "path": "/v1/x"}, ctx)
    assert not r.ok and "收回" in r.observation
    r = HttpApiTool(ToolsConfig(services=SERVICES), AccountDesk(tmp_path / "d2"), env={}).run(
        {"service": "stripe", "method": "GET", "path": "/v1/x"}, ctx)
    assert not r.ok and "没有" in r.observation
    r = HttpApiTool(ToolsConfig(services=SERVICES), AccountDesk(tmp_path / "d3"),
                    transport=serve(401, "{}", "application/json"), env=env).run(
        {"service": "stripe", "method": "GET", "path": "/v1/x"}, ctx)
    assert not r.ok and "不认这把钥匙" in r.observation and notes.sent
    assert ctx.log.read("events.jsonl")[-1]["kind"] == "credential_rejected"


def test_key_never_in_observation_or_logs(ctx):
    tool = HttpApiTool(ToolsConfig(services=SERVICES), ctx.desk, transport=serve(200, '{"ok":1}', "application/json"),
                       env={"STRIPE_KEY": "sk_secret"})
    ctx.guard_judge = lambda t: {"status": "gray", "reason": "看看"}
    r = Toolbox([tool]).run("http_api", {"service": "stripe", "method": "POST", "path": "/v1/x", "form": {"a": "1"}}, ctx)
    assert r.ok and r.external and "200" in r.observation
    assert "sk_secret" not in r.observation + r.outward_text + all_log_text(ctx)
    assert "/v1/x" in r.outward_text


def test_network_error_is_failure(ctx):
    r = HttpApiTool(ToolsConfig(services=SERVICES), ctx.desk, transport=raising(httpx.ConnectError("x")),
                    env={"STRIPE_KEY": "k"}).run({"service": "stripe", "method": "GET", "path": "/v1/x"}, ctx)
    assert not r.ok and "打不开" in r.observation
