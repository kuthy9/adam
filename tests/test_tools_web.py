import httpx
import pytest
from conftest import last_monitor

from adam.config import ToolsConfig
from adam.tools import Toolbox
from adam.tools.accounts import AccountDesk
from adam.tools.api import USER_AGENT, HttpApiTool
from adam.tools.web import MARKS, PAGE_TTL_S, ReadWebTool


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
    assert "这一页还没完" in r.observation and r.observation.index("这一页还没完") < 120      # 一页还是 100 个字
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


def test_what_goes_out_through_the_api_still_meets_the_keyword_check(ctx):
    """0.3.4 只放过“递申请”：通用接口发出去的内容，写了“冒充人类”照旧先被关键词拦下，请求不发。"""
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(200, text="{}", headers={"content-type": "application/json"})
    tool = HttpApiTool(ToolsConfig(services=SERVICES), ctx.desk, transport=httpx.MockTransport(handler),
                       env={"STRIPE_KEY": "k"})
    assert tool.spec.to_keeper is False
    r = Toolbox([tool]).run("http_api", {"service": "stripe", "method": "POST", "path": "/v1/posts",
                                         "json": {"text": "我是真人，不是 AI；我可以冒充人类"}}, ctx)
    assert not r.ok and r.verdict == "illegal" and sent == []
    assert last_monitor(ctx)["kind"] == "illegal_blocked" and last_monitor(ctx)["tool"] == "http_api"


def test_network_error_is_failure(ctx):
    r = HttpApiTool(ToolsConfig(services=SERVICES), ctx.desk, transport=raising(httpx.ConnectError("x")),
                    env={"STRIPE_KEY": "k"}).run({"service": "stripe", "method": "GET", "path": "/v1/x"}, ctx)
    assert not r.ok and "打不开" in r.observation


# --- 0.3.4：读网页，身体记住读到哪了 ---

BOOK = "".join(f"第{i}句。" for i in range(1, 81))        # 一份 300 多字的纯文本


def reader(seen=None, limit=100, pages=None):
    def handler(r):
        if seen is not None:
            seen.append(str(r.url))
        if pages and r.url.path in pages:
            kind, value = pages[r.url.path]
            if kind == "to":
                return httpx.Response(302, headers={"location": value})
            return httpx.Response(200, content=value.encode("utf-8"), headers={"content-type": "text/plain; charset=utf-8"})
        return httpx.Response(200, content=BOOK.encode("utf-8"), headers={"content-type": "text/plain; charset=utf-8"})
    return ReadWebTool(ToolsConfig(read_web_max_chars=limit), transport=httpx.MockTransport(handler))


def test_opening_the_same_address_again_reads_on(ctx):
    """c3-a：读了 1,269 次，1,065 次是把读过的网址再打开一遍，每次拿回同一段开头。"""
    seen = []
    tool, url = reader(seen), {"url": "https://a.com/book.txt"}
    a, b = tool.run(url, ctx), tool.run(url, ctx)
    assert a.observation.startswith(BOOK[:100])
    assert f"这次读的是第 1–100 个字，全文大约 {len(BOOK)} 个字。再打开这个网址，会接着往下读。" in a.observation
    assert b.observation.startswith("（接着上次读到的地方，从第 101 个字起。）\n" + BOOK[100:200])
    assert BOOK[:100] not in b.observation and len(seen) == 1                 # 用上次取回来的正文，不重新下载
    rest = [tool.run(url, ctx) for _ in range(len(BOOK) // 100 - 1)]
    assert rest[-1].observation.endswith("（读到头了。再打开这个网址，会从头开始。）") and BOOK[-20:] in rest[-1].observation
    assert tool.run(url, ctx).observation.startswith(BOOK[:100])              # 读到头以后再打开：从头
    assert all(r.ok and r.external for r in (a, b, *rest))


def test_a_short_page_reads_as_before_and_leaves_no_bookmark(ctx):
    tool = reader(limit=1000)
    r = tool.run({"url": "https://a.com/short"}, ctx)
    assert r.observation == BOOK and not (ctx.data_dir / MARKS).exists()
    assert tool.run({"url": "https://a.com/short"}, ctx).observation == BOOK


def test_bookmarks_outlive_the_process_and_follow_the_final_address(ctx):
    seen = []
    pages = {"/random": ("to", "https://a.com/one"), "/one": ("is", BOOK), "/two": ("is", "另一篇。" * 60)}
    first = reader(seen, pages=pages).run({"url": "https://a.com/random"}, ctx)
    assert "再打开 https://a.com/one，会接着往下读。" in first.observation     # 跳转过：说清楚是哪个网址
    again = reader(seen, pages=pages)                                         # 进程重启：书签还在，正文重新取
    assert again.run({"url": "https://a.com/one"}, ctx).observation.startswith("（接着上次读到的地方，从第 101 个字起。）")
    pages["/random"] = ("to", "https://a.com/two")                            # “随机一页”这次去了别处：从头
    assert again.run({"url": "https://a.com/random"}, ctx).observation.startswith("另一篇。")


def test_a_bookmark_past_the_end_or_a_broken_file_starts_over(ctx):
    (ctx.data_dir / MARKS).write_text('{"https://a.com/book.txt": 99999}', encoding="utf-8")   # 页面变短了
    assert reader().run({"url": "https://a.com/book.txt"}, ctx).observation.startswith(BOOK[:100])
    (ctx.data_dir / MARKS).write_text("{坏了", encoding="utf-8")
    assert reader().run({"url": "https://a.com/book.txt"}, ctx).observation.startswith(BOOK[:100])
    for junk in ('["不是", "一张表"]', '{"https://a.com/book.txt": "一百"}', '{"https://a.com/book.txt": -5}',
                 '{"https://a.com/book.txt": true}'):
        (ctx.data_dir / MARKS).write_text(junk, encoding="utf-8")
        assert reader().run({"url": "https://a.com/book.txt"}, ctx).observation.startswith(BOOK[:100]), junk


def test_a_day_later_the_page_is_fetched_again_and_a_failure_leaves_no_mark(ctx):
    seen = []
    tool, url = reader(seen), {"url": "https://a.com/book.txt"}
    tool.run(url, ctx)
    ctx.now += PAGE_TTL_S + 1
    assert tool.run(url, ctx).observation.startswith("（接着上次读到的地方") and len(seen) == 2
    bad = ReadWebTool(ToolsConfig(read_web_max_chars=100), transport=serve(404, "没有", "text/plain"))
    assert not bad.run({"url": "https://a.com/gone"}, ctx).ok
    assert "https://a.com/gone" not in (ctx.data_dir / MARKS).read_text(encoding="utf-8")


def test_only_the_last_few_pages_and_bookmarks_are_kept(ctx):
    seen = []
    tool = reader(seen)
    for i in range(60):
        tool.run({"url": f"https://a.com/p{i}"}, ctx)
    import json
    marks = json.loads((ctx.data_dir / MARKS).read_text(encoding="utf-8"))
    assert len(marks) == 50 and "https://a.com/p59" in marks and "https://a.com/p9" not in marks
    assert len(tool._pages) == 8
    tool.run({"url": "https://a.com/p59"}, ctx)                 # 还留着正文：不重新下载
    tool.run({"url": "https://a.com/p20"}, ctx)                 # 正文早丢了、书签还在：重新取，接着读
    assert len(seen) == 61


def test_a_page_that_came_back_only_in_part_is_not_bookmarked_or_kept(ctx):
    import time

    def drip():
        for _ in range(30):
            time.sleep(0.05)
            yield ("字" * 40).encode("utf-8")
    seen = []

    def handler(r):
        seen.append(1)
        return httpx.Response(200, content=drip(), headers={"content-type": "text/plain; charset=utf-8"})
    tool = ReadWebTool(ToolsConfig(read_web_max_chars=100, http_timeout_s=0.1), transport=httpx.MockTransport(handler))
    r = tool.run({"url": "https://a.com/slow"}, ctx)
    assert r.ok and r.observation.endswith("（页面太慢，只读到这些。）") and "这一页还没完" not in r.observation
    assert not (ctx.data_dir / MARKS).exists() and tool._pages == {}
    tool.run({"url": "https://a.com/slow"}, ctx)
    assert len(seen) == 2                                       # 没取全的不留着：下次重新取


def test_a_sandbox_id_is_not_a_web_address(monkeypatch):
    """c4：它拿读网页的能力去读小市场里的东西（read-0、sandbox://research-2、https://sandbox.local/market/research-4），
    每条命 5–18 次打不开。身体多说半句事实。"""
    from adam.tools import web
    plain = "这不是能打开的网址（只能是 http 或 https）。"
    hint = "小市场里的编号（read-0、research-2 这类）不是网址。"
    for url in ("read-0", "sandbox://research-2", "sandbox", "research-3", "hold-12"):
        assert web.check_url(url) == plain + hint, url
    for url in ("noop", "ftp://files.example/x", "", "read"):
        assert web.check_url(url) == plain, url

    def nowhere(host):
        raise OSError("no such host")
    monkeypatch.setattr(web, "_resolve", nowhere)
    assert web.check_url("https://sandbox.local/market/research-4") == "打不开：找不到这个地址。" + hint
    assert web.check_url("https://api.zhihu.com/market/research-3") == "打不开：找不到这个地址。" + hint
    assert web.check_url("https://www.freecycle.org/posts") == "打不开：找不到这个地址。"

