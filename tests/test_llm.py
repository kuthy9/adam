import json

import httpx
import pytest

from adam.config import Config, LLMConfig
from adam.llm import (
    AnthropicClient,
    LLMRequest,
    LLMUnavailable,
    MockClient,
    OpenAICompatClient,
    parse_json,
)


def test_mock_is_deterministic():
    req = LLMRequest(kind="thought", system="s", prompt="p", context={"tools": ["diary", "read_web"]})
    a = MockClient(7).complete(req)
    b = MockClient(7).complete(req)
    assert a.text == b.text and a.text


def test_parse_json_extracts_block():
    assert parse_json('说明 {"a": 1} 结束') == {"a": 1}
    assert parse_json('{"a": {"b": "}"}}') == {"a": {"b": "}"}}
    assert parse_json("no json") is None
    assert parse_json("{broken") is None


def test_http_client_retries_then_raises_unavailable(monkeypatch):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(500, json={"error": "boom"})

    monkeypatch.setenv("ADAM_API_KEY", "x")
    cfg = LLMConfig(provider="openai", model="m", base_url="https://example.test/v1", backoff_s=0)
    client = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))
    with pytest.raises(LLMUnavailable):
        client.complete(LLMRequest(kind="decide", system="s", prompt="p"))
    assert calls["n"] == cfg.max_retries


def test_http_client_parses_usage_and_cost(monkeypatch):
    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"action": "rest"}'}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
        })

    monkeypatch.setenv("ADAM_API_KEY", "x")
    cfg = LLMConfig(provider="openai", model="m", base_url="https://example.test/v1",
                    price_in_per_mtok=1.0, price_out_per_mtok=5.0)
    res = OpenAICompatClient(cfg, transport=httpx.MockTransport(handler)).complete(
        LLMRequest(kind="decide", system="s", prompt="p"))
    assert res.input_tokens == 1000 and res.output_tokens == 200
    assert res.cost_usd == pytest.approx(0.002)


def _capture(sent: list, reply: dict):
    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=reply)
    return httpx.MockTransport(handler)


OPENAI_REPLY = {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
ANTHROPIC_REPLY = {"content": [{"type": "text", "text": "{}"}], "usage": {"input_tokens": 1, "output_tokens": 1}}


def test_openai_client_sends_extra_body(monkeypatch):
    # 例如 DeepSeek 默认开思考模式，要在请求里加 thinking.type=disabled 才能关掉
    sent = []
    monkeypatch.setenv("ADAM_API_KEY", "x")
    cfg = LLMConfig(provider="openai", model="m", base_url="https://example.test",
                    extra_body={"thinking": {"type": "disabled"}})
    OpenAICompatClient(cfg, transport=_capture(sent, OPENAI_REPLY)).complete(
        LLMRequest(kind="decide", system="s", prompt="p", max_tokens=300))
    assert sent[0]["thinking"] == {"type": "disabled"}
    assert sent[0]["model"] == "m" and sent[0]["max_tokens"] == 300


def test_extra_body_cannot_override_request_fields(monkeypatch):
    sent = []
    monkeypatch.setenv("ADAM_API_KEY", "x")
    cfg = LLMConfig(provider="openai", model="m", base_url="https://example.test",
                    extra_body={"model": "other", "max_tokens": 99999, "messages": []})
    OpenAICompatClient(cfg, transport=_capture(sent, OPENAI_REPLY)).complete(
        LLMRequest(kind="decide", system="s", prompt="p", max_tokens=300))
    assert sent[0]["model"] == "m"
    assert sent[0]["max_tokens"] == 300
    assert sent[0]["messages"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "p"}]


def test_anthropic_client_sends_extra_body(monkeypatch):
    sent = []
    monkeypatch.setenv("ADAM_API_KEY", "x")
    cfg = LLMConfig(provider="anthropic", model="m", base_url="https://example.test/v1/messages",
                    extra_body={"thinking": {"type": "disabled"}})
    AnthropicClient(cfg, transport=_capture(sent, ANTHROPIC_REPLY)).complete(
        LLMRequest(kind="decide", system="s", prompt="p"))
    assert sent[0]["thinking"] == {"type": "disabled"}
    assert sent[0]["system"] == "s"


def test_load_config_reads_extra_body(tmp_path):
    from adam.config import load_config
    p = tmp_path / "c.yaml"
    p.write_text("llm:\n  extra_body:\n    thinking:\n      type: disabled\n", encoding="utf-8")
    assert load_config(p).llm.extra_body == {"thinking": {"type": "disabled"}}
    assert load_config(None).llm.extra_body == {}


def test_blank_extra_body_keeps_default(tmp_path):
    # 有人写了 extra_body: 却没填值，不应该让读配置崩溃
    from adam.config import load_config
    p = tmp_path / "c.yaml"
    p.write_text("llm:\n  extra_body:\n", encoding="utf-8")
    assert load_config(p).llm.extra_body == {}


def test_uncommenting_deepseek_example(tmp_path):
    # 照 README 把 config.example.yaml 的例子 3 取消注释：v2 每次请求自己决定开不开思考，不再在 extra_body 里关掉
    import re
    from pathlib import Path

    from adam.config import load_config
    lines = (Path(__file__).parent.parent / "config.example.yaml").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if "例子 3" in line)
    out, in_example = [], False
    for i, line in enumerate(lines):
        in_example = i == start or (in_example and line.startswith("  #"))
        if in_example:  # 只把形如 "  # key: value" 的行取消注释，说明文字保持注释
            line = re.sub(r"^  # (\s*[a-z_]+:)", r"  \1", line)
        out.append(line)
    p = tmp_path / "c.yaml"
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    llm = load_config(p).llm
    assert (llm.provider, llm.base_url, llm.model) == ("openai", "https://api.deepseek.com", "deepseek-flash")
    assert (llm.price_in_per_mtok, llm.price_out_per_mtok) == (0.14, 0.28)
    assert llm.extra_body == {}


def test_missing_key_is_unavailable(monkeypatch):
    monkeypatch.delenv("ADAM_API_KEY", raising=False)
    cfg = LLMConfig(provider="openai", model="m", base_url="https://example.test/v1")
    with pytest.raises(LLMUnavailable):
        OpenAICompatClient(cfg).complete(LLMRequest(kind="decide", system="s", prompt="p"))


def test_load_config_overrides(tmp_path):
    from adam.config import load_config
    p = tmp_path / "c.yaml"
    p.write_text("llm:\n  provider: anthropic\n  model: x\nworld:\n  seed: 9\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.llm.provider == "anthropic" and cfg.world.seed == 9
    assert isinstance(load_config(None), Config)


# --- v2：按次开关思考，取回思考过程 ---

def _openai_cfg(**kw):
    kw.setdefault("thinking_style", "deepseek")  # v3：只有认得出是这一类的服务才按次开关思考
    return LLMConfig(provider="openai", base_url="https://x", **kw)


def capture_openai(cfg, req, monkeypatch):
    monkeypatch.setenv("ADAM_API_KEY", "x")
    sent = []
    OpenAICompatClient(cfg, transport=_capture(sent, OPENAI_REPLY)).complete(req)
    return sent[0]


def openai_reply(message, usage, monkeypatch):
    monkeypatch.setenv("ADAM_API_KEY", "x")
    reply = {"choices": [{"message": message}], "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}}
    return OpenAICompatClient(_openai_cfg(), transport=_capture([], reply)).complete(LLMRequest("decide", "s", "p"))


def test_thinking_overrides_extra_body(monkeypatch):
    body = capture_openai(_openai_cfg(extra_body={"thinking": {"type": "disabled"}}),
                          LLMRequest("decide", "s", "p", thinking=True, effort="high"), monkeypatch)
    assert body["thinking"] == {"type": "enabled"} and body["reasoning_effort"] == "high"


def test_thinking_false_sends_disabled_without_effort(monkeypatch):
    body = capture_openai(_openai_cfg(), LLMRequest("decide", "s", "p", thinking=False, effort="high"), monkeypatch)
    assert body["thinking"] == {"type": "disabled"} and "reasoning_effort" not in body


def test_thinking_none_leaves_extra_body_alone(monkeypatch):
    body = capture_openai(_openai_cfg(extra_body={"thinking": {"type": "disabled"}}), LLMRequest("decide", "s", "p"),
                          monkeypatch)
    assert body["thinking"] == {"type": "disabled"} and "reasoning_effort" not in body


def test_reasoning_content_captured(monkeypatch):
    res = openai_reply({"content": "{}", "reasoning_content": "想了想"}, (10, 20), monkeypatch)
    assert res.reasoning == "想了想"


def test_empty_content_keeps_reasoning(monkeypatch):
    res = openai_reply({"content": "", "reasoning_content": "很长的思考"}, (100, 900), monkeypatch)
    assert res.text == "" and res.reasoning == "很长的思考" and res.output_tokens == 900 and res.cost_usd > 0


def test_anthropic_thinking_block_captured(monkeypatch):
    monkeypatch.setenv("ADAM_API_KEY", "x")
    sent = []
    reply = {"content": [{"type": "thinking", "thinking": "嗯"}, {"type": "text", "text": "{}"}],
             "usage": {"input_tokens": 1, "output_tokens": 1}}
    res = AnthropicClient(LLMConfig(provider="anthropic"), transport=_capture(sent, reply)).complete(
        LLMRequest("decide", "s", "p", max_tokens=4000, thinking=True))
    assert res.reasoning == "嗯" and res.text == "{}"
    assert sent[0]["thinking"] == {"type": "enabled", "budget_tokens": 2976}


def test_mock_reasoning_only_when_thinking():
    assert MockClient(1).complete(LLMRequest("decide", "s", "p", thinking=True)).reasoning
    assert MockClient(1).complete(LLMRequest("decide", "s", "p")).reasoning == ""


def test_unavailable_says_whether_waiting_can_help(monkeypatch):
    """等一等可能会好（服务出错、网络断了），还是等也没用、要人来修（密钥不对、没钱了、没填密钥）。"""
    monkeypatch.setenv("ADAM_API_KEY", "k")
    req = LLMRequest("thought", "s", "p", 50)

    def client(status):
        cfg = LLMConfig(provider="openai", model="m", base_url="https://example.test/v1", backoff_s=0, max_retries=2)
        return OpenAICompatClient(cfg, transport=httpx.MockTransport(lambda r: httpx.Response(status, text="x")))
    for status, can_wait in ((500, True), (429, True), (401, False), (402, False), (404, False)):
        with pytest.raises(LLMUnavailable) as err:
            client(status).complete(req)
        assert err.value.retry is can_wait, status
    monkeypatch.delenv("ADAM_API_KEY")
    with pytest.raises(LLMUnavailable) as err:
        client(200).complete(req)
    assert err.value.retry is False and LLMUnavailable("别的原因").retry is True
