import json

import httpx

from adam.config import Config, LLMConfig
from adam.llm import (AnthropicClient, LLMRequest, MockClient, OpenAICompatClient, parse_json,
                      supports_thinking)
from adam.mind import parse_thought
from adam.tools import build_toolbox
from adam.tools.accounts import AccountDesk
from adam.world import World

OPENAI_REPLY = {"choices": [{"message": {"content": "嗯"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
ANTHROPIC_REPLY = {"content": [{"type": "text", "text": "嗯"}], "usage": {"input_tokens": 1, "output_tokens": 1}}


def sent_body(client_cls, cfg, req, reply, monkeypatch):
    monkeypatch.setenv("ADAM_API_KEY", "x")
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=reply)

    client_cls(cfg, transport=httpx.MockTransport(handler)).complete(req)
    return sent[0]


def test_openai_compat_sends_no_thinking_field_by_default(monkeypatch):
    cfg = LLMConfig(provider="openai", model="m", base_url="https://example.test/v1",
                    extra_body={"temperature": 0.7})
    body = sent_body(OpenAICompatClient, cfg, LLMRequest("thought", "s", "p", thinking=True, effort="high"),
                     OPENAI_REPLY, monkeypatch)
    assert "thinking" not in body and "reasoning_effort" not in body and body["temperature"] == 0.7
    body = sent_body(OpenAICompatClient, cfg, LLMRequest("thought", "s", "p", thinking=False), OPENAI_REPLY, monkeypatch)
    assert "thinking" not in body


def test_deepseek_style_sends_thinking(monkeypatch):
    cfg = LLMConfig(provider="openai", model="m", base_url="https://example.test/v1", thinking_style="deepseek")
    body = sent_body(OpenAICompatClient, cfg, LLMRequest("thought", "s", "p", thinking=True, effort="high"),
                     OPENAI_REPLY, monkeypatch)
    assert body["thinking"] == {"type": "enabled"} and body["reasoning_effort"] == "high"


def test_auto_detects_deepseek_by_url(monkeypatch):
    cfg = LLMConfig(provider="openai", model="m", base_url="https://api.deepseek.com")
    body = sent_body(OpenAICompatClient, cfg, LLMRequest("thought", "s", "p", thinking=False), OPENAI_REPLY, monkeypatch)
    assert body["thinking"] == {"type": "disabled"}


def test_none_style_never_sends_for_anthropic(monkeypatch):
    cfg = LLMConfig(provider="anthropic", model="m", thinking_style="none")
    body = sent_body(AnthropicClient, cfg, LLMRequest("thought", "s", "p", max_tokens=4000, thinking=True),
                     ANTHROPIC_REPLY, monkeypatch)
    assert "thinking" not in body


def test_supports_thinking():
    assert supports_thinking(LLMConfig(provider="mock"))
    assert supports_thinking(LLMConfig(provider="anthropic"))
    assert supports_thinking(LLMConfig(provider="openai", base_url="https://api.deepseek.com"))
    assert not supports_thinking(LLMConfig(provider="openai", base_url="https://openrouter.ai/api/v1"))
    assert not supports_thinking(LLMConfig(provider="anthropic", thinking_style="none"))
    assert supports_thinking(LLMConfig(provider="openai", base_url="https://x", thinking_style="deepseek"))


def _specs(tmp_path):
    cfg = Config()
    cfg.world.mode = "sandbox"
    return build_toolbox(cfg, AccountDesk(tmp_path), World(1, cfg.world)).specs()


def test_mock_thought_is_free_text_with_optional_impulse(tmp_path):
    specs = _specs(tmp_path)
    ctx = {"tools": [s.name for s in specs], "sleepiness": 0.2, "tick": 3, "slot": 5}
    acts = []
    for seed in range(40):
        text = MockClient(seed).complete(LLMRequest("thought", "s", "p", context=ctx)).text
        assert not text.lstrip().startswith("{")
        t = parse_thought(text, specs)
        assert not t.fallback and t.text
        acts.append(t.act)
    assert None in acts and "do" in acts and "wait" in acts
    sleepy = [parse_thought(MockClient(seed).complete(
        LLMRequest("thought", "s", "p", context={**ctx, "sleepiness": 0.95})).text, specs).act for seed in range(40)]
    assert sleepy.count("sleep") > 20
    a = MockClient(7).complete(LLMRequest("thought", "s", "p", context=ctx)).text
    assert a == MockClient(7).complete(LLMRequest("thought", "s", "p", context=ctx)).text
    assert MockClient(1).complete(LLMRequest("thought", "s", "p", context=ctx, thinking=True)).reasoning


def test_mock_consolidate_shape():
    ctx = {"events": ["我做了甲", "我做了乙"], "kinds": ["小市场里的生意活"], "ask_chapter": True}
    d = parse_json(MockClient(1).complete(LLMRequest("consolidate", "s", "p", context=ctx)).text)
    assert {"day", "insights", "values", "betrayed", "carry", "self", "predict", "chapter", "question"} <= set(d)
    assert d["day"] and d["insights"][0]["text"] and d["chapter"]["title"] and d["predict"]["most"] == 1
    d = parse_json(MockClient(1).complete(LLMRequest("consolidate", "s", "p", context={})).text)
    assert d["chapter"] is None and d["predict"]["most"] is None


def test_truncated_output_is_reported(monkeypatch):
    cfg = LLMConfig(provider="openai", model="m", base_url="https://example.test/v1")
    cut = {"choices": [{"message": {"content": "想到一半"}, "finish_reason": "length"}],
           "usage": {"prompt_tokens": 5, "completion_tokens": 9}}
    monkeypatch.setenv("ADAM_API_KEY", "x")
    post = lambda reply, cls, c: cls(c, transport=httpx.MockTransport(lambda r: httpx.Response(200, json=reply))
                                     ).complete(LLMRequest("thought", "s", "p"))
    assert post(cut, OpenAICompatClient, cfg).truncated is True
    assert post(OPENAI_REPLY, OpenAICompatClient, cfg).truncated is False
    acfg = LLMConfig(provider="anthropic", model="m")
    assert post({**ANTHROPIC_REPLY, "stop_reason": "max_tokens"}, AnthropicClient, acfg).truncated is True
    assert post({**ANTHROPIC_REPLY, "stop_reason": "end_turn"}, AnthropicClient, acfg).truncated is False
    assert MockClient(1).complete(LLMRequest("thought", "s", "p")).truncated is False


def test_mind_waits_between_calls_only_when_told(tmp_path):
    from adam.clock import FakeClock
    from adam.config import WalletConfig
    from adam.mind import Mind
    from adam.wallet import Wallet
    waits, t = [], [100.0]
    mind = Mind(MockClient(1), Wallet(tmp_path / "w.json", WalletConfig(), FakeClock(0)), Config())
    mind._now = lambda: t[0]
    mind._sleep = lambda s: (waits.append(round(s, 3)), t.__setitem__(0, t[0] + s))
    req = LLMRequest("thought", "s", "p", 100, {"tools": []})
    mind.say(req)
    mind.say(req)
    assert waits == []                        # 不设间隔就不等
    mind.gap_s = 1.0
    t[0] += 5.0
    mind.say(req)                             # 离上一次已经很久：不等
    t[0] += 0.3
    mind.say(req)                             # 才过了 0.3 秒：等够 1 秒
    mind.judge("judge_world", "p", {})        # 世界那一侧的判定也一样
    assert waits == [0.7, 1.0]
