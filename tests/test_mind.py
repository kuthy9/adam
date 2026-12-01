import json
import re

import pytest

from adam.clock import FakeClock
from adam.config import Config, WalletConfig
from adam.genome import Genome
from adam.interest import InterestTracker
from adam.llm import LLMResult, MockClient
from adam.logs import EventLog
from adam.memory import MemoryGraph
from adam.mind import Mind, WakeContext
from adam.state import Body, Emotion, SharedState
from adam.tools import ToolContext, Toolbox
from adam.tools.accounts import AccountDesk
from adam.tools.inner import DiaryTool, ProjectTool
from adam.wallet import MonthlyCapReached, Wallet


class FakeModel:
    def __init__(self, reply=None, raw_text=None, reasoning=""):
        self.text = json.dumps(reply, ensure_ascii=False) if reply is not None else (raw_text or "")
        self.reasoning = reasoning
        self.calls = []

    def complete(self, req):
        self.calls.append(req)
        return LLMResult(self.text, 100, 50, 0.001, self.reasoning or ("模拟思考" if req.thinking else ""))


class Silent:
    def send(self, *a, **k):
        return False


def make(tmp_path, reply=None, raw_text=None, reasoning="", stream=("刚才在想事情",), sleepiness=0.0,
         self_texts=(), monthly_cap=30.0, client=None, tools=None):
    cfg = Config()
    wallet = Wallet(tmp_path / "w.json", WalletConfig(monthly_cap_usd=monthly_cap), FakeClock())
    memory = MemoryGraph(tmp_path / "m.db")
    for t in self_texts:
        memory.write_self_narrative(t, 0)
    state = SharedState(Body(energy=0.0, reserve=0.0, sleepiness=sleepiness), Emotion())
    (tmp_path / "life").mkdir(exist_ok=True)
    tool_ctx = ToolContext("L", 0, tmp_path / "life", AccountDesk(tmp_path / "data"), EventLog(tmp_path / "logs", "L"),
                           Silent())
    ctx = WakeContext(genome=Genome(id="t"), state=state, memory=memory, interests=InterestTracker(),
                      toolbox=Toolbox(tools or [DiaryTool()]), tool_ctx=tool_ctx, wallet=wallet, tick=0,
                      now_text="12月1日 星期二 13:55", stream=list(stream), happenings=[], messages=[], projects=[])
    mind = Mind(client or FakeModel(reply, raw_text, reasoning), wallet, cfg)
    return mind, ctx


def test_step_runs_tool_and_records_prediction_error(tmp_path):
    mind, ctx = make(tmp_path, reply={"thought": "写点东西", "intent": "写日记",
                                      "act": {"tool": "diary", "args": {"text": "嗯"}},
                                      "expect": {"what": "写下", "success_prob": 0.9}})
    r = mind.step(ctx)
    assert r.result.ok and r.prediction_error == pytest.approx(0.1)
    assert r.decision.thought == "写点东西" and r.decision.intent == "写日记" and not r.decision.fallback


def test_idle_thought_is_not_a_fallback(tmp_path):
    mind, ctx = make(tmp_path, reply={"thought": "只是想想", "act": None, "rest": {"kind": "wait", "minutes": 20}})
    r = mind.step(ctx)
    assert r.result is None and not r.decision.fallback and r.decision.rest == {"kind": "wait", "minutes": 20.0}


def test_unknown_tool_becomes_idle(tmp_path):
    mind, ctx = make(tmp_path, reply={"thought": "想飞", "act": {"tool": "fly", "args": {}}})
    r = mind.step(ctx)
    assert r.result is None and r.decision.fallback and r.decision.thought == "想飞"


def test_surprise_when_prediction_far_off(tmp_path):
    mind, ctx = make(tmp_path, reply={"thought": "x", "act": {"tool": "diary", "args": {"text": ""}},
                                      "expect": {"success_prob": 0.95}})
    r = mind.step(ctx)
    assert not r.result.ok and "surprise" in r.result.events


def test_prompt_has_no_state_numbers_or_identity(tmp_path):
    mind, ctx = make(tmp_path, reply={"thought": "x"})
    mind.step(ctx)
    req = mind.client.calls[-1]
    assert not re.search(r"(焦虑|愉悦|无聊|好奇|睡意|健康|能量)\s*[:：]?\s*\d", req.prompt + req.system)
    for word in ("数字生命", "AI", "你是一个"):
        assert word not in req.system
    assert "$100.00" in req.prompt and "diary" in req.prompt and "12月1日" in req.prompt
    assert "不冒充人类" in req.system


def test_important_turns_on_thinking_and_returns_reasoning(tmp_path):
    mind, ctx = make(tmp_path, reply={"thought": "x"}, stream=())
    r = mind.step(ctx)
    req = mind.client.calls[-1]
    assert req.thinking is True and req.effort == "high" and req.kind == "inner_dialogue" and r.reasoning


def test_messages_make_the_moment_important(tmp_path):
    mind, ctx = make(tmp_path, reply={"thought": "x"})
    ctx.messages = ["stripe 的钥匙被收回了。"]
    mind.step(ctx)
    req = mind.client.calls[-1]
    assert req.thinking is True and "收回" in req.prompt


def test_ordinary_moment_turns_thinking_off(tmp_path):
    mind, ctx = make(tmp_path, reply={"thought": "x"})
    mind.step(ctx)
    assert mind.client.calls[-1].thinking is False and mind.client.calls[-1].kind == "decide"


def test_tired_asks_for_fewer_tokens(tmp_path):
    mind, ctx = make(tmp_path, reply={"thought": "x"}, sleepiness=1.0)
    mind.step(ctx)
    assert mind.client.calls[-1].max_tokens < 900


def test_charges_wallet_with_self_share(tmp_path):
    mind, ctx = make(tmp_path, reply={"thought": "x"}, self_texts=["我是那个总想开店的"])
    before = ctx.wallet.balance
    r = mind.step(ctx)
    assert ctx.wallet.balance == pytest.approx(before - 0.001) and r.cost_usd == 0.001
    assert ctx.wallet.self_share() > 0
    assert "我是那个总想开店的" in mind.client.calls[-1].system


def test_empty_content_with_reasoning_is_fallback(tmp_path):
    mind, ctx = make(tmp_path, raw_text="", reasoning="想了很久", stream=())
    r = mind.step(ctx)
    assert r.decision.fallback and r.reasoning == "想了很久" and r.cost_usd > 0 and r.result is None


def test_monthly_cap_raises_before_calling_model(tmp_path):
    mind, ctx = make(tmp_path, reply={"thought": "x"}, monthly_cap=0.0)
    with pytest.raises(MonthlyCapReached):
        mind.step(ctx)
    assert mind.client.calls == []


def test_outward_judge_is_world_overhead(tmp_path):
    mind, ctx = make(tmp_path, reply={"status": "gray", "reason": "擦边"})
    before = ctx.wallet.balance
    assert mind.outward_judge("群发邮件")["status"] == "gray"
    assert ctx.wallet.balance == before and ctx.wallet.spent_month == pytest.approx(0.001)
    assert mind.client.calls[-1].thinking is False


def test_mock_client_decisions_run(tmp_path):
    mind, ctx = make(tmp_path, client=MockClient(3), tools=[DiaryTool(), ProjectTool()])
    used = set()
    for t in range(40):
        ctx.tick = ctx.tool_ctx.tick = t
        r = mind.step(ctx)
        ctx.stream.append(r.decision.thought)
        if r.result is not None:
            used.add(r.decision.tool)
    assert used <= {"diary", "project"} and used
