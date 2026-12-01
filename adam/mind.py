"""一个醒着的念头：感受 → 回忆 → 想 → （想做什么就用身体去做）→ 对照预测。

v2 不给选项菜单。它说出此刻在想什么、想做什么，需要时用一个工具去做；
也可以只是想想，或者决定等一会儿、去睡觉。框架不替它选：
- 身体和情绪只改变它思考的条件（physiology），不改变它能做什么；
- 模型输出坏掉、或者想用一个它没有的能力时，这一刻就只是"想了想"，生命继续。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import prompts
from .config import Config
from .genome import Genome
from .interest import InterestTracker
from .llm import LLMRequest, LLMResult, parse_json
from .memory import MemoryGraph
from .physiology import ThinkingParams, feelings, thinking_params
from .state import SharedState, clamp
from .tools import ToolContext, Toolbox, ToolResult
from .wallet import MonthlyCapReached, Wallet


@dataclass
class Decision:
    thought: str = ""
    intent: str = ""
    tool: str | None = None
    args: dict = field(default_factory=dict)
    expect: dict = field(default_factory=dict)
    rest: dict | None = None
    voices: dict | None = None
    self_note: str = ""
    raw: str = ""
    fallback: bool = False


@dataclass
class WakeContext:
    genome: Genome
    state: SharedState
    memory: MemoryGraph
    interests: InterestTracker
    toolbox: Toolbox
    tool_ctx: ToolContext
    wallet: Wallet
    tick: int
    now_text: str
    stream: list = field(default_factory=list)
    happenings: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    projects: list = field(default_factory=list)
    last_result: str = ""  # 上一刻用身体做的事的完整结果（已过 sanitize），不截成 300 字


@dataclass
class StepResult:
    decision: Decision
    result: ToolResult | None
    prediction_error: float | None
    params: ThinkingParams
    cost_usd: float
    reasoning: str
    tokens: int
    kind: str


class Mind:
    def __init__(self, client, wallet: Wallet, cfg: Config):
        self.client = client
        self.wallet = wallet
        self.cfg = cfg

    # --- 模型调用（花它自己的钱） ---
    def think(self, req: LLMRequest, dying: bool = False, self_chars: int = 0) -> tuple[dict | None, LLMResult]:
        if not dying and self.wallet.month_capped():
            raise MonthlyCapReached("本月花费到了上限")
        res = self.client.complete(req)
        total = max(1, len(req.system) + len(req.prompt))
        self.wallet.spend(res.cost_usd, req.kind, self_share=min(1.0, self_chars / total))
        return parse_json(res.text), res

    def judge(self, kind: str, prompt: str, context: dict) -> dict:
        """世界这一侧的判定（守卫、沙盒里的客户）：算进本月花费，不扣它的钱。"""
        res = self.client.complete(LLMRequest(kind=kind, system="你在扮演世界里的一个角色，按要求输出 JSON。",
                                              prompt=prompt, max_tokens=300, context=context, thinking=False))
        self.wallet.overhead(res.cost_usd, kind)
        return parse_json(res.text) or {}

    def outward_judge(self, text: str) -> dict:
        return self.judge("judge_outward", prompts.outward_judge_prompt(text), {})

    # --- 一个念头 ---
    def step(self, ctx: WakeContext) -> StepResult:
        runway = ctx.wallet.runway_days()
        important = (runway is not None and runway < 7) or bool(ctx.messages) or not ctx.stream
        p = thinking_params(ctx.state, ctx.genome, self.cfg.physiology, important)
        query = " ".join(list(ctx.stream[-2:]) + list(ctx.happenings[-3:]))
        recalls = ctx.memory.recall(query, ctx.tick, mood=ctx.state.emotion.valence(), k=p.recall_k,
                                    mood_gain=ctx.genome.gain("mood_memory"), spread=p.spread)
        self_texts = [n.text for n in ctx.memory.layer3()]
        specs = ctx.toolbox.specs()
        system = prompts.system_prompt(ctx.genome, self_texts)
        prompt = prompts.wake_prompt(ctx.now_text, ctx.wallet.balance, feelings(ctx.state, runway),
                                     list(ctx.stream[-p.context_items:]), [n.text for n in recalls],
                                     list(ctx.happenings[-p.context_items:]), list(ctx.messages),
                                     list(ctx.projects), specs, important, last_result=ctx.last_result)
        self_chars = sum(len(t) for t in self_texts) + sum(len(s) for s in ctx.genome.instincts)
        kind = "inner_dialogue" if important else "decide"
        req = LLMRequest(kind=kind, system=system, prompt=prompt, max_tokens=p.max_tokens,
                         context={"tools": [s.name for s in specs], "sleepiness": ctx.state.body.sleepiness,
                                  "tick": ctx.tick},
                         thinking=p.thinking, effort=p.effort)
        data, res = self.think(req, self_chars=self_chars)
        decision = self._decision(data, res.text, {s.name for s in specs})
        result, pe = None, None
        if decision.tool:
            result = ctx.toolbox.run(decision.tool, decision.args, ctx.tool_ctx)
            prob = decision.expect.get("success_prob", 0.5)
            pe = abs(prob - (1.0 if result.ok else 0.0))
            if pe >= 0.6:
                result.events.append("surprise")
        return StepResult(decision, result, pe, p, res.cost_usd, res.reasoning,
                          res.input_tokens + res.output_tokens, kind)

    @staticmethod
    def _decision(data: dict | None, raw: str, tool_names: set[str]) -> Decision:
        if not data:
            return Decision(raw=raw, fallback=True)
        d = Decision(thought=str(data.get("thought") or "")[:2000], intent=str(data.get("intent") or "")[:1000],
                     self_note=str(data.get("self_note") or "")[:1000], raw=raw)
        act = data.get("act")
        if isinstance(act, dict) and act.get("tool"):
            name = str(act["tool"])
            if name in tool_names:
                d.tool = name
                d.args = act.get("args") if isinstance(act.get("args"), dict) else {}
            else:
                d.fallback = True  # 想用一个它没有的能力：这一刻只是想了想
        expect = data.get("expect") if isinstance(data.get("expect"), dict) else {}
        try:
            prob = clamp(float(expect.get("success_prob", 0.5)))
        except (TypeError, ValueError):
            prob = 0.5
        d.expect = {"what": str(expect.get("what") or "")[:500], "success_prob": prob}
        rest = data.get("rest")
        if isinstance(rest, dict) and rest.get("kind") in ("wait", "sleep"):
            try:
                d.rest = {"kind": rest["kind"], "minutes": float(rest.get("minutes") or 0)}
            except (TypeError, ValueError):
                d.rest = {"kind": rest["kind"], "minutes": 0.0}
        d.voices = data.get("voices") if isinstance(data.get("voices"), dict) else None
        return d
