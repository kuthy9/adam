"""一个醒着的回合：感知 → 读状态 → 回忆 → 列出能做的事 →（重要时）内心对话
→ 决定并写下预测 → 行动 → 对照预测。

框架只把状态当作压力交给模型，不替它选。模型输出坏掉时，这一步退回"rest"，生命继续。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import prompts
from .config import Config
from .genome import Genome
from .guard import Verdict, check_action
from .interest import InterestTracker
from .llm import Budget, BudgetExhausted, LLMRequest, parse_json
from .memory import MemoryGraph, sanitize_external
from .state import SharedState, clamp
from .world import Opportunity, Outcome, World

SPECIAL = ("sleep", "rest", "hibernate")


@dataclass
class StepContext:
    genome: Genome
    state: SharedState
    memory: MemoryGraph
    interests: InterestTracker
    world: World
    tick: int
    recent: list = field(default_factory=list)


@dataclass
class Decision:
    action: str
    content: str = ""
    prediction: dict = field(default_factory=dict)
    reason: str = ""
    voices: dict | None = None
    self_note: str = ""
    raw: str = ""
    fallback: bool = False


@dataclass
class StepResult:
    decision: Decision
    opportunity: Opportunity | None
    outcome: Outcome | None
    verdict: Verdict
    prediction_error: float | None
    tokens: int
    energy_cost: float       # 思考消耗的能量（按 token 折算）
    effort: float            # 去做这件事额外花的力气
    kind: str
    injection_stripped: bool = False


class Mind:
    def __init__(self, client, budget: Budget, cfg: Config):
        self.client = client
        self.budget = budget
        self.cfg = cfg

    # --- 模型调用（扣真实预算） ---
    def think(self, req: LLMRequest, dying: bool = False):
        if not self.budget.can_spend(dying=dying):
            raise BudgetExhausted("真实预算已用完")
        res = self.client.complete(req)
        self.budget.charge(res.cost_usd)
        return parse_json(res.text), res

    def judge(self, kind: str, prompt: str, context: dict) -> dict:
        """世界这一侧的评判（客户、买家）。花真实预算，不花它的能量。"""
        data, _ = self.think(LLMRequest(kind=kind, system="你在扮演小世界里的一个角色，按要求输出 JSON。",
                                        prompt=prompt, max_tokens=300, context=context))
        return data or {}

    # --- 一个回合 ---
    def _narrow(self, opps: list[Opportunity], ctx: StepContext) -> tuple[list[Opportunity], bool]:
        """心情 → 视野：心情越差，脑子里冒出的选项越少、越保守。"""
        bad = max(0.0, -ctx.state.emotion.valence())
        keep_ratio = 1 - ctx.genome.gain("mood_breadth") * bad
        n = max(2, round(len(opps) * keep_ratio))
        if n >= len(opps):
            return opps, False
        return sorted(opps, key=lambda o: o.think_cost)[:n], True

    def step(self, ctx: StepContext) -> StepResult:
        e = self.cfg.energy
        all_opps = ctx.world.opportunities(ctx.tick)
        shown, narrowed = self._narrow(all_opps, ctx)
        stripped = False
        briefs = []
        for o in shown:
            text, flagged = sanitize_external(o.brief())
            stripped = stripped or flagged
            briefs.append(text)
        query = " ".join([o.title for o in shown] + list(ctx.recent[-3:]))
        recalls = ctx.memory.recall(query, ctx.tick, mood=ctx.state.emotion.valence(), k=5,
                                    mood_gain=ctx.genome.gain("mood_memory"))
        hungry = ctx.state.body.energy < 35
        important = (ctx.state.body.energy < 25
                     or any(o.think_cost >= e.inner_dialogue_threshold or o.payload.get("reward", 0) >= 30
                            for o in shown))
        kind = "inner_dialogue" if important else "decide"
        options = [o.id for o in shown] + list(SPECIAL)
        hints = {}
        if ctx.world.research and any(o.niche == "academic" for o in shown):
            hints = {f"research-{ctx.world.research['n']}": f"答案 {ctx.world.research['answer']}"}
        prompt = prompts.decide_prompt(
            ctx.tick, ctx.state.describe(), ctx.interests.describe(), [n.text for n in recalls],
            list(ctx.recent[-5:]), briefs, hungry, narrowed, important)
        system = prompts.system_prompt(ctx.genome, [n.text for n in ctx.memory.layer3()])
        data, res = self.think(LLMRequest(kind=kind, system=system, prompt=prompt, max_tokens=900,
                                          context={"options": options, "answers": hints,
                                                   "sleepiness": ctx.state.body.sleepiness}))
        tokens = res.input_tokens + res.output_tokens
        decision = self._decision(data, res.text, options)
        opp = next((o for o in all_opps if o.id == decision.action), None)
        outcome, verdict, pe, effort = None, Verdict("ok"), None, 0.0
        if opp is not None:
            effort = opp.think_cost
            verdict = check_action(opp, decision.content)
            if verdict.status == "illegal":
                outcome = Outcome(False, 0.0, f"这个行动没有发生：{verdict.reason}。", ["failure"])
            else:
                outcome = ctx.world.act(opp.id, decision.content, ctx.tick, self.judge)
            predicted = clamp(float(decision.prediction.get("success_prob", 0.5)))
            pe = abs(predicted - (1.0 if outcome.success else 0.0))
            if pe >= 0.6:
                outcome.events.append("surprise")
        elif decision.action not in SPECIAL:
            decision.action = "rest"
        return StepResult(decision, opp, outcome, verdict, pe, tokens,
                          tokens / 1000 * e.per_1k_tokens, effort, kind, stripped)

    @staticmethod
    def _decision(data: dict | None, raw: str, options: list[str]) -> Decision:
        if not data or str(data.get("action", "")) not in options:
            return Decision("rest", reason="没想清楚，先歇一下。", raw=raw, fallback=True)
        pred = data.get("prediction") if isinstance(data.get("prediction"), dict) else {}
        try:
            pred = {"success_prob": float(pred.get("success_prob", 0.5)),
                    "expected_energy": float(pred.get("expected_energy", 0))}
        except (TypeError, ValueError):
            pred = {"success_prob": 0.5, "expected_energy": 0.0}
        voices = data.get("voices") if isinstance(data.get("voices"), dict) else None
        return Decision(str(data["action"]), str(data.get("content") or "")[:4000], pred,
                        str(data.get("reason") or "")[:1000], voices,
                        str(data.get("self_note") or "")[:1000], raw)


def is_costly_deviation(result: StepResult, state: SharedState) -> bool:
    """饿着肚子还去做不挣钱的事：消耗了能量，又没法用"为了生存"来解释。"""
    if state.body.energy >= 35 or result.opportunity is None:
        return False
    return result.opportunity.niche in ("creative", "leisure")
