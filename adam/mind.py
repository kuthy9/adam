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


# ---------------------------------------------------------------- v3
# 念头的形式：一段自由的文字；想动的时候，最后加一行“→”开头的冲动，一刻最多一个。
# 没有“→”就只是一个念头；格式不对的按念头处理，记一笔（fallback）。

import re

from .config import MindConfig

_IMPULSE = re.compile(r"^\s*(?:[-*•]\s*)?\**\s*(?:→|->|➜|=>|⇒)\s*(做|想起|放下|歇)\s*[:：]\s*(.*?)\**\s*$")
_TOOL = re.compile(r"^([A-Za-z_]\w*)\s*(.*)$", re.S)
_WAIT = re.compile(r"(\d+(?:\.\d+)?)\s*(分钟|分|小时|个小时|h|min)?")


@dataclass
class Thought:
    text: str = ""
    act: str | None = None       # None（只是想想）| do | recall | drop | wait | sleep
    tool: str | None = None
    args: dict = field(default_factory=dict)
    cue: str = ""
    minutes: float = 0.0
    raw: str = ""
    fallback: bool = False       # 格式不对，或者想用一个它没有的能力：这一刻只是想了想
    extra: bool = False          # 写了不止一行冲动：只认第一行


def parse_thought(raw: str, specs: list) -> Thought:
    raw = (raw or "").strip()
    if not raw:
        return Thought(raw=raw, fallback=True)
    lines = raw.splitlines()
    hits = [(i, m) for i, m in ((i, _IMPULSE.match(line)) for i, line in enumerate(lines)) if m]
    if not hits:
        return Thought(text=raw[:4000], raw=raw)
    first, m = hits[0]
    skip = {i for i, _ in hits}
    before = [line for i, line in enumerate(lines) if i < first]
    after = [line for i, line in enumerate(lines) if i > first and i not in skip]
    verb, rest = m.group(1), m.group(2).strip()
    t = Thought(raw=raw, extra=len(hits) > 1)
    wrapped = False
    if verb == "做":
        tm = _TOOL.match(rest)
        spec = next((s for s in specs if tm and s.name == tm.group(1)), None)
        if spec is None:
            t.fallback = True
        else:
            arg_text = tm.group(2).strip()
            args = None
            if "{" in arg_text:
                args = parse_json(arg_text)
                if args is None and after:   # JSON 写到了下一行
                    args = parse_json("\n".join([arg_text] + after))
                    wrapped = args is not None
            elif not arg_text:
                args = {}
            elif len(spec.args) == 1:        # 只有一个参数的能力，可以直接写内容
                args = {next(iter(spec.args)): arg_text}
            if isinstance(args, dict):
                t.act, t.tool, t.args = "do", spec.name, args
            else:
                t.fallback = True
    elif verb in ("想起", "放下"):
        if rest:
            t.act, t.cue = ("recall" if verb == "想起" else "drop"), rest[:200]
        else:
            t.fallback = True
    else:  # 歇
        if rest.startswith("睡"):
            t.act = "sleep"
        else:
            w = _WAIT.search(rest) if rest.startswith("等") else None
            if w:
                unit = w.group(2) or "分钟"
                t.act, t.minutes = "wait", float(w.group(1)) * (60.0 if unit in ("小时", "个小时", "h") else 1.0)
            else:
                t.fallback = True
    t.text = "\n".join(before + ([] if wrapped else after)).strip()[:4000]
    return t


def depth_of(*, arousal: float, survival_gap: float, has_message: bool, unfamiliar: bool, quiet: bool) -> str:
    """想多深：一闪、平常、认真。由唤起、利害和陌生程度决定。"""
    if has_message or arousal >= 0.7 or survival_gap >= 0.7 or unfamiliar:
        return "deep"
    if quiet and arousal < 0.4:
        return "flash"
    return "normal"


def tokens_for(depth: str, cfg: MindConfig, sleepiness: float, health: float) -> int:
    """这一刻能写多长：困了、身体差，想得短。"""
    base = {"flash": cfg.flash_tokens, "deep": cfg.deep_tokens}.get(depth, cfg.normal_tokens)
    fatigue = clamp((sleepiness - 0.5) / 0.5)
    return max(80, round(base * (1 - 0.5 * fatigue) * (0.6 + 0.4 * clamp(health))))
