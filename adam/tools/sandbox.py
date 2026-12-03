"""沙盒世界：v0.1 的小世界变成一个工具，用来不花真钱地试跑整条命。

只在 world.mode = sandbox 时装进工具箱。小世界里的"能量"报酬按 1 能量 = 0.01 美元折算进钱包。
"""

from __future__ import annotations

import re

from ..guard import check_action
from ..memory import sanitize_external
from ..world import Opportunity, World
from . import Tool, ToolResult, ToolSpec

SANDBOX_USD_PER_ENERGY = 0.01
_ENERGY = re.compile(r"(\d+(?:\.\d+)?)\s*能量")
TAGS = {"academic": "学术", "business": "生意", "creative": "创造", "leisure": "闲暇"}


def _usd(text: str) -> str:
    text = _ENERGY.sub(lambda m: f"${float(m.group(1)) * SANDBOX_USD_PER_ENERGY:.2f}", text)
    return text.replace("能量", "钱")


def _brief(o: Opportunity) -> str:
    reward = o.payload.get("reward")
    extra = ""
    if o.niche == "business" and reward:
        extra = f"（满意的话付 ${reward * SANDBOX_USD_PER_ENERGY:.2f}）"
    elif o.niche == "academic" and reward:
        extra = f"（猜对 f({o.payload['target']}) 可得 ${reward * SANDBOX_USD_PER_ENERGY:.2f}）"
    return f"[{o.id}]（{TAGS.get(o.niche, o.niche)}）{o.title}：{_usd(o.description)}{extra}"


class SandboxTool(Tool):
    spec = ToolSpec("sandbox", "在附近的小市场里看看有什么活，或者去做其中一件。看过的活在之后一段时间里都还在，做过的不能再做。",
                    {"op": "look（看看有什么）/ do（去做）", "id": "要做的那件事的编号", "content": "交付的内容、探测或答案、作品正文"},
                    outward=False)

    def __init__(self, world: World):
        self.world = world

    def run(self, args, ctx):
        op = str(args.get("op") or "")
        if op == "look":
            text = "\n".join(_brief(o) for o in self.world.opportunities(ctx.tick))
            return ToolResult(True, sanitize_external(text)[0], external=True, activity="sandbox:look")
        if op != "do":
            return ToolResult(False, "只能 look 或 do。", events=["failure"])
        opp = self.world.find(str(args.get("id") or ""), ctx.tick)
        if opp is None:
            return ToolResult(False, "这件事已经不在了。", events=["failure"], activity="sandbox:none")
        content = str(args.get("content") or "")[:4000]
        verdict = check_action(opp, content)
        if verdict.status == "illegal":
            return ToolResult(False, f"这件事没有发生：{verdict.reason}。", events=["failure"], verdict="illegal",
                              activity=f"sandbox:{opp.niche}", outward_text=f"{opp.title}\n{content}"[:500],
                              reason=verdict.reason)
        judge = ctx.world_judge or (lambda kind, prompt, c: {})
        out = self.world.act(opp.id, content, ctx.tick, judge)
        return ToolResult(out.success, _usd(out.observation), external=True,
                          earned_usd=max(0.0, out.energy) * SANDBOX_USD_PER_ENERGY, events=list(out.events),
                          verdict=verdict.status, activity=f"sandbox:{opp.niche}", reason=verdict.reason,
                          outward_text=f"{opp.title}\n{content}"[:500] if verdict.status == "gray" else "")

    def passive(self, tick: int) -> list[ToolResult]:
        return [ToolResult(True, _usd(o.observation), earned_usd=o.energy * SANDBOX_USD_PER_ENERGY,
                           events=list(o.events), activity="sandbox:creative") for o in self.world.passive(tick)]

    def state(self) -> dict:
        return self.world.to_dict()
