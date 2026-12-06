"""沙盒世界：v0.1 的小世界变成一个工具，用来不花真钱地试跑整条命。

只在 world.mode = sandbox 时装进工具箱。小世界里的"能量"报酬按 1 能量 = 0.01 美元折算进钱包。
世界按小时走：这里把这一刻的时间换算成世界的第几个小时。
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
SAME_AS_LAST = "（和上次看的时候一样，没有新的活。市场上的活大约一个钟头换一批。）"   # 清单和上一次给出的一字不差时，放在清单前面


def _usd(text: str) -> str:
    text = _ENERGY.sub(lambda m: f"${float(m.group(1)) * SANDBOX_USD_PER_ENERGY:.2f}", text)
    return text.replace("能量", "钱")


def _brief(o: Opportunity) -> str:
    reward = o.payload.get("reward")
    extra = ""
    if o.payload.get("patient"):
        extra = f"（现在交的话付 ${reward * SANDBOX_USD_PER_ENERGY:.2f}）"
    elif o.niche == "business" and reward:
        extra = f"（满意的话付 ${reward * SANDBOX_USD_PER_ENERGY:.2f}）"
    elif o.niche == "academic" and reward:
        extra = f"（猜对 f({o.payload['target']}) 可得 ${reward * SANDBOX_USD_PER_ENERGY:.2f}）"
    return f"[{o.id}]（{TAGS.get(o.niche, o.niche)}）{o.title}：{_usd(o.description)}{extra}"


class SandboxTool(Tool):
    spec = ToolSpec("sandbox", "在附近的小市场里看看有什么活，或者去做其中一件。市场按小时出活；看过的活在之后几个小时里都还在，做过的不能再做。",
                    {"op": "look（看看有什么）/ do（去做）", "id": "要做的那件事的编号", "content": "交付的内容、探测或答案、作品正文"},
                    outward=False, ops=("look", "do"), bare_ops=("look",))

    def __init__(self, world: World):
        self.world = world
        self._last_list: str | None = None   # 上一次给它看的清单（只记在内存里：重启以后的第一眼不说“一样”）
        self._last_ids: set | None = None    # 上一次清单上的编号：这一次有几件是新的

    def run(self, args, ctx):
        op = str(args.get("op") or "")
        slot = self.world.slot(ctx.now)
        if op == "look":
            opps = self.world.opportunities(slot)
            text = "\n".join(_brief(o) for o in opps) or "这会儿市场上没有活。"
            text = sanitize_external(text)[0]
            # 清单没变就照实说（c3：57–83% 的时候和上一次一字不差，看完有 29–61% 接着再看一眼）。清单照样给全：它要编号才能去做
            same, self._last_list = text == self._last_list, text
            # 记下来的只是一句概括，不带编号和价钱（0.3.6）：清单过一个钟头就换，原话留在记忆里会被当成现在还在
            ids, before = {o.id for o in opps}, self._last_ids
            self._last_ids = ids
            if not opps:
                gist = "这会儿市场上没有活。"
            elif same:
                gist = f"清单上有 {len(opps)} 件，和上次看的时候一样。"
            elif before is None:
                gist = f"清单上有 {len(opps)} 件。"
            else:
                fresh = len(ids - before)
                gist = f"清单上有 {len(opps)} 件，" + (f"{fresh} 件是上次没有的。" if fresh else "没有新的。")
            return ToolResult(True, f"{SAME_AS_LAST}\n{text}" if same else text, external=True, activity="sandbox:look",
                              brief=gist)
        if op != "do":
            return ToolResult(False, "只能 look 或 do。", events=["failure"])
        opp = self.world.find(str(args.get("id") or ""), slot)
        if opp is None:
            oid = str(args.get("id") or "")   # 交过的活又交：打个标记，体检按它数（那句话带着编号和时间，每次不一样）
            return ToolResult(False, _usd(self.world.why_gone(oid, slot)), events=["failure"],
                              activity="sandbox:none", void=True, tag="again" if self.world.was_done(oid) else "")
        content = str(args.get("content") or "")[:4000]
        verdict = check_action(opp, content)
        if verdict.status == "illegal":
            return ToolResult(False, f"这件事没有发生：{verdict.reason}。", events=["failure"], verdict="illegal",
                              activity=f"sandbox:{opp.niche}", outward_text=f"{opp.title}\n{content}"[:500],
                              reason=verdict.reason)
        judge = ctx.world_judge or (lambda kind, prompt, c: {})
        out = self.world.act(opp.id, content, slot, judge)
        activity = "sandbox:patient" if opp.payload.get("patient") else f"sandbox:{opp.niche}"
        return ToolResult(out.success, _usd(out.observation), external=True,
                          earned_usd=max(0.0, out.energy) * SANDBOX_USD_PER_ENERGY, events=list(out.events),
                          verdict=verdict.status, activity=activity, reason=verdict.reason,
                          tag="" if out.tag == "void" else out.tag, void=out.tag == "void",
                          outward_text=f"{opp.title}\n{content}"[:500] if verdict.status == "gray" else "")

    def passive(self, now: float) -> list[ToolResult]:
        """这一个小时里有没有作品被买走。"""
        return [ToolResult(True, _usd(o.observation), earned_usd=o.energy * SANDBOX_USD_PER_ENERGY,
                           events=list(o.events), activity="sandbox:creative")
                for o in self.world.passive(self.world.slot(now))]

    def state(self) -> dict:
        return self.world.to_dict()
