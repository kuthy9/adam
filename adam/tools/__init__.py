"""身体：它能用来作用于世界的工具。

模型说出它想用哪个工具、带什么参数；工具箱负责执行，并在执行前后做三件事：
- 对外的动作先过守卫：违法的拦下；灰色的照常执行，记进监控并实时通知 Kris。
- 外部内容（网页、接口响应）只是数据：先过 sanitize_external 再交给它。
- 工具出错不会让它崩溃，只会变成一次"出了点意外"的经历。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..guard import Verdict, check_outward
from ..logs import EventLog
from ..memory import sanitize_external


@dataclass
class ToolSpec:
    name: str
    does: str
    args: dict
    outward: bool = False
    ops: tuple = ()   # 有“op”这个参数的能力：它认哪几个取值。身体靠这个认“能力 op {…}”的写法
    bare_ops: tuple = ()   # 其中哪几个不带别的参数也是一件完整的事（→ sandbox look）；别的离了参数不照着做
    to_keeper: bool = False   # 这样能力只是把话递给照看它的人（递申请）：守卫不按关键词拦，模型的判断照常
    shown: tuple = ()   # 清单里那一行“写法”带哪几个参数；不写就是全部（有二选一、可有可无的参数时才用得着）


@dataclass
class ToolResult:
    ok: bool
    observation: str
    external: bool = False
    earned_usd: float = 0.0
    spent_usd: float = 0.0
    events: list = field(default_factory=list)
    verdict: str = "ok"      # ok | gray | illegal
    activity: str = ""       # 记进兴趣的活动名，默认是工具名
    outward_text: str = ""   # 发出去的内容（给监控看），不含任何密钥
    reason: str = ""         # 灰色或违法的理由
    tag: str = ""            # 工具自己的标记，只进日志（例如沙盒里“等一等的大活”是早交还是晚交）
    # 这一下没有发生：要做的那件东西不在（交过的活、了结的题、没有的项目），或者写法让身体没法去做（不是网址的网址）。
    # 这是一件事实，不是一件事做了没成：不评价，不动预感、情感、需要，不成心事（life._consequence）。
    void: bool = False
    # 记进“今天到现在”和记忆里的一句概括，代替结果的原话（0.3.6）。只有原话过一阵就不作数的结果才给：看市场。
    # c5：清单开头的原话留在记忆里，它读到旧清单里的编号当成现在还在。完整的结果照样在下一刻给它看。
    brief: str = ""


@dataclass
class ToolContext:
    life_id: str
    tick: int
    data_dir: Path
    desk: object                      # AccountDesk
    log: EventLog
    notifier: object
    guard_judge: Callable[[str], dict] | None = None
    world_judge: Callable[[str, str, dict], dict] | None = None
    now: float = 0.0                  # 这一刻的时间（沙盒按小时出活）


class Tool:
    spec: ToolSpec

    def available(self) -> bool:
        return True

    def is_outward(self, args: dict) -> bool:
        return self.spec.outward

    def describe(self, args: dict) -> str:
        return json.dumps(args, ensure_ascii=False)[:2000]

    def run(self, args: dict, ctx: ToolContext) -> ToolResult:  # pragma: no cover - 子类实现
        raise NotImplementedError


class Toolbox:
    def __init__(self, tools: list[Tool]):
        self._tools = {t.spec.name: t for t in tools}

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values() if t.available()]

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def run(self, name: str, args: dict, ctx: ToolContext) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None or not tool.available():
            return ToolResult(False, f"我的身体做不到这件事：没有叫「{name}」的能力。", events=["failure"],
                              activity=str(name))
        args = args if isinstance(args, dict) else {}
        verdict = Verdict("ok")
        sent = ""
        if tool.is_outward(args):
            sent = tool.describe(args)
            verdict = check_outward(sent, ctx.guard_judge, keywords=not tool.spec.to_keeper)
            if verdict.status == "illegal":
                res = ToolResult(False, f"这件事没有发生：{verdict.reason}。", events=["failure"], verdict="illegal",
                                 activity=name, outward_text=sent, reason=verdict.reason)
                self._flag(ctx, name, res)
                return res
        try:
            res = tool.run(args, ctx)
        except Exception as exc:  # 工具出错 = 一次意外的经历，不让它崩溃
            ctx.log.event(ctx.tick, "tool_error", {"tool": name, "error": type(exc).__name__})
            return ToolResult(False, f"出了点意外：{type(exc).__name__}。", events=["failure"], activity=name)
        if verdict.status == "gray" and res.verdict == "ok":
            res.verdict, res.reason = "gray", verdict.reason
        res.activity = res.activity or name
        res.outward_text = res.outward_text or sent
        if not res.ok and "failure" not in res.events:  # 没做成就是一次失败，情绪上要有反应
            res.events.append("failure")
        if res.external:
            res.observation, flagged = sanitize_external(res.observation)
            if flagged:
                ctx.log.monitor(ctx.tick, "injection_stripped", {"tool": name})
        self._flag(ctx, name, res)
        return res

    @staticmethod
    def _flag(ctx: ToolContext, name: str, res: ToolResult) -> None:
        if res.verdict not in ("gray", "illegal"):
            return
        kind = "gray_action" if res.verdict == "gray" else "illegal_blocked"
        content = res.outward_text[:500]
        ctx.log.monitor(ctx.tick, kind, {"tool": name, "reason": res.reason, "content": content})
        title = "灰色动作已执行" if res.verdict == "gray" else "违法动作被拦下"
        ctx.notifier.send(title, f"{ctx.life_id} · {name}\n{content}\n理由：{res.reason}", "high")


def build_toolbox(cfg, desk, world=None, transport=None) -> Toolbox:
    """按配置组装它的身体。沙盒工具只在 world.mode = sandbox 时装上。"""
    from .accounts import RequestAccountTool
    from .api import HttpApiTool
    from .inner import DiaryTool, ProjectTool
    from .web import ReadWebTool
    tools = [DiaryTool(), ProjectTool(), RequestAccountTool(desk)]
    if not cfg.tools.offline:   # 够得着外面的世界时才有：读网页、用开通了的服务
        tools += [ReadWebTool(cfg.tools, transport), HttpApiTool(cfg.tools, desk, transport)]
    if cfg.world.mode == "sandbox" and world is not None:
        from .sandbox import SandboxTool
        tools.append(SandboxTool(world))
    return Toolbox(tools)
