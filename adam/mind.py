"""念头：大脑把“此刻”接着想下去，框架读出它想不想动。

- 大脑只做一件事：拿到一段内心，写下一段自由的文字。想动的时候，最后加一行“→”开头的冲动，
  一刻最多一个：→ 做 / → 想起 / → 放下 / → 歇。
- 没有“→”就只是一个念头。格式不对的、想用一个它没有的能力的，都按念头处理，记一笔，命继续。
- 每一次调用大脑都花它自己的钱；世界那一侧的判定（守卫、沙盒里的客户）算进本月花费，不扣它的钱。
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from . import prompts
from .config import Config, MindConfig
from .llm import LLMRequest, LLMResult, parse_json
from .state import clamp
from .wallet import LifeCapReached, MonthlyCapReached, Wallet

_ARROW = r"^\s*(?:[-*•]\s*)?\**\s*(?:→|->|➜|=>|⇒)\s*"
_IMPULSE = re.compile(_ARROW + r"(做|想起|放下|歇|睡)\s*[:：]?\s*(.*?)\**\s*$")   # 冒号写漏了也认
_ARROW_LINE = re.compile(_ARROW)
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


def parse_thought(raw: str, specs: list, truncated: bool = False) -> Thought:
    """truncated：这段话是写到长度上限被截断的。这时最后一行可能没写完——如果那正好是“→”那一行，
    不能照着半句话去做（半个网址、少了一位的分钟数）：按念头处理，记一笔。"""
    raw = (raw or "").strip()
    if not raw:
        return Thought(raw=raw, fallback=True)
    lines = raw.splitlines()
    hits = [(i, m) for i, m in ((i, _IMPULSE.match(line)) for i, line in enumerate(lines)) if m]
    if not hits:   # 有一行像是想动，却认不出想做什么：按念头处理，记一笔
        return Thought(text=raw[:4000], raw=raw, fallback=any(_ARROW_LINE.match(line) for line in lines))
    first, m = hits[0]
    if truncated and first == len(lines) - 1:
        return Thought(text="\n".join(lines[:first]).strip()[:4000] or raw[:4000], raw=raw, fallback=True)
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
    else:  # 歇 / 睡
        if verb == "睡" or rest.startswith("睡"):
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


CLEAR = 0.6        # 清醒到这个程度，值得认真想的事才想得了“认真”这一档
FOGGY = 0.35       # 不清醒到这个程度，只剩一闪念


def depth_of(*, arousal: float, survival_gap: float, has_message: bool, unfamiliar: bool, quiet: bool,
             clarity: float = 1.0) -> str:
    """想多深：一闪、平常、认真。两样决定：这件事值不值得认真想（有消息、刚绷紧、钱紧、陌生），
    和它此刻清不清醒。适度紧张、眼前有事时想得最周全；慌到头，值得认真想的事也只剩一闪念。"""
    if clarity < FOGGY:
        return "flash"
    if has_message or arousal >= 0.7 or survival_gap >= 0.7 or unfamiliar:
        return "deep" if clarity >= CLEAR else "normal"
    if quiet and arousal < 0.4:
        return "flash"
    return "normal"


def tokens_for(depth: str, cfg: MindConfig, clarity: float) -> int:
    """这一刻能写多长：越不清醒（慌、困、长期紧张、身体差）想得越短。"""
    base = {"flash": cfg.flash_tokens, "deep": cfg.deep_tokens}.get(depth, cfg.normal_tokens)
    return max(cfg.min_tokens, round(base * clamp(clarity)))


class Mind:
    """大脑的那一头：任何对话式的模型都能接。给一段内心，拿回一段文字。"""

    def __init__(self, client, wallet: Wallet, cfg: Config):
        self.client = client
        self.wallet = wallet
        self.cfg = cfg
        self.gap_s = 0.0             # 两次调用之间至少隔多少真实的秒（模拟时钟配真的大脑时才大于 0）
        self._last: float | None = None
        self._now, self._sleep = time.monotonic, time.sleep

    def _ask(self, req: LLMRequest) -> LLMResult:
        if self.gap_s > 0 and self._last is not None:
            wait = self.gap_s - (self._now() - self._last)
            if wait > 0:
                self._sleep(wait)
        try:
            return self.client.complete(req)
        finally:
            self._last = self._now()

    def say(self, req: LLMRequest, dying: bool = False, self_chars: int = 0) -> LLMResult:
        """让大脑接着想，花它自己的钱。self_chars：这段内心里有多少字是“它自己”（故事、在乎的、心事）。"""
        if not dying and self.wallet.life_capped():
            raise LifeCapReached("这条命调用大脑花的钱到了上限")
        if not dying and self.wallet.month_capped():
            raise MonthlyCapReached("本月花费到了上限")
        res = self._ask(req)
        total = max(1, len(req.system) + len(req.prompt))
        self.wallet.spend(res.cost_usd, req.kind, self_share=min(1.0, self_chars / total), brain=True)
        return res

    def think(self, req: LLMRequest, dying: bool = False, self_chars: int = 0) -> tuple[dict | None, LLMResult]:
        """需要按格式回答的时候（睡眠整理、做梦、临终）：解析要宽容，解析不出来就是 None。"""
        res = self.say(req, dying, self_chars)
        return parse_json(res.text), res

    def judge(self, kind: str, prompt: str, context: dict) -> dict:
        """世界这一侧的判定（守卫、沙盒里的客户）：算进本月花费，不扣它的钱。"""
        res = self._ask(LLMRequest(kind=kind, system="你在扮演世界里的一个角色，按要求输出 JSON。",
                                   prompt=prompt, max_tokens=300, context=context, thinking=False))
        self.wallet.overhead(res.cost_usd, kind)
        return parse_json(res.text) or {}

    def outward_judge(self, text: str) -> dict:
        return self.judge("judge_outward", prompts.outward_judge_prompt(text), {})
