"""念头：大脑把“此刻”接着想下去，框架读出它想不想动。

- 大脑只做一件事：拿到一段内心，写下一段自由的文字。想动的时候，最后加一行“→”开头的冲动，
  一刻最多一个：→ 做 / → 想起 / → 放下 / → 歇（“做：”省了、直接写能力名也认）。
- 没有“→”就只是一个念头。写了“→”而身体认不出的（写法不对、没有这样能力、没写完就断了），这一刻没动成：
  不照着半句话去做，记一笔，下一刻让它知道（prompts.missed_text），命继续。
- 每一次调用大脑都花它自己的钱；世界那一侧的判定（守卫、沙盒里的客户）算进本月花费，不扣它的钱。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from . import prompts
from .config import Config, MindConfig
from .llm import LLMRequest, LLMResult, parse_json
from .state import clamp
from .wallet import LifeCapReached, MonthlyCapReached, Wallet

_ARROW = r"^\s*(?:[-*•]\s*)?\**\s*(?:→|->|➜|=>|⇒)\s*"
_ARROW_LINE = re.compile(_ARROW + r"(.*?)\**\s*$", re.S)     # 单独一行、以“→”开头：这一行是想动
_VERB = re.compile(r"^(做|想起|放下|歇|睡)\s*[:：]?\s*(.*)$", re.S)   # 冒号写漏了也认
_TOOL = re.compile(r"^([A-Za-z_]\w*)\s*([:：]?)\s*(.*)$", re.S)     # 能力名，后面可以跟一个冒号
_WAIT = re.compile(r"(\d+(?:\.\d+)?)\s*(分钟|分|个小时|小时|(?:hours?|hrs?|h|minutes?|mins?)(?![A-Za-z]))?")
_OPWORD = re.compile(r"^([A-Za-z_]+)\s*[:：]?\s*(.*)$", re.S)   # 能力名后面的第一个词：也许是 op
_CLOSERS = " \t*。.；;，,！!）)」』”\"'"   # 参数写完以后，这一行还可以剩下的东西
LINE_KEEP = 2000   # 它写的那一行，留给日志的最多多长（给它自己看的另外截短，见 prompts.LINE_MAX）


def _object_at_start(text: str) -> tuple[dict | None, int]:
    """text 以“{”开头：取出开头那个完整的对象和它结束的位置。还没写完返回 (None, -1)；
    括号配上了但不是一个合法的对象，返回 (None, 结束的位置)。"""
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(text[:i + 1])
                except json.JSONDecodeError:
                    return None, i + 1
                return (value if isinstance(value, dict) else None), i + 1
    return None, -1


@dataclass
class Thought:
    text: str = ""
    act: str | None = None       # None（只是想想）| do | recall | drop | wait | sleep
    tool: str | None = None
    args: dict = field(default_factory=dict)
    cue: str = ""
    minutes: float = 0.0
    raw: str = ""
    fallback: bool = False       # 想动但没动成（写法身体认不出、没有这样能力、没写完就断了），或者一片空白：这一刻只是想了想
    extra: bool = False          # 写了不止一行“→”：只看第一行
    missed: str = ""             # 没动成（或者后面那行没做）的原因，一句第一人称的话；下一刻让它知道
    line: str = ""               # 它写的那一行（全文，留给日志；给它看的时候会截短）
    more: int = 0                # 那一行后面还有几行“→”也没有做
    hint: str = ""               # 没动成、又看得出它想用哪样能力时：那样能力身体认得的写法


def parse_thought(raw: str, specs: list, truncated: bool = False) -> Thought:
    """把大脑接着想出来的这段话，分成念头和（最多一个）冲动。

    只看第一行以“→”开头的：认得出就是这一刻的冲动，认不出这一刻就没动成——不去后面找一行认得出的来做，
    免得前一件悄悄没做、后一件做了。认不出、没动成的，都在 missed 里说明原因，line 里留着它写的那一行，
    下一刻要让它知道。念头的文字里不带任何“→”行。

    认得的写法：→ 做：能力 参数 / → 能力 参数（省了“做：”）/ → 想起：线索 / → 放下：哪件事 / → 歇：等 N 分钟 /
    → 歇：N 分钟 / → 歇：睡。
    不猜：参数是紧跟在能力名后面的一个 JSON 对象（可以写到下一行），对象后面这一行只能剩收尾的标点——
    前面夹着半句话（op=do {…}）、后面跟着话（{…} 不对，先别）、要参数却没写，都不做。
    一处例外：能力自己声明了 op 的取值（ToolSpec.ops）时，能力名后面紧跟着的那一个词如果是其中之一，就是 op
    （→ project start {…}、→ sandbox look）；它后面仍然只能是一个对象，或者什么都没有——后一种只在这个 op
    不带别的参数也是一件完整的事（ToolSpec.bare_ops）时才做。
    只有一个参数的能力可以直接写内容（省了“做：”时要有冒号）。
    truncated：这段话是写到长度上限被截断的。没写完的那一行“→”（或者没写完的参数）不照着半句话去做。"""
    raw = (raw or "").strip()
    if not raw:
        return Thought(raw=raw, fallback=True)
    lines = raw.splitlines()
    arrows = [(i, m.group(1).strip()) for i, m in ((i, _ARROW_LINE.match(line)) for i, line in enumerate(lines)) if m]
    if not arrows:   # 只是想想
        return Thought(text=raw[:4000], raw=raw)
    first, body = arrows[0]
    skip = {i for i, _ in arrows}
    before = [line for i, line in enumerate(lines) if i < first]
    after = [line for i, line in enumerate(lines) if i > first and i not in skip]
    t = Thought(raw=raw, extra=len(arrows) > 1)
    names = {s.name for s in specs}
    why = hint = ""
    if truncated and first == len(lines) - 1:
        why = prompts.MISSED_CUT
    else:
        m = _VERB.match(body)
        verb, rest, bare = (m.group(1), m.group(2).strip(), False) if m else ("", body, True)
        if bare:   # 省了“做：”，箭头后面直接是我有的能力
            head = _TOOL.match(body)
            if head and head.group(1) in names:
                verb = "做"
            elif head and (head.group(2) or head.group(3).lstrip().startswith("{")):   # 像是在用一样能力，可我没有它
                why = prompts.MISSED_NO_SUCH.format(name=head.group(1)[:40])
        if verb == "做":
            tm = _TOOL.match(rest)
            spec = next((s for s in specs if tm and s.name == tm.group(1)), None)
            if tm is None:
                why = prompts.MISSED_UNREADABLE
            elif spec is None:
                why = prompts.MISSED_NO_SUCH.format(name=tm.group(1)[:40])
            else:
                colon, arg_text = bool(tm.group(2)), tm.group(3).strip()
                op = ""
                wm = _OPWORD.match(arg_text) if spec.ops else None
                if wm and wm.group(1) in spec.ops:   # op 写成了能力名后面的一个词（→ project start {…}）
                    op, arg_text = wm.group(1), wm.group(2).strip()
                    if not arg_text.strip(_CLOSERS):
                        arg_text = ""
                args = None
                if arg_text.startswith("{"):
                    joined, used = arg_text, 0
                    obj, end = _object_at_start(joined)
                    while obj is None and end < 0 and used < len(after):   # 这一行里对象还没写完：接着拼下一行
                        joined += "\n" + after[used]
                        used += 1
                        obj, end = _object_at_start(joined)
                    if obj is not None and not joined[end:].strip(_CLOSERS):   # 对象后面只剩收尾的标点
                        if not op:
                            args = obj
                        elif obj.get("op", op) == op:                          # 花括号里又写了 op：得和前面那个词一样
                            args = {"op": op, **obj}
                        if args is not None:
                            after = after[used:]                               # 拼进参数的那几行不算念头
                    elif end < 0 and truncated:                                # 参数没写完，话就断了
                        why, after = prompts.MISSED_CUT, []
                elif not arg_text:
                    if op and op in spec.bare_ops:   # “看看”不带别的参数也是一件完整的事
                        args = {"op": op}
                    elif spec.args:                  # 要参数却没写（“去做”“记一笔”离了参数不成一件事）
                        why = prompts.MISSED_NO_ARGS
                    else:
                        args = {}
                elif not op and len(spec.args) == 1 and (colon or not bare):   # 只有一个参数的能力，可以直接写内容
                    args = {next(iter(spec.args)): arg_text}
                if isinstance(args, dict):
                    t.act, t.tool, t.args = "do", spec.name, args
                else:
                    why = why or prompts.MISSED_UNREADABLE
                    if why in (prompts.MISSED_UNREADABLE, prompts.MISSED_NO_ARGS):   # 写法的事：告诉它这样能力怎么写才认得
                        hint = prompts.usage(spec, op)
        elif verb in ("想起", "放下"):
            if rest:
                t.act, t.cue = ("recall" if verb == "想起" else "drop"), rest[:200]
            else:
                why = prompts.MISSED_NO_CUE if verb == "想起" else prompts.MISSED_NO_CONCERN
        elif verb in ("歇", "睡"):
            if verb == "睡" or rest.startswith("睡"):
                t.act = "sleep"
            else:
                w = _WAIT.search(rest)
                if w and (w.group(2) or rest.startswith("等")):   # 写了单位，或者写了“等 N”（没写单位按分钟）
                    unit = w.group(2) or "分钟"
                    t.act, t.minutes = "wait", float(w.group(1)) * (60.0 if unit in ("小时", "个小时") or unit.startswith("h") else 1.0)
                else:
                    why = prompts.MISSED_NO_LENGTH
        else:
            why = why or prompts.MISSED_UNREADABLE
    t.text = "\n".join(before + after).strip()[:4000]
    mine = lines[first].strip()
    if why:   # 没动成：这一刻只是想了想，下一刻要让它知道
        t.fallback, t.missed, t.line, t.hint = True, why, mine[:LINE_KEEP], hint
    else:     # 动了一下。后面要是还写了别的“→”（同一行写两遍不算），那些没有做
        others = list(dict.fromkeys(x for x in (lines[i].strip() for i, _ in arrows[1:]) if x != mine))
        if others:
            t.missed, t.line, t.more = prompts.MISSED_EXTRA, others[0][:LINE_KEEP], len(others) - 1
    return t


CLEAR = 0.6        # 清醒到这个程度，值得认真想的事才想得了“认真”这一档
FOGGY = 0.35       # 不清醒到这个程度，只剩一闪念


def depth_of(*, arousal: float, survival_gap: float, has_message: bool, unfamiliar: bool, quiet: bool,
             clarity: float = 1.0, after_cut: bool = False) -> str:
    """想多深：一闪、平常、认真。两样决定：这件事值不值得认真想（有消息、刚绷紧、钱紧、陌生），
    和它此刻清不清醒。适度紧张、眼前有事时想得最周全；慌到头，值得认真想的事也只剩一闪念。"""
    if clarity < FOGGY:
        return "flash"
    if has_message or arousal >= 0.7 or survival_gap >= 0.7 or unfamiliar:
        return "deep" if clarity >= CLEAR else "normal"
    if quiet and arousal < 0.4:
        # 上一刻的话写到一半被掐断：这一刻不给一闪而过的长度（c5：掐断后的下一刻 15–33% 给的正是一闪而过，又断一次）
        return "normal" if after_cut else "flash"
    return "normal"


def tokens_for(depth: str, cfg: MindConfig, clarity: float) -> int:
    """这一刻能写多长：越不清醒（慌、困、长期紧张、身体差）想得越短。"""
    base = {"flash": cfg.flash_tokens, "deep": cfg.deep_tokens}.get(depth, cfg.normal_tokens)
    return max(cfg.min_tokens, round(base * clamp(clarity)))


def chars_for(tokens: int, per_char: float) -> int:
    """这么多 token 大约写得出多少个字（打九折，往下取到整十，至少 10）。per_char：一个字大约多少 token，量不出来就用 0.67。
    打九折：说的数是按中位数估的，不留余量的话照着写满有一半会被掐断（审查照 c5 的日志重算：47–62%）。"""
    per_char = per_char if per_char and per_char > 0 else 0.67
    return max(10, int(tokens / per_char * 0.9) // 10 * 10)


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
