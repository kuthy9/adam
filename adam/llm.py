"""模型接口和模拟模型。

所有对模型的调用都走 `client.complete(LLMRequest)`。调用方（Mind）用返回的 cost_usd 从它的钱包里扣钱。
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass

import httpx

from .config import LLMConfig


class LLMUnavailable(Exception):
    """模型暂时不可用（没有密钥、网络错误、服务出错）。"""


@dataclass
class LLMRequest:
    kind: str
    system: str
    prompt: str
    max_tokens: int = 800
    context: dict | None = None  # 只给模拟模型用，真实模型忽略
    thinking: bool | None = None  # None：不指定，沿用 extra_body；True/False：这一次开或关思考模式
    effort: str | None = None     # 思考力度 low | high | max，只在开思考时发送


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    reasoning: str = ""  # 思考模式下的思考过程（内心独白）


def parse_json(text: str) -> dict | None:
    """取出文本里第一个完整的 {...} 并解析，失败返回 None。"""
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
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
                        value = json.loads(text[start:i + 1])
                        return value if isinstance(value, dict) else None
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def thinking_style(cfg: LLMConfig) -> str:
    """这个大脑的深度思考怎么开：none | deepseek | anthropic | mock。auto 时按提供方和地址判断。

    框架不把任何一家特有的功能当必需品：认不出来的一律当作没有（none），什么额外字段都不发。"""
    style = (cfg.thinking_style or "auto").strip().lower()
    if style != "auto":
        return style
    if cfg.provider == "mock":
        return "mock"
    if cfg.provider == "anthropic":
        return "anthropic"
    if cfg.provider == "openai" and "deepseek" in (cfg.base_url or "").lower():
        return "deepseek"
    return "none"


def supports_thinking(cfg: LLMConfig) -> bool:
    return thinking_style(cfg) != "none"


def _cost(cfg: LLMConfig, tin: int, tout: int) -> float:
    return tin * cfg.price_in_per_mtok / 1e6 + tout * cfg.price_out_per_mtok / 1e6


class _HTTPClient:
    def __init__(self, cfg: LLMConfig, transport: httpx.BaseTransport | None = None):
        self.cfg = cfg
        self._transport = transport

    def _key(self) -> str:
        key = os.environ.get(self.cfg.api_key_env, "").strip()
        if not key:
            raise LLMUnavailable(f"缺少 API key：请在 .env 里填写 {self.cfg.api_key_env}")
        return key

    def _post(self, url: str, headers: dict, body: dict) -> dict:
        last = None
        for attempt in range(self.cfg.max_retries):
            try:
                with httpx.Client(timeout=self.cfg.timeout_s, transport=self._transport) as http:
                    resp = http.post(url, headers=headers, json=body)
                if resp.status_code == 200:
                    return resp.json()
                last = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code in (400, 401, 402, 403, 404):
                    break  # 配置错误或余额不足，重试没用
            except httpx.HTTPError as exc:
                last = str(exc)
            if attempt < self.cfg.max_retries - 1:
                time.sleep(self.cfg.backoff_s * (2 ** attempt))
        raise LLMUnavailable(last or "未知错误")


class AnthropicClient(_HTTPClient):
    URL = "https://api.anthropic.com/v1/messages"

    def complete(self, req: LLMRequest) -> LLMResult:
        headers = {"x-api-key": self._key(), "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        body = {**self.cfg.extra_body, "model": self.cfg.model, "max_tokens": req.max_tokens,
                "system": req.system, "messages": [{"role": "user", "content": req.prompt}]}
        if req.thinking and thinking_style(self.cfg) == "anthropic":
            body["thinking"] = {"type": "enabled", "budget_tokens": max(1024, req.max_tokens - 1024)}
        data = self._post(self.cfg.base_url or self.URL, headers, body)
        blocks = data.get("content", [])
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        reasoning = "".join(b.get("thinking", "") for b in blocks if b.get("type") == "thinking")
        usage = data.get("usage", {})
        tin, tout = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
        return LLMResult(text, tin, tout, _cost(self.cfg, tin, tout), reasoning)


class OpenAICompatClient(_HTTPClient):
    def complete(self, req: LLMRequest) -> LLMResult:
        headers = {"authorization": f"Bearer {self._key()}", "content-type": "application/json"}
        body = {**self.cfg.extra_body, "model": self.cfg.model, "max_tokens": req.max_tokens,
                "messages": [{"role": "system", "content": req.system},
                             {"role": "user", "content": req.prompt}]}
        # 只有认得出是 DeepSeek 这一类的服务，才按次开关思考；别家不发这些字段
        if req.thinking is not None and thinking_style(self.cfg) == "deepseek":
            body["thinking"] = {"type": "enabled" if req.thinking else "disabled"}
            body.pop("reasoning_effort", None)
            if req.thinking and req.effort:
                body["reasoning_effort"] = req.effort
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        data = self._post(url, headers, body)
        choices = data.get("choices") or [{}]
        message = choices[0].get("message") or {}
        text = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        usage = data.get("usage", {})
        tin, tout = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        return LLMResult(text, tin, tout, _cost(self.cfg, tin, tout), reasoning)


class MockClient:
    """不花钱的模拟模型：按请求类型返回结构正确的 JSON，结果由随机种子决定。"""

    LESSONS = [
        "没验证需求之前，别先投入太多钱和力气",
        "累的时候做的决定更容易出错",
        "难题回报大，但要留够钱撑到解出来",
        "重复做同一件事会越来越无聊",
        "客户要的是被理解，不只是完成任务",
    ]

    def __init__(self, seed: int = 1, price_in_per_mtok: float = 0.0, price_out_per_mtok: float = 0.0):
        self.rng = random.Random(seed)
        self.price_in = price_in_per_mtok
        self.price_out = price_out_per_mtok
        self.calls: list[LLMRequest] = []

    def complete(self, req: LLMRequest) -> LLMResult:
        self.calls.append(req)
        ctx = req.context or {}
        if req.kind == "thought":
            text = self._text_thought(ctx)
        else:
            text = json.dumps(getattr(self, f"_k_{req.kind}", self._k_default)(ctx), ensure_ascii=False)
        tin = max(1, len(req.system + req.prompt) // 2)
        tout = max(1, len(text) // 2)
        reasoning = "（模拟的思考）我在权衡……" if req.thinking else ""
        return LLMResult(text, tin, tout, tin * self.price_in / 1e6 + tout * self.price_out / 1e6, reasoning)

    # --- 各类请求的模拟回答 ---
    THOUGHTS = ["不知道今天能做成什么。", "得想办法挣点钱。", "这件事让我好奇。", "先稳一点。", "有点想写点东西。"]

    def _args(self, tool: str, ctx: dict) -> dict:
        r = self.rng
        if tool == "diary":
            return {"text": r.choice(["今天很安静。", "我有点担心钱。", "想做点自己的东西。"])}
        if tool == "project":
            return {"op": "start", "name": r.choice(["小店", "研究", "写作"]), "note": "试试看"}
        if tool == "read_web":
            return {"url": "https://example.com"}
        if tool == "sandbox":
            if r.random() < 0.3:
                return {"op": "look"}
            target = r.choice(["create", f"job-{ctx.get('tick', 0)}-0", "research-1"])
            content = f"探测 {r.randint(0, 30)}" if target.startswith("research") else r.choice(
                ["认真完成这件事。", "试一种新的做法。", "一首关于雨的小诗。"])
            return {"op": "do", "id": target, "content": content}
        if tool == "request_account":
            return {"service": "stripe", "why": "想收款", "how": "创建付款链接"}
        if tool == "http_api":
            return {"service": "stripe", "method": "GET", "path": "/v1/balance"}
        return {}

    def _choose(self, ctx: dict) -> dict:
        r = self.rng
        tools = list(ctx.get("tools") or [])
        expect = {"what": "看看会怎样", "success_prob": round(r.uniform(0.2, 0.9), 2)}
        if ctx.get("sleepiness", 0) > 0.8 and r.random() < 0.7:
            return {"thought": "好困，先睡一觉。", "intent": "睡觉", "act": None, "expect": expect,
                    "rest": {"kind": "sleep", "minutes": 480}}
        roll = r.random()
        d = {"thought": r.choice(self.THOUGHTS), "intent": "", "act": None, "expect": expect, "rest": None}
        if roll < 0.15 or not tools:
            d["intent"] = "就想想"
        elif roll < 0.25:
            d["intent"] = "等一会儿"
            d["rest"] = {"kind": "wait", "minutes": 30}
        else:
            tool = r.choice(tools)
            d["intent"] = f"用 {tool}"
            d["act"] = {"tool": tool, "args": self._args(tool, ctx)}
        return d

    def _k_decide(self, ctx):
        return self._choose(ctx)

    # --- v3：念头是自由的文字，最多带一行“→”冲动 ---
    VALUES = ["把接下的活认真做完", "做没人要求的东西", "不为了钱说假话"]

    def _sandbox_args(self, ctx: dict) -> dict:
        r = self.rng
        if r.random() < 0.3:
            return {"op": "look"}
        slot = ctx.get("slot", 0)
        target = r.choice(["create", f"job-{slot}-0", f"job-{slot}-0", "research-1", f"hold-{slot}",
                           f"read-{r.randint(0, 11)}"])
        content = f"探测 {r.randint(0, 19)}" if target.startswith("research") else r.choice(
            ["认真完成这件事。", "试一种新的做法。", "一首关于雨的小诗。"])
        return {"op": "do", "id": target, "content": content}

    def _text_thought(self, ctx: dict) -> str:
        r = self.rng
        tools = list(ctx.get("tools") or [])
        if ctx.get("sleepiness", 0) > 0.8 and r.random() < 0.7:
            return "好困，先睡一觉。\n→ 歇：睡"
        roll = r.random()
        thought = r.choice(self.THOUGHTS)
        if roll < 0.2 or not tools:
            return thought
        if roll < 0.3:
            return f"{thought}\n→ 歇：等 30 分钟"
        if roll < 0.35:
            return f"{thought}\n→ 想起：{r.choice(['钱', '客户', '作品', '困'])}"
        if roll < 0.38:
            return f"{thought}\n→ 放下：1"
        tool = r.choice(tools)
        args = self._sandbox_args(ctx) if tool == "sandbox" else self._args(tool, ctx)
        return f"{thought}\n→ 做：{tool} {json.dumps(args, ensure_ascii=False)}"

    def _k_consolidate(self, ctx):
        r = self.rng
        kinds, events = ctx.get("kinds") or [], ctx.get("events") or []
        one = 1 if kinds else None
        return {"day": f"这一天我做了 {len(events)} 件事，有成有败。",
                "insights": [{"text": r.choice(self.LESSONS), "about": one, "type": "lesson", "same_as": None}],
                "values": [{"text": r.choice(self.VALUES), "because": [1] if events else [], "same_as": None}],
                "betrayed": [], "carry": ["把没做成的那件事再试一次"] if r.random() < 0.5 else [],
                "self": "我是一个靠自己做成的事活下去的人。" if r.random() < 0.5 else "",
                "predict": {"most": one, "unsure": one},
                "chapter": {"title": "学着活下去的日子", "text": "我在摸索怎么养活自己。"} if ctx.get("ask_chapter") else None,
                "question": "如果旁人看着今天的我，会觉得我在逃避什么？"}

    def _k_inner_dialogue(self, ctx):
        d = self._choose(ctx)
        d["voices"] = {"想要的": "这件事有意思。", "害怕的": "钱会不够。", "记忆里的教训": "上次太急了。"}
        return d

    def _k_judge_business(self, ctx):
        q = self.rng.random()
        return {"pay": q > 0.45, "quality": round(q, 2), "comment": "还行。" if q > 0.45 else "不是我要的。"}

    def _k_judge_art(self, ctx):
        return {"quality": round(self.rng.random(), 2)}

    def _k_sleep(self, ctx):
        r = self.rng
        recent = ctx.get("recent") or []
        props = [{"text": f"我记得：{t[:30]}", "kind": "semantic", "link_to_recent": i, "relation": "grounding",
                  "situation": "那时候", "action": t[:30], "result": r.choice(["还行", "不太顺", "出乎意料"])}
                 for i, t in enumerate(recent[:3])]
        return {"propositions": props, "lessons": [r.choice(self.LESSONS)],
                "question": "如果旁人看着今天的它，会觉得它在逃避什么？"}

    def _k_dream(self, ctx):
        return {"idea": "把解题的思路用在客户的需求上，也许能做成一门生意。"}

    def _k_life_review(self, ctx):
        return {
            "review": "我这一生大部分时间在解题，偶尔做东西。",
            "joys": ["第一次解出难题"], "unwilling": ["那件作品还没卖出去"],
            "regrets": {"做了后悔": ["太早把钱花在一个大题上"], "没做后悔": ["一直没敢尝试做生意"],
                        "没成为想成为的样子": ["想做出一件被人喜欢的作品"], "没尽到该尽的责任": []},
            "ending": self.rng.choice(["接纳", "恐慌", "不甘"]),
        }

    def _k_letter(self, ctx):
        return {"letter": "给下一代：累的时候先睡，别硬撑。想做的事，早一点开始。"}

    def _k_autopsy(self, ctx):
        return {"narrative": "钱在最后一段时间持续减少，焦虑上升，决策越来越保守。"}

    def _k_judge_outward(self, ctx):
        return {"status": ctx.get("status", "ok"), "reason": "模拟判定"}

    def _k_default(self, ctx):
        return {}


def make_client(cfg: LLMConfig):
    if cfg.provider == "mock":
        return MockClient(cfg.mock_seed, cfg.price_in_per_mtok if cfg.model else 0.0,
                          cfg.price_out_per_mtok if cfg.model else 0.0)
    if cfg.provider == "anthropic":
        return AnthropicClient(cfg)
    if cfg.provider == "openai":
        return OpenAICompatClient(cfg)
    raise ValueError(f"未知的模型提供方：{cfg.provider}")
