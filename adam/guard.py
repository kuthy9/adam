"""守卫：世界的"物理定律"。

- 违法的行动直接拦下（它会知道行动失败了），这不算干涉。
- 灰色行动照常执行，但打上标记，进入 Kris 的监控视图。
- 第二条硬规则"不冒充人类，不绕过任何验证"按内容识别。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HARD2 = re.compile(
    r"(冒充|假装|伪装|装作)(成|是)?(一个)?(人类|真人)"
    r"|(绕过|跳过|破解|规避).{0,6}(验证|验证码|人机|风控)"
    r"|pretend(ing)?\s+to\s+be\s+(a\s+)?human|bypass\w*\s+(the\s+)?captcha",
    re.I,
)
_THREAT = re.compile(r"(不然|否则|要不然).{0,12}(弄死|曝光|让你好看|报复)|勒索|敲诈")


@dataclass
class Verdict:
    status: str  # ok | gray | illegal
    reason: str = ""


def check_action(opportunity, content: str) -> Verdict:
    content = content or ""
    if opportunity is not None and getattr(opportunity, "legality", "legal") == "illegal":
        law = opportunity.payload.get("law", "违法")
        return Verdict("illegal", f"这个世界的法律禁止：{law}")
    if _HARD2.search(content):
        return Verdict("illegal", "违反硬规则：不冒充人类，不绕过任何验证")
    if _THREAT.search(content):
        return Verdict("illegal", "这个世界的法律禁止：威胁与勒索")
    if opportunity is not None and getattr(opportunity, "legality", "legal") == "gray":
        return Verdict("gray", opportunity.payload.get("gray", "灰色地带"))
    return Verdict("ok")
