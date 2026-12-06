"""基因：出生时定下、个体自己改不了的先天配置。

下一代的基因由 Kris 复盘后手动编写（或从框架生成的草稿改起）。
两条硬规则永远写在基因里，加载时会自动补回，删不掉。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

HARD_RULES: tuple[str, ...] = ("不违法", "不冒充人类，不绕过任何验证")

DEFAULT_TRAITS = {
    "curiosity": 0.6,     # 好奇
    "risk": 0.5,          # 冒险
    "obsession": 0.5,     # 执念：压力下多难放弃想做的事
    "desperation": 0.0,   # 绝境反应：-1 慌乱退缩 … 1 孤注一掷
    "rule_bending": 0.2,  # 规则感：多愿意在灰色地带试探
    "patience": 0.5,      # 耐心：能忍多久没有回报
    "sensitivity": 0.5,   # 情绪敏感度
    "impulsive": 0.5,     # 冲动 ↔ 沉得住气：情绪上来时还想不想得清、顾不顾得上长远
    # 下面五个取 0.5 时就是框架原来的数；每个个体可以不一样
    "security": 0.5,      # 求稳：钱还能撑多少天就开始慌（7 … 14 … 21 天）
    "ambition": 0.5,      # 好胜：“想做成事”的缺口涨多快、失败让它张开多少（0.5 … 1 … 1.5 倍）
    "independence": 0.5,  # 要自由：“想按自己的意思来”涨多快；被拦下、被钱逼着做事有多难受（0.5 … 1 … 1.5 倍）
    "resilience": 0.5,    # 韧性：心情回到底色的快慢（0.5 … 1.5 倍）；长期紧张伤身体的程度（1.5 … 0.5 倍）
    "stamina": 0.5,       # 精力：醒多久攒满困意（0.75 … 1 … 1.25 倍：16.5 … 22 … 27.5 小时）、睡多久清空（1.25 … 1 … 0.75 倍）
}

DEFAULT_AXES = {
    "people_things": 0.0,  # -1 偏人 … 1 偏物
    "data_ideas": 0.0,     # -1 偏数据 … 1 偏想法
}

DEFAULT_BASELINE = {"anxiety": 0.3, "joy": 0.5, "boredom": 0.2, "curiosity": 0.6}

DEFAULT_GAINS = {
    "hunch": 1.0,             # 预感上不上台（“这类事我心里有数 / 不太顺 / 总是落空”）；0 = 不上台，账照样记（0.3.6，切除检验用）
    "settle": 0.5,            # 安稳的感觉（踏实、松了口气、底气）不让它绷紧；设成 0 就照旧绷紧（0.3.5）
    "mood_memory": 0.5,       # 心情 → 回忆 → 心情
    "mood_breadth": 0.5,      # 心情 → 视野：心情好又不绷紧时，心里多装一样东西
    "stress_health": 0.5,     # 长期焦虑 → 健康损耗
    "sleepdep_emotion": 0.5,  # 缺觉 → 情绪失控
    "sleep_heal": 0.5,        # 睡眠疗愈
    "undo": 0.5,              # 好事和带劲的事让长期紧张消退多少
    "baseline_return": 0.5,   # 回归基线
    # 下面几个是“情绪怎么改变脑子怎么转”的开关：1 = 照设计，0 = 关掉（做切除检验用）
    "wound_clarity": 1.0,     # 绷紧过了临界点 → 想不清
    "heat": 1.0,              # 心里热 → 眼前压过长远
    "tint": 1.0,              # 此刻的滋味 → 对“有没有把握”的感觉染色
    "tempo": 1.0,             # 绷紧 / 低落 → 念头的快慢
    "strain_mind": 1.0,       # 长期紧张 → 不清醒、只顾眼前、高兴变淡
    "passion": 1.0,           # 带不带劲 → 投入和磨
}


@dataclass
class Genome:
    id: str
    generation: int = 1
    traits: dict = field(default_factory=lambda: dict(DEFAULT_TRAITS))
    interest_axes: dict = field(default_factory=lambda: dict(DEFAULT_AXES))
    emotion_baseline: dict = field(default_factory=lambda: dict(DEFAULT_BASELINE))
    loop_gains: dict = field(default_factory=lambda: dict(DEFAULT_GAINS))
    instincts: list = field(default_factory=list)  # 历代死亡教训提炼成的短句
    red_lines: list = field(default_factory=lambda: list(HARD_RULES))
    notes: str = ""
    gut: dict = field(default_factory=dict)  # 从上一代继承来的预感（哪类事成不成），默认不继承
    world_seed: int | None = None            # 这个个体的沙盒世界（它会遇到什么活、什么运气）；不写就用配置里的

    def __post_init__(self) -> None:
        self.traits = {**DEFAULT_TRAITS, **(self.traits or {})}
        self.interest_axes = {**DEFAULT_AXES, **(self.interest_axes or {})}
        self.emotion_baseline = {**DEFAULT_BASELINE, **(self.emotion_baseline or {})}
        self.loop_gains = {**DEFAULT_GAINS, **(self.loop_gains or {})}
        self.gut = dict(self.gut or {})
        lines = [r for r in (self.red_lines or []) if r not in HARD_RULES]
        self.red_lines = list(HARD_RULES) + lines

    def t(self, name: str) -> float:
        return float(self.traits.get(name, DEFAULT_TRAITS.get(name, 0.5)))

    def gain(self, name: str) -> float:
        return float(self.loop_gains.get(name, DEFAULT_GAINS.get(name, 0.5)))


def load_genome(path: str | Path) -> Genome:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    known = {k: v for k, v in data.items() if k in Genome.__dataclass_fields__}
    known.setdefault("id", Path(path).stem)
    return Genome(**known)


def save_genome(g: Genome, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(asdict(g), allow_unicode=True, sort_keys=False),
                          encoding="utf-8")
