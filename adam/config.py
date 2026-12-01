"""配置：模型、预算、能量、世界、路径。

所有数值都可以在 config.yaml 里改；没写的项用这里的默认值。
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass
class LLMConfig:
    provider: str = "mock"          # mock | anthropic | openai（任何兼容 OpenAI 格式的服务）
    model: str = ""
    base_url: str = ""              # openai 兼容服务的地址，例如 https://api.deepseek.com
    api_key_env: str = "ADAM_API_KEY"
    price_in_per_mtok: float = 1.0  # 每百万输入 token 的美元价格，请按官网填写
    price_out_per_mtok: float = 5.0  # 每百万输出 token 的美元价格，请按官网填写
    timeout_s: float = 60.0
    max_retries: int = 3
    backoff_s: float = 5.0
    mock_seed: int = 1
    # 原样附加到每个请求里的额外参数（不能覆盖 model、max_tokens、消息）。
    # 例如 DeepSeek 默认开思考模式，思考 token 会挤占输出上限，关掉：{"thinking": {"type": "disabled"}}
    extra_body: dict = field(default_factory=dict)


@dataclass
class BudgetConfig:
    per_life_usd: float = 5.0       # 每条命的真实花费上限
    per_month_usd: float = 20.0     # 每月的真实花费上限
    dying_reserve_usd: float = 0.3  # 留给临终走马灯、尸检和传承信的钱，平时不能动


@dataclass
class EnergyConfig:
    birth_energy: float = 100.0
    reserve_energy: float = 5.0          # 临终能量，平时不能动用
    basal_awake: float = 1.0             # 醒着时每回合的基础代谢
    basal_asleep: float = 0.3            # 睡着时每回合的基础代谢
    per_memory_node: float = 0.0015      # 记忆就是体重：每个记忆节点每回合的代谢
    per_1k_tokens: float = 0.4           # 思考耗能：每 1000 个 token 消耗的能量
    sleepiness_per_tick: float = 0.02    # 醒着时每回合增加的睡意
    sleep_ticks: int = 6                 # 一次睡眠占用的回合数
    inner_dialogue_threshold: float = 3.0  # 思考成本达到这个值时，算重要决定
    max_memory_nodes: int = 400          # 睡眠修剪后记忆节点的基准上限；执念越强，留得越多（0.5 到 1.5 倍）
    history_crush_share: float = 0.5     # 死亡时记忆代谢占比超过它，算"被自己的历史压垮"


@dataclass
class WorldConfig:
    seed: int = 1
    tick_seconds: float = 0.0   # 每回合之间真实等待的秒数，用真实模型时可以放慢
    crisis_every: int = 60
    max_ticks_per_run: int = 100000


@dataclass
class PathsConfig:
    data_dir: str = "data"
    logs_dir: str = "logs"


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    world: WorldConfig = field(default_factory=WorldConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


def _apply(obj, data: dict) -> None:
    for f in fields(obj):
        if f.name not in data:
            continue
        current = getattr(obj, f.name)
        value = data[f.name]
        if value is None:  # 写了键却没填值：保持默认值
            continue
        if is_dataclass(current) and isinstance(value, dict):
            _apply(current, value)
        else:
            setattr(obj, f.name, type(current)(value) if current is not None else value)


def load_config(path: str | Path | None) -> Config:
    cfg = Config()
    if path and Path(path).is_file():
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        _apply(cfg, data)
    return cfg
