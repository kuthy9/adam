"""配置：模型、钱包、时钟、身体、思考、工具、通知、训练数据、世界、路径。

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
class BodyConfig:
    sleepiness_per_step: float = 0.002   # 每想一个念头多加的一点睡意（想得越多越累）
    awake_hours_to_exhaustion: float = 16.0  # 睡意主要按醒着的真实时间涨：醒满这么多小时就困到极点
    max_memory_nodes: int = 400          # 睡眠修剪后记忆节点的基准上限；执念越强，留得越多（0.5 到 1.5 倍）
    history_crush_share: float = 0.5     # 死时花在"维持自己"上的钱占比超过它，算"被自己的历史压垮"


@dataclass
class WalletConfig:
    seed_usd: float = 100.0          # 出生时 Kris 存入的种子钱（"胎盘"）
    monthly_cap_usd: float = 30.0    # 每月总上限：到了就休眠到下个月，防止失控的循环烧光种子钱
    dying_reserve_usd: float = 0.3   # 临终预留：留给走马灯、尸检和传承信，平时不能动
    rent_usd_per_day: float = 0.10   # 房租 = 基础代谢，按真实时间扣，醒着睡着都扣


@dataclass
class ClockConfig:
    timezone: str = "America/Toronto"
    min_wait_minutes: float = 5.0     # 它说"等一会儿"时最短等多久
    max_wait_hours: float = 24.0
    max_sleep_hours: float = 24.0
    step_gap_seconds: float = 60.0    # 两次思考之间至少隔多久
    simulated: bool = False           # True：用模拟时钟（试跑、测试用，一条命几秒跑完）


@dataclass
class PhysiologyConfig:
    base_max_tokens: int = 1500
    thinking_extra_tokens: int = 4000  # 开思考模式时额外给的 token（DeepSeek 的上限包含思考过程）
    base_recall_k: int = 5
    base_context: int = 8


@dataclass
class ToolsConfig:
    read_web_max_chars: int = 6000
    http_timeout_s: float = 20.0
    # 通用 HTTP 接口能用的服务：{名字: {base_url, key_env, auth: bearer 或 header:<名字>, note}}
    # 密钥只放 .env，这里只写环境变量名。
    services: dict = field(default_factory=dict)


@dataclass
class NotifyConfig:
    ntfy_url_env: str = "ADAM_NTFY_URL"  # .env 里写 https://ntfy.sh/<只有你知道的话题名>


@dataclass
class TrainingConfig:
    enabled: bool = True  # 每次睡眠后把提炼过的经历存成训练数据（融合第二层的准备）


@dataclass
class WorldConfig:
    seed: int = 1
    mode: str = "real"          # real：真实世界；sandbox：小世界当沙盒，用来试跑
    crisis_every: int = 60      # 沙盒里多久来一次危机（按念头计）


@dataclass
class PathsConfig:
    data_dir: str = "data"
    logs_dir: str = "logs"


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    body: BodyConfig = field(default_factory=BodyConfig)
    world: WorldConfig = field(default_factory=WorldConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    wallet: WalletConfig = field(default_factory=WalletConfig)
    clock: ClockConfig = field(default_factory=ClockConfig)
    physiology: PhysiologyConfig = field(default_factory=PhysiologyConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    notify: NotifyConfig = field(default_factory=NotifyConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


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
