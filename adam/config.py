"""配置：大脑、钱包、时钟、身体、念头、记忆、自我、工具、通知、训练数据、世界、路径。

所有数值都可以在 config.yaml 里改；没写的项用这里的默认值。
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass, replace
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
    # 思考模式怎么开：auto（按地址判断）| none（这个大脑没有，或不想用）| deepseek | anthropic
    thinking_style: str = "auto"


@dataclass
class BodyConfig:
    # 0.3.6 起 22 / 11（原来 16 / 8）：原来照常过一天，晚上十点困意已经满了，中午前后就“想歇”、下午三点多脑子开始打折。
    # 清空和攒满还是 1 : 2，每天睡多久没变（居中的个体 8 小时；精力 0.35 的 8.8，0.65 的 7.2）。
    awake_hours_to_full: float = 22.0     # 醒满这么多小时，困意攒满
    sleep_hours_to_clear: float = 11.0    # 睡满这么多小时，困意清空
    can_sleep_at: float = 0.35            # 困意（醒了多久 + 昼夜）到这里才睡得着；0 = 躺下就能睡（0.3.5 以前）
    wake_when_rested: bool = True         # 困意清了就醒；False = 夜里一律睡到天亮（0.3.5 以前）
    collapse_after_hours: float = 4.0     # 困意满了还硬撑这么久，身体自己昏睡过去
    min_sleep_minutes: float = 20.0
    max_sleep_hours: float = 12.0
    consolidate_after_hours: float = 2.0  # 睡够这么久才整理记忆；更短的只是小睡
    history_crush_share: float = 0.5     # 死时花在"维持自己"上的钱占比超过它，算"被自己的历史压垮"


@dataclass
class WalletConfig:
    seed_usd: float = 100.0          # 出生时 Kris 存入的种子钱（"胎盘"）
    monthly_cap_usd: float = 30.0    # 每月总上限：到了就休眠到下个月，防止失控的循环烧光种子钱
    dying_reserve_usd: float = 0.3   # 临终预留：留给走马灯、尸检和传承信，平时不能动
    rent_usd_per_day: float = 0.10   # 房租 = 基础代谢，按真实时间扣，醒着睡着都扣
    life_cap_usd: float = 0.0        # 每条命调用大脑最多花多少真钱（它自己想的 + 世界那一侧的判定）；到了就结束这条命并留下报告。0 = 不设


@dataclass
class ClockConfig:
    timezone: str = "America/Toronto"
    min_wait_minutes: float = 5.0     # 它说"等一会儿"时最短等多久
    max_wait_hours: float = 24.0
    step_gap_seconds: float = 60.0    # 刚做完事，多久以后下一个念头（绷紧时最快一半，低落时最慢一倍半）
    simulated: bool = False           # True：用模拟时钟（试跑、测试用，一条命几秒跑完）。配真的大脑只能在沙盒里
    min_real_gap_seconds: float = 1.0  # 模拟时钟 + 真的大脑：两次调用大脑之间至少隔这么久（真实的秒）


@dataclass
class MindConfig:
    slots: int = 7                     # “此刻”默认装得下几样东西；唤起高时变少，平静时变多
    flash_tokens: int = 400            # 一闪而过的念头能写多长（200 时真的大脑有一半被掐断，“→”写在最后，最先丢）
    normal_tokens: int = 600
    deep_tokens: int = 1500            # 认真想的时候
    thinking_extra_tokens: int = 4000  # 大脑支持深度思考时，认真想额外给的 token
    tokens_per_char: float = 0.67      # 一个字大约多少 token：身体告诉它“这一刻写得出大约 N 个字”时用。c5（deepseek）量出来 0.67；
                                       # 每条命会按自己的大脑接着量（life.json 的 tokens_per_char），这个数只是起点
    min_tokens: int = 240              # 再慌、再困，一个念头至少能写这么长（要够写完一个念头加一行“→”）
    idle_min_minutes: float = 5.0      # 没事时两个念头最少隔多久（越不安越接近这个数；绷紧时再快一倍）
    idle_max_minutes: float = 30.0     # 没事、心里平静时最多隔多久


@dataclass
class MemoryConfig:
    fade_after_days: float = 3.0   # 这么多天以前、感觉不强烈的事件，细节会淡掉，只留在“这一天”里
    max_day_events: int = 25       # 一次睡眠最多整理这一天里的多少件事
    chapter_every_days: int = 7    # 大约多少天写一条“人生阶段”


@dataclass
class SelfConfig:
    max_values: int = 5     # 在乎的东西最多同时几条
    top_concerns: int = 3   # 一直在心里的心事取最热的几件


@dataclass
class ToolsConfig:
    read_web_max_chars: int = 6000
    http_timeout_s: float = 20.0
    # 通用 HTTP 接口能用的服务：{名字: {base_url, key_env, auth: bearer 或 header:<名字>, note}}
    # 密钥只放 .env，这里只写环境变量名。
    services: dict = field(default_factory=dict)
    offline: bool = False   # True：够不着外面的世界——不装读网页和通用 HTTP 接口。一批个体也照这个开关来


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
    crisis_every: int = 60      # 沙盒里多久来一次危机（按小时计）
    # 沙盒试跑单独的一组数，让钱真的会紧：不挣就慢慢撑不住；一天的活全接、六成付钱也挣不回房租（tests/test_world.py）。
    # 0.3.4 以前是 $5 和 $0.30（“认真做大致收支相抵”）：c3 的四条命每天挣 $0.37–0.75、花 $0.44–0.66，谁也没紧过。
    # 种子钱和房租一起提，出生那天钱够撑的天数和原来一样（九、十天），压力是慢慢来的。
    sandbox_seed_usd: float = 8.0
    sandbox_rent_usd_per_day: float = 0.60


@dataclass
class PathsConfig:
    data_dir: str = "data"
    logs_dir: str = "logs"
    desk: str = ""   # 账号窗口放在 data_dir 下的哪个子文件夹（空 = data_dir 本身）。一批个体有自己的窗口，不和别的命混在一起


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    body: BodyConfig = field(default_factory=BodyConfig)
    world: WorldConfig = field(default_factory=WorldConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    wallet: WalletConfig = field(default_factory=WalletConfig)
    clock: ClockConfig = field(default_factory=ClockConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    notify: NotifyConfig = field(default_factory=NotifyConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    mind: MindConfig = field(default_factory=MindConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    self_: SelfConfig = field(default_factory=SelfConfig)   # config.yaml 里写 self:
    brain: str = ""                               # 现在用哪个大脑；空 = llm 那一段
    brains: dict = field(default_factory=dict)    # 另外登记的大脑：{名字: 和 llm 一样的那些项}


_YAML_KEYS = {"self_": "self"}
PROVIDERS = ("mock", "anthropic", "openai")


def _apply(obj, data: dict) -> None:
    for f in fields(obj):
        key = _YAML_KEYS.get(f.name, f.name)
        if key not in data:
            continue
        current = getattr(obj, f.name)
        value = data[key]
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


def effective_wallet(cfg: Config) -> WalletConfig:
    """这条命实际用的钱包参数：沙盒试跑有自己的种子钱和房租，其余照 wallet 那一段。
    模拟时钟下不用每月上限：模拟的一个月几分钟就过完，它管不住真钱，还会让这条命“休眠”到一个不会自己到来的下个月。
    模拟时钟下管真钱的是每条命的上限（life_cap_usd）。"""
    w = cfg.wallet
    if cfg.world.mode == "sandbox":
        w = replace(w, seed_usd=cfg.world.sandbox_seed_usd, rent_usd_per_day=cfg.world.sandbox_rent_usd_per_day)
    if cfg.clock.simulated:
        w = replace(w, monthly_cap_usd=float("inf"))
    return w


def brain_names(cfg: Config) -> list[str]:
    return ["default"] + [str(k) for k in cfg.brains]


def brain_config(cfg: Config, name: str | None = None) -> LLMConfig:
    """按名字取一个大脑的配置。空名或 default = llm 那一段；没登记过、或者登记得不完整的名字抛 KeyError。

    另外登记的大脑不能靠默认值：没写提供方会悄悄变成模拟大脑；没写密钥变量会把默认的那把密钥发到别人的地址。"""
    name = cfg.brain if name is None else name
    if name in ("", "default"):
        return cfg.llm
    raw = cfg.brains.get(name) if isinstance(cfg.brains, dict) else None
    if not isinstance(raw, dict):
        raise KeyError(f"{name}（配置里没有这个大脑）")
    provider = str(raw.get("provider") or "").strip()
    if provider not in PROVIDERS:
        raise KeyError(f"{name}（provider 要写 {'、'.join(PROVIDERS)} 之一）")
    if provider != "mock" and not str(raw.get("api_key_env") or "").strip():
        raise KeyError(f"{name}（要写 api_key_env：这个大脑自己的密钥放在 .env 的哪个变量里）")
    out = LLMConfig()
    _apply(out, raw)
    return out
