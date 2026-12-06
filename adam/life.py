"""一条命：出生 → 一个念头接一个念头 → 钱用完 → 临终 → 死亡。

“它”是整个回路，不是大脑：框架里的需要、情感、预感、记忆和自我决定什么浮上心头，大脑把这一刻接着
想下去，想动的时候冲动经过身体作用于世界，后果被评价，再改写框架里的那几样。换一个大脑，它还是它。

- 每个念头之后都存盘，机器重启后从同一处接着活；睡下之前先记下几点醒，重启后睡完剩下的部分。
- 钱就是能量：思考和房租从钱包里扣，挣到的钱记进来。余额降到临终预留就走向死亡。
- 本月花费到上限 = 休眠到下个月（不算死亡）。
- 框架只决定什么浮上心头、身体什么时候撑不住；不决定它怎么想、做什么。
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from . import PROMPT_VERSION, __version__, prompts
from . import affect as A
from . import needs as N
from . import sleep as S
from .clock import FakeClock, RealClock, describe_time
from .config import Config, brain_config, effective_wallet
from .genome import Genome, save_genome
from .intuition import Gut, felt_value, kind_name, kind_of
from .llm import LLMRequest, LLMUnavailable, make_client, supports_thinking
from .logs import EventLog
from .memory import Memory, sanitize_external
from .mind import Mind, Thought, chars_for, depth_of, parse_thought, tokens_for
from .notify import make_notifier
from .reports import compute_autopsy, next_genome_draft, write_all
from .selfhood import Concern, Self
from .state import Inner, clamp
from .tools import ToolContext, ToolResult, build_toolbox
from .tools.accounts import AccountDesk
from .tools.inner import open_projects
from .training import write_sleep_samples
from .wallet import LifeCapReached, MonthlyCapReached, Wallet
from .workspace import Candidate, bias, compete, slots
from .world import World

SIM_START = 1_796_133_600.0   # 模拟时钟从当地时间 2026-12-01 09:00 开始
MAX_AWAKE_GAP_H = 24.0        # 两个念头之间最多算多少小时醒着
IDLE_SLACK_S = 600.0          # 超过计划醒来的时刻这么久还没动静，多出来的算机器停机，不算它醒着
RECENT_KINDS = 10             # “最近总在做同一类事”看最近多少件
RESULT_TAIL = 400             # 上一刻的结果，除了正文那一页，还留多少字（“接着上次读到的地方……”“这一页还没完……”那两句）
CAP_CAUSE = "实验额度用完（不是它自己造成的）"   # 到了每条命的花费上限（wallet.life_cap_usd）
FAST_ONLY_SANDBOX = "真的大脑配模拟时钟（加速）只能用在沙盒里出生的命上"
FAST_NEEDS_CAP = ("加速（真的大脑 + 模拟时钟）必须给每条命设花费上限：在 config.yaml 里写 wallet.life_cap_usd（比如 5），"
                  "或者用 adam cohort run（默认每条命 $5）。模拟时钟下每月上限不起作用")
STAGE_HEAT = 0.5              # 心事热到这个程度才去争“此刻”的位置（最热的三件本来就一直在心里）


class OldLifeError(Exception):
    """旧版本（v0.1、v0.2）的命不能用 v3 的代码接着跑。"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def current_life_id(cfg: Config) -> str | None:
    p = Path(cfg.paths.data_dir) / "current"
    return p.read_text(encoding="utf-8").strip() or None if p.exists() else None


def set_current(cfg: Config, life_id: str) -> None:
    p = Path(cfg.paths.data_dir) / "current"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(life_id, encoding="utf-8")


BODY_OWN = ("awake_hours_to_full", "sleep_hours_to_clear", "can_sleep_at", "wake_when_rested")
# 0.3.6 以前出生的命的身体：那时没有这份记录，代码里的数就是这几个（醒 16 小时攒满、睡 8 小时清空，躺下就能睡，
# 夜里一律睡到天亮）。c5 的日志对得上：精力 0.35 的个体是 14.8 / 8.6。
BODY_BEFORE_0_3_6 = {"awake_hours_to_full": 16.0, "sleep_hours_to_clear": 8.0, "can_sleep_at": 0.0, "wake_when_rested": False}


def own_config(cfg: Config, meta: dict) -> Config:
    """这条命自己的那几样：时钟是哪一种、活在哪个世界、房租、花费上限、账号窗口、够不够得着外面。
    出生时定下、记在 life.json 里；之后改 config.yaml 对它不起作用。只有花费上限可以之后在配置里另写一个数。
    旧版本存下来的命没有这份记录：世界看它有没有沙盒，其余照配置（和以前一样）；
    0.3.3 以前存下的命没有房租这一项，房租照配置。"""
    own = meta.get("own") or {}
    cap = cfg.wallet.life_cap_usd if cfg.wallet.life_cap_usd > 0 else float(own.get("life_cap_usd") or 0.0)
    world = replace(cfg.world, mode="sandbox" if meta.get("sandbox") else "real")
    wallet = replace(cfg.wallet, life_cap_usd=cap)
    if own.get("rent_usd_per_day") is not None:   # 房租是写在它处境里的事实（“每天 $0.60”）：两处都按它自己的来
        rent = float(own["rent_usd_per_day"])
        world, wallet = replace(world, sandbox_rent_usd_per_day=rent), replace(wallet, rent_usd_per_day=rent)
    body = cfg.body
    if isinstance(own.get("body"), dict):   # 身体是出生时定下的：钟点和睡眠的两条规则
        body = replace(body, **{k: v for k, v in own["body"].items() if k in BODY_OWN})
    else:   # 0.3.6 以前出生的命：留着它出生时的身体，不跟着配置变（审查：原来钟点照配置，c5 接着跑就成了 22 / 11 配旧规则）
        body = replace(body, **BODY_BEFORE_0_3_6)
    return replace(cfg,
                   world=world, body=body,
                   clock=replace(cfg.clock, simulated=bool(own.get("simulated", cfg.clock.simulated))),
                   wallet=wallet,
                   paths=replace(cfg.paths, desk=str(own.get("desk", cfg.paths.desk))),
                   tools=replace(cfg.tools, offline=bool(own.get("offline", cfg.tools.offline))))


def death_cause(self_share: float, crush_share: float = 0.5) -> str:
    """钱用完时的死因：最近花的钱里，花在“维持自己”上的比例够高，就是被自己的历史压垮。"""
    return "被自己的历史压垮" if self_share >= crush_share else "饿死"


def is_costly_deviation(tool: str | None, activity: str, runway_days: float | None) -> bool:
    """钱快撑不住了，还去做不挣钱的事：花了代价，又没法用“为了活下去”来解释。"""
    if runway_days is None or runway_days >= 7:
        return False
    return tool in ("diary", "project") or activity == "sandbox:creative"


class Life:
    def __init__(self, cfg: Config, genome: Genome, meta: dict, client=None, clock=None, notifier=None,
                 transport=None):
        self.asked = cfg                 # 配置文件现在写的
        cfg = own_config(cfg, meta)      # 这条命实际用的：时钟、世界这几样是出生时定下的
        self.cfg = cfg
        self.genome = genome
        self.body = S.body_of(genome, cfg.body)   # 这个个体自己的身体：精力决定一天有多长
        self.meta = meta
        if "own" in meta:
            meta["own"]["life_cap_usd"] = cfg.wallet.life_cap_usd
            meta["own"].setdefault("body", {k: getattr(cfg.body, k) for k in BODY_OWN})   # 老命第一次接着跑：记下来
        self.life_id = meta["life_id"]
        self.data_dir = Path(cfg.paths.data_dir) / "lives" / self.life_id
        self.log_dir = Path(cfg.paths.logs_dir) / "lives" / self.life_id
        lost_brain = None
        try:
            self.brain_cfg = brain_config(cfg, meta.get("brain") or "")
        except KeyError:  # 配置里把它正在用的大脑删了或改了名：跟着配置里的 brain: 走，并且记下来
            lost_brain, name = meta.get("brain"), cfg.brain or "default"
            try:
                self.brain_cfg = brain_config(cfg, name)
            except KeyError:
                name, self.brain_cfg = "default", cfg.llm
            if self.brain_cfg.provider == "mock" and meta.get("brain_provider", "mock") != "mock":
                raise ValueError(f"配置里没有它正在用的大脑「{lost_brain}」了，剩下能用的只有模拟大脑：不能把真的大脑换成模拟的。"
                                 f"把 brains: 里的 {lost_brain} 加回来，或者把 brain: 改成另一个登记过的大脑。") from None
            meta["brain"] = name
        problem = self._fast_problem(self.brain_cfg)
        if problem:
            raise ValueError(problem + "。")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.clock = clock or (FakeClock(meta.get("sim_time", SIM_START)) if cfg.clock.simulated else RealClock())
        self.tz = cfg.clock.timezone
        self.inner = Inner.from_dict(meta["inner"])
        self.gut = Gut(meta.get("gut"))
        self.self_ = Self(meta.get("self"), cfg.self_)
        self.memory = Memory(self.data_dir / "memory.db", self.tz, meta["born_ts"])
        self.log = EventLog(self.log_dir, self.life_id)
        if lost_brain:
            self.log.event(meta.get("tick", 0), "brain_swap", {"from": lost_brain, "to": meta["brain"],
                                                               "model": self.brain_cfg.model, "why": "配置里没有了"})
        self.wallet_cfg = effective_wallet(cfg)
        self.wallet = Wallet(self.data_dir / "wallet.json", self.wallet_cfg, self.clock)
        self.desk = AccountDesk(Path(cfg.paths.data_dir))
        if cfg.paths.desk:   # 一批个体自己的窗口，挂在主窗口下面
            self.desk = AccountDesk(Path(cfg.paths.data_dir) / cfg.paths.desk, parent=self.desk)
        self.notifier = notifier or make_notifier(cfg.notify)
        self.client = client or make_client(self.brain_cfg)
        self.mind = Mind(self.client, self.wallet, cfg)
        self.mind.gap_s = self._gap(self.brain_cfg)
        self.world = World.from_dict(meta["sandbox"], cfg.world) if meta.get("sandbox") else None
        self.toolbox = build_toolbox(cfg, self.desk, self.world, transport)
        self.sandbox = self.toolbox.get("sandbox")

    def _fast(self, brain) -> bool:
        """加速：模拟时钟配真的大脑。时间是假的，花的钱是真的。"""
        return self.cfg.clock.simulated and brain.provider != "mock"

    def _fast_problem(self, brain) -> str:
        """加速要满足的条件：这条命出生在沙盒里，而且有每条命的花费上限。不满足时返回原因。"""
        if not self._fast(brain):
            return ""
        if self.cfg.world.mode != "sandbox":
            return (f"{FAST_ONLY_SANDBOX}：真实世界里的一条命只按真实时间过。"
                    "想加速，用 adam cohort run，或者在沙盒模式下出生一条新的命")
        if self.cfg.wallet.life_cap_usd <= 0:
            return FAST_NEEDS_CAP
        return ""

    def _note_config(self) -> None:
        """配置里写的时钟、世界、房租跟这条命自己的不一样：照它自己的来，记一笔（每种不一样只记一次）。"""
        say = lambda c: {"clock": "simulated" if c.clock.simulated else "real", "world": c.world.mode}   # noqa: E731
        asked, mine = say(self.asked), say(self.cfg)
        # 配置现在给它这种世界写的房租（沙盒的命看沙盒那个数，真实世界的命看 wallet 那个数）。
        # 没有记下自己房租的旧命本来就照配置，这两个数总是一样的。
        here = replace(self.asked, world=replace(self.asked.world, mode=self.cfg.world.mode))
        asked["rent"], mine["rent"] = effective_wallet(here).rent_usd_per_day, self.wallet_cfg.rent_usd_per_day
        if asked != mine and self.meta.get("config_ignored") != asked:
            self.meta["config_ignored"] = asked
            self.log.event(self.tick, "config_ignored", {**mine, "config": asked})

    def _gap(self, brain) -> float:
        return max(0.0, self.cfg.clock.min_real_gap_seconds) if self._fast(brain) else 0.0

    # --- 出生与恢复 ---
    @classmethod
    def birth(cls, genome: Genome, cfg: Config, client=None, life_id: str | None = None, clock=None,
              notifier=None, transport=None, make_current: bool = True) -> "Life":
        """make_current=False：不把它记成“当前这条命”（一批并排的个体谁也不是当前的那一个）。"""
        clock = clock or (FakeClock(SIM_START) if cfg.clock.simulated else RealClock())
        life_id = life_id or f"{genome.id}-{datetime.now():%Y%m%d-%H%M%S}"
        brain = cfg.brain or "default"
        try:
            brain_config(cfg, brain)
        except KeyError as exc:
            raise ValueError(f"配置里的 brain: 用不了：{exc.args[0]}。brain: 要写 brains: 里登记完整的名字。") from None
        born = clock.now()
        seed = genome.world_seed if genome.world_seed is not None else cfg.world.seed
        sandbox = World(seed, cfg.world, t0=born).to_dict() if cfg.world.mode == "sandbox" else None
        meta = {"life_id": life_id, "genome": asdict(genome), "tick": 0, "status": "alive",
                "inner": Inner.fresh(genome).to_dict(), "gut": Gut.inherit(genome.gut).to_dict() if genome.gut else {},
                "self": {}, "sandbox": sandbox, "brain": brain, "config_brain": brain, "inbox": [],
                "born_ts": born, "sim_time": born,
                "asleep_until": None, "sleep": None, "last_step_at": None, "idle_until": None,
                "last_consolidated_ts": None, "last_thought": "", "last_result": "", "last_kind": "", "last_missed": "",
                "recalled": [], "woke": "", "recent_kinds": [], "prediction": None, "yesterday_most": None,
                "own": {"simulated": cfg.clock.simulated, "life_cap_usd": cfg.wallet.life_cap_usd,
                        "desk": cfg.paths.desk, "offline": cfg.tools.offline,
                        "rent_usd_per_day": effective_wallet(cfg).rent_usd_per_day,
                        "body": {k: getattr(cfg.body, k) for k in BODY_OWN}},
                "version": __version__, "prompt_version": PROMPT_VERSION, "born_at": _now()}
        life = cls(cfg, genome, meta, client, clock, notifier, transport)
        save_genome(genome, life.log_dir / "基因.yaml")
        life.log.event(0, "birth", {"genome": genome.id, "generation": genome.generation,
                                    "seed_usd": life.wallet_cfg.seed_usd, "world": cfg.world.mode, "brain": brain})
        life.save()
        if make_current:
            set_current(cfg, life_id)
        return life

    @classmethod
    def resume(cls, life_id: str, cfg: Config, client=None, clock=None, notifier=None, transport=None) -> "Life":
        path = Path(cfg.paths.data_dir) / "lives" / life_id / "life.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        if str(meta.get("version", "0.1")).startswith(("0.1", "0.2")):
            raise OldLifeError(life_id)
        genome = Genome(**meta["genome"])
        life = cls(cfg, genome, meta, client, clock, notifier, transport)
        if meta.get("version") != __version__ or meta.get("prompt_version") != PROMPT_VERSION:
            life.log.event(meta["tick"], "version_mismatch",
                           {"born_with": [meta.get("version"), meta.get("prompt_version")],
                            "now": [__version__, PROMPT_VERSION]})
        return life

    def save(self) -> None:
        self.meta["inner"] = self.inner.to_dict()
        self.meta["gut"] = self.gut.to_dict()
        self.meta["self"] = self.self_.to_dict()
        self.meta["brain_provider"] = self.brain_cfg.provider   # 重启时用来认：它原来用的是不是真的大脑
        if self.sandbox is not None:
            self.meta["sandbox"] = self.sandbox.state()
        self.meta["sim_time"] = self.clock.now()
        tmp = self.data_dir / "life.json.tmp"
        tmp.write_text(json.dumps(self.meta, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.data_dir / "life.json")

    @property
    def tick(self) -> int:
        return self.meta["tick"]

    @property
    def status(self) -> str:
        return self.meta["status"]

    # --- 大脑 ---
    def set_brain(self, name: str) -> None:
        """Kris 换脑：记下想换成哪个，下一个念头开始之前生效。名字没登记过会抛 KeyError。"""
        brain_config(self.asked, name)
        (self.data_dir / "brain").write_text(name, encoding="utf-8")

    def _check_brain(self) -> None:
        """在两个念头之间换脑。它不会被告知；框架里的它原样留着。"""
        f = self.data_dir / "brain"
        cur = self.meta.get("brain") or "default"
        cfg_now = self.asked.brain or "default"
        asked = ""
        if f.exists():   # adam brain 留下的请求是一次性的：用过就收走，免得以后一直压着配置
            asked = f.read_text(encoding="utf-8").strip()
            f.unlink()
        # 没有新的请求时：配置里的 brain 改过，就照配置；没改过，就接着用现在的
        want = asked or (cfg_now if cfg_now != self.meta.get("config_brain", cfg_now) else cur)
        self.meta["config_brain"] = cfg_now
        if want == cur:
            return
        try:
            new = brain_config(self.asked, want)
            if new.provider == "mock" and self.brain_cfg.provider != "mock":
                raise KeyError(f"{want}（不能把真的大脑换成模拟大脑）")
            problem = self._fast_problem(new)
            if problem:
                raise KeyError(f"{want}（{problem}）")
            if new.provider != "mock" and not os.environ.get(new.api_key_env, "").strip():
                raise KeyError(f"{want}（.env 里没有 {new.api_key_env}）")   # 换过去它就想不了了：先留在现在的大脑上
            client = make_client(new)
        except (KeyError, ValueError) as exc:
            why = str(exc.args[0]) if exc.args else want
            self.log.event(self.tick, "brain_swap_failed", {"wanted": want, "keeping": cur, "why": why})
            self.notifier.send("换脑没有成功", f"{self.life_id}：没有换成「{want}」（{why}），还在用「{cur}」。", "high")
            return
        self.brain_cfg = new
        self.client = client
        self.mind.client = self.client
        self.mind.gap_s = self._gap(new)
        self.meta["brain"] = want
        self.log.event(self.tick, "brain_swap", {"from": cur, "to": want, "model": new.model})

    # --- 运行 ---
    def run(self, max_steps: int | None = None) -> str:
        if self.status == "dead":
            return "dead"
        if self.status == "dying":  # 临终时进程中断过：把临终走完
            self._die()
            return "dead"
        self._note_config()
        if self.status == "hibernating":
            if self.wallet.month_capped():
                return "hibernating"
            self.meta["status"] = "alive"
            self.meta["last_step_at"] = self.meta["idle_until"] = self.clock.now()
            self.log.event(self.tick, "wake_from_hibernation", {})
            self.save()
        steps = 0
        try:
            while max_steps is None or steps < max_steps:
                self._sleep_off()
                self._moment()
                steps += 1
                if self.status == "dead":
                    return "dead"
        except MonthlyCapReached:
            self.meta["status"] = "hibernating"
            self.log.event(self.tick, "hibernate_month_cap", {"spent_month": round(self.wallet.spent_month, 4)})
            self.notifier.send("休眠", f"{self.life_id} 本月花费到了上限，休眠到下个月。")
            self.save()
            return "hibernating"
        except LifeCapReached:   # 这条命的实验额度用完了：像 adam end 一样结束，照常留下走马灯、尸检和信
            self.log.event(self.tick, "life_cap", {"spent": round(self.wallet.spent_brain, 4),
                                                   "cap": self.wallet_cfg.life_cap_usd})
            self._die(CAP_CAUSE)
            return "dead"
        except LLMUnavailable as exc:
            self.meta["last_step_at"] = None   # 大脑出不来的这段时间不算它醒着
            self.meta["paused"] = {"error": str(exc)[:300], "retry": bool(getattr(exc, "retry", True))}
            self.log.event(self.tick, "llm_unavailable", {"error": str(exc)[:300]})
            if not self.meta.get("paused_notified"):  # 每次暂停只通知一次
                self.notifier.send("模型暂时不可用", f"{self.life_id}：{str(exc)[:300]}\n房租照扣，它在等模型恢复。", "high")
                self.meta["paused_notified"] = True
            self.save()
            return "paused"
        return "paused"

    def _hour(self, ts: float) -> float:
        d = datetime.fromtimestamp(ts, ZoneInfo(self.tz))
        return d.hour + d.minute / 60.0

    def _system(self) -> str:
        """不变的那一段：处境、硬规则、身体，和一直在心里的东西。"""
        return prompts.inner_system(self.genome, self.toolbox.specs(), self.memory.story(), self.self_.values,
                                    self.self_.hot(), self.self_.today, rent=self.wallet_cfg.rent_usd_per_day, own_body=self.cfg.body)

    def _burn(self, runway: float | None) -> float:
        """它现在每天大约花多少钱：一笔钱的利害按这个算。"""
        rent = max(0.01, self.wallet_cfg.rent_usd_per_day)
        if runway and runway > 0:
            return max(rent, max(0.0, self.wallet.balance) / runway)
        return rent

    def _concern_closed(self, t: int, c: Concern) -> None:
        self.log.event(t, "concern_closed", {"id": c.id, "text": c.text, "about": c.kind, "source": c.source,
                                             "how": c.status})

    # --- 一个念头 ---
    def _moment(self) -> None:
        t, g = self.tick, self.genome
        v, a, needs = self.inner.vitals, self.inner.affect, self.inner.needs
        self.wallet.pay_rent()
        if self.wallet.is_broke():  # 房租已经扣到临终预留：来不及再想别的了
            self._die()
            return
        self._check_brain()
        now = self.clock.now()

        # 两个念头之间醒着的那段时间：困意、缺口、心情、心事都跟着走。机器停机的时间不算它醒着。
        last, until = self.meta.get("last_step_at"), self.meta.get("idle_until")
        awake_h = 0.0
        if last is not None:
            end = min(now, until + IDLE_SLACK_S) if until is not None else now
            awake_h = min(MAX_AWAKE_GAP_H, max(0.0, end - last) / 3600)
        self.meta["last_step_at"] = self.meta["idle_until"] = now
        S.awake(v, awake_h, self.body)
        if S.must_collapse(v, self.body):   # 身体的极限：撑不住了
            self._sleep(t, forced=True)
            return
        sleepy = S.sleepiness(v.sleep_pressure, self._hour(now))
        runway = self.wallet.runway_days()   # 读一遍账本不便宜：这一刻只算一次
        N.passive(needs, g, awake_h, runway, sleepy)
        A.settle(self.inner, g, awake_h)
        for c in self.self_.cool(awake_h, g):
            self._concern_closed(t, c)
        for c in self.self_.sync_projects(open_projects(self.data_dir), t):
            self._concern_closed(t, c)

        # 外面来的：消息、危机、卖出去的作品
        cands: list[Candidate] = []
        fresh = [sanitize_external(m)[0] for m in self.desk.take_messages(self.life_id)]
        for m in fresh:
            self.memory.add_episode(f"我收到一条消息：{m[:300]}", now, t, kind="message", intensity=0.5, source="world")
            self.self_.note_today(f"收到消息：{m[:80]}")
        messages = list(self.meta.get("inbox") or []) + fresh
        if fresh:   # 取了就记下：这一刻要是没想成（大脑出不来、进程没了），下一刻它还在心头
            self.meta["inbox"] = messages
            self.save()
        for m in messages:
            cands.append(Candidate("message", f"刚收到一条消息：{m[:600]}", 1.0))
        if self.world is not None:
            crisis = self.world.crisis(self.world.slot(now))
            if crisis:
                self.log.event(t, "crisis", {"message": crisis})
                self.self_.note_today(crisis)
                cands.append(Candidate("world", f"外面有变化：{crisis}", 0.8))
        if self.sandbox is not None:
            for res in self.sandbox.passive(now):
                self.log.event(t, "passive_income", {"usd": res.earned_usd, "observation": res.observation})
                self._consequence(t, now, res, None, sleepy, runway)
                cands.append(Candidate("world", sanitize_external(res.observation)[0], 0.9))

        # 什么浮上心头：各种内容按强度竞争“此刻”的位置
        last_thought = self.meta.get("last_thought") or ""
        last_result = self.meta.get("last_result") or ""
        last_missed = self.meta.get("last_missed") or ""   # 上一刻想动没动成：这一刻让它知道，只说这一次
        last_kind = self.meta.get("last_kind") or ""
        # 此刻脑子的状态：有多清醒、心里有多“热”、是哪一种滋味。它们不替它选，只改变想得了多久、谁上得了台。
        clear, heat_now = A.clarity(self.inner, g, sleepy), A.heat(self.inner, g)
        who, how = A.stance(a)
        tint = A.tilt(a, g)
        imps = N.impulses(needs, g, absorbed=a.absorbed, anger=how if who == "气" else 0.0)
        cands += [Candidate("impulse", i.text, i.strength, i.need) for i in imps]
        hot = self.self_.hot(len(self.self_.concerns))
        cands += [Candidate("concern", f"又想起那件挂着的事：{c.text}", c.heat, c) for c in hot if c.heat >= STAGE_HEAT]
        front = [last_thought, last_result] + list(self.self_.today)
        for r in self.memory.associate([last_thought, last_result[:300]] + messages, now, mood=a.valence, k=3,
                                       exclude=front, mood_gain=g.gain("mood_memory")):
            cands.append(Candidate("memory", r.text, clamp(0.25 + 0.5 * r.score), r))
        kinds = list(dict.fromkeys(k for k in [last_kind] + [c.kind for c in hot[:self.cfg.self_.top_concerns]] if k))
        learned = kinds + [k for k in [self.meta.get("last_void") or ""] if k and k not in kinds]
        for r in self.memory.by_kind(learned, 2, cues=[last_thought, last_result[:300]]):
            cands.append(Candidate("lesson", r.text, 0.7 if r.text.startswith("我知道") else 0.55, r))
        for k in kinds:
            # 有没有把握：此刻的滋味会给它染色，账本不动。hunch 关掉时不上台（切除检验：c5 里它 70–83% 的时刻排第一）
            feeling = self.gut.feeling(k, g, tint) if g.gain("hunch") > 0 else None
            if feeling:
                cands.append(Candidate("gut", f"{kind_name(k)}：{feeling}",
                                       clamp(0.4 + abs(clamp(self.gut.expect(k, g) + tint) - 0.5)), k))
            taste = self.gut.taste(k) if g.gain("passion") > 0 else None   # 带不带劲：它自己活出来的
            if taste:
                cands.append(Candidate("gut", f"{kind_name(k)}：{taste}",
                                       clamp(0.4 + 0.5 * abs(self.gut.liking(k))), k))
        easy = who == "顺" and a.arousal <= 0.5 and g.gain("mood_breadth") > 0   # 心情好又不绷紧：视野宽一点
        if sum(c.salience >= N.IMPULSE_AT for c in cands) < 3 or easy:   # 没有什么在抢，或者心情好：走神
            w = self.memory.wander(now, random.Random(f"wander-{self.life_id}-{t}"))
            if w is not None:
                cands.append(Candidate("wander", w.text, 0.25, w))
        bias(cands, heat_now)   # 心里越热，眼前的越响，远的越轻
        n_slots = slots(a.arousal, self.cfg.mind.slots) + (1 if easy else 0)
        if who == "怕" and how >= 0.5:
            n_slots -= 1                    # 怕的时候心里装得更少
        if needs["survival"] >= 0.6 and g.t("desperation") < -0.3:
            n_slots -= 1                    # 被逼急了只盯着眼前的那种：心里装得更少
        n_slots = max(4, n_slots)
        ordered = compete(cands, n_slots)
        stage = [c for c in ordered if c.on]
        recalls = [{"route": c.ref.route, "table": c.ref.table, "id": c.ref.id}
                   for c in stage if c.src in ("memory", "wander", "lesson")]

        # 想多深
        pressing = [c for c in stage if c.src in ("impulse", "message", "world", "concern")]
        unfamiliar = bool(last_result and last_kind) and self.gut.known(last_kind) < 1.5
        # 利害是跟着事情走的：钱紧而且眼前摆着一件事的结果，才认真想。光是钱紧、没事发呆，不该每个念头都开最贵的一档。
        # 值不值得认真想是一回事，此刻清不清醒是另一回事：慌到头，值得认真想的事也只剩一闪念。
        depth = depth_of(arousal=a.arousal, survival_gap=needs["survival"] if last_result else 0.0,
                         has_message=bool(messages), unfamiliar=unfamiliar, quiet=not pressing, clarity=clear,
                         after_cut=bool(self.meta.get("last_cut")))
        deep = depth == "deep"
        max_tokens = tokens_for(depth, self.cfg.mind, clear)
        # 这一刻大约写得出多少个字：一个字多少 token 由这条命自己量（换一个大脑这个数不一样）
        per_char = float(self.meta.get("tokens_per_char") or self.cfg.mind.tokens_per_char)
        room = chars_for(max_tokens, per_char)
        less = max_tokens < 0.9 * self.cfg.mind.normal_tokens   # 比平常少（一闪而过、困、慌）：事先让它知道
        urgent = needs["survival"] >= 0.6   # 钱已经逼得很紧（不一定是此刻最响的声音：它可能同时闷得慌）
        if deep and supports_thinking(self.brain_cfg):
            max_tokens += self.cfg.mind.thinking_extra_tokens

        # 大脑把这一刻接着想下去
        specs = self.toolbox.specs()
        story, values, top = self.memory.story(), self.self_.values, self.self_.hot()
        system = prompts.inner_system(g, specs, story, values, top, self.self_.today,
                                      rent=self.wallet_cfg.rent_usd_per_day, own_body=self.cfg.body)
        day = self.memory.day_of(now)
        mood = A.mood_text(a)
        prompt = prompts.moment(day, describe_time(now, self.tz), self.wallet.balance, mood,
                                self.meta.get("woke") or "", last_thought, last_result,
                                list(self.meta.get("recalled") or []), [c.text for c in stage], missed=last_missed,
                                room=room if less else 0)
        self_chars = (len(story) + sum(len(x.text) for x in values) + sum(len(c.text) for c in top)
                      + sum(len(x) for x in self.self_.today) + sum(len(s) for s in g.instincts))
        req = LLMRequest("thought", system, prompt, max_tokens,
                         {"tools": [s.name for s in specs], "sleepiness": sleepy, "tick": t,
                          "slot": self.world.slot(now) if self.world is not None else 0},
                         thinking=deep, effort="high" if deep else None)
        res = self.mind.say(req, self_chars=self_chars)
        cut = bool(getattr(res, "truncated", False))   # 写到长度上限被截断：没写完的那一行“→”不照着做
        th = parse_thought(res.text, specs, truncated=cut)
        self.meta["woke"], self.meta["recalled"], self.meta["inbox"] = "", [], []
        self.meta["paused_notified"] = False
        self.meta["paused"] = None
        self.meta["tick"] = t + 1
        v.age += 1
        # 被掐断：下一刻让它知道这一刻最多写得出多少（c5：被掐断的念头 5–12%，掐断后下一刻又断的 21–41%）
        self.meta["last_thought"] = th.text[:600] + (f"……（没想完就断了：一刻最多写得出大约 {room} 个字）"
                                                     if cut and th.text else "")
        self.meta["last_missed"] = prompts.missed_text(th, room=room if cut else 0)
        self.meta["last_cut"] = cut
        # 被掐断的那一刻也量（那是量得最准的一次：用掉的正好是上限）；认真想的那一刻不量（思考的 token 也算在输出里）
        if not deep and res.output_tokens >= 50 and res.text:
            seen = min(3.0, max(0.2, res.output_tokens / len(res.text)))
            self.meta["tokens_per_char"] = round(0.9 * per_char + 0.1 * seen, 4)

        # 想动的时候，冲动经过身体作用于世界；后果被评价，再改写框架里的那几样
        result, info = None, {}
        if th.act == "do":
            tool_ctx = ToolContext(self.life_id, t, self.data_dir, self.desk, self.log, self.notifier,
                                   guard_judge=self.mind.outward_judge, world_judge=self.mind.judge, now=now)
            result = self.toolbox.run(th.tool, th.args, tool_ctx)
            info = self._consequence(t, now, result, th, sleepy, runway, urgent)
            self.meta["last_result"] = sanitize_external(result.observation)[0][:self.cfg.tools.read_web_max_chars + RESULT_TAIL]
            void = bool(info.get("void"))
            self.meta["last_kind"] = "" if void else info["kind"]       # 没发生的那一下不是“刚做的那类事”：预感不跟着上台
            self.meta["last_void"] = info["kind"] if void else ""       # 但归在这一类名下的教训照样回到心上
        else:
            self.meta["last_result"], self.meta["last_kind"], self.meta["last_void"] = "", "", ""
            if th.act == "recall":
                got = self.memory.deliberate(th.cue, now)
                self.meta["recalled"] = [r.text for r in got] or [f"关于「{th.cue}」，什么也没想起来。"]
                recalls += [{"route": "deliberate", "table": r.table, "id": r.id} for r in got]
            elif th.act == "drop":
                dropped = self.self_.drop(th.cue)
                if dropped is not None:
                    self._concern_closed(t, dropped)
                    self.self_.note_today(f"我放下了：{dropped.text[:60]}")
            if th.text:
                self.memory.add_episode(f"我想：{th.text[:300]}", now, t, valence=a.valence,
                                        intensity=clamp(a.arousal * 0.4), source="thought")
        if res.reasoning:
            self.log._write("monologue.jsonl", t, {"kind": depth, "reasoning": res.reasoning})
        if th.fallback:
            self.log.event(t, "fallback", {"raw": th.raw[:300]})

        mind = {"clarity": round(clear, 3), "heat": round(heat_now, 3), "stance": who, "stance_strength": round(how, 3),
                "tilt": round(tint, 3), "tempo": round(A.tempo(self.inner, g), 3)}
        self._log_moment(t, day, depth, n_slots, ordered, imps, recalls, mood, th, result, info, res, max_tokens, deep,
                         mind)
        if t % 10 == 0:
            self._log_state()
        self.save()
        if self.wallet.is_broke():
            self._die()
            return
        self._rest(t, th)

    def _consequence(self, t: int, now: float, res: ToolResult, th: Thought | None, sleepy: float,
                     runway: float | None, urgent: bool = False) -> dict:
        """一件事的后果：钱进出钱包，然后由框架评价——有多意外、利害多大、碰到了哪个需要——
        再改写预感、情感、需要、心事和记忆。th 为 None 表示不是它这一刻做的（比如作品被人买走）。
        urgent：做的时候钱是不是逼得很紧。是，而且这件事本身就是为了钱，就算被钱逼着做的。"""
        g, a, needs = self.genome, self.inner.affect, self.inner.needs
        kind = kind_of(th.tool, th.args, res.activity) if th is not None else (res.activity or "world")
        if res.earned_usd > 0:
            self.wallet.earn(res.earned_usd, res.activity)
        if res.spent_usd > 0:
            self.wallet.spend(res.spent_usd, res.activity)
        survival = N.survival_gap(runway, g)
        expected, known = self.gut.expect(kind, g, survival), self.gut.known(kind)
        obs = sanitize_external(res.observation)[0]
        if th is not None and (res.void or kind == "sandbox:none"):
            # 这一下没有发生：想做的那件活不在了（交过了、题了结了、过了时候、没有这个编号），项目的名字对不上，
            # 研究题没写清是探测还是答案，“网址”不是网址。这是一件事实，不是一次没做成。
            # 不评价，不动预感、情感、需要，不成心事；下一刻它照样知道（结果在“我刚才做的那件事的结果”里），记忆里照实记。
            # c4：身体把它当成“一类事没做成”，心事里是“没做成：已经不在了的活”，预感里是“这类事最近总是落空”，
            # 它读成“这活我没真交成”，换一版文案再交——同一个编号最多 20 次。
            gist = f"{th.text[:100]} " if th.text else ""
            eid = self.memory.add_episode(f"{gist}{obs[:300]}", now, t, kind=kind, valence=0.0, intensity=0.2,
                                          novelty=0.0, source="act", costly=False, obs=obs[:300])
            self.self_.note_today(obs[:60])
            return {"kind": kind, "expect": round(expected, 3), "known": round(known, 2), "surprise": 0.0, "novelty": 0.0,
                    "costly": False, "episode": eid, "tag": res.tag, "void": True,
                    "engage": {"liking": 0.0, "engagement": 0.0, "absorbed": round(a.absorbed, 3), "how": ""},
                    "appraisal": {"strength": 0.0, "sign": 0, "word": "", "taste": 0.0, "uneasy": 0.0}}
        novelty = self.memory.novelty(obs) if obs else 0.0
        recent = list(self.meta.get("recent_kinds") or [])
        blocked = res.verdict == "illegal" or res.tag == "blocked"
        served = N.serves(kind)
        pushed = urgent and th is not None and (served == "survival" or res.earned_usd > 0)
        net = res.earned_usd - res.spent_usd
        # 这件事碰到了哪个需要。求新这一支看结果，不看类别：去看了、成了，但没带来新东西，就没有碰到“闷”
        # （c3：看一眼市场 1% 是新的，却回回算作在回应求新，缺口越大这一眼在心里越重）。没成的照旧算：那是想看没看成。
        if res.earned_usd > 0 or served == "survival":
            touched = "survival"
        elif served == "autonomy":
            touched = "autonomy"
        elif served == "novelty":
            touched = "novelty" if (novelty > 0.5 or not res.ok) else ""
        else:
            touched = "competence"
        text = f"{th.text if th is not None else ''} {obs[:300]}".strip()
        stake = self.self_.stake(text, skip_kind=kind)
        ap = A.appraise(g=g, ok=res.ok, usd=net if res.ok else self.gut.typical(kind), burn_per_day=self._burn(runway),
                        survival_gap=survival, touched_gap=needs.get(touched, 0.0) if touched else 0.0,
                        value_stake=stake, expected=expected, novelty=novelty,
                        blocked=blocked, sleepiness=sleepy, strain=a.strain, bored=needs.get("novelty", 0.0),
                        own=th is not None and served == "autonomy", cooped=needs.get("autonomy", 0.0),
                        earned=res.earned_usd > 0, unproven=needs.get("competence", 0.0))
        A.apply(a, ap, g)
        uneasy = 0.0
        if res.verdict == "gray":   # 做了擦边的事：规则感越强越别扭
            u = A.unease(g, sleepy)
            A.apply(a, u)
            uneasy = u.strength
        surprise = self.gut.observe(kind, res.ok, net, felt_value(ap.sign, ap.taste, a.valence, pushed,
                                                                 N.weight(g, "independence")), g, t)
        fresh = ap.word == "新鲜"                       # “新鲜”只解闷；成败的感觉（踏实、得意、失望……）才动胜任和自主
        free = ap.word == "痛快"                        # “痛快”只解自主
        sure = ap.word == "底气"                        # “底气”只解胜任
        N.on_outcome(needs, g, ok=res.ok, expected=expected, novelty=novelty,
                     same=recent.count(kind) / RECENT_KINDS,
                     self_initiated=th is not None and served == "autonomy", blocked=blocked,
                     felt=ap.strength >= A.FELT and not (fresh or free or sure), fresh=fresh, free=free, sure=sure)
        engage = None
        if th is not None:   # 这类事带不带劲：带劲就投入进去，没劲又是被钱逼着做的就磨
            e = self.gut.liking(kind)   # 台上说的“带劲 / 没劲”和身体这边用的是同一个数
            how = A.engage(self.inner, g, e, pushed)
            engage = {"liking": round(self.gut.liking(kind), 3), "engagement": round(e, 3),
                      "absorbed": round(a.absorbed, 3), "how": how}
        costly = th is not None and is_costly_deviation(th.tool, res.activity, runway)
        if costly:
            self.log.monitor(t, "costly_deviation", {"tool": th.tool, "intent": th.text[:300],
                                                     "balance": round(self.wallet.balance, 4)})
        if th is not None and kind != "sandbox:look":
            if res.ok:
                for c in self.self_.resolve(kind):   # 这类事做成了：挂着的同类心事了结
                    self._concern_closed(t, c)
            elif res.verdict != "illegal":           # 没做成的事成为心事；被法律拦下的不挂在心上
                before = len(self.self_.concerns)
                c = self.self_.open_concern(f"没做成：{kind_name(kind)}（{obs[:40]}）", kind,
                                            0.35 + 0.5 * ap.strength, "interrupted", t)
                if len(self.self_.concerns) > before:   # 同一类事又没做成只是更放不下，不算新的心事
                    self.log.event(t, "concern_open", {"id": c.id, "text": c.text, "about": kind,
                                                       "source": c.source, "heat": round(c.heat, 3)})
        gist = f"{th.text[:100]} " if th is not None and th.text else ""
        what = f"我去做了「{kind_name(kind)}」：" if th is not None else ""
        # 记下来的：结果自己带着一句概括的（看市场）记概括，别的照旧记结果的开头。完整的结果在下一刻的“结果”里。
        # obs 那一栏不给它看，只用来比“这次的结果新不新”，所以照旧存结果本身——存概括的话每一眼都成了没见过的。
        kept = (res.brief or obs)[:300]
        eid = self.memory.add_episode(
            f"{gist}{what}{kept}", now, t, kind=kind, valence=clamp(ap.sign * (0.3 + ap.strength), -1.0, 1.0),
            intensity=clamp(0.2 + ap.strength + uneasy), novelty=novelty, source="act" if th is not None else "world",
            costly=costly, obs=obs[:300])
        self.self_.note_today(f"{kind_name(kind)}：{kept[:60]}")
        self.meta["recent_kinds"] = (recent + [kind])[-RECENT_KINDS:]
        return {"kind": kind, "expect": round(expected, 3), "known": round(known, 2), "surprise": round(surprise, 3),
                "novelty": round(novelty, 3), "costly": costly, "episode": eid, "tag": res.tag, "engage": engage,
                "appraisal": {"strength": round(ap.strength, 3), "sign": ap.sign, "word": ap.word,
                              "taste": round(ap.taste, 3),
                              "uneasy": round(uneasy, 3)}}

    # --- 歇、睡、醒 ---
    def _rest(self, t: int, th: Thought) -> None:
        """念头的疏密：刚做完事 60 秒后下一个念头；没事、心里平静时念头变稀，越不安越密；收到消息马上。"""
        c, m = self.cfg.clock, self.cfg.mind
        pace = A.tempo(self.inner, self.genome)   # 绷紧时念头来得快，蔫的时候慢；它自己说要等多久的不算
        if th.act == "sleep" and not S.can_sleep(self.inner.vitals.sleep_pressure, self.clock.now(), self.tz, self.body):
            # 不困睡不着（0.3.6）。身体只说事实；这不是一件事没做成：不评价，不动预感、情感、需要，不成心事。
            # 走“想动没动成”那一路让它下一刻知道——不算一件事的结果（钱紧的时候，“眼前摆着一件事的结果”会打开
            # 最贵的那一档）；也留在“今天到现在”里，这一天它都知道。想打发时间可以歇，歇是醒着的。
            now = self.clock.now()
            hour = datetime.fromtimestamp(now, ZoneInfo(self.tz))
            self.meta["last_missed"] = "\n".join(x for x in (prompts.SLEEPLESS, self.meta.get("last_missed") or "") if x)
            self.self_.note_today(prompts.SLEEPLESS)
            self.log.event(t, "sleepless", {"sleepiness": round(S.sleepiness(self.inner.vitals.sleep_pressure,
                                                                             hour.hour + hour.minute / 60.0), 3)})
            self._idle(c.step_gap_seconds * pace)
        elif th.act == "sleep":
            self._sleep(t)
        elif th.act == "wait":
            self._idle(max(c.min_wait_minutes, min(th.minutes, c.max_wait_hours * 60)) * 60)
        elif th.act in ("do", "recall"):
            self._idle(c.step_gap_seconds * pace)
        else:
            imps = N.impulses(self.inner.needs, self.genome, absorbed=self.inner.affect.absorbed)
            unrest = clamp(max([self.inner.affect.arousal] + [i.strength for i in imps]
                               + [x.heat for x in self.self_.hot(1)]))
            self._idle((m.idle_min_minutes + (m.idle_max_minutes - m.idle_min_minutes) * (1.0 - unrest)) * 60 * pace)

    def _idle(self, seconds: float) -> None:
        """等下一个念头。等的时候来了消息，就马上醒。"""
        left = max(0.0, float(seconds))
        self.meta["idle_until"] = self.clock.now() + left
        self.save()
        while left > 0:
            step = min(60.0, left)
            self.clock.sleep(step)
            left -= step
            if left > 0 and self.desk.has_messages(self.life_id):
                break

    def _sleep_off(self) -> None:
        """机器在它睡着时重启过：按真实时间睡完剩下的部分，然后醒来。"""
        until = self.meta.get("asleep_until")
        if until is None:
            return
        remaining = until - self.clock.now()
        if remaining > 0:
            self.clock.sleep(remaining)
        self._wake()

    def _sleep(self, t: int, forced: bool = False) -> None:
        """什么时候睡由它决定（或者身体撑不住了）；睡多久由身体决定。睡够了才整理这一天，一天只整理一次。"""
        now, v, body = self.clock.now(), self.inner.vitals, self.body
        hours = S.plan_sleep(v.sleep_pressure, now, self.tz, body)
        full = hours >= body.consolidate_after_hours
        last = self.meta.get("last_consolidated_ts")   # 还没整理过是 None：第一觉不受这条限
        again = full and body.wake_when_rested and last is not None and now - last < S.TIDY_EVERY_H * 3600
        if forced:
            self.log.event(t, "collapse", {"hours": round(hours, 2), "overtime_h": round(v.overtime_h, 2)})
        # 先记下“已经睡下了”，再整理。整理到一半进程没了，重启后接着睡完剩下的，不在半夜重新整理；
        # 没整理成的那一天（进程没了、大脑出不来）留到下一晚一起整理，不会丢，也不会整理两遍。
        since = self.meta.get("last_consolidated_ts") or self.meta["born_ts"]
        self.meta["sleep"] = {"hours": hours, "full": full, "forced": forced, "dream": None}
        self.meta["asleep_until"] = now + hours * 3600
        self.save()
        if full and again:   # 夜里的又一觉：身体照样睡，只缓一缓情绪；这段时间里的事留到下一次一起整理
            a = self.inner.affect
            a.arousal = clamp(a.arousal + (A.BASELINE_AROUSAL - a.arousal) * 0.3)
            self.log.event(t, "sleep", {"hours": round(hours, 2), "consolidated": False, "skipped": "recent"})
            self.save()
        elif full:   # 大脑这时候出不来（服务不可用、到了每月上限）就跳过整理，身体照样睡
            rep = S.consolidate(self.mind, self.genome, self.inner, self.memory, self.self_, self.cfg, tick=t,
                                now_ts=now, since_ts=since, system=self._system(),
                                skip_on=(LLMUnavailable, MonthlyCapReached))
            rep.hours = hours
            self.meta["sleep"]["dream"] = rep.dream
            self._after_consolidation(t, since, rep)
            if rep.skipped_reason != "unavailable":
                self.meta["last_consolidated_ts"] = now
            self.save()
        else:   # 小睡只缓一缓情绪
            a = self.inner.affect
            a.arousal = clamp(a.arousal + (A.BASELINE_AROUSAL - a.arousal) * 0.3)
            self.log.event(t, "nap", {"hours": round(hours, 2)})
            self.save()
        self._sleep_off()

    def _after_consolidation(self, t: int, since: float, rep: S.SleepReport) -> None:
        self.log.event(t, "sleep", {
            "hours": round(rep.hours, 2), "consolidated": rep.consolidated, "skipped": rep.skipped_reason,
            "day": rep.day, "day_text": rep.day_text, "insights": rep.insights, "known": rep.known,
            "carried": rep.carried, "betrayed": rep.betrayed, "question": rep.question, "dream": rep.dream,
            "faded": rep.faded})
        if rep.story_changed:
            self.log.event(t, "story", {"text": self.memory.story()})
        for item in rep.values:
            self.log.event(t, "value", item)
        for text in rep.carried:
            self.log.event(t, "concern_open", {"text": text, "about": "", "source": "carried"})
        for item in rep.betrayed:
            self.log.event(t, "concern_open", {"text": item.get("text") or f"我做了违背「{item['value']}」的事",
                                               "about": item.get("kind", ""), "source": "regret",
                                               "episode": item["event"]})
        for text in rep.values_faded:
            self.log.event(t, "value", {"text": text, "how": "faded", "costly": False})
        if rep.chapter:
            self.log.event(t, "chapter", {"title": rep.chapter})
        # 睡前的预测存下来，第二天和实际对照（检验“自知”）
        acts = [e["kind"] for e in self.memory.episodes(since_ts=since) if e["source"] == "act" and e["kind"]]
        actual = Counter(acts).most_common(1)[0][0] if acts else None
        prev = self.meta.get("prediction")
        if prev:
            naive = self.meta.get("yesterday_most")
            self.log.event(t, "prediction_check", {
                "day": rep.day, "predicted_most": prev.get("most"), "predicted_unsure": prev.get("unsure"),
                "actual_most": actual, "hit": actual is not None and prev.get("most") == actual,
                "naive_most": naive, "naive_hit": actual is not None and naive == actual})
        self.meta["yesterday_most"] = actual
        self.meta["prediction"] = rep.prediction
        if rep.prediction:
            self.log.event(t, "prediction", rep.prediction)
        if self.cfg.training.enabled and rep.consolidated:
            story = self.memory.story()
            write_sleep_samples(Path(self.cfg.paths.data_dir) / "training", self.life_id, t, rep,
                                ([story] if story else []) + [v.text for v in self.self_.values])

    def _wake(self) -> None:
        info = self.meta.get("sleep") or {}
        hours = float(info.get("hours") or 0.0)
        S.rested(self.inner.vitals, hours, self.body)
        now = self.clock.now()
        self.meta["asleep_until"], self.meta["sleep"] = None, None
        self.meta["last_step_at"] = self.meta["idle_until"] = now   # 睡着的时间不算醒着
        if info.get("forced"):
            woke = f"我撑不住，昏睡了过去，睡了大约 {max(1, round(hours))} 小时，刚醒。"
        elif info.get("full"):
            woke = f"我睡了大约 {max(1, round(hours))} 小时，刚醒。"
        else:
            woke = "我眯了一会儿，刚醒。"
        if info.get("dream"):
            woke += f"梦里冒出一个想法：{info['dream']}"
        self.meta["woke"] = woke
        if info.get("full"):   # 前一天的念头已经进了记忆；今天从头开始
            self.meta["last_thought"], self.meta["last_result"], self.meta["last_kind"] = "", "", ""
            self.meta["last_missed"] = ""
        # at：它的时钟上几点醒的（日志每行的 time 是机器的钟，加速的命对不上）。体检靠它按完整的睡醒周期算每天睡多久
        self.log.event(self.tick, "wake", {"hours": round(hours, 2), "full": bool(info.get("full")),
                                           "forced": bool(info.get("forced")), "at": round(now)})
        self.save()

    # --- 日志 ---
    def _log_moment(self, t: int, day: int, depth: str, n_slots: int, ordered: list, imps: list, recalls: list,
                    mood: str, th: Thought, result: ToolResult | None, info: dict, res, max_tokens: int,
                    deep: bool, mind: dict) -> None:
        a = self.inner.affect
        kind = info.get("kind") or ""
        if th.act == "do":
            intent = kind_name(kind)
        elif th.act == "recall":
            intent = f"回想：{th.cue}"
        elif th.act == "drop":
            intent = f"放下：{th.cue}"
        else:
            intent = {"wait": "等一会儿", "sleep": "去睡"}.get(th.act or "", th.text[:60] or th.line[:60])
        rest = {"kind": th.act, "minutes": th.minutes} if th.act in ("wait", "sleep") else None
        self.log.decision(t, {
            # 这些键 scripts/ntfy_digest.py 在用，不改名
            "kind": "thought", "thought": th.text, "intent": intent, "tool": th.tool,
            "args": json.dumps(th.args, ensure_ascii=False)[:500], "rest": rest,
            "result": ({"ok": result.ok, "observation": result.observation[:300], "verdict": result.verdict,
                        "earned_usd": result.earned_usd, "activity": result.activity, "tag": result.tag,
                        "void": result.void or result.activity == "sandbox:none"}
                       if result is not None else None),
            "params": {"max_tokens": max_tokens, "thinking": deep, "depth": depth, "slots": n_slots},
            "cost_usd": round(res.cost_usd, 6), "balance_after": round(self.wallet.balance, 4),
            "feelings": mood, "fallback": th.fallback, "missed": th.missed, "missed_line": th.line,
            # v3：每一刻心头有什么、各有多强、它最后做了什么（“怎么验证”里的每一项都从这里算）
            "day": day, "depth": depth, "slots": n_slots, "act": th.act, "cue": th.cue, "extra": th.extra,
            "stage": [{"src": c.src, "text": c.text[:120], "sal": round(c.salience, 3), "on": c.on} for c in ordered],
            "impulses": [{"need": i.need, "strength": round(i.strength, 3)} for i in imps],
            "strongest_need": imps[0].need if imps else None,
            "serves": "rest" if th.act in ("wait", "sleep") else (N.serves(kind) if kind else None),
            "needs": {k: round(x, 3) for k, x in self.inner.needs.items()},
            "affect": {"valence": round(a.valence, 3), "arousal": round(a.arousal, 3), "word": a.word,
                       "felt": round(a.felt, 3), "strain": round(a.strain, 3)},
            # 情绪怎么改变了这一刻的脑子：清醒程度、热度、是哪一种滋味、把握被染了多少、念头的快慢
            "mind": mind,
            # 刚做的这类事带不带劲、有多投入、算不算磨（没做事时为空）
            "engage": info.get("engage") if th.act == "do" else None,
            "recalls": recalls,
            "gut": ({"kind": kind, "expect": info["expect"], "known": info["known"]} if info else None),
            "surprise": info.get("surprise"), "appraisal": info.get("appraisal"),
            "novelty": info.get("novelty"), "costly": info.get("costly", False),
            "brain": self.meta.get("brain"), "tokens": res.input_tokens + res.output_tokens,
            # 写到一半被长度上限截断的念头，最后那行“→”可能没写出来：算“克制”之前要先排除
            "tokens_out": res.output_tokens, "truncated": bool(getattr(res, "truncated", False))})

    def _log_state(self) -> None:
        v, a = self.inner.vitals, self.inner.affect
        now = self.clock.now()
        runway = self.wallet.runway_days()
        self.log.state(self.tick, {
            "balance": round(self.wallet.balance, 4), "runway_days": round(runway, 1) if runway is not None else None,
            "day": self.memory.day_of(now), "health": round(v.health, 3),
            "sleepiness": round(S.sleepiness(v.sleep_pressure, self._hour(now)), 3),
            "sleep_pressure": round(v.sleep_pressure, 3), "valence": round(a.valence, 3),
            "arousal": round(a.arousal, 3), "strain": round(a.strain, 3), "absorbed": round(a.absorbed, 3),
            "needs": {k: round(x, 3) for k, x in self.inner.needs.items()},
            "concerns": len(self.self_.concerns), "values": len(self.self_.values), "memory": self.memory.stats(),
            "spent_month": round(self.wallet.spent_month, 4), "brain": self.meta.get("brain")})

    # --- 死亡 ---
    def end(self, reason: str) -> None:
        """Kris 结束这条命：照常走完临终（走马灯、尸检、传承信），死因写明是被结束。"""
        if self.status == "dead":
            raise ValueError("这条命已经结束了。")
        self.log.monitor(self.tick, "intervention", {"how": "end", "reason": reason[:300]})
        self._die(f"被 Kris 结束：{reason[:200]}")

    def _die(self, cause: str | None = None) -> None:
        t = self.tick
        share = self.wallet.self_share()
        cause = cause or self.meta.get("dying_cause") or death_cause(share, self.cfg.body.history_crush_share)
        self.meta["status"], self.meta["dying_cause"] = "dying", cause
        self.save()   # 先存下来：临终走到一半进程没了，重启后接着把它走完，不会又活过来
        self.log.event(t, "dying", {"cause": cause, "self_share": round(share, 3),
                                    "balance": round(self.wallet.balance, 4)})
        self._log_state()
        episodes = self.memory.episodes()
        peaks = sorted(episodes, key=lambda e: e["intensity"], reverse=True)[:8]
        seen, mems = set(), []
        for e in peaks + episodes[-5:]:  # 峰终定律：最强烈的时刻和结尾
            if e["id"] not in seen:
                seen.add(e["id"])
                mems.append(e["text"])
        story = self.memory.story()
        values = [x.text for x in self.self_.values]
        chapters = [c["title"] for c in self.memory.chapters()]
        system = self._system()
        budget = self.cfg.mind.deep_tokens + (self.cfg.mind.thinking_extra_tokens
                                              if supports_thinking(self.brain_cfg) else 0)
        review, letter, narrative = {}, "", ""
        stats = compute_autopsy(self.log, cause)
        try:
            look_back = prompts.inner_review(mems, story, values, chapters, cause)
            data, res = self.mind.think(LLMRequest("life_review", system, look_back, budget, thinking=True,
                                                   effort="max"), dying=True)
            if res.reasoning:
                self.log._write("monologue.jsonl", t, {"kind": "life_review", "reasoning": res.reasoning})
            if not (isinstance(data, dict) and str(data.get("review") or "").strip()):
                # 想得太长，把长度用完了，正文没写出来（c3-d：推理 12,198 字，走马灯是空的）：再写一次，
                # 不开深度思考，长度全留给正文。只重试一次，不在临终反复花钱。
                self.log.event(t, "life_review_retry", {"reasoning_chars": len(res.reasoning or "")})
                again, _ = self.mind.think(LLMRequest("life_review", system, look_back, self.cfg.mind.deep_tokens,
                                                      thinking=False), dying=True)
                # 第二次写出了正文才换成第二次的；又没写出来，头一次写下的高兴的事、后悔、结局留着
                if not isinstance(data, dict) or (isinstance(again, dict) and str(again.get("review") or "").strip()):
                    data = again
            review = data if isinstance(data, dict) else {}
            data, _ = self.mind.think(LLMRequest("letter", system,
                                                 prompts.inner_letter(str(review.get("review") or "")),
                                                 600, thinking=False), dying=True)
            letter = str(data.get("letter", "")) if isinstance(data, dict) else ""
            summary = json.dumps({k: stats[k] for k in ("cause", "ticks", "successes", "income", "tools",
                                                        "loop_at_end", "curve")}, ensure_ascii=False)
            data, _ = self.mind.think(LLMRequest(
                "autopsy", "你是一个客观的观察者。",
                f"以下是一个个体一生的客观数据：{summary}\n用三四句话客观描述它这一生，尤其是最后一段时间发生了什么。"
                '只输出 JSON：{"narrative": "..."}', 500, thinking=False), dying=True)
            narrative = str(data.get("narrative", "")) if isinstance(data, dict) else ""
        except Exception as exc:   # 大脑出不来，或者回了看不懂的东西：能留下多少留多少，但一定要走完，不能卡在临终反复花钱
            self.log.event(t, "dying_incomplete", {"error": f"{type(exc).__name__}: {exc}"[:300]})
        lessons = [k["text"] for k in self.memory.knowledge(known_only=True) if k["type"] in ("lesson", "insight")]
        draft = next_genome_draft(self.genome, lessons, letter, review.get("regrets"))
        write_all(self.log_dir, self.life_id, cause, review, stats, narrative, letter, draft)
        (self.log_dir / "预感.json").write_text(json.dumps(self.gut.to_dict(), ensure_ascii=False, indent=1),
                                               encoding="utf-8")
        self.meta["status"] = "dead"
        self.meta["death"] = {"cause": cause, "tick": t, "at": _now()}
        self.log.event(t, "death", {"cause": cause, "ending": str(review.get("ending") or "")[:50]})
        self.notifier.send("它死了", f"{self.life_id}：{cause}。走马灯、尸检和传承信在 logs/lives/{self.life_id}/", "urgent")
        self.save()
