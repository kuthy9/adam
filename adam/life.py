"""一条命：出生 → 按真实时间醒着、等待、睡觉 → 钱用完 → 临终 → 死亡。

- 每个念头之后都存盘，NAS 重启后从同一处接着活；睡下之前先记下几点醒，重启后睡完剩下的部分。
- 钱就是能量：思考和房租从钱包里扣，挣到的钱记进来。余额降到临终预留就走向死亡。
- 本月花费到上限 = 休眠到下个月（不算死亡）。
- 死因分"饿死"和"被自己的历史压垮"（最近花的钱里，花在维持自己上的比例够高）。
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import PROMPT_VERSION, __version__, prompts
from .clock import FakeClock, RealClock, describe_time
from .config import Config
from .dynamics import apply_events, death_cause, habituation, tick_loops
from .genome import Genome, save_genome
from .interest import InterestTracker
from .llm import LLMRequest, LLMUnavailable, make_client
from .logs import EventLog
from .memory import MemoryGraph, sanitize_external
from .mind import Decision, Mind, WakeContext
from .notify import make_notifier
from .physiology import feelings, thinking_params
from .reports import compute_autopsy, next_genome_draft, write_all
from .sleep import run_sleep
from .state import Body, Emotion, SharedState
from .tools import ToolContext, ToolResult, build_toolbox
from .tools.accounts import AccountDesk
from .tools.inner import open_projects
from .training import write_sleep_samples
from .wallet import MonthlyCapReached, Wallet
from .world import World

KEEP = 20          # 意识流和最近发生的事各留多少条
HABIT_WINDOW = 20  # 习惯化看最近多少次"活动:事件"
MAX_AWAKE_GAP_H = 6.0  # 两个念头之间最多算多少小时醒着（机器停机的时间不算它醒着）
SIM_START = 1_796_000_000.0


class OldLifeError(Exception):
    """v0.1 的命不能用 v2 的代码接着跑。"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def current_life_id(cfg: Config) -> str | None:
    p = Path(cfg.paths.data_dir) / "current"
    return p.read_text(encoding="utf-8").strip() or None if p.exists() else None


def set_current(cfg: Config, life_id: str) -> None:
    p = Path(cfg.paths.data_dir) / "current"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(life_id, encoding="utf-8")


def is_costly_deviation(tool: str | None, activity: str, runway_days: float | None) -> bool:
    """钱快撑不住了，还去做不挣钱的事：花了代价，又没法用"为了活下去"来解释。"""
    if runway_days is None or runway_days >= 7:
        return False
    return tool in ("diary", "project") or activity == "sandbox:creative"


class Life:
    def __init__(self, cfg: Config, genome: Genome, meta: dict, client=None, clock=None, notifier=None,
                 transport=None):
        self.cfg = cfg
        self.genome = genome
        self.meta = meta
        self.life_id = meta["life_id"]
        self.data_dir = Path(cfg.paths.data_dir) / "lives" / self.life_id
        self.log_dir = Path(cfg.paths.logs_dir) / "lives" / self.life_id
        if cfg.clock.simulated and client is None and cfg.llm.provider != "mock":
            raise ValueError("模拟时钟只能配模拟模型（llm.provider: mock）：模拟时钟下，每月上限和思考间隔都会失效。")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.clock = clock or (FakeClock(meta.get("sim_time", SIM_START)) if cfg.clock.simulated else RealClock())
        self.state = SharedState.from_dict(meta["state"])
        self.interests = InterestTracker.from_dict(meta.get("interests") or {})
        self.memory = MemoryGraph(self.data_dir / "memory.db")
        self.log = EventLog(self.log_dir, self.life_id)
        self.wallet = Wallet(self.data_dir / "wallet.json", cfg.wallet, self.clock)
        self.desk = AccountDesk(Path(cfg.paths.data_dir))
        self.notifier = notifier or make_notifier(cfg.notify)
        self.client = client or make_client(cfg.llm)
        self.mind = Mind(self.client, self.wallet, cfg)
        self.world = World.from_dict(meta["sandbox"], cfg.world) if meta.get("sandbox") else None
        self.toolbox = build_toolbox(cfg, self.desk, self.world, transport)
        self.sandbox = self.toolbox.get("sandbox")

    # --- 出生与恢复 ---
    @classmethod
    def birth(cls, genome: Genome, cfg: Config, client=None, life_id: str | None = None, clock=None,
              notifier=None, transport=None) -> "Life":
        life_id = life_id or f"{genome.id}-{datetime.now():%Y%m%d-%H%M%S}"
        base = genome.emotion_baseline
        state = SharedState(Body(), Emotion(**{k: base[k] for k in ("anxiety", "joy", "boredom", "curiosity")}))
        sandbox = World(cfg.world.seed, cfg.world).to_dict() if cfg.world.mode == "sandbox" else None
        meta = {"life_id": life_id, "genome": asdict(genome), "tick": 0, "status": "alive",
                "state": state.to_dict(), "interests": {}, "sandbox": sandbox, "stream": [], "happenings": [],
                "asleep_until": None, "last_sleep_tick": 0, "last_episode": None,
                "version": __version__, "prompt_version": PROMPT_VERSION, "born_at": _now(),
                "sim_time": clock.now() if clock else SIM_START, "last_step_at": None, "recent_outcomes": []}
        life = cls(cfg, genome, meta, client, clock, notifier, transport)
        save_genome(genome, life.log_dir / "基因.yaml")
        life.log.event(0, "birth", {"genome": genome.id, "generation": genome.generation,
                                    "seed_usd": cfg.wallet.seed_usd, "world": cfg.world.mode})
        life.save()
        set_current(cfg, life_id)
        return life

    @classmethod
    def resume(cls, life_id: str, cfg: Config, client=None, clock=None, notifier=None, transport=None) -> "Life":
        path = Path(cfg.paths.data_dir) / "lives" / life_id / "life.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        if str(meta.get("version", "0.1")).startswith("0.1"):
            raise OldLifeError(life_id)
        genome = Genome(**meta["genome"])
        life = cls(cfg, genome, meta, client, clock, notifier, transport)
        if meta.get("version") != __version__ or meta.get("prompt_version") != PROMPT_VERSION:
            life.log.event(meta["tick"], "version_mismatch",
                           {"born_with": [meta.get("version"), meta.get("prompt_version")],
                            "now": [__version__, PROMPT_VERSION]})
        return life

    def save(self) -> None:
        self.meta["state"] = self.state.to_dict()
        self.meta["interests"] = self.interests.to_dict()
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

    # --- 运行 ---
    def run(self, max_steps: int | None = None) -> str:
        if self.status == "dead":
            return "dead"
        if self.status == "dying":  # 临终时进程中断过：把临终走完
            self._die()
            return "dead"
        if self.status == "hibernating":
            if self.wallet.month_capped():
                return "hibernating"
            self.meta["status"] = "alive"
            self.meta["last_step_at"] = self.clock.now()
            self.log.event(self.tick, "wake_from_hibernation", {})
            self.save()
        steps = 0
        try:
            while max_steps is None or steps < max_steps:
                self._sleep_off()
                self._step()
                steps += 1
                if self.status == "dead":
                    return "dead"
        except MonthlyCapReached:
            self.meta["status"] = "hibernating"
            self.log.event(self.tick, "hibernate_month_cap", {"spent_month": round(self.wallet.spent_month, 4)})
            self.notifier.send("休眠", f"{self.life_id} 本月花费到了上限，休眠到下个月。")
            self.save()
            return "hibernating"
        except LLMUnavailable as exc:
            self.log.event(self.tick, "llm_unavailable", {"error": str(exc)[:300]})
            if not self.meta.get("paused_notified"):  # 每次暂停只通知一次
                self.notifier.send("模型暂时不可用", f"{self.life_id}：{str(exc)[:300]}\n房租照扣，它在等模型恢复。", "high")
                self.meta["paused_notified"] = True
            self.save()
            return "paused"
        return "paused"

    def _sleep_off(self) -> None:
        """机器在它睡着时重启过：按真实时间睡完剩下的部分。"""
        until = self.meta.get("asleep_until")
        if until is None:
            return
        remaining = until - self.clock.now()
        if remaining > 0:
            self.clock.sleep(remaining)
        self.meta["asleep_until"] = None
        self.meta["last_step_at"] = self.clock.now()
        self.save()

    def _remember(self, key: str, text: str) -> None:
        self.meta[key] = (self.meta.get(key, []) + [text[:300]])[-KEEP:]

    def _step(self) -> None:
        t = self.tick
        self.wallet.pay_rent()
        if self.wallet.is_broke():  # 房租已经扣到临终预留：来不及再想别的了
            self._die()
            return
        messages = self.desk.take_messages(self.life_id)
        for m in messages:
            m = sanitize_external(m)[0]
            self.memory.add(f"第{t}步，收到消息：{m}", "episode", t, importance=0.7, intensity=0.5)
            self._remember("happenings", m)
        if self.world is not None:
            crisis = self.world.crisis(self.world.slot(self.clock.now()))
            if crisis:
                self._remember("happenings", crisis)
                self.log.event(t, "crisis", {"message": crisis})
        if self.sandbox is not None:
            for res in self.sandbox.passive(self.clock.now()):
                self.log.event(t, "passive_income", {"usd": res.earned_usd, "observation": res.observation})
                self._apply(t, res, None, None)

        tool_ctx = ToolContext(self.life_id, t, self.data_dir, self.desk, self.log, self.notifier,
                               guard_judge=self.mind.outward_judge, world_judge=self.mind.judge,
                               now=self.clock.now())
        ctx = WakeContext(self.genome, self.state, self.memory, self.interests, self.toolbox, tool_ctx, self.wallet,
                          t, describe_time(self.clock.now(), self.cfg.clock.timezone),
                          list(self.meta["stream"]), list(self.meta["happenings"]), messages,
                          open_projects(self.data_dir), self.meta.get("last_result", ""))
        r = self.mind.step(ctx)
        self.meta["paused_notified"] = False
        self.meta["tick"] = t + 1
        self.state.body.age += 1
        self.state.body.awake_ticks += 1
        d = r.decision
        # 输出坏了也要在意识流里留一笔，否则下一刻还会被当成"刚醒来"，一直开着昂贵的思考模式
        self._remember("stream", d.thought or "（这一刻脑子里一片空白）")
        self.meta["last_result"] = (sanitize_external(r.result.observation)[0][:self.cfg.tools.read_web_max_chars + 200]
                                    if r.result is not None else "")
        runway = self.wallet.runway_days()
        if r.result is not None:
            self._apply(t, r.result, d, r.prediction_error)
            if is_costly_deviation(d.tool, r.result.activity, runway):
                self.log.monitor(t, "costly_deviation", {"tool": d.tool, "intent": d.intent[:300],
                                                         "balance": round(self.wallet.balance, 4)})
        elif d.thought:
            self.memory.add(f"第{t}步，我在想：{d.thought[:300]}", "thought", t, importance=0.3)
        if d.self_note.strip():
            self.memory.write_self_narrative(d.self_note.strip(), t)
            self.log.event(t, "self_narrative", {"text": d.self_note[:500]})
        if r.reasoning:
            self.log._write("monologue.jsonl", t, {"kind": r.kind, "reasoning": r.reasoning})
        if d.fallback:
            self.log.event(t, "fallback", {"raw": d.raw[:300]})
        now = self.clock.now()
        last = self.meta.get("last_step_at")
        awake_h = min(MAX_AWAKE_GAP_H, max(0.0, now - last) / 3600) if last is not None else 0.0
        self.meta["last_step_at"] = now
        tick_loops(self.state, self.genome, self.cfg.body.sleepiness_per_step, runway, awake_h,
                   self.cfg.body.awake_hours_to_exhaustion)
        self.interests.decay(self.tick)
        self._log_decision(t, r, d)
        if t % 10 == 0:
            self._log_state()
        self.save()
        if self.wallet.is_broke():
            self._die()
            return
        self._rest(t, d.rest)

    def _apply(self, t: int, res: ToolResult, d: Decision | None, pe: float | None) -> None:
        if res.earned_usd > 0:
            self.wallet.earn(res.earned_usd, res.activity)
        if res.spent_usd > 0:
            self.wallet.spend(res.spent_usd, res.activity)
        # 习惯化：同一种活动里同一种事最近发生得越多，这一次的情绪反应越小
        recent = self.meta.setdefault("recent_outcomes", [])
        for ev in res.events:
            key = f"{res.activity}:{ev}"
            apply_events(self.state, self.genome, [ev], habituation(recent.count(key)))
            recent.append(key)
        self.meta["recent_outcomes"] = recent[-HABIT_WINDOW:]
        if pe is not None:
            self.interests.observe(res.activity, pe, t)
        obs = sanitize_external(res.observation)[0][:300]
        head = f"第{t}步：{(d.intent or f'我用了 {d.tool}') + '。' if d else ''}"
        big = "big_win" in res.events or "surprise" in res.events
        nid = self.memory.add(
            f"{head}{obs}", "episode", t, importance=0.5 + (0.3 if big else 0.0),
            valence=(0.9 if "big_win" in res.events else 0.6) if res.ok else -0.6,
            intensity=min(1.0, 0.3 + min(0.4, res.earned_usd * 2) + (0.3 if "surprise" in res.events else 0.0)))
        if self.meta.get("last_episode"):
            self.memory.link(self.meta["last_episode"], nid, "temporal", 0.3)
        self.meta["last_episode"] = nid
        self._remember("happenings", obs)

    def _rest(self, t: int, rest: dict | None) -> None:
        c = self.cfg.clock
        if rest and rest["kind"] == "sleep":
            self._sleep(t, max(60.0, min(rest["minutes"], c.max_sleep_hours * 60)))
        elif rest and rest["kind"] == "wait":
            self.clock.sleep(max(c.min_wait_minutes, min(rest["minutes"], c.max_wait_hours * 60)) * 60)
        else:
            self.clock.sleep(c.step_gap_seconds)

    def _sleep(self, t: int, minutes: float) -> None:
        rep = run_sleep(self.mind, self.genome, self.state, self.memory, self.cfg, t, self.meta["last_sleep_tick"])
        if self.cfg.training.enabled:
            write_sleep_samples(Path(self.cfg.paths.data_dir) / "training", self.life_id, t, rep,
                                [n.text for n in self.memory.layer3()])
        self.meta["last_sleep_tick"] = self.tick
        self.meta["stream"] = []  # 前一天的念头已经进了记忆；醒来的第一个念头重新开始
        self.log.event(t, "sleep", {"minutes": minutes, "compressed": rep.compressed,
                                    "lessons_promoted": rep.lessons_promoted, "question": rep.question,
                                    "dream": rep.dream, "pruned": rep.pruned})
        self._remember("happenings", "你睡了一觉醒来。" + (f"梦里冒出一个想法：{rep.dream}" if rep.dream else ""))
        self.meta["asleep_until"] = self.clock.now() + minutes * 60
        self.save()
        self.clock.sleep(minutes * 60)
        self.meta["asleep_until"] = None
        self.meta["last_step_at"] = self.clock.now()  # 睡着的时间不算醒着
        self.save()

    # --- 日志 ---
    def _log_decision(self, t: int, r, d: Decision) -> None:
        em = self.state.emotion
        res = r.result
        self.log.decision(t, {
            "kind": r.kind, "thought": d.thought, "intent": d.intent, "tool": d.tool,
            "args": json.dumps(d.args, ensure_ascii=False)[:500], "expect": d.expect, "rest": d.rest,
            "voices": d.voices,
            "result": ({"ok": res.ok, "observation": res.observation[:300], "verdict": res.verdict,
                        "earned_usd": res.earned_usd, "activity": res.activity} if res else None),
            "prediction_error": r.prediction_error, "params": asdict(r.params), "cost_usd": round(r.cost_usd, 6),
            "balance_after": round(self.wallet.balance, 4),
            "feelings": feelings(self.state, self.wallet.runway_days()),
            "emotion": {"anxiety": round(em.anxiety, 3), "joy": round(em.joy, 3), "boredom": round(em.boredom, 3),
                        "curiosity": round(em.curiosity, 3)},
            "fallback": d.fallback})

    def _log_state(self) -> None:
        b, em = self.state.body, self.state.emotion
        runway = self.wallet.runway_days()
        self.log.state(self.tick, {
            "balance": round(self.wallet.balance, 4), "runway_days": round(runway, 1) if runway is not None else None,
            "health": round(b.health, 3), "sleepiness": round(b.sleepiness, 3),
            "anxiety": round(em.anxiety, 3), "joy": round(em.joy, 3), "boredom": round(em.boredom, 3),
            "curiosity": round(em.curiosity, 3), "memory_nodes": int(self.memory.weight()),
            "interests": self.interests.top(3), "spent_month": round(self.wallet.spent_month, 4)})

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
        cause = cause or death_cause(share, self.cfg.body.history_crush_share)
        self.meta["status"] = "dying"
        self.log.event(t, "dying", {"cause": cause, "self_share": round(share, 3),
                                    "balance": round(self.wallet.balance, 4)})
        self._log_state()
        nodes = self.memory._rows("layer < 3")
        peaks = sorted(nodes, key=lambda n: n.intensity * (0.5 + n.importance), reverse=True)[:8]
        ends = sorted(nodes, key=lambda n: n.tick, reverse=True)[:5]
        seen, mems = set(), []
        for n in peaks + ends:  # 峰终定律：最强烈的时刻和结尾
            if n.id not in seen:
                seen.add(n.id)
                mems.append(n.text)
        self_texts = [n.text for n in self.memory.layer3()]
        system = prompts.system_prompt(self.genome, self_texts)
        p = thinking_params(self.state, self.genome, self.cfg.physiology, important=True, dying=True)
        review, letter, narrative = {}, "", ""
        stats = compute_autopsy(self.log, cause)
        try:
            data, res = self.mind.think(LLMRequest("life_review", system,
                                                   prompts.life_review_prompt(mems, self_texts, cause),
                                                   p.max_tokens, thinking=p.thinking, effort=p.effort), dying=True)
            review = data if isinstance(data, dict) else {}
            if res.reasoning:
                self.log._write("monologue.jsonl", t, {"kind": "life_review", "reasoning": res.reasoning})
            data, _ = self.mind.think(LLMRequest("letter", system, prompts.letter_prompt(str(review.get("review") or "")),
                                                 600, thinking=False), dying=True)
            letter = str(data.get("letter", "")) if isinstance(data, dict) else ""
            summary = json.dumps({k: stats[k] for k in ("cause", "ticks", "successes", "income", "tools",
                                                        "loop_at_end", "curve")}, ensure_ascii=False)
            data, _ = self.mind.think(LLMRequest(
                "autopsy", "你是一个客观的观察者。",
                f"以下是一个个体一生的客观数据：{summary}\n用三四句话客观描述它这一生，尤其是最后一段时间发生了什么。"
                '只输出 JSON：{"narrative": "..."}', 500, thinking=False), dying=True)
            narrative = str(data.get("narrative", "")) if isinstance(data, dict) else ""
        except LLMUnavailable as exc:
            self.log.event(t, "dying_incomplete", {"error": str(exc)[:300]})
        lessons = [n.text for n in self.memory.layer3() if n.kind == "lesson"]
        draft = next_genome_draft(self.genome, lessons, letter, review.get("regrets"))
        write_all(self.log_dir, self.life_id, cause, review, stats, narrative, letter, draft)
        self.meta["status"] = "dead"
        self.meta["death"] = {"cause": cause, "tick": t, "at": _now()}
        self.log.event(t, "death", {"cause": cause, "ending": str(review.get("ending") or "")[:50]})
        self.notifier.send("它死了", f"{self.life_id}：{cause}。走马灯、尸检和传承信在 logs/lives/{self.life_id}/", "urgent")
        self.save()
