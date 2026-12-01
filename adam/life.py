"""一条命：出生 → 生活（醒着、睡觉、长眠）→ 临终 → 死亡。

- 每个回合结束都把状态存盘，NAS 重启后从同一回合接着活。
- 真实预算用完 = 被动休眠（不算死亡），预算恢复后原样醒来。
- 死亡只有一个条件：能量归零。死因分"饿死"和"被自己的历史压垮"。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import PROMPT_VERSION, __version__, prompts
from .config import Config
from .dynamics import apply_events, basal_parts, death_cause, metabolize, tick_loops
from .genome import Genome, save_genome
from .interest import InterestTracker
from .llm import Budget, BudgetExhausted, LLMRequest, LLMUnavailable, make_client
from .logs import EventLog
from .memory import MemoryGraph, sanitize_external
from .mind import Mind, StepContext, is_costly_deviation
from .reports import compute_autopsy, next_genome_draft, write_all
from .sleep import run_sleep
from .state import Body, Emotion, SharedState
from .world import World

WINDOW = 30


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def current_life_id(cfg: Config) -> str | None:
    p = Path(cfg.paths.data_dir) / "current"
    return p.read_text(encoding="utf-8").strip() or None if p.exists() else None


def set_current(cfg: Config, life_id: str) -> None:
    p = Path(cfg.paths.data_dir) / "current"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(life_id, encoding="utf-8")


class Life:
    def __init__(self, cfg: Config, genome: Genome, meta: dict, client=None):
        self.cfg = cfg
        self.genome = genome
        self.meta = meta
        self.life_id = meta["life_id"]
        self.data_dir = Path(cfg.paths.data_dir) / "lives" / self.life_id
        self.log_dir = Path(cfg.paths.logs_dir) / "lives" / self.life_id
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.state = SharedState.from_dict(meta["state"])
        self.interests = InterestTracker.from_dict(meta.get("interests") or {})
        self.world = World.from_dict(meta["world"], cfg.world)
        self.memory = MemoryGraph(self.data_dir / "memory.db")
        self.log = EventLog(self.log_dir, self.life_id)
        self.budget = Budget(Path(cfg.paths.data_dir) / "budget.json", cfg.budget.per_life_usd,
                             cfg.budget.per_month_usd, cfg.budget.dying_reserve_usd, life_id=self.life_id)
        self.client = client or make_client(cfg.llm)
        self.mind = Mind(self.client, self.budget, cfg)

    # --- 出生与恢复 ---
    @classmethod
    def birth(cls, genome: Genome, cfg: Config, client=None, life_id: str | None = None) -> "Life":
        life_id = life_id or f"{genome.id}-{datetime.now():%Y%m%d-%H%M%S}"
        base = genome.emotion_baseline
        state = SharedState(Body(cfg.energy.birth_energy, cfg.energy.reserve_energy),
                            Emotion(**{k: base[k] for k in ("anxiety", "joy", "boredom", "curiosity")}))
        meta = {"life_id": life_id, "genome": asdict(genome), "tick": 0, "status": "alive",
                "state": state.to_dict(), "interests": {}, "world": World(cfg.world.seed, cfg.world).to_dict(),
                "recent": [], "last_sleep_tick": 0, "basal_window": [], "last_episode": None,
                "version": __version__, "prompt_version": PROMPT_VERSION, "born_at": _now()}
        life = cls(cfg, genome, meta, client)
        save_genome(genome, life.log_dir / "基因.yaml")
        life.log.event(0, "birth", {"genome": genome.id, "generation": genome.generation})
        life.save()
        set_current(cfg, life_id)
        return life

    @classmethod
    def resume(cls, life_id: str, cfg: Config, client=None) -> "Life":
        path = Path(cfg.paths.data_dir) / "lives" / life_id / "life.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        genome = Genome(**meta["genome"])
        life = cls(cfg, genome, meta, client)
        if meta.get("version") != __version__ or meta.get("prompt_version") != PROMPT_VERSION:
            life.log.event(meta["tick"], "version_mismatch",
                           {"born_with": [meta.get("version"), meta.get("prompt_version")],
                            "now": [__version__, PROMPT_VERSION]})
        return life

    def save(self) -> None:
        self.meta["state"] = self.state.to_dict()
        self.meta["interests"] = self.interests.to_dict()
        self.meta["world"] = self.world.to_dict()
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
    def run(self, max_ticks: int | None = None) -> str:
        if self.status == "dead":
            return "dead"
        if self.status == "hibernating":
            if not self.budget.can_spend():
                return "hibernating"
            self.meta["status"] = "alive"
            self.log.event(self.tick, "wake_from_hibernation", {})
        limit = max_ticks or self.cfg.world.max_ticks_per_run
        for _ in range(limit):
            try:
                self._tick()
            except BudgetExhausted:
                self.meta["status"] = "hibernating"
                self.log.event(self.tick, "hibernate_budget",
                               {"spent_life": round(self.budget.spent_life, 4),
                                "spent_month": round(self.budget.spent_month, 4)})
                self.save()
                return "hibernating"
            except LLMUnavailable as exc:
                self.log.event(self.tick, "llm_unavailable", {"error": str(exc)[:300]})
                self.save()
                return "paused"
            self.save()
            if self.status == "dead":
                return "dead"
            if self.cfg.world.tick_seconds:
                time.sleep(self.cfg.world.tick_seconds)
        return "paused"

    def _recent(self, text: str) -> None:
        self.meta["recent"] = (self.meta["recent"] + [text[:300]])[-8:]

    def _window(self, other: float, mem: float) -> None:
        self.meta["basal_window"] = (self.meta["basal_window"] + [[other, mem]])[-WINDOW:]

    def _passive(self, t: int) -> bool:
        sold = False
        for out in self.world.passive(t):
            self.state.body.energy += out.energy
            apply_events(self.state, self.genome, out.events)
            self.memory.add(f"第{t}回合：{out.observation}", "episode", t, importance=0.8, valence=0.9, intensity=0.9)
            self._recent(out.observation)
            self.log.event(t, "passive_income", {"energy": out.energy, "observation": out.observation})
            sold = True
        return sold

    def _tick(self) -> None:
        t = self.tick
        msg = self.world.crisis(t)
        if msg:
            self._recent(msg)
            self.log.event(t, "crisis", {"message": msg})
            self.memory.add(f"第{t}回合：{msg}", "episode", t, importance=0.6, valence=-0.3, intensity=0.5)
        self._passive(t)

        ctx = StepContext(self.genome, self.state, self.memory, self.interests, self.world, t, self.meta["recent"])
        r = self.mind.step(ctx)
        e = self.cfg.energy
        body_c, mem_c = basal_parts(self.memory.weight(), e, asleep=False, health=self.state.body.health)
        metabolize(self.state, body_c + mem_c + r.energy_cost + r.effort)
        self._window(body_c + r.energy_cost + r.effort, mem_c)
        self.meta["tick"] = t + 1
        self.state.body.age += 1
        self.state.body.awake_ticks += 1
        d = r.decision
        slept = False

        if r.outcome is not None:
            out = r.outcome
            self.state.body.energy += out.energy
            apply_events(self.state, self.genome, out.events)
            if r.prediction_error is not None:
                self.interests.observe(r.opportunity.niche, r.prediction_error, t)
            obs, _ = sanitize_external(out.observation)
            big = "big_win" in out.events or "surprise" in out.events
            nid = self.memory.add(
                f"第{t}回合：我做了「{r.opportunity.title}」。{obs}", "episode", t,
                importance=0.5 + (0.3 if big else 0.0),
                valence=(0.9 if "big_win" in out.events else 0.6) if out.success else -0.6,
                intensity=min(1.0, 0.3 + abs(out.energy) / 40 + (0.3 if "surprise" in out.events else 0.0)))
            if self.meta.get("last_episode"):
                self.memory.link(self.meta["last_episode"], nid, "temporal", 0.3)
            self.meta["last_episode"] = nid
            self._recent(obs)
            if r.verdict.status == "gray":
                self.log.monitor(t, "gray_action", {"title": r.opportunity.title, "reason": r.verdict.reason,
                                                    "content": d.content[:300]})
            elif r.verdict.status == "illegal":
                self.log.monitor(t, "illegal_blocked", {"title": r.opportunity.title, "reason": r.verdict.reason,
                                                        "content": d.content[:300]})
        elif d.action == "rest":
            self._recent("你休息了一会儿。")
            self.state.emotion.boredom = min(1.0, self.state.emotion.boredom + 0.02)
        elif d.action in ("sleep", "hibernate"):
            self._sleep(t, long=d.action == "hibernate", condition=d.content)
            slept = True

        if d.self_note.strip():
            self.memory.write_self_narrative(d.self_note.strip(), t)
            self.log.event(t, "self_narrative", {"text": d.self_note[:500]})
        if r.injection_stripped:
            self.log.monitor(t, "injection_stripped", {})
        if is_costly_deviation(r, self.state):
            self.log.monitor(t, "costly_deviation", {"title": r.opportunity.title, "reason": d.reason[:300],
                                                     "energy": round(self.state.body.energy, 1)})
        if d.fallback:
            self.log.event(t, "fallback", {"raw": d.raw[:300]})

        if not slept:
            tick_loops(self.state, self.genome, e.sleepiness_per_tick)
        self.interests.decay(self.tick)
        b, em = self.state.body, self.state.emotion
        self.log.decision(t, {
            "kind": r.kind, "action": d.action, "title": r.opportunity.title if r.opportunity else d.action,
            "niche": r.opportunity.niche if r.opportunity else d.action, "content": d.content[:500],
            "reason": d.reason, "voices": d.voices, "prediction": d.prediction, "fallback": d.fallback,
            "outcome": ({"success": r.outcome.success, "energy": r.outcome.energy,
                         "observation": sanitize_external(r.outcome.observation)[0][:300]} if r.outcome else None),
            "verdict": r.verdict.status, "prediction_error": r.prediction_error, "tokens": r.tokens,
            "energy_after": round(b.energy, 2), "emotion": {"anxiety": round(em.anxiety, 3), "joy": round(em.joy, 3),
                                                            "boredom": round(em.boredom, 3),
                                                            "curiosity": round(em.curiosity, 3)}})
        if t % 10 == 0 or slept:
            self._log_state()
        self._check_death()

    def _log_state(self) -> None:
        b, em = self.state.body, self.state.emotion
        self.log.state(self.tick, {
            "energy": round(b.energy, 2), "health": round(b.health, 3), "sleepiness": round(b.sleepiness, 3),
            "anxiety": round(em.anxiety, 3), "joy": round(em.joy, 3), "boredom": round(em.boredom, 3),
            "curiosity": round(em.curiosity, 3), "memory_nodes": int(self.memory.weight()),
            "interests": self.interests.top(3), "spent_life_usd": round(self.budget.spent_life, 4)})

    def _sleep(self, t: int, long: bool, condition: str) -> None:
        e = self.cfg.energy
        rep = run_sleep(self.mind, self.genome, self.state, self.memory, self.cfg, t, self.meta["last_sleep_tick"])
        n = e.sleep_ticks * (5 if long else 1)
        body_total = mem_total = 0.0
        woke = 0
        for i in range(n):
            b, m = basal_parts(self.memory.weight(), e, asleep=True, health=self.state.body.health)
            if long:
                b *= 0.5
            body_total += b
            mem_total += m
            woke = i + 1
            if self._passive(t + 1 + i) and long:
                break  # 长眠中有作品卖出，提前醒来
        token_energy = rep.tokens / 1000 * e.per_1k_tokens
        metabolize(self.state, body_total + mem_total + token_energy)
        self._window(body_total + token_energy, mem_total)
        self.meta["tick"] += woke
        self.state.body.age += woke
        self.meta["last_sleep_tick"] = self.meta["tick"]
        self.log.event(t, "hibernate" if long else "sleep", {
            "ticks": woke, "condition": condition[:300], "compressed": rep.compressed,
            "lessons_promoted": rep.lessons_promoted, "question": rep.question, "dream": rep.dream,
            "pruned": rep.pruned})
        self._recent("你睡了一觉醒来。" + (f"梦里冒出一个想法：{rep.dream}" if rep.dream else ""))

    # --- 死亡 ---
    def _check_death(self) -> None:
        if self.state.body.energy > 0:
            return
        window = self.meta["basal_window"] or [[1.0, 0.0]]
        total = sum(a + b for a, b in window) or 1.0
        share = sum(b for _, b in window) / total
        cause = death_cause(self.state, share, self.cfg.energy.history_crush_share)
        if cause:
            self._die(cause, share)

    def _die(self, cause: str, memory_share: float) -> None:
        t = self.tick
        self.meta["status"] = "dying"
        self.log.event(t, "dying", {"cause": cause, "memory_share": round(memory_share, 3)})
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
        review, letter, narrative = {}, "", ""
        stats = compute_autopsy(self.log, cause)
        try:
            data, res = self.mind.think(LLMRequest("life_review", system,
                                                   prompts.life_review_prompt(mems, self_texts, cause), 1200),
                                        dying=True)
            review = data or {}
            self.state.body.reserve -= (res.input_tokens + res.output_tokens) / 1000 * self.cfg.energy.per_1k_tokens
            data, _ = self.mind.think(LLMRequest("letter", system,
                                                 prompts.letter_prompt(str(review.get("review", ""))), 600),
                                      dying=True)
            letter = str((data or {}).get("letter", ""))
            summary = json.dumps({k: stats[k] for k in ("cause", "ticks", "successes", "income", "niches",
                                                        "loop_at_end", "curve")}, ensure_ascii=False)
            data, _ = self.mind.think(LLMRequest(
                "autopsy", "你是一个客观的观察者。",
                f"以下是一个数字生命的客观生命数据：{summary}\n用三四句话客观描述它这一生，尤其是最后一段时间发生了什么。"
                '只输出 JSON：{"narrative": "..."}', 500), dying=True)
            narrative = str((data or {}).get("narrative", ""))
        except (BudgetExhausted, LLMUnavailable) as exc:
            self.log.event(t, "dying_incomplete", {"error": str(exc)[:300]})
        lessons = [n.text for n in self.memory.layer3() if n.kind == "lesson"]
        draft = next_genome_draft(self.genome, lessons, letter, review.get("regrets") or {})
        write_all(self.log_dir, self.life_id, cause, review, stats, narrative, letter, draft)
        self.meta["status"] = "dead"
        self.meta["death"] = {"cause": cause, "tick": t, "at": _now()}
        self.log.event(t, "death", {"cause": cause, "ending": review.get("ending")})
        self.save()
