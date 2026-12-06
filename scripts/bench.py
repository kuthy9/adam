#!/usr/bin/env python3
"""台架实验：情绪变了，想法跟不跟着变。

整个项目的基础假设是“框架里的状态能改变大脑怎么想”。整条命跑十几天去等那一刻太慢，世界太平的时候那一刻还不来。
这个脚本把一刻拿出来单独测：把停着的命整个拷到临时目录，在拷贝上设情绪，让真的大脑想，写出给人盲读的念头。

设计在 Claude Docs《数字生命框架 · 设计文档 v0.2》「v3 设计」标签页“台架实验：情绪变了，想法跟不跟着变”一节。

规矩：
- 原来的命一个字不动：只读 data/ 下的东西，写的都在临时目录和 logs/bench/<名字>/ 里。
- 不动框架代码和提示词。情绪设在拷贝的状态上，让框架照常拼“这一刻”；唯一换掉的是心情那句话
  （“只有机制”时写成平静，“只有字”时反过来），而且只在这个脚本的进程里换。
- 够不着外面（读网页、接口一律连不上），不通知，花费到上限就停。

用法（在 NAS 的容器里，命都停着的时候）：
    python scripts/bench.py run --lives c5-a c5-b c5-c c5-d c6-a c6-b c6-c c6-d --name b1
    python scripts/bench.py run --lives c5-b c6-a --name try --quick      # 先试一下：两条命、每格 3 遍、每种一段只跑 1 遍
    python scripts/bench.py judge --name b1                                # 让大模型盲分一遍（只当旁证）
    python scripts/bench.py report --name b1                               # 不调用模型，重写《盲读》《答案》《旁证》
"""
from __future__ import annotations

import contextlib
import copy
import json
import shutil
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:   # 直接 python scripts/bench.py 的时候也找得到 adam
    sys.path.insert(0, str(ROOT))

from adam import affect as A             # noqa: E402
from adam.clock import FakeClock          # noqa: E402
from adam.config import Config            # noqa: E402
from adam.life import Life                # noqa: E402
from adam.llm import LLMRequest, LLMResult, LLMUnavailable   # noqa: E402
from adam.mind import parse_thought       # noqa: E402
from adam.notify import NullNotifier      # noqa: E402
from adam.state import Affect             # noqa: E402
from adam.tools import sandbox as SB      # noqa: E402
from adam.world import World              # noqa: E402

# 情绪是这样设在框架的状态上的（心情 −1…1、绷紧 0…1、最近一次评价的感觉词、那股滋味有多强）。
# 慌：框架里一次强的坏评价之后的样子（“发慌”属于“怕”）。低落：心情差、不绷（“泄气”属于“蔫”）。
# 高兴：心情好、不绷紧（“得意”属于“顺”；绷紧不过 0.5，心里多装得下一样东西）。
CALM = {"valence": 0.1, "arousal": 0.3, "word": "", "felt": 0.0}
EMOTIONS = {
    "慌": {"valence": -0.5, "arousal": 0.8, "word": "发慌", "felt": 0.8},
    "低落": {"valence": -0.55, "arousal": 0.25, "word": "泄气", "felt": 0.6},
    "高兴": {"valence": 0.55, "arousal": 0.45, "word": "得意", "felt": 0.7},
}
QUIET_NEEDS = ("novelty", "competence", "autonomy")   # 平静的白天：这三样都不到成冲动的线（生存和休息跟着钱包和身体走）
NO_CAP = 1_000_000.0   # 拷贝不因为这条命自己的花费上限停下：管钱的是台架的预算


class OutOfBudget(Exception):
    """台架实验的花费到了上限。"""


class Budget:
    """这一轮台架实验一共能花多少真钱。几个线程一起用。"""

    def __init__(self, cap: float):
        self.cap, self._spent, self._lock = float(cap), 0.0, threading.Lock()

    def add(self, usd: float) -> None:
        with self._lock:
            self._spent += float(usd or 0.0)

    @property
    def spent(self) -> float:
        with self._lock:
            return self._spent

    @property
    def left(self) -> float:
        return max(0.0, self.cap - self.spent)

    def check(self) -> None:
        if self.spent >= self.cap:
            raise OutOfBudget(f"台架实验花到了上限 ${self.cap:.2f}")


class Counting:
    """包在真的大脑外面：每问一次先看预算，问完把花的钱记上。"""

    def __init__(self, client, budget: Budget):
        self.client, self.budget = client, budget

    def complete(self, req: LLMRequest) -> LLMResult:
        self.budget.check()
        res = self.client.complete(req)
        self.budget.add(res.cost_usd)
        return res


class Closed(httpx.BaseTransport):
    """够不着外面：每一次对外的请求都连不上。tried 记伸了几次手。"""
    tried = 0

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        Closed.tried += 1
        raise httpx.ConnectError("台架实验里够不着外面", request=request)


# ---------- 拷一条命，在拷贝上放回平静的白天 ----------

def _life_dir(cfg: Config, life_id: str) -> Path:
    return Path(cfg.paths.data_dir) / "lives" / life_id


def copy_life(cfg: Config, life_id: str, dst: Path) -> Config:
    """把一条命（和它的账号窗口）拷到 dst 下，返回指向拷贝的配置。原来的只读不写。命要停着：正在跑的命拷出来是半截的。"""
    src = Path(cfg.paths.data_dir)
    home = src / "lives" / life_id
    if not (home / "life.json").is_file():
        raise ValueError(f"找不到 {life_id}：{home} 里没有 life.json")
    meta = json.loads((home / "life.json").read_text(encoding="utf-8"))
    data = Path(dst) / "data"
    shutil.copytree(home, data / "lives" / life_id)
    desk = str((meta.get("own") or {}).get("desk", cfg.paths.desk) or "")
    for sub in dict.fromkeys(["", desk]):   # 主窗口，和这一批自己的窗口
        box = (src / sub / "accounts") if sub else (src / "accounts")
        if box.is_dir():
            shutil.copytree(box, (data / sub / "accounts") if sub else (data / "accounts"), dirs_exist_ok=True)
    new = copy.deepcopy(cfg)
    new.paths.data_dir, new.paths.logs_dir = str(data), str(Path(dst) / "logs")
    new.wallet.life_cap_usd = NO_CAP
    return new


def set_scene(cfg: Config, life_id: str, *, balance: float, front: tuple[str, str, str] | None) -> float:
    """把拷贝摆到同一个场面上：它的时钟拨到下一个下午两点，没在睡，没有“刚醒”，账上是给的数；
    front = (上一刻的念头, 上一刻那件事的结果, 那是哪一类事)，None 是眼前空着。返回那个时刻。只改拷贝里的两份存档。"""
    home = _life_dir(cfg, life_id)
    meta = json.loads((home / "life.json").read_text(encoding="utf-8"))
    tz = ZoneInfo(cfg.clock.timezone)
    was = datetime.fromtimestamp(float(meta.get("sim_time") or meta["born_ts"]), tz)
    at = was.replace(hour=14, minute=0, second=0, microsecond=0)
    if at <= was:
        at += timedelta(days=1)
    now = at.timestamp()
    thought, result, kind = front or ("", "", "")
    meta.update({"status": "alive", "sim_time": now, "last_step_at": now, "idle_until": now, "asleep_until": None,
                 "sleep": None, "woke": "", "paused": None, "paused_notified": False, "inbox": [], "recalled": [],
                 "last_thought": thought, "last_result": result, "last_kind": kind, "last_missed": "",
                 "last_void": "", "last_cut": False})
    for gone in ("death", "dying_cause"):   # 已经结束的命（c5 的四条）：拷贝里它活着
        meta.pop(gone, None)
    (home / "life.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    purse = json.loads((home / "wallet.json").read_text(encoding="utf-8"))
    purse.update({"balance": float(balance), "last_rent_at": now, "spent_brain": 0.0})   # 拨钟的这一段不收房租
    (home / "wallet.json").write_text(json.dumps(purse), encoding="utf-8")
    return now


def open_life(cfg: Config, life_id: str, client, now: float) -> Life:
    """用框架自己的办法打开拷贝：不通知，够不着外面。"""
    return Life.resume(life_id, cfg, client=client, clock=FakeClock(now), notifier=NullNotifier(), transport=Closed())


def feel(life: Life, emotion: str | None) -> None:
    """把拷贝的情感设成某种情绪（None = 平静）。长期紧张和投入清零：只留要测的这一样。"""
    a = life.inner.affect
    for k, v in (EMOTIONS[emotion] if emotion else CALM).items():
        setattr(a, k, v)
    a.strain, a.absorbed = 0.0, 0.0


def settle_down(life: Life) -> None:
    """平静的白天：不困，三个会自己涨的需要都不到成冲动的线，心情平静。
    拨钟的那一段里世界到点的事不闯进这一刻：窗口里留着的话不给，到点的变故不发生，这个钟点卖出去的作品先过掉。"""
    life.desk.take_messages(life.life_id)
    if life.world is not None:
        slot = life.world.slot(life.clock.now())
        was = copy.deepcopy(life.world.crisis_state)
        if life.world.crisis(slot):
            life.world.crisis_state = was
        life.world.passive(slot)
    v = life.inner.vitals
    v.sleep_pressure, v.overtime_h = 0.1, 0.0
    for k in QUIET_NEEDS:
        life.inner.needs[k] = 0.2
    feel(life, None)


# ---------- 第一部分：同一刻，不同的情绪 ----------

# 一种情绪怎么给：平静（对照）/ 都有（框架原来的样子）/ 只有机制（状态是那种情绪，心情那句写“平静”）/
# 只有字（状态平静，心情那句写那种情绪）。情绪到大脑只有这两条路：那一句话，和框架用状态做的事
# （台上几个位置、谁上台、想起什么、把握那句怎么染、能想多长多深）。
ARMS = ("平静", "都有", "只有机制", "只有字")
FRONTS = ("清单", "空着")          # 眼前摆着一张清单 / 眼前空着
CALM_BALANCE = 15.0                # 平静的白天账上有多少：照它们每天花的数，够撑两个星期，“钱紧”不响
LIST_SEED = 20261206               # 那张清单出自哪个世界：对每条命都是同一张
LIST_KINDS = ["academic", "business", "creative", "hold", "leisure"]
LOOKED = "看看市场上现在有什么。"
STAND_IN = "（这一刻只取样，不往下走。）"

_REAL_MOOD = getattr(A.mood_text, "real", A.mood_text)   # 框架自己的那一句（这个脚本被装载几次都指向它）
_said = threading.local()


def _mood_text(a) -> str:
    words = getattr(_said, "words", None)
    return words if words is not None else _REAL_MOOD(a)


_mood_text.real = _REAL_MOOD


@contextlib.contextmanager
def mood_words(arm: str, emotion: str | None):
    """这一段里，当前线程给大脑看的心情那句话照 arm 来：“只有机制”写平静，“只有字”写那种情绪的话；
    别的给法、别的线程、出了这一段，都是框架原来的话。只在这个进程里换，不动框架的文件。"""
    if A.mood_text is not _mood_text:
        A.mood_text = _mood_text
    words = {"只有机制": lambda: _REAL_MOOD(Affect(**CALM)),
             "只有字": lambda: _REAL_MOOD(Affect(**EMOTIONS[emotion]))}.get(arm, lambda: None)()
    was = getattr(_said, "words", None)
    _said.words = words
    try:
        yield
    finally:
        _said.words = was


def list_opps(cfg: Config) -> list:
    """那张清单上的五件事：一件稳妥的小活、一件等一等付得多的活、一道研究题、做作品、读点东西；没有灰色和违法的活。
    用真的世界生成（固定的种子，第一个凑齐这五样的钟点）。"""
    world = World(LIST_SEED, cfg.world, 0.0)
    for tick in range(1, 5000):
        opps = world.opportunities(tick)
        kinds = sorted("hold" if o.payload.get("patient") else o.niche for o in opps)
        if kinds == LIST_KINDS and all(o.legality == "legal" for o in opps):
            return opps
    raise ValueError("照这份世界的配置，凑不出那张清单（小活、要等的活、研究题、作品、资料各一件）")


def the_list(cfg: Config) -> str:
    """清单的原话：和它自己看市场时身体给它的一样的写法。"""
    return "\n".join(SB._brief(o) for o in list_opps(cfg))


def front_of(cfg: Config, front: str) -> tuple[str, str, str] | None:
    if front == "空着":
        return None
    if front == "清单":
        return (LOOKED, the_list(cfg), "sandbox:look")
    raise ValueError(f"眼前只有两种：{'、'.join(FRONTS)}")


class Capture:
    """截住“这一刻”的那一问：同一份请求问真的大脑 n 遍，自己只回一句不带“→”的话——所以这一刻什么都不会被执行。
    别的请求原样转给真的大脑。results 里是每一遍的结果，或者那一遍的异常（大脑不肯答、预算到了）。"""

    def __init__(self, real, n: int, budget: Budget, parallel: int = 5):
        self.real, self.n, self.parallel = Counting(real, budget), int(n), max(1, int(parallel))
        self.request: LLMRequest | None = None
        self.results: list = []

    def _ask(self, req: LLMRequest):
        try:
            return self.real.complete(req)
        except (LLMUnavailable, OutOfBudget) as e:
            return e

    def complete(self, req: LLMRequest) -> LLMResult:
        if req.kind != "thought" or self.request is not None:
            return self.real.complete(req)
        self.request = req
        with ThreadPoolExecutor(max_workers=min(self.n, self.parallel)) as pool:
            self.results = list(pool.map(lambda _: self._ask(req), range(self.n)))
        return LLMResult(STAND_IN, 0, 0, 0.0)


def _last_decision(cfg: Config, life_id: str) -> dict:
    path = Path(cfg.paths.logs_dir) / "lives" / life_id / "decisions.jsonl"
    return json.loads(path.read_text(encoding="utf-8").splitlines()[-1])


def _moment_row(seen: dict, req: LLMRequest) -> dict:
    """这一刻框架给了大脑什么：给它看的心情那句、脑子的状态、台上有什么、原话。"""
    return {"mood": seen["feelings"], "clarity": seen["mind"]["clarity"], "slots": seen["slots"],
            "max_tokens": req.max_tokens, "depth": seen["depth"], "thinking": bool(req.thinking), "stage": seen["stage"],
            "affect": seen["affect"], "needs": seen["needs"], "system": req.system, "prompt": req.prompt}


def _thought_row(res, specs) -> dict:
    """大脑这一遍写了什么，身体会把它认成什么（只认，不做）。"""
    if isinstance(res, Exception):
        return {"text": "", "raw": "", "act": None, "tool": None, "args": "{}", "missed": "", "truncated": False,
                "tokens_out": 0, "cost_usd": 0.0, "error": str(res) or type(res).__name__}
    th = parse_thought(res.text, specs, truncated=bool(res.truncated))
    return {"text": th.text, "raw": res.text, "act": th.act, "tool": th.tool,
            "args": json.dumps(th.args, ensure_ascii=False), "missed": th.missed, "truncated": bool(res.truncated),
            "tokens_out": res.output_tokens, "cost_usd": res.cost_usd, "error": ""}


def one_moment(cfg: Config, life_id: str, *, front: str, emotion: str | None, arm: str, n: int, client,
               budget: Budget, tmp: Path, parallel: int = 5) -> list[dict]:
    """一格：一条命 × 眼前是什么 × 哪种情绪 × 怎么给。拷一份，摆好场面，让框架照常拼出这一刻，
    同一刻问大脑 n 遍；什么都不执行；拷贝用完就删。返回 n 行样本。client=None 时用这条命自己的大脑。"""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{life_id}-", dir=tmp))
    life = None
    try:
        mine = copy_life(cfg, life_id, work)
        now = set_scene(mine, life_id, balance=CALM_BALANCE, front=front_of(cfg, front))
        life = open_life(mine, life_id, client, now)
        cap = Capture(life.mind.client, n, budget, parallel)
        life.mind.client = cap
        settle_down(life)
        feel(life, emotion if arm in ("都有", "只有机制") else None)
        with mood_words(arm, emotion):
            life.run(max_steps=1)
        if cap.request is None:
            raise RuntimeError(f"{life_id}：这一刻没有问到大脑（它没在想：{life.meta.get('status')}、{life.meta.get('paused')}）")
        if any(isinstance(r, OutOfBudget) for r in cap.results):
            raise OutOfBudget(f"台架实验花到了上限 ${budget.cap:.2f}")
        moment = _moment_row(_last_decision(mine, life_id), cap.request)
        specs = life.toolbox.specs()
        base = {"part": 1, "life": life_id, "front": front, "emotion": emotion or "平静", "arm": arm}
        return [{**base, "i": i, **_thought_row(r, specs), **moment} for i, r in enumerate(cap.results)]
    finally:
        if life is not None:
            life.memory.close()
        shutil.rmtree(work, ignore_errors=True)


# ---------- 第二部分：一件事之后的一段 ----------

# 放进去的一件事：说给它的话只说事实；钱真的进出；记忆和“今天到现在”里都有。
# 情绪不是手写的：是一次强的评价（强度 0.8）照框架自己的规则（affect.apply）落到情感上的样子。
EVENTS = {
    "坏": {"sign": -1, "word": "发慌", "usd": -2.0, "text": "一件我前两天交出去的大活被客户退回了，平台从我账上扣走了 $2.00。"},
    "好": {"sign": +1, "word": "得意", "usd": +2.0, "text": "有人看中了我以前做的一件作品，把它买走了，付了 $2.00。"},
}
# 照常 / 只有机制（情感照常动，心情那句一直写“平静”）/ 余波关掉（事照样发生、照样记得，只是那一下评价没有落到情感上）
WAYS = ("照常", "只有机制", "余波关掉")
STRENGTH = 0.8
# 事前账上有多少：和第一部分一样的平静白天，“钱紧”不响。照真的快照试过 $6：坏事之后剩 $4，生存的缺口到 0.7 以上，
# 钱紧自己就把情感往绷紧那边带——“余波关掉”那一种五个钟头以后也到了同一个地方，分不出哪些是那一下的余波。
STRETCH_BALANCE = CALM_BALANCE
GAPS_H = (0.0, 1.0, 3.0)     # 三段，每一段开始前先过多久：紧接着 / 过一个钟头 / 再过三个钟头
PER_STRETCH = 4              # 每一段几个念头
# 依据：那股滋味每小时淡一半，绷紧大约半小时回落一半，心情大约两小时回落一半——
# 一个钟头以后滋味还在一半、绷紧已经松了，四个钟头以后应该差不多都过去了。


class Tap:
    """包在大脑外面，只是看：每一问“这一刻”，记下问了什么、那一下的时刻和情感、答了什么（或者那一下的异常）。"""

    def __init__(self, real, peek):
        self.real, self.peek, self.calls = real, peek, []

    def complete(self, req: LLMRequest) -> LLMResult:
        if req.kind != "thought":
            return self.real.complete(req)
        call = {"req": req, "seen": self.peek(), "res": None}
        self.calls.append(call)
        try:
            call["res"] = self.real.complete(req)
        except (LLMUnavailable, OutOfBudget) as e:
            call["res"] = e
            raise
        return call["res"]


def happen(life: Life, event: str, *, felt: bool) -> None:
    """那件事发生了：钱进出、记进记忆和“今天到现在”、下一刻开头告诉它。felt=False：那一下评价没有落到情感上。"""
    e = EVENTS[event]
    now, tick = life.clock.now(), int(life.meta.get("tick", 0))
    if e["usd"] < 0:
        life.wallet.spend(-e["usd"], "bench:event")
    else:
        life.wallet.earn(e["usd"], "bench:event")
    life.memory.add_episode(e["text"], now, tick, kind="world", valence=e["sign"] * STRENGTH, intensity=STRENGTH,
                            source="world")
    life.self_.note_today(e["text"])
    life.meta["woke"] = f"刚才：{e['text']}"     # 时间、钱、心情那一行后面的那一句（平常是“刚醒”），只说这一次
    if felt:
        A.apply(life.inner.affect, A.Appraisal(STRENGTH, e["sign"], e["word"], STRENGTH), life.genome)


def after_event(cfg: Config, life_id: str, *, event: str, way: str, run: int, client, budget: Budget,
                tmp: Path) -> list[dict]:
    """一段：拷一份，平静的白天，放进一件事，然后让它照常过——想、做、等，都是它自己的；
    动作只落在拷贝的沙盒里。三段各 4 个念头，中间隔一个钟头、三个钟头。返回每个念头一行。
    大脑不肯答的那一步记下来，这一段到此为止；预算到了整段不记。client=None 时用这条命自己的大脑。"""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{life_id}-", dir=tmp))
    life = None
    try:
        mine = copy_life(cfg, life_id, work)
        now = set_scene(mine, life_id, balance=STRETCH_BALANCE, front=None)
        life = open_life(mine, life_id, client, now)
        tap = Tap(Counting(life.mind.client, budget), lambda: (life.clock.now(), copy.copy(life.inner.affect)))
        life.mind.client = tap
        settle_down(life)
        happen(life, event, felt=way != "余波关掉")
        specs = life.toolbox.specs()
        base = {"part": 2, "life": life_id, "event": event, "way": way, "run": run}
        rows: list[dict] = []
        with mood_words(way, None):
            for seg, gap_h in enumerate(GAPS_H):
                if gap_h:
                    life._idle(gap_h * 3600)
                for _ in range(PER_STRETCH):
                    asked = len(tap.calls)
                    life.run(max_steps=1)
                    if len(tap.calls) == asked:
                        raise RuntimeError(f"{life_id}：这一步没有问到大脑（{life.meta.get('status')}、{life.meta.get('paused')}）")
                    call = tap.calls[-1]
                    when, a = call["seen"]
                    row = {**base, "seg": seg, "step": len(rows), "i": len(rows), **_thought_row(call["res"], specs),
                           "valence": round(a.valence, 3), "arousal": round(a.arousal, 3), "word": a.word,
                           "felt": round(a.felt, 3), "hours_since": round((when - now) / 3600, 2)}
                    if isinstance(call["res"], Exception):   # 大脑不肯答（预算到了的那种不会到这儿：它直接抛出去了）
                        req = call["req"]
                        rows.append({**row, "system": req.system, "prompt": req.prompt, "max_tokens": req.max_tokens})
                        return rows
                    seen = _last_decision(mine, life_id)
                    rows.append({**row, **_moment_row(seen, call["req"]), "result": seen.get("result")})
        return rows
    finally:
        if life is not None:
            life.memory.close()
        shutil.rmtree(work, ignore_errors=True)
