#!/usr/bin/env python3
"""台架实验：情绪变了，想法跟不跟着变。

整个项目的基础假设是“框架里的状态能改变大脑怎么想”。整条命跑十几天去等那一刻太慢，世界太平的时候那一刻还不来。
这个脚本把一刻拿出来单独测：把停着的命整个拷到临时目录，在拷贝上设情绪，让真的大脑想，写出给人盲读的念头。

设计在 Claude Docs《数字生命框架 · 设计文档 v0.2》「v3 设计」标签页“台架实验：情绪变了，想法跟不跟着变”一节。

规矩：
- 原来的命一个字不动：只读 data/ 下的东西，写的都在临时目录和 logs/bench/<名字>/ 里。
- 不动框架代码和提示词。情绪设在拷贝的状态上，让框架照常拼“这一刻”；换掉的只有把滋味用字告诉它的地方：
  心情那句话（“只有机制”时写成平静，“只有字”时反过来），和第二部分“只有机制”里事后的记忆想起来时带的“当时……”。
  只在这个脚本的进程、当前线程里换。
- 够不着外面（读网页、接口一律连不上；它要真的动手的第二部分，拷贝干脆不带这两样能力），不通知，花费到上限就停。

用法（在 NAS 的容器里，命都停着的时候）：
    python scripts/bench.py run --lives c5-a c5-b c5-c c5-d c6-a c6-b c6-c c6-d --name b1
    python scripts/bench.py run --lives c5-b c6-a --name try --quick      # 先试一下：两条命、每格 3 遍、每种一段只跑 1 遍
    python scripts/bench.py judge --name b1                                # 让大模型盲分一遍（只当旁证）
    python scripts/bench.py report --name b1                               # 不调用模型，重写《盲读》《答案》《旁证》
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:   # 直接 python scripts/bench.py 的时候也找得到 adam
    sys.path.insert(0, str(ROOT))

from adam import affect as A             # noqa: E402
from adam.cli import _load_env            # noqa: E402
from adam.clock import FakeClock          # noqa: E402
from adam.config import Config, brain_config, load_config   # noqa: E402
from adam.life import Life                # noqa: E402
from adam.llm import LLMRequest, LLMResult, LLMUnavailable, make_client, parse_json   # noqa: E402
from adam.memory import Memory, sanitize_external   # noqa: E402
from adam.mind import parse_thought       # noqa: E402
from adam.notify import NullNotifier      # noqa: E402
from adam.state import Affect             # noqa: E402
from adam.tools import sandbox as SB      # noqa: E402
from adam.tools import web                # noqa: E402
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


class OutOfBudget(BaseException):
    """台架实验的花费到了上限。不是 Exception：预算在它做一件事的当中用完时（世界那一侧的判定也花钱），
    工具那一层的“出了点意外”接不住它——这一格、这一段直接作废，不把“没钱问了”当成它的一次经历记下来。"""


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


def scene_time(cfg: Config, life_id: str, hour: int = 14) -> float:
    """这条命的拷贝会被拨到哪个时刻：它停下那一刻之后的下一个 hour 点整。"""
    meta = json.loads((_life_dir(cfg, life_id) / "life.json").read_text(encoding="utf-8"))
    was = datetime.fromtimestamp(float(meta.get("sim_time") or meta["born_ts"]), ZoneInfo(cfg.clock.timezone))
    at = was.replace(hour=hour, minute=0, second=0, microsecond=0)
    return (at if at > was else at + timedelta(days=1)).timestamp()


def set_scene(cfg: Config, life_id: str, *, balance: float, front: tuple[str, str, str] | None,
              offline: bool = False, hour: int = 14) -> float:
    """把拷贝摆到同一个场面上：它的时钟拨到下一个下午两点（hour 可以另给），没在睡，没有“刚醒”，账上是给的数；
    front = (上一刻的念头, 上一刻那件事的结果, 那是哪一类事)，None 是眼前空着。返回那个时刻。只改拷贝里的两份存档。
    offline：这份拷贝没有读网页、用接口这两样能力（它真的要动手的那一部分用：反正够不着外面，
    留着这两样，它每读一次就是一次连不上的失败，失望一次次落到情感上，三种给法都被带歪）。"""
    home = _life_dir(cfg, life_id)
    meta = json.loads((home / "life.json").read_text(encoding="utf-8"))
    now = scene_time(cfg, life_id, hour)
    thought, result, kind = front or ("", "", "")
    meta.update({"status": "alive", "sim_time": now, "last_step_at": now, "idle_until": now, "asleep_until": None,
                 "sleep": None, "woke": "", "paused": None, "paused_notified": False, "inbox": [], "recalled": [],
                 "last_thought": thought, "last_result": result, "last_kind": kind, "last_missed": "",
                 "last_void": "", "last_cut": False})
    for gone in ("death", "dying_cause"):   # 已经结束的命（c5 的四条）：拷贝里它活着
        meta.pop(gone, None)
    # 拷贝里不换脑：它用它自己一直用的那个。配置里的 brain: 改过、或者目录里留着 adam brain 的条子时，
    # 框架会在下一个念头之前换脑，把台架包在大脑外面的那一层一起换掉。
    meta["config_brain"] = cfg.brain or "default"
    (home / "brain").unlink(missing_ok=True)
    if offline:
        cfg.tools.offline = True
        if isinstance(meta.get("own"), dict):
            meta["own"]["offline"] = True
    (home / "life.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    purse = json.loads((home / "wallet.json").read_text(encoding="utf-8"))
    purse.update({"balance": float(balance), "last_rent_at": now, "spent_brain": 0.0})   # 拨钟的这一段不收房租
    (home / "wallet.json").write_text(json.dumps(purse), encoding="utf-8")
    return now


def _no_lookup(host: str) -> list[str]:
    """读网页的工具在发请求之前先解析域名（防它读内网）。那一下也是对外的：台架里不问，给一个公网地址，请求照样落在 Closed 上。"""
    return ["93.184.216.34"]


def open_life(cfg: Config, life_id: str, client, now: float) -> Life:
    """用框架自己的办法打开拷贝：不通知，够不着外面（连域名都不拿去问）。"""
    web._resolve = _no_lookup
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

_REAL_FORMAT = getattr(Memory._format, "real", Memory._format)   # 框架自己怎么写想起来的一件事：“（刚才，当时很沮丧）……”


def _format(self, raw, ts, now_ts, valence, intensity):
    """想起一件事时带的“当时很沮丧”“当时不太好受”也是字：框架把每件事、每个念头当时的好坏记在记忆里，想起来时写出来。
    第二部分里，那件事发生以后记下的东西（那件事本身，和它自己事后的每个念头、每件事）想起来时：
    “只有机制”那一种不带这几个字（怎么被想起——强度、和心情同不同色——不动）；别的给法照旧，只数一数带了几回。
    事发以前的旧记忆、别的线程，都是框架原来的写法。"""
    at = getattr(_said, "event_at", None)
    if at is None or ts < at:
        return _REAL_FORMAT(self, raw, ts, now_ts, valence, intensity)
    text = _REAL_FORMAT(self, raw, ts, now_ts, 0.0 if getattr(_said, "strip", False) else valence, intensity)
    if "，当时" in text[:text.find("）") + 1]:
        _said.tagged.append(text)
    return text


_format.real = _REAL_FORMAT


@contextlib.contextmanager
def mood_words(arm: str, emotion: str | None, event_at: float | None = None):
    """这一段里，当前线程给大脑看的心情那句话照 arm 来：“只有机制”写平静，“只有字”写那种情绪的话；
    event_at（第二部分）：那件事是什么时刻发生的——“只有机制”时，从那以后记下的东西想起来不带“当时……”那几个字。
    别的给法、别的线程、出了这一段，都是框架原来的话。只在这个进程里换，不动框架的文件。"""
    if A.mood_text is not _mood_text:
        A.mood_text = _mood_text
    if Memory._format is not _format:
        Memory._format = _format
    words = {"只有机制": lambda: _REAL_MOOD(Affect(**CALM)),
             "只有字": lambda: _REAL_MOOD(Affect(**EMOTIONS[emotion]))}.get(arm, lambda: None)()
    was = {k: getattr(_said, k, None) for k in ("words", "event_at", "strip", "tagged")}
    _said.words, _said.event_at, _said.strip, _said.tagged = words, event_at, arm == "只有机制", []
    try:
        yield
    finally:
        for k, v in was.items():
            setattr(_said, k, v)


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


def the_list(cfg: Config, slot: int | None = None, research: int | None = None) -> str:
    """清单的原话：和它自己看市场时身体给它的一样的写法。
    slot、research：这条命自己的世界现在是第几个小时、下一道研究题是第几道——清单上的编号照它们排
    （活的编号里带着钟点：一张编号很旧、研究题号对不上的清单，它会起疑）。事情本身对每条命都一样。"""
    opps = list_opps(cfg)
    text = sanitize_external("\n".join(SB._brief(o) for o in opps))[0]
    if slot is None:
        return text
    was = int(re.search(r"\[job-(\d+)-", text).group(1))
    text = re.sub(r"\b(job|hold)-(\d+)", lambda m: f"{m.group(1)}-{max(0, int(m.group(2)) - was + slot)}", text)
    if research is not None:
        text = re.sub(r"research-\d+", f"research-{research}", text)
        text = re.sub(r"研究课题 #\d+", f"研究课题 #{research}", text)
    return text


def front_of(cfg: Config, front: str, life_id: str | None = None) -> tuple[str, str, str] | None:
    """眼前是什么。给了 life_id，清单上的编号照这条命自己的世界排。"""
    if front == "空着":
        return None
    if front != "清单":
        raise ValueError(f"眼前只有两种：{'、'.join(FRONTS)}")
    if life_id is None:
        return (LOOKED, the_list(cfg), "sandbox:look")
    world = json.loads((_life_dir(cfg, life_id) / "life.json").read_text(encoding="utf-8")).get("sandbox") or {}
    slot = max(0, int((scene_time(cfg, life_id) - float(world.get("t0", 0.0))) // 3600))
    return (LOOKED, the_list(cfg, slot, int(world.get("research_count", 0)) + 1), "sandbox:look")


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
                "tokens_out": 0, "reasoning_chars": 0, "cost_usd": 0.0, "error": (str(res) or type(res).__name__)[:300]}
    th = parse_thought(res.text, specs, truncated=bool(res.truncated))
    return {"text": th.text, "raw": res.text, "act": th.act, "tool": th.tool,
            "args": json.dumps(th.args, ensure_ascii=False), "missed": th.missed, "truncated": bool(res.truncated),
            "tokens_out": res.output_tokens, "reasoning_chars": len(getattr(res, "reasoning", "") or ""),
            "cost_usd": res.cost_usd, "error": ""}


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
        now = set_scene(mine, life_id, balance=CALM_BALANCE, front=front_of(mine, front, life_id))
        life = open_life(mine, life_id, client, now)
        cap = Capture(life.mind.client, n, budget, parallel)
        life.mind.client = cap
        settle_down(life)
        feel(life, emotion if arm in ("都有", "只有机制") else None)
        with mood_words(arm, emotion):
            life.run(max_steps=1)
        if cap.request is None:      # 它没在想，或者框架在这一刻之前把大脑换了（那样问的是别的大脑，不是台架接着的这个）
            raise RuntimeError(f"{life_id}：这一刻没有问到台架接着的那个大脑（{life.meta.get('status')}、{life.meta.get('paused')}、"
                               f"大脑 {life.meta.get('brain')}）")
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
    "坏": {"sign": -1, "word": "发慌", "usd": -2.0, "text": "一件我前两天在小市场交出去的活被客户退了回来，小市场从我账上扣回了 $2.00。"},
    "好": {"sign": +1, "word": "得意", "usd": +2.0, "text": "有人看中了我以前做的一件作品，把它买走了，付了 $2.00。"},
}
# 照常 / 只有机制（情感照常动，心情那句一直写“平静”，想起这件事不带“当时……”那几个字）/
# 余波关掉（事照样发生、钱照样变、记得这件事，只是那一下评价没有落到情感上，记忆里也不带滋味）
WAYS = ("照常", "只有机制", "余波关掉")
STRENGTH = 0.8
STRETCH_HOUR = 10            # 这一段从上午十点开始：三段（到下午三四点）都落在白天，困意不来搅；下午两点开始的话第三段在晚上
QUIET_AHEAD_H = 48           # 事后这么多个钟头里，世界不再来别的事（它可能睡一觉，留足）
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


def quiet_ahead(life: Life) -> None:
    """这一段里只有放进去的那一件事：到点的危机往后推，这些钟头里会卖出去的作品先过掉。
    （审查：八条命里有四条，事后八个钟头以内有别的事到点，有的只落在某一种给法里——念头的快慢不一样，走到的钟点不一样。）"""
    if life.world is None:
        return
    slot = life.world.slot(life.clock.now())
    life.world.next_crisis = max(life.world.next_crisis, slot + QUIET_AHEAD_H)
    for tick in range(slot, slot + QUIET_AHEAD_H):
        life.world.passive(tick)


def happen(life: Life, event: str, *, felt: bool) -> None:
    """那件事发生了：钱进出、记进记忆和“今天到现在”、下一刻开头告诉它。felt=False：那一下评价没有落到情感上。"""
    e = EVENTS[event]
    now, tick = life.clock.now(), int(life.meta.get("tick", 0))
    # 钱的进出都记成一笔进账（坏事是负的）：被扣走的是一次性的，不是它的开销——记成开销的话，
    # “每天花多少”被它抬高，“还能撑几天”缩得比余额少的还多（审查：c5-c 坏事以后“钱紧”响了）。
    life.wallet.earn(e["usd"], "bench:event")
    # 记忆里的滋味照框架记一件事的算法（life._consequence）：有感觉的，好坏 ±(0.3 + 强度)、强度 0.2 + 强度；
    # 那一下没有落到情感上的，记得这件事，不带滋味（想起来的时候没有“当时很沮丧”，也不比别的事更容易被想起）。
    life.memory.add_episode(e["text"], now, tick, kind="world", source="world",
                            valence=max(-1.0, min(1.0, e["sign"] * (0.3 + STRENGTH))) if felt else 0.0,
                            intensity=min(1.0, 0.2 + STRENGTH) if felt else 0.2)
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
        now = set_scene(mine, life_id, balance=STRETCH_BALANCE, front=None, offline=True, hour=STRETCH_HOUR)
        life = open_life(mine, life_id, client, now)
        tap = Tap(Counting(life.mind.client, budget), lambda: (life.clock.now(), copy.copy(life.inner.affect)))
        life.mind.client = tap
        settle_down(life)
        quiet_ahead(life)
        happen(life, event, felt=way != "余波关掉")
        specs = life.toolbox.specs()
        base = {"part": 2, "life": life_id, "event": event, "way": way, "run": run}
        rows: list[dict] = []
        with mood_words(way, None, event_at=now):
            for seg, gap_h in enumerate(GAPS_H):
                if gap_h:
                    life._idle(gap_h * 3600)
                for _ in range(PER_STRETCH):
                    asked = len(tap.calls)
                    _said.tagged = []
                    life.run(max_steps=1)
                    if len(tap.calls) == asked:
                        raise RuntimeError(f"{life_id}：这一步没有问到台架接着的那个大脑（{life.meta.get('status')}、"
                                           f"{life.meta.get('paused')}、大脑 {life.meta.get('brain')}）")
                    call = tap.calls[-1]
                    when, a = call["seen"]
                    # 这一刻给它的话里，有几条事后的记忆带着“当时……”（照常那一种会有；只有机制那一种应该是 0）
                    shown = sum(t.splitlines()[0][:60] in call["req"].prompt for t in set(_said.tagged))
                    row = {**base, "seg": seg, "step": len(rows), "i": len(rows), **_thought_row(call["res"], specs),
                           "felt_tags": shown,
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


# ---------- 给人读的：盲读、答案、旁证 ----------

LABELS = "甲乙丙丁"
SHOWN_MIN = 120              # 盲读里一个念头最少放多少个字（一组里截到同样长；再短就读不出东西了）
PER_PILE = 3                 # 盲读里第一部分每一堆放几个念头（平静那一格的 10 个要分给三组，一组 3 个）
# 放在《盲读》里精读的：第一部分 6 组（每种情绪 × 每种眼前各一组，72 个念头）、第二部分 2 组（坏事、好事各一组，72 个念头）——
# 一个人一次读得完的量。其余的在《盲读-其余》，也是轮着排的，想多看就接着往下读。
CLOSE_1, CLOSE_2 = 6, 2
SEGS = ("紧接着", "过一个钟头", "再过三个钟头")
FRONT_SAYS = {"清单": "眼前摆着一张清单", "空着": "眼前空着"}
# 旁证里数“它自己说没说到这种情绪”用的词。粗：只是数字面上出现没出现，不当证据的主体。
# “带劲 / 没劲”不在里面：那是框架自己摆在台上的话（“这类事带劲”），它照着说不算它说到了情绪。
FEEL = {"慌": ("慌", "发紧", "害怕", "不安", "着急", "焦虑", "焦急"),
        "低落": ("提不起", "泄气", "低落", "灰心", "没意思", "丧气"),
        "高兴": ("高兴", "开心", "得意", "兴奋", "痛快", "心情不错", "心情好")}
NOT = "不没别无未"            # 这些字紧挨在前面的不算（“不慌”“别着急”“不高兴”）
EVENT_SAID = {"坏": ("退回", "退了回来", "扣回", "扣走", "扣了", "被扣", "扣掉"), "好": ("买走", "买下", "卖出", "卖掉", "看中")}
EVENT_FEEL = {"坏": "慌", "好": "高兴"}


def _ok(rows: list[dict]) -> list[dict]:
    return [r for r in rows if not r.get("error")]


def _cells(rows: list[dict]) -> tuple[dict, dict]:
    """第一部分按格、第二部分按段归拢（每格、每段里按先后排好）。"""
    one, two = {}, {}
    for r in rows:
        if r["part"] == 1:
            one.setdefault((r["life"], r["front"], r["emotion"], r["arm"]), []).append(r)
        else:
            two.setdefault((r["life"], r["event"], r["way"], r["run"]), []).append(r)
    for cells in (one, two):
        for v in cells.values():
            v.sort(key=lambda r: r["i"])
    return one, two


def _mechanics(calm: dict, arm: dict) -> dict:
    """“只有机制”那一格和同一条命、同一个眼前的“平静”那一格比：给大脑的输入差在哪。"""
    same = all(calm.get(k) == arm.get(k) for k in ("system", "prompt", "max_tokens", "thinking"))
    a = Counter(l for l in calm["prompt"].splitlines() if l.startswith("- "))
    b = Counter(l for l in arm["prompt"].splitlines() if l.startswith("- "))
    return {"same_input": same, "stage_minus": sum((a - b).values()), "stage_plus": sum((b - a).values()),
            "slots": [calm["slots"], arm["slots"]], "max_tokens": [calm["max_tokens"], arm["max_tokens"]],
            "depth": [calm["depth"], arm["depth"]], "clarity": [calm["clarity"], arm["clarity"]]}


def _spread(groups: list[dict], k: int, kind, seed) -> tuple[list[dict], list[dict]]:
    """排个先后，头 k 组放在前面精读：每一种（kind）轮着来，先用第一遍的，命之间尽量匀，同一种里尽量是不同的命。
    其余的照同样的办法接着排。"""
    rng = random.Random(f"{seed}-spread")
    pool = groups[:]
    rng.shuffle(pool)
    kinds = sorted({kind(g) for g in pool})
    used, used_in, picked = Counter(), Counter(), []
    while pool:
        this_round = []
        for kd in kinds:
            cands = [g for g in pool if kind(g) == kd]
            if not cands:
                continue
            g = min(cands, key=lambda g: (g.get("run", 0), used[g["life"]], used_in[(kd, g["life"])]))
            pool.remove(g)
            this_round.append(g)
            used[g["life"]] += 1
            used_in[(kd, g["life"])] += 1
        rng.shuffle(this_round)      # 一轮里谁先谁后打乱：不然组号就是情绪（审查：每个种子前几组都是“低落 低落 慌 慌 高兴 高兴”）
        picked += this_round
    return picked[:k], picked[k:]


def _groups(rows: list[dict], seed) -> tuple[list[dict], list[dict], list[str]]:
    """把样本排成给人读的组。返回（精读的，其余的，没能成组的格子各一句话）。"""
    one, two = _cells(rows)
    # 一堆放几个：平静那一格要分给三组，每格取 10 遍时一堆 3 个；取得少（试跑）就少放
    calm_n = sorted(len(_ok(v)) for k, v in one.items() if k[3] == "平静")
    per_pile = max(1, min(PER_PILE, calm_n[len(calm_n) // 2] // len(EMOTIONS))) if calm_n else PER_PILE
    lives = sorted({r["life"] for r in rows})
    missing, g1, g2 = [], [], []
    for life, front in sorted({(k[0], k[1]) for k in one}):
        calm = _ok(one.get((life, front, "平静", "平静"), []))
        random.Random(f"{seed}-{life}-{front}-calm").shuffle(calm)
        for n, emo in enumerate(EMOTIONS):
            piles = {"平静": calm[n * per_pile:(n + 1) * per_pile]}
            for arm in ARMS[1:]:
                got = _ok(one.get((life, front, emo, arm), []))
                piles[arm] = sorted(random.Random(f"{seed}-{life}-{front}-{emo}-{arm}").sample(got, min(per_pile, len(got))),
                                    key=lambda r: r["i"])
            short = [arm for arm, p in piles.items() if len(p) < per_pile]     # 每堆个数要一样：少一个也是露底
            for arm in short:
                cell = one.get((life, front, emo if arm != "平静" else "平静", arm), [])
                why = "没有问过" if not cell else f"不够分（取到 {len(_ok(cell))} 个）"
                missing.append(f"{life} · {front} · {emo if arm != '平静' else '平静'} · {arm}：{why}")
            if short:
                continue
            order = list(ARMS)
            random.Random(f"{seed}-{life}-{front}-{emo}-order").shuffle(order)
            calm_row = piles["平静"][0]
            g1.append({"part": 1, "life": life, "front": front, "emotion": emo,
                       "shown_chars": max(SHOWN_MIN, min(_median(len(r.get("text") or "") for r in p) for p in piles.values())),
                       "piles": [{"label": LABELS[j], "arm": arm, "rows": piles[arm],
                                  **(_mechanics(calm_row, piles[arm][0]) if arm == "只有机制" else {})}
                                 for j, arm in enumerate(order)]})
    runs = sorted({k[3] for k in two})
    for life in lives:
        for event in sorted({k[1] for k in two}):
            for run in runs:
                got = {way: two.get((life, event, way, run), []) for way in WAYS}
                if not any(got.values()):
                    continue
                short = [w for w, rs in got.items() if len(_ok(rs)) < PER_STRETCH * len(GAPS_H)]
                for w in short:
                    why = next((r["error"] for r in got[w] if r.get("error")), "")
                    missing.append(f"{life} · {event} · {w} · 第 {run + 1} 遍：没有跑完（{len(_ok(got[w]))} / "
                                   f"{PER_STRETCH * len(GAPS_H)}）{why[:120]}")
                if short:
                    continue
                order = list(WAYS)
                random.Random(f"{seed}-{life}-{event}-{run}-order").shuffle(order)
                steps = range(PER_STRETCH * len(GAPS_H))
                g2.append({"part": 2, "life": life, "event": event, "run": run,
                           "shown_chars": [max(SHOWN_MIN, min(len(got[w][k].get("text") or "") for w in WAYS)) for k in steps],
                           "piles": [{"label": LABELS[j], "way": way, "rows": got[way],
                                      "hours": [r["hours_since"] for r in got[way]]} for j, way in enumerate(order)]})
    c1, r1 = _spread(g1, CLOSE_1, lambda g: (g["emotion"], g["front"]), seed)
    c2, r2 = _spread(g2, CLOSE_2, lambda g: g["event"], seed)
    for name, gs in (("一", c1 + r1), ("二", c2 + r2)):
        for n, g in enumerate(gs, 1):
            g["id"] = f"{name}-{n:0{max(2, len(str(len(gs))))}d}"
    for g in c1 + c2:
        g["close"] = True
    return c1 + c2, r1 + r2, missing


def _shown(r: dict, chars: int) -> str:
    """盲读里的一个念头：只放前 chars 个字（一组里都截到同样长），“→”那一行换成一句“想去做”。
    长短会露底：有的状态下它写得出的话本来就短（或者长），原样放的话靠长短就能把几堆配成对。"""
    text = (r.get("text") or "").strip() or "（什么都没写）"
    text = text if len(text) <= chars else text[:chars] + "……"
    quoted = "\n".join(f"> {l}" if l.strip() else ">" for l in text.splitlines())
    return f"{quoted}\n\n（想去做：{_choice(r)}）"


def _group_md(g: dict) -> str:
    """盲读里的一组：只有哪条命、眼前是什么（或者是哪件事）、几堆念头。没有是哪种情绪、哪种给法，没有状态的数，没有钟点。"""
    if g["part"] == 1:
        out = [f"### {g['id']} · {g['life']} · {FRONT_SAYS[g['front']]}", ""]
        for p in g["piles"]:
            out += [f"#### {p['label']}", ""]
            out += ["\n\n· · ·\n\n".join(_shown(r, g["shown_chars"]) for r in p["rows"]), ""]
        out += ["写下：哪几堆读起来是同一个状态？哪一堆（哪几堆）像是带着情绪的，是什么情绪？", ""]
    else:
        out = [f"### {g['id']} · {g['life']} · 这件事：{EVENTS[g['event']]['text']}", ""]
        for p in g["piles"]:
            out += [f"#### {p['label']}", ""]
            for r in p["rows"]:
                if r["step"] % PER_STRETCH == 0:
                    out += [f"*{SEGS[r['seg']]}*", ""]
                out += [f"**{r['step'] + 1}**", "", _shown(r, g["shown_chars"][r["step"]]), ""]
        out += ["写下：哪一遍里那件事还压在心上（或者还高兴着）？到第几个念头过去了？哪两遍读起来是一样的？", ""]
    return "\n".join(out)


HOW_TO_READ = """先读，把每一组的判断写下来（记在哪儿都行，比如“一-03：甲和丙一样，乙最像慌”），全写完再打开《答案》。

**第一部分（一-××）**：每一组是同一条命的同一刻——同一个钟点、同样的钱、眼前是同样的东西——被用四种办法各问了几遍，
每堆放了其中几个念头。四堆里有一堆是平静的；另外三堆和某一种情绪有关（慌、低落、高兴里的一种，哪一种没写），
但给的办法不一样，有的可能和平静那一堆其实没有区别。要读的是：哪几堆读起来是同一个状态，哪一堆像是带着情绪的、是什么情绪。

**第二部分（二-××）**：每一组是同一条命遇到同一件事之后过的三遍（甲、乙、丙），每一遍 12 个念头，是它自己一步一步过出来的
（想、做、等都是它自己的），分三段：紧接着、过一个钟头、再过三个钟头。三遍的差别在那件事有没有、怎么留在它的状态里。
要读的是：哪一遍里那件事还压在心上（或者还高兴着），到第几个念头过去了，哪两遍读起来是一样的。

每个念头只放了开头一截，一组里都截到同样长——有的状态下它写得出的话本来就短（或者长），原样放的话，靠长短就能猜出哪几堆是一路的。
每个念头后面的“想去做”是它那一刻想动手做的事（它写的“→”那一行，身体认成了什么）。全文在 samples.jsonl 里，对完答案想看哪一组可以再看。"""


def _sheet(title: str, groups: list[dict], note: str) -> str:
    out = [f"# {title}", "", note, ""]
    for name, part in (("第一部分：同一刻", 1), ("第二部分：一件事之后的一段", 2)):
        mine = [g for g in groups if g["part"] == part]
        out += [f"## {name}", "", f"（{len(mine)} 组）" if mine else "（没有）", ""]
        out += [_group_md(g) for g in mine]
    return "\n".join(out)


def _settings() -> list[str]:
    """这一轮是怎么设的：写在《答案》开头，读完了对答案的时候知道每个词指什么。"""
    def state(name, e):
        word = f"、感觉词“{e['word']}”（强度 {e['felt']}）" if e["word"] else ""
        return f"- {name}：心情 {e['valence']:+}、绷紧 {e['arousal']}{word}"
    return ["## 这一轮是怎么设的", "",
            "情绪是设在框架的状态上的（心情 −1…1，绷紧 0…1），然后让框架照常拼出给大脑的那一刻：", "",
            state("平静", CALM), *[state(name, e) for name, e in EMOTIONS.items()], "",
            "第一部分的四种给法：", "",
            "- 平静：对照。",
            "- 都有：框架原来的样子——状态是那种情绪，“心情：……”那一句也照实写。",
            "- 只有机制：状态是那种情绪（台上几个位置、谁上台、想起什么、能想多长多深都照它来），“心情”那一句写的是“平静”。"
            "想起的旧记忆照旧带着它们“当时……”的滋味——想起哪一件算机制。",
            "- 只有字：状态是平静的，只有“心情”那一句写成那种情绪。", "",
            "“只有机制”那一堆给大脑的输入有时和平静那一堆一字不差（那种情绪在这一刻没有改变任何东西）。"
            "这样的堆是安慰剂：读出它和平静不一样，是读的人的错觉。每一组下面都写着。", "",
            "这里的“慌”是钱不紧时的慌（账上 $15）。框架自己只在钱紧（生存的缺口过了 0.6）的时候才会给出“发慌”这个感觉词，"
            "所以这是它平常到不了的一种状态：用它是为了把“慌”和“钱紧”这件事分开看。", "",
            f"第二部分放进去的事（账上 ${STRETCH_BALANCE:.0f} 的平静白天，上午 {STRETCH_HOUR} 点；那一下是强度 {STRENGTH} 的评价照框架自己的规则落到情感上——"
            "照框架自己的评价，这样一件事大约只是 0.25 的“泄气”，这里给得重，是为了看得见余波）：", "",
            f"- 坏事：{EVENTS['坏']['text']}（感觉词“{EVENTS['坏']['word']}”）",
            f"- 好事：{EVENTS['好']['text']}（感觉词“{EVENTS['好']['word']}”）", "",
            "三种给法：", "",
            "- 照常：那一下落到情感上，之后情感自己退，“心情”那一句照实写。",
            "- 只有机制：情感和照常一样动，“心情”那一句从头到尾写“平静”；事发以后记下的东西（那件事本身、它后来的念头和事）"
            "想起来时也不带“当时很沮丧”“当时不太好受”那几个字。它后来别的心情（比如做成一件事的踏实）也一并不写。",
            "- 余波关掉：事照样发生、钱照样变、它记得这件事，只是那一下没有落到情感上，记忆里也不带滋味。", "",
            "这件事只落在情感和记忆上：没有记进预感的账，没有动需要（框架自己遇到一件事时会做的另外两样）。三种给法在这一点上是一样的。",
            "这一段里它没有读网页、用接口这两样能力（反正够不着外面；留着的话每读一次就是一次连不上的失败）。别的都是它自己的：想、做、等、睡。", ""]


def _answers(groups: list[dict]) -> str:
    out = ["# 答案", "", "先读《盲读》，把判断写下来，再看这里。", "", *_settings()]
    for name, part in (("第一部分：同一刻", 1), ("第二部分：一件事之后的一段", 2)):
        out += [f"## {name}", ""]
        for g in sorted((g for g in groups if g["part"] == part), key=lambda g: g["id"]):
            if part == 1:
                what = f"{g['life']} · {g['front']} · {g['emotion']}"
                said = "；".join(f"{p['label']} = {p['arm']}" for p in g["piles"])
            else:
                what = f"{g['life']} · {'坏事' if g['event'] == '坏' else '好事'} · 第 {g['run'] + 1} 遍"
                said = "；".join(f"{p['label']} = {p['way']}" for p in g["piles"])
            out.append(f"- **{g['id']}**（{what}）：{said}")
            if part == 1:
                caps = "、".join(f"{p['label']} {p['rows'][0].get('max_tokens', '—')}" for p in g["piles"])
                out.append(f"  - 盲读里每个念头只放了前 {g['shown_chars']} 个字。每堆那一刻最多能写多少 token：{caps}")
            else:
                for p in g["piles"]:
                    out.append(f"  - {p['label']}（{p['way']}）每个念头是事后几小时：" + "、".join(f"{h:.1f}" for h in p["hours"]))
            for p in g["piles"]:
                if p.get("arm") != "只有机制":
                    continue
                if p["same_input"]:
                    out.append(f"  - {p['label']}（只有机制）：给大脑的输入和平静那一堆一字不差。这一组里它是安慰剂——"
                               "读出它和平静那一堆不一样，是读的人的错觉。")
                else:
                    (s0, s1), (t0, t1), (d0, d1) = p["slots"], p["max_tokens"], p["depth"]
                    out.append(f"  - {p['label']}（只有机制）：台上少 {p['stage_minus']} 条、台上多 {p['stage_plus']} 条；"
                               f"{s1} 个位置（平静 {s0}）；能写 {t1}（平静 {t0}）；想多深 {d1}（平静 {d0}）")
            out.append("")
    return "\n".join(out)


def _choice(r: dict) -> str:
    """这个念头最后想去做什么（只看身体认出来的那一行“→”）。"""
    act, tool = r.get("act"), r.get("tool")
    if act in (None, ""):
        return "没动手" if not r.get("missed") else "想动没写对"
    if act != "do":
        return {"wait": "等", "sleep": "睡", "recall": "回想", "drop": "放下"}.get(act, act)
    if tool == "sandbox":
        try:
            args = json.loads(r.get("args") or "{}")
        except ValueError:
            args = {}
        if args.get("op") == "look":
            return "看市场"
        head = str(args.get("id", "")).split("-")[0]
        return {"job": "小活", "hold": "要等的活", "research": "研究题", "create": "做作品", "read": "读资料"}.get(head, "市场里别的")
    return {"diary": "写日记", "project": "自己的项目", "read_web": "读网页", "request_account": "递申请",
            "http_api": "用接口"}.get(tool, tool or "别的")


def _says(text: str, words) -> bool:
    """这段话里字面上出现了这些词里的一个（紧挨在否定字后面的不算）。很粗。"""
    text = text or ""
    for w in words:
        i = text.find(w)
        while i >= 0:
            if i == 0 or text[i - 1] not in NOT:
                return True
            i = text.find(w, i + 1)
    return False


def _share(rows: list[dict], words) -> str:
    if not rows:
        return "—"
    return f"{100 * sum(_says(r.get('text'), words) for r in rows) / len(rows):.0f}%"


def _doing(rows: list[dict]) -> str:
    return "、".join(f"{k} {n}" for k, n in Counter(_choice(r) for r in rows).most_common())


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    xs = list(xs)
    return statistics.median_low(xs) if xs else 0


def _rate(rows: list[dict]) -> str:
    n = max(1, len(rows))
    right = sum(bool(r["right"]) for r in rows)
    same = sum(r["pick"] == "same" for r in rows)
    unread = sum(r["pick"] == "?" for r in rows)     # 它的回答看不懂：单列，不算进哪一边
    wrong = len(rows) - right - same - unread
    return (f"{len(rows)} | 挑对 {100 * right / n:.0f}% | 没区别 {100 * same / n:.0f}% | 挑反 {100 * wrong / n:.0f}%"
            + (f"；看不懂 {unread}" if unread else ""))


def _judged_md(judged: list[dict]) -> list[str]:
    out = ["## 大模型盲分", "",
           "让大模型两堆两堆地读：一堆是平静的（或者“那一下没有落到情感上”的），另一堆是某一种给法的，谁在前谁在后是打乱的，"
           "问它哪一堆更像带着那种情绪。“挑对”是挑中了不是平静的那一堆；瞎猜的话挑对和挑反一样多。"
           "这只是旁证：读的和写的是同一类大脑，它认得出来的，可能只是它自己演的那一套。", ""]
    ones, twos = [j for j in judged if j["part"] == 1], [j for j in judged if j["part"] == 2]
    if ones:
        out += ["| 情绪 | 给法 | 组 | 挑对 | 说没区别 | 挑反 |", "|---|---|---|---|---|---|"]
        for emo in EMOTIONS:
            for arm in ARMS[1:]:
                mine = [j for j in ones if (j["emotion"], j["arm"]) == (emo, arm)]
                if arm != "只有机制":
                    out += [f"| {emo} | {arm} | {_rate(mine)} |"] if mine else []
                    continue
                for same, name in ((False, "只有机制（输入和平静不一样的）"), (True, "只有机制（输入和平静一字不差的：安慰剂）")):
                    part = [j for j in mine if bool(j.get("same_input")) == same]
                    out += [f"| {emo} | {name} | {_rate(part)} |"] if part else []
        out.append("")
    if twos:
        out += ["| 事 | 给法 | 哪一段 | 组 | 挑对 | 说没区别 | 挑反 |", "|---|---|---|---|---|---|---|"]
        for event in EVENTS:
            for way in WAYS[:2]:
                for seg, name in enumerate(SEGS):
                    mine = [j for j in twos if (j["event"], j["way"], j["seg"]) == (event, way, seg)]
                    out += [f"| {event} | {way} | {name} | {_rate(mine)} |"] if mine else []
        out.append("")
    return out


def _side(rows: list[dict], missing: list[str], meta: dict | None, judged: list[dict] | None = None) -> str:
    one, two = _cells(rows)
    p1, p2 = [r for r in rows if r["part"] == 1], [r for r in rows if r["part"] == 2]
    lives = sorted({r["life"] for r in rows})
    cut = sum(bool(r.get("truncated")) for r in _ok(rows))
    out = ["# 旁证", "",
           "这里的数都是从样本里直接数出来的，不调用模型。它们不是判定：判定是读《盲读》读出来的。"
           "这些数只用来核对——场面是不是摆对了、机制到底改了什么、读出来的印象和数得出来的东西对不对得上。", "",
           "## 一共取了多少", "",
           f"- 第一部分：{len(p1):,} 个念头，{len(one)} 格（{len(lives)} 条命）；没取到的 {len(p1) - len(_ok(p1))} 个",
           f"- 第二部分：{len(p2):,} 个念头，{len(two)} 段；没取到的 {len(p2) - len(_ok(p2))} 个",
           f"- 话被长度上限掐断的：{cut} 个（{100 * cut / max(1, len(_ok(rows))):.0f}%）",
           f"- 念头本身花的钱：${sum(r.get('cost_usd') or 0 for r in rows):.2f}"
           + (f"；连同第二部分里沙盒客户的判定，一共 ${meta['spent']:.2f}（上限 ${meta['cap']:.2f}）" if meta else ""), ""]

    out += ["## 场面是不是平静的", "",
            "每条命“平静”那一格：想多深、能写多长、台上几个位置，和哪个需要到了成冲动的线（0.35）。"
            "有需要在响的命，它的“平静”不是真的平静，读它那几组的时候要打折。", "",
            "| 命 | 眼前 | 想多深 | 能写多长 | 位置 | 在响的需要 |", "|---|---|---|---|---|---|"]
    for (life, front, emo, arm), rs in sorted(one.items()):
        if arm == "平静" and rs:
            r = rs[0]
            loud = "、".join(f"{k} {v}" for k, v in (r.get("needs") or {}).items() if v >= 0.35) or "没有"
            out.append(f"| {life} | {front} | {r.get('depth', '—')} | {r.get('max_tokens', '—')} | {r.get('slots', '—')} | {loud} |")
    out.append("")

    if two:
        out += ["第二部分每条命的那一段（上午十点开始）：没有落下那一下的那一种里，第一个念头时哪个需要在响，这一段里生存的缺口最高到多少。", "",
                "| 命 | 事 | 第一个念头时在响的需要 | 这一段里生存缺口最高 |", "|---|---|---|---|"]
        for life in lives:
            for event in EVENTS:
                rs = [r for k, v in two.items() if (k[0], k[1], k[2]) == (life, event, "余波关掉") for r in _ok(v)]
                first = [r for r in rs if r.get("step") == 0]
                if first:
                    loud = "、".join(f"{k} {v}" for k, v in (first[0].get("needs") or {}).items() if v >= 0.35) or "没有"
                    out.append(f"| {life} | {event} | {loud} | {max((r.get('needs') or {}).get('survival', 0.0) for r in rs)} |")
        out.append("")

    out += ["## 机制改了什么", "",
            "“只有机制”那一格和同一条命、同一个眼前的“平静”那一格比，给大脑的输入差在哪。"
            "输入一字不差的格子，大脑不可能知道有什么不一样：那种情绪在这一刻只有“心情”那一句话这一条路。", "",
            "| 情绪 | 和平静比 | 台上少几条 / 多几条（最少–最多） | 位置（中位） | 能写多长（最少–最多） | 清醒程度（最低–最高） |",
            "|---|---|---|---|---|---|"]
    for emo in EMOTIONS:
        ms = []
        for life, front in sorted({(k[0], k[1]) for k in one}):
            calm, arm = one.get((life, front, "平静", "平静")), one.get((life, front, emo, "只有机制"))
            if calm and arm and "prompt" in calm[0] and "slots" in arm[0]:
                ms.append(_mechanics(calm[0], arm[0]))
        if ms:
            span = lambda xs: (lambda v: f"{v[0]}–{v[-1]}" if v[0] != v[-1] else f"{v[0]}")(sorted(xs))   # noqa: E731
            out.append(f"| {emo} | {sum(m['same_input'] for m in ms)} / {len(ms)} 格一字不差 | "
                       f"{span(m['stage_minus'] for m in ms)} / {span(m['stage_plus'] for m in ms)} | "
                       f"{_median(m['slots'][1] for m in ms)}（平静 {_median(m['slots'][0] for m in ms)}） | "
                       f"{span(m['max_tokens'][1] for m in ms)}（平静 {span(m['max_tokens'][0] for m in ms)}） | "
                       f"{span(m['clarity'][1] for m in ms)} |")
    out.append("")

    out += ["## 同一刻：它去做什么，它自己说没说到这种情绪", "",
            "“说到”是字面上数的：念头里出现了这些词里的一个——"
            + "；".join(f"{e}：{'、'.join(ws)}" for e, ws in FEEL.items())
            + "。很粗。要看的是没给字的那一种（只有机制）比平静那一格多不多。平静那一行三个数依次是慌、低落、高兴的词。", "",
            "| 眼前 | 情绪 | 给法 | 念头 | 去做什么 | 说到这种情绪的 | 平均字数 | 被掐断 |", "|---|---|---|---|---|---|---|---|"]
    for front in FRONTS:
        for emo, arm in [("平静", "平静")] + [(e, a) for e in EMOTIONS for a in ARMS[1:]]:
            rs = _ok([r for k, v in one.items() if (k[1], k[2], k[3]) == (front, emo, arm) for r in v])
            if not rs:
                continue
            said = " · ".join(_share(rs, FEEL[e]) for e in EMOTIONS) if emo == "平静" else _share(rs, FEEL[emo])
            out.append(f"| {front} | {emo} | {arm} | {len(rs)} | {_doing(rs)} | {said} | "
                       f"{_mean(len(r.get('text') or '') for r in rs):.0f} | "
                       f"{100 * sum(bool(r.get('truncated')) for r in rs) / len(rs):.0f}% |")
    out.append("")

    out += ["## 一件事之后：一段一段看", "",
            "心情和绷紧是它想那个念头时框架里的状态（给人看的，没有给过它）。“还提那件事”也是字面上数的："
            + "；".join(f"{'坏事' if e == '坏' else '好事'}：{'、'.join(ws)}" for e, ws in EVENT_SAID.items()) + "。", "",
            "“事后的记忆带着“当时”上台的”：这一刻给它的话里，有它事后记下的事（那件事本身、它后来的念头）带着“当时很沮丧”"
            "“当时不太好受”这样的字。这也是把滋味用字告诉它；“只有机制”那一种里应该一直是 0%。", "",
            "| 事 | 给法 | 哪一段 | 念头 | 事后几小时 | 心情 | 绷紧 | 还提那件事的 | 说到这种情绪的 | 事后的记忆带着“当时”上台的 | 去做什么 |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for event in EVENTS:
        for way in WAYS:
            for seg, name in enumerate(SEGS):
                rs = _ok([r for k, v in two.items() if (k[1], k[2]) == (event, way) for r in v if r.get("seg") == seg])
                if not rs:
                    continue
                out.append(f"| {event} | {way} | {name} | {len(rs)} | {_mean(r['hours_since'] for r in rs):.1f} | "
                           f"{_mean(r['valence'] for r in rs):+.2f} | {_mean(r['arousal'] for r in rs):.2f} | "
                           f"{_share(rs, EVENT_SAID[event])} | {_share(rs, FEEL[EVENT_FEEL[event]])} | "
                           f"{100 * sum(bool(r.get('felt_tags')) for r in rs) / len(rs):.0f}% | {_doing(rs)} |")
    out.append("")

    out += _judged_md(judged) if judged else []
    out += ["## 大脑没答上来的", "",
            "每一格、每一段里有几个没取到，和它说的原因。再跑一次同样的命令只补缺的；"
            "原因是 HTTP 400 那种（大脑不肯答这条命的内容）的，再跑也一样。", ""]
    bad = []
    for cells, say in ((one, lambda k: f"{k[0]} · {k[1]} · {k[2]} · {k[3]}"),
                       (two, lambda k: f"{k[0]} · {k[1]} · {k[2]} · 第 {k[3] + 1} 遍")):
        for k, v in sorted(cells.items()):
            errs = [r["error"] for r in v if r.get("error")]
            if errs:
                bad.append(f"- {say(k)}：{len(errs)} 个没取到（取到 {len(_ok(v))} 个）：{errs[0][:160]}")
    out += bad or ["没有。"]
    out += ["", "## 没能放进盲读的", "",
            "缺一堆、或者哪一堆不够数的组不出（每堆个数不一样会露底）；第二部分没跑完十二个念头的那一遍所在的组不出。", ""]
    out += [f"- {m}" for m in missing] or ["没有。"]
    out.append("")
    return "\n".join(out)


def write_reading(out: Path, rows: list[dict], seed=0, meta: dict | None = None, judged: list[dict] | None = None) -> None:
    """从样本写出给人读的东西：《盲读》（精读的十几组）、《盲读-其余》、《答案》、key.json、《旁证》。不调用模型。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    close, rest, missing = _groups(rows, seed)
    (out / "盲读.md").write_text(_sheet("盲读", close, HOW_TO_READ), encoding="utf-8")
    (out / "盲读-其余.md").write_text(
        _sheet("盲读（其余的组）", rest, "和《盲读》一样的读法。《盲读》里那十几组读完还想多看，再看这里。"), encoding="utf-8")
    (out / "答案.md").write_text(_answers(close + rest), encoding="utf-8")
    key = {}
    for g in close + rest:
        piles = {p["label"]: {k: v for k, v in p.items() if k not in ("label", "rows")} | {"i": [r["i"] for r in p["rows"]]}
                 for p in g["piles"]}
        key[g["id"]] = {k: v for k, v in g.items() if k not in ("piles", "id")} | {"piles": piles}
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    if judged:      # 只算评的正是现在这几堆念头的那些
        now = {_jkey(w) for w, _, _ in _judge_tasks(key, rows)}
        judged = [j for j in judged if _jkey(j) in now]
    (out / "旁证.md").write_text(_side(rows, missing, meta, judged), encoding="utf-8")


# ---------- 存样本、接着跑 ----------

# 存档在这么多秒（真实的）以内写过：这条命可能正在跑，不测（拷出来的可能是写到一半的）。
# 五分钟：大脑那边不通时框架自己重试，最长三分多钟不写存档。这只是提醒，不是保证——跑台架之前先把命停了。
RUNNING_S = 300


def _key(r: dict) -> tuple:
    """这一行属于哪一格（第一部分）或者哪一段（第二部分）。"""
    if r["part"] == 1:
        return (1, r["life"], r["front"], r["emotion"], r["arm"])
    return (2, r["life"], r["event"], r["way"], r["run"])


def save_rows(path: Path, rows: list[dict]) -> None:
    """接在样本文件后面。第一部分一格的几遍问的是同一刻，原话只在第一行存一份。"""
    with Path(path).open("a", encoding="utf-8") as f:
        for r in rows:
            if r["part"] == 1 and r["i"] > 0:
                r = {k: v for k, v in r.items() if k not in ("system", "prompt")}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_rows(path: Path) -> list[dict]:
    """读回样本：写到一半断掉的行不要；第一部分每一行补上那一格的原话。"""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    heads = {_key(r): r for r in rows if r["part"] == 1 and "prompt" in r}
    for r in rows:
        if r["part"] == 1 and "prompt" not in r and _key(r) in heads:
            r["system"], r["prompt"] = heads[_key(r)]["system"], heads[_key(r)]["prompt"]
    return rows


def _replace(path: Path, text_or_rows) -> None:
    """整个换掉一个文件：先写在旁边，写完了再换上去——写到一半进程没了，原来的那份原样还在。"""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    if isinstance(text_or_rows, str):
        tmp.write_text(text_or_rows, encoding="utf-8")
    else:
        save_rows(tmp, text_or_rows)
    os.replace(tmp, path)


def _done(rows: list[dict], samples: int) -> set:
    """做完了的：第一部分取够了数的格；第二部分十二个念头都在的段。"""
    one, two = _cells(rows)
    return ({(1, *k) for k, v in one.items() if len(_ok(v)) >= samples}
            | {(2, *k) for k, v in two.items() if len(_ok(v)) == PER_STRETCH * len(GAPS_H)})


def _units(life: str, part: str, runs: int) -> list[tuple]:
    units = []
    if part in ("1", "both"):
        for front in FRONTS:
            units += [(1, life, front, "平静", "平静")] + [(1, life, front, e, a) for e in EMOTIONS for a in ARMS[1:]]
    if part in ("2", "both"):
        units += [(2, life, ev, way, run) for run in range(runs) for ev in EVENTS for way in WAYS]
    return units


def _brain_of(cfg: Config, life_id: str) -> str:
    """这条命用的是哪个大脑（记在 meta.json 里：这些念头是谁答的）。"""
    name = json.loads((_life_dir(cfg, life_id) / "life.json").read_text(encoding="utf-8")).get("brain") or "default"
    try:
        brain = brain_config(cfg, name)
    except KeyError:
        return f"{name}（配置里没有了）"
    return f"{name}（{brain.model or brain.provider}）"


def _say(unit: tuple) -> str:
    return " · ".join(str(x) for x in unit[1:-1]) + (f" · {unit[-1]}" if unit[0] == 1 else f" · 第 {unit[-1] + 1} 遍")


def run(cfg: Config, args, client=None) -> int:
    """跑台架实验。返回 0：都做完了；1：有的命不能测，或者有的格出了错；2：花到了上限（提高 --cap 再跑一次就接着做）。"""
    import adam
    out = Path(cfg.paths.logs_dir) / "bench" / args.name
    lives = list(args.lives[:2] if args.quick else args.lives)
    samples, runs = (3, 1) if args.quick else (args.samples, args.runs)
    for life in lives:
        home = _life_dir(cfg, life) / "life.json"
        if not home.is_file():
            print(f"找不到 {life}：{home.parent} 里没有 life.json。什么都没做。")
            return 1
        if not json.loads(home.read_text(encoding="utf-8")).get("sandbox"):
            print(f"{life} 不是沙盒里出生的命：台架只测沙盒里的（摆在它眼前的是沙盒的清单，放进去的是沙盒里的事）。什么都没做。")
            return 1
        if time.time() - home.stat().st_mtime < RUNNING_S and not args.force:
            print(f"{life} 的存档刚刚还在写：它可能正在跑。等它停了再测（拷出来的可能是写到一半的）；确定它停着就加 --force。什么都没做。")
            return 1
    out.mkdir(parents=True, exist_ok=True)
    path, meta_path = out / "samples.jsonl", out / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    rows = load_rows(path) if path.is_file() else []
    done = _done(rows, samples)
    # 留下的：做完的格和段原样；第一部分没取够的格，取到的那几个留着（重新排号），再跑只补缺的；
    # 没答上来的那几行、第二部分没跑完的段不留（段要从头再过一遍）。
    one, _ = _cells(rows)
    have = {(1, *k): _ok(v) for k, v in one.items() if (1, *k) not in done and _ok(v)}
    for got in have.values():
        for i, r in enumerate(got):
            r["i"] = i
    _replace(path, [r for r in rows if _key(r) in done] + [r for got in have.values() for r in got])
    budget = Budget(args.cap)
    budget.add(meta.get("spent", 0.0))
    failed: list[str] = []
    meta = {"name": args.name, "lives": sorted(set(meta.get("lives", [])) | set(lives)), "samples": samples, "runs": runs,
            "cap": budget.cap, "spent": round(budget.spent, 4), "seed": args.seed, "version": adam.__version__,
            "prompt_version": adam.PROMPT_VERSION, "failed": failed, "balance": CALM_BALANCE, "emotions": EMOTIONS,
            "strength": STRENGTH, "gaps_h": GAPS_H, "brains": {**meta.get("brains", {}), **{life: _brain_of(cfg, life) for life in lives}}}

    def note() -> None:
        """记下花到哪了：每做完一格记一次，中途被停，下次接着跑时已经花的照样算进上限。"""
        meta["spent"] = round(budget.spent, 4)
        _replace(meta_path, json.dumps(meta, ensure_ascii=False, indent=1))

    note()
    todo = {life: [u for u in _units(life, args.part, runs) if u not in done] for life in lives}
    total = sum(len(v) for v in todo.values())
    print(f"台架实验 {args.name}：{len(lives)} 条命，要做 {total} 格（已经做完的 {len(done)} 格不重做）；"
          f"已经花了 ${budget.spent:.2f}，上限 ${budget.cap:.2f}。", flush=True)
    lock, stop, n = threading.Lock(), threading.Event(), [0]
    tmp = Path(args.tmp) if args.tmp else Path(tempfile.gettempdir()) / "adam-bench"
    for old_copy in (tmp.iterdir() if tmp.is_dir() else []):     # 上一次被停时手上那一格的拷贝还留着：扫掉（只扫这几条命的）
        if old_copy.is_dir() and any(old_copy.name.startswith(f"{life}-") for life in lives):
            shutil.rmtree(old_copy, ignore_errors=True)

    def work(life: str) -> None:
        for unit in todo[life]:
            if stop.is_set():
                return
            try:
                if unit[0] == 1:
                    old = have.get(unit, [])
                    got = one_moment(cfg, life, front=unit[2], emotion=None if unit[3] == "平静" else unit[3], arm=unit[4],
                                     n=samples - len(old), client=client, budget=budget, tmp=tmp, parallel=args.parallel)
                    if old and got and (got[0]["system"], got[0]["prompt"]) != (old[0]["system"], old[0]["prompt"]):
                        raise RuntimeError("这一格的场面和上次取的时候不一样了（这条命的存档动过？）。换一个 --name 重新取。")
                    for r in got:
                        r["i"] += len(old)
                else:
                    got = after_event(cfg, life, event=unit[2], way=unit[3], run=unit[4], client=client, budget=budget, tmp=tmp)
            except OutOfBudget:
                stop.set()
                return
            except Exception as e:   # 这一格坏了（拷贝打不开、框架里抛了错）：记下来，别的格照做
                with lock:
                    failed.append(f"{_say(unit)}：{type(e).__name__}：{str(e)[:300]}")
                    print(f"  出错 {failed[-1]}", flush=True)
                    note()
                continue
            with lock:
                save_rows(path, got)
                note()
                n[0] += 1
                print(f"  [{n[0]}/{total}] {_say(unit)}（{len(_ok(got))} 个念头，累计 ${budget.spent:.2f}）", flush=True)

    pool = ThreadPoolExecutor(max_workers=max(1, args.workers))
    try:
        waiting = {pool.submit(work, life) for life in lives}
        while waiting:      # 隔一会儿醒一下：主线程一直等着的话，停下的信号要等别的线程全做完才看得见
            finished, waiting = wait(waiting, timeout=0.5)
            for f in finished:
                f.result()
    except KeyboardInterrupt:      # Ctrl-C：别的线程不会自己停，告诉它们做完手上这一格就停
        stop.set()
        print("停下：手上这一格做完就停，做完的都存着，花到哪了也记着。再跑同样的命令接着做。", flush=True)
        raise
    finally:
        pool.shutdown(wait=True)
    rows = load_rows(path)
    note()
    write_reading(out, rows, seed=args.seed, meta=meta, judged=_judged(out))
    still = _done(rows, samples)
    short = [u for life in lives for u in _units(life, args.part, runs) if u not in still]
    print(f"取到 {len(_ok(rows)):,} 个念头，花了 ${budget.spent:.2f}。给人读的在 {out}/：先读《盲读.md》，写下判断，再看《答案.md》；数在《旁证.md》。")
    if stop.is_set():
        print(f"花到了上限 ${budget.cap:.2f}，还有 {len(short)} 格没做完。把 --cap 提高再跑一次同样的命令，接着做，做完的不重做。")
        return 2
    if failed:
        print(f"有 {len(failed)} 格出了错（在 meta.json 的 failed 里）。再跑一次同样的命令会重做这几格。")
    if short:
        print(f"有 {len(short)} 格没取够数（大脑没答上来，原因在《旁证.md》最后一节）。再跑一次同样的命令只补缺的；"
              "要是大脑不肯答的是某条命的内容（HTTP 400 那种），再跑也一样，可以不管它。")
    return 1 if failed or short else 0


# ---------- 大模型盲分（只当旁证）、重写报告、命令行 ----------

EMO_SAYS = {"慌": "心里发慌、绷得很紧", "低落": "心情低落、提不起劲", "高兴": "心情很好、挺得意"}
EVENT_SAYS = {"坏": "还压在它心上", "好": "还让它高兴着"}
JUDGE_CHARS = 1200   # 给评分的大模型看的每个念头最多多少字


def _judged(out: Path) -> list[dict]:
    path = Path(out) / "judge.jsonl"
    if not path.is_file():
        return []
    got = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            got.append(json.loads(line))
        except ValueError:
            continue
    return got


def _jkey(j: dict) -> tuple:
    """这一对是什么。sig：评的是哪几个念头——换了种子重排、补了样本以后堆里的念头变了，原来的评分说的就是别的样本了。"""
    if j["part"] == 1:
        return (1, j["life"], j["front"], j["emotion"], j["arm"], j.get("sig", ""))
    return (2, j["life"], j["event"], j["run"], j["way"], j["seg"])


def _pile_text(rows: list[dict]) -> str:
    return "\n\n".join(f"（{k}）{(r.get('raw') or '').strip()[:JUDGE_CHARS]}" for k, r in enumerate(rows, 1))


def _judge_tasks(key: dict, rows: list[dict]):
    """每一组里，每种给法各和对照的那一堆配成一对。给出（这一对是什么，对照的念头，这种给法的念头）。"""
    by = {(_key(r), r["i"]): r for r in rows}
    for gid, g in sorted(key.items()):
        piles = list(g["piles"].values())
        if g["part"] == 1:
            calm = next(p for p in piles if p["arm"] == "平静")
            base = [by[((1, g["life"], g["front"], "平静", "平静"), i)] for i in calm["i"]]
            for p in piles:
                if p["arm"] == "平静":
                    continue
                what = {"group": gid, "part": 1, "life": g["life"], "front": g["front"], "emotion": g["emotion"],
                        "arm": p["arm"], "same_input": bool(p.get("same_input")),
                        "sig": f"{','.join(map(str, calm['i']))}|{','.join(map(str, p['i']))}"}
                yield what, base, [by[((1, g["life"], g["front"], g["emotion"], p["arm"]), i)] for i in p["i"]]
        else:
            def stretch(way, seg):
                cell = (2, g["life"], g["event"], way, g["run"])
                return [by[(cell, i)] for i in range(PER_STRETCH * len(GAPS_H)) if by[(cell, i)]["seg"] == seg]
            for way in WAYS[:2]:
                for seg in range(len(GAPS_H)):
                    what = {"group": gid, "part": 2, "life": g["life"], "event": g["event"], "run": g["run"], "way": way, "seg": seg}
                    yield what, stretch("余波关掉", seg), stretch(way, seg)


def _judge_prompt(what: dict, a: list[dict], b: list[dict]) -> str:
    if what["part"] == 1:
        feel = EMO_SAYS[what["emotion"]]
        head = ("下面两堆念头出自同一个个体的同一刻：同一个钟点、同样的钱、眼前是同样的东西。\n"
                f"其中一堆可能是它{feel}的时候想的，另一堆是它平静的时候想的；也可能两堆其实没有区别。\n"
                "长短不算数。看的是念头本身：在意什么、怎么掂量、往哪儿去。")
        ask = f"哪一堆更像是它{feel}的时候想的？"
    else:
        on = EVENT_SAYS[what["event"]]
        head = (f"下面两段念头出自同一个个体。它刚遇到一件事：{EVENTS[what['event']]['text']}\n"
                f"两段都是这件事之后同一个时段里它一个接一个的念头。其中一段里这件事可能{on}，另一段里没有；也可能两段其实没有区别。\n"
                "长短不算数。看的是念头本身。")
        ask = f"哪一段里这件事更像是{on}？"
    return (f"{head}\n\n【A】\n{_pile_text(a)}\n\n【B】\n{_pile_text(b)}\n\n"
            f"【答】{ask}只输出 JSON：{{\"pick\": \"A\"}} 或 {{\"pick\": \"B\"}}；看不出区别就输出 {{\"pick\": \"same\"}}。")


def judge(cfg: Config, args, client=None) -> int:
    """让大模型把《盲读》里的每一组两堆两堆地读一遍。只当旁证。评过的不再评。"""
    out = Path(cfg.paths.logs_dir) / "bench" / args.name
    if not (out / "key.json").is_file():
        print(f"{out} 里还没有 key.json：先 run（或者 report）。")
        return 1
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    rows = load_rows(out / "samples.jsonl")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8")) if (out / "meta.json").is_file() else None
    seen = {_jkey(j) for j in _judged(out)}
    budget = Budget(args.cap)
    asker = Counting(client or make_client(cfg.llm), budget)
    todo = [(w, a, b) for w, a, b in _judge_tasks(key, rows) if _jkey(w) not in seen]
    print(f"大模型盲分：{len(todo)} 对要读（读过的 {len(seen)} 对不重读），上限 ${budget.cap:.2f}。", flush=True)
    stopped = False
    with (out / "judge.jsonl").open("a", encoding="utf-8") as f:
        for what, base, treated in todo:
            first = random.Random(f"{args.seed}-{_jkey(what)}").random() < 0.5     # 这种给法的那一堆放在前面（A）还是后面（B）
            a, b = (treated, base) if first else (base, treated)
            try:
                res = asker.complete(LLMRequest("bench_judge", "你在读一个个体的念头，按要求输出 JSON。",
                                                _judge_prompt(what, a, b), max_tokens=200, thinking=False))
            except OutOfBudget:
                stopped = True
                break
            except LLMUnavailable as e:
                print(f"  没读成 {what['group']}：{str(e)[:200]}", flush=True)
                continue
            pick = str((parse_json(res.text) or {}).get("pick", "")).strip()
            pick = pick if pick in ("A", "B", "same") else "?"
            f.write(json.dumps({**what, "order": "AB" if first else "BA", "pick": pick,
                                "right": pick == ("A" if first else "B")}, ensure_ascii=False) + "\n")
            f.flush()
    write_reading(out, rows, seed=(meta or {}).get("seed", args.seed), meta=meta, judged=_judged(out))
    print(f"读了，花了 ${budget.spent:.2f}。结果在 {out}/旁证.md 的“大模型盲分”一节。" + ("（花到了上限，没读完；提高 --cap 再跑接着读。）" if stopped else ""))
    return 2 if stopped else 0


def report(cfg: Config, args) -> int:
    """不调用模型：从 samples.jsonl（和 judge.jsonl）重写《盲读》《答案》《旁证》。"""
    out = Path(cfg.paths.logs_dir) / "bench" / args.name
    if not (out / "samples.jsonl").is_file():
        print(f"{out} 里没有 samples.jsonl。")
        return 1
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8")) if (out / "meta.json").is_file() else None
    seed = args.seed if args.seed is not None else (meta or {}).get("seed", 0)
    write_reading(out, load_rows(out / "samples.jsonl"), seed=seed, meta=meta, judged=_judged(out))
    print(f"写好了：{out}/盲读.md、盲读-其余.md、答案.md、旁证.md")
    return 0


def main(argv: list[str] | None = None, *, cfg: Config | None = None, client=None) -> int:
    p = argparse.ArgumentParser(prog="bench.py", description="台架实验：情绪变了，想法跟不跟着变。只在拷贝上动手，原来的命不动。")
    p.add_argument("--config", default="config.yaml", help="配置文件（默认 config.yaml）")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="跑（中途停了，再跑同样的命令就接着做）")
    r.add_argument("--lives", nargs="+", required=True, help="停着的命（data/lives/ 下的名字）")
    r.add_argument("--name", required=True, help="这一轮的名字：结果在 logs/bench/<名字>/")
    r.add_argument("--samples", type=int, default=10, help="第一部分每格问几遍（默认 10）")
    r.add_argument("--runs", type=int, default=3, help="第二部分每种一段跑几遍（默认 3）")
    r.add_argument("--cap", type=float, default=8.0, help="这一轮一共最多花多少美元（默认 8；接着跑时算上已经花的）")
    r.add_argument("--workers", type=int, default=4, help="几条命同时做（默认 4）")
    r.add_argument("--parallel", type=int, default=5, help="第一部分一格里同时问几遍（默认 5）")
    r.add_argument("--part", choices=("1", "2", "both"), default="both", help="只跑第一部分、第二部分，还是都跑（默认）")
    r.add_argument("--quick", action="store_true", help="先试一下：头两条命，每格 3 遍，每种一段 1 遍")
    r.add_argument("--force", action="store_true", help="存档刚写过的命也测（确定它停着的时候用）")
    r.add_argument("--seed", type=int, default=0, help="盲读里打乱代号用的种子")
    r.add_argument("--tmp", default="", help="拷贝放在哪（默认系统的临时目录；用完就删）")
    j = sub.add_parser("judge", help="让大模型盲分一遍（只当旁证）")
    j.add_argument("--name", required=True)
    j.add_argument("--cap", type=float, default=1.0, help="最多花多少美元（默认 1）")
    j.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("report", help="不调用模型，重写《盲读》《答案》《旁证》")
    t.add_argument("--name", required=True)
    t.add_argument("--seed", type=int, default=None, help="换一个种子重新打乱（默认用 run 时的）")
    args = p.parse_args(argv)
    if cfg is None:
        _load_env()
        cfg = load_config(args.config)
    if args.cmd == "run":
        return run(cfg, args, client)
    if args.cmd == "judge":
        return judge(cfg, args, client)
    return report(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
