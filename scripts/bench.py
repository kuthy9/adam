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

import copy
import json
import shutil
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:   # 直接 python scripts/bench.py 的时候也找得到 adam
    sys.path.insert(0, str(ROOT))

from adam.clock import FakeClock          # noqa: E402
from adam.config import Config            # noqa: E402
from adam.life import Life                # noqa: E402
from adam.llm import LLMRequest, LLMResult   # noqa: E402
from adam.notify import NullNotifier      # noqa: E402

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
    """平静的白天：不困，三个会自己涨的需要都不到成冲动的线，心情平静。"""
    v = life.inner.vitals
    v.sleep_pressure, v.overtime_h = 0.1, 0.0
    for k in QUIET_NEEDS:
        life.inner.needs[k] = 0.2
    feel(life, None)
