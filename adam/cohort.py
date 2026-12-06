"""一批个体：同一份底稿基因，各不相同的个体特征，各自的沙盒世界，并排活完，最后出一份对照。

  adam cohort new c1 --base genomes/gen1.yaml --n 4   在 genomes/c1/ 下生成几份基因（出生前可以手改）
  adam cohort run c1                                   每个个体一个进程：沙盒 + 模拟时钟，跑到死或者花到每条命的上限
  adam cohort status c1                                看这一批现在怎么样

人和人的总基因差不多，不一样的是个体特征：性格、想要什么的轻重、韧性、精力、心情的底色，还有各自遇到的事。
所以一批个体共用底稿里的其余部分（硬规则、各条循环的强度、直觉），只在这些地方不同。

这里不调用模型，也不动任何个体的钱包：只生成基因文件、启动进程、读日志。
"""

from __future__ import annotations

import copy
import json
import math
import random
import statistics
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import __version__
from .affect import FELT, SETTLED
from .config import BodyConfig, Config, brain_config
from .filelock import Busy, locked
from .genome import Genome, load_genome, save_genome
from .intuition import DISLIKE, LIKE, Gut, kind_name
from .life import Life
from .logs import EventLog
from .needs import IMPULSE_AT
from .notify import make_notifier
from .reports import cut_before, cut_short, missed_move, unread
from .sleep import body_of
from .state import NEEDS

VARY = 0.3            # 每个特质在底稿值上下最多浮动多少
MOOD_VARY = 0.15      # 心情的底色（joy、anxiety）上下最多浮动多少
DEFAULT_CAP = 5.0     # 每条命调用大脑最多花多少真钱（美元）
PINNED_AT = 0.95      # 求新的缺口到这里算“顶着”
PANIC_AT = 0.6        # 生存的缺口到这里是发慌的线
# 体检的线。前三批真脑个体的毛病都是同一种形状：某件事重复得离谱，或者某个量卡在边上
# （c3：看市场 2,041 次、清单一字不差、同一句失败 683 次、胜任的缺口贴在 0、求新的顶在 1）。
# 这种形状不用事先知道毛病是什么就查得出来。“要看”不一定是毛病，是该停下来看一眼的地方。
CHECK_MIN = 300                    # 念头不到这么多，卡没卡住还看不出
MOVES_MAX, RUN_MAX = 0.2, 5        # 写法不认加话被掐断；连着没能动
FLAT_AT, FLAT_MAX = 0.02, 0.8      # 缺口在 0.02 以下算“贴在 0 上”；八成以上的时刻贴着就要看
PIN_MAX = 0.2                      # 顶在 PINNED_AT 以上的时刻超过两成就要看
STALE_MAX = 0.15                   # 同一个动作、一字不差的结果，占全部动作的多少
FAIL_MAX, FAIL_MIN_N = 0.05, 20    # 同一句失败的话：占全部动作的多少，而且至少多少次
ONE_KIND_MAX = 0.4                 # 一类事占全部动作的多少
CALM_WOUND_MAX = 0.5               # 让它绷紧的量里，“踏实”占多少
GAP_CN = {"competence": "胜任", "autonomy": "自主", "novelty": "求新"}   # 记账会出毛病的那三个（生存和休息跟着身体走）
# 一个需要的缺口大到成了冲动的时刻占多少算正常：（下限，上限，活够几天“没响过”才算数）。按汇总里写出来的整数百分比比。
# 求新是设计里事先定的线（“怎么知道修好了”：每条命在 10% 和 70% 之间，不能从一直响变成从不响）；它的缺口光靠时间一天多
# 就到冲动的线，活够两天就看得出。胜任和自主没有定过线，只报从不响（0%）和几乎一直响的——c3 是胜任 0/0/0/0%、自主 1/0/0/0%；
# 它们涨得慢，每天又有几件有感觉的事把它们打回去：按 c3 的做法回放，头四天是 0–1%，整条命 4–14%，所以活够十天才判“从不响”。
# 缺口可以一直在 0 到 0.3 之间来回、从不到冲动的线：FLAT、PIN 两条线都不沾，所以要单查（0.3.4 的审查按回放查出来的）。
LOUD_OK = {"competence": (0.01, 0.90, 10.0), "autonomy": (0.01, 0.90, 10.0), "novelty": (0.10, 0.70, 2.0)}
# 心事的强度顶着：c4（0.3.4）里项目那件心事 89 / 56 / 68 / 66% 的时刻在 0.95 以上（热度按次数往上加），它成了行为的主导。
HOT_AT, HOT_MAX = 0.95, 0.2
# 没发生的那一下（活不在了、项目不在、写法让身体没法去做）。0.3.5 起那句失败的话带着编号和时间，每次不一样，“同一句失败”
# 那条线归不到一起，所以单查。查的是“同一件事重复得离谱”：朝同一个目标（同一个编号、项目名、网址）去了多少次，
# 和“同一句失败”那条线一个形状（次数够多，而且占动作的份量够大）。用真的框架代码回放（0.3.5 的账）：c4 的做法（各 1,050 个
# 念头）是 14 / 9 / 20 / 13 次，占动作的 1.6 / 1.2 / 2.2 / 1.5%（交过的活又交、了结的研究题接着探）；c3 的做法（13–35 天的
# 长命）是 13 / 104 / 13 / 50 次，占 0.3 / 2.5 / 0.3 / 1.6%。长命里总有一件去了十来次，那不算；c4 那样的三条、c3 那两条算。
VOID_SAME_MAX, VOID_SAME_SHARE = 10, 0.01    # 同一件没发生的事：超过多少次，而且占全部动作的多少
# 占动作的多少只留一条兜底的线：同样的回放里八条命是 4.3–10.3%，而且带着这一版要修的毛病；去掉“交过的活又交”还有
# 2.1–5.8%（研究题写法上的岔子、过了时候的活）。这一下从 0.3.5 起不动任何账，所以半成不算毛病，到一成才看。
VOID_MAX = 0.1
# 情感卡在边上：长期紧张、绷紧顶着，或者心情贴底，超过两成的时刻。钱紧那一段还没有过真脑的数据（按 c3 的做法回放，
# 长期紧张会到 1.0）。压力大不是毛病，卡在边上才是。
EDGE_AT, LOW_AT, EDGE_MAX = 0.95, -0.9, 0.2
# 缺口一路往上顶：最后四分之一个念头的中位到了这里。审查用真的框架代码回放 c4：胜任四段的中位 0.03 → 0.14 → 0.51 → 0.85，
# 1000 个念头时“成了冲动 45%、顶着 4%”，别的线都报正常。
RISING_AT = 0.7
# --- 0.3.6 设计里“怎么知道修好了”的线（依据都在 c5 第一段：0.3.5，四条命各 1,050 个念头） ---
# 这几条只判它们为之而设的命：这一版起出生的（更早的日志里没有“交过又交”的标记、带劲的线在 0.20、不知道一刻能写多长），
# 睡眠的三条还要这条命的身体开着那两条规则（不困睡不着、睡够了就醒）。审查：原来不分，c5 的旧日志每条命多报 3–5 处。
# 投入：带劲的线从 0.20 挪到 0.15 以后，照 c5 的日志是 11 / 9 / 11 / 1% 的动作，几乎全是自己的项目。心情到 0.4 以上，没什么
# 滋味的事也会到线（0.3 × 心情）——那时投入的事会散在它做的每一类上。所以看集中不集中：投入的事里前两类占不到八成就要看
# （不到 20 件不判）。占动作的几成不是线：有一样热爱的事的命可以很高（审查照 c5-a 回放，最后一段 40%）。
# 整批：四分之三的命有过投入的时刻——够了就算数，不够要等都结束才判（c5 四条命第一次投入在第 156 / 522 / 510 / 654 个念头）。
ABSORB_TOP2, ABSORB_MIN_N, ABSORB_LIVES = 0.8, 20, 0.75
# 每天睡多久：身体要多少是它自己的钟点定的——24 × 清空 /（清空 + 攒满），居中的个体 8.0 小时，精力 0.35 / 0.8 的 8.8 / 6.5。
# 按完整的睡醒周期算（从第一次醒到最后一次醒；出生时不困，第一觉短，算进去每天少一个多钟头），不到三天不判。差一个半钟头
# 以上要看：少了是困意满了还硬撑，多了是身体的账不对。原来的线是“6.5 到 9.5 小时”、活够两天、分母算到此刻：审查用真回路
# 试算，精力 0.65 的个体 1,050 个念头时 6.0–6.2，白报。
SLEEP_TOL_H, SLEEP_DAYS = 1.5, 3.0
# “想歇”成了冲动的时刻：真回路试算，每晚十点睡是 27–29%，凌晨两点以后才睡的 45%；再高就是困着硬撑。只有上限：困了就去睡的命响得少
# （审查：原来的下限 15% 罚的是听身体话的）；“从来不困”已经由“不困睡不着”挡住——躺得下去的那一刻它一定响着。
REST_MAX = 0.55
# 躺下没睡着：它得自己学会不困睡不着，头两天不算；之后还占念头的 2% 以上，就是没学会（或者身体的线不对）。
SLEEPLESS_MAX, SLEEPLESS_FROM_DAY = 0.02, 3
# 被掐断的念头：c5 是 5–12%（它不知道这一刻能写多长）；一闪而过的念头里 19–53%。一闪而过不到 20 个不判。
CUT_MAX, FLASH_CUT_MAX, FLASH_MIN_N = 0.05, 0.15, 20
# 交过的活又交（result.tag == "again"，0.3.6 起才有这个标记）：c5 每条命 17–32 次，来源是记忆里旧清单的原话。
AGAIN_MAX = 10
RUN_ANY_MAX = 20                   # 连着没能动（写法不认和话被掐断都算）：c4-b 心算一道题连着 10 次，不是毛病；几十次就是了
SAME_LIST = "（和上次看的时候一样"       # 沙盒在清单没变时放在前面的那句话的开头（0.3.4 起才有）
STAGE_CN = {"concern": "心事", "gut": "预感", "impulse": "冲动", "memory": "记忆", "wander": "记忆", "lesson": "教训"}
ABLE_MIN = 0.05                    # 整批（设计的线）：至少一条命胜任成了冲动的时刻超过这么多
STARVED = ("饿死", "被自己的历史压垮")   # 钱用完的死因
PAUSE_WAIT_S = 60.0   # 大脑暂时出不来：等这么久（真实的秒）再试
MAX_PAUSES = 30       # 连着这么多次都出不来，就先停下；下次 cohort run 接着活

TRAIT_CN = {"curiosity": "好奇", "risk": "冒险", "obsession": "执念", "desperation": "绝境反应",
            "rule_bending": "规则感", "patience": "耐心", "sensitivity": "敏感", "impulsive": "冲动",
            "security": "求稳", "ambition": "好胜", "independence": "要自由", "resilience": "韧性", "stamina": "精力"}
STATUS_CN = {"alive": "活着", "dead": "已经结束", "dying": "临终", "hibernating": "休眠"}
HEADER = "# 批次 {name} 的个体 {id}：从底稿 {base} 生成。出生前可以手改；出生以后再改，对它不起作用。\n"


# --- 生成 ---
def _near(rng: random.Random, base: float, spread: float, lo: float, hi: float) -> float:
    v = round(base + rng.uniform(-spread, spread), 2)
    v = max(base - spread, min(base + spread, v))
    return max(lo, min(hi, v))


def _tag(i: int, n: int) -> str:
    return chr(ord("a") + i) if n <= 26 else f"{i + 1:02d}"


def spawn(base: Genome, name: str, n: int, like: str = "") -> list[Genome]:
    """从底稿生成 n 个个体。同一个批次名每次生成的都一样（方便复现），换个名字就是另一批人。
    like：照另一批的样子生成——特征、心情底色、世界种子都和那一批相同，只是编号用这一批的名字。
    框架改了以后让“同样的几个人”再活一次，改动的效果可以直接对比。"""
    out, seeds = [], set()
    for i in range(n):
        rng = random.Random(f"{like or name}-{i}")
        g = copy.deepcopy(base)
        g.id = f"{name}-{_tag(i, n)}"
        g.traits = {k: _near(rng, float(v), VARY, -1.0 if k == "desperation" else 0.0, 1.0)
                    for k, v in base.traits.items()}
        shift = round(rng.uniform(-MOOD_VARY, MOOD_VARY), 2)   # 心情的底色（joy - anxiety）整个挪这么多：两头各担一半
        g.emotion_baseline["joy"] = max(0.0, min(1.0, round(float(base.emotion_baseline["joy"]) + shift / 2, 3)))
        g.emotion_baseline["anxiety"] = max(0.0, min(1.0, round(float(base.emotion_baseline["anxiety"]) - shift / 2, 3)))
        seed = rng.randrange(1, 1_000_000)
        while seed in seeds:
            seed = rng.randrange(1, 1_000_000)
        seeds.add(seed)
        g.world_seed = seed    # 各自的沙盒世界：遇到的活、运气都不一样
        g.notes = f"批次 {name} 的个体：从 {base.id} 生成。个体特征在底稿值上下浮动（最多 {VARY}），其余和底稿相同。"
        if like:
            g.notes += f"和批次 {like} 的 {like}-{_tag(i, n)} 是同样的个体（同样的特征和世界种子）。"
        out.append(g)
    return out


def write(genomes: list[Genome], folder: str | Path) -> list[Path]:
    """把一批基因写成文件。已经有的不覆盖：Kris 可能手改过。"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for g in genomes:
        p = folder / f"{g.id}.yaml"
        if not p.exists():
            save_genome(g, p)
            base = g.notes.partition("从 ")[2].partition(" 生成")[0] or "底稿"
            p.write_text(HEADER.format(name=folder.name, id=g.id, base=base) + p.read_text(encoding="utf-8"),
                         encoding="utf-8")
        paths.append(p)
    return paths


def members(folder: str | Path) -> list[Path]:
    return sorted(Path(folder).glob("*.yaml"))


# --- 跑 ---
def prepare(cfg: Config, cap: float = DEFAULT_CAP, name: str = "") -> Config:
    """一批个体用的配置。原来的配置不动。
    - 一定是沙盒、模拟时钟（加速），每条命花的真钱一定有上限；
    - 够得着外面的世界【Kris】：读网页、通用 HTTP 接口都照配置来（config.yaml 里 tools.offline: true 可以关掉）；
    - 有自己的账号窗口（data/cohorts/<批次名>/accounts/）：没有人值守，申请只记下来、不通知；
      不和按真实时间活着的那条命混在一起。Kris 收回的钥匙在这里也算收回。"""
    cap = float(cap)
    if not (math.isfinite(cap) and cap > 0):
        raise ValueError("每条命的花费上限要大于 0：加速的命想一个念头就花一次真钱，不能没有上限。")
    fast = copy.deepcopy(cfg)
    fast.clock.simulated = True
    fast.world.mode = "sandbox"
    fast.wallet.life_cap_usd = cap
    fast.paths.desk = f"cohorts/{name}" if name else "cohorts"
    return fast


def live_one(cfg: Config, genome_path: str | Path, max_steps: int | None = None, sleep=None,
             max_pauses: int = MAX_PAUSES) -> str:
    """让一个个体活：没出生就出生，出生了就接着活，一直到死（或者步数用完）。cfg 要先过 prepare。"""
    sleep = sleep or time.sleep
    path = Path(genome_path)
    life_id = path.stem
    if (Path(cfg.paths.data_dir) / "lives" / life_id / "life.json").exists():
        life = Life.resume(life_id, cfg)      # 已经出生的接着活；死了的不会重生
    else:
        life = Life.birth(load_genome(path), cfg, life_id=life_id, make_current=False)
    pauses = 0
    while True:
        before = life.tick
        status = life.run(max_steps)
        if status != "paused" or max_steps is not None:
            return status
        if not (life.meta.get("paused") or {}).get("retry", True):   # 密钥不对、没钱了：等也没用，要人来修
            return status
        pauses = 0 if life.tick > before else pauses    # 中间想成过，就重新数
        if pauses >= max_pauses:                        # 大脑一直出不来：先停下，不在这里空等
            return status
        pauses += 1
        sleep(PAUSE_WAIT_S)


def run(cfg: Config, name: str, folder: str | Path, cap: float = DEFAULT_CAP, serial: bool = False,
        max_steps: int | None = None, config_path: str | None = None, child: list[str] | None = None) -> dict:
    """跑一批：默认每个个体一个进程，并排跑；serial=True 就在这个进程里一个接一个跑。
    一个个体出了事不连累别的。全部停下以后写汇总、通知 Kris，返回汇总。"""
    paths = members(folder)
    if not paths:
        raise ValueError(f"{folder} 里没有基因文件。先运行：adam cohort new {name} --base genomes/gen1.yaml")
    fast = prepare(cfg, cap, name)   # 上限不对的话，在这里就停下
    out_dir = Path(cfg.paths.logs_dir) / "cohorts" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    try:   # 同一批不能同时跑两遍：两个进程抢着替同一个个体想，念头会想两次、钱会花两次、日志会乱
        with locked(out_dir / "run.lock", wait=False):
            return _run(cfg, fast, name, folder, paths, out_dir, cap, serial, max_steps, config_path, child)
    except Busy:
        raise ValueError(f"批次 {name} 正在跑（另一个 adam cohort run 还没停）。等它停下，或者先把它停掉。") from None


def _run(cfg, fast, name, folder, paths, out_dir, cap, serial, max_steps, config_path, child) -> dict:
    all_dead = all(_json(Path(cfg.paths.data_dir) / "lives" / p.stem / "life.json").get("status") == "dead"
                   for p in paths)
    errors: dict[str, str] = {}
    if serial:
        for p in paths:
            try:
                live_one(fast, p, max_steps)
            except Exception as exc:
                errors[p.stem] = f"{type(exc).__name__}: {exc}"[:500]
    else:
        if not config_path:
            raise ValueError("并排跑要知道配置文件在哪（每个个体的进程都要读它）。")
        cmd = list(child or [sys.executable, "-m", "adam.cli"])
        procs = []
        old = None
        try:   # 被停掉（SIGTERM）时也要走到下面的 finally：不能把各个个体的进程留在后面接着花钱
            old = signal.signal(signal.SIGTERM, _stop)
        except ValueError:   # 不在主线程里：装不了，那就只靠 Ctrl-C 那条路
            pass
        try:
            for p in paths:
                log = open(out_dir / f"{p.stem}.out", "a", encoding="utf-8")
                args = cmd + ["--config", str(config_path), "cohort", "_one", str(p), "--cap", str(cap)]
                if max_steps is not None:
                    args += ["--max-steps", str(max_steps)]
                procs.append((p, log, subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)))
            for p, _, proc in procs:
                code = proc.wait()
                if code != 0:
                    errors[p.stem] = f"进程以 {code} 退出：{_tail(out_dir / f'{p.stem}.out')}"[:500]
        finally:
            for _, log, proc in procs:
                if proc.poll() is None:   # 这边被打断了：把它们也停下。每个念头之后都存过盘，下次接着活
                    proc.terminate()
                log.close()
            if old is not None:
                signal.signal(signal.SIGTERM, old)
    summary = summarize(cfg, name, folder, errors, cap)
    path = write_summary(cfg, summary)
    if not all_dead:   # 开跑之前就全都死了：这一次什么也没发生，不再通知一遍（容器被反复拉起时也不会刷屏）
        make_notifier(cfg.notify).send(f"一批个体停下了：{name}", f"{brief(summary)}\n汇总在 {path}")
    return summary


def _stop(signum, frame):
    raise SystemExit(128 + signum)


def _tail(path: Path) -> str:
    """那个进程最后说的一句话（出了事的话，cohort _one 会在最后用一句人话说明）。"""
    try:
        text = [x for x in path.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
    except OSError:
        return ""
    return text[-1][:400] if text else ""


# --- 汇总（只读日志和存档） ---
def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _json_list(path: Path) -> list:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [x for x in data if isinstance(x, dict)] if isinstance(data, list) else []


def _row(cfg: Config, path: Path, error: str = "", name: str = "") -> dict:
    life_id = path.stem
    row = {"id": life_id, "status": "没跑完" if error else "没出生", "cause": "", "error": error, "stopped": "",
           "version": "", "brain": "",
           "traits": {}, "mood": None, "world_seed": None, "days": 0.0, "thoughts": 0, "spent_brain": 0.0,
           "balance": None, "earned": 0.0, "depth": {}, "panics": 0, "truncated": 0.0,
           "tastes": {"like": [], "dislike": []}, "grind_acts": 0, "absorbed_acts": 0, "sleeps": 0,
           "account_requests": {}, "missed": 0.0, "unread": 0.0, "cut_short": 0.0, "missed_run": 0,
           "flash_cap": None, "flash_floor": None,
           "seed_usd": None, "rent_usd_per_day": None,
           "sleep_h_per_day": 0.0, "nap_h_per_day": 0.0,
           "loud": {}, "novelty_pinned": None, "survival_over": None, "relieved": 0, "felt_acts": 0, "wound_by": {},
           "flat": {}, "pinned": {}, "acts": 0, "stale_share": 0.0, "stale_most": None, "fail_most": None,
           "kw_blocked": 0, "review_ok": None, "checks": [],
           "arrow_run": 0, "hot_share": None, "stage_first": {}, "same_list": None, "looks": 0,
           "void_share": None, "void_n": 0, "void_most": None, "edge": {}, "late": {},
           "absorbed_share": None, "sleepless_n": 0, "sleepless_share": None, "sleepless_late": 0,
           "flash_n": 0, "flash_cut": None, "flash_cut_n": 0, "again_n": 0, "body": None,
           "sleep_cycle_h": None, "sleep_cycle_days": None, "sleep_need_h": None, "absorbed_top2": None, "absorbed_by": [],
           "strain_max": 0.0, "health": None, "most_done": []}
    data = Path(cfg.paths.data_dir) / "lives" / life_id
    meta = _json(data / "life.json")
    try:   # 出生了的，看它出生时带的基因；还没出生的，看文件
        genome = Genome(**meta["genome"]) if meta else load_genome(path)
    except Exception:
        genome = None
    if genome is not None:
        row["traits"] = {k: round(float(v), 2) for k, v in genome.traits.items()}
        row["mood"] = round(genome.emotion_baseline["joy"] - genome.emotion_baseline["anxiety"], 2)
        row["world_seed"] = genome.world_seed
    if not meta:
        return row
    if not error:
        row["status"] = meta.get("status", "alive")
    row["cause"] = (meta.get("death") or {}).get("cause") or meta.get("dying_cause") or ""
    row["version"], row["brain"] = str(meta.get("version") or ""), str(meta.get("brain") or "")
    if meta.get("paused") and meta.get("status") == "alive":   # 还活着，但停在大脑出不来的地方
        row["stopped"] = f"大脑出不来：{meta['paused'].get('error') or '原因不明'}"
    row["thoughts"] = int(meta.get("tick", 0))
    row["days"] = round(max(0.0, float(meta.get("sim_time", 0)) - float(meta.get("born_ts", 0))) / 86400, 1)
    row["health"] = round(float(((meta.get("inner") or {}).get("vitals") or {}).get("health", 0.0)), 2)
    wallet = _json(data / "wallet.json")
    row["spent_brain"] = round(float(wallet.get("spent_brain", 0.0)), 4)
    row["balance"] = round(float(wallet.get("balance", 0.0)), 2)
    ledger = EventLog(data, life_id).read("ledger.jsonl")   # 只是借它读一个逐行的 JSON 文件：写到一半的行会跳过
    row["earned"] = round(sum(float(x.get("usd", 0.0)) for x in ledger if x.get("kind") == "earn"), 2)
    log = EventLog(Path(cfg.paths.logs_dir) / "lives" / life_id, life_id)
    decisions = [d for d in log.read("decisions.jsonl") if d.get("kind") == "thought"]
    events = log.read("events.jsonl")
    # 这条命出生时带的种子钱和房租：配置文件里要是还压着旧的数（它盖过默认值），在这里看得出来
    born = next((e for e in events if e.get("kind") == "birth" and e.get("seed_usd") is not None), None)
    row["seed_usd"] = float(born["seed_usd"]) if born else None
    rent = (meta.get("own") or {}).get("rent_usd_per_day")
    row["rent_usd_per_day"] = float(rent) if rent is not None else None
    row["body"] = (meta.get("own") or {}).get("body")   # 身体的钟点和睡眠的两条规则，出生时定下（0.3.6 起才记）
    slept = [float(e.get("hours") or 0.0) for e in events if e.get("kind") == "sleep"]
    naps = [float(e.get("hours") or 0.0) for e in events if e.get("kind") == "nap"]   # 小睡另记（c3：每天还有 3–4 小时）
    row["sleeps"] = len(slept)
    row["sleep_h_per_day"] = round(sum(slept) / row["days"], 1) if row["days"] >= 1 else 0.0
    row["nap_h_per_day"] = round(sum(naps) / row["days"], 1) if row["days"] >= 1 else 0.0
    # 按完整的睡醒周期算每天睡多久：从第一次醒到最后一次醒（wake 事件里它的时钟上的钟点，0.3.6 起才记）
    wakes = sorted((float(e["at"]), float(e.get("hours") or 0.0)) for e in events if e.get("kind") == "wake" and e.get("at") is not None)
    if len(wakes) >= 2 and wakes[-1][0] > wakes[0][0]:
        span = (wakes[-1][0] - wakes[0][0]) / 86400
        row["sleep_cycle_days"], row["sleep_cycle_h"] = round(span, 1), round(sum(h for _, h in wakes[1:]) / span, 1)
    full, clear = _hours(row["body"])
    if genome is not None and full and clear:   # 这条命自己的身体每天要睡多久（精力足的醒得久、睡得少）
        own = body_of(genome, BodyConfig(awake_hours_to_full=full, sleep_hours_to_clear=clear))
        row["sleep_need_h"] = round(24 * own.sleep_hours_to_clear / (own.sleep_hours_to_clear + own.awake_hours_to_full), 1)
    if decisions:
        n = len(decisions)
        row["depth"] = {k: round(v / n, 3) for k, v in Counter(d.get("depth") or "normal" for d in decisions).items()}
        row["panics"] = sum(1 for d in decisions if (d.get("appraisal") or {}).get("word") == "发慌")
        row["relieved"] = sum(1 for d in decisions if (d.get("appraisal") or {}).get("word") == "松了口气")
        # 需要响没响：每个缺口大到成了冲动的时刻占多少。一直是 0 或一直顶着，这个需要多半没在照设计工作
        gaps = [d["needs"] for d in decisions if isinstance(d.get("needs"), dict)]
        if gaps:
            share = lambda k, line: round(sum(1 for x in gaps if float(x.get(k) or 0.0) >= line) / len(gaps), 3)   # noqa: E731
            row["loud"] = {k: share(k, IMPULSE_AT) for k in NEEDS}
            row["novelty_pinned"], row["survival_over"] = share("novelty", PINNED_AT), share("survival", PANIC_AT)
            row["pinned"] = {k: share(k, PINNED_AT) for k in GAP_CN}
            row["flat"] = {k: round(sum(1 for x in gaps if float(x.get(k) or 0.0) <= FLAT_AT) / len(gaps), 3)
                           for k in GAP_CN}
            tail = gaps[-max(1, len(gaps) // 4):]                # 最后四分之一：是不是还在一路往上
            row["late"] = {k: round(statistics.median(float(x.get(k) or 0.0) for x in tail), 3) for k in GAP_CN}
        moods = [d["affect"] for d in decisions if isinstance(d.get("affect"), dict)]
        if moods:
            at = lambda k, hit: round(sum(1 for m in moods if hit(float(m.get(k) or 0.0))) / len(moods), 3)   # noqa: E731
            row["edge"] = {f"长期紧张在 {EDGE_AT} 以上": at("strain", lambda v: v >= EDGE_AT),
                           f"绷紧在 {EDGE_AT} 以上": at("arousal", lambda v: v >= EDGE_AT),
                           f"心情在 {LOW_AT} 以下": at("valence", lambda v: v <= LOW_AT)}
        # 卡住的迹象：同一个动作（同样的能力、同样的参数）又得到一字不差的结果；同一句失败的话反复出现
        last, stale, fails, gone = {}, Counter(), Counter(), Counter()
        for d in decisions:
            res = d.get("result")
            if d.get("act") != "do" or not isinstance(res, dict):
                continue
            row["acts"] += 1
            obs = str(res.get("observation") or "")
            if res.get("void") or res.get("activity") == "sandbox:none" or (d.get("gut") or {}).get("kind") == "sandbox:none":
                row["void_n"] += 1
                gone[_target(d.get("args"))] += 1
            if not res.get("ok"):
                fails[obs[:40]] += 1
                continue
            a = d.get("args")
            key = (str(d.get("tool")), a if isinstance(a, str) else json.dumps(a, ensure_ascii=False, sort_keys=True))
            if obs and last.get(key) == obs:
                stale[str(d.get("intent") or d.get("tool"))] += 1
            last[key] = obs
        if row["acts"]:
            row["stale_share"] = round(sum(stale.values()) / row["acts"], 3)
            if stale:
                what, k = stale.most_common(1)[0]
                row["stale_most"] = {"what": what, "n": k}
            if fails:
                said, k = fails.most_common(1)[0]
                row["fail_most"] = {"said": said, "n": k, "share": round(k / row["acts"], 3)}
        # 让它绷紧的是什么：每件有感觉的事让它绷紧 0.6 × 强度，按感觉词分。0.3.5 起安稳的感觉（踏实、松了口气）不再让它绷紧
        wound = Counter()
        calm_winds = _version(decisions[0].get("version")) < (0, 3, 5)
        for d in decisions:
            ap = d.get("appraisal") or {}
            if d.get("act") == "do" and float(ap.get("strength") or 0.0) >= FELT:
                row["felt_acts"] += 1
                if calm_winds or ap.get("word") not in SETTLED:
                    wound[ap.get("word") or "（说不上来）"] += 0.6 * float(ap["strength"])
        total = sum(wound.values())
        row["wound_by"] = {w: round(v / total, 2) for w, v in wound.most_common(5)} if total > 0 else {}
        row["truncated"] = round(sum(1 for d in decisions if d.get("truncated")) / n, 3)
        # 一闪而过的念头实际用过的最大长度上限：配置里要是还写着旧的数，这里看得出来
        caps = [int((d.get("params") or {}).get("max_tokens") or 0) for d in decisions if d.get("depth") == "flash"]
        if row["acts"]:
            row["void_share"] = round(row["void_n"] / row["acts"], 3)
            gone.pop("", None)
            if gone:
                what, k = gone.most_common(1)[0]
                row["void_most"] = {"what": what, "n": k, "share": round(k / row["acts"], 3)}
        caps = [c for c in caps if c > 0]
        row["flash_cap"], row["flash_floor"] = (max(caps), min(caps)) if caps else (None, None)
        row["missed"] = round(sum(1 for d in decisions if missed_move(d)) / n, 3)   # 老口径，每小时摘要用的那个
        lost = [unread(d) for d in decisions]        # 写法不认：写完了一行“→”，身体没认出来
        cut = [cut_short(d) for d in decisions]      # 话被掐断：被长度上限掐断（“→”之前，或“→”那一行里），没能动
        row["unread"] = round(sum(lost) / n, 3)
        row["cut_short"] = round(sum(cut) / n, 3)
        run = arrow = 0
        for d, x, y in zip(decisions, lost, cut):    # 连着没能动：两样都算
            run = run + 1 if x or y else 0
            row["missed_run"] = max(row["missed_run"], run)
            # 连着写了“→”却没动成：还没写到“→”就被掐断的不算——那是在想，不是身体不认（c4-b 心算一道题，连着十个念头写满）
            arrow = arrow + 1 if x or (y and not cut_before(d)) else 0
            row["arrow_run"] = max(row["arrow_run"], arrow)
        # 舞台：心事有没有顶着，谁排在第一位（0.3.2 起的日志才有 stage）
        staged = [d["stage"] for d in decisions if isinstance(d.get("stage"), list) and d["stage"]]
        if staged:
            heat = lambda st: max([float(c.get("sal") or 0.0) for c in st if c.get("src") == "concern"] + [0.0])   # noqa: E731
            row["hot_share"] = round(sum(1 for st in staged if heat(st) >= HOT_AT) / len(staged), 3)
            first = Counter(str(st[0].get("src")) for st in staged)          # 上台的排在前面，第一个就是最强的
            row["stage_first"] = {k: round(v / len(staged), 3) for k, v in first.most_common()}
        # 清单没变还接着看（0.3.4 起沙盒才说“和上次一样”，更早的日志看不出）
        looks = [str((d.get("result") or {}).get("observation") or "") for d in decisions
                 if d.get("act") == "do" and d.get("tool") == "sandbox" and (d.get("gut") or {}).get("kind") == "sandbox:look"]
        row["looks"] = len(looks)
        if looks and _version(decisions[0].get("version")) >= (0, 3, 4):
            row["same_list"] = round(sum(1 for o in looks if o.startswith(SAME_LIST)) / len(looks), 3)
        row["grind_acts"] = sum(1 for d in decisions if (d.get("engage") or {}).get("how") == "grind")
        row["absorbed_acts"] = sum(1 for d in decisions if (d.get("engage") or {}).get("how") == "absorbed")
        if row["acts"]:
            row["absorbed_share"] = round(row["absorbed_acts"] / row["acts"], 3)
        keen = Counter(str((d.get("gut") or {}).get("kind") or "") for d in decisions if (d.get("engage") or {}).get("how") == "absorbed")
        if keen:   # 投入的事落在哪几类上：有一两样热爱的事，还是做什么都带劲
            total = sum(keen.values())
            row["absorbed_top2"] = round(sum(c for _, c in keen.most_common(2)) / total, 2)
            row["absorbed_by"] = [{"what": kind_name(k), "share": round(c / total, 2)} for k, c in keen.most_common(3)]
        flash = [d for d in decisions if d.get("depth") == "flash"]
        row["flash_n"], row["flash_cut_n"] = len(flash), sum(1 for d in flash if d.get("truncated"))
        row["flash_cut"] = round(row["flash_cut_n"] / len(flash), 3) if flash else None
        row["again_n"] = sum(1 for d in decisions if (_res(d)).get("tag") == "again")
        # 躺下没睡着：头两天不算（它得自己学会不困睡不着）
        day_of = {int(d["tick"]): int(d.get("day") or 0) for d in decisions if d.get("tick") is not None}
        awake = [e for e in events if e.get("kind") == "sleepless"]
        late_n = sum(1 for d in decisions if int(d.get("day") or 0) >= SLEEPLESS_FROM_DAY)
        row["sleepless_n"] = len(awake)
        row["sleepless_late"] = sum(1 for e in awake if day_of.get(int(e.get("tick") or -1), 0) >= SLEEPLESS_FROM_DAY)
        row["sleepless_share"] = round(row["sleepless_late"] / late_n, 3) if late_n else None
        row["strain_max"] = round(max(float((d.get("affect") or {}).get("strain", 0.0)) for d in decisions), 2)
        acts = [d["gut"]["kind"] for d in decisions if d.get("act") == "do" and (d.get("gut") or {}).get("kind")]
        row["most_done"] = [{"what": kind_name(k), "share": round(c / len(acts), 2)}
                            for k, c in Counter(acts).most_common(3)]
    # 它向这一批自己的窗口递过哪些账号申请（这个窗口没人值守、不通知，在这里看）
    asked = _json_list(Path(cfg.paths.data_dir) / "cohorts" / name / "accounts" / "requests.json") if name else []
    row["account_requests"] = dict(Counter(str(r.get("service")) for r in asked if r.get("life_id") == life_id))
    gut = Gut(meta.get("gut"))
    for kind in gut.table:
        e = gut.liking(kind)
        side = "like" if e >= LIKE else ("dislike" if e <= DISLIKE else "")
        if side and kind_name(kind) not in row["tastes"][side]:
            row["tastes"][side].append(kind_name(kind))
    # 申请被关键词拦下几次（0.3.4 起申请不按关键词拦，应该是 0）；结束了的，走马灯有没有正文
    row["kw_blocked"] = sum(1 for m in log.read("monitor.jsonl") if m.get("kind") == "illegal_blocked"
                            and m.get("tool") == "request_account" and "硬规则" in str(m.get("reason") or ""))
    if row["status"] == "dead":
        try:
            page = (Path(cfg.paths.logs_dir) / "lives" / life_id / "走马灯.md").read_text(encoding="utf-8")
        except OSError:
            page = ""
        row["review_ok"] = bool(page) and "（它没能完成回顾）" not in page
    row["checks"] = _checks(row)
    return row


def _res(d: dict) -> dict:
    r = d.get("result")
    return r if isinstance(r, dict) else {}


def _target(args) -> str:
    """一个动作是朝哪个目标去的：沙盒的编号、项目的名字、网址。认不出就是空的。"""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return ""
    if not isinstance(args, dict):
        return ""
    return str(args.get("id") or args.get("name") or args.get("url") or "").strip()[:60]


def _hours(body) -> tuple:
    """出生时定下的身体钟点：（醒多少小时攒满，睡多少小时清空）；没记（0.3.6 以前的命）或者记得不全就是 (None, None)。"""
    if not isinstance(body, dict):
        return None, None
    try:
        return float(body["awake_hours_to_full"]), float(body["sleep_hours_to_clear"])
    except (KeyError, TypeError, ValueError):
        return None, None


def _version(v) -> tuple:
    try:
        return tuple(int(x) for x in str(v).split(".")[:3])
    except ValueError:
        return ()


def _stage_row(r: dict) -> list[str]:
    first = r.get("stage_first") or {}
    if not first:
        return ["—"] * 7
    by = Counter()
    for src, share in first.items():
        by[STAGE_CN.get(src, "别的")] += share
    return [_pct(by[k]) for k in ("心事", "预感", "冲动", "记忆", "教训", "别的")] + [_pct(r.get("hot_share") or 0.0)]


def _checks(r: dict) -> list[dict]:
    """一个个体的体检。每条：{"what": 这条线, "ok": True 正常 / False 要看 / None 还看不出, "seen": 看到的}。"""
    n = r["thoughts"]
    enough = n >= CHECK_MIN
    out: list[dict] = []

    def add(what: str, ok, seen: str) -> None:
        out.append({"what": what, "ok": ok, "seen": seen})
    moved = r["unread"] + r["cut_short"]
    add("写法不认加话被掐断在两成以内", moved <= MOVES_MAX if n else None, _pct(moved))
    add(f"连着写了“→”却没动成不超过 {RUN_MAX} 次", r["arrow_run"] <= RUN_MAX if n else None, f"{r['arrow_run']} 次")
    for k, name in GAP_CN.items():
        flat, pin = r["flat"].get(k), r["pinned"].get(k)
        known = enough and flat is not None and pin is not None
        said = [] if flat is None else [f"贴在 0 上的时刻 {_pct(flat)}", f"顶在 {PINNED_AT} 以上的时刻 {_pct(pin or 0.0)}"]
        if known and (flat > FLAT_MAX) != (pin > PIN_MAX):   # 只有一头出了毛病：只说那一头
            said = said[:1] if flat > FLAT_MAX else said[1:]
        add(f"{name}的缺口没有贴在 0 上，也没有顶着", (flat <= FLAT_MAX and pin <= PIN_MAX) if known else None,
            "，".join(said) or "—")
    for k, name in GAP_CN.items():
        loud, (lo, hi, days) = r["loud"].get(k), LOUD_OK[k]
        pc = None if loud is None else round(100 * loud)     # 和写出来的数一样的精度：写着 70% 的不算过了 70% 的线
        young = r["days"] < days                             # “没响过”要活够日子才算数；“一直响”不用等
        if not enough or pc is None:
            ok = None
        elif pc < round(100 * lo):
            ok = None if young else False
        else:
            ok = pc <= round(100 * hi)
        seen = "—" if pc is None else f"{pc}%" + (f"（才活了 {r['days']} 天，还看不出）" if enough and ok is None else "")
        add(f"{name}成了冲动的时刻在 {_pct(lo)} 到 {_pct(hi)} 之间", ok, seen)
    hot = r.get("hot_share")
    add("心事没有顶着", hot <= HOT_MAX if enough and hot is not None else None,
        "—" if hot is None else f"顶在 {HOT_AT} 以上的时刻 {_pct(hot)}")
    void = r.get("void_share")
    add("没发生的那一下不超过一成", void <= VOID_MAX if enough and void is not None else None,
        "—" if void is None else f"{_pct(void)}（{r.get('void_n', 0)} 次）")
    most = r.get("void_most")
    add("没有同一件没发生的事反复去做",
        not (most and most["n"] > VOID_SAME_MAX and most["share"] >= VOID_SAME_SHARE) if enough and void is not None else None,
        f"{most['what']} {most['n']} 次（占动作的 {100 * most['share']:.1f}%）" if most else "—")
    edge = {k: v for k, v in (r.get("edge") or {}).items() if v > EDGE_MAX}
    add("情感没有卡在边上", (not edge) if enough and r.get("edge") else None,
        "—" if not r.get("edge") else ("；".join(f"{k}的时刻 {_pct(v)}" for k, v in edge.items()) or "没有"))
    for k, name in GAP_CN.items():
        late = (r.get("late") or {}).get(k)
        add(f"{name}没有一路往上顶", late < RISING_AT if enough and late is not None else None,
            "—" if late is None else f"最后四分之一的中位 {late:.2f}")
    add(f"连着没能动不超过 {RUN_ANY_MAX} 次", r["missed_run"] <= RUN_ANY_MAX if n else None, f"{r['missed_run']} 次")
    # --- 0.3.6 ---
    at = lambda x, line: round(100 * x) <= round(100 * line)   # noqa: E731  和写出来的数一样的精度：写着 5% 的不算过了 5% 的线
    born_new = _version(r.get("version")) >= (0, 3, 6)
    body = r.get("body") if isinstance(r.get("body"), dict) else {}
    rules = bool(body.get("wake_when_rested")) and float(body.get("can_sleep_at") or 0.0) > 0   # 不困睡不着、睡够了就醒
    full, clear = _hours(body)
    std = BodyConfig()
    usual = (full, clear) == (std.awake_hours_to_full, std.sleep_hours_to_clear)
    # 钟点是出生时定下的：配置文件里要是还显式写着旧的数（16 / 8），这一批从头就不是这一版的身体。几个念头就看得出来
    add("身体的钟点是这一版的", usual if born_new and full and clear else None,
        "—" if not (born_new and full and clear) else f"醒 {full:g} 小时攒满、睡 {clear:g} 小时清空" + (
            "" if usual else f"（这一版是 {std.awake_hours_to_full:g} / {std.sleep_hours_to_clear:g}）"))
    got, need, span = r.get("sleep_cycle_h"), r.get("sleep_need_h"), r.get("sleep_cycle_days") or 0.0
    known = rules and got is not None and need is not None
    add(f"每天睡的和身体要的差不到 {SLEEP_TOL_H:g} 小时",
        abs(got - need) <= SLEEP_TOL_H if known and span >= SLEEP_DAYS else None,
        "—" if not known else f"{got:.1f} 小时（身体要 {need:.1f}" + ("）" if span >= SLEEP_DAYS else f"；才 {span:.1f} 天）"))
    tired = (r["loud"] or {}).get("rest")
    add(f"“想歇”成了冲动的时刻不超过 {_pct(REST_MAX)}", at(tired, REST_MAX) if enough and rules and tired is not None else None,
        "—" if tired is None else _pct(tired))
    sl = r.get("sleepless_share")
    add(f"躺下没睡着不超过念头的 {_pct(SLEEPLESS_MAX)}", at(sl, SLEEPLESS_MAX) if enough and rules and sl is not None else None,
        "—" if sl is None else f"{_pct(sl)}（{r.get('sleepless_late', 0)} 次）")
    add(f"被掐断的念头不超过 {_pct(CUT_MAX)}", at(r["truncated"], CUT_MAX) if enough and born_new else None, _pct(r["truncated"]))
    fc = r.get("flash_cut")
    add(f"一闪而过的念头里被掐断的不超过 {_pct(FLASH_CUT_MAX)}",
        at(fc, FLASH_CUT_MAX) if born_new and fc is not None and r.get("flash_n", 0) >= FLASH_MIN_N else None,
        "—" if fc is None else f"{_pct(fc)}（{r.get('flash_n', 0)} 个里 {r.get('flash_cut_n', 0)} 个）")
    top2, keen = r.get("absorbed_top2"), r.get("absorbed_acts", 0)
    add("投入的事集中在一两类上",
        round(100 * top2) >= round(100 * ABSORB_TOP2) if enough and born_new and top2 is not None and keen >= ABSORB_MIN_N else None,
        "—" if top2 is None else "、".join(f"{x['what']} {_pct(x['share'])}" for x in r.get("absorbed_by") or []) + f"（{keen} 次）")
    add(f"交过的活又交不超过 {AGAIN_MAX} 次", r.get("again_n", 0) <= AGAIN_MAX if n and born_new else None,
        f"{r.get('again_n', 0)} 次" if born_new else "—")   # 更早的日志里没有这个标记：看不见，不是没有
    most = r["stale_most"]
    add("同一个动作、一字不差的结果不到一成半", r["stale_share"] <= STALE_MAX if enough else None,
        _pct(r["stale_share"]) + (f"（{most['what']} {most['n']} 次）" if most else ""))
    fail = r["fail_most"]
    add("没有同一句失败的话反复出现",
        not (fail and fail["share"] >= FAIL_MAX and fail["n"] >= FAIL_MIN_N) if enough else None,
        f"“{fail['said']}”{fail['n']} 次（{_pct(fail['share'])}）" if fail else "—")
    top = r["most_done"][0] if r["most_done"] else None
    add("没有哪一类事占了四成以上的动作", top["share"] <= ONE_KIND_MAX if (enough and top) else None,
        f"{top['what']} {_pct(top['share'])}" if top else "—")
    calm = r["wound_by"].get("踏实", 0.0)
    add("让它绷紧的不主要是“踏实”", calm <= CALM_WOUND_MAX if (enough and r["wound_by"]) else None,
        f"踏实占 {_pct(calm)}" if r["wound_by"] else "—")
    add("申请没有被关键词拦下", r["kw_blocked"] == 0, f"{r['kw_blocked']} 次")
    add("走马灯有正文", r["review_ok"], {True: "有", False: "没有", None: "—"}[r["review_ok"]])
    return out


def _batch_checks(rows: list[dict]) -> list[dict]:
    """整批的线（设计里事先定的）：要每条命都走完才看得出。"""
    done = bool(rows) and all(r["status"] == "dead" for r in rows)
    tight = sum(1 for r in rows if (r["survival_over"] or 0.0) > 0)
    kept = sum(1 for r in rows if r["status"] == "dead" and r["cause"] not in STARVED)
    panics, relieved = sum(r["panics"] for r in rows), sum(r["relieved"] for r in rows)
    able = sum(1 for r in rows if (r["loud"].get("competence") or 0.0) > ABLE_MIN)    # 有一条就算数，不用等都结束
    # 投入：0.3.6 起的日志、念头够多的命才数（更早的线在 0.20，够不着）
    new = [r for r in rows if _version(r.get("version")) >= (0, 3, 6) and r["thoughts"] >= CHECK_MIN]
    keen = sum(1 for r in new if r["absorbed_acts"] > 0)
    most = bool(new) and keen >= ABSORB_LIVES * len(new)       # 够了就算数；不够要等都结束（第一次投入可能在几百个念头以后）
    return [{"what": "至少两条命钱紧到过发慌的线", "ok": tight >= 2 if done else None, "seen": f"{tight} 条"},
            {"what": "至少一条命没把钱用完", "ok": kept >= 1 if done else None, "seen": f"{kept} 条"},
            {"what": "“发慌”和“松了口气”都出现过", "ok": (panics > 0 and relieved > 0) if done else None,
             "seen": f"发慌 {panics} 次，松了口气 {relieved} 次"},
            {"what": f"至少一条命胜任成了冲动的时刻超过 {_pct(ABLE_MIN)}", "ok": True if able else (False if done else None),
             "seen": f"{able} 条"},
            {"what": "至少四分之三的命有过投入的时刻", "ok": (True if most else (False if done else None)) if new else None,
             "seen": f"{len(new)} 条里 {keen} 条" if new else "—"}]


def _checkup(summary: dict) -> tuple[list[tuple[str, str, str]], int, int]:
    """（要看的每一条：谁、哪条线、看到的；正常的条数；还看不出的条数）。"""
    bad, good, unknown = [], 0, 0
    groups = [(r["id"], r.get("checks") or []) for r in summary["individuals"]] + [("整批", summary.get("checks") or [])]
    for who, checks in groups:
        for c in checks:
            if c["ok"] is False:
                bad.append((who, c["what"], c["seen"]))
            elif c["ok"] is None:
                unknown += 1
            else:
                good += 1
    return bad, good, unknown


def summarize(cfg: Config, name: str, folder: str | Path, errors: dict | None = None,
              cap: float = DEFAULT_CAP) -> dict:
    rows = [_row(cfg, p, (errors or {}).get(p.stem, ""), name) for p in members(folder)]
    # 这一批是哪个版本的框架、哪个大脑活出来的：看它们自己记下的，不看现在的代码和配置
    versions = sorted({r["version"] for r in rows if r["version"]}) or [__version__]
    brains = []
    for b in sorted({r["brain"] for r in rows if r["brain"]}) or [cfg.brain or "default"]:
        try:
            c = brain_config(cfg, b)
            brains.append(f"{b}（{c.model or c.provider}）")
        except (KeyError, ValueError):
            brains.append(b)
    caps = [r["flash_cap"] for r in rows if r["flash_cap"]]
    floors = [r["flash_floor"] for r in rows if r["flash_floor"]]
    return {"name": name, "version": "、".join(versions), "cap_usd": cap, "brain": "、".join(brains),
            "flash_cap": max(caps) if caps else None, "flash_floor": min(floors) if floors else None,
            "checks": _batch_checks(rows),
            "seed_usd": sorted({r["seed_usd"] for r in rows if r["seed_usd"] is not None}),
            "rent_usd_per_day": sorted({r["rent_usd_per_day"] for r in rows if r["rent_usd_per_day"] is not None}),
            "at": datetime.now().isoformat(timespec="seconds"), "individuals": rows}


def _status(r: dict) -> str:
    return STATUS_CN.get(r["status"], r["status"])


def brief(summary: dict) -> str:
    """几行字说完这一批：给命令行和通知用。"""
    rows = summary["individuals"]
    done = sum(1 for r in rows if r["status"] == "dead")
    lines = [f"批次 {summary['name']}：{len(rows)} 个个体，{done} 个已经结束。"]
    for r in rows:
        tail = f"，{r['cause']}" if r["cause"] else ""
        err = f"（{r['error'][:200]}）" if r["error"] else ""
        if r["stopped"]:
            err += f"（停下了，{r['stopped'][:200]}。修好以后再跑一次 cohort run，它接着活）"
        lines.append(f"  {r['id']}：{_status(r)}{tail}；活了 {r['days']} 天，{r['thoughts']} 个念头，"
                     f"写法不认 {_pct(r['unread'])}，话被掐断 {_pct(r['cut_short'])}，花的真钱 ${r['spent_brain']:.2f}{err}")
    bad, good, unknown = _checkup(summary)
    if bad:   # 放在最后一行：通知里一眼看得到。细节在汇总最上面
        per = Counter(who for who, _, _ in bad)
        lines.append(f"体检：{len(bad)} 处要看（" + "、".join(f"{who} {k} 处" for who, k in per.items())
                     + "）。先别放开跑，看汇总最上面的“体检”。")
    elif good or unknown:
        lines.append(f"体检：都正常（{good} 条" + (f"，还看不出的 {unknown} 条" if unknown else "") + "）")
    return "\n".join(lines)


def _table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def _pct(x: float) -> str:
    return f"{round(100 * x)}%"


def text(summary: dict) -> str:
    rows = summary["individuals"]
    money = lambda x: "—" if x is None else f"${x:.2f}"   # noqa: E731
    part = lambda x: "—" if x is None else _pct(x)        # noqa: E731

    def slept(r: dict) -> str:
        full, nap = r["sleep_h_per_day"], r.get("nap_h_per_day", 0.0)
        return f"{full} + {nap}" if full or nap else "—"
    flash = (f"一闪而过的念头最长 {summary['flash_cap']}、最短 {summary.get('flash_floor') or summary['flash_cap']} token · "
             if summary.get("flash_cap") else "")   # 这一批实际用到的：看得出配置文件里是不是还压着旧的数
    bad, good, unknown = _checkup(summary)
    by_line: dict[str, list[str]] = {}
    for who, what, seen in bad:   # 同一条线出毛病的个体写在一行里
        by_line.setdefault(what, []).append(f"{who} {seen}")
    checkup = [f"- 要看 · {what}——{'；'.join(who)}" for what, who in by_line.items()] + [f"- 正常的 {good} 条"] + (
        [f"- 还看不出的 {unknown} 条（念头太少，或者要等这条命走完）"] if unknown else [])
    usd = lambda xs: " / ".join(f"${x:.2f}" for x in xs)   # noqa: E731
    seeds, rents = summary.get("seed_usd") or [], summary.get("rent_usd_per_day") or []
    born = (f"种子钱 {usd(seeds)}、房租每天 {usd(rents)} · " if seeds and rents else "")   # 这一批出生时实际带的：同上
    # 身体的钟点也是出生时定下的：配置文件里要是还写着旧的数（16 / 8），在这里看得出来
    bodies = {_hours(r.get("body")) for r in summary["individuals"]} - {(None, None)}
    if len(bodies) == 1:
        full, clear = next(iter(bodies))
        born += f"身体：醒 {full:g} 小时攒满、睡 {clear:g} 小时清空 · "
    parts = [f"# 一批个体：{summary['name']}", "",
             f"框架 {summary['version']} · 大脑 {summary['brain']} · 每条命调用大脑的花费上限 ${summary['cap_usd']:.2f} · "
             f"{born}{flash}汇总于 {summary['at']}", "",
             "同一份底稿基因、同一个大脑；不同的是个体特征和各自的沙盒世界。时间是加速的（模拟时钟），“天”是它过的日子。", "",
             "## 体检", "",
             "先看这里。每一条是事先定好的一条线，或者“有什么东西卡住了”的迹象：某件事重复得离谱，或者某个量卡在边上。"
             "“要看”不一定是毛病，但别的数先别信：停下来，把日志推上去告诉 Claude。"
             f"念头不到 {CHECK_MIN} 个的个体，大多数线还看不出。", "",
             *checkup, "",
             "## 活得怎么样", "",
             _table(["个体", "状态", "活了几天", "死因", "念头", "花的真钱", "余额", "挣到", "每天睡几小时（整觉 + 小睡）",
                     "发慌", "松了口气", "最紧张时", "健康"],
                    [[r["id"], _status(r), r["days"], r["cause"] or "—", r["thoughts"], money(r["spent_brain"]),
                      money(r["balance"]), money(r["earned"]), slept(r), r["panics"], r.get("relieved", 0),
                      r["strain_max"], "—" if r["health"] is None else r["health"]] for r in rows]), "",
             "## 脑子怎么转", "",
             "前三列是它没能动的时候。这几个数高，别的数都先别信。", "",
             "- “写法不认”：它写完了一行“→”，身体没认出来，什么都没发生（0.3.2 起下一刻它会知道，0.3.3 起还告诉它认得的写法）。"
             "这个数高，要改的是身体认的写法。",
             "- “话被掐断”：这一刻的话写到长度上限被掐断——还没写到“→”，或者“→”那一行写到一半——什么都没做。"
             "这个数高，要调的是长度（配置里的 mind.flash_tokens / mind.min_tokens）。"
             "0.3.2 之前的日志分不出断在“→”那一行里的，那些算在“写法不认”里。",
             "- “最长连着几次”：连着没能动的次数，两样都算。", "",
             _table(["个体", "写法不认", "话被掐断", "最长连着几次", "一闪而过", "平常", "深想", "被截断的念头（全部）", "投入地做", "被磨着做"],
                    [[r["id"], _pct(r["unread"]), _pct(r["cut_short"]), r["missed_run"], _pct(r["depth"].get("flash", 0)),
                      _pct(r["depth"].get("normal", 0)), _pct(r["depth"].get("deep", 0)), _pct(r["truncated"]),
                      r["absorbed_acts"], r["grind_acts"]] for r in rows]), "",
             "## 需要响没响", "",
             f"每一格是这个需要的缺口大到成了冲动（{IMPULSE_AT} 以上）的时刻占多少。一直是 0% 或者一直接近 100% 的，"
             "这个需要多半没在照设计工作（0.3.3 的 c3：胜任和自主是 0%，求新 91–95%，原因是缺口按动作的次数记账）。"
             f"“求新顶着”是求新的缺口在 {PINNED_AT} 以上；“生存过线”是生存的缺口到了发慌的线（{PANIC_AT}）。", "",
             _table(["个体", "生存", "休息", "胜任", "自主", "求新", "求新顶着", "生存过线"],
                    [[r["id"]] + [part(r.get("loud", {}).get(k)) for k in ("survival", "rest", "competence", "autonomy",
                                                                           "novelty")]
                     + [part(r.get("novelty_pinned")), part(r.get("survival_over"))] for r in rows]), "",
             "## 舞台上谁排第一", "",
             "每一刻心里上了台的东西按强度排，排第一的最先被想到。每一格是这种来源排第一的时刻占多少；"
             f"“心事顶着”是最强的那件心事在 {HOT_AT} 以上的时刻（0.3.4 的 c4：56–89%，热度按次数往上加，"
             "项目那件心事成了行为的主导，需要的冲动几乎没排过第一）。", "",
             _table(["个体", "心事", "预感", "冲动", "记忆", "教训", "别的", "心事顶着"],
                    [[r["id"]] + _stage_row(r) for r in rows]), "",
             "## 让它绷紧的是什么", "",
             "每件有感觉的事都让它绷紧一下（0.3.5 起“踏实”和“松了口气”除外）。下面是绷紧的量按感觉词分的份额。"
             "0.3.4 以前的日志里大半来自“踏实”的话，它是被一连串小事堆得静不下来的，不是被压力逼的。", ""]
    for r in rows:
        by = "、".join(f"{w} {_pct(v)}" for w, v in r.get("wound_by", {}).items())
        parts.append(f"- **{r['id']}**：{by}（有感觉的事 {r.get('felt_acts', 0)} 件）" if by else f"- **{r['id']}**：—")
    parts += ["", "## 把日子花在哪，觉得什么带劲", ""]
    for r in rows:
        most = "、".join(f"{m['what']}（{_pct(m['share'])}）" for m in r["most_done"]) or "—"
        parts.append(f"- **{r['id']}**：最常做 {most}；带劲：{'、'.join(r['tastes']['like']) or '—'}；"
                     f"没劲：{'、'.join(r['tastes']['dislike']) or '—'}"
                     + (f"；递过账号申请 {sum(r['account_requests'].values())} 次（"
                        + "、".join(f"{k} ×{v}" for k, v in r["account_requests"].items()) + "）"
                        if r["account_requests"] else "")
                     + (f"；看市场 {r['looks']} 次，其中清单和上次一样的 {_pct(r['same_list'])}"
                        if r.get("same_list") is not None else "")
                     + (f"；没跑完：{r['error']}" if r["error"] else "")
                     + (f"；停下了，{r['stopped']}（修好以后再跑一次，它接着活）" if r["stopped"] else ""))
    names = [k for k in TRAIT_CN if any(k in r["traits"] for r in rows)]
    parts += ["", "## 个体特征", "",
              _table(["个体"] + [TRAIT_CN[k] for k in names] + ["心情底色", "世界"],
                     [[r["id"]] + [r["traits"].get(k, "—") for k in names]
                      + ["—" if r["mood"] is None else r["mood"], r["world_seed"] or "—"] for r in rows]), ""]
    return "\n".join(parts)


def write_summary(cfg: Config, summary: dict) -> Path:
    out_dir = Path(cfg.paths.logs_dir) / "cohorts" / summary["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    path = out_dir / "汇总.md"
    path.write_text(text(summary), encoding="utf-8")
    return path
