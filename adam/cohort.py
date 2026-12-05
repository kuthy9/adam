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
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import __version__
from .affect import FELT
from .config import Config, brain_config
from .filelock import Busy, locked
from .genome import Genome, load_genome, save_genome
from .intuition import DISLIKE, LIKE, Gut, kind_name
from .life import Life
from .logs import EventLog
from .needs import IMPULSE_AT
from .notify import make_notifier
from .reports import cut_short, missed_move, unread
from .state import NEEDS

VARY = 0.3            # 每个特质在底稿值上下最多浮动多少
MOOD_VARY = 0.15      # 心情的底色（joy、anxiety）上下最多浮动多少
DEFAULT_CAP = 5.0     # 每条命调用大脑最多花多少真钱（美元）
PINNED_AT = 0.95      # 求新的缺口到这里算“顶着”
PANIC_AT = 0.6        # 生存的缺口到这里是发慌的线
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


def spawn(base: Genome, name: str, n: int) -> list[Genome]:
    """从底稿生成 n 个个体。同一个批次名每次生成的都一样（方便复现），换个名字就是另一批人。"""
    out, seeds = [], set()
    for i in range(n):
        rng = random.Random(f"{name}-{i}")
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
    slept = [float(e.get("hours") or 0.0) for e in events if e.get("kind") == "sleep"]
    naps = [float(e.get("hours") or 0.0) for e in events if e.get("kind") == "nap"]   # 小睡另记（c3：每天还有 3–4 小时）
    row["sleeps"] = len(slept)
    row["sleep_h_per_day"] = round(sum(slept) / row["days"], 1) if row["days"] >= 1 else 0.0
    row["nap_h_per_day"] = round(sum(naps) / row["days"], 1) if row["days"] >= 1 else 0.0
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
        # 让它绷紧的是什么：每件有感觉的事让它绷紧 0.6 × 强度，按感觉词分
        wound = Counter()
        for d in decisions:
            ap = d.get("appraisal") or {}
            if d.get("act") == "do" and float(ap.get("strength") or 0.0) >= FELT:
                row["felt_acts"] += 1
                wound[ap.get("word") or "（说不上来）"] += 0.6 * float(ap["strength"])
        total = sum(wound.values())
        row["wound_by"] = {w: round(v / total, 2) for w, v in wound.most_common(5)} if total > 0 else {}
        row["truncated"] = round(sum(1 for d in decisions if d.get("truncated")) / n, 3)
        # 一闪而过的念头实际用过的最大长度上限：配置里要是还写着旧的数，这里看得出来
        caps = [int((d.get("params") or {}).get("max_tokens") or 0) for d in decisions if d.get("depth") == "flash"]
        caps = [c for c in caps if c > 0]
        row["flash_cap"], row["flash_floor"] = (max(caps), min(caps)) if caps else (None, None)
        row["missed"] = round(sum(1 for d in decisions if missed_move(d)) / n, 3)   # 老口径，每小时摘要用的那个
        lost = [unread(d) for d in decisions]        # 写法不认：写完了一行“→”，身体没认出来
        cut = [cut_short(d) for d in decisions]      # 话被掐断：被长度上限掐断（“→”之前，或“→”那一行里），没能动
        row["unread"] = round(sum(lost) / n, 3)
        row["cut_short"] = round(sum(cut) / n, 3)
        run = 0
        for x, y in zip(lost, cut):                  # 连着没能动：两样都算
            run = run + 1 if x or y else 0
            row["missed_run"] = max(row["missed_run"], run)
        row["grind_acts"] = sum(1 for d in decisions if (d.get("engage") or {}).get("how") == "grind")
        row["absorbed_acts"] = sum(1 for d in decisions if (d.get("engage") or {}).get("how") == "absorbed")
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
    return row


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
    usd = lambda xs: " / ".join(f"${x:.2f}" for x in xs)   # noqa: E731
    seeds, rents = summary.get("seed_usd") or [], summary.get("rent_usd_per_day") or []
    born = (f"种子钱 {usd(seeds)}、房租每天 {usd(rents)} · " if seeds and rents else "")   # 这一批出生时实际带的：同上
    parts = [f"# 一批个体：{summary['name']}", "",
             f"框架 {summary['version']} · 大脑 {summary['brain']} · 每条命调用大脑的花费上限 ${summary['cap_usd']:.2f} · "
             f"{born}{flash}汇总于 {summary['at']}", "",
             "同一份底稿基因、同一个大脑；不同的是个体特征和各自的沙盒世界。时间是加速的（模拟时钟），“天”是它过的日子。", "",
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
             "## 让它绷紧的是什么", "",
             "每件有感觉的事都让它绷紧一下。下面是绷紧的量按感觉词分的份额：大半来自“踏实”的话，"
             "它是被一连串小事堆得静不下来的，不是被压力逼的。", ""]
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
