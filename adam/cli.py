"""命令行入口。

  adam birth --genome genomes/gen1.yaml     用一份基因诞生一个新个体（种子钱按 config.yaml）
  adam run [--auto-birth genomes/gen1.yaml] 让当前个体一直活下去（NAS 上就跑这个）
  adam status                               看看它现在怎么样

Kris 用的：
  adam give 20 [--note "..."]               给它转一笔钱（监控里记为一次干预）
  adam earn 12.5 --source "..."             记下一笔真实收到的钱（自动对账做好之前用）
  adam spend 2.5 --what "..."               记下一笔真实花出去的钱
  adam requests                             看它递来的账号申请
  adam grant stripe [--note "..."]          开通（先把密钥放进 .env、服务写进 config.yaml）
  adam deny r0002 --reason "..."            拒绝一份申请
  adam revoke stripe                        收回一把钥匙
  adam end --reason "..."                   结束当前这条命（先停掉正在运行的容器）
  adam brain [名字]                         看现在用哪个大脑；给名字就在下一个念头之前换过去（它不会被告知）

一批个体（沙盒里加速跑，每条命花的真钱有上限）：
  adam cohort new c1 --base genomes/gen1.yaml --n 4   从底稿生成几份各不相同的基因，放在 genomes/c1/
  adam cohort run c1                                   并排跑到每个个体死去（或花到上限），最后写一份汇总
  adam cohort status c1                                看这一批现在怎么样
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from . import affect, cohort, sleep
from .config import brain_names, load_config
from .genome import load_genome
from .intuition import kind_name
from .life import Life, OldLifeError, current_life_id
from .tools.accounts import AccountDesk
from .tools.inner import open_projects

STATUS_CN = {"alive": "活着", "dead": "已经死亡", "hibernating": "本月花费到上限，正在休眠",
             "paused": "暂停（模型暂时不可用，或到达步数上限）", "dying": "临终"}
OLD_LIFE = ("这条命是旧版本（v0.1 或 v0.2）的，v3 不能接着跑。先用旧代码让它走完（升级之前：adam end --reason \"升级到 v3\"），"
            "或者直接用 adam birth --genome <基因> 开始 v3 的第一条命。")
NEED_CN = {"survival": "生存", "rest": "休息", "competence": "胜任", "autonomy": "自主", "novelty": "新奇"}


def _load_env(path: str = ".env") -> None:
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _say(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def _life(args, cfg) -> Life | None:
    life_id = getattr(args, "life", None) or current_life_id(cfg)
    if not life_id:
        print("还没有个体。先运行：adam birth --genome genomes/gen1.yaml")
        return None
    try:
        return Life.resume(life_id, cfg)
    except OldLifeError:
        print(OLD_LIFE)
        return None
    except ValueError as exc:
        print(exc)
        return None


def _old_life_is_dead(cfg, life_id: str) -> bool:
    try:
        meta = json.loads((Path(cfg.paths.data_dir) / "lives" / life_id / "life.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(meta, dict) and meta.get("status") == "dead"


def cmd_birth(args, cfg) -> int:
    genome = load_genome(args.genome)
    try:
        life = Life.birth(genome, cfg)
    except ValueError as exc:
        print(exc)
        return 1
    _say(f"诞生了：{life.life_id}（第 {genome.generation} 代，基因 {genome.id}，种子钱 ${life.wallet_cfg.seed_usd:.2f}，"
         f"大脑 {life.meta['brain']}）")
    return 0


def cmd_status(args, cfg) -> int:
    life = _life(args, cfg)
    if life is None:
        return 1
    w, v, a = life.wallet, life.inner.vitals, life.inner.affect
    runway = w.runway_days()
    now = life.clock.now()
    projects = "、".join(p["name"] for p in open_projects(life.data_dir)) or "（没有）"
    needs = "  ".join(f"{NEED_CN[k]} {x:.2f}" for k, x in life.inner.needs.items())
    concerns = "；".join(f"{c.text}（热度 {c.heat:.2f}）" for c in life.self_.hot()) or "（没有）"
    values = "；".join(f"{x.text}（分量 {x.weight:.2f}）" for x in life.self_.values) or "（还没有）"
    gut = "；".join(f"{kind_name(k)} {life.gut.expect(k, life.genome):.2f}" for k in list(life.gut.table)[:6]) or "（还没有）"
    m = life.memory.stats()
    sleepy = sleep.sleepiness(v.sleep_pressure, life._hour(now))
    who, how = affect.stance(a)
    brain_state = (f"脑子：清醒 {affect.clarity(life.inner, life.genome, sleepy):.2f}  "
                   f"热度 {affect.heat(life.inner, life.genome):.2f}  "
                   f"此刻的滋味 {f'{who}（{how:.2f}）' if who else '平常'}  投入 {a.absorbed:+.2f}  长期紧张 {a.strain:.2f}")
    print(f"个体：{life.life_id}\n状态：{STATUS_CN.get(life.status, life.status)}\n"
          f"时钟：{'模拟（加速）' if life.cfg.clock.simulated else '真实'}  "
          f"世界：{'沙盒' if life.cfg.world.mode == 'sandbox' else '真实世界'}（出生时定下的，改配置不会变）\n"
          f"念头：{life.tick} 个（活着的第 {life.memory.day_of(now)} 天）\n大脑：{life.meta.get('brain')}\n"
          f"余额：${w.balance:.2f}（临终预留 ${cfg.wallet.dying_reserve_usd:.2f}）  "
          f"还能撑：{f'{runway:.1f} 天' if runway is not None else '还看不出来'}\n"
          f"{_caps(life)}\n"
          f"心情：{affect.mood_text(a)}（好坏 {a.valence:+.2f}  唤起 {a.arousal:.2f}）  "
          f"健康 {v.health:.2f}  困意 {sleepy:.2f}\n{brain_state}\n"
          f"需要的缺口：{needs}\n挂在心上的事：{concerns}\n在乎的东西：{values}\n预感（各类事成的把握）：{gut}\n"
          f"我是谁：{life.memory.story() or '（它还没写过）'}\n正在做的项目：{projects}\n"
          f"记忆：事件 {m['episodes']}（淡掉 {m['faded']}）  日子 {m['days']}  人生阶段 {m['chapters']}  "
          f"认识 {m['knowledge']}（已经知道的 {m['known']}）\n"
          f"待处理的账号申请：{len(life.desk.pending())} 个")
    if life.meta.get("death"):
        print(f"死亡：{life.meta['death']}")
    return 0


def cmd_run(args, cfg) -> int:
    while True:
        life_id = args.life or current_life_id(cfg)
        try:
            if not life_id:
                if not args.auto_birth:
                    print("还没有个体。先运行：adam birth --genome genomes/gen1.yaml")
                    return 1
                life = Life.birth(load_genome(args.auto_birth), cfg)
                _say(f"诞生了：{life.life_id}")
                life_id = life.life_id
            life = Life.resume(life_id, cfg)
        except OldLifeError:
            # 升级的路：旧版本的那条命已经走完了，就用 --auto-birth 的基因开始 v3 的第一条命；还活着的旧命不动它
            if args.auto_birth and not args.life and _old_life_is_dead(cfg, life_id):
                life = Life.birth(load_genome(args.auto_birth), cfg)
                _say(f"旧版本的 {life_id} 已经结束。诞生了 v3 的第一条命：{life.life_id}")
                continue
            print(OLD_LIFE)
            return 1
        except ValueError as exc:
            print(exc)
            return 1
        try:
            status = life.run(args.max_steps)
        except Exception as exc:  # 守在外面：任何意外都记下来、通知 Kris、等一会儿再试，不让 Docker 无脑重启烧钱
            life.log.event(life.tick, "crash", {"error": f"{type(exc).__name__}: {exc}"[:500]})
            life.notifier.send("出错了", f"{life_id} 运行时出错：{type(exc).__name__}: {str(exc)[:300]}\n5 分钟后重试。",
                               "high")
            _say(f"{life_id} 出错：{type(exc).__name__}: {exc}")
            if args.once or args.max_steps:
                return 1
            time.sleep(300)
            continue
        _say(f"{life_id} 第 {life.tick} 个念头：{STATUS_CN.get(status, status)}；余额 ${life.wallet.balance:.2f}")
        if args.once or args.max_steps:
            return 0
        if status == "dead":
            _say(f"走马灯、尸检和给下一代的信在 {cfg.paths.logs_dir}/lives/{life_id}/。"
                 "复盘后用 adam birth --genome <新基因> 诞生下一代。")
            while current_life_id(cfg) == life_id and not args.life:
                time.sleep(600)
            if args.life:
                return 0
        elif status == "hibernating":
            time.sleep(3600)
            cfg = load_config(args.config)  # 你提高了每月上限的话，这里会读到
        else:
            time.sleep(300)


def _money(args, cfg, kind: str) -> int:
    life = _life(args, cfg)
    if life is None:
        return 1
    usd = float(args.usd)
    if usd <= 0:
        print("金额要大于 0。")
        return 1
    if kind == "gift":
        life.wallet.gift(usd, "Kris")
        note = f"附言：{args.note}" if args.note else ""
        life.desk.tell(life.life_id, f"收到一笔来自 Kris 的转账：${usd:.2f}。{note}".rstrip())
        life.log.monitor(life.tick, "intervention", {"how": "gift", "usd": usd, "note": args.note or ""})
        _say(f"已给 {life.life_id} 转入 ${usd:.2f}，余额 ${life.wallet.balance:.2f}。监控里记为一次干预。")
    elif kind == "earn":
        life.wallet.earn(usd, args.source)
        life.desk.tell(life.life_id, f"收到一笔钱：${usd:.2f}（{args.source}）。")
        life.log.event(life.tick, "ledger_manual", {"kind": "earn", "usd": usd, "what": args.source})
        _say(f"记下收入 ${usd:.2f}，余额 ${life.wallet.balance:.2f}。")
    else:
        life.wallet.spend(usd, args.what)
        life.desk.tell(life.life_id, f"付出去一笔钱：${usd:.2f}（{args.what}）。")
        life.log.event(life.tick, "ledger_manual", {"kind": "spend", "usd": usd, "what": args.what})
        _say(f"记下支出 ${usd:.2f}，余额 ${life.wallet.balance:.2f}。")
    return 0


def cmd_requests(args, cfg) -> int:
    pending = AccountDesk(Path(cfg.paths.data_dir)).pending()
    if not pending:
        print("没有待处理的账号申请。")
    for r in pending:
        print(f"{r['id']}  {r['service']}  （{r['life_id']}，{r['time']}）\n  为什么：{r['why']}\n  怎么用：{r['how']}")
    return 0


def cmd_grant(args, cfg) -> int:
    AccountDesk(Path(cfg.paths.data_dir)).grant(args.service, args.note or "")
    known = args.service in cfg.tools.services
    _say(f"已开通 {args.service}。" + ("" if known else
         "提醒：config.yaml 的 tools.services 里还没有它，密钥也要放进 .env，然后重启容器。"))
    return 0


def cmd_deny(args, cfg) -> int:
    AccountDesk(Path(cfg.paths.data_dir)).deny(args.request_id, args.reason)
    _say(f"已拒绝 {args.request_id}。")
    return 0


def cmd_revoke(args, cfg) -> int:
    AccountDesk(Path(cfg.paths.data_dir)).revoke(args.service)
    _say(f"已收回 {args.service} 的钥匙。它下次用的时候会发现。")
    return 0


def _caps(life) -> str:
    """花费和上限那一行：真实时钟看每月上限；模拟时钟不用每月上限；设了每条命的上限就把它也写出来。"""
    w, wc = life.wallet, life.wallet_cfg
    line = (f"本月花费：${w.spent_month:.2f} / 上限 ${wc.monthly_cap_usd:.2f}" if wc.monthly_cap_usd != float("inf")
            else f"本月花费：${w.spent_month:.2f}（模拟时钟下不设每月上限）")
    if wc.life_cap_usd > 0:
        line += f"\n这条命调用大脑已花：${w.spent_brain:.2f} / 上限 ${wc.life_cap_usd:.2f}（到了就结束，留下报告）"
    return line


def cmd_end(args, cfg) -> int:
    life = _life(args, cfg)
    if life is None:
        return 1
    if life.status == "dead":
        print(f"{life.life_id} 已经死亡，不用再结束。")
        return 1
    life.end(args.reason)
    _say(f"{life.life_id} 已经结束（{args.reason}）。走马灯、尸检和给下一代的信在 {cfg.paths.logs_dir}/lives/{life.life_id}/。"
         "用 adam birth --genome <基因> 开始下一条命。")
    return 0


def cmd_brain(args, cfg) -> int:
    life = _life(args, cfg)
    if life is None:
        return 1
    names = brain_names(cfg)
    if not args.name:
        print(f"{life.life_id} 现在用的大脑：{life.meta.get('brain')}\n配置里登记过的：{'、'.join(names)}")
        return 0
    if args.name not in names:
        print(f"配置里没有叫 {args.name} 的大脑。登记过的：{'、'.join(names)}。先写进 config.yaml 的 brains:，重启容器后再换。")
        return 1
    try:
        life.set_brain(args.name)
    except KeyError as exc:
        print(f"换不了：{exc.args[0]}。改好 config.yaml 的 brains: 那一项，重启容器后再换。")
        return 1
    life.log.monitor(life.tick, "intervention", {"how": "brain", "to": args.name})
    _say(f"已记下：{life.life_id} 下一个念头之前换成「{args.name}」。它不会被告知；换脑会记进 events.jsonl。")
    return 0


def cmd_cohort(args, cfg) -> int:
    if args.op == "_one":   # cohort run 给每个个体起的进程。出了事：先留下完整的报错，最后用一句话说清楚，再带着错误退出
        path = Path(args.genome)
        try:
            status = cohort.live_one(cohort.prepare(cfg, args.cap, path.parent.name), path, args.max_steps)
        except Exception as exc:
            traceback.print_exc()
            first = (str(exc).strip().splitlines() or [""])[0]
            print(f"{path.stem} 没跑完：{type(exc).__name__}: {first}"[:400], flush=True)
            return 1
        _say(f"{path.stem}：{STATUS_CN.get(status, status)}")
        return 0
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.name):
        print("批次名只能用字母、数字、- 和 _（它会成为文件夹名和每个个体编号的开头）。")
        return 1
    folder = Path(args.genomes_dir) / args.name
    if args.op == "new":
        if cohort.members(folder):
            print(f"{folder}/ 里已经有一批基因了，没有覆盖。想要新的一批就换个名字。")
            return 1
        if not 1 <= args.n <= 26:
            print("一批的个数要在 1 到 26 之间。")
            return 1
        try:
            base = load_genome(args.base)
        except OSError:
            print(f"找不到底稿基因 {args.base}。")
            return 1
        kids = cohort.spawn(base, args.name, args.n, like=args.like or "")
        cohort.write(kids, folder)
        same = f"（和 {args.like} 是同样的个体：同样的特征和世界种子）" if args.like else ""
        print(f"从 {base.id} 生成了 {len(kids)} 个个体{same}，基因在 {folder}/（出生前可以手改）：")
        for g in kids:
            traits = "  ".join(f"{cohort.TRAIT_CN.get(k, k)} {v:.2f}" for k, v in g.traits.items())
            mood = g.emotion_baseline["joy"] - g.emotion_baseline["anxiety"]
            print(f"  {g.id}：{traits}  心情底色 {mood:+.2f}  世界 {g.world_seed}")
        print(f"然后运行：adam cohort run {args.name}")
        return 0
    if args.op == "run":
        try:
            summary = cohort.run(cfg, args.name, folder, cap=args.cap, serial=args.serial, max_steps=args.max_steps,
                                 config_path=args.config)
        except ValueError as exc:
            print(exc)
            return 1
        _say(f"{cohort.brief(summary)}\n汇总在 {cfg.paths.logs_dir}/cohorts/{args.name}/汇总.md")
        return 0
    if not cohort.members(folder):
        print(f"{folder}/ 里没有基因文件。先运行：adam cohort new {args.name} --base genomes/gen1.yaml")
        return 1
    print(cohort.brief(cohort.summarize(cfg, args.name, folder)))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="adam", description="数字生命框架")
    p.add_argument("--config", default="config.yaml", help="配置文件（默认 config.yaml）")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("birth", help="用一份基因诞生一个新个体")
    b.add_argument("--genome", required=True)
    r = sub.add_parser("run", help="让当前个体活下去")
    r.add_argument("--life", help="指定个体编号（默认当前个体）")
    r.add_argument("--max-steps", type=int, help="最多想多少个念头就停（调试用）")
    r.add_argument("--once", action="store_true", help="跑一轮就退出，不等待")
    r.add_argument("--auto-birth", help="还没有任何个体时，用这份基因诞生第一个")
    s = sub.add_parser("status", help="看看它现在怎么样")
    s.add_argument("--life")
    g = sub.add_parser("give", help="给它转一笔钱（记为一次干预）")
    g.add_argument("usd")
    g.add_argument("--note", default="")
    g.add_argument("--life")
    e = sub.add_parser("earn", help="记下一笔真实收到的钱")
    e.add_argument("usd")
    e.add_argument("--source", required=True)
    e.add_argument("--life")
    sp = sub.add_parser("spend", help="记下一笔真实花出去的钱")
    sp.add_argument("usd")
    sp.add_argument("--what", required=True)
    sp.add_argument("--life")
    sub.add_parser("requests", help="看它递来的账号申请")
    gr = sub.add_parser("grant", help="开通一个服务")
    gr.add_argument("service")
    gr.add_argument("--note", default="")
    d = sub.add_parser("deny", help="拒绝一份账号申请")
    d.add_argument("request_id")
    d.add_argument("--reason", required=True)
    rv = sub.add_parser("revoke", help="收回一把钥匙")
    rv.add_argument("service")
    en = sub.add_parser("end", help="结束当前这条命（先停掉正在运行的容器）")
    en.add_argument("--reason", required=True)
    en.add_argument("--life")
    br = sub.add_parser("brain", help="看现在用哪个大脑，或者换一个")
    br.add_argument("name", nargs="?")
    br.add_argument("--life")
    co = sub.add_parser("cohort", help="一批个体：从底稿生成、在沙盒里并排加速跑、看汇总")
    ops = co.add_subparsers(dest="op", required=True)
    cn = ops.add_parser("new", help="从一份底稿基因生成一批各不相同的个体")
    cn.add_argument("name")
    cn.add_argument("--base", required=True, help="底稿基因，例如 genomes/gen1.yaml")
    cn.add_argument("--n", type=int, default=4, help="几个个体（默认 4）")
    cn.add_argument("--like", help="照另一批的样子生成（同样的特征和世界种子），例如 --like c4；底稿和个数要和那一批一样")
    cr = ops.add_parser("run", help="并排跑这一批（沙盒 + 模拟时钟），跑完写汇总")
    cr.add_argument("name")
    cr.add_argument("--cap", type=float, default=cohort.DEFAULT_CAP, help="每条命调用大脑最多花多少美元（默认 5）")
    cr.add_argument("--serial", action="store_true", help="不并排，一个接一个跑（机器吃紧或者调试时用）")
    cr.add_argument("--max-steps", type=int, help="每个个体最多想多少个念头就停（调试用）")
    cs = ops.add_parser("status", help="看这一批现在怎么样")
    cs.add_argument("name")
    for x in (cn, cr, cs):
        x.add_argument("--genomes-dir", default="genomes", help="基因文件夹（默认 genomes）")
    one = ops.add_parser("_one")   # 内部用：cohort run 给每个个体起一个这样的进程
    one.add_argument("genome")
    one.add_argument("--cap", type=float, default=cohort.DEFAULT_CAP)
    one.add_argument("--max-steps", type=int)
    args = p.parse_args(argv)
    _load_env()
    cfg = load_config(args.config)
    handlers = {"birth": cmd_birth, "run": cmd_run, "status": cmd_status,
                "give": lambda a, c: _money(a, c, "gift"), "earn": lambda a, c: _money(a, c, "earn"),
                "spend": lambda a, c: _money(a, c, "spend"), "requests": cmd_requests, "grant": cmd_grant,
                "deny": cmd_deny, "revoke": cmd_revoke, "end": cmd_end, "brain": cmd_brain, "cohort": cmd_cohort}
    return handlers[args.cmd](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
