"""命令行入口。

  adam birth --genome genomes/gen1.yaml   用一份基因诞生一个新个体
  adam run [--auto-birth genomes/gen1.yaml] 让当前个体一直活下去（NAS 上就跑这个）
  adam status                             看看它现在怎么样
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from .config import load_config
from .genome import load_genome
from .life import Life, current_life_id

STATUS_CN = {"dead": "已经死亡", "hibernating": "预算用完，正在被动休眠", "paused": "暂停（模型暂时不可用或到达回合上限）"}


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


def cmd_birth(args, cfg) -> int:
    genome = load_genome(args.genome)
    life = Life.birth(genome, cfg)
    _say(f"诞生了：{life.life_id}（第 {genome.generation} 代，基因 {genome.id}）")
    return 0


def cmd_status(args, cfg) -> int:
    life_id = args.life or current_life_id(cfg)
    if not life_id:
        print("还没有个体。")
        return 1
    life = Life.resume(life_id, cfg)
    b, e = life.state.body, life.state.emotion
    print(f"个体：{life_id}\n状态：{life.status}\n回合：{life.tick}\n"
          f"能量：{b.energy:.1f}（临终能量 {b.reserve:.1f}）  健康：{b.health:.2f}  睡意：{b.sleepiness:.2f}\n"
          f"情绪：焦虑 {e.anxiety:.2f}  愉悦 {e.joy:.2f}  无聊 {e.boredom:.2f}  好奇 {e.curiosity:.2f}\n"
          f"兴趣：{life.interests.top(3)}\n记忆节点：{int(life.memory.weight())}\n"
          f"真实花费：这条命 ${life.budget.spent_life:.4f}，本月 ${life.budget.spent_month:.4f}")
    if life.meta.get("death"):
        print(f"死亡：{life.meta['death']}")
    return 0


def cmd_run(args, cfg) -> int:
    while True:
        life_id = args.life or current_life_id(cfg)
        if not life_id:
            if not args.auto_birth:
                print("还没有个体。先运行：adam birth --genome genomes/gen1.yaml")
                return 1
            life = Life.birth(load_genome(args.auto_birth), cfg)
            _say(f"诞生了：{life.life_id}")
            life_id = life.life_id
        life = Life.resume(life_id, cfg)
        status = life.run(args.max_ticks)
        _say(f"{life_id} 第 {life.tick} 回合：{STATUS_CN.get(status, status)}")
        if args.once or args.max_ticks:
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
            cfg = load_config(args.config)  # 你提高了预算上限的话，这里会读到
        else:
            time.sleep(300)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="adam", description="数字生命框架")
    p.add_argument("--config", default="config.yaml", help="配置文件（默认 config.yaml）")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("birth", help="用一份基因诞生一个新个体")
    b.add_argument("--genome", required=True)
    r = sub.add_parser("run", help="让当前个体活下去")
    r.add_argument("--life", help="指定个体编号（默认当前个体）")
    r.add_argument("--max-ticks", type=int, help="最多做多少次决定就停（调试用；睡眠会跨过多个回合）")
    r.add_argument("--once", action="store_true", help="跑一轮就退出，不等待")
    r.add_argument("--auto-birth", help="还没有任何个体时，用这份基因诞生第一个")
    s = sub.add_parser("status", help="看看它现在怎么样")
    s.add_argument("--life")
    args = p.parse_args(argv)
    _load_env()
    cfg = load_config(args.config)
    return {"birth": cmd_birth, "run": cmd_run, "status": cmd_status}[args.cmd](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
