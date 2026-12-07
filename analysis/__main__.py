"""python -m analysis [--no-figures]: recompute every reported number from the logs, then redraw the figures."""
import sys
from pathlib import Path

from . import bench, cohorts, figures, paper

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str]) -> int:
    out = ROOT / "analysis" / "out"
    out.mkdir(parents=True, exist_ok=True)
    c = cohorts.run(out)
    b = bench.run(out)
    print(f"lives {c['totals']['lives']}, thoughts {c['totals']['thoughts']}, model spend ${c['totals']['spent_usd']}")
    print(f"bench {b['name']}: {b['totals']['thoughts']} thoughts, ${b['totals']['cost_usd']}")
    tex = ROOT / "paper" / "generated" if (ROOT / "paper").is_dir() else None   # a paper source checked out next to the analysis
    print("numbers:", paper.run(out, tex))
    if "--no-figures" not in argv:
        for p in figures.run(out, ROOT / "figures"):
            print("  ", p)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
