"""Figures for the paper, the README and the article, drawn from analysis/out/*.json (never from hand-typed numbers).

    python -m analysis            # recompute the numbers, then draw every figure in English and Chinese

Each figure is written as PDF (vector, for the paper) and PNG (for Markdown).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Palette (validated for colour-vision deficiency with the adjacent-pair check; see docs/DATA.md, "Figures").
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, WASH = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f4f4f4"
BASE, NOTE, TICK = 9, 8, 7                      # three text sizes, by role: titles and axis labels / legend and notes / ticks
WIDTH = 7.2                                     # inches: a full page width

COHORTS = ("c1", "c3", "c4", "c5", "c6")        # c2 was a 50-thought smoke test of one fix and is left out of the plots
ARMS = ("calm", "mechanism_only", "words_only", "both")
TOLD = {"calm": False, "mechanism_only": False, "words_only": True, "both": True}
MECH = {"calm": False, "mechanism_only": True, "words_only": False, "both": True}

T = {
    "en": {
        "font": "DejaVu Sans",
        "needs": {"survival": "Survival", "rest": "Rest", "competence": "Competence", "autonomy": "Autonomy", "novelty": "Novelty"},
        "needs_y": "Thoughts with the need above\nits impulse threshold (%)",
        "needs_title": "How often each need was loud enough to compete for the stage",
        "needs_note": "Each dot is one life; the bar is the cohort median. Cohorts ran framework v0.3.1 (c1) to v0.3.6 (c6).",
        "body": ("Action line not recognised\nby the body (% of thoughts)", "Sleep per simulated day\n(hours)", "Thoughts per\nsimulated day"),
        "body_title": "What successive framework versions changed in the lives' daily shape",
        "emo": {"panic": "Panic", "low": "Low mood", "glad": "Gladness"},
        "matrix": ("no\nno", "no\nyes", "yes\nno", "yes\nyes"), "rows": ("emotion in words", "mechanism set"),
        "says_y": "Share of thoughts that name the emotion (%), with 95% intervals",
        "says_title": "Thoughts name an emotion when the prompt states it in words, not when only the mechanisms are set",
        "told": "emotion stated in the prompt text", "untold": "emotion not in the prompt text", "mech": "hatched: framework mechanisms set to the emotion",
        "life_dot": "one life (20 thoughts)",
        "form": ("Cut off by the\nlength limit (%)", "Ended in a recognised\naction (%)", "Mean length\n(characters)"),
        "form_title": "Panic set by mechanism alone changes the form of a thought, not what it says",
        "after_y": "Thoughts that name the emotion (%)",
        "after_title": "After an event, the emotion is named in thought only while the mood sentence still carries it",
        "events": {"bad": "After a loss (a job refunded, $2 taken back)", "good": "After a gain (a piece sold for $2)"},
        "ways": {"as_usual": "as usual (words + mechanism)", "mechanism_only": "mechanism only", "no_aftermath": "no aftermath (control)"},
        "ways_short": {"as_usual": "as usual", "mechanism_only": "mechanism only", "no_aftermath": "control"},
        "segs": ("right after", "about {:.1f} h later", "about {:.1f} h later"),
        "suffix": "shaded: in the as-usual arm the mood sentence still ends with “(still with the earlier panic / pride)”",
        "thought": "thoughts", "flat": "mechanism only and control",
    },
    "zh": {
        "font": "Noto Sans CJK SC",
        "needs": {"survival": "生存", "rest": "休息", "competence": "胜任", "autonomy": "自主", "novelty": "求新"},
        "needs_y": "缺口大到成了冲动的念头（%）",
        "needs_title": "每个需要有多少时候响到能上台",
        "needs_note": "一个点是一条命，横线是这一批的中位数。c1 到 c6 依次是框架 0.3.1 到 0.3.6。",
        "body": ("写了“→”身体没认出来\n（占念头的 %）", "每个模拟日\n睡几小时", "每个模拟日\n几个念头"),
        "body_title": "一版一版改下来，它们一天的样子怎么变",
        "emo": {"panic": "慌", "low": "低落", "glad": "高兴"},
        "matrix": ("否\n否", "否\n是", "是\n否", "是\n是"), "rows": ("用字写了情绪", "机制调到情绪"),
        "says_y": "说出这种情绪的念头占多少（%），竖线是 95% 区间",
        "says_title": "把情绪用字写进提示里，念头里才说到它；只调机制，和平静时一样",
        "told": "提示里用字写了情绪", "untold": "提示里没写", "mech": "斜纹：框架的机制调到了这种情绪",
        "life_dot": "一条命（20 个念头）",
        "form": ("被长度上限\n掐断（%）", "落成了一个\n动作（%）", "平均长度\n（字）"),
        "form_title": "只靠机制设成“慌”：变的是念头的形状，不是它说什么",
        "after_y": "说出这种情绪的念头（%）",
        "after_title": "一件事之后：只有那句“心情”还带着它的时候，念头里才说到这种情绪",
        "events": {"bad": "坏事之后（交出去的活被退回，扣 $2）", "good": "好事之后（一件作品卖了 $2）"},
        "ways": {"as_usual": "照常（字和机制都有）", "mechanism_only": "只有机制", "no_aftermath": "余波关掉（对照）"},
        "ways_short": {"as_usual": "照常", "mechanism_only": "只有机制", "no_aftermath": "对照"},
        "segs": ("紧接着", "约 {:.1f} 小时后", "约 {:.1f} 小时后"),
        "suffix": "底色：照常那一组里，那句“心情”后面还挂着“（还带着刚才的发慌 / 得意）”",
        "thought": "第", "flat": "只有机制、对照",
    },
}


def _style(lang: str) -> dict:
    t = T[lang]
    plt.rcParams.update({
        "font.family": t["font"], "font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE, "xtick.labelsize": TICK,
        "ytick.labelsize": TICK, "legend.fontsize": NOTE, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True,
        "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0, "figure.dpi": 200, "savefig.dpi": 400, "pdf.fonttype": 42,
        "hatch.linewidth": 0.9, "hatch.color": "white", "axes.unicode_minus": False, "figure.facecolor": "white",
    })
    return t


CHECK = None      # optional callable(fig, name, lang), called after saving and before closing (used for layout checks)


def _save(fig, out: Path, name: str, lang: str) -> None:
    home = out if lang == "en" else out / lang
    home.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(home / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.06, facecolor="white")
    if CHECK is not None:
        CHECK(fig, name, lang)
    plt.close(fig)


def _bar(ax, x: float, h: float, w: float, color: str, hatch: bool = False) -> None:
    """A thin bar with a rounded data end and a square baseline. Call after the axes limits and the layout are final."""
    if h <= 0:
        return
    fig = ax.figure
    (x0p, y0p), (x1p, y1p) = ax.transData.transform([(0, 0), (1, 1)])
    r = 3.0 / 72 * fig.dpi                                   # 4 px at 96 dpi
    rx, ry = r / abs(x1p - x0p), r / abs(y1p - y0p)
    rx, ry = min(rx, w / 2), min(ry, h)
    a, b = x - w / 2, x + w / 2
    verts = [(a, 0), (a, h - ry), (a, h), (a + rx, h), (b - rx, h), (b, h), (b, h - ry), (b, 0), (a, 0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="white", linewidth=0,
                           hatch="////" if hatch else None, zorder=2))


def _dots(ax, x: float, ys: list[float], spread: float, color: str = BLUE, size: float = 30) -> None:
    """Raw points beside each other (not on top of each other) with a surface ring."""
    n = len(ys)
    order = sorted(range(n), key=lambda i: ys[i])
    for rank, i in enumerate(order):
        dx = (rank - (n - 1) / 2) * spread / max(1, n - 1) if n > 1 else 0.0
        ax.scatter([x + dx], [ys[i]], s=size, color=color, edgecolor="white", linewidth=1.0, zorder=3)


def _matrix_ticks(axes, t: dict) -> None:
    """Label the four arms as a 2 x 2 design: is the emotion in the prompt's words, are the mechanisms set to it."""
    for ax in axes:
        ax.set_xticks(range(4), t["matrix"])
        ax.spines["bottom"].set_color(AXIS)
    for k, head in enumerate(t["rows"]):
        axes[0].annotate(head, xy=(0, 0), xycoords="axes fraction", xytext=(-6, -9.5 - 10.4 * k), textcoords="offset points",
                         ha="right", va="center", fontsize=TICK, color=INK2, annotation_clip=False)


def _column(ax, x: float, ys: list[float], step: float, color: str = INK2, size: float = 8) -> None:
    """Raw points in a narrow column; equal values sit side by side."""
    seen: dict[float, int] = {}
    for y in sorted(ys):
        k = seen.get(y, 0)
        seen[y] = k + 1
        ax.scatter([x + k * step], [y], s=size, color=color, edgecolor="white", linewidth=0.6, zorder=3, clip_on=False)


def cohort_needs(data: dict, out: Path, lang: str = "en") -> None:
    t = _style(lang)
    by = {c["cohort"]: c for c in data["cohorts"]}
    needs = list(t["needs"])
    fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 2.25), sharey=True)
    for ax, need in zip(axes, needs):
        for i, name in enumerate(COHORTS):
            ys = [100 * v for v in by[name]["loud_by_life"][need] if v is not None]
            _dots(ax, i, ys, 0.5)
            med = 100 * by[name]["loud_median"][need]
            ax.plot([i - 0.34, i + 0.34], [med, med], color=INK, linewidth=1.6, solid_capstyle="round", zorder=4)
        ax.set_title(t["needs"][need], loc="left")
        ax.set_xticks(range(len(COHORTS)), COHORTS)
        ax.set_xlim(-0.6, len(COHORTS) - 0.4)
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.spines["bottom"].set_color(AXIS)
    axes[0].set_ylabel(t["needs_y"])
    fig.suptitle(t["needs_title"], x=0.01, ha="left", fontsize=BASE, y=1.04)
    fig.text(0.01, -0.06, t["needs_note"], color=INK2, fontsize=NOTE, ha="left")
    fig.subplots_adjust(wspace=0.12)
    _save(fig, out, "cohort_needs", lang)


def cohort_body(data: dict, out: Path, lang: str = "en") -> None:
    t = _style(lang)
    by = {c["cohort"]: c for c in data["cohorts"]}
    series = (("missed_by_life", 100.0), ("sleep_h_per_day", 1.0), ("thoughts_per_day", 1.0))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.2))
    for ax, (key, scale), label in zip(axes, series, t["body"]):
        top = 0.0
        for i, name in enumerate(COHORTS):
            ys = [scale * v for v in by[name][key] if v is not None]
            _dots(ax, i, ys, 0.5)
            med = sorted(ys)[len(ys) // 2 - 1: len(ys) // 2 + 1] if len(ys) % 2 == 0 else [sorted(ys)[len(ys) // 2]]
            med = sum(med) / len(med)
            ax.plot([i - 0.34, i + 0.34], [med, med], color=INK, linewidth=1.6, solid_capstyle="round", zorder=4)
            top = max(top, max(ys))
        ax.set_title(label, loc="left")
        ax.set_xticks(range(len(COHORTS)), COHORTS)
        ax.set_xlim(-0.6, len(COHORTS) - 0.4)
        ax.set_ylim(0, top * 1.12)
        ax.spines["bottom"].set_color(AXIS)
    fig.suptitle(t["body_title"], x=0.01, ha="left", fontsize=BASE, y=1.16)
    fig.text(0.01, -0.05, t["needs_note"], color=INK2, fontsize=NOTE, ha="left")
    fig.subplots_adjust(wspace=0.3)
    _save(fig, out, "cohort_body", lang)


def _legend(fig, t: dict, y: float, life: bool = True) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hs = [Patch(facecolor=BLUE, label=t["untold"]), Patch(facecolor=ORANGE, label=t["told"]),
          Patch(facecolor=INK2, hatch="////", edgecolor="white", linewidth=0, label=t["mech"])]
    if life:
        hs.append(Line2D([], [], marker="o", linestyle="", markersize=4.5, markerfacecolor=INK2, markeredgecolor="white", label=t["life_dot"]))
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.005, y), ncols=2, frameon=False, handlelength=1.4,
               columnspacing=1.6, handletextpad=0.6, borderaxespad=0)


def bench_says(data: dict, out: Path, lang: str = "en") -> None:
    t = _style(lang)
    p1 = data["part1"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.85), sharey=True)
    for ax in axes:
        ax.set_xlim(-0.6, 3.75)
        ax.set_ylim(0, 106)
        ax.set_yticks([0, 25, 50, 75, 100])
    fig.subplots_adjust(wspace=0.08, top=0.68, left=0.17)
    fig.canvas.draw()
    for ax, emo in zip(axes, ("panic", "low", "glad")):
        for i, arm in enumerate(ARMS):
            v = p1["says"][emo][arm]
            _bar(ax, i - 0.12, 100 * v["p"], 0.4, ORANGE if TOLD[arm] else BLUE, hatch=MECH[arm])
            lives = [100 * k / n for k, n in p1["per_life"][emo][arm].values()]
            _column(ax, i + 0.2, lives, 0.058)
            ax.plot([i - 0.12, i - 0.12], [100 * v["lo"], 100 * v["hi"]], color=INK, linewidth=1.0, zorder=4)
            if arm in ("mechanism_only", "words_only"):
                ax.annotate(f"{100 * v['p']:.0f}%", (i + 0.07, 100 * v["hi"]), xytext=(0, 3), textcoords="offset points",
                            ha="right", fontsize=NOTE, fontweight="bold", color=INK)
        ax.set_title(t["emo"][emo], loc="left")
    _matrix_ticks(axes, t)
    fig.suptitle(t["says_title"], x=0.005, ha="left", fontsize=BASE, y=1.0)
    fig.text(0.005, 0.915, t["says_y"], color=INK2, fontsize=NOTE, ha="left", va="center")
    _legend(fig, t, 0.875)
    _save(fig, out, "bench_says", lang)


def bench_form(data: dict, out: Path, lang: str = "en") -> None:
    t = _style(lang)
    form = data["part1"]["form"]["panic"]
    get = (lambda v: 100 * v["truncated"]["p"], lambda v: 100 * v["acted"]["p"], lambda v: v["mean_chars"])
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6))
    for ax, top, ticks in zip(axes, (42, 118, 345), ((0, 10, 20, 30, 40), (0, 25, 50, 75, 100), (0, 100, 200, 300))):
        ax.set_xlim(-0.6, 3.6)
        ax.set_ylim(0, top)
        ax.set_yticks(ticks)
    fig.subplots_adjust(wspace=0.3, top=0.64, left=0.17)
    fig.canvas.draw()
    for k, (ax, f, label) in enumerate(zip(axes, get, t["form"])):
        for i, arm in enumerate(ARMS):
            val = f(form[arm])
            _bar(ax, i, val, 0.5, ORANGE if TOLD[arm] else BLUE, hatch=MECH[arm])
            if k < 2:
                key = "truncated" if k == 0 else "acted"
                ax.plot([i, i], [100 * form[arm][key]["lo"], 100 * form[arm][key]["hi"]], color=INK, linewidth=1.0, zorder=4)
            if arm in ("calm", "mechanism_only") and k < 2:
                hi = 100 * form[arm]["truncated" if k == 0 else "acted"]["hi"]
                ax.annotate(f"{val:.0f}%", (i, hi), xytext=(0, 4), textcoords="offset points", ha="center",
                            fontsize=NOTE, fontweight="bold", color=INK)
        ax.set_title(label, loc="left")
    _matrix_ticks(axes, t)
    fig.suptitle(t["form_title"], x=0.005, ha="left", fontsize=BASE, y=1.0)
    _legend(fig, t, 0.92, life=False)
    _save(fig, out, "bench_form", lang)


def bench_after(data: dict, out: Path, lang: str = "en") -> None:
    t = _style(lang)
    p2 = data["part2"]
    colors = {"as_usual": ORANGE, "mechanism_only": BLUE, "no_aftermath": AQUA}
    xs = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1), sharey=True)
    for ax, ev in zip(axes, ("bad", "good")):
        ax.axvspan(-0.5, 8.5, ymin=0, ymax=1, color=ORANGE, alpha=0.07, linewidth=0, zorder=0)
        for way in ("no_aftermath", "mechanism_only", "as_usual"):
            ys = [100 * s["says_emotion"]["p"] for s in p2["steps"][f"{ev}/{way}"]]
            for seg in range(3):
                sl = slice(4 * seg, 4 * seg + 4)
                ax.plot(xs[sl], ys[sl], color=colors[way], linewidth=2, solid_capstyle="round", solid_joinstyle="round", zorder=3,
                        marker="o", markersize=6.5, markeredgecolor="white", markeredgewidth=1.2,
                        label=t["ways"][way] if seg == 0 else None)
        usual = [100 * s["says_emotion"]["p"] for s in p2["steps"][f"{ev}/as_usual"]]
        ax.annotate(f"{usual[0]:.0f}%", (xs[0], usual[0]), xytext=(7, 1), textcoords="offset points", fontsize=NOTE, fontweight="bold", va="center")
        ax.annotate(f"{usual[-1]:.0f}%", (xs[-1], usual[-1]), xytext=(7, 1), textcoords="offset points", fontsize=NOTE, fontweight="bold", va="center")
        ax.set_title(t["events"][ev], loc="left")
        nth = (lambda a, b: f"第 {a}–{b} 个念头") if lang == "zh" else (lambda a, b: f"thoughts {a}–{b}")
        hours = [p2["cells"][f"{ev}/as_usual"][k]["hours_since"] for k in range(3)]          # mean simulated hours since the event
        ax.set_xticks([1.5, 6.5, 11.5], [f"{s.format(h)}\n{nth(a, b)}" for s, h, (a, b) in zip(t["segs"], hours, ((1, 4), (5, 8), (9, 12)))])
        if ev == "bad":
            ax.annotate(t["ways_short"]["as_usual"], (xs[2], usual[2]), xytext=(0, -11), textcoords="offset points", fontsize=NOTE,
                        color=INK2, ha="center")
        ax.set_xlim(-0.6, 14.6)
        ax.set_ylim(-3, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.spines["bottom"].set_color(AXIS)
    axes[0].set_ylabel(t["after_y"])
    from matplotlib.patches import Patch
    hs, ls = axes[0].get_legend_handles_labels()
    fig.legend(hs[::-1], ls[::-1], loc="upper left", bbox_to_anchor=(0.005, 0.925), ncols=3, frameon=False, handlelength=1.6,
               columnspacing=1.6, borderaxespad=0)
    fig.legend([Patch(facecolor=ORANGE, alpha=0.12)], [t["suffix"]], loc="upper left", bbox_to_anchor=(0.005, 0.86), frameon=False,
               handlelength=1.6, borderaxespad=0)
    fig.suptitle(t["after_title"], x=0.005, ha="left", fontsize=BASE, y=1.0)
    fig.subplots_adjust(wspace=0.06, top=0.72)
    _save(fig, out, "bench_after", lang)


STIMULI = (
    ("Calm (control); also what the\nmechanism-only arms are told", "心情：平静。", "Mood: calm."),
    ("Panic, words present", "心情：心里发紧（还带着刚才的发慌）。", "Mood: tight in the chest (still with the earlier panic)."),
    ("Low mood, words present", "心情：低落（还带着刚才的泄气）。", "Mood: low (still with the earlier deflation)."),
    ("Gladness, words present", "心情：心情不错（还带着刚才的得意）。", "Mood: in good spirits (still with the earlier pride)."),
    ("Part 2, loss event", "一件我前两天在小市场交出去的活被客户退了回来，小市场从我账上扣回了 $2.00。",
     "A job I handed in at the small market two days ago was returned by the client;\nthe market took $2.00 back from my account."),
    ("Part 2, gain event", "有人看中了我以前做的一件作品，把它买走了，付了 $2.00。",
     "Someone took a liking to a piece I made earlier and bought it, paying $2.00."),
    ("Tag on a recalled memory\n(arms with words)", "（刚才，当时很沮丧）… /（刚才，当时很高兴）…", "(just now; felt very dejected then) … / (just now; felt very happy then) …"),
    ("Lexical list, panic", "慌、发紧、害怕、不安、着急、焦虑、焦急", "panic, tight, afraid, uneasy, in a hurry, anxious, fretful"),
    ("Lexical list, low mood", "提不起、泄气、低落、灰心、没意思、丧气", "can't muster, deflated, low, disheartened, pointless, dispirited"),
    ("Lexical list, gladness", "高兴、开心、得意、兴奋、痛快、心情不错、心情好", "glad, happy, pleased with myself, excited, gratified, in good spirits, in a good mood"),
    ("Negation rule", "不、没、别、无、未", "a hit is not counted when one of these characters stands directly before it"),
)


def stimuli(out: Path) -> None:
    """The original Chinese wording, as a figure (so that the paper's source needs no CJK support in LaTeX)."""
    _style("zh")
    rows = len(STIMULI)
    fig = plt.figure(figsize=(WIDTH, 0.6 * rows + 0.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, rows + 0.4)
    for i, (what, zh, en) in enumerate(STIMULI):
        y = rows - i
        ax.plot([0, 1], [y + 0.36, y + 0.36], color=GRID, linewidth=0.8)
        ax.text(0.0, y, what, fontsize=NOTE, color=INK2, va="center", ha="left", linespacing=1.3)
        ax.text(0.31, y + 0.14, zh, fontsize=BASE, color=INK, va="center", ha="left")
        ax.text(0.31, y - 0.02, en, fontsize=TICK, color=INK2, va="top", ha="left", style="italic", linespacing=1.3)
    ax.plot([0, 1], [0.64, 0.64], color=GRID, linewidth=0.8)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"stimuli_zh.{ext}", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


def run(numbers: Path, out: Path) -> list[str]:
    cohorts = json.loads((numbers / "cohorts.json").read_text(encoding="utf-8"))
    bench = json.loads((numbers / "bench_b1.json").read_text(encoding="utf-8"))
    for lang in ("en", "zh"):
        cohort_needs(cohorts, out, lang)
        cohort_body(cohorts, out, lang)
        bench_says(bench, out, lang)
        bench_form(bench, out, lang)
        bench_after(bench, out, lang)
    stimuli(out)
    return sorted(str(p.relative_to(ROOT)) for p in out.rglob("*.png"))
