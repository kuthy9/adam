"""The release analysis (analysis/): the statistics are right, and the numbers it reports come from the samples."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import stats  # noqa: E402


def test_wilson_interval_matches_known_values():
    lo, hi = stats.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    lo, hi = stats.wilson(0, 20)
    assert lo == 0.0 and hi == pytest.approx(0.1611, abs=1e-3)
    assert stats.wilson(0, 0) == (0.0, 0.0)


def test_two_proportion_and_sign_tests():
    assert stats.two_prop_p(22, 96, 41, 96) == pytest.approx(0.0035, abs=5e-4)
    assert stats.two_prop_p(10, 80, 10, 80) == 1.0
    assert stats.sign_test_p([1, 1, 1, 1, 1, 1, 1, 1]) == pytest.approx(2 / 2 ** 8)
    assert stats.sign_test_p([1, -1, 0, 0]) == 1.0


def test_cluster_bootstrap_resamples_lives_and_is_reproducible():
    a = {f"L{i}": (18, 20) for i in range(8)}
    b = {f"L{i}": (1, 20) for i in range(8)}
    d, lo, hi = stats.cluster_boot_diff(a, b, reps=2000, seed=1)
    assert d == pytest.approx(0.85) and lo == pytest.approx(0.85) and hi == pytest.approx(0.85)   # every life the same
    a["L0"], a["L1"] = (2, 20), (20, 20)
    d2, lo2, hi2 = stats.cluster_boot_diff(a, b, reps=2000, seed=1)
    assert lo2 < d2 < hi2 and (d2, lo2, hi2) == stats.cluster_boot_diff(a, b, reps=2000, seed=1)


# ---- the numbers in the documents are the numbers the analysis computes ----

NUMBERS = ROOT / "paper" / "generated" / "numbers.json"


@pytest.fixture(scope="module")
def numbers():
    return json.loads(NUMBERS.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def b1():
    from analysis import bench
    B = bench.bench_module()
    rows = B.load_rows(ROOT / "logs" / "bench" / "b1" / "samples.jsonl")
    return bench.part1(rows, B), bench.part2(rows, B), bench.mechanics(rows, B), rows


def test_bench_counts_come_from_the_samples(b1, numbers):
    p1, p2, mech, rows = b1
    assert len(rows) == 3328 and p1["n"] == 1600 and p2["n"] == 1728
    assert all(v["n"] == 160 for arms in p1["says"].values() for v in arms.values())
    # the calm control is one set of thoughts, scored against each emotion's word list
    assert p1["form"]["panic"]["calm"] == p1["form"]["low"]["calm"] == p1["form"]["glad"]["calm"]
    for emo in ("panic", "low", "glad"):
        for arm, v in p1["says"][emo].items():
            assert numbers[f"says.{emo}.{arm}"] == f"{100 * v['k'] / v['n']:.0f}"
            assert sum(k for k, _ in p1["per_life"][emo][arm].values()) == v["k"]
        assert numbers[f"mech.{emo}.identical"] == str(sum(s["same_input"] for s in mech[emo]["detail"]))
    assert all(len(steps) == 12 and all(s["says_emotion"]["n"] == 24 for s in steps) for steps in p2["steps"].values())


def test_words_carry_the_emotion_and_mechanism_alone_does_not(b1):
    """The paper's claim, stated as a test on the data: told arms far above untold arms in every life."""
    p1 = b1[0]
    for emo in ("panic", "low", "glad"):
        c = p1["contrasts"][emo]
        assert c["words_without_mechanism"]["lives_up"] == 8 and c["words_with_mechanism"]["lives_up"] == 8
        assert c["words_without_mechanism"]["lo"] > 0.25
        assert abs(c["mechanism_without_words"]["diff"]) < 0.05 and c["mechanism_without_words"]["lo"] <= 0 + 1e-9


@pytest.mark.parametrize("name", ["README.md", "README.zh.md", "docs/FINDINGS.md"])
def test_documents_quote_the_computed_numbers(name, numbers):
    text = (ROOT / name).read_text(encoding="utf-8")
    cells = lambda arm: " | ".join(f"{numbers[f'says.{e}.{arm}']}%" for e in ("panic", "low", "glad"))   # noqa: E731
    for arm in ("calm", "mechanism_only", "words_only", "both"):
        assert f"| {cells(arm)} |" in text, (name, arm)
    for key in ("tot.thoughts", "b.thoughts"):
        assert numbers[key] in text, (name, key)
    assert f"{numbers['mech.low.identical']} of {numbers['mech.low.scenes']}" in text or f"{numbers['mech.low.scenes']} 个场面里有 {numbers['mech.low.identical']} 个" in text


def test_every_number_the_paper_uses_exists(numbers):
    import re
    tex = (ROOT / "paper" / "adam.tex").read_text(encoding="utf-8")
    used = set(re.findall(r"\\N\{([^}]+)\}", tex))
    assert used and not sorted(used - set(numbers))
    assert not re.search(r"[\u4e00-\u9fff]", tex)          # the source must build without CJK support
    cited = set(k for group in re.findall(r"\\cite[pt]?\{([^}]+)\}", tex) for k in group.split(","))
    bib = set(re.findall(r"@\w+\{([^,]+),", (ROOT / "paper" / "references.bib").read_text(encoding="utf-8")))
    assert cited <= bib and not sorted(bib - cited)        # every citation resolves; nothing is listed without being cited
