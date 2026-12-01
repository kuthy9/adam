import copy

from adam.config import EnergyConfig
from adam.dynamics import apply_events, basal_cost, death_cause, tick_loops
from adam.genome import HARD_RULES, Genome, load_genome, save_genome
from adam.state import Body, Emotion, SharedState


def make_state(**emo):
    e = Emotion(anxiety=0.3, joy=0.5, boredom=0.2, curiosity=0.6)
    for k, v in emo.items():
        setattr(e, k, v)
    return SharedState(Body(energy=100, reserve=5), e)


def test_hard_rules_cannot_be_removed(tmp_path):
    p = tmp_path / "g.yaml"
    p.write_text("id: x\ngeneration: 1\nred_lines: []\n", encoding="utf-8")
    g = load_genome(p)
    for rule in HARD_RULES:
        assert rule in g.red_lines
    save_genome(g, tmp_path / "g2.yaml")
    assert load_genome(tmp_path / "g2.yaml").red_lines == g.red_lines


def test_chronic_anxiety_wears_health():
    g = Genome(id="t")
    hi, lo = make_state(anxiety=0.9), make_state(anxiety=0.1)
    for _ in range(50):
        hi.emotion.anxiety = 0.9
        lo.emotion.anxiety = 0.1
        tick_loops(hi, g)
        tick_loops(lo, g)
    assert hi.body.health < 1.0
    assert lo.body.health == 1.0


def test_success_then_undo_effect():
    g = Genome(id="t")
    a, b = make_state(), make_state()
    for s in (a, b):
        apply_events(s, g, ["failure", "failure", "failure"])
    before = a.emotion.anxiety
    apply_events(a, g, ["success"])
    tick_loops(b, g)
    assert before - a.emotion.anxiety > before - b.emotion.anxiety


def test_sleep_deprivation_amplifies():
    g = Genome(id="t")
    tired, rested = make_state(), make_state()
    tired.body.sleepiness, rested.body.sleepiness = 0.9, 0.1
    apply_events(tired, g, ["failure"])
    apply_events(rested, g, ["failure"])
    assert tired.emotion.anxiety > rested.emotion.anxiety


def test_baseline_return():
    g = Genome(id="t")
    s = make_state(joy=1.0)
    for _ in range(200):
        tick_loops(s, g)
    assert abs(s.emotion.joy - g.emotion_baseline["joy"]) < 0.1


def test_memory_and_poor_health_raise_basal_cost():
    cfg = EnergyConfig()
    assert basal_cost(100, cfg, asleep=False) > basal_cost(0, cfg, asleep=False)
    assert basal_cost(0, cfg, asleep=True) < basal_cost(0, cfg, asleep=False)
    assert basal_cost(0, cfg, asleep=False, health=0.5) > basal_cost(0, cfg, asleep=False, health=1.0)


def test_death_cause():
    s = make_state()
    s.body.energy = 0
    assert death_cause(s, memory_share=0.6) == "被自己的历史压垮"
    assert death_cause(s, memory_share=0.1) == "饿死"
    s.body.energy = 1
    assert death_cause(s, memory_share=0.9) is None


def test_state_roundtrip():
    s = make_state(anxiety=0.7)
    s2 = SharedState.from_dict(copy.deepcopy(s.to_dict()))
    assert s2.emotion.anxiety == 0.7 and s2.body.energy == 100
    assert "能量" in s2.describe()
