import re

import pytest

from adam.config import PhysiologyConfig
from adam.genome import Genome
from adam.physiology import feelings, temperament, thinking_params
from adam.state import Body, Emotion, SharedState


def state(**kw):
    body = {k: kw.pop(k) for k in ("sleepiness", "health") if k in kw}
    return SharedState(Body(energy=0.0, reserve=0.0, **body), Emotion(**kw))


def test_tired_thinks_shorter_and_recalls_less():
    p = thinking_params(state(sleepiness=1.0), Genome(id="t"), PhysiologyConfig(), important=False)
    assert p.max_tokens < 900 and p.recall_k < 5 and not p.thinking and p.effort is None


def test_rested_and_calm_uses_base_values():
    p = thinking_params(state(), Genome(id="t"), PhysiologyConfig(), important=False)
    assert (p.max_tokens, p.recall_k, p.context_items, p.spread) == (900, 5, 8, True)


def test_anxious_narrows_context_and_stops_spreading():
    g = Genome(id="t", loop_gains={"mood_breadth": 1.0})
    p = thinking_params(state(anxiety=1.0), g, PhysiologyConfig(), important=False)
    assert p.context_items < 8 and p.spread is False


def test_curious_and_happy_recalls_more():
    g = Genome(id="t", loop_gains={"mood_breadth": 1.0})
    p = thinking_params(state(joy=1.0, anxiety=0.0, curiosity=1.0), g, PhysiologyConfig(), False)
    assert p.recall_k > 5


def test_important_turns_on_thinking_with_extra_tokens():
    p = thinking_params(state(), Genome(id="t"), PhysiologyConfig(), important=True)
    assert p.thinking and p.effort == "high" and p.max_tokens == 900 + 4000


def test_dying_uses_max_effort():
    p = thinking_params(state(), Genome(id="t"), PhysiologyConfig(), False, dying=True)
    assert p.thinking and p.effort == "max"


@pytest.mark.parametrize("kw", [{}, {"sleepiness": 0.9, "anxiety": 0.9}, {"joy": 0.9, "boredom": 0.9, "curiosity": 0.9},
                                {"health": 0.2}])
def test_feelings_have_no_digits(kw):
    for runway in (None, 1.0, 10.0, 30.0, 100.0):
        text = feelings(state(**kw), runway)
        assert text and not re.search(r"\d", text)


def test_feelings_mention_money_only_with_runway():
    assert "钱" not in feelings(state(), None)
    assert "撑不住" in feelings(state(), 1.0)
    assert "宽裕" in feelings(state(), 100.0)


def test_calm_feelings():
    assert feelings(state(anxiety=0.3, joy=0.5, boredom=0.2, curiosity=0.6), None) == "身体和心情都还平稳"


def test_temperament_has_no_digits():
    t = temperament(Genome(id="t", traits={"curiosity": 0.9, "desperation": 0.8}))
    assert "新东西" in t and "孤注一掷" in t and not re.search(r"\d", t)
