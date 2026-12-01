from adam.clock import FakeClock
from adam.config import Config, WalletConfig
from adam.genome import Genome
from adam.llm import LLMResult, MockClient
from adam.memory import MemoryGraph
from adam.mind import Mind
from adam.sleep import run_sleep
from adam.state import Body, Emotion, SharedState
from adam.wallet import Wallet


class FixedClient:
    def __init__(self, text):
        self.text = text

    def complete(self, req):
        self.last = req
        return LLMResult(self.text, 10, 10, 0.0)


def setup(tmp_path, client):
    cfg = Config()
    mind = Mind(client, Wallet(tmp_path / "w.json", WalletConfig(), FakeClock()), cfg)
    mem = MemoryGraph(tmp_path / "m.db")
    state = SharedState(Body(energy=50, reserve=5, sleepiness=0.9, awake_ticks=40), Emotion(anxiety=0.8))
    return cfg, mind, mem, state


def test_sleep_resets_sleepiness_and_softens_memories(tmp_path):
    cfg, mind, mem, state = setup(tmp_path, MockClient(1))
    g = Genome(id="t")
    nid = mem.add("一次很痛的失败", "episode", tick=20, intensity=0.8, valence=-0.8)
    report = run_sleep(mind, g, state, mem, cfg, tick=30, last_sleep_tick=10)
    assert state.body.sleepiness == 0 and state.body.awake_ticks == 0
    assert mem.get(nid).intensity < 0.8
    assert state.emotion.anxiety < 0.8
    assert report.tokens > 0


def test_lesson_promoted_only_when_recurring(tmp_path):
    text = '{"propositions": [], "lessons": ["累的时候别做大决定"], "question": "它在怕什么？"}'
    cfg, mind, mem, state = setup(tmp_path, FixedClient(text))
    g = Genome(id="t")
    r1 = run_sleep(mind, g, state, mem, cfg, tick=10, last_sleep_tick=0)
    assert r1.lessons_promoted == []
    assert all("累的时候" not in n.text for n in mem.layer3())
    r2 = run_sleep(mind, g, state, mem, cfg, tick=20, last_sleep_tick=10)
    assert r2.lessons_promoted == ["累的时候别做大决定"]
    assert any("累的时候" in n.text for n in mem.layer3())


def test_sleep_links_propositions_to_episodes(tmp_path):
    text = ('{"propositions": [{"text": "熬夜让我第二天没力气", "kind": "semantic", '
            '"link_to_recent": 0, "relation": "causal"}], "lessons": [], "question": "q"}')
    cfg, mind, mem, state = setup(tmp_path, FixedClient(text))
    mem.add("昨晚熬夜做题", "episode", tick=5)
    run_sleep(mind, Genome(id="t"), state, mem, cfg, tick=10, last_sleep_tick=0)
    res = mem.recall("熬夜做题", tick=10, mood=0, k=5)
    assert any("没力气" in n.text for n in res)


def test_sleep_prunes_to_cap(tmp_path):
    cfg, mind, mem, state = setup(tmp_path, MockClient(2))
    cfg.energy.max_memory_nodes = 50
    for i in range(200):
        mem.add(f"琐事 {i}", "episode", tick=i, importance=0.1)
    report = run_sleep(mind, Genome(id="t"), state, mem, cfg, tick=200, last_sleep_tick=150)
    assert mem.weight() <= 50
    assert report.pruned >= 150


def test_sleep_report_has_structured_propositions(tmp_path):
    cfg, mind, mem, state = setup(tmp_path, MockClient(1))
    mem.add("接了一单生意", "episode", tick=5)
    rep = run_sleep(mind, Genome(id="t"), state, mem, cfg, tick=10, last_sleep_tick=0)
    assert rep.propositions and set(rep.propositions[0]) >= {"text", "situation", "action", "result"}


def test_sleep_does_not_turn_thinking_on(tmp_path):
    client = FixedClient('{"propositions": [], "lessons": [], "question": "q"}')
    cfg, mind, mem, state = setup(tmp_path, client)
    run_sleep(mind, Genome(id="t"), state, mem, cfg, tick=10, last_sleep_tick=0)
    assert client.last.thinking is False
