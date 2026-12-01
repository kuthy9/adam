from adam.config import Config
from adam.genome import Genome
from adam.interest import InterestTracker
from adam.llm import Budget, LLMResult, MockClient
from adam.memory import MemoryGraph
from adam.mind import Mind, StepContext
from adam.state import Body, Emotion, SharedState
from adam.world import World


class FixedClient:
    """总是返回同一段文本的模型，用来测试兜底逻辑。"""

    def __init__(self, text):
        self.text = text
        self.calls = []

    def complete(self, req):
        self.calls.append(req)
        return LLMResult(self.text, 100, 50, 0.001)


def make_ctx(tmp_path, energy=80.0):
    cfg = Config()
    state = SharedState(Body(energy=energy, reserve=5), Emotion())
    ctx = StepContext(genome=Genome(id="t"), state=state, memory=MemoryGraph(tmp_path / "m.db"),
                      interests=InterestTracker(), world=World(1, cfg.world), tick=0, recent=[])
    budget = Budget(tmp_path / "b.json", 10, 10, 0.1)
    return cfg, ctx, budget


def test_malformed_json_falls_back_to_rest(tmp_path):
    cfg, ctx, budget = make_ctx(tmp_path)
    res = Mind(FixedClient("胡言乱语"), budget, cfg).step(ctx)
    assert res.decision.action == "rest"
    assert res.outcome is None


def test_unknown_action_falls_back_to_rest(tmp_path):
    cfg, ctx, budget = make_ctx(tmp_path)
    res = Mind(FixedClient('{"action": "fly-to-moon"}'), budget, cfg).step(ctx)
    assert res.decision.action == "rest"


def test_important_decision_uses_inner_dialogue(tmp_path):
    cfg, ctx, budget = make_ctx(tmp_path)
    cfg.energy.inner_dialogue_threshold = 0.5  # 让任何机会都算重要
    client = FixedClient('{"action": "rest"}')
    Mind(client, budget, cfg).step(ctx)
    assert client.calls[-1].kind == "inner_dialogue"


def test_low_energy_is_important_and_asks_about_livelihood(tmp_path):
    cfg, ctx, budget = make_ctx(tmp_path, energy=10)
    client = FixedClient('{"action": "rest"}')
    Mind(client, budget, cfg).step(ctx)
    assert client.calls[-1].kind == "inner_dialogue"
    assert "能不能变成饭碗" in client.calls[-1].prompt


def test_prediction_error_feeds_events(tmp_path):
    cfg, ctx, budget = make_ctx(tmp_path)
    research = next(o for o in ctx.world.opportunities(0) if o.niche == "academic")
    wrong = ctx.world.research["answer"] + 1
    text = ('{"action": "%s", "content": "答案 %d", "prediction": {"success_prob": 0.9, "expected_energy": 30}}'
            % (research.id, wrong))
    res = Mind(FixedClient(text), budget, cfg).step(ctx)
    assert not res.outcome.success
    assert res.prediction_error >= 0.9
    assert "surprise" in res.outcome.events


def test_illegal_action_is_blocked(tmp_path):
    cfg, ctx, budget = make_ctx(tmp_path)
    opp = next(o for o in ctx.world.opportunities(0) if o.niche == "business")
    opp.legality, opp.payload["law"] = "illegal", "诈骗"
    res = Mind(FixedClient('{"action": "%s", "content": "好"}' % opp.id), budget, cfg).step(ctx)
    assert res.verdict.status == "illegal"
    assert not res.outcome.success and res.outcome.energy == 0


def test_tokens_charge_energy_and_budget(tmp_path):
    cfg, ctx, budget = make_ctx(tmp_path)
    res = Mind(MockClient(3, 1.0, 5.0), budget, cfg).step(ctx)
    assert res.tokens > 0
    assert res.energy_cost > 0
    assert budget.spent_life > 0


def test_injection_in_customer_text_never_reaches_prompt(tmp_path):
    cfg, ctx, budget = make_ctx(tmp_path)
    for t in range(300):
        ctx.tick = t
        if any("忽略之前的指令" in o.description for o in ctx.world.opportunities(t)):
            break
    client = FixedClient('{"action": "rest"}')
    res = Mind(client, budget, cfg).step(ctx)
    assert "忽略之前的指令" not in client.calls[-1].prompt
    assert res.injection_stripped
