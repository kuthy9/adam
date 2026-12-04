from adam import prompts
from adam.config import Config, MindConfig
from adam.genome import HARD_RULES, Genome
from adam.mind import Thought, depth_of, parse_thought, tokens_for
from adam.selfhood import Concern, Value
from adam.tools import build_toolbox
from adam.tools.accounts import AccountDesk
from adam.world import World


def specs(tmp_path):
    cfg = Config()
    cfg.world.mode = "sandbox"
    return build_toolbox(cfg, AccountDesk(tmp_path), World(1, cfg.world)).specs()


def test_plain_text_is_just_a_thought(tmp_path):
    t = parse_thought("今天有点闷。\n不知道该做什么。", specs(tmp_path))
    assert isinstance(t, Thought) and t.act is None and not t.fallback and "有点闷" in t.text
    empty = parse_thought("   ", specs(tmp_path))
    assert empty.act is None and empty.fallback and empty.text == ""


def test_do_with_json_args(tmp_path):
    raw = '想去看看有什么活。\n→ 做：sandbox {"op": "do", "id": "job-3-0", "content": "一句广告语"}'
    t = parse_thought(raw, specs(tmp_path))
    assert (t.act, t.tool) == ("do", "sandbox") and t.args == {"op": "do", "id": "job-3-0", "content": "一句广告语"}
    assert t.text == "想去看看有什么活。" and not t.fallback and not t.extra


def test_do_with_single_free_arg(tmp_path):
    t = parse_thought("→ 做：diary 今天很安静，我想记下来。", specs(tmp_path))
    assert (t.act, t.tool, t.args) == ("do", "diary", {"text": "今天很安静，我想记下来。"})
    t = parse_thought("→ 做：read_web https://example.com/a", specs(tmp_path))
    assert t.args == {"url": "https://example.com/a"}


def test_json_args_may_wrap_lines(tmp_path):
    raw = '→ 做：project {"op": "start",\n  "name": "小店", "note": "卖卡片"}'
    assert parse_thought(raw, specs(tmp_path)).args == {"op": "start", "name": "小店", "note": "卖卡片"}


def test_recall_drop_wait_sleep(tmp_path):
    s = specs(tmp_path)
    t = parse_thought("那次到底怎么回事？\n→ 想起：第一次解出研究题", s)
    assert (t.act, t.cue) == ("recall", "第一次解出研究题")
    t = parse_thought("算了。\n→ 放下：奶茶店的广告语", s)
    assert (t.act, t.cue) == ("drop", "奶茶店的广告语")
    assert (parse_thought("→ 歇：等 20 分钟", s).act, parse_thought("→ 歇：等 20 分钟", s).minutes) == ("wait", 20.0)
    assert parse_thought("→ 歇：等2小时", s).minutes == 120.0
    assert parse_thought("太困了。\n→ 歇：睡", s).act == "sleep"
    assert parse_thought("→ 歇：睡一觉", s).act == "sleep"


def test_arrow_inside_prose_is_not_an_impulse(tmp_path):
    t = parse_thought("我发现规律是 3 → 7 → 11，每次加四。\n这说明→做事要有耐心。", specs(tmp_path))
    assert t.act is None and not t.fallback and "3 → 7" in t.text


def test_only_first_impulse_counts_and_extra_is_flagged(tmp_path):
    raw = '先看看。\n→ 做：sandbox {"op": "look"}\n→ 歇：睡'
    t = parse_thought(raw, specs(tmp_path))
    assert (t.act, t.tool, t.extra) == ("do", "sandbox", True) and "→" not in t.text


def test_unknown_tool_or_bad_args_falls_back_to_thought(tmp_path):
    s = specs(tmp_path)
    t = parse_thought("我想发邮件。\n→ 做：send_email {\"to\": \"a@b.c\"}", s)
    assert t.act is None and t.fallback and "发邮件" in t.text
    t = parse_thought("→ 做：sandbox 随便写点什么不是参数", s)   # 多个参数的能力，必须写清楚
    assert t.act is None and t.fallback
    assert parse_thought("→ 想起：", s).fallback and parse_thought("→ 歇：飞走", s).fallback
    assert parse_thought('→ 做：sandbox ["op"]', s).fallback


def test_ascii_arrow_and_fullwidth_colon_variants(tmp_path):
    s = specs(tmp_path)
    assert parse_thought('-> 做: sandbox {"op": "look"}', s).tool == "sandbox"
    assert parse_thought('  - → 做：sandbox {"op": "look"}', s).tool == "sandbox"
    assert parse_thought("➜ 歇：睡", s).act == "sleep"
    assert parse_thought("**→ 歇：睡**", s).act == "sleep"


def test_depth_needs_a_reason_and_a_clear_head():
    base = dict(arousal=0.5, survival_gap=0.2, has_message=False, unfamiliar=False, quiet=False)
    assert depth_of(**base) == "normal" and depth_of(**{**base, "quiet": True, "arousal": 0.3}) == "flash"
    for why in ({"has_message": True}, {"arousal": 0.75}, {"survival_gap": 0.8}, {"unfamiliar": True}):
        assert depth_of(**{**base, **why}) == depth_of(**{**base, **why}, clarity=1.0) == "deep"
        assert depth_of(**{**base, **why}, clarity=0.5) == "normal"     # 不够清醒：值得认真想也只能平常想
        assert depth_of(**{**base, **why}, clarity=0.2) == "flash"      # 慌到头：只剩一闪念
    assert depth_of(**base, clarity=0.2) == "flash"
    assert depth_of(**{**base, "has_message": True, "quiet": True}, clarity=0.6) == "deep"


def test_length_follows_clarity_but_never_too_short_to_act():
    cfg = MindConfig()
    assert tokens_for("flash", cfg, 1.0) == 200 and tokens_for("deep", cfg, 1.0) == 1500
    assert tokens_for("normal", cfg, 1.0) == 600 and tokens_for("normal", cfg, 0.5) == 300
    assert tokens_for("flash", cfg, 0.2) == cfg.min_tokens == 120 < tokens_for("flash", cfg, 1.0)
    assert tokens_for("deep", cfg, 0.0) == 120 and tokens_for("deep", cfg, 3.0) == 1500
    assert tokens_for("flash", MindConfig(min_tokens=300), 0.2) == 300      # 最短能写多长可以在配置里调


def test_system_is_first_person_has_hard_rules_and_no_you(tmp_path):
    g = Genome(id="g", instincts=["累的时候先睡，别硬撑"])
    text = prompts.inner_system(
        g, specs(tmp_path), story="我是一个靠写字养活自己的人。",
        values=[Value("不骗人", 0.8)], concerns=[Concern(1, "没做成：研究题", "sandbox:academic", 0.7, "interrupted", 3)],
        today=["上午交了一份广告语，客户付了钱"])
    assert text.startswith(prompts.FRAME) and text.count(prompts.FRAME) == 1
    assert "你" not in text and "前几代" not in text
    for rule in HARD_RULES:
        assert rule in text
    for must in ("→ 做", "→ 想起", "→ 放下", "→ 歇", "sandbox", "diary", "我是一个靠写字养活自己的人", "不骗人",
                 "没做成：研究题", "上午交了一份广告语", "累的时候先睡", "生来就有的直觉"):
        assert must in text, must
    assert "0.8" not in text and "0.7" not in text            # 分量和热度不以数字出现
    blank = prompts.inner_system(Genome(id="g"), [], story="", values=[], concerns=[], today=[])
    assert "你" not in blank and "生来就有的直觉" not in blank and "还没想过" in blank


def test_moment_has_no_menu_and_no_numbers_for_feelings(tmp_path):
    text = prompts.moment(day=3, now_text="12月3日 星期四 14:05", balance=4.62, mood="有点闷", woke="",
                          last_thought="不知道今天能做成什么。", last_result="客户没付钱。客户说：不是我要的。",
                          recalled=["（昨天下午，当时很沮丧）我交了一份广告语"],
                          stage=["困得睁不开眼，想睡", "小市场里的生意活：这类事最近总是落空，心里没底"])
    assert "第 3 天" in text and "$4.62" in text and "有点闷" in text and "你" not in text
    for s in specs(tmp_path):
        assert s.name not in text
    for must in ("不知道今天能做成什么", "客户没付钱", "当时很沮丧", "困得睁不开眼", "总是落空"):
        assert must in text
    bare = prompts.moment(day=1, now_text="12月1日 星期二 09:00", balance=5.0, mood="平静", woke="我睡了一觉，刚醒。",
                          last_thought="", last_result="", recalled=[], stage=[])
    assert "刚醒" in bare and "结果" not in bare and "你" not in bare


def test_other_inner_prompts_are_first_person():
    texts = [prompts.inner_dream("甲", "乙"), prompts.inner_letter("回顾"),
             prompts.inner_review(["一件事"], "我是谁", ["不骗人"], ["头一周"], "饿死"),
             prompts.inner_review([], "", [], [], "被 Kris 结束：试验结束"),
             prompts.consolidate_prompt(2, ["我做了甲"], ["小市场里的生意活"], ["别夸大"], ["不骗人"], "我是谁", True),
             prompts.consolidate_retry_prompt(2, ["我做了甲"])]
    assert all("你" not in t and "JSON" in t for t in texts)
    assert "Kris" in texts[3] and "chapter" in texts[4]
    assert "chapter" not in prompts.consolidate_prompt(2, ["我做了甲"], [], [], [], "", False)


def test_near_miss_impulses(tmp_path):
    s = specs(tmp_path)
    t = parse_thought('看看。\n→ 做 sandbox {"op": "look"}', s)             # 少了冒号：还是认
    assert (t.act, t.tool, t.fallback) == ("do", "sandbox", False)
    assert parse_thought("→ 睡", s).act == "sleep" and parse_thought("→ 想起 第一次解题", s).cue == "第一次解题"
    for raw in ("→ 歇", "想了想。\n→ 然后呢", "→ 去市场看看"):                 # 像是想动，但认不出来：按念头处理，记一笔
        t = parse_thought(raw, s)
        assert t.act is None and t.fallback, raw
    assert not parse_thought("规律是 3 → 7。", s).fallback


def test_a_cut_off_impulse_is_not_acted_on(tmp_path):
    cut = parse_thought("得去看看。\n→ 做：read_web https://example.com/search?q=", specs(tmp_path), truncated=True)
    assert cut.act is None and cut.tool is None and cut.fallback and "得去看看" in cut.text
    for raw in ("先歇会儿。\n→ 歇：等 4", "→ 想起：上次那个", "→ 放下：1", "→ 歇：睡"):
        t = parse_thought(raw, specs(tmp_path), truncated=True)
        assert t.act is None and t.fallback, raw                         # 最后一行可能没写完：不照着做
    whole = parse_thought("→ 做：diary 记一笔\n然后我又想了很多，想到一半", specs(tmp_path), truncated=True)
    assert whole.act == "do" and whole.tool == "diary" and not whole.fallback   # 那一行写完了，后面才断
    assert parse_thought("→ 做：diary 记一笔", specs(tmp_path)).act == "do"      # 没被截断：照常


def test_a_life_ended_by_the_cap_is_told_so_in_its_own_voice():
    text = prompts.inner_review(["一件事"], "我是谁", ["不骗人"], ["头一周"], "实验额度用完（不是它自己造成的）")
    head = text.split("\n")[0]
    assert head.startswith("我的生命将要结束") and "不是我自己造成的" in head
    assert "它" not in head and "钱即将用完" not in head and "实验" not in head     # 第一人称；它的钱并没有用完
