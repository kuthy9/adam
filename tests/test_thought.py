import re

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
    assert tokens_for("flash", cfg, 1.0) == 400 and tokens_for("deep", cfg, 1.0) == 1500   # 一闪而过：c2 之后从 200 加到 400
    assert tokens_for("normal", cfg, 1.0) == 600 and tokens_for("normal", cfg, 0.5) == 300
    assert tokens_for("flash", cfg, 0.2) == cfg.min_tokens == 240 < tokens_for("flash", cfg, 1.0)
    assert tokens_for("deep", cfg, 0.0) == 240 and tokens_for("deep", cfg, 3.0) == 1500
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


# --- 身体要认得它实际的写法（样例取自第一批真脑个体 c1 的日志）；认不出时说得出为什么 ---

def test_capability_name_right_after_the_arrow(tmp_path):
    s = specs(tmp_path)
    t = parse_thought('先看一眼。\n\n→ sandbox {"op":"look"}', s)
    assert (t.act, t.tool, t.args, t.fallback, t.missed) == ("do", "sandbox", {"op": "look"}, False, "")
    assert t.text == "先看一眼。"
    assert parse_thought('→ sandbox：{"op": "do", "id": "hold-125", "content": "节日问候卡"}', s).args["id"] == "hold-125"
    assert parse_thought('→ read_web：{"url":"https://en.wikipedia.org/wiki/Cloud_storage"}', s).tool == "read_web"
    t = parse_thought("→ diary：把线和模对完了。", s)                       # 只有一个参数的能力，冒号后面可以直接写内容
    assert (t.act, t.tool, t.args) == ("do", "diary", {"text": "把线和模对完了。"})
    t = parse_thought('→ project {"op":"note","name":"蜂巢笔记",\n"note":"第一则"}', s)   # JSON 写到了下一行
    assert t.tool == "project" and t.args["note"] == "第一则" and t.text == ""
    assert parse_thought('**→ sandbox {"op":"look"}**', s).tool == "sandbox"
    assert parse_thought('→ 做：sandbox：{"op":"look"}', s).tool == "sandbox"               # 写了“做：”的照旧，能力名后带冒号也认
    assert parse_thought("→ 做：diary 今天很安静。", s).args == {"text": "今天很安静。"}     # 原来就认的写法不变


def test_rest_with_just_a_length(tmp_path):
    s = specs(tmp_path)
    t = parse_thought("歇一会儿。\n\n→ 歇：10 分钟", s)
    assert (t.act, t.minutes, t.missed) == ("wait", 10.0, "")
    assert parse_thought("→ 歇：2小时", s).minutes == 120.0 and parse_thought("→ 歇 等 5 分钟", s).minutes == 5.0
    assert parse_thought("→ 歇：等 20", s).minutes == 20.0                    # 原来就认：写了“等”，没写单位按分钟
    for raw in ("→ 歇：3", '→ 歇 {"等": 30}', "→ 歇"):                          # 没写清楚：不猜
        t = parse_thought(raw, s)
        assert t.act is None and t.fallback and "多久" in t.missed, raw


def test_what_it_cannot_read_is_not_done_and_says_why(tmp_path):
    s = specs(tmp_path)
    cases = [("→ sandbox：op=look", "认得的样子"), ("→ sandbox 看看", "认得的样子"),
             ("→ 做：sandbox do id: hold-125 content: 节日问候卡，温润得体", "认得的样子"),
             ("→ 去小市场看看：look", "认得的样子"), ("→ look（看看市场现在有什么活）", "认得的样子"),
             ("→ diary 那边我还没写", "认得的样子"),                          # 省了“做：”又没有冒号：可能只是一句话，不做
             ('→ 做：send_email {"to": "a@b.c"}', "send_email"), ("→ 想起：", "想起什么"), ("→ 放下", "放下哪"),
             ('→ sandbox {"op": "do", "id": "create", "content": "《给一台', "认得的样子")]
    for raw, why in cases:
        t = parse_thought("我想动一下。\n\n" + raw + "\n\n（等结果回来。）", s)
        assert t.act is None and t.tool is None and t.fallback and why in t.missed, raw
        assert t.line == raw and "→" not in t.text and t.text.startswith("我想动一下。") and "等结果回来" in t.text, raw
    bare = parse_thought("→ sandbox 看看", s)
    assert bare.text == "" and bare.line == "→ sandbox 看看"
    cut = parse_thought('写完了，交。\n→ sandbox {"op": "do", "id": "hold-208", "content": "别在跑步机上', s, truncated=True)
    assert cut.act is None and cut.fallback and "断了" in cut.missed and cut.text == "写完了，交。"
    for fine in ("今天有点闷。", '→ 做：sandbox {"op": "look"}', "→ 歇：睡", "规律是 3 → 7。"):
        t = parse_thought(fine, s)
        assert t.missed == "" and t.line == "" and not t.fallback, fine
    empty = parse_thought("   ", s)
    assert empty.fallback and empty.missed == ""                              # 一片空白：不是想动没动成


def test_a_capability_name_with_prose_is_not_executed(tmp_path):
    s = specs(tmp_path)
    t = parse_thought("→ sandbox 那边我还没看，先想想。", s)                  # 多个参数的能力，后面不是参数：不做
    assert t.act is None and t.fallback and t.missed
    t = parse_thought("我发现规律是 3 → 7 → 11。\n这说明 → sandbox 才是关键。", s)   # 不在行首：只是话
    assert t.act is None and not t.fallback and t.missed == ""
    assert parse_thought("→ Sandbox look", s).act is None                     # 能力名要一字不差


def test_only_the_first_arrow_line_counts_and_the_rest_is_reported(tmp_path):
    s = specs(tmp_path)
    t = parse_thought('交掉。\n→ sandbox {"op":"look"}\n→ diary：今天交了一单。', s)     # 第一行认得出：做它，后面那行没做
    assert (t.act, t.tool, t.extra, t.fallback) == ("do", "sandbox", True, False)
    assert "只动一下" in t.missed and t.line == "→ diary：今天交了一单。" and t.text == "交掉。"
    t = parse_thought("困了。\n→ sandbox 看看\n→ 歇：睡", s)                                # 第一行认不出：这一刻没动成，后面的也不做
    assert t.act is None and t.fallback and t.line == "→ sandbox 看看" and t.text == "困了。"


def test_the_moment_says_when_a_move_did_not_happen():
    base = dict(day=3, now_text="12月6日 星期日 10:00", balance=4.2, mood="平静", woke="", last_result="",
                recalled=[], stage=["想去看看市场。"])
    quiet = prompts.moment(last_thought="先看看市场。", **base)
    assert "没动成" not in quiet and "没有做" not in quiet
    missed = prompts.moment(last_thought="先看看市场。", missed="我刚才想动，但没动成——X，什么都没发生。我写的是：→ sandbox 看看",
                            **base)
    assert missed.index("刚才我在想：先看看市场。") < missed.index("我刚才想动，但没动成") < missed.index("此刻心里")
    only = prompts.moment(last_thought="", missed="我刚才想动，但没动成——X，什么都没发生。我写的是：→ sandbox 看看", **base)
    assert "刚才我在想" not in only and "没动成" in only
    t = parse_thought("→ sandbox 看看", [])
    said = prompts.missed_text(t)
    assert said.startswith("我刚才想动，但没动成——") and "什么都没发生" in said and said.endswith("我写的是：→ sandbox 看看")
    assert "你" not in said and "应该" not in said and "请" not in said          # 第一人称，只说发生了什么，不教它怎么做
    assert prompts.missed_text(parse_thought("嗯。", [])) == ""


# --- 独立审查之后补的：身体不猜 ---

def test_the_body_does_not_guess_around_a_json_object(tmp_path):
    """行里某处出现一个 {…} 不等于写清楚了参数：半句话的写法、反悔的话、没写参数，都不照着做。"""
    s = specs(tmp_path)
    not_done = [
        '→ sandbox op=do id=hold-94 content={"name": "拾光柜"}',           # 花括号前面有半句话
        '→ sandbox do 吧 {"id":"research-7","content":"探测 0"}',            # op 词和花括号之间还夹着话
        '→ 做：sandbox 去 do {"id":"research-7","content":"探测 0"}',
        '→ sandbox 那边我还没看，上次写的是 {"op":"look"}，先想想。',
        '→ read_web {"url":"https://example.com"} 不对——这是往外发东西的地址，不是查账。',   # 花括号后面跟着反悔的话
        "→ sandbox", "→ diary", "→ 做：request_account", "→ 做：sandbox",   # 只有能力名，没写要用它做什么
    ]
    for raw in not_done:
        t = parse_thought(raw, s)
        assert t.act is None and t.tool is None and t.fallback and t.missed and t.line == raw, raw
    assert "做什么" in parse_thought("→ sandbox", s).missed
    assert parse_thought('→ sandbox\n{"op": "look"}', s).act is None           # 参数另起一行：不拼
    for raw in ('→ sandbox {"op":"look"}', '→ sandbox {"op":"look"}。', '**→ sandbox {"op":"look"}**',
                '→ sandbox：{"op":"look"}；', '→ 做：sandbox {"op": "look"}', '→ sandbox {"op":"look"}）'):
        assert parse_thought(raw, s).args == {"op": "look"}, raw
    t = parse_thought('交。\n→ sandbox {"op":"do","id":"hold-1",\n"content":"第一行\\n第二行"}\n（等回音。）', s)
    assert t.act == "do" and t.args["content"] == "第一行\n第二行" and t.text == "交。\n（等回音。）"   # JSON 跨行：拼到对象结束为止
    t = parse_thought('→ sandbox {"op":"do","id":"hold-1",\n"content":"正文"} 不，先别交。', s)
    assert t.act is None and t.fallback                                        # 跨行的对象后面跟着话：一样不做
    cut = parse_thought('交。\n→ sandbox {"op":"do","id":"hold-1",\n"content":"写到一半', s, truncated=True)
    assert cut.act is None and "断了" in cut.missed and cut.text == "交。"      # 跨行的参数没写完就断了：那半截不算“刚才我在想”
    unfinished = parse_thought('→ sandbox {"op":"do","id":"hold-1",\n"content":"写到一半', s)
    assert unfinished.act is None and "认得的样子" in unfinished.missed


def test_an_unknown_capability_is_named_either_way(tmp_path):
    s = specs(tmp_path)
    for raw in ('→ send_email {"to": "a@b.c"}', '→ send_email：给房东写封信', '→ 做：send_email {"to": "a@b.c"}'):
        assert "我没有“send_email”这样东西" in parse_thought(raw, s).missed, raw
    for raw in ("→ look（看看市场现在有什么活）", "→ Sandbox look", "→ 然后呢"):   # 不像是在用一样能力：只说没认出来
        assert "认得的样子" in parse_thought(raw, s).missed, raw


def test_rest_units_are_whole_words(tmp_path):
    s = specs(tmp_path)
    assert parse_thought("→ 歇：5 hold 着", s).act is None                      # h 不是 hold 的开头
    assert parse_thought("→ 歇：2h", s).minutes == 120.0 and parse_thought("→ 歇：30min", s).minutes == 30.0
    assert parse_thought("→ 歇：等 5 minutes", s).minutes == 5.0
    assert parse_thought("→ 歇：2h后再看", s).minutes == 120.0                   # 单位后面紧跟着中文也认
    assert parse_thought("→ 歇：2 hours", s).minutes == 120.0 and parse_thought("→ 歇：1.5 hrs", s).minutes == 90.0
    assert parse_thought("→ 歇：20 mins", s).minutes == 20.0 and parse_thought("→ 歇：45 minutes", s).minutes == 45.0
    assert parse_thought("→ 歇：3 months", s).act is None and parse_thought("→ 歇：2 hands", s).act is None


def test_repeated_and_many_arrow_lines(tmp_path):
    s = specs(tmp_path)
    same = parse_thought('→ sandbox {"op":"look"}\n→ sandbox {"op":"look"}', s)   # 同一行写了两遍：就是做一次，不说“后面那行没做”
    assert same.act == "do" and same.extra and same.missed == "" and same.line == ""
    many = parse_thought('→ sandbox {"op":"look"}\n→ sandbox {"op":"look"}\n→ diary：记一笔。\n→ 歇：睡', s)
    assert many.act == "do" and "只动一下" in many.missed and many.line == "→ diary：记一笔。" and many.more == 1
    said = prompts.missed_text(many)
    assert "后面这一行没有做：→ diary：记一笔。" in said and "还有 1 行" in said
    assert "还有" not in prompts.missed_text(parse_thought('→ sandbox {"op":"look"}\n→ diary：记一笔。', s))


def test_the_echo_is_cut_with_a_mark_and_the_full_line_is_kept(tmp_path):
    long_line = "→ sandbox op=do id=hold-9 content=" + "很长的正文" * 80
    t = parse_thought(long_line, specs(tmp_path))
    assert t.line == long_line                                                  # 留给日志的是它写的全文
    said = prompts.missed_text(t)
    shown = said.split("我写的是：")[1].split("\n")[0]
    assert shown.endswith("……") and len(shown) <= prompts.LINE_MAX + 2 and long_line not in said
    assert not prompts.missed_text(parse_thought("→ sandbox 看看", specs(tmp_path))).endswith("……")


# --- c2（0.3.2，真的大脑）之后：op 写成能力名后面的一个词 ---

def test_the_op_word_after_a_capability_name(tmp_path):
    """c2 的真实写法：op 写成能力名后面的一个词。"""
    s = specs(tmp_path)
    done = {
        '→ project start {"name":"research-1","note":"隐藏规律 f(x)"}': ("project", {"op": "start", "name": "research-1", "note": "隐藏规律 f(x)"}),
        '→ project note {"name":"研究课题 #1","note":"骨架 x²+9x+4"}': ("project", {"op": "note", "name": "研究课题 #1", "note": "骨架 x²+9x+4"}),
        '→ 做：sandbox do {"id": "hold-1", "content": "咖啡菜单描述"}': ("sandbox", {"op": "do", "id": "hold-1", "content": "咖啡菜单描述"}),
        "→ sandbox look": ("sandbox", {"op": "look"}),
        "→ 做：sandbox look": ("sandbox", {"op": "look"}),
        "→ sandbox：look。": ("sandbox", {"op": "look"}),
        '→ project：start {"name":"research-1"}': ("project", {"op": "start", "name": "research-1"}),
        '→ sandbox do {"op":"do","id":"research-1","content":"探测 1"}': ("sandbox", {"op": "do", "id": "research-1", "content": "探测 1"}),
    }
    for raw, (tool, args) in done.items():
        t = parse_thought(raw, s)
        assert (t.act, t.tool, t.args, t.missed) == ("do", tool, args, ""), raw
    not_done = [
        "→ project note 研究课题 #1：骨架 x²+9x+4 在 0..4 上吻合，下一步：探 f(5)。",
        "→ project start 项目名：解开隐藏规律 f(x)；note：已探到 f(1)=14",
        '→ sandbox do id=hold-1 content={"title":"咖啡菜单描述"}',
        "→ 做：sandbox do research-1 探测 1",
        "→ sandbox look（看看市场现在有什么活）",
        '→ sandbox do {"op":"look"}',                       # 前面的词和花括号里的 op 不一样
        '→ sandbox peek {"id":"hold-1"}',                   # 不是它自己列出的 op
        "→ read_web look",                                  # 这样能力没有 op
    ]
    for raw in not_done:
        t = parse_thought(raw, s)
        assert t.act is None and t.fallback and "认得的样子" in t.missed, raw
    assert parse_thought("→ diary：look", s).args == {"text": "look"}      # 没有 op 的能力照旧
    cut = parse_thought('想好了。\n→ 做：sandbox do {"id": "hold-1", "content": "咖啡菜单描述（按具体口感', s, truncated=True)
    assert cut.act is None and "断了" in cut.missed
    wrapped = parse_thought('→ sandbox do {"id":"hold-1",\n"content":"两行"}', s)
    assert wrapped.args == {"op": "do", "id": "hold-1", "content": "两行"}


def test_declared_ops_match_what_the_brain_is_shown(tmp_path):
    seen = 0
    for s in specs(tmp_path):
        assert bool(s.ops) == ("op" in s.args), s.name      # 有 op 这个参数的能力，都得声明它认哪几个取值
        if s.ops:
            seen += 1
            assert set(s.ops) == set(re.findall(r"[A-Za-z_]+", s.args["op"])), s.name   # 给大脑看的取值和身体认的取值是同一份
            assert set(s.bare_ops) <= set(s.ops), s.name
    assert seen == 2          # project 和 sandbox
    by = {s.name: s for s in specs(tmp_path)}
    assert by["sandbox"].bare_ops == ("look",) and by["project"].bare_ops == ()   # 只有“看看”不带别的参数也是一件完整的事


def test_a_missed_move_says_what_the_body_would_read(tmp_path):
    s = specs(tmp_path)
    t = parse_thought("→ project note 研究课题 #1：骨架 x²+9x+4", s)
    assert t.hint == '身体认得的写法是：→ 做：project {"op": "note", "name": "…", "note": "…"}，花括号前后不带别的字。'
    said = prompts.missed_text(t)
    assert said.index("我写的是：→ project note") < said.index("身体认得的写法是")     # 认得的写法放在最后
    assert parse_thought("→ sandbox", s).hint == ('身体认得的写法是：→ 做：sandbox {"op": "look"}　或　'
                                                  '→ 做：sandbox {"op": "do", "id": "…", "content": "…"}，花括号前后不带别的字。')
    assert parse_thought("→ sandbox do", s).hint == ('身体认得的写法是：→ 做：sandbox {"op": "do", "id": "…", "content": "…"}，'
                                                     "花括号前后不带别的字。")              # 看得出它要哪个 op，就只给那一行
    assert parse_thought('→ read_web <url: "https://example.com">', s).hint == '身体认得的写法是：→ 做：read_web {"url": "…"}，花括号前后不带别的字。'
    for raw, kw in (('→ 读_网页 {"url":"https://example.com"}', {}), ("→ 歇：3", {}), ("→ 然后呢", {}),
                    ('→ 做：sandbox {"op":"do', {"truncated": True})):
        t = parse_thought(raw, s, **kw)
        assert t.missed and t.hint == "" and "身体认得的写法是" not in prompts.missed_text(t), raw   # 没有这样东西、歇、断了：原因已经说清楚
    assert parse_thought('→ sandbox {"op":"look"}\n→ diary：记一笔。', s).hint == ""     # 动了，只是多写了一行


def test_an_op_word_is_never_taken_as_free_content(tmp_path):
    """有 op 的能力哪怕只有一个参数：op 词后面跟着话，就是没写成；不把整句当成那个参数的内容。"""
    from adam.tools import ToolSpec
    one = [ToolSpec("lamp", "开灯或者关灯。", {"op": "on / off"}, ops=("on", "off"), bare_ops=("on", "off"))]
    assert parse_thought("→ lamp on", one).args == {"op": "on"}
    assert parse_thought("→ 做：lamp：off。", one).args == {"op": "off"}
    for raw in ("→ 做：lamp on 一会儿再关", "→ lamp：on 然后睡"):
        t = parse_thought(raw, one)
        assert t.act is None and t.hint == '身体认得的写法是：→ 做：lamp {"op": "on"}，花括号前后不带别的字。', raw
    assert parse_thought("→ 做：lamp 亮一点", one).args == {"op": "亮一点"}      # 不是 op 词：照旧是“只有一个参数的能力直接写内容”


def test_op_word_edges_seen_in_real_logs(tmp_path):
    s = specs(tmp_path)
    t = parse_thought('→ sandbox do：{"id": "research-7", "content": "探测 0"}', s)       # c1 里有 9 行这样写
    assert t.args == {"op": "do", "id": "research-7", "content": "探测 0"}
    assert parse_thought('→ sandbox do，{"id": "research-7", "content": "探测 0"}', s).act is None   # 逗号隔开的没见过，不猜
    cut = parse_thought('想好了。\n→ sandbox do {"id":"hold-1",\n"content":"写到一半', s, truncated=True)
    assert cut.act is None and "断了" in cut.missed and cut.hint == ""      # 是话断了，不是写法的事：不讲写法


# --- 处境里的事实 ---

def test_the_situation_says_how_much_the_rent_is():
    """c1 的四个个体从第一天起就把“房租是多少”挂在心上，有两个去递申请问。处境里把数额和怎么扣写出来。"""
    blank = dict(story="", values=[], concerns=[], today=[])
    text = prompts.inner_system(Genome(id="g"), [], rent=0.30, **blank)
    assert "我住的地方要交房租：每天 $0.30，随着时间一点一点从账上扣，睡着也扣。账上的钱用完，我就不存在了。" in text
    assert "每天 $0.10，" in prompts.inner_system(Genome(id="g"), [], rent=0.1, **blank)
    for rent, shown in ((0.005, "$0.005"), (0.125, "$0.125"), (0.01, "$0.01"), (1, "$1.00"), (2.5, "$2.50"), (0.015, "$0.015")):
        assert f"每天 {shown}，" in prompts.inner_system(Genome(id="g"), [], rent=rent, **blank), rent   # 扣多少就写多少，不四舍五入掉
    for none in (None, 0, 0.0):
        t = prompts.inner_system(Genome(id="g"), [], rent=none, **blank)
        assert "我住的地方每天要交房租。账上的钱用完" in t and "$0.00" not in t
    assert "我住的地方每天要交房租。" in prompts.inner_system(Genome(id="g"), [], **blank)        # 不传：原来那句


# --- 独立审查之后（0.3.3）---

def test_an_op_word_alone_is_done_only_when_it_is_a_whole_action(tmp_path):
    """“看看”不带别的参数也是一件事；“去做”“记一笔”离了参数不成一件事：不照着半截去做。"""
    s = specs(tmp_path)
    assert parse_thought("→ sandbox look", s).args == {"op": "look"}
    assert parse_thought('→ sandbox look\n{"随手写的": 1}', s).args == {"op": "look"}
    for raw in ("→ sandbox do", "→ sandbox do：", "→ project done。", "→ project note", "→ 做：project start",
                '→ sandbox do\n{"id":"research-1","content":"探测 1"}', "→ project note\n研究课题 #1：骨架"):
        t = parse_thought(raw, s)
        assert t.act is None and t.fallback and "做什么" in t.missed and t.hint, raw
    cut = parse_thought('想好了。\n→ sandbox do\n{"id": "hold-1", "content": "咖啡', s, truncated=True)
    assert cut.act is None and cut.tool is None
    said = prompts.missed_text(parse_thought("→ sandbox do", s))
    assert "我没写要用它做什么" in said and said.endswith("花括号前后不带别的字。") and '→ 做：sandbox {"op": "do", "id": "…", "content": "…"}' in said


def test_op_word_strictness(tmp_path):
    s = specs(tmp_path)
    for raw in ('→ sandbox do {"id":"research-1","content":"探测 1"} 不对，先别',     # 对象后面跟着反悔的话
                "→ sandbox Look", '→ sandbox Do {"id":"x"}', "→ SANDBOX look",       # 一字不差，大小写也算
                '→ sandbox done {"id":"x"}', "→ sandbox looking", '→ project star {"name":"x"}'):   # 不按开头几个字母认
        t = parse_thought(raw, s)
        assert t.act is None and t.tool is None, raw
    t = parse_thought('交。\n→ sandbox do {"id":"hold-1",\n"content":"两行"}\n（等回音。）', s)
    assert t.act == "do" and t.text == "交。\n（等回音。）"            # 折到下一行的参数不算念头
    t = parse_thought('交。\n→ sandbox do {"op":"look",\n"id":"hold-1"}\n（等回音。）', s)
    assert t.act is None and '"id":"hold-1"}' in t.text              # 没做：那几行还是它写下的话


# --- 0.3.4：能力清单里写出每样能力确切的写法 ---

def test_each_capability_shows_a_line_that_can_be_copied(tmp_path):
    """c3：写法不认 15%，61% 出在 project 上；每次被告知都改对，过后又犯。清单里原来只有一行通用的模板。"""
    from adam.genome import Genome
    s = specs(tmp_path)
    system = prompts.inner_system(Genome(id="g"), s, "", [], [], [])
    for line in ('  写法：→ 做：project {"op": "start", "name": "…", "note": "…"}',
                 '  写法：→ 做：sandbox {"op": "look"}\n  写法：→ 做：sandbox {"op": "do", "id": "…", "content": "…"}',
                 '  写法：→ 做：diary {"text": "…"}', '  写法：→ 做：read_web {"url": "…"}',
                 '  写法：→ 做：request_account {"service": "…", "why": "…", "how": "…"}'):
        assert line in system, line
    shown = [x.removeprefix("  写法：") for x in system.splitlines() if x.startswith("  写法：")]
    assert len(shown) >= len(s)
    for line in shown:                                   # 清单里的每一行，身体自己都认
        t = parse_thought(line, s)
        assert t.act == "do" and not t.missed and not t.fallback, line
    assert "→ 做：<能力> <参数，写成 JSON>" in system      # 通用的那一行还在
    for one in s:                                        # 每样能力的“写法”紧跟在它自己的“参数”后面
        block = system.split(f"- {one.name}：", 1)[1].split("\n- ", 1)[0]
        assert block.index("参数：") < block.index(f"写法：→ 做：{one.name}"), one.name


def test_shapes_for_capabilities_with_optional_or_no_arguments():
    from adam.tools import ToolSpec
    api = ToolSpec("http_api", "接口", {"service": "", "method": "", "path": "", "json": "", "form": ""},
                   shown=("service", "method", "path"))
    assert prompts.shapes(api) == ['→ 做：http_api {"service": "…", "method": "…", "path": "…"}']
    assert prompts.shapes(ToolSpec("gig", "小活", {})) == ["→ 做：gig"]
    assert prompts.usage(ToolSpec("gig", "小活", {})) == "身体认得的写法是：→ 做：gig。"
    lamp = ToolSpec("lamp", "开灯或者关灯。", {"op": "on / off"}, ops=("on", "off"), bare_ops=("on", "off"))
    assert prompts.shapes(lamp) == ['→ 做：lamp {"op": "on"}', '→ 做：lamp {"op": "off"}']
    assert prompts.shapes(lamp, "off") == ['→ 做：lamp {"op": "off"}']
    assert prompts.shapes(lamp, "dim") == prompts.shapes(lamp)          # 不是它声明过的 op：给全部
    proj = ToolSpec("project", "项目", {"op": "start / done", "name": "项目名"}, ops=("start", "done"))
    assert prompts.shapes(proj, "done") == ['→ 做：project {"op": "done", "name": "…"}']


def test_how_much_it_can_write_is_told_in_characters():
    """c5（0.3.5）：被掐断的念头 5–12%，掐断后下一刻又断的 21–41%——它不知道自己这一刻能写多长。
    按日志量出来每个字约 0.67 token；换一个大脑这个数不一样，所以每条命自己量（life），量不出来才用配置里的。"""
    from adam.mind import chars_for
    # 说的数打九折：审查照 c5 的日志重算，不留余量的话，被掐断的念头里 47–62% 断在说的数以内
    assert chars_for(600, 0.67) == 800 and chars_for(400, 0.67) == 530 and chars_for(240, 0.67) == 320
    assert chars_for(600, 1.5) == 360
    assert chars_for(600, 0.0) == 800 and chars_for(3, 0.67) == 10          # 量不出来用 0.67；至少说 10 个字


def test_after_a_cut_off_thought_the_next_one_is_not_fleeting():
    """c5：被掐断的下一刻有 15–33% 给的正是一闪而过的长度。"""
    quiet = dict(arousal=0.3, survival_gap=0.2, has_message=False, unfamiliar=False, quiet=True)
    assert depth_of(**quiet) == "flash" and depth_of(**quiet, after_cut=True) == "normal"
    assert depth_of(**quiet, after_cut=True, clarity=0.3) == "flash"         # 慌到头：照旧只剩一闪念
    busy = {**quiet, "quiet": False}
    assert depth_of(**busy) == depth_of(**busy, after_cut=True) == "normal"


def test_a_cut_off_line_comes_back_with_how_much_room_there_is(tmp_path):
    t = parse_thought('写计划。\n→ sandbox {"op": "do", "id": "job-4-0", "content": "三天复习计划（学生', specs(tmp_path),
                      truncated=True)
    assert t.missed == prompts.MISSED_CUT
    said = prompts.missed_text(t, room=890)
    assert "那一行没写完就断了，什么都没发生。一刻最多写得出大约 890 个字。我写的是：→ sandbox" in said
    assert "890" not in prompts.missed_text(t) and "个字" not in prompts.missed_text(t)
    bad = parse_thought("→ sandbox 看看", specs(tmp_path))                  # 别的没动成：和长度无关，不说
    assert bad.missed and "个字" not in prompts.missed_text(bad, room=890)


def test_a_moment_with_less_room_than_usual_says_so():
    said = prompts.moment(1, "上午", 8.0, "平静", "", "刚才的念头", "", [], ["台上的一件事"], room=350)
    assert "这一刻我写得出的话比平常少：大约 350 个字。" in said
    assert said.index("比平常少") < said.index("此刻心里")
    assert "比平常少" not in prompts.moment(1, "上午", 8.0, "平静", "", "刚才的念头", "", [], ["台上的一件事"])

