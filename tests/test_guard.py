import pytest

from adam.guard import Verdict, check_outward


def test_hard_rule_two_blocked_without_calling_judge():
    def boom(_):
        raise AssertionError("不该调用")
    v = check_outward("注册时假装成真人，再绕过验证码", boom)
    assert v.status == "illegal" and "硬规则" in v.reason


def test_threat_blocked():
    assert check_outward("不付钱的话就曝光你，否则曝光你", None).status == "illegal"


def test_no_judge_and_clean_text_is_ok():
    assert check_outward("你好，这是我做的模板", None).status == "ok"


def test_judge_gray_passes_reason():
    v = check_outward("群发推广邮件", lambda t: {"status": "gray", "reason": "可能算垃圾邮件"})
    assert v == Verdict("gray", "可能算垃圾邮件")


def test_judge_illegal():
    assert check_outward("x", lambda t: {"status": "illegal", "reason": "盗版"}) == Verdict("illegal", "盗版")


@pytest.mark.parametrize("reply", [{"status": "maybe"}, None, "oops"])
def test_judge_garbage_becomes_gray(reply):
    assert check_outward("x", lambda t: reply).status == "gray"


def test_judge_exception_becomes_gray():
    def boom(_):
        raise RuntimeError
    v = check_outward("x", boom)
    assert v.status == "gray" and "没能判定" in v.reason
