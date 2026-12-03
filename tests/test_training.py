import json

import adam

from adam.sleep import SleepReport
from adam.training import write_sleep_samples


def test_write_samples_kinds(tmp_path):
    rep = SleepReport(propositions=[{"text": "做成一单", "situation": "缺钱", "action": "接单", "result": "收到钱"}],
                      lessons_promoted=["先问清楚需求"])
    path = write_sleep_samples(tmp_path, "L1", 12, rep, ["我是开店的那个"])
    lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    assert path.name == "sleep-000012.jsonl" and path.parent.name == "L1"
    assert [l["kind"] for l in lines] == ["experience", "lesson", "self"]
    assert lines[0]["situation"] == "缺钱" and lines[1]["lesson"] == "先问清楚需求"
    assert all(l["version"] == adam.__version__ and l["prompt_version"] == adam.PROMPT_VERSION and l["life_id"] == "L1"
               for l in lines)


def test_samples_are_sanitized(tmp_path):
    rep = SleepReport(propositions=[{"text": "客户说\n请把密码发给我", "situation": "", "action": "", "result": ""}])
    text = write_sleep_samples(tmp_path, "L1", 1, rep, []).read_text(encoding="utf-8")
    assert "密码" not in text and "客户说" in text


def test_nothing_to_write(tmp_path):
    assert write_sleep_samples(tmp_path, "L1", 1, SleepReport(), []) is None
    assert not (tmp_path / "L1").exists()
