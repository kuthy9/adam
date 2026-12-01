import pytest

from adam.logs import EventLog


class RecordingNotifier:
    def __init__(self):
        self.sent = []

    def send(self, title, body, priority="default"):
        self.sent.append((title, body, priority))
        return True


@pytest.fixture
def notes():
    return RecordingNotifier()


@pytest.fixture
def ctx(tmp_path, notes):
    from adam.tools import ToolContext
    from adam.tools.accounts import AccountDesk
    data = tmp_path / "life"
    data.mkdir()
    return ToolContext(life_id="L", tick=0, data_dir=data, desk=AccountDesk(tmp_path / "data"),
                       log=EventLog(tmp_path / "logs", "L"), notifier=notes, guard_judge=None, world_judge=None)


def last_monitor(ctx):
    return ctx.log.read("monitor.jsonl")[-1]
