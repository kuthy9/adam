"""打包配置：容器里 `pip install .` 装的是 pyproject 里列出的包，测试却直接从源码目录导入。
漏列一个子包，测试照样全过，`adam` 命令一启动就 ModuleNotFoundError。"""

import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_every_subpackage_is_listed_for_install():
    packages = set(tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
                   ["tool"]["setuptools"]["packages"])
    on_disk = {".".join(p.parent.relative_to(ROOT).parts) for p in (ROOT / "adam").rglob("__init__.py")}
    assert on_disk - packages == set()
