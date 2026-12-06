# adam：一个由大模型驱动的数字生命回路，和一次“它的情绪到不到得了它的想法”的检验

[English](README.md) · **中文**

*adam* 给一个语言模型（“大脑”）套上一副由确定性代码写成的“身体”：随时间增长的五个需要、基于评价的情感状态、
内容要竞争才上得去的舞台、自传体记忆、睡眠，还有一个钱包——每想一个念头都要花钱。模型没有人设，也没有目标，
它只是把第一人称写成的“此刻”接着想下去。

这个仓库里有：框架本身、**27 条模拟生命的全部日志（61,485 条念头和决定的记录）**、一次检验整个项目基础假设的台架实验
（**3,328 个念头**），以及能从日志把每一个数字、每一张图重算出来的脚本。

> **论文（英文）：** [Told, Not Felt: In an LLM-Driven Artificial-Life Loop, Emotion Reaches Thought Only Through Words](paper/adam.pdf)
> · **通俗版文章：** [中文](docs/blog/told-not-felt.zh.md) · [English](docs/blog/told-not-felt.en.md)

## 发现

框架通过两条路影响大脑。**字**：每一刻开头有一句话说出现在的心情。**机制**：情感会改变舞台上放得下几样东西、
想起哪些事、能想多长、想多深。我们在八条命的拷贝上把这两条路拆开，交叉着测。

![各组里说出这种情绪的念头占多少](figures/zh/bench_says.png)

| 说出这种情绪的念头 | 慌 | 低落 | 高兴 |
|---|---:|---:|---:|
| 平静（对照） | 6% | 0% | 1% |
| 只有机制 | 6% | 1% | 3% |
| 只有字 | 78% | 59% | 43% |
| 字和机制都有 | 83% | 60% | 40% |

每格 160 个念头（8 条命 × 2 个场面 × 10 次取样）。情绪用字写出来，念头里才说到它；不写，就和平静的对照一样少。机制不是没有作用
——只靠机制设成“慌”，有 20% 的念头被掐断（平静时是 2%），它去做的事也会变——但这些变化读不出是情绪。
“低落”这一种，16 个场面里有 14 个，只有机制时给大脑的输入和平静时一字不差。

一件事发生之后，念头里提到情绪的比例在大约五个模拟小时里从 71–79% 落到 4–8%，而且只有那句“心情”还带着它的时候才会被说到；
把字拿掉，同样的内部状态在念头说的话里不留痕迹。

![一件事之后说出情绪的念头占多少](figures/zh/bench_after.png)

在这个框架、这个模型上，情绪是被“告知”的，不是被“感到”的。区间、局限和盲读见[论文](paper/adam.pdf)；
我们学到的所有东西的简短说明见 [docs/FINDINGS.md](docs/FINDINGS.md)。

## 回路

![一个念头的回路](figures/loop.png)

需要、情感、想起什么，都是普通代码算的，不调用模型（只有睡觉时整理一天，会请模型写小结和教训）。模型写一段自由的文字，最多带一行动作；身体认出这行动作，
在沙盒小世界里替它做（小活、研究题、日记、自己的项目、读公开网页）。每一个对外的动作都要过两条硬规则：
不违法；不冒充人类，不绕过任何验证。

## 六批个体，六个版本

![每个需要有多少时候响到能上台](figures/zh/cohort_needs.png)

| 批次 | 框架版本 | 念头 | 模拟天数（中位） | 身体认不出的动作行 | 每天睡几小时（不算小睡） |
|---|---|---:|---:|---:|---:|
| c1 | 0.3.1 | 6,576 | 19.6 | 67.6% | 9.2 |
| c2 | 0.3.2 | 200 | 0.9 | 31.0% | – |
| c3 | 0.3.3 | 22,550 | 21.9 | 16.7% | 8.6 |
| c4 | 0.3.4 | 4,200 | 4.2 | 1.8% | 8.4 |
| c5 | 0.3.5 | 16,561 | 18.6 | 2.3% | 8.7 |
| c6 | 0.3.6 | 10,600 | 7.0 | 1.8% | 4.8 |

每一版修的都是上一批暴露出来的毛病：身体认不出大脑写动作的写法；需要按“做了几件事”记账，结果有的从来不响、
有的一直顶着；把睡觉当成跳过时间；记忆里过期的事实被当成现在的。全部记录的模型费用是 $54.67。

## 复现

```bash
pip install -e ".[dev]" matplotlib
pytest -q                      # 全部测试，用模拟模型，不花钱
python -m analysis             # 从 logs/ 和 snapshots/ 重算所有数字、表格和图
make -C paper                  # 重新编译论文（pdflatex）
```

自己跑一条命（模拟模型不花钱；也可以接任何 OpenAI 或 Anthropic 格式的对话模型）：

```bash
cp config.example.yaml config.yaml          # 把 clock.simulated 改成 true、world.mode 改成 sandbox
adam run --auto-birth genomes/gen1.yaml --max-steps 50
adam cohort new mine --base genomes/gen1.yaml --n 4 && adam cohort run mine --serial --max-steps 50
python scripts/bench.py run --lives mine-a mine-b --name try --quick     # 台架实验，只在停着的命的拷贝上动手
```

完整的操作手册：[docs/MANUAL.zh.md](docs/MANUAL.zh.md)。

## 东西在哪

| 路径 | 内容 |
|---|---|
| `adam/` | 框架（需要、情感、舞台、记忆、睡眠、身体、小世界、守卫） |
| `scripts/bench.py` | 台架实验；只动拷贝，不改框架代码 |
| `logs/lives/` | 每条命的每一个念头：当时的状态、文字、动作、结果、花费 |
| `logs/bench/b1/` | 论文里报告的那次台架实验：样本、盲读用的卷子和答案 |
| `snapshots/data/` | 每条命最后的状态：记忆、日记、项目、钱包 |
| `analysis/` | 重算全部数字和图；结果以 JSON 存在 `analysis/out/` |
| `figures/`、`paper/` | 图（英文一套，数据图另有中文版在 `figures/zh/`）和论文的 LaTeX 源文件 |
| `docs/` | [发现](docs/FINDINGS.md)、[数据说明](docs/DATA.md)、[b1 的盲读记录](docs/b1/)、设计计划、操作手册 |

## 引用

```bibtex
@misc{jiang2026told,
  author = {Jiang, Chunhao},
  title  = {Told, Not Felt: In an {LLM}-Driven Artificial-Life Loop, Emotion Reaches Thought Only Through Words},
  year   = {2026},
  url    = {https://github.com/kuthy9/adam}
}
```

框架借用的那些想法出自哪里，见 [REFERENCES.md](REFERENCES.md)。

## 许可与说明

代码用 [MIT 许可](LICENSE)。日志、快照、图、文档和论文用 [CC BY 4.0](LICENSE-DATA.md)。
日志里个体读过的网页摘录，仍按各自原来的许可。

代码、分析和文档初稿是在作者的指挥下由 AI 编程助手（Anthropic 的 Claude）协助写成的；研究由作者设计和执行，
内容由作者负责。
