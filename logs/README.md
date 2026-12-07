# 日志

每条命一个目录：`lives/<个体编号>/`。每一行日志都带 `version`（框架版本）和 `prompt_version`（提示词版本）；
“x 起”指这个字段从哪个框架版本开始有。英文的说明见 [`docs/DATA.md`](../docs/DATA.md)。

| 文件 | 内容 |
| --- | --- |
| `基因.yaml` | 出生时的基因 |
| `decisions.jsonl` | 每一刻一行：念头、有没有动、结果、那一刻的内部状态（字段见下） |
| `monologue.jsonl` | 认真想的时候，大脑的思考过程 |
| `events.jsonl` | 事件（种类见下） |
| `monitor.jsonl` | 监控标记：灰色行动、违法被拦、外部注入被过滤、钱快没了还去做不挣钱的事、人的干预 |
| `state.jsonl` | 每 10 个念头一次的状态快照：余额、还能撑几天、心情、长期紧张、困意、五个缺口、心事和在乎的东西的数目、记忆量、大脑 |
| `走马灯.md` | 死后：它自己的回顾 |
| `尸检.md` | 死后：从日志算出的客观记录 |
| `给下一代的信.md` | 死后：它写给下一代的话 |
| `下一代基因草稿.yaml` | 死后：框架给的草稿，改好后放进 `genomes/` |
| `预感.json` | 死后：它对各类事的预感 |

### `decisions.jsonl`

做了什么：

- `thought`：念头的原文（0.3.2 起不带“→”那一行）；`intent`：这一刻做的是哪类事的简称（没动的时候是念头的开头）
- `act`：do / recall / drop / wait / sleep / 空（没有动）；`tool`、`args`、`rest`：做的是什么
- `result`：结果（`observation`、挣了多少、`void` 表示这一下没有发生，0.3.5 起；`tag == "again"` 表示交过的活又交，0.3.6 起）
- 花了多少钱、余额、当时用的大脑（`brain`）

没动成的时候：

- `fallback` 为真、`act` 为空：想动没动成，或者大脑回了一片空白
- `missed`（0.3.2 起）：没动成的原因；动了一下但后面多写的那行没做时也有话，这时 `act` 不空。更早的日志没有这个键，看 `fallback`
- `missed_line`（0.3.2 起）：它写的那一行原文，最多 2000 字
- `truncated`：念头写到长度上限被截断；`tokens_out`：写了多少。“话被掐断”= `truncated` 为真、`act` 为空、`missed` 为空（还没写到“→”），
  或者 `missed` 是“那一行没写完就断了”

那一刻的内部状态：

- `stage`：心头有什么（每样东西的来源、强度、上没上台）
- `impulses`：有哪些冲动、各有多强；`strongest_need`：最强的冲动是哪个需要；`serves`：它做的事回应的是哪个需要
- `needs`：五个缺口；`affect`：心情；`recalls`：想起了什么
- `gut`：框架对这类事的预感；`surprise`：有多意外；`appraisal`：评价（`taste` 是这件事本身有多好受或难受）
- `mind`：清醒程度 `clarity`、热度 `heat`、此刻的滋味 `stance`、把握被染了多少 `tilt`、念头的快慢 `tempo`。
  前四样是想这个念头之前的状态，`tempo` 和 `affect` 是做完事之后的
- `engage`：刚做的这类事带不带劲（`liking`、`absorbed`、`how`：absorbed 投入 / grind 磨 / 空）

### `events.jsonl`

| `kind` | 含义 |
| --- | --- |
| `sleep` | 一觉：小结、认识、带到明天的事、梦。`skipped` 是没整理成的原因：`unavailable` 大脑当时出不来，`recent` 离上一次整理不到半天（0.3.6 起） |
| `nap`、`wake`、`collapse` | 小睡；醒来（睡了几小时；`at` 是它的时钟上几点醒的，0.3.6 起）；撑不住昏睡过去 |
| `sleepless` | 躺下没睡着（0.3.6 起） |
| `concern_open`、`concern_closed` | 心事开了、了结了（done 做成 / dropped 放下 / faded 淡掉） |
| `value`、`story`、`chapter` | 在乎的东西；“我是谁”改了；人生阶段 |
| `prediction`、`prediction_check` | 睡前的预测和第二天的对照 |
| `brain_swap`、`brain_swap_failed` | 换脑；没换成（`why` 是原因） |
| `fallback` | 这一刻想动没动成或者大脑回了一片空白；`raw` 是大脑原文的前 300 个字 |
| `life_cap` | 到了每条命的花费上限，随后是临终和死亡 |
| `life_review_retry` | 临终回顾的正文没写出来，又写了一次（0.3.4 起） |
| `config_ignored` | 配置里的时钟、世界或房租和它出生时定下的不一样：照它自己的来，只记一次 |
| 其他 | 出生、消息、危机、作品卖出、钥匙被拒、休眠、死亡 |

每行的 `time` 是机器的钟；加速的命要看它自己时钟上的钟点。

## 一批个体

`adam cohort run <批次名>` 跑的每个个体，日志在 `lives/<批次名>-a/`、`-b/`……另外有 `cohorts/<批次名>/`：

| 文件 | 内容 |
| --- | --- |
| `汇总.md` | 体检（0.3.4 起）和这一批的对照表。每次 `cohort run` 停下时重写 |
| `summary.json` | 同样的数据（字段见下） |
| `<个体编号>.out` | 那个个体的进程的输出；没跑完的话，最后一行是原因 |
| `run.lock` | 这一批正在跑的记号 |

### `summary.json`

每个个体和整批各有 `checks`：`what` 是哪条线，`ok` 是 true 正常 / false 要看 / null 还看不出，`seen` 是看到的数。每个个体还有：

- 活了几天、死因、念头数、花的真钱；出生时的种子钱和房租（`seed_usd`、`rent_usd_per_day`）；身体的钟点和睡眠规则（`body`）
- 能不能动：`unread`（写了一行“→”，身体没认出来）、`cut_short`（话被掐断，什么都没做）、`missed_run`（最长连着几次没能动）、
  `arrow_run`（连着写了“→”却没动成）、`missed`（想动没动成的总口径）。0.3.2 之前的日志分不出断在“→”那一行里的，算在 `unread` 里
- 念头的长度：`flash_cap`、`flash_floor`（一闪而过的念头实际用过的最长和最短上限）、`flash_n`、`flash_cut`；一闪而过 / 平常 / 深想各占多少
- 需要：`loud`（缺口大到成了冲动的时刻占多少）、`flat`、`pinned`（缺口贴在 0 上、顶在 0.95 以上的时刻）、`late`（最后四分之一个念头里的中位）、
  `novelty_pinned`、`survival_over`
- 情感：`panics`、`relieved`（发慌和松了口气各几次）、`edge`（长期紧张、绷紧、心情卡在边上的时刻）、
  `wound_by`（让它绷紧的量按感觉词分的份额）、`felt_acts`
- 心事和舞台：`hot_share`（最强的那件心事在 0.95 以上的时刻）、`stage_first`（舞台上每种来源排第一的时刻）
- 重复：`stale_share`、`stale_most`（同一个动作、一字不差的结果）、`fail_most`（出现最多的一句失败的话）、`same_list`、`looks`（看市场）、
  `void_share`、`void_n`、`void_most`（没发生的那一下；朝同一个目标去得最多的是哪一件）、`again_n`（交过的活又交）
- 投入：`absorbed_share`、`absorbed_top2`、`absorbed_by`
- 睡眠：`sleep_h_per_day`（整觉）、`nap_h_per_day`、`sleep_cycle_h`、`sleep_cycle_days`、`sleep_need_h`（按完整的睡醒周期算的每天睡几小时、
  这段有几天、这条命的身体每天要睡几小时）、`sleepless_n`、`sleepless_share`
- 其他：`kw_blocked`（申请被关键词拦下的次数）、`review_ok`（走马灯有没有正文）、`account_requests`（递过的账号申请）、最常做什么、
  觉得什么带劲或没劲、个体的特征和世界种子

## 台架实验

`python scripts/bench.py run … --name <名字>` 的结果在 `bench/<名字>/`（见 `docs/MANUAL.zh.md` 的“台架实验”）。这些念头出自命的拷贝，不在任何一条命的日志里。

| 文件 | 内容 |
| --- | --- |
| `盲读.md` | 打乱了代号、没有标签的八组念头（第一部分 6 组，第二部分 2 组）。一组里每个念头截到同样长，“→”那一行换成一句“想去做”，第二部分不印钟点 |
| `盲读-其余.md` | 其余的组，读法一样 |
| `答案.md` | 这一轮怎么设的；每个代号是哪一种、截到多少字、每堆的长度上限；“只有机制”那一堆里输入和平静一字不差的标“安慰剂” |
| `旁证.md` | 从样本里直接数出来的：场面是不是平静、机制改了什么、它去做什么、它自己说没说到这种情绪、一件事之后一段一段的变化、大脑没答上来的 |
| `samples.jsonl` | 每个念头一行（字段见下） |
| `key.json` | 答案，给程序读 |
| `meta.json` | 这一轮的参数、花了多少、每条命是哪个大脑答的（`brains`）、哪些格出了错（`failed`） |
| `judge.jsonl` | 大模型盲分的每一对（跑过 `judge` 才有） |

`samples.jsonl` 的字段：是哪一格（第一部分 `part / life / front / emotion / arm`，第二部分 `event / way / run / seg / step`）、大脑的原话（`raw`）、
身体会把它认成什么（`act / tool / args`）、给大脑的原话（`system / prompt`；第一部分一格只在第一行存一份）、那一刻脑子的状态
（`mood` 是给它看的那一句，`clarity / slots / max_tokens / depth / stage`）。第二部分还有想那个念头时的情感（`valence / arousal / word / felt`）、
事后几小时（`hours_since`）、有几条事后的记忆带着“当时……”（`felt_tags`）、它做的事的结果（`result`）。`reasoning_chars` 是思考过程有多长。

## 数据那一边

`snapshots/data/` 是每条命最后的状态。读网页的书签在 `lives/<个体>/reading.json`（每个网址读到第几个字，0.3.4 起）；
一批里的个体递的账号申请在 `cohorts/<批次名>/accounts/`。
