# 日志

每条命一个目录：`lives/<个体编号>/`。

| 文件 | 内容 |
| --- | --- |
| `基因.yaml` | 它出生时的基因 |
| `decisions.jsonl` | 每一刻：念头、有没有动（`act`：do / recall / drop / wait / sleep / 空）、用了什么工具和参数、结果、花了多少钱、余额；以及这一刻心头有什么（`stage`，每样东西的来源、强度、上没上台）、有哪些冲动各有多强（`impulses`）、最强的冲动是哪个需要（`strongest_need`）、它做的事回应的是哪个需要（`serves`）、五个缺口（`needs`）、心情（`affect`）、想起了什么（`recalls`）、框架对这类事的预感（`gut`）、有多意外（`surprise`）、评价（`appraisal`，其中 `taste` 是这件事本身有多好受或难受）、情绪怎么改变了这一刻的脑子（`mind`：清醒程度 `clarity`、热度 `heat`、此刻的滋味 `stance` 和强度、把握被染了多少 `tilt`、念头的快慢 `tempo`；前四样是想这个念头之前的状态，`tempo` 和 `affect` 是做完事之后的）、刚做的这类事带不带劲（`engage`：`liking`、有多投入 `absorbed`、`how` 是 absorbed 投入 / grind 磨 / 空）、当时用的大脑（`brain`）、念头是不是写到一半被长度上限截断了（`truncated`，这时最后那行“→”可能没写出来；`tokens_out` 是写了多少） |
| `monologue.jsonl` | 认真想的时候打开思考模式留下的内心独白（大脑的思考过程） |
| `events.jsonl` | 出生、睡眠（`sleep`：小结、认识、带到明天的事、梦；`skipped` 是没整理成的原因：`unavailable` 是大脑当时出不来，这一天留到下一晚一起整理）、小睡、醒来、昏睡过去（`collapse`）、心事开了又了结（`concern_open` / `concern_closed`，了结方式：done 做成、dropped 放下、faded 淡掉）、在乎的东西（`value`）、“我是谁”改了（`story`）、睡前的预测和第二天的对照（`prediction` / `prediction_check`）、人生阶段（`chapter`）、换脑（`brain_swap`；没换成是 `brain_swap_failed`，`why` 里是原因）、消息、危机、作品卖出、钥匙被拒、休眠、死亡 |
| `monitor.jsonl` | 给你看的监控标记：灰色行动、违法被拦、外部注入被过滤、钱快没了还去做不挣钱的事、你的干预 |
| `state.jsonl` | 每 10 个念头一次的状态快照（余额、还能撑几天、心情、长期紧张、有多投入、困意、五个缺口、心事和在乎的东西的数目、记忆量、大脑） |
| `走马灯.md` | 死后才有：它自己的回顾（主观） |
| `尸检.md` | 死后才有：从日志算出的客观记录 |
| `给下一代的信.md` | 死后才有：它写给下一代的话 |
| `下一代基因草稿.yaml` | 死后才有：框架给你的草稿，改好后放进 `genomes/` |
| `预感.json` | 死后才有：它对各类事的预感。想让下一代继承一部分，抄进新基因的 `gut` |

每一行日志都带 `version`（框架版本）和 `prompt_version`（提示词版本）。
