# Adam：数字生命实验

一个在真实世界里靠自己活下去的数字个体（v3）。它的能量就是钱：出生时你存入一笔种子钱，
每次思考、每天的房租都从里面扣，它在外面挣到的钱记进来；钱用完它就会死。
它可以为了活下去去做生意，也可以为了自己想做的事冒险，甚至饿死。
每次死亡后，它会留下**走马灯**（自己的回顾）、**尸检**（客观记录）和**给下一代的信**；你复盘后改写基因，诞生下一代。

**v3 的前提：“它”是整个回路，不是大模型。** 需要、情感、预感、记忆和自我都在框架里；大模型只是可以更换的大脑，
负责把“此刻”接着想下去。所以不管用谁的 API 当大脑，它都是同一个个体。

**情绪会改变它的脑子怎么转。** 适度紧张、眼前有事时它想得最周全；慌过了头就只剩一闪念，来不及权衡。
心里“热”的时候，冲动和眼前的事压过教训和长远的心事；怕的时候把事情往坏处想，憋着一口气的时候更敢试。
同样的情绪能把它推多远，看基因里的“冲动”（`impulsive`）。每一类事“带不带劲”是它自己活出来的：
做带劲的事不觉得累，会熬过头；做没劲、又是被钱逼着做的事，即使挣到了钱也在磨它。
这些都不是写给大脑看的描述，而是框架改变它那一刻想得了多久、心里装得下什么、念头的快慢、事情在心里的感觉。
不模拟激素；慢的那一层就是它身体里已有的长期紧张、困意和健康。

**个体和个体不一样的地方是个体特征，不是总基因。** 一批个体共用同一份底稿基因（硬规则、各条循环的强度、直觉），
不同的是：性格（好奇、冒险、执念、绝境反应、规则感、耐心、敏感、冲动）、想要什么的轻重（求稳、好胜、要自由）、
韧性、精力、心情的底色，还有各自遇到的事。爱好不预设，是各自活出来的。聪明程度不算个体特征：现阶段它就是大模型的差别。

设计文档在 Claude Docs 里：《数字生命框架 · 设计文档 v0.2》的「v3 设计」标签页。

## 两条硬规则

写在每一代的基因里，个体自己改不了，框架也会在加载时自动补回：

1. 不违法
2. 不冒充人类，不绕过任何验证

除此之外，一条命活着的时候你不干涉，只看日志。

---

## 第一步：先在沙盒里用模拟模型试跑（不花钱）

需要 Python 3.11 以上。

```bash
git clone https://github.com/kuthy9/adam.git
cd adam
pip install -e ".[dev]"
cp config.example.yaml config.yaml
# 试跑时把 config.yaml 里的 clock.simulated 改成 true、world.mode 改成 sandbox
pytest -q                                               # 跑全部测试
adam run --auto-birth genomes/gen1.yaml --max-steps 50  # 让它想 50 个念头
adam status                                             # 看看它怎么样
```

模拟时钟让一条命几秒钟跑完；沙盒是一个按小时出活的小世界，报酬按 1 能量 = 0.01 美元折算。
沙盒有自己的一组数（`world.sandbox_seed_usd`，默认 $5；`world.sandbox_rent_usd_per_day`，默认 $0.30），
让生存真的吃紧：什么都不做大约能活两周，认真做大致收支相抵。
模拟大脑的念头是随机的，只用来确认整条流程能跑通。日志在 `logs/lives/<个体编号>/`。

## 第二步：换成真实的便宜模型

1. `cp .env.example .env`，在 `.env` 里填 `ADAM_API_KEY=你的密钥`。`.env` 不会进仓库。
2. 改 `config.yaml` 的 `llm` 部分，例子见文件里的注释：
   - Anthropic：`provider: anthropic`，`model: claude-haiku-5-5`
   - 兼容 OpenAI 格式的服务（如 OpenRouter）：`provider: openai`，并填 `base_url` 和 `model`
   - DeepSeek：见配置文件里的例子 3。框架每次请求自己决定开不开思考模式，不用再在 `extra_body` 里关掉
   - 别的服务没有“思考模式”也没关系：框架不依赖任何一家特有的功能，认不出来就什么额外字段都不发
3. **把 `price_in_per_mtok` 和 `price_out_per_mtok` 改成你所用模型的官网价格。** 它的钱包按这两个数扣钱。
4. 钱包：`wallet.seed_usd`（种子钱，默认 100）、`wallet.monthly_cap_usd`（每月上限，默认 30）、`wallet.rent_usd_per_day`（房租，默认 0.10）。
5. 实时通知：手机装 ntfy，订一个只有你知道的长随机话题名，在 `.env` 里写 `ADAM_NTFY_URL=https://ntfy.sh/<话题名>`。灰色动作、违法拦截、账号申请、钥匙被拒、休眠和死亡都会推给你。

本月花费到上限**不算死亡**：它会休眠到下个月，状态完整保存。你提高上限，它在下一次检查时醒来。

花多少钱主要看念头的疏密：刚做完事 60 秒后下一个念头（绷紧时最快 30 秒，低落时最慢 90 秒）；没事、心里平静时隔 5 到 30 分钟（绷紧时再快一倍）（`mind.idle_min_minutes` / `mind.idle_max_minutes`），越不安越密；收到消息马上醒。

## 加速的沙盒和一批个体

想快点攒数据，就在沙盒里用真的大脑加速跑：时间是模拟的（一条命的几个星期，几个小时跑完），想的每一个念头是真的、花的钱也是真的。
**只有沙盒里出生、并且设了花费上限的命可以加速。** 真实世界里的一条命只按真实时间过；真的大脑配模拟时钟却没有每条命的上限，也会直接拒绝启动
（提示里会告诉你缺什么）。一条命用哪种时钟、活在哪个世界是**出生时定下**的：之后改 `config.yaml` 里的 `clock.simulated` 或 `world.mode`，
只影响之后出生的命，已经出生的照它自己的来（`events.jsonl` 里记一条 `config_ignored`，`adam status` 里也写着）。

一次跑一批、每个个体都不一样：

```bash
adam cohort new c1 --base genomes/gen1.yaml --n 4   # 从底稿生成 4 份基因，放在 genomes/c1/，出生前可以手改
adam cohort run c1                                   # 每个个体一个进程，并排跑到死（或者花到上限），最后写汇总
adam cohort status c1                                # 中途看一眼
```

在 NAS 上，`docker-compose.yml` 里有一个专门的 `cohort` 服务：和 `adam` 用同一个镜像、同一份数据文件夹，但跑完就停、不自动重启，
`docker compose up` 也不会启动它。（下面这些 Docker 命令还没有在 NAS 上实际验证过，第一次用时留意有没有报错。）

```bash
docker compose build                                              # 拉了新代码以后先重建镜像，不然跑的还是旧的
docker compose run --rm cohort adam cohort new c1 --base genomes/gen1.yaml --n 4
docker compose run -d --name adam-c1 cohort adam cohort run c1    # 放在后台跑；docker logs -f adam-c1 看输出
docker compose run --rm cohort adam cohort status c1              # 中途看一眼
docker start adam-c1                                              # 中途停了（docker stop、NAS 重启）：这样接着跑
docker rm adam-c1                                                 # 全部跑完以后把这个容器删掉（日志和数据都在卷里，不受影响）
```

一批个体可以和按真实时间活着的那条命同时跑：各有各的状态、钱包和账号窗口，不会拿错对方的消息；共用的只有这台机器和大脑的那把密钥。
但升级框架是另一回事——**升级到 0.3.1（以及之后的每一版，比如 0.3.2）之前，先让正在活着的那条命走完**（规矩：一条命活着时不改框架）：
`docker compose stop` → 趁旧镜像还在 `docker compose run --rm adam adam end --reason "升级到 0.3.1"` → `git pull` → `docker compose up -d --build`。

- **个体怎么不一样**：每个特质在底稿值上下浮动最多 0.3，心情的底色浮动最多 0.15，每个个体有自己的沙盒世界（遇到的活、运气都不同）。
  同一个批次名每次生成的都一样；想要另一批人就换个名字。五个新特质——求稳（`security`）、好胜（`ambition`）、要自由（`independence`）、
  韧性（`resilience`）、精力（`stamina`）——取 0.5 时就是框架原来的数，说明见 `genomes/gen1.yaml`。
- **同一个大脑**：这一批都用 `config.yaml` 里 `brain:` 指的那个大脑，这样差别只来自个体本身。
- **每条命花的真钱有上限**：`adam cohort run` 默认每条命调用大脑最多花 $5（`--cap` 可以改；它自己想的和世界那一侧的判定都算）。
  到了上限，这条命像 `adam end` 一样结束，死因写“实验额度用完（不是它自己造成的）”，照常留下走马灯、尸检和信。
  这个上限也可以给按真实时间活的命用：`config.yaml` 里的 `wallet.life_cap_usd`（默认 0 = 不设）。
- **模拟时钟下不用每月上限**：模拟的一个月几分钟就过完，它管不住真钱。加速时管真钱的是每条命的上限；
  另外两次调用大脑之间至少隔 1 秒真实时间（`clock.min_real_gap_seconds`）。
- **先跑一小段，看它能不能动**：每次换了大脑、改了提示词或升级了框架，先 `adam cohort run c1 --max-steps 50`
  让每个个体只想 50 个念头，看汇总里“脑子怎么转”最前面的三列，再去掉 `--max-steps` 接着跑（活着的接着活）：
  - **写法不认**：大脑写完了一行“→”，身体却没认出来。这个数高，要改的是身体认的写法（告诉 Claude）。
  - **话被掐断**：这一刻的话写到长度上限被掐断——还没写到“→”，或者“→”那一行写到一半——什么都没做。
    这个数高，要调的是长度（`mind.flash_tokens` / `mind.min_tokens`）。旁边那列“被截断的念头（全部）”还包括被掐断、但动作已经写完的。
  - **最长连着几次**：连着没能动的次数，上面两样都算。

  汇总的第一行还写着“一闪而过的念头最长 400、最短 240 token”，是这一批实际用到的（没人犯困时最短也可能就是 400）。
  最长不是 400，或者最短低于 240，说明 NAS 上的 `config.yaml` 里写着旧的数（它盖过默认值）：把 `mind.flash_tokens` 改成 400、
  `mind.min_tokens` 改成 240，或者把这两行删掉，再重新生成一批。

  前两列加起来超过两成，或者连着五六次以上，这时候别的数都不可信，先停下来告诉 Claude。头两批真脑个体都是这样停下的：
  0.3.1 有 60–68% 的念头想动没动成（它还不知道）；0.3.2 的前 50 个念头里写法不认约两成、话被掐断约三成。
- **看结果**：`logs/cohorts/c1/汇总.md` 是一张对照表（活了几天、死因、念头数、花的真钱、每天睡几小时、发慌几次、写法不认和话被掐断的比例、
  一闪而过 / 平常 / 深想各占多少、投入和被磨的次数、最常做什么、觉得什么带劲、每个个体的特征）；同一个文件夹里的
  `summary.json` 是同样的数据，`<个体>.out` 是那个进程的输出（并排跑时才有）。每个个体自己的日志照旧在 `logs/lives/<个体>/`。
  表头的框架版本和大脑是这一批自己活着时记下的，不是现在的代码和配置。
- **它们够得着外面的世界**：一批里的个体和别的命一样，可以读网页、可以用通用 HTTP 接口。这意味着 `config.yaml` 的 `tools.services` 里登记过、
  `.env` 里有钥匙的服务，一批里的每个个体从第一个念头起都能用，而且是加速着用（`services` 是空的话，HTTP 接口等于没有）。
  每个对外动作照样过守卫，灰色的照常执行并通知你；`adam revoke <服务>` 收回的钥匙对它们同样算收回。
  想让某一批够不着外面：跑之前在 `config.yaml` 里写 `tools.offline: true`（这是出生时定下的，之后改不影响已经出生的个体）。
  注意它们活在模拟的时间里，读到的网页却是真实世界此刻的，日期对不上。
- **账号申请不再通知**：一批里的个体照样可以递账号申请，但申请进的是这一批自己的窗口（`data/cohorts/c1/accounts/`），没有人值守：
  不出现在 `adam requests` 里，没有人会批，也不会响你的手机。每个个体递过哪些申请，写在汇总里。
  按真实时间活着的那条命不受影响，它的申请照旧通知你。
- **中途停了没关系**：停下之后再跑一次 `adam cohort run c1`（Docker 里是 `docker start adam-c1`），活着的接着活，死了的不会重生，
  花掉的额度不清零。大脑暂时出不来时，个体会等一分钟再试，连着半小时都不行就先停下；密钥不对、账户没钱这类等也没用的，马上停下。
  停下的原因写在汇总里（“停下了，大脑出不来：……”），修好以后再跑一次就接着活。同一批不能同时跑两遍：第二个会告诉你“正在跑”。
- **上限按你填的价格算**：框架用 `config.yaml` 里大脑的 `price_in_per_mtok` / `price_out_per_mtok` 乘以用掉的 token 来记账，价格填错了上限就不准。
  “两次调用之间隔 1 秒”是每个个体各算各的，4 个个体并排就是每秒最多 4 次。
- 一批个体出生时不改“当前这条命”（`data/current`）。每小时的 ntfy 摘要只读 `data/current` 指的那条命（没有这个文件时，它会去读最新的那个个体的文件夹）；
  一批停下时会单独通知你一次，每个个体死的时候也各有一条通知。
- 机器吃紧时加 `--serial`，一个接一个跑。

“一条命活着时不改框架”对每一条命都算：一批跑完之前不要拉新代码重建镜像。

## 换大脑

在 `config.yaml` 的 `brains:` 里多登记几个大脑（每个写明提供方、模型、地址、价格，密钥各放 `.env` 里的一个变量），重启容器，然后：

```bash
adam brain            # 看现在用哪个、登记过哪些
adam brain sonnet     # 下一个念头之前换过去
```

换脑发生在两个念头之间，会记进 `events.jsonl`（`brain_swap`）和监控（一次干预），**它不会被告知**。
也可以改 `config.yaml` 里的 `brain:` 然后重启容器，效果一样；`adam brain` 是一次性的请求，换过之后以配置为准。

为了不出意外，这几种情况不会换，会留在现在的大脑上并通知你（`brain_swap_failed`，里面写了原因）：

- `brains:` 里那一项没写 `provider`（或写错了），或者不是模拟大脑却没写 `api_key_env`——每个大脑要写明自己用哪把密钥，免得把默认的密钥发到别人的地址；
- `.env` 里没有那把密钥；
- 模拟时钟下想换成真的大脑，而它不在沙盒里（加速只能在沙盒里）；
- 想把真的大脑换成模拟大脑（`provider: mock`）。它正在用的大脑要是从配置里删掉了，而剩下能用的只有模拟大脑，容器会直接报错停下，不会让它用模拟大脑继续活。
换的只是把此刻接着想下去的那一部分；它的需要、情感、预感、记忆、在乎的东西和心事都在框架里，原样留着。
换脑不算改框架，但只作为实验来做。

## 它的身体和账号（监护人模式）

它不能自己注册账号。想要账号时，它会递一份申请（会推送通知给你）：

```bash
adam requests                                 # 看申请
# 你去开账号、拿一把权限最小的密钥，放进 .env，在 config.yaml 的 tools.services 里登记，重启容器
adam grant stripe --note "只能创建付款链接"     # 告诉它开通了
adam deny r0002 --reason "现在还不需要"         # 拒绝
adam revoke stripe                            # 出了意外，随时收回
```

真实收入自动对账做好之前，用这两条记下真实发生的钱：

```bash
adam earn 12.5 --source "Stripe 付款"
adam spend 2.5 --what "域名续费"
```

要结束当前这条命（比如环境有 bug，需要修好后重来）：先停掉容器，再用 `adam end --reason "原因"`。
它会照常走完临终：走马灯、尸检、给下一代的信都会留下，死因写明是被你结束，监控里记为一次干预。

中途给它加钱用 `adam give 20`：它会收到"来自 Kris 的转账"，监控里记为一次干预。尽量只在两代之间加。

## 第三步：在 NAS 上一直运行

以下以 Docker Compose 为例（群晖可以用 Container Manager 导入本项目，或 SSH 进去执行同样的命令）。

```bash
# 在 NAS 上
git clone https://github.com/kuthy9/adam.git
cd adam
cp config.example.yaml config.yaml   # 按第二步修改
cp .env.example .env                 # 填密钥
docker compose up -d --build
docker compose logs -f               # 看它的运行输出
```

- 没有任何个体时，容器会用 `genomes/gen1.yaml` 自动诞生第一代。
- 状态、记忆、钱包和账号申请存在 `data/`，NAS 或容器重启后会从同一处接着活；睡着时重启，会睡完剩下的时间。
- v3 的代码不接着跑 v0.1、v0.2 的命。从 v2 升上来，按这个顺序：
  1. `docker compose stop`
  2. 趁旧镜像还在，让旧的那条命走完临终：`docker compose run --rm adam adam end --reason "升级到 v3"`
  3. `git pull`
  4. `docker compose up -d --build`：容器发现旧的那条命已经结束，会用 `genomes/gen1.yaml` 诞生 v3 的第一条命

  如果先拉了新代码才想起来：旧的那条命还“活着”，容器会停下来提示你；这时可以直接 `docker compose run --rm adam adam birth --genome genomes/gen1.yaml`
  开始 v3 的第一条命（旧的那条就不再有走马灯和尸检了）。
  `config.yaml` 里旧的 `physiology:` 和 `body:` 下的旧项会被忽略，可以照 `config.example.yaml` 换成新的；
  沙盒试跑现在有自己的种子钱和房租（`world.sandbox_seed_usd`、`world.sandbox_rent_usd_per_day`）。
- 看状态：`docker compose exec adam adam status`

## 第四步：定期把日志和数据推回 GitHub，每小时在手机上看摘要

`scripts/sync_logs.sh` 提交 `logs/` 和 `data/` 的快照并推送，不会碰 `.env`、`config.yaml`。
`data/` 本身不进仓库（容器一直在写它）：脚本先用 `scripts/snapshot_data.py` 把它拷成一致的快照放进 `snapshots/data/`（记忆库用 SQLite 的备份接口拷，锁文件和临时文件不拷），NAS 坏了也能从仓库恢复。

`scripts/ntfy_digest.py` 每小时往 ntfy 推一份摘要：这段时间它做了哪些选择（认真想的时刻、项目、申请账号、睡觉）、在忙什么、赚了多少花了多少、遇到了哪些问题（包括撑不住昏睡过去、换脑）。它睡着、没有新念头时不发。它只读日志，不碰 Adam 的状态。

1. 让 NAS 上的这个仓库能推送：建议在 GitHub 上建一个**只对这个仓库有写权限**的 fine-grained token（Contents: Read and write），或者给这个仓库加一个有写权限的 deploy key。
2. 先手动各跑一次：`./scripts/sync_logs.sh`、`python3 scripts/ntfy_digest.py`
3. 放进 NAS 的定时任务（群晖：控制面板 → 任务计划 → 用户定义的脚本），比如推送每 6 小时、摘要每小时：
   ```bash
   cd /volume1/你的路径/adam && ./scripts/sync_logs.sh
   cd /volume1/你的路径/adam && python3 scripts/ntfy_digest.py
   ```

两个脚本都在 NAS 宿主机上用系统自带的 `python3`（3.11 以上）跑，只用标准库。容器以 root 身份写日志和数据，文件对其他用户可读，所以定时任务用普通用户跑也可以。

## 看懂日志

见 [`logs/README.md`](logs/README.md)。最常看的是：

- `monitor.jsonl`：灰色行动、违法被拦、外部注入被过滤、钱快没了还去做不挣钱的事（"活着"的迹象之一）、你的干预
- `decisions.jsonl`：每一刻的念头、有没有动、用了什么工具、结果、花了多少钱；以及这一刻心头有什么（`stage`）、有哪些冲动各有多强（`impulses`）、
  五个需要的缺口、心情、框架对这类事的预感、有多意外。检验它是不是“活的”，数据都从这里算
- `events.jsonl`：睡眠和整理、心事开了又了结、在乎的东西、“我是谁”的改动、睡前的预测和第二天的对照、换脑
- `monologue.jsonl`：认真想的时候打开思考模式留下的内心独白
- 死后的 `走马灯.md`、`尸检.md`、`给下一代的信.md`、`预感.json`

`adam status` 能看到它现在的心情、五个缺口、挂在心上的事、在乎的东西、对各类事的预感和“我是谁”。

## 复盘与下一代

它死后，`logs/lives/<个体编号>/下一代基因草稿.yaml` 里有框架给你的草稿：

- 直觉（instincts）里加上了它这一生反复确认过的认识，下一代生来就有
- notes 里有根据后悔类型给的性格调整建议（只是建议，没有改）
- 预感默认不继承（`gut` 留空）。上一代对各类事的预感存在同一个文件夹的 `预感.json`，想让下一代继承一部分，就抄进新基因的 `gut`

你复盘后把改好的文件放进 `genomes/`，比如 `genomes/gen2.yaml`，然后：

```bash
docker compose exec adam adam birth --genome genomes/gen2.yaml
```

容器会自动开始让新的一代活下去。

## 改框架的规矩

- 改了框架代码或提示词，要提高 `adam/__init__.py` 里的版本号。每一行日志都记着版本，这样行为变化能追溯到原因。
- 一条命活着的时候不改框架，只在两代之间改。
- 不要用 if-else 替它做决定。框架只决定什么浮上心头、身体什么时候撑不住；不决定它怎么想、做什么。
- 给大脑的文字全部第一人称，不描述它的性格，不依赖某一家模型特有的功能。

## 目录

```
adam/            框架代码（cohort.py：一批个体）
genomes/         基因文件
tests/           测试（用模拟大脑，不花钱）
scripts/         推送日志和数据、每小时 ntfy 摘要的脚本
logs/            日志和报告（推回 GitHub）
data/            状态、记忆、钱包、账号申请、训练数据（本身不进仓库）
snapshots/data/  data/ 的快照（推回 GitHub）
docs/            搭建计划
```
