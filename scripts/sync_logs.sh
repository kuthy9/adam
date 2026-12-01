#!/usr/bin/env bash
# 把 logs/ 和 data/ 的快照提交并推送到 GitHub。放进 NAS 的定时任务里，比如每 6 小时跑一次。
# data/ 本身不进仓库（容器一直在写它）：先用 scripts/snapshot_data.py 拷一份一致的快照到
# snapshots/data/（记忆库用 SQLite 的备份接口拷，锁文件和临时文件不拷），再一起提交。
# 快照失败也照样推日志。不会碰 .env、config.yaml。
set -euo pipefail

cd "$(dirname "$0")/.."

if [ -d data ]; then
  python3 scripts/snapshot_data.py data snapshots/data || echo "警告：data/ 快照失败，这次只推日志。" >&2
fi

paths=(logs)
[ -d snapshots ] && paths+=(snapshots)
git add -A -- "${paths[@]}"
if ! git diff --cached --quiet; then
  git commit -q -m "logs: $(date '+%Y-%m-%d %H:%M')"
fi

# 有还没推上去的提交（包括上次推送失败留下的）才推
if [ -z "$(git rev-list '@{u}..HEAD' 2>/dev/null)" ]; then
  echo "没有新的日志和数据，不用推送。"
  exit 0
fi

# 不用 rebase：容器一直在往日志里写，rebase 遇到没提交的改动会拒绝，还会重写正在被写的文件。
git pull -q --no-rebase --no-edit
git push -q
echo "日志和数据已推送：$(date '+%Y-%m-%d %H:%M')"
