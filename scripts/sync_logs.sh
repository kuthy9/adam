#!/usr/bin/env bash
# 把 logs/ 和 data/ 的快照提交并推送到 GitHub。放进 NAS 的定时任务里，比如每 6 小时跑一次。
# data/ 本身不进仓库（容器一直在写它）：先用 scripts/snapshot_data.py 拷一份一致的快照到
# snapshots/data/（记忆库用 SQLite 的备份接口拷，锁文件和临时文件不拷），再一起提交。
# 不会碰 .env、config.yaml。
set -euo pipefail

cd "$(dirname "$0")/.."

if [ -d data ]; then
  python3 scripts/snapshot_data.py data snapshots/data
fi

paths=(logs)
[ -d snapshots ] && paths+=(snapshots)
git add -A -- "${paths[@]}"
if git diff --cached --quiet; then
  echo "没有新的日志和数据，不用推送。"
  exit 0
fi

git commit -q -m "logs: $(date '+%Y-%m-%d %H:%M')"
git pull -q --rebase
git push -q
echo "日志和数据已推送：$(date '+%Y-%m-%d %H:%M')"
