#!/usr/bin/env bash
# 把 logs/ 提交并推送到 GitHub。放进 NAS 的定时任务里，比如每 6 小时跑一次。
# 只提交 logs/，不会碰 data/、.env、config.yaml。
set -euo pipefail

cd "$(dirname "$0")/.."

git add logs
if git diff --cached --quiet; then
  echo "没有新日志，不用推送。"
  exit 0
fi

git commit -q -m "logs: $(date '+%Y-%m-%d %H:%M')"
git pull -q --rebase
git push -q
echo "日志已推送：$(date '+%Y-%m-%d %H:%M')"
