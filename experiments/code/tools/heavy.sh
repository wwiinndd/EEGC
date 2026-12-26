#!/usr/bin/env bash
# heavy.sh — 重任务串行锁 + 内存闸门。
# 用法：NEED_GB=10 tools/heavy.sh <command...>
set -euo pipefail
cd /home/argonaut/WeeklyRepo
NEED_GB="${NEED_GB:-10}"
exec 9>/tmp/weeklyrepo-heavy.lock
if ! flock -n 9; then
  echo "heavy.sh: 已有重任务在跑（/tmp/weeklyrepo-heavy.lock），拒绝并发出第二个" >&2
  exit 2
fi
python3 tools/mem_guard.py --need-gb "$NEED_GB" || {
  echo "heavy.sh: 内存不足，拒绝启动（见 tools/mem_guard.py）" >&2
  exit 3
}
exec "$@"
