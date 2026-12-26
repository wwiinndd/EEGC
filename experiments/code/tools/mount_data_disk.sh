#!/usr/bin/env bash
# mount_data_disk.sh — 挂载数据盘并刷新稳定 symlink（系统更新后可能丢失挂载）
#
# 用法：
#   tools/mount_data_disk.sh              # 自动找 UUID 并挂载
#   DATA_DISK_UUID=<uuid> tools/mount_data_disk.sh
#
# 数据盘 UUID 默认是 6b49f66b-b500-4572-b5fb-d59b48b4fbf7（sda2，含 data/）。
# 挂载后调用 link_data_disk.sh 建立 /home/argonaut/DataDisk -> <mount>/data。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UUID="${DATA_DISK_UUID:-6b49f66b-b500-4572-b5fb-d59b48b4fbf7}"

if ! command -v lsblk >/dev/null 2>&1; then
  echo "ERROR: 需要 lsblk" >&2
  exit 2
fi

existing="$(findmnt -rn -S "UUID=$UUID" -o TARGET 2>/dev/null | head -n1 || true)"
if [[ -n "$existing" ]]; then
  echo "OK: 已挂载 $existing"
else
  dev="$(lsblk -no PATH,UUID | awk -v u="$UUID" '$2 == u {print $1; exit}')"
  if [[ -z "$dev" ]]; then
    echo "ERROR: 找不到 UUID=$UUID 的分区（盘未接入？）" >&2
    exit 1
  fi
  if ! command -v udisksctl >/dev/null 2>&1; then
    echo "ERROR: 需要 udisksctl 才能以当前用户挂载" >&2
    exit 2
  fi
  echo "== 挂载 $dev（UUID=$UUID）"
  udisksctl mount -b "$dev"
fi

"$ROOT/tools/link_data_disk.sh" /home/argonaut/DataDisk
echo "== 校验 $HOME/DataDisk/Action/BNCI2014_004/X.npy"
test -f /home/argonaut/DataDisk/Action/BNCI2014_004/X.npy
echo "OK: 数据盘可用"
