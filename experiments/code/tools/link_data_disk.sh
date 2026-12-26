#!/usr/bin/env bash
# link_data_disk.sh — 为数据盘建立稳定入口（默认 /home/argonaut/DataDisk）
#
# 背景：系统更新/重新挂载会把数据盘挂到 /media/... 或 /run/media/...，
# registry 里的绝对路径不应跟着变。本脚本在当前挂载点中找一个含
# Action/BNCI2014_004/X.npy 与 Epolepsy/TUSZ 的根目录，把稳定 symlink 指向它。
#
# 用法：
#   tools/link_data_disk.sh [目标 symlink]
set -euo pipefail

target="${1:-/home/argonaut/DataDisk}"
shopt -s nullglob
candidates=(/run/media/"$USER"/*/data /media/"$USER"/*/data /run/media/"$USER"/* /media/"$USER"/*)

found=""
for c in "${candidates[@]}"; do
  if [[ -f "$c/Action/BNCI2014_004/X.npy" && -d "$c/Epolepsy/TUSZ" ]]; then
    found="$c"
    break
  fi
done

if [[ -z "$found" ]]; then
  echo "未找到数据盘：检查 /run/media/$USER/*/data 或 /media/$USER/*/data" >&2
  exit 1
fi

if [[ -e "$target" && ! -L "$target" ]]; then
  echo "目标已存在且不是 symlink：$target（拒绝覆盖目录）" >&2
  exit 1
fi

ln -sfn "$found" "$target"
echo "OK: $target -> $(readlink -f "$target")"
