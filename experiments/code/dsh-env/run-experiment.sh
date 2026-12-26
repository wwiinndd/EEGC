#!/usr/bin/env bash
# run-experiment.sh — 一条命令跑 ANALAgent 插件版实验。
#
#   ./dsh-env/run-experiment.sh run --spec experiments/EXP-003-plugin-env-smoke/items/spec.yaml
#   ./dsh-env/run-experiment.sh status --run-id <id>
#   ./dsh-env/run-experiment.sh cost
#
# 做三件事：
#   1) 若隔离 DSH_HOME 中还没有 profile，先跑 bootstrap.sh（含插件 link）；
#   2) 若环境未设 DEEPSEEK_API_KEY，从 ~/.dsh/.credentials.yaml 的 refs 只读取出
#      （不复制、不落盘、不打印）；
#   3) 调 @analagent/core 的 CLI。凭据缺失时让 dsh 以 MISSING_CREDENTIAL 显式失败。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 默认始终用仓库内隔离环境；显式想换 home 时用 ANALAGENT_DSH_HOME。
# 刻意不继承 ambient DSH_HOME（当前 agent 会话可能指向 ~/.dsh，会污染全局 profile）。
DSH_HOME="${ANALAGENT_DSH_HOME:-$ROOT/.dsh-home}"
PROFILE="${ANALAGENT_DSH_PROFILE:-analagent}"
CLI="$ROOT/plugins/packages/analagent-core/bin/analagent.js"

if ! command -v node >/dev/null 2>&1; then
  echo "ERROR: 找不到 node" >&2
  exit 2
fi
if [[ ! -f "$CLI" ]]; then
  echo "ERROR: 缺少 $CLI" >&2
  exit 2
fi

if [[ ! -d "$DSH_HOME/profiles/$PROFILE" ]]; then
  echo "== 未找到 profile $PROFILE，先执行 bootstrap"
  DSH_HOME="$DSH_HOME" ANALAGENT_DSH_PROFILE="$PROFILE" "$ROOT/dsh-env/bootstrap.sh"
fi

if [[ -z "${DEEPSEEK_API_KEY:-}" && -f "${HOME}/.dsh/.credentials.yaml" ]]; then
  DEEPSEEK_API_KEY="$(
    python3 - "${HOME}/.dsh/.credentials.yaml" <<'PY' 2>/dev/null || true
import sys, yaml
data = yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {}
value = (data.get("refs") or {}).get("DEEPSEEK_API_KEY")
if value:
    print(value)
PY
  )"
  if [[ -n "$DEEPSEEK_API_KEY" ]]; then
    export DEEPSEEK_API_KEY
  fi
fi
if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  echo "WARN: 未找到 DEEPSEEK_API_KEY；dsh 将以 MISSING_CREDENTIAL 显式失败" >&2
fi

export DSH_HOME
export ANALAGENT_ROOT="$ROOT"
export ANALAGENT_DSH_PROFILE="$PROFILE"

exec node "$CLI" "$@"
