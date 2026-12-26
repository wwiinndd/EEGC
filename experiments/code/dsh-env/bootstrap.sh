#!/usr/bin/env bash
# bootstrap.sh — 在隔离的 DSH_HOME 中重建 ANALAgent profile
#
# 用法：
#   ./dsh-env/bootstrap.sh                       # profile 覆盖层 + 4 个插件包 link
#   ./dsh-env/bootstrap.sh --without-plugins     # 只建 profile（不装插件）
#   DSH_HOME=/path/to/home ./dsh-env/bootstrap.sh
#
# 不复制凭据；不修改全局 ~/.dsh。凭据由 DEEPSEEK_API_KEY 或
# dsh-env/run-experiment.sh 从 ~/.dsh/.credentials.yaml 只读读取（不落盘）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DSH_HOME="${DSH_HOME:-$ROOT/.dsh-home}"
PROFILE="${ANALAGENT_DSH_PROFILE:-analagent}"
PATCH="$ROOT/dsh-env/profile.patch.yml"
PLUGINS_DIR="$ROOT/plugins/packages"
BUNDLE_PATCH="$PLUGINS_DIR/analagent-bundle/cordis.patch.yml"
LOCK_MARKER="# == analagent bundle (managed by dsh-env/bootstrap.sh)"
WITH_PLUGINS="${ANALAGENT_WITH_PLUGINS:-1}"

for arg in "$@"; do
  case "$arg" in
    --without-plugins) WITH_PLUGINS=0 ;;
    --with-plugins) WITH_PLUGINS=1 ;;
    -h|--help)
      sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "ERROR: 未知参数 $arg" >&2
      exit 2
      ;;
  esac
done

if ! command -v dsh >/dev/null 2>&1; then
  echo "ERROR: 找不到 dsh；把 dsh 放进 PATH 或设置 DSH_BIN" >&2
  exit 2
fi
if [[ ! -f "$PATCH" ]]; then
  echo "ERROR: 缺少 $PATCH" >&2
  exit 2
fi

mkdir -p "$DSH_HOME/profiles"
export DSH_HOME

if [[ ! -d "$DSH_HOME/profiles/$PROFILE" ]]; then
  echo "== 创建 profile $PROFILE（从 headless 模板）"
  dsh --profile "$PROFILE" --from-default-profile headless --dump-config >/dev/null
fi

PROFILE_DIR="$DSH_HOME/profiles/$PROFILE"
TARGET="$PROFILE_DIR/cordis.patch.yml"
if [[ -f "$TARGET" ]]; then
  cp "$TARGET" "$TARGET.bak.$(date +%Y%m%d-%H%M%S)"
fi
install -m 0644 "$PATCH" "$TARGET"

if [[ "$WITH_PLUGINS" == "1" ]]; then
  if ! command -v pnpm >/dev/null 2>&1; then
    echo "ERROR: 需要 pnpm 才能 link 插件；或加 --without-plugins" >&2
    exit 2
  fi
  for pkg in core assets corpus eval; do
    [[ -d "$PLUGINS_DIR/analagent-$pkg" ]] || {
      echo "ERROR: 缺少插件包 $PLUGINS_DIR/analagent-$pkg" >&2
      exit 2
    }
  done
  [[ -f "$BUNDLE_PATCH" ]] || {
    echo "ERROR: 缺少 $BUNDLE_PATCH" >&2
    exit 2
  }

  echo "== link 插件包到 profile $PROFILE"
  (
    cd "$PROFILE_DIR"
    pnpm add --ignore-scripts \
      "link:$PLUGINS_DIR/analagent-core" \
      "link:$PLUGINS_DIR/analagent-assets" \
      "link:$PLUGINS_DIR/analagent-corpus" \
      "link:$PLUGINS_DIR/analagent-eval" >/dev/null
  )

  echo "== 合并 bundle patch"
  python3 - "$TARGET" "$BUNDLE_PATCH" "$LOCK_MARKER" <<'PY'
import pathlib, sys
target, bundle = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
marker = sys.argv[3]
base = target.read_text(encoding="utf-8")
if marker in base:
    base = base.split(marker, 1)[0].rstrip() + "\n"
block = bundle.read_text(encoding="utf-8").strip() + "\n"
target.write_text(base.rstrip() + "\n\n" + marker + "\n" + block, encoding="utf-8")
PY
fi

echo "== 校验 profile 是否装载覆盖层"
CFG="$(dsh --profile "$PROFILE" --dump-config)"
if ! grep -q "model: deepseek-flash" <<<"$CFG"; then
  echo "ERROR: profile 未装载 deepseek-flash 覆盖层" >&2
  exit 1
fi
if ! grep -q "defaultPreset: workspace-write" <<<"$CFG"; then
  echo "ERROR: profile 未装载 workspace-write 默认权限" >&2
  exit 1
fi
if [[ "$WITH_PLUGINS" == "1" ]] && ! grep -q "name: '@analagent/core'" <<<"$CFG"; then
  echo "ERROR: profile 未装载 @analagent/core（bundle patch 未生效）" >&2
  exit 1
fi

echo "OK: DSH_HOME=$DSH_HOME"
echo "    profile=$PROFILE"
echo "    patch=$TARGET"
echo "    plugins=$([[ "$WITH_PLUGINS" == 1 ]] && echo core,assets,corpus,eval || echo disabled)"
echo
echo "下一步："
echo "  export DSH_HOME=$DSH_HOME"
echo "  dsh --profile $PROFILE --dump-config | grep -A2 analagent"
echo "  ./dsh-env/run-experiment.sh run --spec experiments/EXP-003-plugin-env-smoke/items/spec.yaml"
echo "  # 凭据：设置 DEEPSEEK_API_KEY（或由 run-experiment.sh 只读 ~/.dsh/.credentials.yaml）"
