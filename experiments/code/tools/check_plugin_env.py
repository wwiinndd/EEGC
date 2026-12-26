#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_plugin_env.py — 校验 dsh-env 的可移植性清单是否与仓库/本机一致。

用法：
    python3 tools/check_plugin_env.py
    python3 tools/check_plugin_env.py --skip-runtime        # 不跑 dsh/node
    python3 tools/check_plugin_env.py --require-profile     # 要求已 bootstrap
    python3 tools/check_plugin_env.py --root /path/to/repo

检查的是 **环境清单**，不是科学指标：
- manifest schema 与必填结构；
- dsh / Node 版本（默认与本机比对）；
- profile patch、bundle patch、角色 prompt 的 sha256；
- 4 个插件包与 package.json 的 name/peer dsh 版本；
- pnpm lockfile；
- 可选：已安装 profile 中 4 条插件与模型/权限覆盖层。

退出码：0 = 通过；1 = 校验失败；2 = 输入/环境错误。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - 环境缺失时给出明确错误
    print("ERROR: 需要 pyyaml（uv sync 后可用）", file=sys.stderr)
    raise SystemExit(2)

DEFAULT_PACKAGES = ["core", "assets", "corpus", "eval"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def _version_key(version: str) -> tuple:
    """Parse X.Y.Z[-rc.N]; release > rc for same X.Y.Z."""
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:-rc\.(\d+))?", version.strip())
    if not m:
        raise ValueError(version)
    major, minor, patch = (int(m.group(i)) for i in (1, 2, 3))
    if m.group(4) is None:
        return (major, minor, patch, 1, 0)
    return (major, minor, patch, 0, int(m.group(4)))


def version_satisfies(version: str, spec: str) -> bool:
    """Small comparator for '>=a <b' and exact strings used by this repo."""
    spec = spec.strip()
    if not spec or spec == version:
        return True
    key = _version_key(version)
    for clause in spec.split():
        m = re.fullmatch(r"(>=|<=|>|<|==)?\s*(.+)", clause)
        if not m:
            return False
        op, target = m.group(1) or "==", m.group(2)
        t = _version_key(target)
        if op == ">=" and not key >= t:
            return False
        if op == ">" and not key > t:
            return False
        if op == "<=" and not key <= t:
            return False
        if op == "<" and not key < t:
            return False
        if op == "==" and not key == t:
            return False
    return True


def command_version(command: str) -> str | None:
    try:
        out = subprocess.run(
            [command, "--version"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip().splitlines()[0].strip() if out.stdout.strip() else None


def node_version() -> str | None:
    try:
        out = subprocess.run(
            ["node", "--version"], capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def check_env(
    root: Path,
    *,
    manifest_path: Path | None = None,
    skip_runtime: bool = False,
    require_profile: bool = False,
    dsh_home: Path | None = None,
) -> list[str]:
    errors: list[str] = []
    manifest_path = manifest_path or root / "dsh-env" / "manifest.yaml"
    if not manifest_path.is_file():
        return [f"缺少 manifest: {manifest_path}"]

    try:
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        return [f"manifest 不是合法 YAML: {exc}"]
    if not isinstance(manifest, dict):
        return ["manifest 顶层必须是对象"]
    if manifest.get("schema") != "dsh_env/v1":
        errors.append(f"manifest.schema = {manifest.get('schema')!r}（应为 dsh_env/v1）")

    dsh_version = str(manifest.get("dsh_version") or "")
    dsh_range = str(manifest.get("dsh_version_range") or "")
    node_locked = str(manifest.get("node") or "")
    if not dsh_version:
        errors.append("manifest 缺 dsh_version")
    if not node_locked:
        errors.append("manifest 缺 node")

    profile = manifest.get("profile") or {}
    if not isinstance(profile, dict):
        errors.append("manifest.profile 必须是对象")
        profile = {}
    profile_name = str(profile.get("name") or "analagent")
    patch_rel = profile.get("patch")
    patch_hash = str(profile.get("patch_sha256") or "")
    if not patch_rel:
        errors.append("manifest.profile 缺 patch")
    else:
        patch_path = root / str(patch_rel)
        if not patch_path.is_file():
            errors.append(f"profile patch 不存在: {patch_rel}")
        elif not patch_hash:
            errors.append("manifest.profile 缺 patch_sha256")
        elif sha256_file(patch_path) != patch_hash:
            errors.append(
                f"profile patch sha256 不匹配: {patch_rel} "
                f"(manifest {patch_hash[:12]}…)"
            )

    plugins = manifest.get("plugins") or {}
    if not isinstance(plugins, dict):
        errors.append("manifest.plugins 必须是对象")
        plugins = {}
    packages = plugins.get("packages") or DEFAULT_PACKAGES
    if not isinstance(packages, list) or not packages:
        errors.append("manifest.plugins.packages 必须是非空列表")
        packages = DEFAULT_PACKAGES

    bundle_rel = plugins.get("bundle_patch")
    bundle_hash = str(plugins.get("bundle_patch_sha256") or "")
    if not bundle_rel:
        errors.append("manifest.plugins 缺 bundle_patch")
    else:
        bundle_path = root / str(bundle_rel)
        if not bundle_path.is_file():
            errors.append(f"bundle patch 不存在: {bundle_rel}")
        elif not bundle_hash:
            errors.append("manifest.plugins 缺 bundle_patch_sha256")
        elif sha256_file(bundle_path) != bundle_hash:
            errors.append(
                f"bundle patch sha256 不匹配: {bundle_rel} "
                f"(manifest {bundle_hash[:12]}…)"
            )

    lockfile = root / "plugins" / "pnpm-lock.yaml"
    if not lockfile.is_file():
        errors.append("缺少 plugins/pnpm-lock.yaml（插件依赖不可复现）")

    for pkg in packages:
        pkg_name = f"analagent-{pkg}"
        pkg_dir = root / "plugins" / "packages" / pkg_name
        pkg_json = pkg_dir / "package.json"
        if not pkg_json.is_file():
            errors.append(f"缺少插件包 {pkg_name} 或其 package.json")
            continue
        try:
            data = json.loads(pkg_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"{pkg_name}/package.json 不是合法 JSON: {exc}")
            continue
        expected = f"@analagent/{pkg}"
        if data.get("name") != expected:
            errors.append(f"{pkg_name}/package.json name 应为 {expected}")
        peer = (data.get("peerDependencies") or {}).get("@deepseek-ai/dsh-tools")
        expected_peer = dsh_range or dsh_version
        if expected_peer and peer and str(peer) != expected_peer:
            errors.append(
                f"{pkg_name} 的 dsh-tools peer 版本 {peer} 与 manifest {expected_peer} 不一致"
            )

    roles = manifest.get("roles") or {}
    prompts = (roles.get("prompts") or {}) if isinstance(roles, dict) else {}
    prompt_dir_rel = prompts.get("dir")
    available = prompts.get("available") or []
    if not prompt_dir_rel:
        errors.append("manifest.roles.prompts 缺 dir")
    if not isinstance(available, list) or not available:
        errors.append("manifest.roles.prompts.available 必须是非空列表")
        available = []
    declared_roles = roles.get("list") if isinstance(roles, dict) else None
    if not isinstance(declared_roles, list) or not declared_roles:
        errors.append("manifest.roles.list 必须是非空列表")
    else:
        missing_prompts = sorted(set(declared_roles) - set(available))
        extra_prompts = sorted(set(available) - set(declared_roles))
        if missing_prompts:
            errors.append(f"manifest.roles.list 的角色缺 prompt: {missing_prompts}")
        if extra_prompts:
            errors.append(f"manifest.roles.prompts.available 有未登记角色: {extra_prompts}")
    # 五个 agent 角色是插件的内置契约；少一个就说明打包漏文件。
    for role in ("captain", "carpenter", "sailor0", "sailor1", "sailor2"):
        if role not in available:
            errors.append(f"manifest.roles.prompts.available 缺内置角色: {role}")
    for role in available:
        prompt_path = root / str(prompt_dir_rel) / f"{role}.md"
        if not prompt_path.is_file():
            errors.append(f"角色 prompt 不存在: {prompt_path.relative_to(root)}")
            continue
        key = f"{role}_sha256"
        expected_hash = str(prompts.get(key) or "")
        if not expected_hash:
            errors.append(f"manifest 缺 {key}")
        elif sha256_file(prompt_path) != expected_hash:
            errors.append(f"{role} prompt sha256 不匹配（{key}）")

    if not skip_runtime:
        actual_dsh = command_version("dsh")
        if actual_dsh is None:
            errors.append("无法运行 `dsh --version`（不在 PATH 或执行失败）")
        elif dsh_range:
            try:
                if not version_satisfies(actual_dsh, dsh_range):
                    errors.append(f"dsh 版本 {actual_dsh} 不满足 manifest 范围 {dsh_range}")
            except ValueError:
                errors.append(f"dsh 版本或 manifest 范围无法解析: {actual_dsh!r} / {dsh_range!r}")
        elif dsh_version and actual_dsh != dsh_version:
            errors.append(f"dsh 版本 {actual_dsh} 与 manifest {dsh_version} 不一致")
        actual_node = node_version()
        if actual_node is None:
            errors.append("无法运行 `node --version`")
        elif node_locked and actual_node != node_locked:
            errors.append(f"Node 版本 {actual_node} 与 manifest {node_locked} 不一致")

    home = dsh_home or root / ".dsh-home"
    installed = home / "profiles" / profile_name / "cordis.patch.yml"
    if installed.is_file():
        text = installed.read_text(encoding="utf-8")
        for pkg in packages:
            if f"name: '@analagent/{pkg}'" not in text:
                errors.append(f"已安装 profile 缺插件 @analagent/{pkg}")
        if "model: deepseek-flash" not in text:
            errors.append("已安装 profile 缺 model: deepseek-flash")
        if "defaultPreset: workspace-write" not in text:
            errors.append("已安装 profile 缺 defaultPreset: workspace-write")
    elif require_profile:
        errors.append(f"未找到已安装 profile: {installed}（先跑 dsh-env/bootstrap.sh）")

    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="校验 dsh-env 环境清单")
    ap.add_argument("--root", default=None, help="仓库根（默认本文件上一级）")
    ap.add_argument("--manifest", default=None, help="manifest 路径（默认 dsh-env/manifest.yaml）")
    ap.add_argument("--dsh-home", default=None, help="已安装 DSH_HOME（默认 <root>/.dsh-home）")
    ap.add_argument("--skip-runtime", action="store_true", help="不检查本机 dsh/node 版本")
    ap.add_argument("--require-profile", action="store_true", help="要求已 bootstrap 的 profile")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    if not root.is_dir():
        print(f"输入错误：{root} 不是目录", file=sys.stderr)
        return 2
    manifest = Path(args.manifest).resolve() if args.manifest else None
    dsh_home = Path(args.dsh_home).resolve() if args.dsh_home else None

    errors = check_env(
        root,
        manifest_path=manifest,
        skip_runtime=args.skip_runtime,
        require_profile=args.require_profile,
        dsh_home=dsh_home,
    )
    if errors:
        print(f"FAIL: {root}")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(f"PASS: {root}")
    print("  - manifest / patch / prompt hash 一致")
    print("  - 插件包与 lockfile 存在")
    print("  - 本机 dsh/node 版本一致" if not args.skip_runtime else "  - 本机版本检查已跳过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
