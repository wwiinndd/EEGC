from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .core.apply import apply_path
from .core.errors import AsaError

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "asa-studio-v2" / "config.json"


def _config_path(explicit: str | None = None) -> Path:
    return Path(explicit or os.environ.get("ASA_STUDIO_CONFIG") or DEFAULT_CONFIG_PATH)


def _load_config(config_path: Path) -> dict:
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _resolve_api_key(config_path: str | Path | None = None) -> tuple[str, str]:
    """Resolve the CLI build key: env > config ``api_key_enc`` (R97 lock)."""
    for env in ("ASA_STUDIO_API_KEY", "DEEPSEEK_API_KEY"):
        value = (os.environ.get(env) or "").strip()
        if value:
            return value, f"env:{env}"
    path = Path(config_path) if config_path else _config_path()
    cfg = _load_config(path)
    blob = str(cfg.get("api_key_enc") or "")
    if blob:
        try:
            from .core.secrets import decrypt_secret
            key = decrypt_secret(blob, path).strip()
            if key:
                return key, "config:api_key_enc"
        except Exception:  # noqa: BLE001 - lock stays closed on decrypt failure
            return "", "config:decrypt_failed"
    legacy = str(cfg.get("api_key") or "").strip()
    if legacy:
        return legacy, "config:api_key"
    return "", "missing"


def _require_build_key(args) -> str:
    if getattr(args, "local_only", False):
        return "local-only"
    key, source = _resolve_api_key(getattr(args, "config", None))
    if not key:
        raise AsaError(
            "F-001",
            "asa build requires an API key (ASA_STUDIO_API_KEY / DEEPSEEK_API_KEY "
            "or config api_key_enc); use --local-only only for offline deterministic builds",
            {"reason": "API_KEY_MISSING", "source": source},
        )
    return source


def _unit_mapping(args):
    mapping = {}
    if getattr(args, "unit", None):
        mapping["unit"] = args.unit
    if getattr(args, "array_mode", None):
        mapping["array"] = args.array_mode
    return mapping or None


def _split_choice(args) -> dict:
    mode = args.split_mode
    if mode == "manual":
        return {"mode": "manual"}
    if mode == "kfold":
        return {"mode": "kfold", "k": args.k, "seed": args.seed}
    if mode == "loso":
        return {"mode": "loso", "seed": args.seed}
    return {"mode": "holdout", "seed": args.seed, "val_ratio": args.val_ratio}


def _spec(args):
    from .tools.preprocess import PreprocessSpec

    return PreprocessSpec(
        bandpass=tuple(args.bandpass) if args.bandpass else None,
        notch=args.notch,
        resample_hz=args.resample_hz,
        window_s=args.window_s,
        step_s=args.step_s,
        unit_mapping=_unit_mapping(args),
    )


def _labels(args):
    if not getattr(args, "labels", None):
        return None
    from .core.preprocessed_input import read_label_table

    return read_label_table(args.labels)


def _label_display(arg: str | None) -> dict[str, str]:
    """Parse R58 display-name map: ``0=normal,1=abnormal`` or a JSON file."""
    if not arg:
        return {}
    text = str(arg).strip()
    path = Path(text).expanduser()
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise AsaError("F-001", f"label-names file is not JSON: {exc}",
                           {"reason": "INPUT_INVALID"}) from exc
        if not isinstance(data, dict):
            raise AsaError("F-001", "label-names JSON must be an object",
                           {"reason": "INPUT_INVALID"})
        return {str(k): str(v) for k, v in data.items()}
    out: dict[str, str] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise AsaError("F-001", f"bad --label-names entry: {part!r} (use code=name)",
                           {"reason": "INPUT_INVALID"})
        code, name = part.split("=", 1)
        code, name = code.strip(), name.strip()
        if not code or not name:
            raise AsaError("F-001", f"bad --label-names entry: {part!r}",
                           {"reason": "INPUT_INVALID"})
        out[code] = name
    return out


def _add_preprocess_args(p):
    p.add_argument("--window-s", type=float, default=None)
    p.add_argument("--step-s", type=float, default=None)
    p.add_argument("--bandpass", nargs=2, type=float, default=[0.1, 40.0])
    p.add_argument("--notch", type=float, default=50.0)
    p.add_argument("--resample-hz", type=float, default=None)
    p.add_argument("--unit", default=None,
                   choices=["auto", "recording", "trial", "epoch", "window", "segment"])
    p.add_argument("--array-mode", default=None, choices=["passthrough", "single"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="asa")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("apply", help="apply an asset to a dataset")
    a.add_argument("--asset", required=True)
    a.add_argument("--input", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--mode", default="batch", choices=["batch", "single", "segment"])
    a.add_argument("--unit-id", default=None)
    a.add_argument("--window-index", type=int, default=None)
    a.add_argument("--labels", default=None,
                   help="reference label table (unit_id,label) for external evaluation")
    a.add_argument("--data-root", default=None,
                   help="R38: enforce this data root's storage limit before writing output")

    b = sub.add_parser("build", help="cold-build an asset (manual train/val or kfold/LOSO)")
    b.add_argument("--train", required=True, help="train root or full dataset (non-manual splits)")
    b.add_argument("--val", default=None, help="val root (manual split; R37 two paths)")
    b.add_argument("--name", required=True, help="user-provided asset name")
    b.add_argument("--out", default=None, help="exact output dir (default: <assets-root>/<name>[-vN])")
    b.add_argument("--assets-root", default="assets")
    b.add_argument("--split-mode", default=None, choices=["manual", "kfold", "loso", "holdout"])
    b.add_argument("--k", type=int, default=5)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--val-ratio", type=float, default=0.2)
    b.add_argument("--work-dir", default=None, help="where read/split artifacts are written")
    b.add_argument("--labels", default=None,
                   help="label table (unit_id,label) for preprocessed inputs")
    b.add_argument("--label-names", default=None,
                   help="R58 class-code display map: '0=normal,1=abnormal' or a JSON file")
    b.add_argument("--config", default=None,
                   help="config.json path containing api_key_enc (default: ~/.config/asa-studio-v2/config.json)")
    b.add_argument("--local-only", action="store_true",
                   help="explicit offline bypass for deterministic builds without an API key")
    _add_preprocess_args(b)

    fa = sub.add_parser("build-feature-asset",
                        help="build a full asset from a precomputed feature cache (R87/R91/R93)")
    fa.add_argument("--npz", required=True, help="feature cache npz (X/y/groups; optional folds/split)")
    fa.add_argument("--name", required=True, help="asset name")
    fa.add_argument("--out", default=None,
                    help="exact output dir (default: <assets-root>/<name>[-vN])")
    fa.add_argument("--assets-root", default="assets")
    fa.add_argument("--x-key", default="X", help="npz key for the feature matrix")
    fa.add_argument("--y-key", default="y", help="npz key for labels")
    fa.add_argument("--group-key", default="groups", help="npz key for subject/group ids")
    fa.add_argument("--fold-key", default="folds", help="optional npz key with explicit fold ids")
    fa.add_argument("--split-key", default="split", help="optional npz key with train/test labels")
    fa.add_argument("--label-names", default=None,
                    help="R58 class-code display map: '0=bckg,1=slow,2=seiz' or a JSON file")
    fa.add_argument("--unit", default="segment",
                    help="evaluation unit (segment/epoch/trial/recording)")
    fa.add_argument("--classifier", default="svm_rbf",
                    choices=["hgb", "logreg", "lda", "svm_rbf", "random_forest"])
    fa.add_argument("--classifier-params", default="{}",
                    help="JSON object passed to the classifier factory")
    fa.add_argument("--protocol", default="loso", choices=["loso", "kfold", "holdout"])
    fa.add_argument("--k", type=int, default=5)
    fa.add_argument("--seed", type=int, default=0)
    fa.add_argument("--val-ratio", type=float, default=0.2)
    fa.add_argument("--n-boot", type=int, default=2000,
                    help="subject-bootstrap resamples for the CI (0 disables; metrics use >=21)")
    fa.add_argument("--paper-ba", type=float, default=None, help="paper-reported balanced accuracy")
    fa.add_argument("--paper-source", default=None,
                    help="citation for --paper-ba (optional provenance)")
    fa.add_argument("--dataset", default=None)
    fa.add_argument("--protocol-note", default=None)
    fa.add_argument("--preprocessing-source", default=None,
                    help="provenance text describing how the cache was produced")
    fa.add_argument("--source-run", action="append", default=[],
                    help="source run dir/file recorded in provenance (repeatable)")
    fa.add_argument("--on-exists", choices=["fail", "suffix"], default="fail",
                    help="existing output dir: fail with F-001 (default) or use -v2/-v3")

    bp = sub.add_parser("build-preprocessing",
                        help="write a preprocessing-class asset from a PreprocessSpec (R34/R43)")
    bp.add_argument("--out", required=True, help="exact output dir for asset.json")
    bp.add_argument("--name", default=None, help="asset name (default: output dir name)")
    bp.add_argument("--source-sha256", default=None,
                    help="optional sha256 of the source dataset for provenance")
    bp.add_argument("--license", default=None, help="informational license recorded on the asset")
    _add_preprocess_args(bp)

    s = sub.add_parser("split-plan", help="validate + freeze split_plan.json (S0/S1)")
    s.add_argument("--train", required=True)
    s.add_argument("--val", default=None, help="manual val root")
    s.add_argument("--mode", default="kfold", choices=["manual", "kfold", "loso", "holdout"])
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--val-ratio", type=float, default=0.2)
    s.add_argument("--out", required=True, help="directory for split_plan.json")
    s.add_argument("--read-out", default=None, help="directory for inventory/records (default: <out>/read)")
    _add_preprocess_args(s)

    e = sub.add_parser("export-asset", help="export an asset with MANIFEST + sha256 + license")
    e.add_argument("--asset", required=True)
    e.add_argument("--dest", required=True, help="zip path or directory (never overwritten)")
    e.add_argument("--dir", action="store_true", help="export as a directory instead of a zip")
    e.add_argument("--license", default=None)
    e.add_argument("--data-root", default=None, help="record the export in this data root ledger")

    i = sub.add_parser("import-asset", help="verify and import an exported asset")
    i.add_argument("--src", required=True, help="zip or directory")
    i.add_argument("--assets-root", required=True)
    i.add_argument("--name", default=None)
    i.add_argument("--license", default=None)
    i.add_argument("--data-root", default=None)

    ac = sub.add_parser("asset-check", help="validate a full/preprocessing asset contract")
    ac.add_argument("--asset", required=True, help="asset directory or asset.json")
    ac.add_argument("--json", action="store_true")

    ke = sub.add_parser("export-knowledge",
                        help="export a base/overlay knowledge pack with MANIFEST + sha256 (R25/R40)")
    ke.add_argument("--layer", required=True, choices=["base", "overlay"])
    ke.add_argument("--pack", required=True, help="knowledge pack id")
    ke.add_argument("--dest", required=True, help="zip path or directory (never overwritten)")
    ke.add_argument("--version", type=int, default=None,
                    help="version to export (default: current version)")
    ke.add_argument("--dir", action="store_true", help="export as a directory instead of a zip")
    ke.add_argument("--license", default=None)
    ke.add_argument("--knowledge-root", default=None,
                    help="knowledge root (default: <data-root>/knowledge)")
    ke.add_argument("--data-root", default=None,
                    help="record the export in this data root ledger / derive knowledge root")

    ki = sub.add_parser("import-knowledge",
                        help="verify and import an exported knowledge pack (R25/R40)")
    ki.add_argument("--src", required=True, help="zip or directory")
    ki.add_argument("--knowledge-root", default=None,
                    help="knowledge root (default: <data-root>/knowledge)")
    ki.add_argument("--data-root", default=None)
    ki.add_argument("--layer", default=None, choices=["base", "overlay"],
                    help="override the layer recorded in MANIFEST")
    ki.add_argument("--pack-id", dest="pack_id", default=None,
                    help="override the imported pack id")
    ki.add_argument("--license", default=None)
    ki.add_argument("--on-conflict", choices=["rename", "reject"], default="rename",
                    help="existing pack id: import as <id>-v2 or reject (default: rename)")

    o = sub.add_parser("apply-preprocess", help="preprocessing-only application (no model)")
    o.add_argument("--asset", required=True)
    o.add_argument("--input", required=True)
    o.add_argument("--out", required=True, help="output dir under the data root")
    o.add_argument("--export", default=None, help="copy the bundle here afterwards")
    o.add_argument("--mode", default="batch", choices=["batch", "single", "segment"])
    o.add_argument("--unit-id", default=None)
    o.add_argument("--window-index", type=int, default=None)
    o.add_argument("--data-root", default=None)

    c = sub.add_parser("preprocess-check", help="validate a preprocessed three-piece bundle")
    c.add_argument("--path", required=True)
    c.add_argument("--labels", default=None)

    w = sub.add_parser("inspect-windows", help="list units and window counts for an input")
    w.add_argument("--asset", required=True)
    w.add_argument("--input", required=True)
    w.add_argument("--unit-id", default=None)

    t = sub.add_parser("toolenv", help="create/inspect <data-root>/toolenv for agent tool deps (R95)")
    t.add_argument("--data-root", required=True)
    t.add_argument("--create", action="store_true", help="create the venv if missing")
    t.add_argument("--install", action="append", default=[], metavar="PKG",
                   help="install an allowed tool package (repeatable)")
    t.add_argument("--upgrade", action="store_true")
    t.add_argument("--status", action="store_true", help="inspect only (default)")
    t.add_argument("--json", action="store_true")

    m = sub.add_parser("mcp", help="read-only MCP server over stdio (JSON-RPC 2.0, R80)")
    m.add_argument("--data-root", default=None,
                   help="data root (default: config data_root or ~/ASAStudio)")
    m.add_argument("--config", default=None,
                   help="config.json path (default: ~/.config/asa-studio-v2/config.json)")
    m.add_argument("--knowledge-root", default=None,
                   help="knowledge root (default: <data-root>/knowledge)")

    args = p.parse_args(argv)
    if args.cmd == "build":
        return _build(args)
    if args.cmd == "build-feature-asset":
        return _build_feature_asset(args)
    if args.cmd == "build-preprocessing":
        return _build_preprocessing(args)
    if args.cmd == "split-plan":
        return _split_plan(args)
    if args.cmd == "export-asset":
        return _export_asset(args)
    if args.cmd == "import-asset":
        return _import_asset(args)
    if args.cmd == "asset-check":
        return _asset_check(args)
    if args.cmd == "export-knowledge":
        return _export_knowledge(args)
    if args.cmd == "import-knowledge":
        return _import_knowledge(args)
    if args.cmd == "apply-preprocess":
        return _apply_preprocess(args)
    if args.cmd == "preprocess-check":
        return _preprocess_check(args)
    if args.cmd == "inspect-windows":
        return _inspect_windows(args)
    if args.cmd == "toolenv":
        return _toolenv(args)
    if args.cmd == "mcp":
        return _mcp(args)
    try:
        storage = _storage(args)
        if storage is not None:
            # R38: apply must also obey the storage limit gate (no partial output).
            storage.ensure_capacity()
        report = apply_path(
            args.asset, args.input, args.out,
            mode=args.mode, unit_id=args.unit_id, window_index=args.window_index,
            labels_path=args.labels,
        )
        eval_ = report.get("external_evaluation") or {}
        print(json.dumps({"ok": True, "n": report["n_units"],
                          "out": args.out,
                          "external_evaluation": {k: eval_.get(k) for k in
                                                  ("enabled", "n_matched", "n_unmatched")},
                          "adaptation": (report.get("adaptation") or {}).get("kind")},
                         ensure_ascii=False))
        return 0
    except AsaError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": exc.message}, ensure_ascii=False))
        return 1


def _split_plan(args) -> int:
    from .core.records import load_records, manual_records, write_manual_read_artifacts, write_read_artifacts
    from .core.readers import read_dataset
    from .core.split import manual_train_val
    from .core.split_plan import materialize_and_freeze

    try:
        mapping = _unit_mapping(args)
        if args.mode == "manual":
            if not args.val:
                raise AsaError("F-030", "manual split requires --val",
                               {"reason": "SPLIT_EMPTY_FOLD"})
            train, val = manual_train_val(args.train, args.val, unit_mapping=mapping)
            read = write_manual_read_artifacts(train, val, args.read_out or Path(args.out) / "read")
            records = manual_records(train, val)
        else:
            ds = read_dataset(args.train, unit_mapping=mapping)
            read = write_read_artifacts(ds, args.read_out or Path(args.out) / "read")
            records = load_records(read["records_path"])
        if args.mode == "manual":
            choice = {"mode": "manual"}
        elif args.mode == "kfold":
            choice = {"mode": "kfold", "k": args.k, "seed": args.seed}
        elif args.mode == "loso":
            choice = {"mode": "loso", "seed": args.seed}
        else:
            choice = {"mode": "holdout", "seed": args.seed, "val_ratio": args.val_ratio}
        frozen = materialize_and_freeze(records, choice, args.out,
                                        records_sha256=read["records_sha256"])
        print(json.dumps({"ok": True, "split_plan": frozen["path"], "sha256": frozen["sha256"],
                          "mode": frozen["plan"]["mode"],
                          "n_folds": frozen["plan"]["n_folds"]}, ensure_ascii=False))
        return 0
    except AsaError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": exc.message,
                          "reason": exc.detail.get("reason")}, ensure_ascii=False))
        return 1


def _build(args) -> int:
    from .core.build import BuildSpec, build_asset_from_split_plan, build_asset_manual
    from .core.naming import next_asset_dir
    from .core.readers import read_dataset
    from .core.records import load_records, write_read_artifacts
    from .core.split_plan import materialize_and_freeze

    try:
        key_source = _require_build_key(args)
        if args.out:
            out_dir = Path(args.out)
        else:
            out_dir = next_asset_dir(args.assets_root, args.name)
        spec = BuildSpec(name=args.name, preprocessing=_spec(args),
                         label_display=_label_display(getattr(args, "label_names", None)))
        work_dir = Path(args.work_dir or out_dir.parent / "work")
        mapping = _unit_mapping(args)
        table = _labels(args)
        labels = table["labels"] if table else None
        from .core.readers import detect_format

        def _fmt(path):
            try:
                return detect_format(Path(path))
            except Exception:  # noqa: BLE001
                return None

        if args.val or (args.split_mode == "manual"):
            if not args.val:
                raise AsaError("F-030", "manual split requires --val", {"reason": "SPLIT_EMPTY_FOLD"})
            train_fmt, val_fmt = _fmt(args.train), _fmt(args.val)
            if "preprocessed" in (train_fmt, val_fmt) and train_fmt != val_fmt:
                raise AsaError("F-070", "a single build cannot mix raw signals and "
                               "preprocessed products (R55.5)",
                               {"reason": "PREPROCESSED_INPUT_INVALID", "mixed_input": True})
            if train_fmt == "preprocessed":
                from .core.preprocessed_input import build_from_preprocessed

                res = build_from_preprocessed(args.train, args.val, out_dir, spec,
                                              labels_path=args.labels,
                                              unit_mapping=mapping)
            else:
                res = build_asset_manual(args.train, args.val, out_dir, spec,
                                         labels=labels, unit_mapping=mapping)
        elif _fmt(args.train) == "preprocessed":
            from .core.preprocessed_input import build_from_preprocessed

            res = build_from_preprocessed(args.train, None, out_dir, spec,
                                          labels_path=args.labels,
                                          split_choice=_split_choice(args),
                                          unit_mapping=mapping)
        else:
            ds = read_dataset(args.train, labels=labels, unit_mapping=mapping)
            read = write_read_artifacts(ds, work_dir / "read")
            records = load_records(read["records_path"])
            frozen = materialize_and_freeze(records, _split_choice(args), work_dir / "split",
                                            records_sha256=read["records_sha256"])
            spec.provenance = {"dataset_summary_sha256": read["inventory_sha256"],
                               "records_sha256": read["records_sha256"]}
            res = build_asset_from_split_plan(ds, frozen["path"], out_dir, spec)
        print(json.dumps({"ok": True, "asset": res["asset_path"], "plan": res["plan"],
                          "protocol": res.get("validation_protocol"),
                          "dev_cv_ba": res["dev_cv_ba"],
                          "validation": res["metrics"]["balanced_accuracy"],
                          "api_key_source": key_source}, ensure_ascii=False))
        return 0
    except AsaError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": exc.message,
                          "reason": exc.detail.get("reason")}, ensure_ascii=False))
        return 1


def _build_feature_asset(args) -> int:
    from .core.feature_asset import FeatureAssetSpec, build_feature_asset
    from .core.naming import next_asset_dir

    try:
        try:
            params = json.loads(args.classifier_params or "{}")
        except ValueError as exc:
            raise AsaError("F-001", f"--classifier-params is not JSON: {exc}",
                           {"reason": "INPUT_INVALID"}) from exc
        if not isinstance(params, dict):
            raise AsaError("F-001", "--classifier-params must be a JSON object",
                           {"reason": "INPUT_INVALID"})
        out_dir = Path(args.out) if args.out else next_asset_dir(args.assets_root, args.name)
        spec = FeatureAssetSpec(
            name=args.name,
            labels=_label_display(args.label_names),
            unit=args.unit,
            classifier=args.classifier,
            classifier_params=params,
            protocol=args.protocol,
            k=args.k,
            seed=args.seed,
            val_ratio=args.val_ratio,
            n_boot=args.n_boot,
            paper_ba=args.paper_ba,
            paper_source=args.paper_source,
            dataset=args.dataset,
            protocol_note=args.protocol_note,
            preprocessing_source=args.preprocessing_source,
            source_runs=list(args.source_run or []),
        )
        res = build_feature_asset(
            args.npz, out_dir, spec,
            x_key=args.x_key, y_key=args.y_key, group_key=args.group_key,
            fold_key=args.fold_key, split_key=args.split_key,
            on_exists=args.on_exists,
        )
        print(json.dumps({
            "ok": True,
            "asset": res["asset_path"],
            "asset_id": res["asset_id"],
            "version": res["version"],
            "protocol": res["protocol"],
            "evaluation_kind": res["evaluation_kind"],
            "n": res["n"],
            "n_subjects": res["n_subjects"],
            "n_features": res["n_features"],
            "oof_ba": res["oof_ba"],
            "paper_reported_ba": res["paper_reported_ba"],
            "model_sha256": res["model_sha256"],
        }, ensure_ascii=False))
        return 0
    except AsaError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": exc.message,
                          "reason": exc.detail.get("reason")}, ensure_ascii=False))
        return 1


def _build_preprocessing(args) -> int:
    from .core.build import build_preprocessing_asset

    try:
        spec = _spec(args)
        res = build_preprocessing_asset(
            spec, args.out, name=args.name,
            source_sha256=args.source_sha256,
            provenance={"license": args.license} if args.license else None,
        )
        print(json.dumps({"ok": True, "asset": res["asset_path"],
                          "asset_class": res["asset_class"],
                          "spec": spec.to_dict()}, ensure_ascii=False))
        return 0
    except AsaError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": exc.message},
                         ensure_ascii=False))
        return 1


def _storage(args):
    if not getattr(args, "data_root", None):
        return None
    from .core.storage import StorageManager

    return StorageManager(args.data_root)


def _export_asset(args) -> int:
    from .core.assetpack import export_asset

    try:
        res = export_asset(args.asset, args.dest, archive=not args.dir,
                           license=args.license, storage=_storage(args))
        print(json.dumps({"ok": True, "path": res["path"],
                          "n_files": res["n_files"], "license": res["license"],
                          "content_sha256": res["content_sha256"]}, ensure_ascii=False))
        return 0
    except AsaError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": exc.message},
                         ensure_ascii=False))
        return 1


def _import_asset(args) -> int:
    from .core.assetpack import import_asset

    try:
        res = import_asset(args.src, args.assets_root, name=args.name,
                           license=args.license, storage=_storage(args))
        print(json.dumps({"ok": True, "dir": res["dir"], "name": res["name"],
                          "renamed": res["renamed"], "license": res["license"],
                          "imported_from": res["imported_from"]}, ensure_ascii=False))
        return 0
    except AsaError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": exc.message},
                         ensure_ascii=False))
        return 1


def _asset_check(args) -> int:
    from .core.asset_contract import validate_asset_contract

    result = validate_asset_contract(args.asset)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(json.dumps({"ok": result["ok"], "asset_class": result["asset_class"],
                          "input": result["input"], "features": result["features"],
                          "feature_dim": result["feature_dim"],
                          "errors": result["errors"],
                          "warnings": result["warnings"]}, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


def _knowledge_root(args) -> Path:
    explicit = getattr(args, "knowledge_root", None)
    if explicit:
        return Path(explicit).expanduser()
    data_root = getattr(args, "data_root", None)
    if data_root:
        return Path(data_root).expanduser() / "knowledge"
    raise AsaError("F-001", "--knowledge-root or --data-root is required",
                   {"reason": "INPUT_INVALID"})


def _export_knowledge(args) -> int:
    from .core.knowledgepack import export_knowledge_pack

    try:
        res = export_knowledge_pack(
            _knowledge_root(args), args.layer, args.pack, args.dest,
            version=args.version, archive=not args.dir,
            license=args.license, storage=_storage(args),
        )
        print(json.dumps({"ok": True, "path": res["path"], "layer": res["layer"],
                          "pack_id": res["pack_id"], "version": res["version"],
                          "version_str": res["version_str"],
                          "license": res["license"], "n_files": res["n_files"],
                          "content_hash": res["content_hash"],
                          "manifest_sha256": res["manifest_sha256"]},
                         ensure_ascii=False))
        return 0
    except AsaError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": exc.message,
                          "reason": exc.detail.get("reason")}, ensure_ascii=False))
        return 1


def _import_knowledge(args) -> int:
    from .core.knowledgepack import import_knowledge_pack

    try:
        res = import_knowledge_pack(
            args.src, _knowledge_root(args),
            layer=args.layer, pack_id=args.pack_id, license=args.license,
            on_conflict=args.on_conflict, storage=_storage(args),
        )
        print(json.dumps({"ok": True, "dir": res["dir"], "pack_id": res["pack_id"],
                          "renamed": res["renamed"], "layer": res["layer"],
                          "version": res["version"], "license": res["license"],
                          "content_hash": res["content_hash"],
                          "imported_from": res["imported_from"]},
                         ensure_ascii=False))
        return 0
    except AsaError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": exc.message,
                          "reason": exc.detail.get("reason")}, ensure_ascii=False))
        return 1


def _apply_preprocess(args) -> int:
    from .core.only_preprocess import apply_preprocessing_only

    try:
        res = apply_preprocessing_only(
            args.asset, args.input, args.out, mode=args.mode,
            unit_id=args.unit_id, window_index=args.window_index,
            export_dir=args.export, ledger=_storage(args),
        )
        print(json.dumps({"ok": True, "status": res["status"], "n_ok": res["n_ok"],
                          "n_errors": res["n_errors"], "out": res["out_dir"],
                          "report": res["report_path"],
                          "export": (res.get("export") or {}).get("path")},
                         ensure_ascii=False))
        return 0
    except AsaError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": exc.message,
                          "reason": exc.detail.get("reason"),
                          "report": exc.detail.get("report")}, ensure_ascii=False))
        return 1


def _preprocess_check(args) -> int:
    from .core.preprocessed_input import read_label_table, validate_preprocessed_bundle

    try:
        summary = validate_preprocessed_bundle(args.path)
        out = {"ok": True, "path": summary["path"], "n_units": summary["n_units"],
               "n_windows": summary["n_windows"], "sfreq": summary["sfreq"],
               "dims": summary["dims"], "spec_sha256": summary["spec_sha256"]}
        if args.labels:
            table = read_label_table(args.labels)
            units = summary["n_units"]
            covered = min(len(table["labels"]), units)
            out["labels"] = {"n_labels": len(table["labels"]),
                             "n_units": units, "covered_units": covered}
        print(json.dumps(out, ensure_ascii=False))
        return 0
    except AsaError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": exc.message,
                          "reason": exc.detail.get("reason")}, ensure_ascii=False))
        return 1


def _inspect_windows(args) -> int:
    from .core.only_preprocess import inspect_windows

    try:
        print(json.dumps({"ok": True, **inspect_windows(args.asset, args.input,
                                                        unit_id=args.unit_id)},
                         ensure_ascii=False))
        return 0
    except AsaError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": exc.message},
                         ensure_ascii=False))
        return 1


def _toolenv(args) -> int:
    from .core.toolenv import ensure, status

    try:
        if args.create or args.install:
            out = ensure(args.data_root, packages=tuple(args.install),
                         install=bool(args.install), upgrade=bool(args.upgrade))
        else:
            out = status(args.data_root)
        print(json.dumps({"ok": True, **out}, ensure_ascii=False, indent=None
                         if args.json else 2))
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(json.dumps({"ok": False, "code": getattr(exc, "code", "F-001"),
                          "message": str(exc)}, ensure_ascii=False))
        return 1


def _mcp(args) -> int:
    """R80: read-only MCP server; stdout is protocol JSON only."""
    from .mcp_server import serve

    return serve(data_root=args.data_root, config_path=args.config,
                 knowledge_root=args.knowledge_root)


if __name__ == "__main__":
    raise SystemExit(main())
