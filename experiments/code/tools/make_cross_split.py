#!/usr/bin/env python3
"""Build a single subject holdout fold from two subset manifests."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
from dataset_meta import resolve_label_space, resolve_sfreq


def read_manifest(path: str) -> tuple[dict, list, dict]:
    raw = Path(path).read_bytes()
    manifest = json.loads(raw)
    subjects = sorted({record["subject_id"] for record in manifest["records"]})
    if not subjects:
        raise ValueError(f"subject list is empty: {path}")
    info = {
        "path": path,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "n_subjects": len(subjects),
        "n_trials": manifest["totals"]["n_trials"],
    }
    return manifest, subjects, info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    try:
        out = Path(args.out)
        if out.exists() and not args.overwrite:
            raise FileExistsError(f"output exists: {args.out}; use --overwrite")
        train, train_subjects, train_info = read_manifest(args.train_manifest)
        test, test_subjects, test_info = read_manifest(args.test_manifest)
        if train["dataset_id"] != test["dataset_id"]:
            raise ValueError("dataset_id differs between manifests")
        overlap = set(train_subjects) & set(test_subjects)
        if overlap:
            raise ValueError(f"subject sets intersect: {sorted(overlap)}")
        train_labels, _ = resolve_label_space(args.train_manifest)
        test_labels, _ = resolve_label_space(args.test_manifest)
        if train_labels != test_labels:
            raise ValueError("label spaces differ between manifests")
        train_sfreq, _ = resolve_sfreq(args.train_manifest)
        test_sfreq, _ = resolve_sfreq(args.test_manifest)
        if train_sfreq != test_sfreq:
            raise ValueError("sampling rates differ between manifests")

        folds = [{"fold": 1, "train_subjects": train_subjects,
                  "test_subjects": test_subjects}]
        core = {"split_unit": ["subject_id"],
                "scheme": "cross_manifest_holdout", "folds": folds}
        result = {
            "schema": "cross_split/v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            **core,
            "train_manifest": train_info,
            "test_manifest": test_info,
            "split_manifest_hash": hashlib.sha256(
                json.dumps(core, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest(),
        }
        with out.open("w" if args.overwrite else "x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"wrote {args.out}: train={len(train_subjects)} "
          f"test={len(test_subjects)} fold=1 "
          f"n_trials={train_info['n_trials']}/{test_info['n_trials']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
