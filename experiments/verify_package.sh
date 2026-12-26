#!/usr/bin/env bash
# Verify the package checksums and recompute the nine reported numbers.
set -euo pipefail
cd "$(dirname "$0")"
python3 scripts/verify_manifest.py
python3 scripts/verify_reported_numbers.py
