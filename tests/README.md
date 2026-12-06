# Tests

Each `test_*.py` is a standalone script (no pytest dependency). Run them from the
repository root with `PYTHONPATH=src`:

```bash
PYTHONPATH=src python tests/test_build.py
for t in tests/test_*.py; do PYTHONPATH=src python "$t" || exit 1; done
python -m compileall -q src
```

The UI smoke test (`tests/ui_smoke.js`) is optional and needs Node.js.
