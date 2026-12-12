#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 tools/no_sorry.py
python3 tools/lint_paper.py
python3 tools/check_claims.py --static
lake build
python3 tools/check_claims.py
