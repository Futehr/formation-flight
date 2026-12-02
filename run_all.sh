#!/usr/bin/env bash
# Tests + all experiments (optional; the website does not need them).
set -euo pipefail
cd "$(dirname "$0")"
python run.py test
python run.py experiments
