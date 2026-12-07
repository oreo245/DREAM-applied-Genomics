#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python "${project_dir}/dream_results.py" --scope kolf-main --quality --verify
python "${project_dir}/dream_results.py" --scope kolf-main
python "${project_dir}/dream_results.py" --scope broad-cap-quality --quality
python "${project_dir}/dream_results.py" --scope capped-test-12 --verify
python "${project_dir}/dream_results.py" --scope validation
