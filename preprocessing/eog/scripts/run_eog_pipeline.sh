#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 \"<SOURCE_DATA_DIR>\" \"<OUTPUT_RUN_DIR>\" [CONFIG_YAML]" >&2
  exit 2
fi

SOURCE_DIR="$1"
OUTPUT_DIR="$2"
CONFIG_YAML="${3:-configs/eog.yaml}"

python -m exo_eog.cli inspect --source "${SOURCE_DIR}" --config "${CONFIG_YAML}"
python -m exo_eog.cli run --source "${SOURCE_DIR}" --condition realMove --config "${CONFIG_YAML}" --out "${OUTPUT_DIR}"
python -m exo_eog.cli verify --run "${OUTPUT_DIR}"
python -m exo_eog.cli report --run "${OUTPUT_DIR}"
