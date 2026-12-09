#!/usr/bin/env bash
# Requires the Kaggle CLI and ~/.kaggle/kaggle.json, and that you joined the competition.
set -euo pipefail
cd "$(dirname "$0")/.."
kaggle competitions download -c name-that-llm -p data/raw
unzip -o data/raw/name-that-llm.zip -d data/raw && rm data/raw/name-that-llm.zip
